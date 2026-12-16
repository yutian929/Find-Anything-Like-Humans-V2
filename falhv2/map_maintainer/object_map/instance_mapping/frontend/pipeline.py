"""Reuse the inference models while processing either a capture or a recording."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from .depth_refiner import TensorRTDepthRefiner
from .inference import YOLOEPFDetector
from .instance_geometry import CleanInstance, GeometrySettings, clean_instances
from .instance_refinement import RefinementSettings, check_large_boxes, refine_masks
from .mask_overlap import audit_mask_overlaps
from .metric_depth import verified_depth
from .person_filter import PersonMask, pad_people, person_overlap, person_proposals
from .rgbd import Capture, DepthCloud, project_depth
from .tensor_support import tensor_support
from .segmenter import Sam2BoxSegmenter, instance_id_image


@dataclass
class FrameResult:
    rgb: np.ndarray
    detections: list[dict]
    masks: np.ndarray
    ids: np.ndarray
    person_mask: np.ndarray | None
    clouds: dict[str, DepthCloud]
    cleaned: list[CleanInstance]
    summary: dict
    proposals: list[dict]
    sam2_masks: np.ndarray
    depth_hint: np.ndarray | None = None


class InstancePipeline:
    @classmethod
    def prepare(cls, config, encoder):
        """Warm the RGB models without touching depth engines or the tracker."""
        # Both OpenCLIP and SAM2 use lazy transformers imports. Resolve these
        # symbols on the main thread before loading either model concurrently.
        from transformers import Sam2Model, Sam2Processor  # noqa: F401

        # Synthetic RGB only. Never use this shape to choose a depth engine.
        image = np.full((480, 640, 3), 128, dtype=np.uint8)
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="textregion") as pool:
            semantic = pool.submit(encoder.warmup, image.copy()) if encoder is not None else None
            pipeline = cls(config)
            pipeline.detector.predict(image)
            # A blank image may produce no detections. Force the SAM2 decoder path.
            pipeline.segmenter.predict(image, [{"xyxy": [160, 120, 480, 360]}])
            if pipeline.person is not None:
                pipeline.person.predict(image)
            if semantic is not None:
                semantic.result()
        if pipeline.detector.device.type == "cuda":
            torch.cuda.synchronize(pipeline.detector.device)
        return pipeline

    def __init__(self, config):
        self.depth_config = config["depth"]
        self.depth_limits = (self.depth_config["min_m"], self.depth_config["max_m"])
        self.fuse = (self.depth_config.get("fuse_observations", False)
                     and self.depth_config["raw"] and self.depth_config["repaired"])
        self.geometry_key = "repaired" if self.depth_config["repaired"] and not self.fuse else "raw"
        self.geometry_settings = GeometrySettings(**config.get("instance_geometry", {}))
        self.refinement_settings = RefinementSettings(**config.get("instance_refinement", {}))
        self.detector = YOLOEPFDetector(**config["yolo"], **config["runtime"])
        self.segmenter = Sam2BoxSegmenter(config["sam2"]["model_path"], self.detector.device, self.detector.precision,
                                          mask_threshold=config["sam2"].get("mask_threshold", 0.05))
        self.refiners = {}
        self.person = None
        person = config["person"]
        self.overlap_person = person.get("overlap_inference", False)
        self.overlap_threshold = person["overlap_threshold"]
        self.person_padding = person.get("padding_px", 0)
        if person["enabled"]:
            self.person = PersonMask(str(person["weights"]), {
                **person["yolo"], "device": str(self.detector.device),
                "quantize": 16 if self.detector.precision == "fp16" else 32,
            })

    def _depth_refiner(self, depth):
        height, width = depth.shape
        size = f"{width}x{height}"
        if size not in self.refiners:
            engine = self.depth_config["lingbot_engines"].get(size)
            if engine is None:
                raise ValueError(f"No LingBot TensorRT engine for {size}. Set weights.lingbot_depth.{size} in config.yaml.")
            if not Path(engine).is_file():
                raise FileNotFoundError(f"LingBot TensorRT engine for {size} does not exist at {engine}")

            started = perf_counter()
            self.refiners[size] = TensorRTDepthRefiner(engine)
            print(f"[depth-refine] {size} ready in {perf_counter() - started:.2f}s", flush=True)
        return self.refiners[size]

    def _submit_refinement(self, capture, rgb):
        device = self.detector.device
        with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
            refiner = self._depth_refiner(capture.raw_depth_m)
            return refiner, refiner.submit(rgb, capture.raw_depth_m, timed=True)

    supports_person_worker = True

    def process(self, capture: Capture, source: Path, *, worker=None) -> FrameResult:
        compute_start = perf_counter()
        rgb = cv2.cvtColor(capture.bgr, cv2.COLOR_BGR2RGB)
        started = perf_counter()
        proposals, _ = self.detector.predict(capture.bgr)
        yolo_ms = (perf_counter() - started) * 1000
        # Both branches read the same BGR pixels. Join even on failure
        # before this detector can be reused for a subsequent frame.
        person_task = None
        if (worker is not None and self.overlap_person and isinstance(self.person, PersonMask)
                and self.detector.device.type == "cuda" and self.person.supports_overlap()):
            stream = torch.cuda.Stream(device=self.detector.device)
            stream.wait_stream(torch.cuda.current_stream(self.detector.device))
            person_task = worker.submit(self.person.detect_on_stream, capture.bgr, stream)
        try:
            depth_job = None
            if self.depth_config["repaired"] and self.depth_config.get("overlap_inference", True):
                depth_job = self._submit_refinement(capture, rgb)
            masks, scores, sam_ms = self.segmenter.predict(capture.bgr, proposals)
        finally:
            if person_task is not None:
                wait_start = perf_counter()
                detection, person_ms = person_task.result()
                wait_ms = (perf_counter() - wait_start) * 1000
        sam2_masks = masks
        timings = {"yolo": yolo_ms, **sam_ms}

        rejected = []
        person_mask = None
        detections = [{**proposal, "proposal_id": index} for index, proposal in enumerate(proposals, start=1)]
        if self.person is not None:
            started = perf_counter()
            human = person_proposals(proposals)
            seed = masks[human].any(axis=0) if human.any() else None
            if person_task is None:
                person_mask = self.person.predict(rgb, seed=seed)
                timings["person_yolo"] = (perf_counter() - started) * 1000
            else:
                person_mask = self.person.combine(detection, seed)
                timings["person_yolo_overlap"] = person_ms
                timings["person_wait_merge"] = wait_ms + (perf_counter() - started) * 1000
            started = perf_counter()
            person_mask = pad_people(person_mask, self.person_padding, capture.raw_depth_m,
                                     self.depth_limits, self.geometry_settings.depth_jump_m)
            reject, fractions, intersections = person_overlap(masks, person_mask, self.overlap_threshold)
            # A threshold of 1 still must not leave an empty object after clipping.
            reject |= human | (fractions == 1.0)
            detections = []
            for index, (proposal, drop) in enumerate(zip(proposals, reject)):
                details = {"proposal_id": index + 1, "person_overlap_fraction": float(fractions[index]),
                           "person_overlap_pixels": int(intersections[index])}
                if drop:
                    rejected.append({**details, "xyxy": proposal["xyxy"], "detection_score": proposal["score"],
                                     "label": proposal["label"], "reason": "person_label" if human[index] else "overlap"})
                else:
                    detections.append({**proposal, **details})
            if reject.any():
                masks, scores = masks[~reject], scores[~reject]
            if intersections[~reject].any():
                # Keep the raw SAM2 masks for diagnostics. Only the clipped masks may enter
                # geometry, semantic features or the tracker.
                if masks is sam2_masks:
                    masks = masks.copy()
                masks &= ~person_mask
            timings["person_filter"] = (perf_counter() - started) * 1000
        values = {}
        if self.depth_config["raw"]:
            values["raw"] = capture.raw_depth_m
        sensor_fallback = False
        if self.depth_config["repaired"]:
            refiner, job = depth_job or self._submit_refinement(capture, rgb)
            started = perf_counter()
            values["repaired"], timings["lingbot"] = refiner.finish(job)
            timings["lingbot_wait"] = (perf_counter() - started) * 1000
            started = perf_counter()
            values["repaired"], sensor_fallback = verified_depth(values["repaired"], capture.raw_depth_m,
                                                                  self.depth_limits)
            timings["depth_validation"] = (perf_counter() - started) * 1000
        # In fusion mode the sensor owns mask selection and point provenance. The
        # dense completion is a guide, so avoid projecting a second full cloud.
        hint = values.pop("repaired") if self.fuse else None
        if sensor_fallback:
            hint = None
        started = perf_counter()
        detections, masks, scores, refinement = refine_masks(
            detections, masks, scores, rgb=rgb, depth=values[self.geometry_key],
            raw_depth=capture.raw_depth_m, camera=capture.camera, limits=self.depth_limits,
            settings=self.refinement_settings,
        )
        detections, masks, scores, overlaps, refinement["rejected_duplicates"] = audit_mask_overlaps(
            detections, masks, scores,
            deduplicate=self.refinement_settings.enabled and self.refinement_settings.deduplicate_masks,
        )
        ids, areas = instance_id_image(masks)
        timings["instance_refinement"] = (perf_counter() - started) * 1000
        started = perf_counter()
        support = None
        depth = values[self.geometry_key]
        device = self.detector.device
        # Overlap dense support tests with CPU projection. This mask deliberately
        # includes depth samples behind people, just like DepthCloud.valid_depth.
        if (str(device).startswith("cuda") and depth.dtype == np.float32 and depth.flags.c_contiguous
                and depth.size >= 128 * 128 and torch.cuda.is_available()):
            support = tensor_support(depth, ids, self.depth_limits, self.geometry_settings, device)
        support_launch_ms = (perf_counter() - started) * 1000
        started = perf_counter()
        clouds = {key: project_depth(depth, rgb, ids, capture.camera, self.depth_limits, exclude=person_mask)
                  for key, depth in values.items()}
        timings["projection"] = (perf_counter() - started) * 1000

        per_id = {key: np.bincount(cloud.instance_ids, minlength=len(detections) + 1)
                  for key, cloud in clouds.items()}
        started = perf_counter()
        depth_agreement = (self.geometry_key == "repaired" and self.refinement_settings.enabled
                           and self.refinement_settings.check_depth_agreement)
        cleaned = clean_instances(clouds[self.geometry_key], ids, self.geometry_settings,
                                  camera=capture.camera, raw_depth_m=capture.raw_depth_m,
                                  support_mask=None if support is None else support.cpu().numpy(),
                                  depth_agreement_limits=self.depth_limits if depth_agreement else None)
        timings["instance_geometry"] = support_launch_ms + (perf_counter() - started) * 1000
        started = perf_counter()
        cleaned, suppressed = check_large_boxes(cleaned, per_id[self.geometry_key], self.refinement_settings)
        depth_suppression = {item.instance_id: item.bbox_suppression for item in cleaned
                             if item.bbox_suppression is not None}
        suppressed.update(depth_suppression)
        timings["bbox_quality"] = (perf_counter() - started) * 1000
        timings["compute_total"] = (perf_counter() - compute_start) * 1000

        visible_areas = np.bincount(ids.ravel(), minlength=len(detections) + 1)[1:]
        instances = []
        for i, (box, score, area, visible) in enumerate(zip(detections, scores, areas, visible_areas), start=1):
            instance = {"id": i, "proposal_id": box["proposal_id"], "xyxy": box["xyxy"], "detection_score": box["score"],
                        "sam2_predicted_iou": float(score) if np.isfinite(score) else None,
                        "mask_pixels": int(area), "visible_pixels": int(visible),
                        "projected_points": {key: int(counts[i]) for key, counts in per_id.items()}}
            if self.person is not None:
                for key in ("person_overlap_fraction", "person_overlap_pixels"):
                    instance[key] = box[key]
            if "refined_xyxy" in box:
                instance["refined_xyxy"] = box["refined_xyxy"]
            instances.append(instance)

        depth_stats = {key: {"scene_points": len(cloud.xyz),
                             "instance_points": int(per_id[key][1:].sum()),
                             "instances_with_points": int(np.count_nonzero(per_id[key][1:]))}
                       for key, cloud in clouds.items()}
        summary = {
            "source": str(source), "stamp_ns": capture.stamp_ns,
            "image_size": [rgb.shape[1], rgb.shape[0]], "device": str(self.detector.device),
            "precision": self.detector.precision, "detections": len(detections),
            "nonempty_masks": int(np.count_nonzero(areas)), "yolo_proposals": len(proposals),
            "person_filter": {"enabled": self.person is not None, "overlap_threshold": self.overlap_threshold,
                              "person_pixels": int(np.count_nonzero(person_mask)) if person_mask is not None else 0,
                              "rejected_instances": rejected},
            "instance_refinement": refinement,
            "depth_sensor_fallback": sensor_fallback,
            "geometry_depth": self.geometry_key,
            "fusion_enabled": self.fuse, "fusion_hint": hint is not None,
            "mask_overlaps": overlaps,
            "depth_enabled": {key: self.depth_config[key] for key in ("raw", "repaired")},
            "depth_range_m": self.depth_limits if clouds else None, "projection_frame": None,
            "depth": depth_stats, "instances": instances, "timing_ms": timings,
        }
        if capture.camera is not None:
            summary.update(projection_frame=capture.camera.target_frame, K=capture.camera.K.tolist(),
                           T_target_camera=capture.camera.target_from_camera.tolist())
        cleaned_by_id = {item.instance_id: item for item in cleaned}
        for entry in instances:
            item = cleaned_by_id.get(entry["id"])
            kept = len(item.xyz) if item is not None else 0
            entry[f"cleaned_{self.geometry_key}_points"] = kept
            entry[f"removed_{self.geometry_key}_points"] = entry["projected_points"][self.geometry_key] - kept
            entry["truncated_image_edges"] = list(item.truncated_image_edges) if item is not None else []
            entry["bbox_3d"] = asdict(item.box) if item is not None and item.box is not None else None
            if entry["id"] in suppressed:
                entry["bbox_suppression"] = suppressed[entry["id"]]
        kept = sum(len(item.xyz) for item in cleaned)
        summary["instance_geometry"] = {
            "kept_points": kept, "removed_points": depth_stats[self.geometry_key]["instance_points"] - kept,
            "boxes": sum(item.box is not None for item in cleaned),
            "suppressed_boxes": len(suppressed),
            "depth_suppressed_boxes": len(depth_suppression),
            "partial_boxes": sum(bool(item.truncated_image_edges) and item.box is not None for item in cleaned),
            "settings": asdict(self.geometry_settings),
        }
        return FrameResult(rgb, detections, masks, ids, person_mask, clouds, cleaned, summary,
                           proposals, sam2_masks, hint)
