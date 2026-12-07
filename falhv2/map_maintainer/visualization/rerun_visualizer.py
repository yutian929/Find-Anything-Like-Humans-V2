"""Fixed Rerun layout for RGB-D, Cubify, SAM2, and nvblox outputs."""
from __future__ import annotations

from pathlib import Path
from queue import Empty, Full, Queue
import threading
import json
import time

import cv2
import numpy as np
from falhv2.map_maintainer.object_map.runtime_support.frame_geometry import FrameGeometry


PALETTE = np.asarray([
    [255, 48, 48],
    [0, 220, 255],
    [255, 0, 220],
    [255, 210, 0],
    [64, 255, 48],
    [255, 120, 0],
    [96, 144, 255],
    [255, 64, 160],
    [64, 255, 180],
    [180, 96, 255],
], dtype=np.uint8)

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)
# One connected strip visits all twelve edges (three edges are retraced).
# One Rerun instance now represents one object, rather than one box edge.
BOX_WALK = np.asarray([0, 1, 2, 3, 0, 4, 5, 6, 7, 4, 5, 1, 2, 6, 7, 3])

FILTER_COLORS = {
    "person": np.asarray([255, 48, 48], dtype=np.uint8),
    "dynamic": np.asarray([255, 210, 0], dtype=np.uint8),
    "floor": np.asarray([64, 144, 255], dtype=np.uint8),
    "hollow": np.asarray([64, 255, 180], dtype=np.uint8),
    "map_region": np.asarray([180, 96, 255], dtype=np.uint8),
}


class RerunVisualizer:
    def __init__(self, rerun_cfg: dict, view_cfg: dict, dinov3_cfg: dict | None = None):
        self.enabled = str(rerun_cfg.get("mode", "off")) != "off"
        self.cfg = view_cfg
        self.dinov3_cfg = dinov3_cfg or {}
        self.streams = view_cfg.get("streams", {})
        self.rates = view_cfg.get("every_n_frames", {})
        self._frame_index = 0
        self.submitted = 0
        self.logged = 0
        self.dropped = 0
        self._global_cloud_signature = None
        if not self.enabled:
            return
        import rerun as rr
        import rerun.blueprint as rrb

        self.rr = rr
        rr.init("cubify-sam2-nvblox")

        def stream_enabled(name: str) -> bool:
            if name == "dinov3_pca":
                return bool(self.dinov3_cfg.get("enabled", False))
            if name == "sam2_raw_masks":
                return bool(self.streams.get(name, False))
            return bool(self.streams.get(name, True))

        # Two independent 3D rows: current detections above persistent instances.
        left_views = []
        top_views = []
        instance_views = []
        box_defaults = [rr.LineStrips3D.from_fields(
            show_labels=bool(view_cfg.get("box_labels", False)))]
        if stream_enabled("pointcloud") or stream_enabled("boxes_3d"):
            top_views.append(rrb.Spatial3DView(
                name="Point cloud + all Cubify 3D boxes",
                origin="/world/all",
                defaults=box_defaults,
            ))
        if stream_enabled("filtered_boxes_3d"):
            top_views.append(rrb.Spatial3DView(
                name="Observations: object point clouds + 3D boxes",
                origin="/world/filtered",
                defaults=box_defaults,
            ))
        for stream, name, origin in (
            ("candidate_instances_3d", "Candidate instances", "/world/candidates"),
            ("global_instances_3d", "Global instances", "/world/globals"),
        ):
            if stream_enabled(stream):
                instance_views.append(rrb.Spatial3DView(
                    name=name, origin=origin, defaults=box_defaults,
                ))
        row_shares = []
        for views in (top_views, instance_views):
            if views:
                left_views.append(views[0] if len(views) == 1 else rrb.Horizontal(*views))
                row_shares.append(3)
        document_views = []
        if stream_enabled("timings"):
            document_views.append(rrb.TextDocumentView(
                name="Current frame timings",
                origin="/metrics/timings",
            ))
        if stream_enabled("global_checks"):
            document_views.append(rrb.TextDocumentView(
                name="Global instance checks",
                origin="/instances/check_details",
            ))
        if document_views:
            left_views.append(document_views[0] if len(document_views) == 1 else
                              rrb.Tabs(*document_views, active_tab=len(document_views)-1))
            row_shares.append(1)

        column_specs = (
            (
                ("rgb", "RGB", "/camera/rgb"),
                ("raw_depth", "Raw depth", "/camera/depth_raw"),
                ("refined_depth", "Refined depth", "/camera/depth_refined"),
                ("depth_difference", "Raw/refined depth difference", "/camera/depth_difference"),
            ),
            (
                ("nvblox_mask", "nvblox dynamic mask", "/camera/nvblox"),
                ("cubify_2d", "Cubify 2D boxes", "/camera/cubify"),
                ("sam2_masks", "SAM2 masks", "/camera/sam2"),
                ("sam2_raw_masks", "SAM2 raw masks", "/camera/sam2_raw"),
            ),
            (
                ("person_boxes_2d", "YOLO person boxes", "/camera/person_boxes"),
                ("person_masks", "YOLO person masks", "/camera/person_masks"),
                (
                    "excluded_masks",
                    "Excluded: person red, dynamic yellow, floor blue, hollow green, map region purple",
                    "/camera/excluded_masks",
                ),
            ),
            (
                ("filtered_depth", "Filtered depth", "/camera/depth_filtered"),
                ("sam2_boxes_2d", "SAM2 final prompt boxes", "/camera/sam2_boxes"),
                ("dinov3_pca", "DINOv3 PCA", "/camera/dinov3_pca"),
                ("global_validation_2d", "Global instance projection validation", "/camera/global_validation"),
            ),
        )
        image_columns = []
        for specs in column_specs:
            views = [
                rrb.Spatial2DView(name=name, origin=origin)
                for stream, name, origin in specs if stream_enabled(stream)
            ]
            if views:
                image_columns.append(
                    views[0] if len(views) == 1 else rrb.Vertical(*views)
                )

        layout = []
        if left_views:
            layout.append(
                left_views[0] if len(left_views) == 1 else
                rrb.Vertical(*left_views, row_shares=row_shares)
            )
        if image_columns:
            layout.append(
                image_columns[0] if len(image_columns) == 1 else rrb.Horizontal(
                    *image_columns
                )
            )
        if not layout:
            raise ValueError("At least one visualization stream must be enabled")

        blueprint = rrb.Blueprint(
            layout[0] if len(layout) == 1 else rrb.Horizontal(
                *layout, column_shares=[2.0, 2.0]
            ),
            auto_views=False,
            collapse_panels=True,
        )
        try:
            rr.send_blueprint(blueprint, make_active=True)
        except TypeError:
            rr.send_blueprint(blueprint)

        mode = str(rerun_cfg["mode"])
        if mode == "spawn":
            rr.spawn(
                port=int(rerun_cfg.get("spawn_port", 9876)),
                memory_limit=str(rerun_cfg.get("memory_limit", "75%")),
                server_memory_limit=str(
                    rerun_cfg.get("server_memory_limit", "1GiB")
                ),
            )
        elif mode == "connect":
            rr.connect_grpc(
                str(rerun_cfg.get(
                    "connect_url", "rerun+http://127.0.0.1:9876/proxy"
                ))
            )
        elif mode == "save":
            rr.save(str(Path(
                rerun_cfg.get("save_path", "cubify_sam2_nvblox.rrd")
            ).expanduser().resolve()))
        else:
            raise ValueError(f"Invalid rerun mode: {mode}")
        rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log(
            "/camera/excluded_masks",
            rr.AnnotationContext([
                (0, "not excluded", (0, 0, 0)),
                (1, "floor", tuple(int(x) for x in FILTER_COLORS["floor"])),
                (2, "dynamic", tuple(int(x) for x in FILTER_COLORS["dynamic"])),
                (3, "person", tuple(int(x) for x in FILTER_COLORS["person"])),
                (4, "hollow", tuple(int(x) for x in FILTER_COLORS["hollow"])),
                (5, "map region", tuple(int(x) for x in FILTER_COLORS["map_region"])),
            ]),
            static=True,
        )

        self.recording = rr.get_data_recording()
        async_cfg = rerun_cfg.get("async", {})
        self.async_enabled = bool(async_cfg.get("enabled", True))
        self.flush_each_frame = bool(async_cfg.get("flush_each_frame", True))
        self.shutdown_timeout = float(async_cfg.get("shutdown_timeout_sec", 1.0))
        self._queue: Queue | None = None
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        if self.async_enabled:
            queue_size = max(1, int(async_cfg.get("queue_size", 1)))
            self._queue = Queue(maxsize=queue_size)
            self._stop_event = threading.Event()
            self._worker = threading.Thread(
                target=self._run_worker,
                name="rerun-visualizer",
                daemon=True,
            )
            self._worker.start()

    @staticmethod
    def _color(index: int) -> np.ndarray:
        return PALETTE[index % len(PALETTE)]

    def _box_overlay(
        self, rgb: np.ndarray, boxes: np.ndarray, scores: np.ndarray,
        person_labels: bool = False,
    ):
        image = rgb.copy()
        thickness = int(self.cfg.get("bbox_thickness", 2))
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = float(self.cfg.get("label_scale", 0.5))
        for index, (box, score) in enumerate(zip(boxes, scores)):
            color = tuple(int(x) for x in self._color(index))
            x1, y1, x2, y2 = np.rint(box).astype(int)
            x1 = int(np.clip(x1, 0, image.shape[1] - 1))
            x2 = int(np.clip(x2, 0, image.shape[1] - 1))
            y1 = int(np.clip(y1, 0, image.shape[0] - 1))
            y2 = int(np.clip(y2, 0, image.shape[0] - 1))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
            label = (
                f"person {float(score):.2f}"
                if person_labels else f"#{index + 1} {float(score):.2f}"
            )
            (text_w, text_h), baseline = cv2.getTextSize(label, font, scale, 1)
            pad = 3
            label_x = min(x1, max(0, image.shape[1] - text_w - 2 * pad))
            if y1 >= text_h + baseline + 2 * pad:
                bottom = y1 - 1
                top = bottom - text_h - baseline - 2 * pad
            else:
                top = y1 + 1
                bottom = min(image.shape[0] - 1, top + text_h + baseline + 2 * pad)
            cv2.rectangle(
                image, (label_x, top),
                (min(image.shape[1] - 1, label_x + text_w + 2 * pad), bottom),
                color, -1,
            )
            cv2.putText(
                image, label, (label_x + pad, bottom - baseline - pad), font,
                scale, (0, 0, 0), 1, cv2.LINE_AA,
            )
        return image

    def _mask_overlay(self, rgb: np.ndarray, masks: np.ndarray, scores: np.ndarray, color_indices=None):
        image = rgb.copy()
        palette_indices = np.arange(len(masks)) if color_indices is None else np.asarray(color_indices)
        alpha = float(self.cfg.get("mask_alpha", 0.45))
        if getattr(self, '_mask_blend_alpha', None) != alpha:
            # RGB and palette channels are bytes. Evaluate the original float32
            # blend once for all 256 channel values instead of for every pixel.
            self._mask_blend_lut = np.clip(
                np.arange(256, dtype=np.float32)[None, :, None] * (1.0-alpha)
                + PALETTE[:, None, :].astype(np.float32) * alpha, 0, 255,
            ).astype(np.uint8)
            self._mask_blend_alpha = alpha
        draw_boundaries = bool(self.cfg.get("mask_boundaries", False))
        order = np.argsort(scores) if len(scores) == len(masks) else np.arange(len(masks))

        # Blend from the original RGB for every mask, so the highest-confidence
        # mask wins even at overlaps. Byte LUTs and cropped OpenCV copies avoid
        # full-frame float arrays and repeated NumPy boolean RGB gathers.
        boundary_labels = (
            np.full(rgb.shape[:2], -1, dtype=np.int16)
            if draw_boundaries else None
        )
        for index in order:
            mask = np.asarray(masks[index], dtype=bool)
            if mask.shape != rgb.shape[:2]:
                continue
            mask_bytes = mask.view(np.uint8)
            left, top, width, height = cv2.boundingRect(mask_bytes)
            if not width or not height:
                continue
            roi = (slice(top, top+height), slice(left, left+width))
            color = int(palette_indices[index]) % len(PALETTE)
            blended = cv2.LUT(rgb[roi], self._mask_blend_lut[color].reshape(256, 1, 3))
            cv2.copyTo(blended, mask_bytes[roi], image[roi])
            if draw_boundaries:
                boundary = cv2.morphologyEx(
                    mask_bytes, cv2.MORPH_GRADIENT,
                    np.ones((3, 3), np.uint8),
                ).astype(bool)
                boundary_labels[boundary] = int(index)
        if boundary_labels is not None:
            valid_boundaries = boundary_labels >= 0
            image[valid_boundaries] = PALETTE[
                palette_indices[boundary_labels[valid_boundaries]] % len(PALETTE)
            ]
        return image

    def _global_validation_overlay(self, rgb: np.ndarray, validation: dict | None):
        if validation is None or not len(validation["ids"]):
            return rgb.copy()
        ids, boxes = validation["ids"], validation["boxes"]
        image = self._mask_overlay(rgb, validation["masks"], validation["scores"], color_indices=ids)
        height, width = rgb.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = float(self.cfg.get("label_scale", .5))
        thickness = int(self.cfg.get("bbox_thickness", 2))
        for gid, box in zip(ids, boxes):
            color = tuple(int(v) for v in self._color(int(gid)))
            x1, y1, x2, y2 = np.rint(box).astype(int)
            x1, x2 = np.clip([x1, x2], 0, width-1)
            y1, y2 = np.clip([y1, y2], 0, height-1)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)
            label = f"G{int(gid)}"
            (tw, th), baseline = cv2.getTextSize(label, font, scale, 1)
            left = max(0, min(x1, width-tw-6))
            top = max(0, min(y1-th-baseline-6, height-th-baseline-6))
            cv2.rectangle(image, (left, top), (left+tw+6, top+th+baseline+6), color, -1)
            cv2.putText(image, label, (left+3, top+th+3), font, scale, (0,0,0), 1, cv2.LINE_AA)
        return image

    def _instance_masks(self, masks: np.ndarray, height: int, width: int):
        image = np.zeros((height, width, 3), dtype=np.uint8)
        for index, mask in enumerate(masks):
            if mask.shape == (height, width):
                image[mask.astype(bool)] = self._color(index)
        return image

    @staticmethod
    def _excluded_masks(
        masks: np.ndarray, person: np.ndarray, dynamic: np.ndarray,
        floor: np.ndarray, hollow: np.ndarray, height: int, width: int,
        map_region: np.ndarray | None = None,
    ) -> np.ndarray:
        image = np.zeros((height, width), dtype=np.uint8)
        # Paint low-to-high priority. A person classification always wins over
        # dynamic (and floor) both for the same box and overlapping masks.
        for flags, class_id in (
            (map_region, 5), (hollow, 4), (floor, 1), (dynamic, 2), (person, 3)
        ):
            if flags is None:
                continue
            # Iterating indices avoids copying the entire selected mask stack.
            for index in np.flatnonzero(flags):
                mask = masks[index]
                if mask.shape == (height, width):
                    image[np.asarray(mask, dtype=bool)] = class_id
        return image

    def _world_geometry(
        self, frame, filtered_depth: np.ndarray, corners_camera: np.ndarray,
        filtered_corners: np.ndarray, filtered_indices: np.ndarray,
        masks: np.ndarray,
        log_points: bool, log_boxes: bool, log_filtered_boxes: bool,
        *, frame_geometry: FrameGeometry | None = None,
        mask_scores: np.ndarray | None = None,
        cubify_boxes: np.ndarray | None = None,
        sam2_prompt_boxes: np.ndarray | None = None,
    ):
        rr = self.rr
        # Share the depth projection between the full scene and object clouds.
        # Filtered geometry updates together, independently of the full-scene
        # pointcloud stream's enable flag and frame rate.
        if log_points or log_filtered_boxes:
            stride = max(1, int(self.cfg.get("point_stride", 4)))
            minimum = float(self.cfg.get("min_depth_m", 0.1))
            maximum = float(self.cfg.get("max_depth_m", 7.0))
            if frame_geometry is None:
                # Compatibility for standalone visualizer callers. The main
                # pipeline always supplies the pre-Cubify shared projection.
                frame_geometry = FrameGeometry.from_depth(filtered_depth, frame.K, frame.T_map_camera)
            valid = frame_geometry.valid_depth(stride, minimum, maximum)
            world = frame_geometry.world[::stride, ::stride][valid]
            if log_points:
                if len(world):
                    colors = frame.rgb[::stride, ::stride][valid]
                    rr.log("/world/all/points", rr.Points3D(world, colors=colors))
                else:
                    rr.log("/world/all/points", rr.Clear(recursive=False))

            if log_filtered_boxes:
                object_points = []
                object_colors = []
                for index, mask in zip(filtered_indices, masks):
                    if mask.shape != filtered_depth.shape:
                        continue
                    # The mask and box share the original detection index,
                    # even when earlier detections have been filtered out.
                    selected = mask[::stride, ::stride].astype(bool)[valid]
                    points = world[selected]
                    if len(points):
                        object_points.append(points)
                        object_colors.append(np.broadcast_to(
                            self._color(int(index)), (len(points), 3)
                        ))
                if object_points:
                    rr.log(
                        "/world/filtered/points",
                        rr.Points3D(
                            np.concatenate(object_points),
                            colors=np.concatenate(object_colors),
                        ),
                    )
                else:
                    rr.log("/world/filtered/points", rr.Clear(recursive=False))

        def log_boxes_entity(path, box_corners, color_indices):
            indices = np.asarray(color_indices, dtype=np.int32)
            metadata_path = ("/detections/all_boxes" if path == "/world/all/boxes"
                             else "/detections/filtered_boxes")
            if len(indices):
                world = box_corners @ frame.T_map_camera[:3, :3].T + frame.T_map_camera[:3, 3]
                iou_scores = (np.asarray(mask_scores)[indices] if mask_scores is not None
                              else np.full(len(indices), np.nan, dtype=np.float32))
                labels = [f"#{int(index) + 1} | iou_scores={float(score):.6f}"
                          for index, score in zip(indices, iou_scores)]
                metadata = dict(object_id=indices + 1, iou_scores=iou_scores)
                if cubify_boxes is not None:
                    metadata["cubify_bbox_2d"] = np.asarray(cubify_boxes)[indices].tolist()
                if sam2_prompt_boxes is not None:
                    metadata["sam2_bbox_2d"] = np.asarray(sam2_prompt_boxes)[indices].tolist()
                rr.log(metadata_path, rr.AnyValues(**metadata))
                # Rerun 0.31's tooltip only lists <=3 per-instance components.
                # Keep strips/colors/labels here; extra fields live elsewhere.
                # Label visibility is a view default, not a logged component.
                rr.log(
                    path,
                    rr.LineStrips3D(
                        world[:, BOX_WALK],
                        colors=np.asarray([self._color(int(i)) for i in indices]),
                        labels=labels,
                    ),
                )
            else:
                # Empty batches clear the three fields without introducing
                # Clear components that could also collapse single-box tips.
                rr.log(path, rr.LineStrips3D([], colors=[], labels=[]))
                rr.log(metadata_path, rr.Clear(recursive=False))

        # Stable batched entities avoid scene-tree churn and preserve original
        # colors in the filtered view by carrying the pre-filter box indices.
        if log_boxes:
            log_boxes_entity(
                "/world/all/boxes", corners_camera,
                np.arange(len(corners_camera), dtype=np.int32),
            )
        if log_filtered_boxes:
            log_boxes_entity(
                "/world/filtered/boxes", filtered_corners, filtered_indices,
            )

    def _stream_due(self, name: str, frame_index: int) -> bool:
        if name == "dinov3_pca":
            return (bool(self.dinov3_cfg.get("enabled", False))
                    and frame_index % max(1, int(self.dinov3_cfg.get("every_n_frames", 1))) == 0)
        if not bool(self.streams.get(name, name != "sam2_raw_masks")):
            return False
        every = max(1, int(self.rates.get(name, 1)))
        return frame_index % every == 0

    def _timing_document(self, task: dict) -> str:
        timings_ms = task["timings_ms"]

        def value(name: str) -> str:
            timing = timings_ms.get(name)
            return "N/A" if timing is None else f"{timing:.1f} ms"

        text_cfg = self.cfg.get("timing_text", {})
        column_width = max(1, int(text_cfg.get("column_width", 28)))
        columns_per_row = max(1, int(text_cfg.get("columns_per_row", 4)))

        def row(fields: list[tuple[str, str]]) -> str:
            return "    ".join(
                f"{name}: {field_value}".ljust(column_width)
                for name, field_value in fields
            ).rstrip()

        def rows(fields: list[tuple[str, str]]) -> list[str]:
            return [
                row(fields[start:start + columns_per_row])
                for start in range(0, len(fields), columns_per_row)
            ]

        status_fields = [
            ("frame", str(task["frame"].frame_id)),
            ("boxes", str(len(task["boxes"]))),
            ("kept", str(len(task["filtered_corners"]))),
            ("removed", str(len(task["boxes"]) - len(task["filtered_corners"]))),
            ("removed_person", str(np.count_nonzero(task["filter_person"]))),
            ("removed_dynamic", str(np.count_nonzero(task["filter_dynamic"]))),
            ("removed_floor", str(np.count_nonzero(task["filter_floor"]))),
            ("removed_hollow", str(np.count_nonzero(task["filter_hollow"]))),
            ("removed_map_region", str(np.count_nonzero(task.get("filter_map_region")))),
            ("merged_boxes", str(task.get("merged_boxes", 0))),
            ("removed_relations", str(task.get("relation_rejected", 0))),
            ("masks", str(len(task["masks"]))),
            ("mask_refine_removed", str(task.get("mask_refine_removed", 0))),
            ("mask_refine_skipped", str(task.get("mask_refine_skipped", 0))),
            ("persons", str(len(task["person_boxes"]))),
            ("nvblox", "yes" if task["dynamic_mask"] is not None else "unavailable"),
            ("rerun_submitted", str(self.submitted)),
            ("rerun_logged", str(self.logged)),
            ("rerun_dropped", str(self.dropped)),
        ]
        timing_fields = [
            ("depth", value("depth")),
            ("sam2_encoder", value("sam2_encoder")),
            ("global_project", value("global_project")),
            ("global_sam2", value("global_sam2")),
            ("global_textregion", value("global_textregion")),
            ("global_evidence", value("global_evidence")),
            ("global_check_total", value("global_check")),
            ("instance_registration", value("instance_registration")),
            ("depth_edge_filter", value("depth_edge_filter")),
            ("projection", value("projection")),
            ("sam2_box_prompt", value("sam2_box_prompt")),
            ("cubify", value("cubify")),
            ("yolo", value("yolo")),
            ("sam2_detection", value("sam2")),
            ("bbox_position_refine", value("bbox_position_refine")),
            ("mask_refine", value("mask_refine")),
            ("dinov3", value("dinov3")),
            ("dinov3_pca", value("dinov3_pca")),
            ("siglip2", value("siglip2")),
            ("textregion", value("textregion")),
            ("person_filter", value("person_filter")),
            ("dynamic_filter", value("dynamic_filter")),
            ("floor_filter", value("floor_filter")),
            ("hollow_filter", value("hollow_filter")),
            ("map_region_filter", value("map_region_filter")),
            ("region_relations", value("region_relations")),
            ("process_recording_submit", value("process_recording_submit")),
            ("nvblox_process", value("nvblox_process")),
            ("nvblox_e2e", value("nvblox_e2e")),
            ("mask_wait", value("mask_wait")),
            ("rerun", value("rerun")),
            ("total", value("total")),
        ]
        return "\n".join([
            "### Current frame",
            "",
            "```text",
            *rows(status_fields),
            "",
            *rows(timing_fields),
            "```",
        ])

    def _log_detection_data(self, task: dict) -> None:
        """Retain source and actual prompt boxes as structured Rerun data."""
        rr = self.rr
        boxes = task["boxes"]
        if not len(boxes):
            rr.log("/detections", rr.Clear(recursive=True))
            return
        ids = np.arange(1, len(boxes) + 1, dtype=np.int32)
        rr.log("/detections/cubify",
               rr.Boxes2D(mins=boxes[:, :2], sizes=boxes[:, 2:] - boxes[:, :2]),
               rr.AnyValues(object_id=ids, cubify_scores=task["box_scores"]))
        prompts = task.get("sam2_prompts")
        prompt_boxes = boxes if prompts is None else prompts.boxes
        metadata = dict(object_id=ids, iou_scores=task["mask_scores"])
        if prompts is not None:
            metadata.update(tightened=prompts.tightened, inside_points=prompts.inside_points,
                            fallback_reason=prompts.fallback_reasons,
                            prompt_corners_camera=prompts.corners_camera.reshape(len(boxes), -1).tolist())
            projected_boxes = getattr(prompts, "projected_boxes", None)
            if projected_boxes is not None:
                metadata["projected_bbox_2d"] = projected_boxes.tolist()
        rr.log("/detections/sam2",
               rr.Boxes2D(mins=prompt_boxes[:, :2], sizes=prompt_boxes[:, 2:] - prompt_boxes[:, :2]),
               rr.AnyValues(**metadata))

    def _log_global_reference_clouds(self, clouds):
        clouds = clouds or []
        # Registry snapshots own immutable arrays and identify the selected
        # reference. Rerun keeps the last value on each timeline, so unchanged
        # surfaces need no repeated concatenation, Arrow conversion or upload.
        # Legacy callers without reference IDs still publish every invocation.
        signature = (tuple((cloud['global_id'], cloud['reference_id']) for cloud in clouds)
                     if all('reference_id' in cloud for cloud in clouds) else None)
        if signature is not None and signature == self._global_cloud_signature:
            return
        positions, colors = [], []
        for cloud in clouds:
            points = cloud["points"]
            if not len(points):
                continue
            positions.append(points)
            rgb = cloud["rgb"]
            colors.append(rgb if rgb is not None else
                          np.tile(self._color(cloud["global_id"]), (len(points), 1)))
        path = "/world/globals/points"
        if positions:
            self.rr.log(path, self.rr.Points3D(np.concatenate(positions), colors=np.concatenate(colors)))
        else:
            self.rr.log(path, self.rr.Clear(recursive=False))
        self._global_cloud_signature = signature

    @staticmethod
    def _global_instance_label(item, check):
        """The native hover preview is single-line: keep it short and ASCII-only."""
        label = f"G{item['id']} {item['state']}/{item['visibility']}"
        if check is None:
            return label + " check=not_checked"
        thresholds = check.get('thresholds', {})

        def metric(short_name, value_name, threshold_name):
            value, threshold = check.get(value_name), thresholds.get(threshold_name)
            value_text = 'N/A' if value is None else f'{value:.3f}'
            threshold_text = 'N/A' if threshold is None else f'{threshold:.3f}'
            return f'{short_name}={value_text}/{threshold_text}'

        return (label + f" {check['decision']} | "
                + metric('n', 'nearer_ratio', 'occlusion_ratio') + ' '
                + metric('s', 'remaining_same_ratio', 'presence_ratio') + ' '
                + metric('f', 'remaining_farther_ratio', 'absence_ratio')
                + f" reason={check['reason']}")

    @staticmethod
    def _global_instance_details(item, check):
        """Full multiline diagnostics for a TextDocumentView, not an Arrow tooltip."""
        label = f"G{item['id']} {item['state']} / {item['visibility']}"
        if check is None:
            return label + "\ncheck=not_checked"
        label += f"\ncheck={check['decision']} ({check['reason']})"
        thresholds = check.get('thresholds', {})

        def comparison(name, value, threshold_name, operator='>=', integer=False):
            threshold = thresholds.get(threshold_name)
            value_text = 'N/A' if value is None else str(int(value)) if integer else f'{value:.3f}'
            if threshold is None:
                return f'{name}={value_text} (threshold=N/A)'
            threshold_text = str(int(threshold)) if integer else f'{threshold:.3f}'
            if value is None:
                return f'{name}=N/A ({operator}{threshold_text})'
            passed = (value < threshold if operator == '<' else
                      value > threshold if operator == '>' else value >= threshold)
            return f"{name}={value_text} {operator}{threshold_text} [{'yes' if passed else 'no'}]"

        lines = [label,
            comparison('depth_comparable', check.get('depth_comparable_points'), 'min_comparable_points', integer=True),
            comparison('depth_comparable_fraction', check.get('depth_comparable_fraction'), 'min_comparable_fraction'),
            comparison('depth_large_diff_ratio', check.get('depth_large_diff_ratio'), 'max_large_diff_ratio'),
            comparison('near_all', check.get('nearer_ratio'), 'occlusion_ratio', '>'),
            comparison('near_fallback', check.get('nearer_ratio'), 'occlusion_fallback_ratio'),
            comparison('same_rem', check.get('remaining_same_ratio'), 'presence_ratio'),
            comparison('far_rem', check.get('remaining_farther_ratio'), 'absence_ratio'),
            comparison('sam_presence', check.get('sam_score'), 'presence_min_sam_score'),
            comparison('sam_absence', check.get('sam_score'), 'absence_min_sam_score'),
            comparison('sim', check.get('similarity'), 'presence_similarity'),
            comparison('sim_absence', check.get('similarity'), 'absence_similarity', '<'),
            comparison('mask_rem', check.get('remaining_mask_ratio'), 'presence_ratio'),
            f"projected={check.get('projected_points') if check.get('projected_points') is not None else 'N/A'}",
            comparison('valid', check.get('valid_points'), 'min_depth_points', integer=True),
            comparison('valid_fraction', check.get('valid_fraction'), 'min_valid_fraction'),
            comparison('cells_all', check.get('support_cells'), 'min_support_cells', integer=True),
            comparison('remaining', check.get('remaining_points'), 'min_remaining_points', integer=True),
            comparison('cells_rem', check.get('remaining_support_cells'), 'min_remaining_support_cells', integer=True),
            comparison('negative_checks', item.get('negative_count', 0), 'absence_checks', integer=True),
            comparison('absent_frames', item.get('absent_frames', 0), 'delete_after_absent_frames', integer=True)]
        if thresholds.get('presence_color_enabled', False):
            lines.extend([
                comparison('same_rem_color_path', check.get('remaining_same_ratio'), 'presence_color_ratio'),
                comparison('color_match_ratio', check.get('color_match_ratio'), 'presence_color_match_ratio'),
                f"color_points={check.get('color_match_points')}/{check.get('color_compared_points')}",
                f"color_mean_delta_e={check.get('color_mean_delta_e')} per_point_limit={thresholds.get('presence_color_max_delta_e')}"])
        if check.get('depth_joint_checked', False):
            lines.append(f"joint_clearance_reason={check.get('depth_joint_reason')}")
        joint = check.get('joint_evidence', {})
        if joint:
            lines.append(f"initial_check={joint.get('initial_decision')} ({joint.get('initial_reason')}) negative_rescued={joint.get('negative_rescued', False)}")
        if check.get('depth_joint_farther_ratio') is not None:
            lines.extend([
                comparison('joint_near', check.get('depth_joint_nearer_ratio'), 'occlusion_fallback_ratio', '<'),
                comparison('raw_far_shared', check.get('depth_raw_farther_ratio'), 'absence_ratio'),
                comparison('filtered_far_shared', check.get('depth_filtered_farther_ratio'), 'absence_ratio'),
                comparison('joint_far', check['depth_joint_farther_ratio'], 'absence_ratio'),
                comparison('joint_far_points', check.get('depth_joint_farther_points'), 'min_remaining_points', integer=True),
                comparison('joint_far_cells', check.get('depth_joint_support_cells'), 'min_remaining_support_cells', integer=True),
                f"joint_clearance={check.get('depth_joint_clearance', False)} learning_blocked={check.get('depth_learning_blocked', False)}"])
        return '\n'.join(lines)

    @staticmethod
    def _global_check_document(snapshot):
        if snapshot is None:
            return 'Global instance checks\nNo tracking snapshot for this frame.'
        checks = {check['global_id']: check for check in snapshot.get('checks', [])}
        sections = ['Global instance checks',
                    f"frame={snapshot['frame_id']} globals={len(snapshot['globals'])}",
                    'Hover: n=near_all, s=same_remaining, f=farther_remaining; value/threshold.',
                    'near_all > upper: directly occluded; >= fallback: failed attempt becomes occluded.']
        if snapshot.get('deleted_global_ids'):
            sections.append('Deleted this frame: ' + ', '.join(f'G{gid}' for gid in snapshot['deleted_global_ids']))
        for item in sorted(snapshot['globals'], key=lambda item: item['id']):
            sections.append(RerunVisualizer._global_instance_details(item, checks.get(item['id'])))
        if not snapshot['globals']:
            sections.append('No global instances in this frame.')
        return '\n\n'.join(sections)

    def _log_task(self, task: dict, include_timings: bool = True) -> None:
        rr = self.rr
        frame = task["frame"]
        active = task["active"]
        jpeg_quality = int(self.cfg.get("jpeg_quality", 85))

        rr.set_time("frame", sequence=frame.frame_id)
        rr.set_time("capture_time", timestamp=frame.timestamp_ns / 1e9)
        if active.get("global_instances_3d", False):
            self._log_global_reference_clouds(task.get("global_reference_clouds"))
        snapshot = task.get("tracking_snapshot")
        if active.get('global_checks', False):
            rr.log('/instances/check_details', rr.TextDocument(
                self._global_check_document(snapshot), media_type='text/plain'))
        if snapshot is not None and any(active.get(name, False) for name in
                                        ("candidate_instances_3d", "global_instances_3d")):
            checks = {check['global_id']: check for check in snapshot.get('checks', [])}
            for kind, prefix, stream in (("candidates", "C", "candidate_instances_3d"),
                                         ("globals", "G", "global_instances_3d")):
                if not active.get(stream, False):
                    continue
                items = snapshot[kind]
                path = f"/world/{kind}/boxes"
                if items:
                    corners = np.asarray([item["corners"] for item in items], dtype=np.float32)
                    colors = [([110,110,110] if item.get("state") == "absent" else
                               [240,185,50] if prefix == "C" else self._color(item["id"]))
                              for item in items]
                    labels = [(f"C{item['id']} support={item['supports']}" if prefix == "C" else
                               self._global_instance_label(item, checks.get(item['id']))) for item in items]
                    rr.log(path, rr.LineStrips3D(corners[:, BOX_WALK], colors=colors, labels=labels))
                else:
                    rr.log(path, rr.LineStrips3D([], colors=[], labels=[]))
            rr.log("/instances/state", rr.TextDocument(json.dumps(snapshot, ensure_ascii=False),
                                                       media_type="text/plain"))
        if (active.get("sam2_boxes_2d", False) or active.get("sam2_raw_masks", False)
                or any(active[name] for name in ("cubify_2d", "sam2_masks", "boxes_3d", "filtered_boxes_3d"))):
            self._log_detection_data(task)
        for stream in ("dinov3_pca",):
            if active.get(stream, False):
                image = task.get(f"{stream}_rgb")
                if image is not None:
                    rr.log(f"/camera/{stream}", rr.Image(image))
                else:
                    rr.log(f"/camera/{stream}", rr.Clear(recursive=False))
        if active["rgb"]:
            rr.log(
                "/camera/rgb",
                rr.Image(frame.rgb).compress(jpeg_quality=jpeg_quality),
            )
        if active["raw_depth"]:
            rr.log(
                "/camera/depth_raw",
                rr.DepthImage(frame.depth_m, meter=1.0, colormap="turbo"),
            )
        if active["refined_depth"]:
            rr.log(
                "/camera/depth_refined",
                rr.DepthImage(task["refined_depth"], meter=1.0, colormap="turbo"),
            )
        if active["depth_difference"] and task.get("depth_difference") is not None:
            rr.log("/camera/depth_difference", rr.DepthImage(
                task["depth_difference"], meter=1.0, colormap="turbo"))
        if active["filtered_depth"]:
            rr.log(
                "/camera/depth_filtered",
                rr.DepthImage(task["filtered_depth"], meter=1.0, colormap="turbo"),
            )
        if active["cubify_2d"]:
            rr.log(
                "/camera/cubify",
                rr.Image(self._box_overlay(
                    frame.rgb, task["boxes"], task["box_scores"]
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active.get("sam2_boxes_2d", False):
            prompts = task.get("sam2_prompts")
            prompt_boxes = task["boxes"] if prompts is None else prompts.boxes
            rr.log(
                "/camera/sam2_boxes",
                rr.Image(self._box_overlay(
                    frame.rgb, prompt_boxes, task["box_scores"]
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active.get("global_validation_2d", False):
            rr.log(
                "/camera/global_validation",
                rr.Image(self._global_validation_overlay(
                    frame.rgb, task.get("global_validation")
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active["sam2_masks"]:
            rr.log(
                "/camera/sam2",
                rr.Image(self._mask_overlay(
                    frame.rgb, task["masks"], task["mask_scores"]
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active.get("sam2_raw_masks", False):
            rr.log(
                "/camera/sam2_raw",
                rr.Image(self._mask_overlay(
                    frame.rgb, task["raw_masks"], task["mask_scores"]
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active["person_boxes_2d"]:
            rr.log(
                "/camera/person_boxes",
                rr.Image(self._box_overlay(
                    frame.rgb, task["person_boxes"], task["person_scores"],
                    person_labels=True,
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active["person_masks"]:
            rr.log(
                "/camera/person_masks",
                rr.Image(self._instance_masks(
                    task["person_masks"], *frame.rgb.shape[:2]
                )).compress(jpeg_quality=jpeg_quality),
            )
        if active["excluded_masks"]:
            rr.log(
                "/camera/excluded_masks",
                rr.SegmentationImage(self._excluded_masks(
                    task["masks"], task["filter_person"],
                    task["filter_dynamic"], task["filter_floor"],
                    task["filter_hollow"],
                    *frame.rgb.shape[:2],
                    map_region=task.get("filter_map_region"),
                )),
            )
        if active["nvblox_mask"]:
            dynamic_mask = task["dynamic_mask"]
            if dynamic_mask is not None and dynamic_mask.shape == frame.depth_m.shape:
                rr.log(
                    "/camera/nvblox",
                    rr.Image(dynamic_mask).compress(jpeg_quality=jpeg_quality),
                )
            else:
                rr.log("/camera/nvblox", rr.Clear(recursive=False))
        if (
            active["pointcloud"] or active["boxes_3d"]
            or active["filtered_boxes_3d"]
        ):
            self._world_geometry(
                frame, task["filtered_depth"], task["corners_camera"],
                task["filtered_corners"], task["filtered_indices"],
                task["object_masks"],
                active["pointcloud"], active["boxes_3d"],
                active["filtered_boxes_3d"],
                frame_geometry=task.get("frame_geometry"),
                mask_scores=task["mask_scores"], cubify_boxes=task["boxes"],
                sam2_prompt_boxes=(task["sam2_prompts"].boxes if task.get("sam2_prompts") is not None else None),
            )
        if include_timings and active["timings"]:
            rr.log(
                "/metrics/timings",
                rr.TextDocument(
                    self._timing_document(task), media_type="text/markdown"
                ),
            )

    def _run_worker(self) -> None:
        assert self._queue is not None
        assert self._stop_event is not None
        while not self._stop_event.is_set():
            try:
                task = self._queue.get(timeout=0.1)
            except Empty:
                continue
            if task is None:
                self._queue.task_done()
                break
            task["ready"].wait()
            try:
                self._log_task(task)
                if self.flush_each_frame:
                    self.recording.flush()
                self.logged += 1
            except Exception as exc:
                print(f"[rerun] visualization worker error: {exc}", flush=True)
            finally:
                self._queue.task_done()

    def _submit_latest(self, task: dict) -> None:
        assert self._queue is not None
        while True:
            try:
                self._queue.put_nowait(task)
                return
            except Full:
                try:
                    self._queue.get_nowait()
                except Empty:
                    continue
                else:
                    self._queue.task_done()
                    self.dropped += 1

    def log(
        self, frame, refined_depth: np.ndarray, boxes: np.ndarray,
        corners_camera: np.ndarray, box_scores: np.ndarray, masks: np.ndarray,
        mask_scores: np.ndarray, filtered_corners: np.ndarray,
        filtered_indices: np.ndarray, person_boxes: np.ndarray,
        person_scores: np.ndarray, person_masks: np.ndarray,
        filter_person: np.ndarray, filter_dynamic: np.ndarray,
        filter_floor: np.ndarray, filter_hollow: np.ndarray,
        dynamic_mask: np.ndarray | None,
        timings_ms: dict[str, float | None], frame_started: float,
        *, filtered_depth: np.ndarray, depth_difference: np.ndarray | None = None, object_masks: np.ndarray | None = None,
        frame_geometry: FrameGeometry | None = None, sam2_prompts=None,
        raw_masks: np.ndarray | None = None,
        tracking_snapshot: dict | None = None,
        global_validation: dict | None = None,
        global_reference_clouds: list | None = None,
        mask_refine_removed: int = 0, mask_refine_skipped: int = 0,
        merged_boxes: int = 0, relation_rejected: int = 0,
        dinov3_pca_rgb: np.ndarray | None = None,
        filter_map_region: np.ndarray | None = None,
    ) -> tuple[float, float]:
        call_started = time.perf_counter()
        if not self.enabled:
            return 0.0, (time.perf_counter() - frame_started) * 1000.0

        frame_index = self._frame_index
        self._frame_index += 1
        names = (
            "rgb", "raw_depth", "refined_depth", "depth_difference", "filtered_depth", "cubify_2d", "sam2_boxes_2d", "sam2_masks", "sam2_raw_masks",
            "nvblox_mask", "person_boxes_2d", "person_masks",
            "excluded_masks", "pointcloud", "boxes_3d",
            "filtered_boxes_3d", "candidate_instances_3d", "global_instances_3d", "global_checks", "global_validation_2d", "timings", "dinov3_pca",
        )
        task = {
            "frame": frame,
            "refined_depth": refined_depth,
            "depth_difference": depth_difference,
            "filtered_depth": filtered_depth,
            "frame_geometry": frame_geometry,
            "tracking_snapshot": tracking_snapshot,
            "global_reference_clouds": (global_reference_clouds
                                        if self._stream_due("global_instances_3d", frame_index) else None),
            "global_validation": (global_validation if self._stream_due("global_validation_2d", frame_index) else None),
            "sam2_prompts": sam2_prompts,
            "boxes": boxes,
            "corners_camera": corners_camera,
            "box_scores": box_scores,
            "masks": masks,
            "raw_masks": masks if raw_masks is None else raw_masks,
            "mask_refine_removed": mask_refine_removed,
            "mask_refine_skipped": mask_refine_skipped,
            "mask_scores": mask_scores,
            "filtered_corners": filtered_corners,
            "filtered_indices": filtered_indices,
            "object_masks": (masks[filtered_indices] if object_masks is None else object_masks),
            "merged_boxes": merged_boxes,
            "relation_rejected": relation_rejected,
            "dinov3_pca_rgb": dinov3_pca_rgb,
            "person_boxes": person_boxes,
            "person_scores": person_scores,
            "person_masks": person_masks,
            "filter_person": filter_person,
            "filter_dynamic": filter_dynamic,
            "filter_floor": filter_floor,
            "filter_hollow": filter_hollow,
            "filter_map_region": filter_map_region,
            "dynamic_mask": dynamic_mask,
            "timings_ms": dict(timings_ms),
            "active": {
                name: self._stream_due(name, frame_index) for name in names
            },
            "ready": threading.Event(),
        }
        self.submitted += 1
        if self.async_enabled:
            self._submit_latest(task)
            rerun_ms = (time.perf_counter() - call_started) * 1000.0
            total_ms = (time.perf_counter() - frame_started) * 1000.0
            task["timings_ms"].update(rerun=rerun_ms, total=total_ms)
            task["ready"].set()
        else:
            # Synchronous mode is useful for debugging and deterministic saves.
            task["ready"].set()
            self._log_task(task, include_timings=False)
            rerun_ms = (time.perf_counter() - call_started) * 1000.0
            total_ms = (time.perf_counter() - frame_started) * 1000.0
            task["timings_ms"].update(rerun=rerun_ms, total=total_ms)
            if task["active"]["timings"]:
                self.rr.log(
                    "/metrics/timings",
                    self.rr.TextDocument(
                        self._timing_document(task), media_type="text/markdown"
                    ),
                )
            if self.flush_each_frame:
                self.recording.flush()
            self.logged += 1
            rerun_ms = (time.perf_counter() - call_started) * 1000.0
            total_ms = (time.perf_counter() - frame_started) * 1000.0
        return rerun_ms, total_ms

    def stats(self) -> tuple[int, int, int]:
        """Return submitted, fully flushed, and stale-dropped frame counts."""
        return self.submitted, self.logged, self.dropped

    def close(self) -> None:
        if not self.enabled:
            return
        if self.async_enabled and self._stop_event is not None:
            self._stop_event.set()
            if self._queue is not None:
                while True:
                    try:
                        self._queue.get_nowait()
                    except Empty:
                        break
                    else:
                        self._queue.task_done()
                try:
                    self._queue.put_nowait(None)
                except Full:
                    pass
            if self._worker is not None:
                self._worker.join(timeout=self.shutdown_timeout)
        elif self.flush_each_frame:
            self.recording.flush()
