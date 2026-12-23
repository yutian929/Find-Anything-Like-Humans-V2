"""Frame-based integration of instance mapping with the L3 daemon."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, replace
from datetime import datetime
from functools import partial
import logging
from pathlib import Path
from time import monotonic, perf_counter, time_ns
from typing import Sequence

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from falhv2.map_maintainer.object_map.contracts import ObjectBox, ObjectMapUpdate
from falhv2.paths import resolve_path
from falhv2.robot_adapter.models import GridData, RGBDFrame
from falhv2.search_artifacts import export_vector_result

from .config import AppConfig, load_config
from .frontend.observations import collect_observations, mask_cells, select_measured_plane, trim_range_tail
from .frontend.fusion import fuse_observation
from .frontend.rgbd import Camera, Capture
from .mapping.scene_geometry import check_scene
from .mapping.revisit_alignment import RevisitAlignment
from .mapping.shape import axes, box_corners
from .mapping.tracker import MapTracker, TrackerConfig
from .models import Frame
from .semantics.search import LiveSearch
from .semantics import verify
from .semantics.session import EncoderSession
from .storage.map_store import MapProgress, MapStore
from .storage.snapshot import write_json, write_snapshot


_LOG = logging.getLogger(__name__)


class InstanceMapAlgorithm:
    def __init__(self, config: AppConfig, *, output_root="outputs"):
        self.config = config
        self.output_root = resolve_path(output_root)
        tracking = TrackerConfig(**config.tracking)
        if tracking.semantic_weight and not config.textregion.enabled:
            raise ValueError("tracking.semantic_weight requires textregion.enabled")
        self.tracker = MapTracker(tracking)
        self.alignment = RevisitAlignment() if config.align_revisits else None
        search = config.search
        live_queries = search.viser_enabled or search.http_enabled or search.vector_api_port is not None
        prepare_queries = (live_queries and search.verify_matches and not config.textregion_detail.enabled
                           and Path(config.textregion.model).name == verify.MODEL)
        self.encoder = (EncoderSession(config.textregion, config.textregion_detail, prepare_queries=prepare_queries)
                        if config.textregion.enabled else None)
        self.feature_setup = {
            name: {**asdict(options), "model": str(options.model)} if options.enabled else None
            for name, options in (("textregion", config.textregion),
                                  ("textregion_detail", config.textregion_detail))
        }
        self.progress = None
        self.store = None
        self.frontend = None
        self.search = None
        self.rerun = None
        self.output = None
        self.next_publish = 0.0
        self.completed = 0
        self.events = Counter()
        self.input_overwrites = 0
        self.replaying = False
        self._geometry_worker = None

    def report_input_overwrites(self, count: int) -> None:
        self.input_overwrites = count

    def __enter__(self):
        config = self.config
        database = config.map_database
        run_name = datetime.now().strftime("live_%Y%m%d_%H%M%S_%f")
        self.output = config.live.output_root / run_name
        with ExitStack() as stack:
            if (self.encoder is not None and config.frontend.get("overlap_observations", False)
                    and str(config.textregion.device).startswith("cuda")):
                self._geometry_worker = stack.enter_context(
                    ThreadPoolExecutor(max_workers=1, thread_name_prefix="instance-geometry"))
            if config.blas_threads is not None:
                stack.enter_context(threadpool_limits(limits=config.blas_threads, user_api="blas"))
            if database.enabled and database.checkpoint_interval_s > 0:
                path = database.path
                path.parent.mkdir(parents=True, exist_ok=True)
                resume = path.is_file()
                signature = {
                    name: {key: value for key, value in options.items()
                           if key not in {"device", "dtype", "every"}}
                    for name, options in self.feature_setup.items() if options is not None
                }
                self.store = stack.enter_context(MapStore(
                    path, database.checkpoint_interval_s, signature, resume=resume,
                ))
                if resume:
                    self.progress = self.store.restore(self.tracker)
                _LOG.info("Instance map database %s", path)

            if self.frontend is None:
                started = perf_counter()
                print("[mapping] Loading and warming RGB and enabled semantic models", flush=True)
                from .frontend.pipeline import InstancePipeline

                self.frontend = InstancePipeline.prepare(config.frontend, self.encoder)
                print(f"[mapping] Warmup complete in {perf_counter() - started:.2f}s. "
                      "LingBot will load on first use of each depth resolution.", flush=True)

            search = config.search
            vector_api_enabled = self.encoder is not None and search.vector_api_port is not None
            if search.viser_enabled or search.http_enabled or vector_api_enabled:
                self.search = LiveSearch(self.encoder, verify_matches=search.verify_matches,
                                         use_label_vectors=search.use_label_vectors)
                if (self.store and self.encoder and search.bilingual_check
                        and (search.verify_bottle_crops or search.verify_object_crops) and self.search.verification):
                    from .semantics.crop_check import CropCheck
                    self.search.crop_check = CropCheck(self.encoder, self.store.read_evidence,
                                                       verify_bottles=search.verify_bottle_crops,
                                                       verify_objects=search.verify_object_crops)
                self.search.publish(self.tracker, load_geometry=search.viser_enabled)
            if search.http_enabled or vector_api_enabled:
                from .debug.http import serve_api

                if search.http_enabled:
                    stack.enter_context(serve_api(self.search, search.host, search.api_port, settings=search))
                if vector_api_enabled:
                    read_evidence = self.store.read_evidence if self.store is not None else _no_evidence
                    exporter = partial(export_vector_result, self.output_root, read_evidence)
                    stack.enter_context(serve_api(
                        self.search, "127.0.0.1", search.vector_api_port, settings=search, vector_query=True, exporter=exporter,
                        frame_detector=None if self.replaying else self.frontend.detector,
                    ))
            if search.viser_enabled:
                from .debug.search_viewer import open_search

                stack.enter_context(open_search(self.search, search, live=True))

            if config.rerun.mode != "off":
                from .debug.live_rerun import LiveRerun

                if config.rerun.mode == "save":
                    self.output.mkdir(parents=True, exist_ok=True)
                visualizer = LiveRerun(self.output / "scene.rrd", options=config.rerun, views=config.visualization)
                if config.rerun.mode == "connect":
                    from .debug.async_rerun import AsyncRerun

                    visualizer = AsyncRerun(visualizer)
                self.rerun = stack.enter_context(visualizer)
            self.resources = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        with self.resources:
            if self.progress is None or self.tracker._last_stamp_ns != self.progress.stamp_ns:
                return
            self.flush_checkpoint()
            if self.config.live.save_snapshot and self.completed:
                self.output.mkdir(parents=True, exist_ok=True)
                write_snapshot(self.output, self.tracker)
                write_json(self.output / "summary.json", {
                    "source": "FALHv2 L2 rgbd.pose", "frames": self.completed,
                    "events": dict(self.events), "tracking": asdict(self.tracker.config),
                    **self.feature_setup,
                })

    def flush_checkpoint(self):
        if self.store is not None and self.progress is not None:
            self.store.save(self.tracker, self.progress, changed_tracks=(), final=True)

    def on_idle(self):
        if self.store is not None:
            self.store.save(self.tracker, self.progress, changed_tracks=())

    def _collect_geometry(self, capture, result):
        started = perf_counter()
        observations, packed = collect_observations(capture, result)
        depth = self.config.frontend["depth"]
        hint = getattr(result, "depth_hint", None)
        if not depth["repaired"] or (depth.get("fuse_observations") and depth["raw"]):
            origin = capture.camera.target_from_camera[:3, 3]
            observations = [select_measured_plane(obs, origin) for obs in observations]
        if hint is not None:
            observations = [trim_range_tail(obs, capture.camera.target_from_camera[:3, 3], capture.raw_depth_m, hint)
                            for obs in observations]
            observations = [
                fuse_observation(obs, capture.raw_depth_m, hint, result.masks[obs.local_id-1],
                                 result.person_mask, result.rgb, capture.camera.K, capture.camera.target_from_camera,
                                 (depth["min_m"], depth["max_m"]))
                for obs in observations
            ]
        tracking = self.tracker.config
        cells = None
        if tracking.consolidate_instances or tracking.prune_free_space:
            cells = mask_cells(packed, capture.raw_depth_m.shape)
        return observations, cells, (perf_counter() - started) * 1000

    @staticmethod
    def _selected_masks(masks, rows):
        if rows == list(range(len(masks))):
            return masks
        return masks[rows]

    def _observation_frame(self, frame, capture, result, index):
        config = self.config
        hint = getattr(result, "depth_hint", None)
        encode = self.encoder is not None and index % config.textregion.every == 0
        features = detail_features = None
        started = perf_counter()
        semantic_ms = 0.
        proposed = None
        if encode and self._geometry_worker is not None:
            proposed = [item.instance_id - 1 for item in result.cleaned
                        if item.box is not None and len(item.xyz) >= 4]
        if proposed:
            # All inputs remain read-only until this frame is joined. Keep device
            # inference on the owning thread, with only one CPU task in flight.
            task = self._geometry_worker.submit(self._collect_geometry, capture, result)
            try:
                launched = perf_counter()
                masks = self._selected_masks(result.masks, proposed)
                features = self.encoder.encode(result.rgb, masks)
                semantic_ms = (perf_counter() - launched) * 1000
            finally:
                observations, cells, cpu_ms = task.result()
        else:
            observations, cells, cpu_ms = self._collect_geometry(capture, result)
        # Charge only the non-overlapped time to observations.
        timings = {"observations": (perf_counter() - started) * 1000 - semantic_ms,
                   "observation_cpu_wall": cpu_ms}
        if semantic_ms:
            timings["textregion"] = semantic_ms
        if encode and observations:
            rows = [obs.local_id - 1 for obs in observations]
            if proposed != rows:
                # Invalid projections can remove a row. Pool the exact final
                # mask set again, including for models using across-mask context.
                started = perf_counter()
                masks = self._selected_masks(result.masks, rows)
                features = self.encoder.encode(result.rgb, masks)
                timings["textregion"] = semantic_ms + (perf_counter() - started) * 1000
            detail = config.textregion_detail
            if detail.enabled and index // config.textregion.every % detail.every == 0:
                started = perf_counter()
                detail_features = self.encoder.encode_detail(result.rgb, masks)
                timings["textregion_detail"] = (perf_counter() - started) * 1000
        started = perf_counter()
        observations = [
            replace(obs, mask_cells=cells[i] if cells is not None else None,
                    feature=features[i] if features is not None else None,
                    detail_feature=detail_features[i] if detail_features is not None else None)
            for i, obs in enumerate(observations)
        ]
        observation_frame = Frame(index, frame.frame_id, frame.timestamp_ns, capture.camera.K,
                                  capture.camera.target_from_camera, result.rgb, capture.raw_depth_m,
                                  result.person_mask, observations, hint)
        timings["observations"] += (perf_counter() - started) * 1000
        return observation_frame, timings

    def process_frame(self, frame: RGBDFrame, grid: GridData | None,
                      previous_boxes: Sequence[ObjectBox]) -> ObjectMapUpdate | None:
        map_id = frame.map_id or None
        progress = self.progress
        if progress is not None:
            if progress.pose_map_id is not None and map_id != progress.pose_map_id:
                raise ValueError("RGB-D map_id changed. Resume in the original map coordinate frame.")
            if frame.timestamp_ns < progress.stamp_ns:
                raise ValueError("RGB-D timestamps precede the saved map.")
            if frame.timestamp_ns == progress.stamp_ns:
                return None
        index = 0 if progress is None else progress.index + 1

        frame_started = perf_counter()
        timings = {"input_overwrites": self.input_overwrites}
        if not self.replaying:
            timings["capture_to_mapping"] = (time_ns() - frame.timestamp_ns) / 1e6
        if self.frontend is None:
            from .frontend.pipeline import InstancePipeline

            self.frontend = InstancePipeline(self.config.frontend)
            timings["model_init"] = (perf_counter() - frame_started) * 1000
        started = perf_counter()
        camera = Camera(frame.intrinsics.K_matrix(dtype=float), frame.T_map_camera, "map")
        capture = Capture(cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR), frame.timestamp_ns,
                          camera, frame.depth_m)
        timings["input"] = (perf_counter() - started) * 1000
        started = perf_counter()
        # The camera is already known. Project the previous map during inference,
        # then join before the worker is reused or the tracker can mutate.
        projections = None
        kwargs = {}
        if getattr(self.frontend, "supports_person_worker", False) is True:
            kwargs["worker"] = self._geometry_worker
        if self._geometry_worker is not None and self.tracker.tracks:
            view = Frame(index, frame.frame_id, frame.timestamp_ns, camera.K, camera.target_from_camera,
                         None, capture.raw_depth_m, None, [])
            job = self._geometry_worker.submit(self.tracker.project_active, view)
            try:
                result = self.frontend.process(capture, "FALHv2 L2 rgbd.pose", **kwargs)
            finally:
                projections = job.result()
        else:
            result = self.frontend.process(capture, "FALHv2 L2 rgbd.pose", **kwargs)
        timings["frontend_wall"] = (perf_counter() - started) * 1000
        observations, observation_timings = self._observation_frame(frame, capture, result, index)
        timings.update(observation_timings)
        started = perf_counter()
        if self.alignment is not None:
            observations = self.alignment.align(observations)
            if observations.context_transform is not None:
                # Precomputation was done in the uncorrected source camera.
                projections = None
            timings["revisit_alignment"] = (perf_counter() - started) * 1000
        refinement = self.config.frontend.get("instance_refinement", {})
        if refinement.get("enabled", True):
            floor = refinement.get("floor_z_m", 0.)
            aligned_grid = grid if grid is not None and grid.map_id == map_id else None
            observations = replace(observations, observations=[
                checked for obs in observations.observations
                if (checked := check_scene(obs, observations, aligned_grid, floor,
                                           build_floor_patterns=self.config.build_floor_patterns)) is not None
            ])
        update = self.tracker.update(observations, projections=projections)
        if observations.context_transform is not None:
            update.events.append(dict(type="view_aligned"))
        timings["tracking"] = (perf_counter() - started) * 1000
        started = perf_counter()
        self.tracker.review_published_boxes(observations, update)
        timings["box_review"] = (perf_counter() - started) * 1000
        self.progress = MapProgress(index, frame.frame_id, frame.timestamp_ns, map_id)
        self.completed += 1
        if self.store is not None:
            started = perf_counter()
            self.store.save(self.tracker, self.progress, changed_tracks=update.changed_tracks,
                            frame=observations, assignments=update.assignments)
            timings["evidence_capture"] = self.store.evidence_capture_ms
            timings["checkpoint_submit"] = (perf_counter() - started) * 1000
        if self.config.live.save_snapshot:
            self.events.update(event.get("type", event.get("event", "other")) for event in update.events)
        now = monotonic()
        if self.search is not None and now >= self.next_publish:
            search = self.config.search
            started = perf_counter()
            self.search.publish(self.tracker, load_geometry=search.viser_enabled)
            timings["search_publish"] = (perf_counter() - started) * 1000
            self.next_publish = now + 1.0 / search.refresh_hz

        started = perf_counter()
        boxes: list[ObjectBox] = []
        for track in self.tracker.tracks.values():
            if (track.global_id is None or track.state == "absent"
                    or (self.tracker.config.review_large_boxes and track.box_review_reason)):
                continue
            corners = published_corners(track)
            if corners.shape != (8, 3) or not np.isfinite(corners).all():
                raise ValueError(f"Invalid map corners for instance {track.global_id}")
            boxes.append({"id": int(track.global_id), "corners_map": corners.tolist()})
        if self.rerun is not None:
            timings["box_output"] = (perf_counter() - started) * 1000
            timings["frame_before_rerun"] = (perf_counter() - frame_started) * 1000
            timings.update(result.summary["timing_ms"])
            self.rerun.log_live(observations, result, update, self.tracker, timings)
        return {"frame_id": frame.frame_id, "timestamp_ns": frame.timestamp_ns, "boxes": boxes}


def published_corners(track):
    """The L3 box covers both the anchored body and any confirmed moving part."""
    box = track.box
    motion = getattr(track, "articulation", None)
    part = motion.part_box() if motion is not None else None
    if part is None:
        return box_corners(box)
    rotation = axes(box.yaw)
    local = (box_corners(part) - box.center) @ rotation
    if motion.interior is not None:
        local = np.vstack((local, (motion.interior[0] - box.center) @ rotation))
    low = np.minimum(-.5 * box.size, local.min(axis=0))
    high = np.maximum(.5 * box.size, local.max(axis=0))
    return box_corners(replace(box, center=box.center + (.5 * (low + high)) @ rotation.T, size=high - low))


def _no_evidence(_ids):
    return {}


def create_algorithm(config):
    algorithm = InstanceMapAlgorithm(
        load_config(config["object_map"], models_dir=config.get("models_dir")),
        output_root=config.get("outputs_dir", "outputs"),
    )
    algorithm.replaying = (config.get("map_session") or {}).get("source") == "replay"
    return algorithm
