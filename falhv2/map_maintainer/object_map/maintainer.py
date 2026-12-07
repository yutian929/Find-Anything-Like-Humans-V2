#!/usr/bin/env python3
"""Fast System Daemon:
- Runs 3D perception & tracking (LingBot TRT -> Depth Edge Filter -> Cubify -> SAM2 -> YOLO -> SigLIP2 -> InstanceManager)
- Continuously updates separate object.db and snapshot.db stores:
  * Base layer: `grid_map` (from ROS2 /map OccupancyGrid) + live camera calibration
  * Map 1: `global_instances` (Category-free 3D Object Distribution Map)
  * Map 2: `anchor_views` / `snapshots` via SnapshotMaintainer (opportunistic capture + staleness marking)
- Exposes standalone `vector_query` HTTP endpoint on 127.0.0.1:18761 (and optional Viser UI on 8080)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import signal
import sys
import time
from pathlib import Path

from falhv2.paths import config_path, resolve_path, runtime_root

FAST_DIR = Path(__file__).resolve().parent
REPO_ROOT = runtime_root()
if str(FAST_DIR) not in sys.path:
    sys.path.insert(0, str(FAST_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

import cv2
import numpy as np
import torch
import yaml

from falhv2.robot_adapter.models import (
    CameraIntrinsics,
    CameraMount,
    build_planner_camera_config,
)
from falhv2.map_maintainer.object_map.store import ObjectMapStore, encode_tracker, restore_tracker
from falhv2.map_maintainer.snapshot_map.store import SnapshotMapStore
from falhv2.map_maintainer.storage.fast_writer import MapWriter

from falhv2.map_maintainer.object_map.perception import (
    CubifyDetector,
    DinoV3Encoder,
    NvbloxProcess,
    ObjectFilterCoordinator,
    PCAColorizer,
    Sam2Segmenter,
    TensorRTDepthRefiner,
    TextRegionEncoder,
    YoloPersonSegmenter,
)
from falhv2.map_maintainer.object_map.perception.comparison_filter import ComparisonDepthFilter
from falhv2.map_maintainer.object_map.perception.sam2_box_prompts import Sam2BoxPrompter
from falhv2.map_maintainer.object_map.refinement import BoxPositionRefiner, RegionReconciler, SpatialMaskRefiner
from falhv2.map_maintainer.object_map.runtime_support import FrameGeometry, FrameReceiver, frame_to_cubify_sample
from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.map_maintainer.object_map.tracking import InstanceManager
from falhv2.map_maintainer.object_map.tracking.instance_manager import AuxiliaryChild, pool_features
from falhv2.map_maintainer.object_map.vector_server import VectorQueryServer
from falhv2.map_maintainer.visualization import RerunVisualizer
from falhv2.map_maintainer.visualization.semantic_search import SemanticSearchViewer


DEFAULT_CONFIG = config_path("perception.yaml")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--world-db", type=Path, default=None, help="Override world.sqlite3 path")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-ros-bridge", action="store_true", help="Do not launch ROS2 bridge subprocess")
    parser.add_argument("--rerun-mode", choices=("off", "connect", "spawn", "save"), default=None)
    return parser.parse_args(argv)


def configure_torch(cfg: dict) -> None:
    if not torch.cuda.is_available():
        return
    allow_tf32 = bool(cfg["cubify"].get("allow_tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")


def _build_auxiliary_observations(
    manager, frame, geometry, relation, masks, corners, scores, mask_scores, features, encoder, patches, filter_result
):
    if relation is None or not manager.candidates:
        return []
    survivors = set(map(int, relation.indices))
    pairs = []
    for record in relation.records:
        if record.get("action") != "remove_partial":
            continue
        removed = [int(i) for i in record["pair"] if int(i) not in survivors]
        retained = [int(i) for i in record["pair"] if int(i) in survivors]
        if len(removed) == len(retained) == 1:
            pairs.append((removed[0], retained[0]))
    if not pairs:
        return []
    indices = np.array([c for c, _ in pairs], dtype=np.int32)
    by_index = {int(index): row for row, index in enumerate(features.indices)}
    if encoder.remove_global_patch:
        vectors = pool_features(encoder, patches, frame.rgb.shape[:2], masks[indices])
    else:
        all_vectors, valid = features.cpu_arrays
        vectors = [all_vectors[by_index[int(index)]] if valid[by_index[int(index)]] else None for index in indices]
    own_sources = {int(index): [int(index)] for index in indices}
    observations = manager.build_observations(
        frame, geometry, indices, masks, corners, scores, mask_scores, vectors, own_sources
    )
    filter_result.defer_floor_candidates(observations)
    parents = dict(pairs)
    return [AuxiliaryChild(o, parents[o.local_index]) for o in observations]


def _extract_camera_config_from_frame(frame) -> dict | None:
    meta = frame.meta
    t_bc = meta.get("T_base_camera")
    intr = meta.get("color_intr")
    if t_bc is None or intr is None:
        return None
    try:
        ci = CameraIntrinsics(
            width=int(intr["width"]),
            height=int(intr["height"]),
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["ppx"]),
            cy=float(intr["ppy"]),
        )
        mount = CameraMount.from_T_base_camera(np.asarray(t_bc, dtype=np.float64))
        return build_planner_camera_config(ci, mount)
    except Exception:
        return None


def run_daemon(cfg: dict) -> int:
    for path in cfg.get("runtime", {}).get("python_paths") or ():
        directory = str(Path(path).expanduser())
        if directory not in sys.path:
            sys.path.append(directory)

    configure_torch(cfg)
    cv2.setNumThreads(int(cfg["runtime"].get("opencv_threads", 1)))
    cv2.ocl.setUseOpenCL(False)

    world_cfg = cfg.get("world_db", {})
    db_rel = world_cfg.get("path", "./data/world/world.sqlite3")
    db_path = resolve_path(db_rel)
    snapshot_db_raw = cfg.get("maps", {}).get("snapshot_db")
    snapshot_db_path = resolve_path(snapshot_db_raw) if snapshot_db_raw else None
    snapshots_dir_raw = cfg.get("maps", {}).get("snapshots_dir")
    snapshots_dir = resolve_path(snapshots_dir_raw) if snapshots_dir_raw else None
    refs_dir_raw = cfg.get("maps", {}).get("object_refs_dir")
    refs_dir = resolve_path(refs_dir_raw) if refs_dir_raw else None
    object_store = ObjectMapStore(db_path, object_refs_dir=refs_dir)
    snapshot_store = SnapshotMapStore(object_store, snapshot_db_path or db_path.parent / "snapshot.db",
                                      snapshots_dir=snapshots_dir)

    ros_bridge_cfg = cfg.get("ros_bridge", {})
    bridge = None
    if bool(ros_bridge_cfg.get("launch", False)):
        from falhv2.robot_adapter.ros2 import Ros2BridgeProcess
        bridge = Ros2BridgeProcess(ros_bridge_cfg, cfg["input"])
    nvblox = NvbloxProcess(cfg["nvblox"], cfg["input"])
    receiver: FrameReceiver | None = None
    world_writer: MapWriter | None = None
    vector_server: VectorQueryServer | None = None
    visualizer: RerunVisualizer | None = None
    search_viewer: SemanticSearchViewer | None = None
    depth_filter_executor: ThreadPoolExecutor | None = None

    try:
        world_writer = MapWriter(
            object_store, snapshot_store,
            states=world_cfg.get("states", ["present"]),
            map_id=world_cfg.get("map_id"),
            reset_instances_on_start=bool(world_cfg.get("reset_instances_on_start", not object_store.split)),
        )
        snapshot_maintainer = SnapshotMaintainer(cfg.get("snapshot_maintainer", {}), snapshot_store, world_writer)
        nvblox.start()
        receiver = FrameReceiver(cfg["input"])
        receiver.start()
        if bridge is not None:
            bridge.start()

        refiner = (
            TensorRTDepthRefiner(cfg["models"]["depth_engine"])
            if bool(cfg["depth_refinement"].get("enabled", True))
            else None
        )
        edge_cfg = cfg.get("depth_edge_filter", {})
        depth_edge_filter = (
            ComparisonDepthFilter(
                edge_cfg,
                cfg.get("structure_filter", {}),
                cfg.get("rgb_edge_extension", {"enabled": False}),
            )
            if bool(edge_cfg.get("enabled", False))
            else None
        )
        cubify = CubifyDetector(cfg["models"]["cubify"], cfg["cubify"])
        sam2 = Sam2Segmenter(cfg["models"]["sam2"], cfg["sam2"])
        box_prompter = Sam2BoxPrompter(cfg["sam2"].get("box_prompt", {}))
        bbox_position_refiner = BoxPositionRefiner(cfg.get("bbox_position_refine", {}))
        mask_refiner = SpatialMaskRefiner(cfg["sam2"].get("mask_refine", {}))

        dinov3_cfg = cfg.get("dinov3", {})
        dinov3_enabled = bool(dinov3_cfg.get("enabled", False))
        dinov3_every = max(1, int(dinov3_cfg.get("every_n_frames", 1)))
        dinov3 = DinoV3Encoder(cfg["models"]["dinov3"], dinov3_cfg) if dinov3_enabled else None
        dino_colorizer = PCAColorizer(dinov3_cfg.get("pca", {})) if dinov3_enabled else None

        siglip2_cfg = cfg.get("siglip2", {})
        textregion_cfg = siglip2_cfg.get("textregion", {})
        textregion_enabled = bool(siglip2_cfg.get("enabled", True)) and bool(textregion_cfg.get("enabled", True))
        siglip2 = (
            TextRegionEncoder(
                cfg["models"]["siglip2"],
                device=siglip2_cfg.get("device", "cuda"),
                dtype=siglip2_cfg.get("dtype", "bf16"),
                resize_method=siglip2_cfg.get("resize_method", "multi_resolution"),
                scale=siglip2_cfg.get("scale", [2016, 1220]),
                remove_global_patch=textregion_cfg.get("remove_global_patch", False),
                global_patch_threshold=textregion_cfg.get("global_patch_threshold", 0.07),
            )
            if textregion_enabled
            else None
        )
        if siglip2 is not None:
            try:
                _ = siglip2.tokenizer
            except Exception as exc:
                print(f"[object_map] tokenizer warmup warning: {exc}", flush=True)

        instance_manager = InstanceManager(cfg.get("instance_tracking", {}))
        if object_store.split and not bool(world_cfg.get("reset_instances_on_start", False)):
            # The live SLAM identity must be checked before restoring reference clouds.
            deadline = time.monotonic() + 20.0
            while (receiver.latest_grid is None or receiver.latest_rgbd is None) and time.monotonic() < deadline:
                if bridge is not None:
                    bridge.check()
                receiver.get_latest_rgbd(-1, timeout=0.5)
            live_grid = receiver.latest_grid
            if live_grid is None:
                raise RuntimeError("Waiting for live /map before restoring objects; restart when RobotAdapter publishes a grid")
            if receiver.latest_rgbd is None:
                raise RuntimeError("Waiting for live RGB-D calibration before restoring objects")
            live_camera = _extract_camera_config_from_frame(receiver.latest_rgbd)
            if live_camera is None:
                raise RuntimeError("Live camera calibration unavailable; refusing unsafe object restoration")
            checkpoint = object_store.load_tracking_checkpoint(
                map_id=live_grid.map_id, grid_sha256=live_grid.content_sha256,
                camera_config=live_camera)
            if checkpoint is not None:
                count = restore_tracker(instance_manager, checkpoint)
                print(f"[object_map] restored {count} global instances with references", flush=True)
            elif object_store.get_world_summary().get("present_objects", 0):
                raise RuntimeError("Object database has instances but no valid tracker checkpoint; use --reset-objects")
        filter_cfg = cfg.get("object_filter", {})
        person_cfg = filter_cfg.get("person", {})
        person_enabled = bool(filter_cfg.get("enabled", False)) and bool(person_cfg.get("enabled", False))
        person_segmenter = (
            YoloPersonSegmenter(cfg["models"]["yolo_seg"], person_cfg.get("yolo", {}))
            if person_enabled
            else None
        )
        object_filter = ObjectFilterCoordinator(filter_cfg)
        region_reconciler = RegionReconciler(cfg.get("object_refinement", {}).get("region_relations", {}))

        visualizer = RerunVisualizer(cfg["rerun"], cfg["visualization"], dinov3_cfg)
        search_cfg = cfg.get("semantic_search", {})
        if search_cfg.get("enabled", False):
            # Resolve preset_directory relative to FAST_DIR or REPO_ROOT
            s_cfg = dict(search_cfg)
            pdir = Path(s_cfg.get("preset_directory", "data/preset_vectors"))
            if not pdir.is_absolute():
                s_cfg["preset_directory"] = str(REPO_ROOT / pdir)
            search_viewer = SemanticSearchViewer(s_cfg)

        vector_server = VectorQueryServer(cfg.get("vector_query_api", {"enabled": True, "port": 18761}))

        if depth_edge_filter is not None and sam2.device.type == "cuda":
            depth_filter_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="depth-filter")
        if depth_edge_filter is not None and refiner is not None and cfg["runtime"].get("warmup_filter", True):
            shape = refiner.depth_shape[-2:]
            if depth_filter_executor is not None:
                depth_filter_executor.submit(depth_edge_filter.warmup, *shape).result()
            else:
                depth_edge_filter.warmup(*shape)

        last_frame_id = -1
        processed = 0
        checkpoint_interval = max(1, int(world_cfg.get("checkpoint_interval_frames", 30)))
        last_checkpoint_sig: tuple[int, int, int] | None = None
        last_checkpoint_frame = -checkpoint_interval
        last_tracking_snapshot: dict | None = None
        last_map_id: str | None = None
        camera_calibrated = False
        terminal_cfg = cfg["runtime"].get("terminal_output", {})
        print(f"[object_map] ready; object_db={object_store.path} session={world_writer.session_id[:8]}", flush=True)

        while True:
            if bridge is not None:
                bridge.check()
            nvblox.check()
            world_writer.check()
            if object_store.split:
                snapshot_store.reconcile_object_events()

            # Check for SLAM 2D OccupancyGrid updates even when camera is temporarily idle
            grid_update = receiver.pop_changed_grid()
            if grid_update is not None:
                world_writer.submit_grid(grid_update)

            # Serve independent SigLIP2 vector queries on the GPU pipeline thread
            if vector_server is not None:
                vector_server.process_pending(siglip2, instance_manager)
            if search_viewer is not None:
                search_viewer.process_queries(siglip2)
                search_viewer.process_region_jobs(sam2, siglip2)

            frame = receiver.get_latest_rgbd(last_frame_id, timeout=0.25)
            if frame is None:
                if search_viewer is not None:
                    search_viewer.update(instance_manager)
                continue

            last_frame_id = frame.frame_id
            if search_viewer is not None:
                search_viewer.publish_frame(frame)
            started = time.perf_counter()

            # 1. LingBot TRT depth refinement + async CPU depth edge filter + SAM2 encoder
            t = time.perf_counter()
            refined = refiner.refine(frame.rgb, frame.depth_m) if refiner else frame.depth_m
            depth_ms = (time.perf_counter() - t) * 1000.0

            depth_comparison = instance_manager.depth_reliability.build(frame.depth_m, refined)
            depth_filter_future = (
                depth_filter_executor.submit(depth_edge_filter.filter_timed, refined, frame.rgb)
                if depth_filter_executor is not None
                else None
            )

            t = time.perf_counter()
            sam2.set_image(frame.rgb)
            if sam2.device.type == "cuda":
                torch.cuda.synchronize(sam2.device)
            sam2_encoder_ms = (time.perf_counter() - t) * 1000.0

            filtered_depth = refined
            depth_edge_ms = None
            if depth_edge_filter is not None:
                comparison, depth_edge_ms = (
                    depth_filter_future.result()
                    if depth_filter_future is not None
                    else depth_edge_filter.filter_timed(refined, frame.rgb)
                )
                filtered_depth = comparison.assisted.depth_m

            t = time.perf_counter()
            frame_geometry = FrameGeometry.from_depth(filtered_depth, frame.K, frame.T_map_camera)
            prompt_points = box_prompter.prepare(frame_geometry)
            projection_ms = (time.perf_counter() - t) * 1000.0

            # 2. Global instance presence verification
            siglip_patches = None
            siglip2_ms = textregion_ms = None
            global_validation = None
            if instance_manager.enabled:
                global_ids, global_boxes = instance_manager.project_globals(
                    frame,
                    prompt_points if prompt_points is not None else frame_geometry.world,
                    depth_comparison=depth_comparison,
                    depth_m=frame_geometry.depth_m,
                )
                if global_ids:
                    global_masks, global_scores = sam2.predict_boxes(global_boxes)
                    t_sig = time.perf_counter()
                    siglip_patches = siglip2.encode_patches(frame.rgb)
                    if siglip2.device.type == "cuda":
                        torch.cuda.synchronize(siglip2.device)
                    siglip2_ms = (time.perf_counter() - t_sig) * 1000.0
                    global_features = pool_features(siglip2, siglip_patches, frame.rgb.shape[:2], global_masks)
                    instance_manager.check_globals(
                        frame, frame_geometry, global_ids, global_masks, global_features, global_scores
                    )
                    if cfg["visualization"].get("streams", {}).get("global_validation_2d", False):
                        global_validation = dict(
                            ids=np.asarray(global_ids, np.int64),
                            boxes=global_boxes,
                            masks=global_masks,
                            scores=global_scores,
                        )
                    del global_masks, global_features

            # 3. Cubify 3D detection + YOLO person filter + SAM2 mask + 3D position/mask refinement
            t = time.perf_counter()
            sample = frame_to_cubify_sample(frame, filtered_depth)
            predictions = cubify.predict(sample)
            if len(predictions):
                valid = (predictions.pred_boxes[:, 2] > predictions.pred_boxes[:, 0]) & (
                    predictions.pred_boxes[:, 3] > predictions.pred_boxes[:, 1]
                )
                predictions = predictions[valid]
            boxes = (
                predictions.pred_boxes.float().detach().cpu().numpy()
                if len(predictions)
                else np.empty((0, 4), dtype=np.float32)
            )
            scores = (
                predictions.scores.float().detach().cpu().numpy()
                if len(predictions)
                else np.empty(0, dtype=np.float32)
            )
            corners = (
                predictions.pred_boxes_3d.corners.float().detach().cpu().numpy()
                if len(predictions)
                else np.empty((0, 8, 3), dtype=np.float32)
            )
            cubify_ms = (time.perf_counter() - t) * 1000.0

            sam2_prompts = box_prompter.build(
                prompt_points, corners, boxes, frame.K, frame.T_map_camera, frame.rgb.shape[:2]
            )
            del prompt_points

            if person_segmenter is not None:
                persons = person_segmenter.predict(frame.rgb)
                person_boxes, person_scores, person_masks = persons.boxes, persons.scores, persons.masks
            else:
                person_boxes = np.empty((0, 4), dtype=np.float32)
                person_scores = np.empty(0, dtype=np.float32)
                person_masks = np.zeros((0, *frame.rgb.shape[:2]), dtype=bool)

            sam2_raw_masks, mask_scores = sam2.predict_boxes(sam2_prompts.boxes)
            detected_corners = corners
            bbox_position = bbox_position_refiner.refine(
                sam2_raw_masks, detected_corners, mask_scores, frame_geometry=frame_geometry
            )
            corners = bbox_position.corners_camera
            mask_refinement = mask_refiner.refine(sam2_raw_masks, corners, frame_geometry=frame_geometry)
            masks = mask_refinement.masks

            dino_pca_rgb = None
            if dinov3 is not None and processed % dinov3_every == 0:
                dino_features, _, _ = dinov3.encode(frame.rgb)
                patch_rgb = dino_colorizer.colorize(dino_features)
                dino_pca_rgb = cv2.resize(
                    patch_rgb, (frame.rgb.shape[1], frame.rgb.shape[0]), interpolation=cv2.INTER_NEAREST
                )

            mask_result = receiver.get_mask(frame.frame_id)
            dynamic_mask = mask_result.mask if mask_result is not None else None
            if dynamic_mask is not None and dynamic_mask.shape != frame.depth_m.shape:
                dynamic_mask = None

            filter_result = object_filter.evaluate(
                person_boxes,
                person_masks,
                boxes,
                masks,
                dynamic_mask,
                filtered_depth,
                frame.K,
                frame.T_map_camera,
                corners,
                frame_geometry=frame_geometry,
            )
            keep_indices = np.flatnonzero(filter_result.keep).astype(np.int32)

            # 4. SigLIP2 TextRegion pooling + Region reconciliation
            object_region_features = None
            if textregion_enabled and len(keep_indices) and siglip_patches is None:
                t = time.perf_counter()
                siglip_patches = siglip2.encode_patches(frame.rgb)
                if siglip2.device.type == "cuda":
                    torch.cuda.synchronize(siglip2.device)
                siglip2_ms = (time.perf_counter() - t) * 1000.0

            if textregion_enabled:
                t = time.perf_counter()
                object_region_features = siglip2.encode_objects(
                    frame.rgb, masks, keep_indices, patch_encoding=siglip_patches
                )
                if siglip2.device.type == "cuda":
                    torch.cuda.synchronize(siglip2.device)
                textregion_ms = (time.perf_counter() - t) * 1000.0

            relation_result = None
            working_masks, working_corners = masks, corners
            if region_reconciler.enabled and len(keep_indices):
                pool, support = siglip2.relation_pool(
                    siglip_patches,
                    frame.rgb.shape[:2],
                    object_features=object_region_features,
                    object_masks=masks,
                )
                relation_result = region_reconciler.reconcile(
                    masks,
                    keep_indices,
                    mask_scores,
                    scores,
                    corners,
                    filtered_depth,
                    frame.K,
                    pool=pool,
                    patch_support=support,
                    image_boxes=boxes,
                    frame_geometry=frame_geometry,
                )
                keep_indices = relation_result.indices
                working_masks, working_corners = relation_result.masks, relation_result.corners

            # 5. Update Map 1 (Object Distribution Map) & Map 2 (Anchor Snapshot Map)
            tracking_snapshot = None
            global_reference_clouds = None
            if instance_manager.enabled:
                changed_indices = set(relation_result.changed_indices if relation_result is not None else [])
                feature_rows = {int(index): row for row, index in enumerate(object_region_features.indices)}
                vectors, valid_features = object_region_features.cpu_arrays
                final_features, repool_rows = [], []
                for row, index in enumerate(keep_indices):
                    source_row = feature_rows[int(index)]
                    if int(index) in changed_indices or bool(textregion_cfg.get("remove_global_patch", False)):
                        repool_rows.append(row)
                        final_features.append(None)
                    else:
                        final_features.append(vectors[source_row] if valid_features[source_row] else None)
                if repool_rows:
                    new_features = pool_features(
                        siglip2, siglip_patches, frame.rgb.shape[:2], working_masks[keep_indices[np.asarray(repool_rows)]]
                    )
                    for row, feature in zip(repool_rows, new_features):
                        final_features[row] = feature

                observations = instance_manager.build_observations(
                    frame,
                    frame_geometry,
                    keep_indices,
                    working_masks,
                    working_corners,
                    scores,
                    mask_scores,
                    final_features,
                    relation_result.sources if relation_result is not None else None,
                )
                filter_result.defer_floor_candidates(observations)
                auxiliary_observations = _build_auxiliary_observations(
                    instance_manager,
                    frame,
                    frame_geometry,
                    relation_result,
                    masks,
                    corners,
                    scores,
                    mask_scores,
                    object_region_features,
                    siglip2,
                    siglip_patches,
                    filter_result,
                )
                instance_manager.update(frame, observations, auxiliary_observations=auxiliary_observations)
                if search_viewer is not None:
                    search_viewer.update(instance_manager)

                tracking_snapshot = instance_manager.snapshot(frame)
                cam_cfg = None
                if not camera_calibrated or processed % 30 == 0:
                    cam_cfg = _extract_camera_config_from_frame(frame)
                    if cam_cfg is not None:
                        camera_calibrated = True

                last_tracking_snapshot = tracking_snapshot
                last_map_id = frame.meta.get("map_id")
                checkpoint_blob = None
                if object_store.split:
                    cur_sig = (
                        len(instance_manager.globals),
                        sum(int(g.geometry_version) for g in instance_manager.globals.values()),
                        sum(len(g.references) for g in instance_manager.globals.values()),
                    )
                    if cur_sig != last_checkpoint_sig or (processed - last_checkpoint_frame) >= checkpoint_interval:
                        checkpoint_blob = encode_tracker(instance_manager)
                        last_checkpoint_sig = cur_sig
                        last_checkpoint_frame = processed
                world_writer.submit_instances(
                    tracking_snapshot,
                    map_id=last_map_id,
                    camera_config=cam_cfg,
                    checkpoint_blob=checkpoint_blob,
                )
                if cfg["rerun"].get("mode", "off") != "off" and cfg["visualization"].get("streams", {}).get("global_instances_3d", True):
                    global_reference_clouds = instance_manager.global_reference_clouds()

            # Update Map 2 (Anchor Snapshot Map: opportunistic steady capture + staleness propagation)
            snapshot_maintainer.on_frame_and_tracking(frame, refined, tracking_snapshot)

            processed += 1
            if vector_server is not None:
                vector_server.update_stats(instance_manager, processed)

            total_ms = (time.perf_counter() - started) * 1000.0
            if cfg["rerun"].get("mode", "off") != "off":
                timings_ms = {"depth": depth_ms, "sam2_encoder": sam2_encoder_ms, "cubify": cubify_ms, "projection": projection_ms, "depth_edge_filter": depth_edge_ms, "siglip2": siglip2_ms, "textregion": textregion_ms}
                visualizer.log(
                    frame, refined, boxes, detected_corners, scores, masks, mask_scores,
                    working_corners[keep_indices], keep_indices, person_boxes, person_scores,
                    person_masks, filter_result.person, filter_result.dynamic,
                    filter_result.floor, filter_result.hollow, dynamic_mask,
                    timings_ms, started,
                    filtered_depth=filtered_depth,
                    depth_difference=depth_comparison.difference_m,
                    filter_map_region=filter_result.map_region,
                    frame_geometry=frame_geometry,
                    tracking_snapshot=tracking_snapshot,
                    global_validation=global_validation,
                    global_reference_clouds=global_reference_clouds,
                    sam2_prompts=sam2_prompts,
                    object_masks=working_masks[keep_indices],
                    raw_masks=mask_refinement.raw_masks,
                    mask_refine_removed=int(mask_refinement.removed_pixels.sum()),
                    mask_refine_skipped=mask_refinement.budget_skipped,
                    merged_boxes=relation_result.merged_count if relation_result is not None else 0,
                    relation_rejected=relation_result.rejected_count if relation_result is not None else 0,
                    dinov3_pca_rgb=dino_pca_rgb,
                )

            if processed % int(cfg["runtime"].get("print_every", 10)) == 0 and bool(terminal_cfg.get("frame", True)):
                print(
                    f"[object_map #{processed}] boxes={len(boxes)} kept={len(keep_indices)} "
                    f"candidates={len(instance_manager.candidates)} globals={len(instance_manager.globals)} "
                    f"depth={depth_ms:.1f}ms cubify={cubify_ms:.1f}ms total={total_ms:.1f}ms",
                    flush=True,
                )

            maximum = int(cfg["runtime"].get("max_frames", 0))
            if 0 < maximum <= processed:
                break
        return 0
    except KeyboardInterrupt:
        print("[object_map] stopped", flush=True)
        return 0
    finally:
        if vector_server is not None:
            vector_server.close()
        if world_writer is not None:
            if object_store.split and last_tracking_snapshot is not None:
                try:
                    world_writer.submit_instances(
                        last_tracking_snapshot,
                        map_id=last_map_id,
                        checkpoint_blob=encode_tracker(instance_manager),
                    )
                except Exception:
                    pass
            world_writer.close()
        if depth_filter_executor is not None:
            depth_filter_executor.shutdown(wait=True)
        if search_viewer is not None:
            search_viewer.close()
        if visualizer is not None:
            visualizer.close()
        if receiver is not None:
            receiver.close()
        nvblox.stop()
        if bridge is not None:
            bridge.stop()


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.world_db is not None:
        cfg.setdefault("world_db", {})["path"] = str(args.world_db)
    if args.max_frames is not None:
        cfg["runtime"]["max_frames"] = args.max_frames
    if args.no_ros_bridge:
        cfg.setdefault("ros_bridge", {})["launch"] = False
    if args.rerun_mode is not None:
        cfg.setdefault("rerun", {})["mode"] = args.rerun_mode
    return run_daemon(cfg)


def _interrupt_on_sigterm(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt_on_sigterm)
    raise SystemExit(main())
