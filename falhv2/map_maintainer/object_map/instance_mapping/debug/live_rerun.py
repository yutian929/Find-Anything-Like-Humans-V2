"""Four live 3D views and the synchronized RGB-D front-end images."""

from dataclasses import replace
from time import perf_counter, time_ns

import numpy as np

from ..frontend.segmenter import instance_id_image
from .rerun_visualizer import RerunVisualizer, _BACKGROUND, _color


def mask_overlay(rgb, masks, alpha):
    """Choose the smallest containing mask first, then blend once against RGB."""
    ids, _ = instance_id_image(masks)
    palette = np.asarray([(0, 0, 0), *[_color(f"C{i}") for i in range(1, len(masks) + 1)]], dtype=np.uint8)
    output = rgb.copy()
    foreground = ids != 0
    output[foreground] = np.rint((1 - alpha) * rgb[foreground] + alpha * palette[ids[foreground]]).astype(np.uint8)
    return output


class LiveRerun(RerunVisualizer):
    def __init__(self, path, *, options, views):
        super().__init__(path, options=options, point_radius_m=views.point_radius_m)
        if not 0 <= views.mask_alpha <= 1 or not 1 <= views.jpeg_quality <= 100 or views.point_radius_m <= 0:
            raise ValueError("Invalid visualization.mask_alpha, jpeg_quality, or point_radius_m")
        low, high = views.depth_range_m
        if not 0 <= low < high < float("inf"):
            raise ValueError("visualization.depth_range_m must contain increasing, finite limits")
        self.views = views

    def __enter__(self):
        super().__enter__()
        self._send_live_blueprint()
        return self

    def _send_live_blueprint(self):
        import rerun.blueprint as rrb

        def world(name, contents):
            return rrb.Spatial3DView(name=name, origin="/map", contents=contents, background=_BACKGROUND)

        detections = rrb.Horizontal(
            world("Scene + 3D boxes", ["/map/camera", "/map/context", "/map/observed/boxes"]),
            world("Current observations", ["/map/observed/**"]),
        )
        registered = world("Global instances", ["/map/globals/**"])
        if self.options.diagnostics:
            history = world("Archived positions", ["/map/globals/**", "/map/history/**"])
            registered = rrb.Tabs(registered, history)
        track_views = rrb.Horizontal(world("Candidate instances", ["/map/candidates/**"]), registered)
        left = [detections, track_views]
        shares = [3, 3]
        if self.views.status:
            status = rrb.TextDocumentView(name="Frame status", origin="/status/update")
            if self.options.diagnostics:
                status = rrb.Tabs(status, rrb.TextDocumentView(name="Association and visibility",
                                                               origin="/status/evidence"))
            left.append(status)
            shares.append(2)
        columns = [rrb.Vertical(*left, row_shares=shares)]
        image_specs = (
            (("rgb", "RGB"), ("raw_depth", "Raw depth"), ("repaired_depth", "Repaired depth")),
            (("yoloe", "YOLOE boxes + scores"), ("sam2", "SAM2 masks")),
        )
        for specs in image_specs:
            views = [rrb.Spatial2DView(name=title, origin=f"/camera/{name}")
                     for name, title in specs if getattr(self.views, name)]
            if views:
                columns.append(rrb.Vertical(*views))
        layout = rrb.Horizontal(*columns, column_shares=[3, *([1] * (len(columns) - 1))])
        self.stream.send_blueprint(rrb.Blueprint(layout, collapse_panels=True, auto_views=False),
                                   make_active=True, make_default=True)

    def _image(self, path, rgb):
        self.stream.log(path, self.rr.Image(rgb, draw_order=0).compress(jpeg_quality=self.views.jpeg_quality))

    def _images(self, frame, result):
        rr, views = self.rr, self.views
        if views.rgb:
            self._image("/camera/rgb", result.rgb)
        if views.raw_depth:
            self.stream.log("/camera/raw_depth", rr.DepthImage(frame.raw_depth, meter=1.0,
                                                              colormap=views.depth_colormap,
                                                              depth_range=views.depth_range_m))
        if views.repaired_depth:
            cloud = result.clouds.get("repaired")
            depth = cloud.depth_m if cloud is not None else getattr(result, "depth_hint", None)
            if depth is None:
                depth = getattr(frame, "depth_hint", None)
            if depth is None or getattr(result, "summary", {}).get("depth_sensor_fallback", False):
                # Rerun retains the last value across frames unless explicitly cleared.
                self.stream.log("/camera/repaired_depth", rr.Clear(recursive=False))
            else:
                self.stream.log("/camera/repaired_depth", rr.DepthImage(
                    depth, meter=1.0, colormap=views.depth_colormap, depth_range=views.depth_range_m))
        if views.yoloe:
            self._image("/camera/yoloe", result.rgb)
            proposals = result.proposals
            if proposals:
                xyxy = np.asarray([box["xyxy"] for box in proposals], dtype=np.float32)
                self.stream.log("/camera/yoloe/boxes", rr.Boxes2D(
                    mins=xyxy[:, :2], sizes=xyxy[:, 2:] - xyxy[:, :2], draw_order=1, show_labels=True,
                    labels=[f"{box['label']} {box['score']:.2f}" for box in proposals],
                    colors=[_color(f"C{i}") for i in range(1, len(proposals) + 1)],
                    radii=rr.Radius.ui_points(1.25),
                ))
            else:
                self.stream.log("/camera/yoloe/boxes", rr.Clear(recursive=False))
        if views.sam2:
            self._image("/camera/sam2", mask_overlay(result.rgb, result.sam2_masks, views.mask_alpha))

    def _observations(self, frame, result):
        rr = self.rr
        pose = frame.T_map_camera
        height, width = result.rgb.shape[:2]
        self.stream.log("/map/camera", rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]),
                        rr.Pinhole(image_from_camera=frame.K, resolution=[width, height],
                                   camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.22))
        if self.frame_count % self.options.scene_every == 0:
            cloud = result.clouds.get("repaired", result.clouds.get("raw"))
            if cloud is None:
                self.stream.log("/map/context", rr.Clear(recursive=False))
            else:
                samples = cloud.pixel_indices
                stride = self.options.scene_stride
                keep = ((samples % width) % stride == 0) & ((samples // width) % stride == 0)
                rgb = (cloud.rgb[keep].astype(np.uint16) * 3 // 5).astype(np.uint8)
                xyz = cloud.xyz[keep]
                if frame.context_transform is not None:
                    delta = frame.context_transform
                    xyz = xyz @ delta[:3, :3].T + delta[:3, 3]
                self.stream.log("/map/context", rr.Points3D(
                    xyz, colors=rgb, radii=self.point_radius_m * 0.55))
        observations = frame.observations
        if not observations:
            self.stream.log("/map/observed", rr.Clear(recursive=True))
            return
        self.stream.log("/map/observed/points", rr.Points3D(
            np.concatenate([obs.xyz for obs in observations]),
            colors=np.concatenate([obs.colors for obs in observations]), radii=self.point_radius_m,
        ))
        self.stream.log("/map/observed/boxes", rr.Boxes3D(
            centers=[obs.box.center for obs in observations], sizes=[obs.box.size for obs in observations],
            rotation_axis_angles=[rr.RotationAxisAngle([0, 0, 1], radians=obs.box.yaw) for obs in observations],
            colors=[_color(f"C{obs.local_id}") for obs in observations],
            labels=[f"#{obs.local_id}" for obs in observations], show_labels=True,
            radii=rr.Radius.ui_points(1.15), fill_mode=rr.components.FillMode.MajorWireframe,
        ))

    def log_live(self, frame, result, update, tracker, timings):
        started = perf_counter()
        self._set_time(frame)
        self._images(frame, result)
        hidden = {track.key for track in tracker.tracks.values() if getattr(track, "box_review_reason", None)}
        if hidden and tracker.config.review_large_boxes:
            visible = [obs for obs in frame.observations if update.assignments.get(obs.local_id) not in hidden]
            self._observations(replace(frame, observations=visible), result)
        else:
            self._observations(frame, result)
        self._log_map(tracker)
        if self.options.diagnostics:
            self._log_evidence(update, tracker)
        if self.views.status:
            status_timings = dict(timings, rerun_enqueue=(perf_counter() - started) * 1000)
            if "capture_to_mapping" in timings:
                status_timings["capture_to_rerun"] = (time_ns() - frame.stamp_ns) / 1e6
            self._log_status(frame, update, tracker, status_timings)
        self.frame_count += 1
