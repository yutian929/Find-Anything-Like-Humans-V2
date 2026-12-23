"""Record synchronized RGB-D and instance map views in Rerun."""

from collections import Counter
import colorsys
import logging
from pathlib import Path
from shutil import which
from sysconfig import get_path

import numpy as np

from ..config import RerunOptions
from ..mapping.planar_motion import published_cloud
from .geometry import box_dashes


_BACKGROUND = [25, 30, 38]
_HISTORY_COLOR = (139, 150, 169)


def _color(key):
    hue = (int(key[1:]) * 0.618033989 + (0.16 if key.startswith("C") else 0.0)) % 1
    rgb = colorsys.hsv_to_rgb(hue, 0.58, 0.98)
    return tuple(round(channel * 255) for channel in rgb)


def _event_line(event):
    fields = []
    for key, value in event.items():
        if isinstance(value, (float, np.floating)):
            value = f"{value:.3g}"
        fields.append(f"{key} `{value}`")
    return " · ".join(fields)


def part_geometry(track):
    motion = getattr(track, "articulation", None)
    return motion.as_dict()["geometry"] if motion is not None and motion.side else None


class RerunVisualizer:
    def __init__(self, path, *, options=None, point_radius_m=0.008):
        self.path = Path(path)
        self.options = options or RerunOptions(mode="save")
        if self.options.mode == "off":
            raise ValueError("Create a Rerun visualizer only when a recording sink is enabled")
        self.point_radius_m = point_radius_m
        self.stream = None
        self.logged = {}
        self.frame_count = 0

    def __enter__(self):
        import rerun as rr

        self.rr = rr
        self.stream = rr.RecordingStream("Instance Semantic Map")
        if self.options.mode == "save":
            self.stream.save(self.path)
        elif self.options.mode == "spawn":
            viewer = which("rerun", path=get_path("scripts"))
            rr.spawn(port=self.options.spawn_port, executable_path=viewer, recording=self.stream,
                     memory_limit=self.options.memory_limit)
        else:
            self.stream.connect_grpc(self.options.connect_url)
        self.stream.log("/map", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.options.mode == "connect":
                try:
                    self.stream.flush(timeout_sec=2)
                except RuntimeError as error:
                    # A lost viewer can surface only at the final gRPC flush.
                    # Do not mask other SDK errors or errors in save mode.
                    if "disconnected" not in str(error).lower():
                        raise
                    logging.getLogger(__name__).warning(
                        "Rerun disconnected before final flush, some frames may be missing: %s", error)
            else:
                self.stream.flush()
        finally:
            self.stream.disconnect()

    def _log_track(self, path, track, label, previous):
        rr = self.rr
        signature = (track.geometry_revision, label)
        if previous is not None and previous[1] == signature:
            return previous

        xyz, surface_colors = published_cloud(track)
        box = track.box
        color = _HISTORY_COLOR if track.state == "absent" else _color(track.key)
        if previous is None or previous[0] is not xyz:
            if track.state == "absent":
                colors = np.tile(np.asarray([*color, 100], dtype=np.uint8), (len(xyz), 1))
            else:
                colors = np.tile(np.asarray(color, dtype=np.uint8), (len(xyz), 1))
                if len(surface_colors) == len(xyz):
                    colors = ((colors.astype(np.uint16) * 3 + surface_colors) // 4).astype(np.uint8)
            self.stream.log(f"{path}/surface", rr.Points3D(xyz, colors=colors, radii=self.point_radius_m))

        radius = rr.Radius.ui_points(1.25)
        if box.partial:
            if previous is not None and not previous[2]:
                self.stream.log(f"{path}/box", rr.Clear(recursive=False))
            self.stream.log(f"{path}/dashes", rr.LineStrips3D(box_dashes(box), colors=color, radii=radius))
            anchor = box.center + [0, 0, box.size[2] / 2]
            self.stream.log(f"{path}/label", rr.Points3D([anchor], colors=color,
                                                        radii=rr.Radius.ui_points(1), labels=[label], show_labels=True))
        else:
            if previous is not None and previous[2]:
                self.stream.log(f"{path}/dashes", rr.Clear(recursive=False))
                self.stream.log(f"{path}/label", rr.Clear(recursive=False))
            self.stream.log(f"{path}/box", rr.Boxes3D(
                centers=box.center, sizes=box.size, rotation_axis_angles=rr.RotationAxisAngle([0, 0, 1], radians=box.yaw),
                colors=color, radii=radius, fill_mode=rr.components.FillMode.MajorWireframe,
                labels=[label], show_labels=True,
            ))
        part = track.part if hasattr(track, "part") else part_geometry(track)
        if part:
            self.stream.log(f"{path}/part", rr.Boxes3D(centers=part["center_m"], sizes=part["size_m"],
                            rotation_axis_angles=rr.RotationAxisAngle([0, 0, 1], radians=part["yaw_rad"]),
                            colors=color, radii=radius, labels=["moving surface"]))
        elif previous is not None and previous[3]:
            self.stream.log(f"{path}/part", rr.Clear(recursive=True))
        return xyz, signature, box.partial, bool(part)

    def _log_map(self, tracker):
        measured = getattr(tracker, "measured_surface", None)
        if measured is not None:
            self.stream.log("/map/measured_surfaces", self.rr.Points3D(
                measured.xyz, colors=measured.rgb, radii=self.point_radius_m))
        current = {}
        for track in tracker.tracks.values():
            if getattr(track, "box_review_reason", None) and tracker.config.review_large_boxes:
                continue
            if track.state == "absent" and not self.options.diagnostics:
                continue
            if track.global_id is None:
                group, status = "candidates", f"{track.hits} hits"
            elif track.state == "absent":
                group, status = "history", "absent"
            else:
                group, status = "globals", track.state.replace("_", " ")
            path = f"/map/{group}/{track.key}"
            label = track.key if status in {"present", "out of view"} else f"{track.key} · {status}"
            current[path] = self._log_track(path, track, label, self.logged.get(path))
        for path in sorted(self.logged.keys() - current.keys()):
            self.stream.log(path, self.rr.Clear(recursive=True))
        self.logged = current

    def _log_evidence(self, update, tracker):
        changed = {event.get("track") for event in update.events}
        checked = [track for track in tracker.tracks.values()
                   if track.global_id is not None and track.presence
                   and (track.state not in {"absent", "out_of_view"} or track.key in changed)]
        lines = ["### Visibility"]
        for track in checked:
            details = _event_line(track.presence)
            lines.append(f"- **{track.key}** {track.label} · {details}")
        matches = [pair for pair in update.associations if pair["selected"]]
        if matches:
            lines.extend(("", "### Association"))
            for pair in matches:
                display = {key: value for key, value in pair.items() if key != "selected" and value is not None}
                lines.append(f"- {_event_line(display)}")
        if not checked and not matches:
            lines.append("Waiting for checked global instances.")
        self.stream.log("/status/evidence", self.rr.TextDocument("\n".join(lines), media_type=self.rr.MediaType.MARKDOWN))

    def _set_time(self, frame):
        self.stream.set_time("frame", sequence=frame.index)
        self.stream.set_time("capture_time", timestamp=np.datetime64(int(frame.stamp_ns), "ns"))

    def _log_status(self, frame, update, tracker, timings):
        counts = Counter(track.state for track in tracker.tracks.values())
        states = " · ".join(f"{state.replace('_', ' ')} **{count}**" for state, count in sorted(counts.items()))
        timing_groups = (
            ("Latency", (("capture_to_mapping", "Capture to mapping"), ("capture_to_rerun", "Capture to Rerun"))),
            ("Totals", (("frame_before_rerun", "Frame before Rerun"), ("frontend_wall", "Front end"),
                        ("rerun_enqueue", "Rerun enqueue"), ("model_init", "Model init"))),
            ("Display", (("rerun_snapshot", "Snapshot"), ("rerun_wait", "Queue wait"))),
            ("Models", (("yolo", "YOLOE"), ("sam2_encoder", "SAM2 encoder"), ("sam2_decoder", "SAM2 decoder"),
                        ("person_yolo", "Person YOLO"), ("person_yolo_overlap", "Person YOLO (overlapped)"),
                        ("person_wait_merge", "Person wait + merge"), ("person_filter", "Person mask filter"))),
            ("Depth", (("lingbot", "LingBot GPU (overlapped)"), ("lingbot_wait", "LingBot wait"))),
            ("Geometry", (("instance_refinement", "Mask refinement"), ("projection", "Projection"),
                          ("instance_geometry", "3D geometry"), ("bbox_quality", "Box quality"))),
            ("Mapping", (("input", "Input prep"), ("observations", "Observations"), ("textregion", "TextRegion"),
                         ("textregion_detail", "TextRegion detail"), ("tracking", "Tracking"),
                         ("revisit_alignment", "Alignment within tracking"))),
            ("Output", (("box_review", "Box review"), ("box_output", "Box packaging"), ("checkpoint_submit", "Checkpoint submit"),
                        ("search_publish", "Search index"))),
        )
        lines = [f"Frame **{frame.index}** · source ID **{frame.frame_id}** · **{len(frame.observations)}** 3D observations"]
        if states:
            lines.append(states)
        if "input_overwrites" in timings:
            lines.append(f"Input frames replaced before mapping **{timings['input_overwrites']}**")
        if "rerun_replaced" in timings:
            lines.append(f"Pending Rerun frames replaced **{timings['rerun_replaced']}**")
        for group, stages in timing_groups:
            values = [f"{label} {timings[key]:.1f} ms" for key, label in stages if timings.get(key) is not None]
            if values:
                lines.append(f"**{group}** · " + " · ".join(values))
        if update.events:
            lines.append("")
            lines.extend(f"- {_event_line(event)}" for event in update.events)
        status = "  \n".join(lines)
        self.stream.log("/status/update", self.rr.TextDocument(status, media_type=self.rr.MediaType.MARKDOWN))
