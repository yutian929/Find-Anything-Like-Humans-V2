"""One complete pending visualization, independent of the object-map worker."""

from copy import deepcopy
from dataclasses import dataclass
import logging
from threading import Condition, Thread
from time import perf_counter
from types import SimpleNamespace

from ..mapping.planar_motion import published_cloud
from ..mapping.track_state import Update
from ..models import Frame
from .rerun_visualizer import part_geometry


_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class _Snapshot:
    frame: Frame
    images: SimpleNamespace
    update: Update
    scene: SimpleNamespace
    timings: dict


def _snapshot(frame, result, update, tracker, timings):
    # Project the mutable tracker before copying. Never retain reference views,
    # feature banks, spatial indices, or the tracker's growing history.
    tracks = {}
    for key, t in tracker.tracks.items():
        # Flatten the currently published interior before dropping articulation
        # and its mutable reference history. The writer sees each point once.
        xyz, colors = published_cloud(t)
        tracks[key] = SimpleNamespace(
            key=t.key, global_id=t.global_id, state=t.state, hits=t.hits, label=getattr(t, "label", ""),
            geometry_revision=t.geometry_revision, box=t.box, xyz=xyz, colors=colors,
            presence=t.presence, box_review_reason=t.box_review_reason, part=part_geometry(t),
        )
    surface = tracker.measured_surface
    if surface is not None:
        surface = SimpleNamespace(xyz=surface.xyz, rgb=surface.rgb)
    scene = SimpleNamespace(tracks=tracks, config=tracker.config, measured_surface=surface)
    # Fusion projects only the raw cloud. Keep one context cloud and the
    # optional dense image, without materializing another full projection.
    clouds = result.clouds
    if "repaired" in clouds:
        clouds = {"repaired": clouds["repaired"]}
    images = SimpleNamespace(
        rgb=result.rgb, proposals=result.proposals, sam2_masks=result.sam2_masks,
        clouds=clouds, depth_hint=getattr(result, "depth_hint", None),
        summary={"depth_sensor_fallback": getattr(result, "summary", {}).get("depth_sensor_fallback", False)},
    )
    # A single copy preserves shared buffers within a frame (e.g. frame.rgb).
    return deepcopy(_Snapshot(frame, images, update, scene, timings))


class AsyncRerun:
    """Only the sender touches the stream, its timeline and its last-sent map."""

    def __init__(self, visualizer):
        self.visualizer = visualizer
        self._condition = Condition()
        self._pending = None
        self._closing = False
        self._thread = Thread(target=self._send, name="rerun-connect", daemon=True)
        self.replaced = 0
        self.sent = 0

    def __enter__(self):
        self._thread.start()
        return self

    def log_live(self, frame, result, update, tracker, timings):
        with self._condition:
            if self._closing:
                return
        started = perf_counter()
        packet = _snapshot(frame, result, update, tracker, timings)
        queued = perf_counter()
        with self._condition:
            if self._closing:
                return
            if self._pending is not None:
                self.replaced += 1
            packet.timings.update(rerun_snapshot=(queued - started) * 1000, rerun_replaced=self.replaced)
            self._pending = (queued, packet)
            self._condition.notify()

    def _send(self):
        try:
            with self.visualizer as writer:
                while True:
                    with self._condition:
                        self._condition.wait_for(lambda: self._closing or self._pending is not None)
                        if self._pending is None:
                            return
                        (queued, packet), self._pending = self._pending, None
                    started = perf_counter()
                    packet.timings["rerun_wait"] = (started - queued) * 1000
                    writer.log_live(packet.frame, packet.images, packet.update, packet.scene, packet.timings)
                    self.sent += 1
                    elapsed = perf_counter() - started
                    if elapsed > 1:
                        _LOG.warning("Rerun frame %s took %.2fs, replaced %d pending frames",
                                     packet.frame.index, elapsed, self.replaced)
                    del packet
        except Exception:
            _LOG.exception("Rerun connect sender stopped. Mapping continues without visualization.")
        finally:
            with self._condition:
                self._closing = True
                self._pending = None

    def __exit__(self, exc_type, exc_value, traceback):
        with self._condition:
            self._closing = True
            self._condition.notify()
        # Drain the most recent frame on normal exit. Never wait indefinitely
        # for a stalled remote viewer during checkpoint/daemon shutdown.
        self._thread.join(timeout=3)
        if self._thread.is_alive():
            _LOG.warning("Rerun sender still blocked after 3s, final visualization may be incomplete")
        print(f"[rerun] submitted={self.sent} replaced={self.replaced}", flush=True)
