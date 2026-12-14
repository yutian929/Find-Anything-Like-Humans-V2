"""Receive one recording over the dedicated replay IPC endpoint."""

from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import threading

import msgpack
import zmq

from falhv2.map_maintainer.snapshot_map.maintainer import SnapshotMaintainer
from falhv2.map_maintainer.workspace import atomic_json, replay_ipc
from falhv2.robot_adapter.models import base_xy_yaw_from_transform
from falhv2.robot_adapter.stream import decode_rgbd_pose, decode_slam_grid

CONTROL = b"replay.control"


class ReplayState:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {}

    def write(self, **values):
        self.data.update(values)
        atomic_json(self.path, self.data)


class RecordedRobot:
    """Read recorded grid and pose for consumers that normally query L2 RPC."""

    def __init__(self, path):
        self.path = Path(path)

    def _read(self, key):
        try:
            result = json.loads(self.path.read_text()).get(key)
        except FileNotFoundError:
            result = None
        if result is None:
            raise RuntimeError(f"The replay has no recorded {key} yet")
        return result

    def get_occupancy_grid(self):
        return self._read("grid")

    def get_pose(self):
        return self._read("pose")

    def get_camera_calibration(self):
        return self._read("camera")

    def status(self):
        try:
            data = json.loads(self.path.read_text())
        except FileNotFoundError:
            return {"status": "waiting"}
        return {key: value for key, value in data.items() if key not in {"grid", "pose", "camera"}}

    def get_robot_spec(self):
        raise RuntimeError("Anchor planning requires a live robot profile")

    def navigate_to_pose(self, *_args, **_kwargs):
        raise RuntimeError("Navigation is disabled during replay")

    def move_relative(self, *_args, **_kwargs):
        raise RuntimeError("Navigation is disabled during replay")


class LatestFrame:
    """A worker with one pending slot, matching the live object input policy."""

    def __init__(self, process):
        self.process = process
        self.ready = threading.Condition()
        self.pending = None
        self.done = False
        self.overwritten = 0
        self.failure = None
        self.thread = threading.Thread(target=self._run)
        self.thread.start()

    def _run(self):
        try:
            while True:
                with self.ready:
                    self.ready.wait_for(lambda: self.pending is not None or self.done)
                    if self.pending is None:
                        return
                    item, self.pending = self.pending, None
                    overwritten = self.overwritten
                self.process(*item, overwritten)
        except Exception as exc:
            self.failure = exc

    def submit(self, *item):
        self.check()
        with self.ready:
            self.overwritten += self.pending is not None
            self.pending = item
            self.ready.notify()

    def check(self):
        if self.failure is not None:
            raise self.failure

    def close(self, *, drain):
        with self.ready:
            self.done = True
            if not drain:
                self.pending = None
            self.ready.notify()
        self.thread.join()
        if drain:
            self.check()


class Replay:
    def __init__(self, algorithm, objects, snapshots, snapshot_config, state):
        self.algorithm = algorithm
        self.objects = objects
        self.snapshot = SnapshotMaintainer(snapshot_config, snapshots)
        self.state = state
        saved = objects.read_boxes()
        self.previous = saved["boxes"]
        progress = getattr(algorithm, "progress", None)
        self.saved_map = getattr(progress, "pose_map_id", None) or saved["map_id"]
        self.saved_time = getattr(progress, "stamp_ns", None) or 0
        self.map_id = self.session = None
        self.sequence = -1
        self.grid = None
        self.last_frame = self.last_grid = 0
        self.counts = Counter()
        self.pose = self.camera = None
        self.workers = ()

    def object_frame(self, frame, grid, overwritten):
        if report := getattr(self.algorithm, "report_input_overwrites", None):
            report(overwritten)
        update = self.algorithm.process_frame(frame, grid, self.previous)
        if update is not None:
            self.objects.replace_boxes(update, map_id=frame.map_id)
            self.previous = list(update["boxes"])

    def snapshot_frame(self, frame, _grid, _overwritten):
        self.snapshot.on_frame(frame)

    def _begin(self, meta):
        map_id = meta.get("map_id")
        if meta.get("event") != "start" or meta["replay_sequence"] != 0 or not isinstance(map_id, str) or not map_id:
            raise ValueError("Expected a replay start message with a map_id")
        if self.saved_map and map_id != self.saved_map:
            raise ValueError(f"Recording map_id {map_id!r} differs from the checkpoint {self.saved_map!r}")
        self.map_id = map_id
        self.session = meta["replay_session"]
        self.state.write(status="running", map_id=map_id, session=self.session)

    def _frame(self, parts):
        frame = decode_rgbd_pose(parts)
        if frame.map_id != self.map_id or frame.timestamp_ns <= max(self.saved_time, self.last_frame):
            raise ValueError("Replay frame must use the selected map and be newer than the checkpoint and previous frame")
        if self.last_grid > frame.timestamp_ns:
            raise ValueError("Replay grid is newer than its frame")
        self.last_frame = frame.timestamp_ns
        self.counts["frames"] += 1
        grid = self.grid
        if self.workers:
            for worker in self.workers:
                worker.submit(frame, grid)
        else:
            self.object_frame(frame, grid, 0)
            self.snapshot_frame(frame, grid, 0)
        if frame.T_map_base is not None:
            x, y, yaw = base_xy_yaw_from_transform(frame.T_map_base)
            pose = dict(x=x, y=y, yaw_rad=yaw, timestamp_ns=frame.timestamp_ns, map_id=frame.map_id)
            self.pose, self.camera = pose, {"camera": asdict(frame.intrinsics)}
            # Dashboard polls at a lower rate than the source. Keep fast replay light.
            last = self.state.data.get("pose", {}).get("timestamp_ns", 0)
            if frame.timestamp_ns - last >= 200_000_000:
                self.state.write(pose=self.pose, camera=self.camera)

    def _grid(self, parts):
        grid = decode_slam_grid(parts)
        if grid.map_id != self.map_id or grid.timestamp_ns < self.last_grid:
            raise ValueError("Replay grid map identity or order is invalid")
        self.grid, self.last_grid = grid, grid.timestamp_ns
        self.counts["grids"] += 1
        self.state.write(grid=asdict(grid))

    def _end(self, meta, strict):
        sent_frames, sent_grids = meta["frames"], meta["grids"]
        if (not self.last_frame or meta["last_frame_ns"] < self.last_frame
                or sent_frames < self.counts["frames"] or sent_grids < self.counts["grids"]):
            raise ValueError("Replay end does not agree with the received frames")
        if strict and (sent_frames, sent_grids, meta["last_frame_ns"]) != (
            self.counts["frames"], self.counts["grids"], self.last_frame
        ):
            raise ValueError("Acknowledged replay received incomplete data")
        for worker in self.workers:
            worker.close(drain=True)
        if flush := getattr(self.algorithm, "flush_checkpoint", None):
            flush()
        self.state.write(status="complete", pose=self.pose, camera=self.camera, received=dict(self.counts), published={
            "frames": sent_frames, "grids": sent_grids,
        }, last_frame_ns=self.last_frame, transport_gaps=self.counts["transport_gaps"],
            object_overwritten=self.workers[0].overwritten if self.workers else 0,
            snapshots_overwritten=self.workers[1].overwritten if self.workers else 0)
        print(f"Replay complete: {self.state.data['received']}", flush=True)

    def receive(self, parts, strict):
        if len(parts) < 2:
            raise ValueError("Replay message requires a topic and metadata")
        topic, raw = parts[:2]
        meta = msgpack.unpackb(raw, raw=False)
        if not isinstance(meta, dict) or meta.get("replay_version") != 1:
            raise ValueError("Expected replay protocol version 1")
        seq, ident = meta.get("replay_sequence"), meta.get("replay_session")
        if type(seq) is not int or not isinstance(ident, str) or not ident:
            raise ValueError("Invalid replay sequence or session")
        if self.session is None and topic != CONTROL and not strict:
            return None  # The receiver must see a start before accepting frames.
        if (self.session is not None and ident != self.session) or seq <= self.sequence:
            raise ValueError("Replay session or sequence changed")
        if seq != self.sequence + 1:
            if strict:
                raise ValueError("Replay sequence gap")
            self.counts["transport_gaps"] += seq - self.sequence - 1
        self.sequence = seq
        end = topic == CONTROL and meta.get("event") == "end"
        if self.session is None:
            if topic != CONTROL or len(parts) != 2:
                raise ValueError("Expected a replay start")
            self._begin(meta)
        elif topic == b"rgbd.pose":
            self._frame(parts)
        elif topic == b"slam.grid":
            self._grid(parts)
        elif end and len(parts) == 2:
            self._end(meta, strict)
        else:
            raise ValueError("Unsupported replay message")
        return {"ok": True, "replay_session": ident, "replay_sequence": seq}, end


def run_replay(session, algorithm, objects, snapshots, snapshot_config, stop):
    state = ReplayState(session["state_path"])
    state.write(status="waiting")
    replay = Replay(algorithm, objects, snapshots, snapshot_config, state)
    endpoint = replay_ipc(session["endpoint"])
    strict = session["delivery"] == "ack"
    if not strict:
        replay.workers = (LatestFrame(replay.object_frame), LatestFrame(replay.snapshot_frame))
    try:
        with zmq.Context() as context, context.socket(zmq.REP if strict else zmq.SUB) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.RCVHWM, 64)
            if strict:
                path = Path(endpoint[6:])
                if path.exists() or path.is_symlink():
                    raise ValueError(f"Replay IPC path already exists: {path}")
                socket.bind(endpoint)
            else:
                socket.setsockopt(zmq.SUBSCRIBE, b"")
                socket.connect(endpoint)
            print(f"Replay ready: {endpoint} ({session['delivery']})", flush=True)
            while not stop.is_set():
                for worker in replay.workers:
                    worker.check()
                if not socket.poll(100):
                    continue
                parts = socket.recv_multipart()
                try:
                    result = replay.receive(parts, strict)
                except Exception as exc:
                    if strict:
                        socket.send(msgpack.packb({"ok": False, "error": str(exc)}, use_bin_type=True))
                    raise
                if result is None:
                    continue
                reply, end = result
                if strict:
                    socket.send(msgpack.packb(reply, use_bin_type=True))
                if end:
                    # Keep the final map and local query services available until down.
                    stop.wait()
                    break
    except Exception as exc:
        state.write(status="failed", error=str(exc))
        raise
    finally:
        for worker in replay.workers:
            worker.close(drain=False)
        if state.data["status"] in {"waiting", "running"}:
            state.write(status="stopped")
