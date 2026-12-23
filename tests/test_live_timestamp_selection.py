"""Exercise live frame selection with deterministic bursts during slow inference."""
from collections import deque
from types import SimpleNamespace
import threading
from unittest import TestCase
from unittest.mock import Mock, patch

import msgpack
import numpy as np

from falhv2.map_maintainer import online
from falhv2.robot_adapter.stream import RGBDPacket, parse_rgbd_packet


def frame(stamp, **fields):
    identity = np.eye(4).tolist()
    meta = dict(type="rgbd_pose", version=2, pose_valid=True, map_id="lab", width=1, height=1,
                timestamp_ns=stamp, frame_id=stamp, depth_scale_m=.001,
                color_intr=dict(fx=1, fy=1, ppx=0, ppy=0), T_map_camera=identity, T_map_base=identity)
    meta.update(fields)
    return tuple(map(memoryview, [b"rgbd.pose", msgpack.packb(meta), b"\x01\x02\x03", b"\xe8\x03"]))


def grid(stamp, revision=1, map_id="lab"):
    meta = dict(type="slam_grid", map_id=map_id, timestamp_ns=stamp, width=1, height=1,
                resolution=.05, rows=["."], origin=[0., 0.], revision=revision, content_sha256="test")
    return (b"slam.grid", msgpack.packb(meta))


class LiveSelectionTests(TestCase):
    def run_bursts(self, *bursts, progress=None):
        # Release each batch only while the preceding frame is being processed.
        # on_idle prevents the consumer from racing the initial batch.
        ready, drained, stop = threading.Event(), threading.Event(), threading.Event()
        batches, incoming = deque(bursts), deque()
        seen, dropped = [], []
        objects = Mock()
        objects.read_boxes.return_value = {"boxes": []}

        def poll(_timeout):
            if not incoming:
                if not ready.wait(.01):
                    return False
                ready.clear()
                incoming.extend(batches.popleft())
                incoming.append(None)
            if incoming[0] is None:
                incoming.popleft()
                drained.set()
                return False
            return True

        def release():
            drained.clear()
            ready.set()
            self.assertTrue(drained.wait(2), "input worker stalled")

        def process(item, occupancy, previous):
            seen.append((item.map_id, item.timestamp_ns, item.frame_id,
                         None if occupancy is None else occupancy.revision))
            if batches:
                release()
            return dict(frame_id=item.frame_id, timestamp_ns=item.timestamp_ns, boxes=[])

        algorithm = SimpleNamespace(progress=progress, process_frame=process, report_input_overwrites=dropped.append,
                                    on_idle=lambda: None if seen else release())
        timer = threading.Timer(4, stop.set)
        timer.start()
        try:
            with patch.object(online, "_subscribe") as subscribe, \
                    patch.object(online, "receive_stream_parts", side_effect=lambda _: incoming.popleft()), \
                    patch.object(RGBDPacket, "decode", autospec=True, side_effect=RGBDPacket.decode) as decode:
                subscribe.return_value.__enter__.return_value.poll.side_effect = poll
                online._object_loop("inproc://unused", objects, algorithm, stop, len(bursts))
                self.assertEqual(decode.call_count, len(bursts))
        finally:
            timer.cancel()
        self.assertFalse(stop.is_set())
        return seen, dropped

    def test_newest_valid_capture_wins_without_decoding_discarded_images(self):
        seen, overwritten = self.run_bursts([
            frame(10), frame(30), frame(20), frame(30, frame_id=77), frame(40, pose_valid=False),
            frame(41, T_map_camera=np.zeros((4, 4)).tolist()), frame(42, color_intr={}),
            frame(43, sync={"valid": False}), frame(44)[:3], (*frame(45)[:3], b""),
            (b"rgbd.pose", b"\xc1", b"", b""),
        ])
        self.assertEqual(seen, [("lab", 30, 30, None)])
        self.assertEqual(overwritten, [1])

    def test_checkpoint_pending_and_in_flight_timestamps_are_map_specific(self):
        progress = SimpleNamespace(pose_map_id="lab", stamp_ns=15)
        seen, overwritten = self.run_bursts(
            [frame(11), frame(15), frame(20)], [frame(19), frame(20), frame(25)],
            [frame(5, map_id="other"), frame(23)], progress=progress,
        )
        self.assertEqual(seen, [("lab", 20, 20, None), ("lab", 25, 25, None), ("other", 5, 5, None)])
        self.assertEqual(overwritten, [0, 0, 0])

    def test_grid_at_capture_accepts_late_update_without_future_or_wrong_map(self):
        seen, _ = self.run_bursts(
            [grid(90), frame(100), grid(200, 2), grid(100, 3), grid(100, 4),
             grid(98, 5), grid(100, 6, "other")],
            [frame(205)], [frame(206, map_id="new")],
        )
        self.assertEqual([revision for _, _, _, revision in seen], [4, 2, None])

    def test_borrowed_buffers_are_only_copied_for_the_consumer(self):
        parts = frame(100)
        packet = parse_rgbd_packet(parts)
        self.assertIs(packet.rgb_buffer, parts[2])
        self.assertIs(packet.depth_buffer, parts[3])
        decoded = packet.decode()
        self.assertTrue(decoded.rgb.flags.owndata)
        np.testing.assert_array_equal(decoded.rgb.ravel(), [1, 2, 3])
        np.testing.assert_allclose(decoded.depth_m, [[1.]])
