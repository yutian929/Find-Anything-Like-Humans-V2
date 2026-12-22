from contextlib import closing
from functools import partial
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from falhv2.map_maintainer.object_map.instance_mapping.storage.map_store import MapProgress, MapStore
from falhv2.map_maintainer.object_map.instance_mapping.storage.checkpoint import decode_arrays
from falhv2.map_maintainer.object_map.instance_mapping.mapping.tracker import MapTracker, Update
from falhv2.map_maintainer.object_map.instance_mapping.debug.http import vector_query_response
from falhv2.map_maintainer.object_map.instance_mapping.semantics.search import LiveSearch
from falhv2.search_artifacts import export_vector_result
from test_instance_tracking import capture, observation


def _update(tracker, index, obs):
    frame = capture(index, [obs], 2)
    update = tracker.update(frame)
    return MapProgress(index, frame.frame_id, frame.stamp_ns, "test-map"), update


def _interrupt_commit(path, committed, reached, hold):
    tracker = MapTracker()
    with MapStore(path, 0.5, None, resume=True) as store:
        store.restore(tracker)

        def hold_transaction():
            reached.set()
            hold.wait(30)

        if not committed:
            store._connection.create_function("hold_transaction", 0, hold_transaction)
            store._connection.execute(
                "CREATE TEMP TRIGGER pause BEFORE UPDATE ON map_meta BEGIN SELECT hold_transaction(); END"
            )
        progress, _ = _update(tracker, 4, replace(observation(1, 0, feature=(1, 0)), label="new_vote"))
        store.save(tracker, progress, final=True)
        if committed:
            hold_transaction()


class MapStoreTests(unittest.TestCase):
    def test_packed_arrays_with_unaligned_offsets_restore_aligned(self):
        points = np.array([[1, 2, 3]], dtype=np.float32)
        header = b'[["xyz","<f4",[1,3]]]'
        if len(header) % 2 == 0:
            header += b" "
        blob = b"IMA\x01" + len(header).to_bytes(4, "little") + header + points.tobytes()
        self.assertFalse(np.frombuffer(blob, dtype="<f4", offset=8 + len(header)).flags.aligned)
        restored = decode_arrays(blob)["xyz"]
        self.assertTrue(restored.flags.aligned)
        np.testing.assert_array_equal(restored, points)

    def _initial_map(self, path):
        tracker = MapTracker()
        view = replace(observation(1, 0, feature=(1, 0)), detail_feature=np.array([0, 1, 0]))
        with MapStore(path, 0.5, None) as store:
            for index in range(4):
                progress, update = _update(tracker, index, view)
                store.save(tracker, progress, changed_tracks=update.changed_tracks)
            store.save(tracker, progress, changed_tracks=(), final=True)
        return tracker.tracks[1], view

    def test_evidence_is_shared_persisted_and_exported_on_demand(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "checkpoint.sqlite3"
            observations = [observation(1, -0.6, feature=(1, 0)), observation(2, 0.6, feature=(1, 0))]
            tracker = MapTracker()
            with MapStore(path, 0.5, None) as store:
                for index in range(4):
                    frame = capture(index, observations, 2)
                    update = tracker.update(frame)
                    progress = MapProgress(index, frame.frame_id, frame.stamp_ns)
                    store.save(tracker, progress, final=True, frame=frame, assignments=update.assignments)
                self.assertEqual(len(list((root / "evidence").rglob("*.jpg"))), 1)

            restored = MapTracker()
            with MapStore(path, 0.5, None, resume=True) as store:
                store.restore(restored)
                evidence = store.read_evidence([1, 2])
                self.assertEqual(evidence[1][0], evidence[2][0])
                self.assertEqual(tuple(evidence[1][1]["bbox_xyxy_px"]), observations[0].mask_bbox)
                self.assertEqual(tuple(evidence[2][1]["bbox_xyxy_px"]), observations[1].mask_bbox)
                class Encoder:
                    def encode_text(self, text):
                        return np.array([[1.0, 0.0]])
                search = LiveSearch(Encoder())
                search.publish(restored, load_geometry=False)
                exporter = partial(export_vector_result, root / "outputs", store.read_evidence)
                payload = {"query": "object", "use_templates": False}
                skipped = vector_query_response(search, {**payload, "export": False}, exporter=exporter)
                self.assertFalse((root / "outputs").exists())
                result = vector_query_response(search, payload, exporter=exporter)
                self.assertEqual(result["matched_ids"], skipped["matched_ids"])
                self.assertEqual(set(result["matched_ids"]), {1, 2})
                report = Path(result["result_json_path"])
                self.assertEqual(report.parent.parent.name, "vector")
                saved = json.loads(report.read_text())
                self.assertEqual(saved["matched_ids"], result["matched_ids"])
                self.assertIs(saved["success"], True)
                for row in result["results"]:
                    self.assertTrue(Path(row["evidence"]["bbox_path"]).is_file())
                miss = vector_query_response(search, {**payload, "threshold": 1.0}, exporter=exporter)
                self.assertEqual(miss["matched_ids"], [])
                self.assertIs(json.loads(Path(miss["result_json_path"]).read_text())["success"], False)

    def test_resume_preserves_features_and_verifies_first_observation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "map.sqlite3"
            original, view = self._initial_map(path)
            tracker = MapTracker()
            with MapStore(path, 0.5, None, resume=True) as store:
                self.assertEqual(store.restore(tracker).index, 3)
                restored = tracker.tracks[1]
                np.testing.assert_array_equal(restored.surface.measured, original.surface.measured)
                np.testing.assert_array_equal(restored.feature_sum, original.feature_sum)
                np.testing.assert_array_equal(restored.feature_priorities, original.feature_priorities)
                self.assertEqual(restored.labels, original.labels)
                np.testing.assert_array_equal(restored.detail_features[0], original.detail_features[0])
                self.assertTrue(restored.resume_pending)
                wrong = replace(view, feature=(0, 1), label="replacement")
                for index in range(4, 7):
                    progress, update = _update(tracker, index, wrong)
                    store.save(tracker, progress, changed_tracks=update.changed_tracks)
                self.assertEqual(update.assignments, {1: "G2"})
                np.testing.assert_array_equal(restored.xyz, original.xyz)
                store.save(tracker, progress, changed_tracks=(), final=True)
            with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                self.assertEqual(db.execute("SELECT id, state FROM instance_boxes ORDER BY id").fetchall(),
                                 [(1, "absent"), (2, "present")])

    def test_same_object_keeps_id_on_resume(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "map.sqlite3"
            _, view = self._initial_map(path)
            tracker = MapTracker()
            with MapStore(path, 0.5, None, resume=True) as store:
                store.restore(tracker)
                progress, update = _update(tracker, 4, view)
                self.assertEqual(update.assignments, {1: "G1"})
                self.assertFalse(tracker.tracks[1].resume_pending)
                store.save(tracker, progress, changed_tracks=update.changed_tracks, final=True)
                with self.assertRaisesRegex(ValueError, "already has a writer"):
                    with MapStore(path, 0.5, None, resume=True):
                        self.fail("second writer opened")

    def test_merge_removes_retired_box_and_checkpoints_alias_and_counter(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "map.sqlite3"
            tracker = MapTracker()
            with MapStore(path, 0.5, None) as store:
                for index in range(4):
                    frame = capture(index, [observation(1, 0, width=0.22),
                                            observation(2, 0.65, width=0.22)], 2)
                    tracker.update(frame)
                store.save(tracker, MapProgress(3, 3, tracker._last_stamp_ns), final=True)
                keeper, retired = tracker.tracks.values()
                merge = Update()
                tracker._combine_tracks(keeper, retired, merge)
                progress, update = _update(tracker, 4, observation(1, 0, width=0.22))
                store.save(tracker, progress, changed_tracks=merge.changed_tracks | update.changed_tracks, final=True)
            restored = MapTracker()
            with MapStore(path, 0.5, None, resume=True) as store:
                store.restore(restored)
                self.assertEqual(restored.aliases, {"G2": "G1"})
                self.assertEqual(restored._next_global_id, 3)
                self.assertEqual(list(restored.tracks), [keeper.local_track_id])
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                    self.assertEqual(db.execute("SELECT id FROM instance_boxes").fetchall(), [(1,)])
                    self.assertEqual(db.execute("SELECT id FROM track_arrays").fetchall(), [(1,)])

    def test_previous_database_versions_are_rejected(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "map.sqlite3"
            self._initial_map(path)
            for version in (1, 2):
                with self.subTest(version=version):
                    with closing(sqlite3.connect(path)) as db:
                        db.execute(f"PRAGMA user_version={version}")
                    with self.assertRaisesRegex(ValueError, "start a new map"):
                        with MapStore(path, 0.5, None, resume=True):
                            self.fail("old database opened")

    def test_simulated_process_loss_before_and_after_commit(self):
        context = multiprocessing.get_context("spawn")
        for committed in (False, True):
            with self.subTest(committed=committed), TemporaryDirectory() as directory:
                path = Path(directory) / "map.sqlite3"
                self._initial_map(path)
                reached, hold = context.Event(), context.Event()
                process = context.Process(target=_interrupt_commit, args=(path, committed, reached, hold))
                process.start()
                try:
                    self.assertTrue(reached.wait(15), "child did not reach the selected commit phase")
                    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.5)) as reader:
                        row = reader.execute(
                            "SELECT id, frame_index FROM instance_boxes CROSS JOIN map_meta"
                        ).fetchall()
                        self.assertEqual(row, [(1, 4 if committed else 3)])
                finally:
                    if process.is_alive():
                        process.kill()
                    process.join()
                tracker = MapTracker()
                with MapStore(path, 0.5, None, resume=True) as store:
                    self.assertEqual(store.restore(tracker).index, 4 if committed else 3)
                    self.assertEqual(tracker.tracks[1].labels["new_vote"], int(committed))
                    self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone(), ("ok",))
