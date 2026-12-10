"""Incremental, durable map state with a narrow table for concurrent box readers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
import sqlite3
from threading import Lock
from time import monotonic, perf_counter, time_ns

from .checkpoint import decode_arrays, encode_arrays, restore_track, track_arrays, track_record
from .evidence import EvidenceStore
from .snapshot import _numpy_json


SCHEMA_VERSION = 3
DATABASE_NAME = "map.sqlite3"

_SCHEMA = (
    """CREATE TABLE map_meta (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        coordinate_frame TEXT NOT NULL DEFAULT 'map', units TEXT NOT NULL DEFAULT 'm',
        encoder_json TEXT NOT NULL,
        frame_index INTEGER, frame_id INTEGER, stamp_ns INTEGER, pose_map_id TEXT, committed_ns INTEGER,
        next_track_id INTEGER NOT NULL DEFAULT 1, next_global_id INTEGER NOT NULL DEFAULT 1,
        aliases_json TEXT NOT NULL DEFAULT '{}'
    )""",
    """CREATE TABLE instance_boxes (
        id INTEGER PRIMARY KEY, state TEXT NOT NULL, label TEXT NOT NULL, last_seen_ns INTEGER NOT NULL,
        cx REAL NOT NULL, cy REAL NOT NULL, cz REAL NOT NULL,
        sx REAL NOT NULL, sy REAL NOT NULL, sz REAL NOT NULL,
        yaw REAL NOT NULL, partial INTEGER NOT NULL
    )""",
    """CREATE TABLE track_state (
        id INTEGER PRIMARY KEY REFERENCES instance_boxes(id) ON DELETE CASCADE,
        local_id INTEGER NOT NULL UNIQUE, record_json TEXT NOT NULL
    )""",
    """CREATE TABLE track_arrays (
        id INTEGER PRIMARY KEY REFERENCES instance_boxes(id) ON DELETE CASCADE,
        arrays BLOB NOT NULL
    )""",
)


@dataclass(frozen=True)
class MapProgress:
    index: int
    frame_id: int
    stamp_ns: int
    pose_map_id: str | None = None


def _json(document):
    return json.dumps(document, allow_nan=False, default=_numpy_json, ensure_ascii=False)


def _box_row(gid, record):
    box = record["box"]
    labels = record["labels"]
    label = max(labels, key=lambda pair: pair[1])[0] if labels else ""
    return (gid, record["state"], label, record["last_seen_ns"], *box["center"], *box["size"],
            box["yaw"], box["partial"])


def _arrays_revision(record):
    return record["geometry_revision"], record["reference_revision"], record["last_seen_ns"]


class MapStore:
    """Capture one batch at a frame boundary and write it on a single worker."""

    def __init__(self, path, interval_s, encoder, *, resume=False):
        self.path = Path(path).expanduser().resolve()
        self.interval_s = interval_s
        self.encoder = _json(encoder)
        self.resume = resume
        self.progress = None
        self._records = {}
        self._pending = set()
        self._future = None
        self._failure = None
        self._next_capture = 0.0
        self._evidence_lock = Lock()
        self._closed = False
        self.evidence_capture_ms = 0.0

    def __enter__(self):
        with ExitStack() as stack:
            # Readers use SQLite directly. The lock prevents two mapper processes
            # from evolving independent in-memory copies of this map.
            lock = stack.enter_context(self.path.with_suffix(self.path.suffix + ".lock").open("ab"))
            try:
                flock(lock, LOCK_EX | LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"Map already has a writer: {self.path}") from exc
            mode = "rw" if self.resume else "rwc"
            if self.path.exists() and not self.resume:
                raise FileExistsError(f"Map already exists: {self.path}. Use --resume to continue it.")
            self._connection = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True,
                                               check_same_thread=False)
            stack.callback(self._connection.close)
            if self.resume:
                version = self._connection.execute("PRAGMA user_version").fetchone()[0]
                if version != SCHEMA_VERSION:
                    raise ValueError(f"Unsupported map database schema version {version}; start a new map")
            journal = self._connection.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if journal != "wal":
                raise OSError(f"Could not enable WAL on {self.path}")
            self._connection.execute("PRAGMA synchronous=FULL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            if not self.resume:
                with self._connection:
                    self._connection.execute("BEGIN")
                    for statement in _SCHEMA:
                        self._connection.execute(statement)
                    self._connection.execute("INSERT INTO map_meta (singleton, encoder_json) VALUES (1, ?)",
                                             (self.encoder,))
                    self._connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            self.evidence = EvidenceStore(self.path, self._connection)
            self._executor = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="map-sqlite"))
            self._resources = stack.pop_all()
        return self

    def __exit__(self, *_):
        try:
            self._collect(wait=True)
        finally:
            with self._evidence_lock:
                self._closed = True
                self._resources.close()

    def restore(self, tracker):
        meta = self._connection.execute(
            """SELECT encoder_json, frame_index, frame_id, stamp_ns, pose_map_id,
                      next_track_id, next_global_id, aliases_json FROM map_meta WHERE singleton=1"""
        ).fetchone()
        encoder, index, frame_id, stamp, map_id, next_track, next_global, aliases = meta
        if json.loads(encoder) != json.loads(self.encoder):
            raise ValueError("Resume requires the same TextRegion models and feature extraction settings")
        for gid, local_id, document, blob in self._connection.execute(
            """SELECT id, local_id, record_json, arrays
               FROM track_state JOIN track_arrays USING (id) ORDER BY local_id"""
        ):
            record = json.loads(document)
            track = restore_track(local_id, gid, record, decode_arrays(blob))
            tracker.tracks[local_id] = track
            record["labels"] = list(track.labels.items())
            self._records[local_id] = (gid, record)
        tracker._next_track_id = next_track
        tracker._next_global_id = next_global
        tracker.aliases = json.loads(aliases)
        tracker._last_stamp_ns = stamp
        if stamp is not None:
            self.progress = MapProgress(index, frame_id, stamp, map_id)
        return self.progress

    def _collect(self, *, wait=False):
        if self._future is not None and (wait or self._future.done()):
            future, self._future = self._future, None
            try:
                self.progress = future.result()
            except Exception as exc:
                self._failure = OSError(f"Could not commit instance map to {self.path}: {exc}")
                raise self._failure from exc

    def save(self, tracker, progress, *, changed_tracks=None, final=False, frame=None, assignments=None):
        """Accumulate local IDs until submission. None scans a caller-built tracker."""
        self.evidence_capture_ms = 0.0
        self._collect(wait=final)
        if self._failure is not None:
            raise self._failure
        if changed_tracks is None:
            self._pending.update(self._records)
            self._pending.update(tracker.tracks)
        else:
            self._pending.update(changed_tracks)
        if self._future is not None or progress is None or progress == self.progress:
            return
        now = monotonic()
        if not final and now < self._next_capture:
            return
        removed, changes = [], []
        for local_id in self._pending:
            track = tracker.tracks.get(local_id)
            saved = self._records.get(local_id)
            if track is None or track.global_id is None:
                if saved is not None:
                    removed.append(saved[0])
                    del self._records[local_id]
                continue
            gid = track.global_id
            current = track_record(track)
            previous = saved[1] if saved is not None else None
            if previous == current:
                continue
            row = _box_row(gid, current)
            box = row if previous is None or row != _box_row(gid, previous) else None
            arrays = (track_arrays(track) if previous is None or _arrays_revision(current) != _arrays_revision(previous)
                      else None)
            changes.append((gid, local_id, current, box, arrays))
            self._records[local_id] = (gid, current)
        counters = tracker._next_track_id, tracker._next_global_id
        started = perf_counter()
        evidence_frame = self.evidence.capture(tracker, frame, assignments or {})
        self.evidence_capture_ms = (perf_counter() - started) * 1000
        self._future = self._executor.submit(
            self._commit, changes, removed, counters, dict(tracker.aliases), progress, evidence_frame,
        )
        self._pending.clear()
        self._next_capture = now + self.interval_s
        if final:
            self._collect(wait=True)

    def read_evidence(self, ids):
        with self._evidence_lock:
            return {} if self._closed else self.evidence.read(self._connection, ids)

    def _commit(self, changes, removed, counters, aliases, progress, evidence_frame):
        boxes, records, payloads = [], [], []
        for gid, local_id, record, box, arrays in changes:
            records.append((gid, local_id, _json(record)))
            if box is not None:
                boxes.append(box)
            if arrays is not None:
                payloads.append((gid, encode_arrays(arrays)))
        jpg = self.evidence.encode(evidence_frame)
        with self._evidence_lock, self._connection as db:
            db.executemany("DELETE FROM instance_boxes WHERE id=?", ((gid,) for gid in removed))
            db.executemany(
                """INSERT INTO instance_boxes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET state=excluded.state, label=excluded.label,
                   last_seen_ns=excluded.last_seen_ns, cx=excluded.cx, cy=excluded.cy, cz=excluded.cz,
                   sx=excluded.sx, sy=excluded.sy, sz=excluded.sz, yaw=excluded.yaw, partial=excluded.partial""",
                boxes,
            )
            db.executemany(
                """INSERT INTO track_state VALUES (?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET record_json=excluded.record_json""", records,
            )
            db.executemany(
                """INSERT INTO track_arrays VALUES (?, ?)
                   ON CONFLICT(id) DO UPDATE SET arrays=excluded.arrays""", payloads,
            )
            db.execute(
                """UPDATE map_meta SET frame_index=?, frame_id=?, stamp_ns=?, pose_map_id=?, committed_ns=?,
                          next_track_id=?, next_global_id=?, aliases_json=? WHERE singleton=1""",
                (progress.index, progress.frame_id, progress.stamp_ns, progress.pose_map_id,
                 time_ns(), *counters, _json(aliases)),
            )
            updated = self.evidence.write(evidence_frame, jpg, db)
        self.evidence.committed(updated, removed)
        return progress
