"""Keep a bounded set of camera frames referenced by the instance checkpoint."""

from dataclasses import dataclass
import json
import logging
from uuid import uuid4

import cv2
import numpy as np


_LOG = logging.getLogger(__name__)


def evidence_dir(checkpoint):
    return checkpoint.parent / "evidence"


@dataclass(frozen=True)
class EvidenceFrame:
    rgb: np.ndarray
    frame_id: int
    timestamp_ns: int
    candidates: dict


class EvidenceStore:
    def __init__(self, checkpoint, db):
        self.root = evidence_dir(checkpoint)
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS evidence_session (id INTEGER PRIMARY KEY CHECK (id=1), token TEXT NOT NULL)")
            db.execute("INSERT OR IGNORE INTO evidence_session VALUES (1, ?)", (uuid4().hex,))
            db.execute("""CREATE TABLE IF NOT EXISTS instance_evidence (
                id INTEGER PRIMARY KEY REFERENCES instance_boxes(id) ON DELETE CASCADE,
                timestamp_ns INTEGER NOT NULL, frame_id INTEGER NOT NULL,
                bbox_json TEXT NOT NULL, complete INTEGER NOT NULL, quality REAL NOT NULL
            )""")
        token, = db.execute("SELECT token FROM evidence_session WHERE id=1").fetchone()
        self.directory = self.root / token
        self.entries = {row[0]: row[1:] for row in db.execute(
            "SELECT id, timestamp_ns, complete, quality FROM instance_evidence")}
        missing = [gid for gid, (stamp, _, _) in self.entries.items()
                   if not (self.directory / f"{stamp}.jpg").is_file()]
        if missing:
            with db:
                db.executemany("DELETE FROM instance_evidence WHERE id=?", ((gid,) for gid in missing))
            for gid in missing:
                del self.entries[gid]
        if self.directory.is_dir():
            referenced = {f"{stamp}.jpg" for stamp, _, _ in self.entries.values()}
            for path in self.directory.iterdir():
                if path.suffix in {".jpg", ".tmp"} and path.name not in referenced:
                    self._remove(path)

    @staticmethod
    def _remove(path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            _LOG.warning("Cannot remove unreferenced evidence %s", path, exc_info=True)

    def capture(self, tracker, frame, assignments):
        if frame is None or frame.rgb is None:
            return None
        tracks = {track.key: track for track in tracker.tracks.values() if track.global_id is not None}
        candidates = {}
        for obs in frame.observations:
            key = assignments.get(obs.local_id)
            track = tracks.get(key)
            if track is None or track.state == "absent" or track.last_seen_ns != frame.stamp_ns:
                continue
            gid = track.global_id
            x0, y0, x1, y1 = obs.mask_bbox
            width, height = x1 - x0, y1 - y0
            if min(width, height) < 8:
                continue
            complete = not obs.box.partial
            quality = float(obs.confidence) * (width * height) ** 0.5
            previous = self.entries.get(gid)
            if previous is not None:
                stamp, old_complete, old_quality = previous
                moved = (track.last_motion_ns or 0) > stamp
                improved = (complete > old_complete or
                            (complete == old_complete and quality > old_quality * 1.20))
                if not moved and not (improved and frame.stamp_ns - stamp >= 5_000_000_000):
                    continue
            current = candidates.get(gid)
            if current is None or (complete, quality) > current[1:]:
                candidates[gid] = ((int(x0), int(y0), int(x1), int(y1)), complete, quality)
        if candidates:
            return EvidenceFrame(frame.rgb.copy(), frame.frame_id, frame.stamp_ns, candidates)
        return None

    def encode(self, frame):
        if frame is None:
            return None
        try:
            bgr = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2BGR)
            ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                return jpg
        except cv2.error:
            _LOG.warning("Cannot encode evidence for frame %s", frame.frame_id, exc_info=True)
        return None

    def write(self, frame, jpg, db):
        if jpg is None:
            return {}
        image = self.directory / f"{frame.timestamp_ns}.jpg"
        staging = image.with_suffix(".tmp")
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            staging.write_bytes(jpg.tobytes())
            staging.replace(image)
        except OSError:
            self._remove(staging)
            _LOG.warning("Cannot save evidence for frame %s", frame.frame_id, exc_info=True)
            return {}
        db.executemany(
            """INSERT INTO instance_evidence VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET timestamp_ns=excluded.timestamp_ns,
               frame_id=excluded.frame_id, bbox_json=excluded.bbox_json,
               complete=excluded.complete, quality=excluded.quality""",
            ((gid, frame.timestamp_ns, frame.frame_id, json.dumps(bbox), complete, quality)
             for gid, (bbox, complete, quality) in frame.candidates.items()),
        )
        return {gid: (frame.timestamp_ns, complete, quality)
                for gid, (_, complete, quality) in frame.candidates.items()}

    def committed(self, updated, removed):
        stale = {self.entries[gid][0] for gid in (*updated, *removed) if gid in self.entries}
        for gid in removed:
            self.entries.pop(gid, None)
        self.entries.update(updated)
        if stale:
            stale.difference_update(stamp for stamp, _, _ in self.entries.values())
            for stamp in stale:
                self._remove(self.directory / f"{stamp}.jpg")

    def read(self, db, ids):
        evidence = {}
        images = {}
        for gid in ids:
            row = db.execute("""SELECT timestamp_ns, frame_id, bbox_json FROM instance_evidence WHERE id=?""",
                             (gid,)).fetchone()
            if row is None:
                continue
            stamp, frame_id, bbox = row
            if stamp not in images:
                try:
                    images[stamp] = (self.directory / f"{stamp}.jpg").read_bytes()
                except FileNotFoundError:
                    images[stamp] = None
            if images[stamp] is not None:
                evidence[gid] = (images[stamp], {"timestamp_ns": stamp, "frame_id": frame_id,
                                  "bbox_xyxy_px": json.loads(bbox), "historical": True})
        return evidence
