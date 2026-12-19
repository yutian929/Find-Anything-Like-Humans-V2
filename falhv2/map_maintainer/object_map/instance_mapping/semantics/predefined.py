"""Exact-key reference banks, independent of maps and loaded only on a hit."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from falhv2.paths import runtime_root


def directory():
    override = os.environ.get("FALHV2_REFERENCE_DIR")
    return Path(override).expanduser().resolve() if override else runtime_root() / "data/predefined_objects"


def bank_path(query):
    # Do not use arbitrary query text as a filename, even on case-insensitive filesystems.
    return directory() / (sha256(query.encode("utf-8")).hexdigest() + ".npz")


def signature(options):
    if not options:
        return None
    cfg = options if isinstance(options, dict) else vars(options)
    fields = ("model", "scale", "resize_method", "mask_sampling", "pooling")
    if not all(cfg.get(k) for k in fields):
        return None
    return dict(model=Path(cfg["model"]).name, scale=list(cfg["scale"]),
                resize_method=cfg["resize_method"], mask_sampling=cfg["mask_sampling"],
                pooling=cfg["pooling"])


def normalize(features):
    rows = np.asarray(features, dtype=np.float32)
    if rows.ndim != 2 or not all(rows.shape):
        raise ValueError("Expected a nonempty matrix of reference embeddings")
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-6):
        raise ValueError("Empty mask or invalid reference embedding")
    return rows / norms


@dataclass(frozen=True)
class Reference:
    query: str
    threshold: float | None
    features: np.ndarray
    encoder: dict
    negatives: np.ndarray | None = None

    def cutoff(self, default, override=None):
        """Resolve on every query, never freeze a server default in the embedding cache."""
        from .search import validate_threshold

        if override is not None:
            return validate_threshold(override), "query"
        if self.threshold is not None:
            return self.threshold, "category"
        return validate_threshold(default), "global"


def save(query, features, options, threshold=None, *, replace=False, negatives=None, append=False):
    """Append under a writer lock so two registrations cannot lose each other's views."""
    from fcntl import flock, LOCK_EX
    from .search import validate_query_text

    validate_query_text(query)
    if append and replace:
        raise ValueError("Choose either append or replace")
    path = bank_path(query)
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / ".registration.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        if append:
            old = lookup(query, options)
            if old is None:
                raise ValueError("Cannot append to an unregistered name")
            if features is None and negatives is None:
                raise ValueError("Supply at least one new view")
            features = _merge(old.features, features)
            negatives = _merge(old.negatives, negatives)
            if threshold is None:
                threshold = old.threshold
        return _write(path, query, features, negatives, options, threshold, append or replace)


def _merge(previous, extra):
    if extra is None:
        return previous
    rows = normalize(extra)
    return rows if previous is None else np.concatenate((previous, rows))


def _write(path, query, features, negatives, options, threshold, replace):
    from .search import validate_threshold, validate_query_text

    validate_query_text(query)
    if len(query.strip()) > 512:
        raise ValueError("Query exceeds 512 characters")
    rows = normalize(features)
    arrays = {"features": rows}
    if negatives is not None:
        negative_rows = normalize(negatives)
        if rows.shape[1] != negative_rows.shape[1]:
            raise ValueError("Negative reference dimension mismatch")
        arrays["negatives"] = negative_rows
    encoder = signature(options)
    if not encoder:
        raise ValueError("Missing TextRegion configuration")
    version = 3 if negatives is not None else (2 if threshold is None else 1)
    meta = dict(version=version, query=query,
                threshold=None if threshold is None else validate_threshold(threshold),
                encoder=encoder, dimension=rows.shape[1])
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            np.savez(f, metadata=json.dumps(meta, ensure_ascii=False), **arrays)
            f.flush()
            os.fsync(f.fileno())
            if replace:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)  # Atomic create, never overwrite a concurrent registration.
        finally:
            tmp.unlink(missing_ok=True)
    return path


@lru_cache(maxsize=128)
def _read(path, inode, mtime_ns):
    from .search import validate_threshold

    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(data["metadata"].item())
            features = normalize(data["features"])
            negatives = normalize(data["negatives"]) if meta["version"] == 3 else None
            if negatives is not None and negatives.shape[1] != features.shape[1]:
                raise ValueError("Negative reference dimension mismatch")
        if meta["version"] not in (1, 2, 3) or meta["dimension"] != features.shape[1]:
            raise ValueError("Unexpected reference format")
        threshold = meta["threshold"]
        # v1 required a numeric override. Later versions can explicitly inherit the server default.
        if meta["version"] == 1 or threshold is not None:
            threshold = validate_threshold(threshold)
        return Reference(meta["query"], threshold, features, meta["encoder"], negatives)
    except (KeyError, ValueError, TypeError, OSError, BadZipFile, EOFError) as exc:
        raise ValueError(f"Invalid visual reference: {path.name}") from exc


def read_file(path):
    st = path.stat()
    return _read(path, st.st_ino, st.st_mtime_ns)


def lookup(query, options):
    from .search import validate_query_text

    validate_query_text(query)
    path = bank_path(query)
    try:
        ref = read_file(path)
    except FileNotFoundError:
        return None
    if ref.query != query or not ref.encoder or ref.encoder != signature(options):
        raise ValueError("Reference name or TextRegion settings do not match this map")
    return ref
