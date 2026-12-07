"""Lossless process diagnostics: owned snapshots, bounded writer queue, indexed NPZ/JSON.

Only processed frames are recorded. No learned model is called by this module.
"""
from __future__ import annotations

from datetime import datetime
from collections import deque
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import queue
import shutil
import threading
import weakref
import zipfile
from zoneinfo import ZoneInfo

import numpy as np


class _PreparedMetadata(dict):
    """Owned JSON values normalized by submit(), ready for the writer."""


def json_value(value):
    # Most tracking metadata has already become ordinary Python scalars. Keep
    # those leaves cheap when detaching and serializing large identity histories.
    if type(value) is float:
        return value if math.isfinite(value) else None
    if value is None or type(value) in (str, bool, int):
        return value
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, deque)):
        return [json_value(v) for v in value]
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, bytes):
        return {'encoding': 'hex', 'data': value.hex()}
    return str(value)


def feature_arrays(features):
    """Keep invalid/empty feature rows aligned without object arrays or pickle."""
    valid = np.array([f is not None for f in features], dtype=bool)
    dimension = next((len(f) for f in features if f is not None), 0)
    vectors = np.zeros((len(features), dimension), np.float32)
    for i, feature in enumerate(features):
        if feature is not None:
            vectors[i] = feature
    return {'features': vectors, 'feature_valid': valid}


def load_record(json_path):
    """Read a frame or reference JSON and its named numeric arrays safely."""
    path = Path(json_path)
    metadata = json.loads(path.read_text(encoding='utf-8'))
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return metadata, arrays


class ProcessRecorder:
    def __init__(self, cfg, full_config, source_root):
        self.enabled = cfg.get('enabled', False)
        if not isinstance(self.enabled, bool):
            raise ValueError('process_recording.enabled must be a boolean')
        self.every_n_frames = cfg.get('every_n_frames', 1)
        capacity = cfg.get('queue_size', 2)
        for name, value in (('every_n_frames', self.every_n_frames), ('queue_size', capacity)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f'process_recording.{name} must be a positive integer')
        self.compressed = cfg.get('compressed', True)
        if not isinstance(self.compressed, bool):
            raise ValueError('process_recording.compressed must be a boolean')
        # Level 1 retains standard, lossless NPZ files while avoiding zlib's
        # expensive default level 6 on large, mostly empty mask arrays.
        self.compression_level = cfg.get('compression_level', 1)
        if (isinstance(self.compression_level, bool)
                or not isinstance(self.compression_level, int)
                or not 0 <= self.compression_level <= 9):
            raise ValueError('process_recording.compression_level must be an integer in [0, 9]')
        self.session_dir = None
        self._closed = False
        self._error = None
        self._queue = queue.Queue(maxsize=capacity)
        self._known_references = {}
        self._pending_references = []
        self._next_reference = 1
        self.submitted = self.written = self.bytes_written = 0
        self.references_written = 0
        if not self.enabled:
            return
        root = Path(cfg.get('output_dir', '/home/zjy/robot_map/test_output_data')).expanduser()
        if not root.is_absolute():
            root = Path(source_root) / root
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S_%f')
        self.session_dir = root / f'run_{stamp}'
        self.session_dir.mkdir()
        for name in ('frames', 'references', 'source'):
            (self.session_dir / name).mkdir()
        self._manifest = dict(schema_version=1, status='recording',
            started_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
            units=dict(depth='metres', points='metres in map coordinates', rgb='uint8 RGB'),
            selection=dict(every_n_processed_frames=self.every_n_frames,
                           first_processed_frame_included=True),
            queue_policy='block; no submitted frame is dropped',
            compression=dict(format='npz', enabled=self.compressed,
                             level=self.compression_level if self.compressed else None),
            packages={}, source_sha256={})
        for name in ('numpy', 'scipy', 'torch', 'opencv-python', 'rerun-sdk', 'transformers'):
            try:
                self._manifest['packages'][name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                pass
        source_root = Path(source_root)
        sources = [source_root / 'run.py', source_root / 'config.yaml',
                   source_root / 'assets/semantic_search/calibration.json']
        for name in ('tracking', 'runtime_support', 'models', 'refinement', 'cubifyanything', 'visualization'):
            sources.extend((source_root / name).rglob('*.py'))
        for path in sources:
            if not path.is_file():
                continue
            relative = path.relative_to(source_root)
            destination = self.session_dir / 'source' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            self._manifest['source_sha256'][str(relative)] = hashlib.sha256(destination.read_bytes()).hexdigest()
        self._write_json(self.session_dir / 'config.json', full_config)
        self._write_json(self.session_dir / 'manifest.json', self._manifest)
        (self.session_dir / 'README.txt').write_text(
            'Process diagnostics schema v1\n'
            'index.jsonl lists successfully completed frames, in processed order.\n'
            'frames/*.json: metadata, pre/post tracking states, observations, matching decisions.\n'
            'frames/*.npz: lossless RGB, depths, K, pose, detections, masks, features and filter decisions.\n'
            'references/r*.json + .npz: deduplicated historical reference points/RGB/features and provenance.\n'
            'Load NPZ with numpy.load(..., allow_pickle=False); all depths are metres.\n'
            'Mask/detection arrays use original local detection indices; keep_indices selects final observations.\n'
            'global_* rows are aligned to global_ids BEFORE update/deletion.\n'
            'tracking_before/after references point to files under references/.\n'
            'association reference_index refers to the matching stage gallery in tracking_before;\n'
            'promotion_check uses the current global gallery (including globals promoted earlier in this frame).\n'
            'config.json is the effective runtime config including command-line overrides.\n'
            'source/ contains the code used in this run; weights are not copied.\n'
            'Only frames selected for recording are saved; this is not a recording of all received camera frames.\n',
            encoding='utf-8')
        self._thread = threading.Thread(target=self._worker, name='process-recorder', daemon=True)
        self._thread.start()
        print(f'[process_recording] {self.session_dir}', flush=True)

    def due(self, processed_index):
        return self.enabled and processed_index % self.every_n_frames == 0

    @staticmethod
    def _write_json(path, value, *, prepared=False):
        temporary = path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(value if prepared else json_value(value),
                                        ensure_ascii=False, allow_nan=False), encoding='utf-8')
        temporary.replace(path)

    def _write_record(self, path, metadata, arrays):
        temporary = path.with_suffix('.npz.tmp')
        compression = zipfile.ZIP_DEFLATED if self.compressed else zipfile.ZIP_STORED
        with zipfile.ZipFile(temporary, 'w', compression=compression,
                             compresslevel=self.compression_level if self.compressed else None) as archive:
            for name, array in arrays.items():
                with archive.open(f'{name}.npy', 'w', force_zip64=True) as stream:
                    np.lib.format.write_array(stream, array, allow_pickle=False)
        temporary.replace(path.with_suffix('.npz'))
        metadata['arrays'] = {str(k): dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in arrays.items()}
        self._write_json(path, metadata, prepared=isinstance(metadata, _PreparedMetadata))
        self.bytes_written += path.stat().st_size + path.with_suffix('.npz').stat().st_size

    def _reference(self, reference):
        key = id(reference)
        known = self._known_references.get(key)
        if known is not None and known[0]() is reference:
            return known[1]
        name = f'r{self._next_reference:08d}'
        self._next_reference += 1
        self._known_references[key] = (weakref.ref(reference,
            lambda unused, key=key: self._known_references.pop(key, None)), name)
        arrays = dict(points_world=reference.points_world.copy(), camera_world=reference.camera_world.copy())
        for field in ('feature', 'point_rgb'):
            value = getattr(reference, field)
            if value is not None:
                arrays[field] = value.copy()
        metadata = dict(reference_id=name, quality=reference.quality, qualified=reference.qualified,
                        source_frame_id=reference.source_frame_id,
                        source_timestamp_ns=reference.source_timestamp_ns,
                        bbox_world=(None if reference.bbox_world is None else vars(reference.bbox_world)),
                        truncated=reference.truncated, metrics=dict(getattr(reference, 'metrics', {})))
        self._pending_references.append((name, metadata, arrays))
        return name

    def tracking_state(self, manager):
        """Detach pre-update geometry/gallery; later mutations cannot change this evidence."""
        result = dict(candidates=[], globals=[], checks=[vars(c).copy() for c in manager.check_results.values()],
                      identity_history=manager.current_association.history,
                      projection_references={str(gid): None if ref is None else self._reference(ref)
                                             for gid, ref in manager._projection_references.items()})
        for kind in ('candidates', 'globals'):
            for instance in getattr(manager, kind).values():
                item = {name: value for name, value in vars(instance).items()
                        if name not in ('bbox', 'references', 'history', 'surface_history', 'geometry_history',
                                        'pending_reference', 'display_reference', 'anchor_reference', 'immediate_reference')}
                item['bbox'] = dict(center=instance.bbox.center, axes=instance.bbox.axes, extent=instance.bbox.extent)
                item['references'] = [self._reference(ref) for ref in instance.references]
                pending = getattr(instance, 'pending_reference', None)
                item['pending_reference'] = (None if pending is None else dict(
                    {k: v for k, v in pending.items() if k != 'reference'},
                    reference=self._reference(pending['reference'])))
                primary = getattr(instance, 'display_reference', None)
                item['display_reference'] = None if primary is None else self._reference(primary)
                anchor = getattr(instance, 'anchor_reference', None)
                item['anchor_reference'] = None if anchor is None else self._reference(anchor)
                if kind == 'globals':
                    immediate = getattr(instance, 'immediate_reference', None)
                    item['immediate_reference'] = None if immediate is None else self._reference(immediate)
                if kind == 'candidates':
                    item['history'] = list(instance.history)
                    item['surface_history'] = [self._reference(ref)
                                               for ref in getattr(instance, 'surface_history', [])]
                    # Compact geometry surfaces share the deduplicated NPZ
                    # reference lifecycle instead of repeating XYZ in each JSON.
                    item['geometry_history'] = [dict(
                        {k: v for k, v in record.items() if k != 'surface'},
                        surface=self._reference(record['surface']))
                        for record in getattr(instance, 'geometry_history', [])]
                result[kind].append(item)
        return json_value(result)

    def observations(self, observations):
        return [dict(index=o.local_index, sources=list(o.source_indices), association=o.association,
                     association_method=o.association_method,
                     qualified=o.qualified, truncated=o.truncated, depth_points=o.depth_points,
                     support_ratio=o.support_ratio, bbox_2d=o.bbox_2d,
                     segmentation_score=o.segmentation_score, reference_validation=o.reference_validation,
                     bbox=dict(center=o.bbox_world.center, axes=o.bbox_world.axes, extent=o.bbox_world.extent),
                     reference=self._reference(o.reference)) for o in observations]

    def auxiliary_observations(self, auxiliary):
        """Keep primary rows aligned; auxiliary masks/boxes refer to original arrays."""
        return [dict(row, parent_index=item.parent_index, provenance=item.provenance,
                     source_frame_id=int(item.observation.frame_id),
                     source_timestamp_ns=int(item.observation.timestamp_ns),
                     mask_source='refined_masks[index]', corners_source='corners_camera[index]',
                     feature_source='auxiliary_features[row]', primary_creation_allowed=False,
                     direct_promotion_allowed=False)
                for row, item in zip(self.observations([a.observation for a in auxiliary]), auxiliary)]

    def submit(self, frame, processed_index, arrays, metadata):
        if not self.enabled:
            return
        if self._closed:
            raise RuntimeError('process recorder is closed')
        owned = {}
        copies = {}
        for name, value in arrays.items():
            if value is not None:
                array = np.asarray(value)
                if array.dtype.hasobject:
                    raise ValueError(f'cannot record object array {name}')
                # Different recording fields often name the very same mask or
                # depth array. One owned copy is sufficient for this writer job.
                key = id(array)
                if key not in copies:
                    copies[key] = (array, array.copy())
                owned[name] = copies[key][1]
        name = f'{self.submitted:06d}_frame_{int(frame.frame_id):010d}'
        metadata = _PreparedMetadata(json_value(dict(metadata, frame_id=int(frame.frame_id),
            timestamp_ns=int(frame.timestamp_ns), processed_index=processed_index,
            input_meta=getattr(frame, 'meta', {}))))
        job = (name, metadata, owned, self._pending_references)
        self._put(job)
        self._pending_references = []
        self.submitted += 1

    def _put(self, job):
        while True:
            if self._error is not None:
                raise RuntimeError(f'process recording failed: {self.session_dir}: {self._error}') from self._error
            try:
                self._queue.put(job, timeout=.1)
                return
            except queue.Full:
                continue

    def _worker(self):
        try:
            with (self.session_dir / 'index.jsonl').open('a', encoding='utf-8') as index:
                while True:
                    job = self._queue.get()
                    if job is None:
                        return
                    name, metadata, arrays, references = job
                    for ref_name, ref_meta, ref_arrays in references:
                        self._write_record(self.session_dir / 'references' / f'{ref_name}.json', ref_meta, ref_arrays)
                        self.references_written += 1
                    # submit() has already detached and normalized all metadata;
                    # the arrays descriptors added by _write_record are plain JSON.
                    self._write_record(self.session_dir / 'frames' / f'{name}.json', metadata, arrays)
                    row = dict(frame_id=metadata['frame_id'], timestamp_ns=metadata['timestamp_ns'],
                               processed_index=metadata['processed_index'], file=f'frames/{name}.json')
                    index.write(json.dumps(row) + '\n')
                    index.flush()
                    self.written += 1
        except BaseException as error:
            self._error = error

    def close(self, status='complete'):
        if not self.enabled or self._closed:
            return
        self._closed = True
        try:
            self._put(None)
        finally:
            self._thread.join()
            self._manifest.update(status='failed' if self._error is not None else status,
                                  closed_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                                  submitted_frames=self.submitted, written_frames=self.written,
                                  bytes_written=self.bytes_written,
                                  reference_count=self.references_written,
                                  error=None if self._error is None else repr(self._error))
            self._write_json(self.session_dir / 'manifest.json', self._manifest)
        if self._error is not None:
            raise RuntimeError(f'process recording failed: {self.session_dir}: {self._error}') from self._error
