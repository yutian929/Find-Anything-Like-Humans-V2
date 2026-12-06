"""Small, durable visual-query library, separate from the live map registry."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import uuid

import cv2
import numpy as np


def unit_vector(value):
    vector = np.asarray(value, dtype=np.float32)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError('无效的区域向量')
    return vector / norm


def encoder_signature(encoder):
    """Record settings that define the region feature space, not just its size."""
    return dict(model_id=encoder.model_id, embedding_dim=int(encoder.embedding_dim),
                resize_method=encoder.resize_method, scale=list(encoder.scale),
                crop_size=int(encoder.crop_size), patch_size=int(encoder.patch_size),
                dtype=str(encoder.dtype),
                remove_global_patch=bool(encoder.remove_global_patch),
                global_patch_threshold=float(encoder.global_patch_threshold),
                feature_format='textregion-mask-pool-v1')


class PresetVectorStore:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()

    def list(self):
        records = []
        for path in sorted(self.directory.glob('*/metadata.json')):
            try:
                record = json.loads(path.read_text(encoding='utf-8'))
                if (path.parent.name == record['id'] and self._valid_id(record['id'])
                        and isinstance(record['label'], str)
                        and (path.parent / 'feature.npy').is_file()):
                    records.append(record)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(records, key=lambda r: (r['label'], r['id']))

    @staticmethod
    def _valid_id(value):
        return isinstance(value, str) and len(value) == 32 and all(c in '0123456789abcdef' for c in value)

    def load(self, sample_id, signature):
        if not self._valid_id(sample_id):
            raise ValueError('无效的样本 ID')
        path = self.directory / sample_id
        metadata = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
        if metadata.get('signature') != signature:
            raise ValueError('样本的编码模型或配置与当前地图不一致，请重新采集')
        vector = unit_vector(np.load(path / 'feature.npy', allow_pickle=False))
        if vector.shape != (signature['embedding_dim'],):
            raise ValueError('样本向量维度与当前编码器不一致')
        return vector, metadata

    def save(self, label, vector, signature, rgb, mask, *, frame_id, box):
        label = str(label).strip()
        if not label or len(label) > 120:
            raise ValueError('请输入 1～120 个字符的样本名称')
        vector = unit_vector(vector)
        if vector.shape != (signature['embedding_dim'],):
            raise ValueError('区域向量维度错误')
        sample_id = uuid.uuid4().hex
        metadata = dict(id=sample_id, label=label, signature=signature,
                        created_at=datetime.now(timezone.utc).isoformat(),
                        frame_id=int(frame_id), image_hw=list(rgb.shape[:2]),
                        box=np.asarray(box).tolist())
        self.directory.mkdir(parents=True, exist_ok=True)
        staging = self.directory / ('.tmp-' + sample_id)
        staging.mkdir()
        try:
            np.save(staging / 'feature.npy', vector.astype(np.float32), allow_pickle=False)
            (staging / 'metadata.json').write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
            for name, pixels in [('rgb.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)),
                                 ('mask.png', np.asarray(mask, np.uint8) * 255)]:
                if not cv2.imwrite(str(staging / name), pixels):
                    raise OSError(f'无法保存 {name}')
            # Publish one complete record; interrupted temporary records are ignored.
            os.replace(staging, self.directory / sample_id)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return metadata
