"""Original English templates without query cleanup for the existing SigLIP2 encoder.

This has no object vocabulary or scene-specific aliases: unknown categories,
attributes, and relationships are passed through to the multilingual model.
"""
from __future__ import annotations

import numpy as np


def normalize_query(text):
    """Compatibility helper: preserve input verbatim without query cleanup."""
    return str(text)


def query_prompts(text, use_templates=True):
    """Use the encoder's original English templates for every input language."""
    text = str(text)
    if not text.strip():
        raise ValueError('请输入要查找的物体名称或描述')
    if not use_templates:
        return [text]
    from falhv2.map_maintainer.object_map.perception.siglip2_encoder import OPENAI_TEMPLATES
    return [template(text) for template in OPENAI_TEMPLATES]


def encode_query(encoder, text, use_templates=True):
    """Use only the shared encoder, with no network service or extra model."""
    text = str(text)
    if not text.strip():
        raise ValueError('请输入要查找的物体名称或描述')
    features = encoder.encode_text([text], use_templates=use_templates)
    features = features.detach().float().cpu().numpy()
    # The encoder averages and normalizes its original template features.
    vector = features.mean(axis=0)
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 1e-8:
        raise ValueError('Text encoder returned an invalid vector')
    return (vector / norm).astype(np.float32, copy=False)
