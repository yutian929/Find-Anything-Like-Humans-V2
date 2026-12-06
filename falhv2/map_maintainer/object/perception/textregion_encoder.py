"""Mask-conditioned TextRegion pooling using the shared SigLIP2 encoder.

Adapted from TextRegion/TextRegionSegmenter.py (Yao (Ava) Xiao, 2025,
MIT license; see LICENSE.TextRegion).
"""
from dataclasses import dataclass
from collections import OrderedDict
from functools import cached_property
import weakref

import numpy as np
import torch
from torch.nn import functional as F

from .siglip2_encoder import SigLIP2Encoder


@dataclass
class ObjectRegionFeatures:
    """Immutable frame results; rows align with detection indices, invalid rows are zero."""
    indices: np.ndarray
    features: torch.Tensor
    valid: torch.Tensor

    @cached_property
    def cpu_arrays(self):
        """One read-only CPU snapshot shared by relations, tracking and recording."""
        features = self.features.detach().float().cpu().numpy()
        valid = self.valid.detach().cpu().numpy()
        features.setflags(write=False)
        valid.setflags(write=False)
        return features, valid

    def select(self, indices):
        """Keep vectors for bbox representatives surviving object refinement."""
        indices = np.asarray(indices, dtype=np.int32)
        rows_by_index = {int(index): row for row, index in enumerate(self.indices)}
        rows = torch.as_tensor([rows_by_index[int(index)] for index in indices],
                               device=self.features.device, dtype=torch.long)
        return ObjectRegionFeatures(indices.copy(), self.features[rows], self.valid[rows])


class TextRegionEncoder(SigLIP2Encoder):
    def __init__(self, model_path, device="cuda", dtype="bf16",
                 resize_method="resize", scale=(2016, 672),
                 remove_global_patch=False, global_patch_threshold=0.07):
        super().__init__(model_path, {
            "device": device, "dtype": dtype,
            "resize_method": resize_method, "scale": scale,
        })
        self.remove_global_patch = bool(remove_global_patch)
        self.global_patch_threshold = float(global_patch_threshold)
        self._kv_cache = None
        self._mask_weight_cache = None

    def encode_patches(self, image):
        # Release the previous frame's projections before allocating new tokens.
        self._kv_cache = None
        self._mask_weight_cache = None
        return super().encode_patches(image)

    # Bound retained patch weights and the large first interpolation result.
    _MASK_WEIGHT_CACHE_LIMIT = 128
    _MASK_RESIZE_BYTES = 64 * 1024 * 1024

    def _mask_weights(self, patch_encoding, image_hw, source_masks):
        tokens, grid, resized_hw = patch_encoding
        count = len(source_masks)
        boolean = source_masks.dtype == np.bool_
        cache = None
        if boolean:
            signature = (tuple(image_hw), tuple(grid), tuple(resized_hw), self.dtype, str(self.device))
            previous = getattr(self, '_mask_weight_cache', None)
            if previous is None or previous[0]() is not tokens or previous[1] != signature:
                previous = (weakref.ref(tokens), signature, OrderedDict())
                self._mask_weight_cache = previous
            cache = previous[2]
            # Content keys also detect in-place changes and deduplicate copies.
            keys = [np.packbits(mask).tobytes() for mask in source_masks]
            missing = {}
            for i, key in enumerate(keys):
                if key not in cache:
                    missing.setdefault(key, i)
            indices = list(missing.values())
        else:
            indices = list(range(count))

        rows = {}
        item_bytes = torch.empty((), dtype=self.dtype).element_size()
        per_mask = max(1, int(resized_hw[0]) * int(resized_hw[1]) * item_bytes)
        chunk_size = max(1, self._MASK_RESIZE_BYTES // per_mask)
        for start in range(0, len(indices), chunk_size):
            selected = indices[start:start + chunk_size]
            if selected == list(range(selected[0], selected[0] + len(selected))):
                source = np.ascontiguousarray(source_masks[selected[0]:selected[-1] + 1])
            else:
                source = source_masks[selected]
            # Boolean masks cross PCIe as one byte/pixel, then cast on device.
            if boolean:
                masks = torch.as_tensor(source, device=self.device).to(dtype=self.dtype)
            else:
                masks = torch.as_tensor(source, device=self.device, dtype=self.dtype)
            if not boolean and not (torch.isfinite(masks) & (masks >= 0) & (masks <= 1)).all():
                raise ValueError("mask weights must be finite and between 0 and 1")
            # Preserve both original interpolation stages, including BF16 rounding.
            resized = F.interpolate(masks[None], resized_hw, mode='bilinear')
            weights = F.interpolate(resized, grid, mode='bilinear').flatten(2)[0].clamp(0, 1)
            del resized, masks
            for row, index in enumerate(selected):
                # Own the small row; never retain a whole chunk via a view.
                rows[index] = weights[row].clone()

        if cache is None:
            return torch.stack([rows[i] for i in range(count)])
        # Keep this request's rows alive even if it exceeds the LRU capacity.
        resolved = {key: cache[key] for key in keys if key in cache}
        resolved.update((key, rows[index]) for key, index in missing.items())
        for key in keys:
            cache[key] = resolved[key]
            cache.move_to_end(key)
            while len(cache) > self._MASK_WEIGHT_CACHE_LIMIT:
                cache.popitem(last=False)
        return torch.stack([resolved[key] for key in keys])

    @torch.inference_mode()
    def _shared_kv(self, tokens, pool):
        """One lazy projection for immutable tokens and fixed inference weights.

        Keep only the most recently pooled frame. A weak token identity avoids
        retaining the image encoding or confusing allocator address reuse with
        the same frame. All pooling callers share this cache.
        """
        autocast = (torch.is_autocast_enabled(tokens.device.type),
                    torch.get_autocast_dtype(tokens.device.type))
        cached = getattr(self, '_kv_cache', None)
        if (cached is not None and cached[0]() is tokens
                and cached[1] is pool and cached[2] == autocast):
            return cached[3], cached[4]
        _, n, _ = tokens.shape
        kv = pool.kv(tokens)
        kv = kv.reshape(1, n, 2, pool.num_heads, pool.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        k = pool.k_norm(k)
        # Preserve TextRegion's original key normalization and mean operations.
        k = pool.k_norm(k.mean(-2, keepdim=True).mean(-1, keepdim=True))
        # Materialize one frame's keys with contiguous head dimensions. A
        # zero-stride head dimension can force SDPA onto its larger math path.
        k = k.repeat(1, 1, v.shape[-2], v.shape[-1])
        self._kv_cache = (weakref.ref(tokens), pool, autocast, k, v)
        return k, v

    @torch.inference_mode()
    def pool_regions(self, tokens, mask_weights, *, remove_global_patch=None,
                     _validated_weights=False):
        """Original TextRegion global-patch removal and modified attention pool.

        mask_weights: [M,N] soft mask coverage on the patch grid. Returns
        normalized [K,C] vectors and [M] boolean keep mask in original order.
        """
        weights = torch.as_tensor(mask_weights, device=self.device, dtype=self.dtype).clone()
        if weights.ndim != 2 or weights.shape[1] != tokens.shape[1]:
            raise ValueError("mask_weights must have shape [M, number of patches]")
        # Internally interpolated/clamped weights already have this invariant.
        # For external weights, read one validation scalar instead of three.
        if not _validated_weights and not (
                torch.isfinite(weights) & (weights >= 0) & (weights <= 1)).all():
            raise ValueError("mask weights must be finite and between 0 and 1")
        filter_global = self.remove_global_patch if remove_global_patch is None else remove_global_patch
        nonempty = weights.sum(1) > 0
        if filter_global and nonempty.any():
            active = weights[nonempty] > 0
            patches = F.normalize(tokens, dim=-1)[0]
            similarity = (patches @ patches.T).float()
            patch_to_region = (similarity @ active.float().T) / active.sum(-1)
            inside = (patch_to_region * active.float().T).sum(-1) / (active.sum(0) + 1e-9)
            outside = (patch_to_region * (~active).float().T).sum(-1) / ((~active).sum(0) + 1e-9)
            weights[:, inside - outside < self.global_patch_threshold] = 0
        keep = weights.sum(1) > 0 if filter_global else nonempty
        weights = weights[keep].clamp(0, 1)
        regions = len(weights)
        if not regions:
            return tokens.new_empty((0, tokens.shape[-1]), dtype=torch.float32), keep
        pool = self.clip.visual.trunk.attn_pool
        _, _, c = tokens.shape
        q = pool.q(pool.latent.expand(regions, -1, -1))
        q = q.reshape(regions, pool.latent_len, pool.num_heads, pool.head_dim).transpose(1, 2)
        k, v = self._shared_kv(tokens, pool)
        k = k.expand(regions, -1, -1, -1)
        v = v.expand(regions, -1, -1, -1)
        q = pool.q_norm(q)
        attention_mask = (weights[:, None, None, :] > 0).expand(-1, pool.num_heads, -1, -1)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask)
        x = x.transpose(1, 2).reshape(regions, pool.latent_len, c)
        x = pool.proj_drop(pool.proj(x))
        x = self.clip.visual.trunk.head_drop(self.clip.visual.trunk.fc_norm(x))
        if pool.latent_len != 1:
            raise ValueError("Expected a SigLIP2 pool with one latent token")
        return F.normalize(x[:, 0].float(), dim=-1), keep

    @torch.inference_mode()
    def encode_regions(self, image, masks):
        """Encode external image-space masks, preserving their original indices."""
        image = self._rgb(image)
        if len(masks) == 0:
            # Validate empty masks without performing an image forward pass.
            return self.encode_regions_from_patches(None, image.shape[:2], masks)
        return self.encode_regions_from_patches(
            self.encode_patches(image), image.shape[:2], masks,
        )

    @torch.inference_mode()
    def encode_regions_from_patches(self, patch_encoding, image_hw, masks, *, remove_global_patch=None):
        """Pool precomputed current-frame SigLIP2 tokens without re-encoding."""
        source_masks = np.asarray(masks)
        if source_masks.ndim != 3 or tuple(source_masks.shape[1:]) != tuple(image_hw):
            raise ValueError("masks must have shape [M,H,W] matching the original RGB image")
        if source_masks.shape[0] == 0:
            return torch.empty((0, self.embedding_dim), device=self.device), torch.empty(0, device=self.device, dtype=torch.bool)
        tokens, _, _ = patch_encoding
        weights = self._mask_weights(patch_encoding, image_hw, source_masks)
        return self.pool_regions(tokens, weights, remove_global_patch=remove_global_patch,
                                 _validated_weights=True)

    @torch.inference_mode()
    def encode_objects(self, image, masks, indices, patch_encoding=None):
        """Encode only post-filter objects, using their unrefined SAM2 masks.

        A mask emptied by global-patch filtering gets an invalid zero row;
        it does not remove its bbox or alter refinement input.
        """
        indices = np.asarray(indices, dtype=np.int32)
        selected_masks = np.asarray(masks)[indices]
        if patch_encoding is None:
            vectors, valid = self.encode_regions(image, selected_masks)
        else:
            vectors, valid = self.encode_regions_from_patches(
                patch_encoding, self._rgb(image).shape[:2], selected_masks,
            )
        aligned = torch.zeros((len(indices), self.embedding_dim),
                              device=self.device, dtype=torch.float32)
        aligned[valid] = vectors
        return ObjectRegionFeatures(indices.copy(), aligned, valid)

    @torch.inference_mode()
    def similarity(self, region_features, text_features):
        """Return cosine similarities and the model's logit transform [K,T].

        The original whole-image logit scale/bias do not calibrate probabilities
        for these masked region features or establish object presence.
        """
        cosine = F.normalize(region_features.float(), dim=-1) @ F.normalize(text_features.float(), dim=-1).T
        logits = cosine * self.clip.logit_scale.float().exp() + self.clip.logit_bias.float()
        return cosine, logits

    def relation_pool(self, patch_encoding, image_hw, *,
                      object_features: ObjectRegionFeatures | None = None,
                      object_masks: np.ndarray | None = None):
        """Pool new regions and reuse current-frame unfiltered object vectors.

        object_masks is the full detection-indexed mask array used to compute
        object_features from these same image patches. Global-patch filtering
        depends on the region batch, so vectors computed with it enabled cannot
        seed this context-independent cache.
        """
        cache = {}
        if object_features is not None and not self.remove_global_patch:
            if object_masks is None:
                raise ValueError("object_masks is required with object_features")
            object_masks = np.asarray(object_masks, dtype=bool)
            if object_masks.ndim != 3 or tuple(object_masks.shape[1:]) != tuple(image_hw):
                raise ValueError("object_masks must have shape [M,H,W] matching the RGB image")
            vectors, valid = object_features.cpu_arrays
            for index, vector, ok in zip(object_features.indices, vectors, valid):
                key = np.packbits(object_masks[int(index)]).tobytes()
                cache[key] = (vector, bool(ok))

        def pool(masks):
            masks = np.asarray(masks, dtype=bool)
            if masks.ndim != 3 or tuple(masks.shape[1:]) != tuple(image_hw):
                raise ValueError("masks must have shape [M,H,W] matching the RGB image")
            if len(masks) == 0:
                return np.empty((0, self.embedding_dim), np.float32), np.empty(0, bool)
            keys = [np.packbits(mask).tobytes() for mask in masks]
            # Pool each uncached mask once, including repeats in one request.
            missing_by_key = {}
            for i, key in enumerate(keys):
                if key not in cache:
                    missing_by_key.setdefault(key, i)
            missing = list(missing_by_key.values())
            if missing:
                vectors, valid = self.encode_regions_from_patches(
                    patch_encoding, image_hw, masks[missing],
                    remove_global_patch=False,
                )
                vectors = vectors.detach().cpu().numpy()
                valid = valid.detach().cpu().numpy()
                row = 0
                for index, ok in zip(missing, valid):
                    cache[keys[index]] = (vectors[row] if ok else np.zeros(self.embedding_dim), bool(ok))
                    row += int(ok)
            return np.stack([cache[key][0] for key in keys]), np.asarray([cache[key][1] for key in keys])

        def support(mask):
            _, grid, resized_hw = patch_encoding
            tensor = torch.as_tensor(mask[None, None], device=self.device, dtype=torch.float32)
            tensor = F.interpolate(tensor, resized_hw, mode='bilinear')
            # Sum of patch coverages, rather than nonzero support, prevents
            # tiny bilinear tails from making a small residual look reliable.
            return float(F.interpolate(tensor, grid, mode='bilinear').sum())

        return pool, support
