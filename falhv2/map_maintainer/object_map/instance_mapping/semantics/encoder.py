"""SigLIP2 TextRegion embeddings for the instance map.

Adapted from TextRegion/TextRegionSegmenter.py (Yao (Ava) Xiao, 2025)
and its local implementation in map_test_new_v8_clean. The MIT license is
included in LICENSE.TextRegion.
"""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def _build_clip(model_id, model_path, device, config):
    """Bind the tested local SigLIP2 checkpoint without filling random CPU tensors."""
    import open_clip

    checkpoint = model_path / "open_clip_model.safetensors"
    vision = config.get("vision_cfg", {})
    if (device.type == "cuda" and model_path.name == "ViT-B-16-SigLIP2-256"
            and config.get("custom_text") is True
            and vision.get("timm_model_name") == "vit_base_patch16_siglip_256"
            and not vision.get("timm_model_pretrained")
            and not config.get("text_cfg", {}).get("hf_model_name")
            and checkpoint.is_file()):
        try:
            return _bind_siglip2(config, checkpoint)
        except (ImportError, AttributeError, TypeError, ValueError, RuntimeError) as exc:
            logging.getLogger(__name__).warning(
                "SigLIP2 meta initialization unavailable (%s), using OpenCLIP", exc)
    return open_clip.create_model(model_id, require_pretrained=True)


def _bind_siglip2(config, checkpoint):
    import open_clip
    from open_clip.transform import PreprocessCfg, merge_preprocess_dict
    from safetensors.torch import load_file

    kwargs = {k: v for k, v in config.items() if k != "custom_text"}
    with torch.device("meta"):
        model = open_clip.CustomTextCLIP(**kwargs)
    state = load_file(str(checkpoint), device="cpu")
    # assign=True preserves checkpoint dtype. Reject unexpected dtypes before binding.
    for name, ref in model.state_dict().items():
        if name not in state or state[name].dtype != ref.dtype:
            raise ValueError(f"Unexpected parameter or dtype for {name}")
    model.load_state_dict(state, strict=True, assign=True)
    if any(t.is_meta for t in model.parameters()) or any(t.is_meta for t in model.buffers()):
        raise RuntimeError("SigLIP2 has uninitialized tensors")
    local = json.loads(checkpoint.with_name("open_clip_config.json").read_text())
    preprocess = merge_preprocess_dict(PreprocessCfg(), local.get("preprocess_cfg", {}))
    preprocess["size"] = model.visual.image_size
    open_clip.set_model_preprocess_cfg(model, preprocess)
    return model


class SemanticEncoder:
    """Pool one frame's patch tokens over its instance masks in one batch."""

    def __init__(
        self,
        model_path,
        device="cuda",
        dtype="bf16",
        resize_method="resize",
        scale=(2016, 1220),
        remove_global_patch=False,
        global_patch_threshold=0.07,
        mask_sampling="area",
        pooling="textregion",
        text_only=False,
    ):
        import open_clip

        if dtype not in ("fp16", "bf16", "fp32"):
            raise ValueError("TextRegion dtype must be fp16, bf16 or fp32")
        if resize_method not in ("resize", "multi_resolution"):
            raise ValueError("TextRegion resize_method must be resize or multi_resolution")
        if len(scale) != 2 or any(not np.isfinite(size) or size < 1 for size in scale):
            raise ValueError("TextRegion scale needs two positive sizes")
        if mask_sampling not in ("coverage", "area", "bilinear"):
            raise ValueError("TextRegion mask_sampling must be coverage, area or bilinear")
        if pooling not in ("siglip", "textregion"):
            raise ValueError("TextRegion pooling must be siglip or textregion")
        if not np.isfinite(global_patch_threshold) or not 0 <= global_patch_threshold <= 2:
            raise ValueError("TextRegion global_patch_threshold must be between 0 and 2")

        self.device = torch.device(device)
        self.dtype = torch.float32
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable for TextRegion. Configure device: cpu.")
            with torch.cuda.device(self.device):
                if dtype == "fp16":
                    self.dtype = torch.float16
                if dtype == "bf16" and torch.cuda.is_bf16_supported():
                    self.dtype = torch.bfloat16

        self.resize_method = resize_method
        self.scale = tuple(scale)
        self.mask_sampling = mask_sampling
        self.pooling = pooling
        self.remove_global_patch = remove_global_patch
        self.global_patch_threshold = float(global_patch_threshold)
        model_path = Path(model_path).expanduser().resolve()
        self.model_id = "local-dir:" + str(model_path)
        config = open_clip.get_model_config(self.model_id)
        self.embedding_dim = config["embed_dim"]
        self.clip = _build_clip(self.model_id, model_path, self.device, config).eval()
        self._tokenizer = None
        if text_only:
            # Snapshot queries already have image embeddings. Release the
            # vision tower before moving the text encoder onto the GPU.
            self.clip.visual = None
        self.clip.to(device=self.device, dtype=self.dtype)
        if text_only:
            return
        self.trunk = self.clip.visual.trunk
        self.crop_size = self.trunk.patch_embed.img_size[0]
        self.patch_grid = self.trunk.patch_embed.grid_size[0]
        self.pool = self.trunk.attn_pool

    def _image_tokens(self, rgb):
        crop = self.crop_size
        if self.resize_method == "resize":
            views = [cv2.resize(rgb, (crop, crop), interpolation=cv2.INTER_LINEAR)]
            rows = cols = 1
            source_hw = (crop, crop)
        else:
            height, width = rgb.shape[:2]
            factor = min(max(self.scale) / max(height, width), min(self.scale) / min(height, width))
            height, width = max(1, round(height * factor)), max(1, round(width * factor))
            image = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_LINEAR)
            source_hw = image.shape[:2]
            rows, cols = max(1, height // crop), max(1, width // crop)

            # Tile view boundaries coincide with the image fractions used to sample masks.
            ys = np.linspace(0, height, rows + 1, dtype=int)
            xs = np.linspace(0, width, cols + 1, dtype=int)
            views = [cv2.resize(image, (crop, crop), interpolation=cv2.INTER_AREA)]
            if rows * cols > 1:
                for row in range(rows):
                    for col in range(cols):
                        tile = image[ys[row]:ys[row + 1], xs[col]:xs[col + 1]]
                        views.append(cv2.resize(tile, (crop, crop), interpolation=cv2.INTER_CUBIC))

        batch = torch.as_tensor(np.stack(views), device=self.device)
        batch = batch.permute(0, 3, 1, 2).to(dtype=self.dtype).mul_(2 / 255).sub_(1)
        tokens = self.trunk.forward_features(batch)
        patch = self.patch_grid
        grid = (rows * patch, cols * patch)
        if len(views) > 1:
            maps = tokens.transpose(1, 2).reshape(len(views), -1, patch, patch)
            tiles = maps[1:].reshape(rows, cols, -1, patch, patch).permute(2, 0, 3, 1, 4)
            local_features = tiles.reshape(-1, *grid)
            global_features = F.interpolate(maps[:1], grid, mode="bilinear", align_corners=False)[0]
            tokens = (local_features + global_features).mul_(0.5).reshape(1, -1, grid[0] * grid[1])
            tokens = tokens.transpose(1, 2)
        return tokens[0], grid, source_hw

    def _patch_masks(self, masks, grid, source_hw):
        if self.mask_sampling in ("area", "coverage"):
            height, width = grid
            covers = [cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_AREA)
                      for mask in masks]
            coverage = torch.as_tensor(np.stack(covers), device=self.device).flatten(1)
            return coverage if self.mask_sampling == "coverage" else coverage > 0

        # The reference implementation samples two bilinear grids. Bound the
        # expanded mask batches for the large multi-resolution setting.
        bytes_per_image = source_hw[0] * source_hw[1] * 4
        chunk_size = max(1, 32 * 1024**2 // bytes_per_image)
        coverage = []
        for start in range(0, len(masks), chunk_size):
            chunk = np.ascontiguousarray(masks[start:start + chunk_size])
            tensor = torch.as_tensor(chunk, device=self.device).to(self.dtype)[None]
            resized = F.interpolate(tensor, source_hw, mode="bilinear", align_corners=False)
            coverage.append(F.interpolate(resized, grid, mode="bilinear", align_corners=False)[0].flatten(1) > 0)
        return torch.cat(coverage)

    def _without_global_patches(self, tokens, active):
        normalized = F.normalize(tokens.float(), dim=-1)
        members = active.float()
        # Dot products with each region mean sum the same pairwise cosine scores
        # as the original global-patch filter with linear memory in patch count.
        region_means = (members @ normalized) / members.sum(1, keepdim=True).clamp_min_(1)
        similarity = region_means @ normalized.T
        inside = (similarity * members).sum(0) / members.sum(0).clamp_min_(1)
        outside = (similarity * (1 - members)).sum(0) / (1 - members).sum(0).clamp_min_(1)
        return active & (inside - outside >= self.global_patch_threshold)

    def _pool_regions(self, tokens, coverage):
        count = coverage.sum(dim=1, keepdim=True)
        if self.pooling == "siglip":
            # Every region shares the frame's keys and values. Fractional
            # coverage weights the learned attention at mask boundaries.
            pool = self.pool
            heads, dim = pool.num_heads, pool.head_dim
            key, value = pool.kv(tokens).chunk(2, dim=-1)
            query = pool.q_norm(pool.q(pool.latent).reshape(heads, 1, dim))
            key = pool.k_norm(key.reshape(-1, heads, dim).transpose(0, 1))
            logits = (query @ key.transpose(1, 2)).squeeze(1).float() * pool.scale
            logits = logits[None] + coverage.log()[:, None, :]
            # An empty mask has no valid softmax distribution.
            weights = logits.masked_fill((count == 0)[:, :, None], 0).softmax(dim=-1)
            value = value.reshape(-1, heads, dim).transpose(0, 1)
            pooled = torch.einsum("mhp,hpd->mhd", weights, value.float()).flatten(1)
            pooled = pool.proj_drop(pool.proj(pooled.to(self.dtype)))
            pooled = pooled + pool.mlp(pool.norm(pooled))
        else:
            # TextRegion replaces every key by the same mean. Average the
            # values without materializing repeated keys or attention heads.
            weight, bias = self.pool.kv.weight, self.pool.kv.bias
            start = weight.shape[0] // 2
            values = F.linear(tokens, weight[start:], None if bias is None else bias[start:])
            pooled = (coverage @ values.float()) / count.clamp_min(1e-12)
            pooled = self.pool.proj_drop(self.pool.proj(pooled.to(self.dtype)))
        pooled = self.trunk.head_drop(self.trunk.fc_norm(pooled))
        normalized = F.normalize(pooled.float(), dim=-1)
        return torch.where((count > 0) & torch.isfinite(normalized).all(dim=1, keepdim=True), normalized, 0)

    @torch.inference_mode()
    def encode(self, rgb, masks):
        """Return normalized float32 rows, with zero rows for empty masks."""
        if self.clip.visual is None:
            raise ValueError("Image encoding requires a vision tower")
        rgb = np.asarray(rgb)
        masks = np.asarray(masks, dtype=np.bool_)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
            raise ValueError("TextRegion expects a nonempty H x W x 3 uint8 RGB image")
        if masks.shape == (0,):
            masks = masks.reshape(0, *rgb.shape[:2])
        if masks.ndim != 3 or masks.shape[1:] != rgb.shape[:2]:
            raise ValueError("TextRegion expects masks with shape [M, H, W] aligned to RGB")
        if len(masks) == 0:
            return np.empty((0, self.embedding_dim), dtype=np.float32)

        tokens, grid, source_hw = self._image_tokens(rgb)
        coverage = self._patch_masks(masks, grid, source_hw).float()
        if self.remove_global_patch:
            coverage *= self._without_global_patches(tokens, coverage > 0)
        return self._pool_regions(tokens, coverage).cpu().numpy()

    @torch.inference_mode()
    def encode_crops(self, crops):
        """Score small RGB evidence crops using the existing SigLIP image tower."""
        images = np.stack([cv2.resize(rgb, (self.crop_size, self.crop_size),
                                      interpolation=cv2.INTER_CUBIC) for rgb in crops])
        batch = torch.as_tensor(images, device=self.device).permute(0, 3, 1, 2)
        batch = (batch.float() / 127.5 - 1).to(self.dtype)
        return self.clip.encode_image(batch, normalize=True).float().cpu().numpy()

    def prepare_tokenizer(self):
        """Load local tokenization resources without running text inference."""
        if self._tokenizer is None:
            from open_clip import get_tokenizer

            self._tokenizer = get_tokenizer(self.model_id, local_files_only=True)

    @torch.inference_mode()
    def encode_text(self, texts):
        """Encode one or more raw queries into compatible normalized rows."""
        self.prepare_tokenizer()
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("TextRegion needs at least one nonempty text query")
        encoded = self.clip.encode_text(self._tokenizer(texts).to(self.device))
        return F.normalize(encoded.float(), dim=-1).cpu().numpy()
