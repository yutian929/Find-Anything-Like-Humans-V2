"""SigLIP2 image/text and spatial patch encoding for the live pipeline.

Adapted from TextRegion/TextRegionSegmenter.py (Yao (Ava) Xiao, 2025,
MIT license; see LICENSE.TextRegion). No import of TextRegion or SAM2 is needed.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F


class SigLIP2Encoder:
    def __init__(self, model_path, cfg):
        # Import optional inference dependencies only when the encoder is enabled.
        import open_clip
        from torchvision.transforms import InterpolationMode, v2

        device = cfg.get("device", "cuda")
        dtype = cfg.get("dtype", "bf16")
        resize_method = cfg.get("resize_method", "resize")
        scale = cfg.get("scale", [2016, 672])
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; set siglip2.device to cpu")
        if dtype not in ("bf16", "fp32"):
            raise ValueError("dtype must be bf16 or fp32")
        self.dtype = (torch.bfloat16 if dtype == "bf16" and
                      self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                      else torch.float32)
        if resize_method not in ("resize", "multi_resolution"):
            raise ValueError("Unknown resize_method")
        self.resize_method = resize_method
        if len(scale) != 2 or any(not np.isfinite(v) or v <= 0 for v in scale):
            raise ValueError("siglip2.scale must contain two finite positive sizes")
        self.scale = tuple(scale)
        model_id = "local-dir:" + str(Path(model_path).resolve())
        self.embedding_dim = open_clip.get_model_config(model_id)["embed_dim"]
        self.clip, _, _ = open_clip.create_model_and_transforms(model_id)
        self.clip = self.clip.eval().to(device=self.device, dtype=self.dtype)
        self.model_id = model_id
        self._tokenizer = None
        self.crop_size = self.clip.visual.image_size[0]
        self.patch_size = self.clip.visual.trunk.patch_embed.patch_size[0]
        self.preprocess = v2.Compose([
            v2.Resize((self.crop_size, self.crop_size),
                      interpolation=InterpolationMode.BICUBIC),
            v2.ToDtype(self.dtype, scale=True),
            v2.Normalize([0.5] * 3, [0.5] * 3),
        ])

    @property
    def tokenizer(self):
        """Image-only inference does not require tokenizer files."""
        if self._tokenizer is None:
            import open_clip
            self._tokenizer = open_clip.get_tokenizer(
                self.model_id, local_files_only=True,
            )
        return self._tokenizer

    @staticmethod
    def _rgb(image):
        image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("image must be an H x W x 3 uint8 RGB array")
        return image

    @torch.inference_mode()
    def encode_text(self, texts, use_templates=True):
        """Return normalized [number of texts, embedding dim] vectors.

        Templates reproduce TextRegion's category encoding. Set False for
        complete sentences that should be encoded without prompt expansion.
        """
        texts = [texts] if isinstance(texts, str) else list(texts)
        if not texts:
            raise ValueError("texts cannot be empty")
        result = []
        for text in texts:
            prompts = [template(text) for template in OPENAI_TEMPLATES] if use_templates else [text]
            tokens = self.tokenizer(prompts).to(self.device)
            features = F.normalize(self.clip.encode_text(tokens).float(), dim=-1)
            result.append(F.normalize(features.mean(0), dim=-1))
        return torch.stack(result)

    @torch.inference_mode()
    def encode_image(self, image):
        """Standard SigLIP2 global image vector, shape [1, embedding dim]."""
        image = self._rgb(image)
        x = torch.from_numpy(image.copy()).permute(2, 0, 1).to(self.device).float() / 255
        return F.normalize(self.clip.encode_image(self.preprocess(x)[None]).float(), dim=-1)

    @torch.inference_mode()
    def encode_patches(self, image):
        """Return SigLIP2 patch tokens [1,N,C], grid size, resized image size."""
        image = self._rgb(image)
        if self.resize_method == "multi_resolution":
            h, w = image.shape[:2]
            factor = min(max(self.scale) / max(h, w), min(self.scale) / min(h, w))
            image = cv2.resize(image, (int(w * factor + 0.5), int(h * factor + 0.5)),
                               interpolation=cv2.INTER_LINEAR)
        else:
            image = cv2.resize(image, (self.crop_size, self.crop_size),
                               interpolation=cv2.INTER_LINEAR)
        h, w = image.shape[:2]
        x = torch.from_numpy(image.copy()).permute(2, 0, 1).to(self.device).float() / 255
        batch = [self.preprocess(x)]
        nh, nw = max(h // self.crop_size, 1), max(w // self.crop_size, 1)
        if self.resize_method == "multi_resolution":
            ch, cw = int(np.ceil(h / nh)), int(np.ceil(w / nw))
            for row in range(nh):
                for col in range(nw):
                    y2, x2 = min((row + 1) * ch, h), min((col + 1) * cw, w)
                    y1, x1 = max(y2 - ch, 0), max(x2 - cw, 0)
                    batch.append(self.preprocess(x[:, y1:y2, x1:x2]))
        tokens, _ = self.clip.visual.trunk.forward_intermediates(torch.stack(batch))
        p = self.crop_size // self.patch_size
        grid = (p, p)
        if self.resize_method == "multi_resolution":
            c = tokens.shape[-1]
            maps = tokens.permute(0, 2, 1).reshape(-1, c, p, p)
            combined = F.interpolate(maps[:1], (nh * p, nw * p), mode="bilinear")
            for row in range(nh):
                for col in range(nw):
                    block = combined[:, :, row*p:(row+1)*p, col*p:(col+1)*p]
                    block.copy_(0.5 * block + maps[1 + row*nw + col])
            tokens = combined.flatten(2).transpose(1, 2)
            grid = (nh * p, nw * p)
        return tokens, grid, (h, w)

    @torch.inference_mode()
    def encode(self, rgb):
        """Return float32 spatial [H,W,C] features and resized input (H,W).

        Uses visual trunk patch features before attention pooling. No masks,
        TextRegion patch filtering or modified region attention are applied.
        """
        tokens, (gh, gw), input_hw = self.encode_patches(rgb)
        if tokens.shape[0] != 1 or tokens.shape[1] != gh * gw:
            raise RuntimeError(f"Unexpected SigLIP2 patch shape: {tokens.shape}")
        return tokens[0].reshape(gh, gw, -1).float().cpu().numpy(), input_hw


# Original TextRegion ImageNet prompts, copied below to keep this file standalone.
OPENAI_TEMPLATES = [
    lambda c: f'a bad photo of a {c}.',
    lambda c: f'a photo of many {c}.',
    lambda c: f'a sculpture of a {c}.',
    lambda c: f'a photo of the hard to see {c}.',
    lambda c: f'a low resolution photo of the {c}.',
    lambda c: f'a rendering of a {c}.',
    lambda c: f'graffiti of a {c}.',
    lambda c: f'a bad photo of the {c}.',
    lambda c: f'a cropped photo of the {c}.',
    lambda c: f'a tattoo of a {c}.',
    lambda c: f'the embroidered {c}.',
    lambda c: f'a photo of a hard to see {c}.',
    lambda c: f'a bright photo of a {c}.',
    lambda c: f'a photo of a clean {c}.',
    lambda c: f'a photo of a dirty {c}.',
    lambda c: f'a dark photo of the {c}.',
    lambda c: f'a drawing of a {c}.',
    lambda c: f'a photo of my {c}.',
    lambda c: f'the plastic {c}.',
    lambda c: f'a photo of the cool {c}.',
    lambda c: f'a close-up photo of a {c}.',
    lambda c: f'a black and white photo of the {c}.',
    lambda c: f'a painting of the {c}.',
    lambda c: f'a painting of a {c}.',
    lambda c: f'a pixelated photo of the {c}.',
    lambda c: f'a sculpture of the {c}.',
    lambda c: f'a bright photo of the {c}.',
    lambda c: f'a cropped photo of a {c}.',
    lambda c: f'a plastic {c}.',
    lambda c: f'a photo of the dirty {c}.',
    lambda c: f'a jpeg corrupted photo of a {c}.',
    lambda c: f'a blurry photo of the {c}.',
    lambda c: f'a photo of the {c}.',
    lambda c: f'a good photo of the {c}.',
    lambda c: f'a rendering of the {c}.',
    lambda c: f'a {c} in a video game.',
    lambda c: f'a photo of one {c}.',
    lambda c: f'a doodle of a {c}.',
    lambda c: f'a close-up photo of the {c}.',
    lambda c: f'a photo of a {c}.',
    lambda c: f'the origami {c}.',
    lambda c: f'the {c} in a video game.',
    lambda c: f'a sketch of a {c}.',
    lambda c: f'a doodle of the {c}.',
    lambda c: f'a origami {c}.',
    lambda c: f'a low resolution photo of a {c}.',
    lambda c: f'the toy {c}.',
    lambda c: f'a rendition of the {c}.',
    lambda c: f'a photo of the clean {c}.',
    lambda c: f'a photo of a large {c}.',
    lambda c: f'a rendition of a {c}.',
    lambda c: f'a photo of a nice {c}.',
    lambda c: f'a photo of a weird {c}.',
    lambda c: f'a blurry photo of a {c}.',
    lambda c: f'a cartoon {c}.',
    lambda c: f'art of a {c}.',
    lambda c: f'a sketch of the {c}.',
    lambda c: f'a embroidered {c}.',
    lambda c: f'a pixelated photo of a {c}.',
    lambda c: f'itap of the {c}.',
    lambda c: f'a jpeg corrupted photo of the {c}.',
    lambda c: f'a good photo of a {c}.',
    lambda c: f'a plushie {c}.',
    lambda c: f'a photo of the nice {c}.',
    lambda c: f'a photo of the small {c}.',
    lambda c: f'a photo of the weird {c}.',
    lambda c: f'the cartoon {c}.',
    lambda c: f'art of the {c}.',
    lambda c: f'a drawing of the {c}.',
    lambda c: f'a photo of the large {c}.',
    lambda c: f'a black and white photo of a {c}.',
    lambda c: f'the plushie {c}.',
    lambda c: f'a dark photo of a {c}.',
    lambda c: f'itap of a {c}.',
    lambda c: f'graffiti of the {c}.',
    lambda c: f'a toy {c}.',
    lambda c: f'itap of my {c}.',
    lambda c: f'a photo of a cool {c}.',
    lambda c: f'a photo of a small {c}.',
    lambda c: f'a tattoo of the {c}.',
]
