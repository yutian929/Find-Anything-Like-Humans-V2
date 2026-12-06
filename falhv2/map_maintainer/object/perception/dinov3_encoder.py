"""DINOv3 encoding/PCA adapted from map_test_new/dino_test/encoder.py."""
from contextlib import nullcontext
import math

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModel


class DinoV3Encoder:
    def __init__(self, model_path: str, cfg: dict):
        self.scale = float(cfg.get("scale", 2))
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("dinov3.scale must be finite and positive")
        self.device = torch.device(cfg.get("device", "cuda"))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; set dinov3.device to cpu")
        self.processor = AutoImageProcessor.from_pretrained(
            model_path, local_files_only=True,
        )
        self.model = AutoModel.from_pretrained(
            model_path, local_files_only=True,
        ).eval().to(self.device)
        self.patch_size = int(self.model.config.patch_size)
        self.amp = bool(cfg.get("amp", True)) and self.device.type == "cuda"

    @torch.inference_mode()
    def encode(self, rgb):
        """Return patch features, CLS and resized input (H,W), without padding."""
        if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) <= 0:
            raise ValueError("DINOv3 input must be a nonempty HxWx3 RGB image")
        h, w = rgb.shape[:2]
        p = self.patch_size
        # Align the scaled width first, then derive height from that width
        # to minimize aspect-ratio error. Ties round upward.
        nw = max(p, math.floor(w * self.scale / p + 0.5) * p)
        nh = max(p, math.floor(h * nw / w / p + 0.5) * p)
        image = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        inputs = self.processor(images=image, do_resize=False, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        amp = torch.autocast("cuda", dtype=torch.float16) if self.amp else nullcontext()
        with amp:
            tokens = self.model(**inputs).last_hidden_state
        # HF sequence: CLS, register tokens, spatial patch tokens.
        patches = tokens[0, 1 + self.model.config.num_register_tokens:]
        gh, gw = nh // p, nw // p
        if patches.shape[0] != gh * gw:
            raise RuntimeError(f"Unexpected patch token count: {patches.shape}")
        return (patches.reshape(gh, gw, -1).float().cpu().numpy(),
                tokens[0, 0].float().cpu().numpy(), (nh, nw))


class PCAColorizer:
    def __init__(self, cfg):
        self.mode = cfg.get("mode", "first_frame")
        if self.mode not in ("first_frame", "per_frame"):
            raise ValueError("pca.mode must be first_frame or per_frame")
        self.percentiles = cfg.get("percentiles", [1, 99])
        if len(self.percentiles) != 2 or not 0 <= self.percentiles[0] < self.percentiles[1] <= 100:
            raise ValueError("pca.percentiles must satisfy 0 <= low < high <= 100")
        self.mean = None

    def colorize(self, features):
        gh, gw, channels = features.shape
        x = torch.from_numpy(features.reshape(-1, channels))
        if x.shape[0] < 3:
            raise ValueError("PCA needs at least three patches; increase encoder input resolution")
        if self.mean is None or self.mode == "per_frame":
            self.mean = x.mean(0)
            centered = x - self.mean
            _, vectors = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
            self.components = vectors[:, -3:].flip(1).contiguous()
            # Resolve each eigenvector's arbitrary sign reproducibly.
            rows = self.components.abs().argmax(dim=0)
            signs = self.components[rows, torch.arange(3)].sign()
            self.components *= signs
            scores = (centered @ self.components).numpy()
            self.low, self.high = np.percentile(scores, self.percentiles, axis=0)
        scores = ((x - self.mean) @ self.components).numpy()
        colors = np.clip((scores - self.low) / np.maximum(self.high - self.low, 1e-6), 0, 1)
        return np.rint(colors.reshape(gh, gw, 3) * 255).astype(np.uint8)

    def state(self):
        return dict(pca_mean=self.mean.numpy(), pca_components=self.components.numpy(),
                    pca_low=self.low, pca_high=self.high)
