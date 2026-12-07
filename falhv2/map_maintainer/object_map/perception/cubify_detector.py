"""Thin inference wrapper around the bundled Cubify Anything sources."""
from __future__ import annotations

import copy
from contextlib import nullcontext

import cv2
import numpy as np
import torch

from falhv2.map_maintainer.object_map.cubifyanything.cubify_transformer import make_cubify_transformer
from falhv2.map_maintainer.object_map.cubifyanything.preprocessor import Augmentor, Preprocessor, move_input_to_current_device
from falhv2.map_maintainer.object_map.cubifyanything.vit import Attention, ViT


def _device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Cubify requested CUDA, but CUDA is unavailable")
    return torch.device(value)


class CubifyDetector:
    def __init__(self, checkpoint_path: str, cfg: dict):
        self.cfg = cfg
        self.device = _device(str(cfg.get("device", "cuda")))
        ratio = int(cfg.get("depth_downsample", 4))
        if ratio not in (1, 2, 4):
            raise ValueError("cubify.depth_downsample must be 1, 2, or 4")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = checkpoint["model"]
        dimension = int(state["backbone.0.patch_embed.proj.weight"].shape[0])
        self.model = make_cubify_transformer(dimension=dimension, depth_model=True).eval()
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.augmentor = Augmentor(("wide/image", "wide/depth"))
        self.preprocessor = Preprocessor()

        cache_static = bool(cfg.get("cache_static", True))
        use_sdpa = str(cfg.get("attention", "sdpa")) == "sdpa"
        for module in self.model.modules():
            if hasattr(module, "top_k_test"):
                module.top_k_test = int(cfg.get("max_detections", 48))
            if hasattr(module, "topk_per_image"):
                module.topk_per_image = int(cfg.get("max_detections", 48))
            if isinstance(module, ViT):
                module.cache_positions = cache_static
                if not cache_static:
                    module._absolute_position_cache.clear()
            if isinstance(module, Attention):
                module.use_sdpa = use_sdpa

    def _autocast(self):
        if self.device.type == "cuda" and bool(self.cfg.get("amp", True)):
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def predict(self, sample: dict):
        rgb = np.moveaxis(sample["wide"]["image"][0].numpy(), 0, -1)
        depth = sample["wide"]["depth"][0].numpy()
        height, width = rgb.shape[:2]
        scale = min(1.0, int(self.cfg.get("max_side", 1024)) / max(height, width))
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        ratio = int(self.cfg.get("depth_downsample", 4))
        depth_width = max(1, round(resized_width / ratio))
        depth_height = max(1, round(resized_height / ratio))

        if (resized_width, resized_height) != (width, height):
            rgb = cv2.resize(
                rgb, (resized_width, resized_height), interpolation=cv2.INTER_AREA
            )
        depth = cv2.resize(
            depth, (depth_width, depth_height), interpolation=cv2.INTER_NEAREST
        )

        model_sample = dict(sample)
        model_sample["wide"] = {
            "image": torch.from_numpy(np.moveaxis(rgb, -1, 0).copy())[None],
            "depth": torch.from_numpy(np.ascontiguousarray(depth, dtype=np.float32))[None],
        }
        model_sample["sensor_info"] = copy.deepcopy(sample["sensor_info"])
        image_info = model_sample["sensor_info"].wide.image.resize(
            (resized_width, resized_height)
        )
        model_sample["sensor_info"].wide.image = image_info
        model_sample["sensor_info"].wide.depth = (
            model_sample["sensor_info"].wide.depth.resize((depth_width, depth_height))
        )

        if bool(self.cfg.get("cache_static", True)):
            intrinsic = image_info.K.detach().cpu().numpy()
            self.model.pos_embedding.cache_input_key = (
                tuple(image_info.size), str(image_info.K.dtype), intrinsic.tobytes()
            )
        else:
            self.model.pos_embedding.cache_input_key = None

        packaged = self.augmentor.package(model_sample)
        packaged = move_input_to_current_device(packaged, next(self.model.parameters()))
        packaged = self.preprocessor.preprocess([packaged])
        with torch.inference_mode(), self._autocast():
            prediction = self.model(packaged)[0]

        prediction = prediction[
            prediction.scores >= float(self.cfg.get("score_thresh", 0.4))
        ]
        if len(prediction):
            prediction = prediction[prediction.scores.argsort(descending=True)]
            prediction = prediction[: int(self.cfg.get("max_detections", 48))]
            prediction.pred_boxes[:, [0, 2]] /= resized_width / width
            prediction.pred_boxes[:, [1, 3]] /= resized_height / height
            prediction.pred_boxes[:, [0, 2]].clamp_(0, width - 1)
            prediction.pred_boxes[:, [1, 3]].clamp_(0, height - 1)
        return prediction
