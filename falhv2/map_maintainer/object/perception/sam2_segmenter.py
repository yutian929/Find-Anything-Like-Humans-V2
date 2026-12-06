"""SAM2 image encoder and box-prompt mask decoder."""
from __future__ import annotations

from contextlib import nullcontext
import time

import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor


def _device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("SAM2 requested CUDA, but CUDA is unavailable")
    return torch.device(value)


class Sam2Segmenter:
    def __init__(self, model_path: str, cfg: dict):
        self.cfg = cfg
        self.device = _device(str(cfg.get("device", "cuda")))
        self.processor = Sam2Processor.from_pretrained(model_path, local_files_only=True)
        self._frame_embeddings = None
        self._original_sizes = None
        self._image_hw = None
        self.last_quality = None
        self.model = Sam2Model.from_pretrained(
            model_path, local_files_only=True
        ).to(self.device).eval()

    def _autocast(self):
        if self.device.type == "cuda" and bool(self.cfg.get("amp", True)):
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    def set_image(self, rgb: np.ndarray):
        """Encode exactly once per frame; subsequent box/point prompts share it."""
        self._frame_embeddings = None
        self._original_sizes = None
        self._image_hw = None
        self.last_quality = None
        inputs = self.processor(images=rgb, return_tensors="pt")
        with torch.inference_mode(), self._autocast():
            self._frame_embeddings = self.model.get_image_embeddings(
                inputs.pixel_values.to(self.device)
            )
        self._original_sizes = inputs["original_sizes"]
        self._image_hw = tuple(rgb.shape[:2])

    def predict(self, rgb: np.ndarray, boxes: np.ndarray):
        """Compatibility entry point for standalone single-batch callers."""
        if not len(boxes):
            self._frame_embeddings = None
            self._original_sizes = None
            self._image_hw = None
            self.last_quality = None
            return np.zeros((0, *rgb.shape[:2]), dtype=bool), np.zeros(0, np.float32)
        self.set_image(rgb)
        return self.predict_boxes(boxes)

    def predict_boxes(self, boxes: np.ndarray):
        """Decode boxes against set_image's frame without resetting embeddings."""
        if self._frame_embeddings is None:
            raise RuntimeError("predict_boxes requires set_image on the current frame")
        boxes = np.asarray(boxes, dtype=np.float32)
        if boxes.shape != (len(boxes), 4) or not np.isfinite(boxes).all():
            raise ValueError("boxes must be finite [N,4] coordinates")
        self.last_quality = None
        if not len(boxes):
            return np.zeros((0, *self._image_hw), dtype=bool), np.zeros(0, np.float32)
        with torch.inference_mode(), self._autocast():
            prompts = self.processor(
                original_sizes=self._original_sizes,
                input_boxes=[boxes.tolist()],
                return_tensors="pt",
            )
            output = self.model(
                image_embeddings=self._frame_embeddings,
                input_boxes=prompts["input_boxes"].to(self.device),
                multimask_output=False,
            )
        logits = self.processor.post_process_masks(
            output.pred_masks.float(), self._original_sizes, binarize=False,
        )[0][:, 0]
        threshold = float(self.cfg.get("mask_threshold", 0.0))
        # Upsample and threshold on the model device; transfer only boolean masks.
        masks = (logits > threshold).cpu().numpy()
        scores = output.iou_scores[0, :, 0].float().cpu().numpy()
        # Threshold stability is a contour-confidence diagnostic, not a
        # completeness or physical instance-count probability. No new forward.
        start = time.perf_counter()
        upper = (logits > threshold + 1.).sum(dim=(-2, -1))
        lower = (logits > threshold - 1.).sum(dim=(-2, -1))
        stability = (upper.float() / lower.clamp_min(1).float()).cpu().numpy()
        presence = (output.object_score_logits.sigmoid()[0, :, 0].float().cpu().numpy()
                    if output.object_score_logits is not None else None)
        self.last_quality = dict(predicted_iou=scores.copy(), stability_score=stability,
                                 object_presence=presence, stability_logit_offset=1.,
                                 quality_compute_ms=(time.perf_counter()-start)*1000.)
        return masks, scores

    @torch.inference_mode()
    def predict_points(self, points):
        """Independent positive-point prompts, reusing the current encoded image.

        Each point is a separate prompt, with no bbox. Highest predicted
        quality mask is selected among three candidates for each prompt.
        """
        if self._frame_embeddings is None:
            raise RuntimeError("predict_points requires set_image or predict on the current image")
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("points must be finite [N,2] image coordinates")
        prompts = self.processor(
            original_sizes=self._original_sizes,
            input_points=[[[point.tolist()] for point in points]],
            input_labels=[[[1] for _ in points]], return_tensors="pt",
        )
        with self._autocast():
            output = self.model(
                image_embeddings=self._frame_embeddings,
                input_points=prompts["input_points"].to(self.device),
                input_labels=prompts["input_labels"].to(self.device),
                multimask_output=True,
            )
        candidates = self.processor.post_process_masks(
            output.pred_masks.float(), self._original_sizes,
            mask_threshold=float(self.cfg.get("validation_mask_threshold", .25)),
        )[0]
        scores = output.iou_scores[0].float()
        best = scores.argmax(dim=1)
        rows = torch.arange(len(points), device=scores.device)
        return candidates[rows, best].cpu().numpy(), scores[rows, best].cpu().numpy()
