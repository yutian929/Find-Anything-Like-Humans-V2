"""Decode SAM2 masks from YOLOE boxes in the original image coordinates."""

from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch


MASK_THRESHOLD = 0.05


class Sam2BoxSegmenter:
    def __init__(self, model_path, device, precision, *, mask_threshold=MASK_THRESHOLD):
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_dir():
            raise FileNotFoundError(f"SAM2 model directory not found: {self.model_path}")
        from transformers import Sam2Model, Sam2Processor

        self.device = device
        self.precision = precision
        self.mask_threshold = mask_threshold
        self.processor = Sam2Processor.from_pretrained(self.model_path, local_files_only=True)
        self.model = Sam2Model.from_pretrained(self.model_path, local_files_only=True).to(device).eval()

    def _autocast(self):
        if self.device.type == "cuda" and self.precision == "fp16":
            return torch.autocast("cuda", dtype=torch.float16)
        return nullcontext()

    @torch.inference_mode()
    def predict(self, bgr, boxes):
        """Encode the image once, then decode one mask per input box in order."""
        if not boxes:
            masks = np.zeros((0, *bgr.shape[:2]), dtype=bool)
            return masks, np.empty(0, dtype=np.float32), {"sam2_encoder": 0.0, "sam2_decoder": 0.0}

        started = perf_counter()
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self.processor(images=rgb, return_tensors="pt")
        with self._autocast():
            embeddings = self.model.get_image_embeddings(image.pixel_values.to(self.device))
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        encoded = perf_counter()

        prompts = self.processor(
            original_sizes=image.original_sizes,
            input_boxes=[[box["xyxy"] for box in boxes]],
            return_tensors="pt",
        )
        with self._autocast():
            result = self.model(
                image_embeddings=embeddings,
                input_boxes=prompts.input_boxes.to(self.device),
                multimask_output=False,
            )
        logits = self.processor.post_process_masks(
            result.pred_masks.float(), image.original_sizes, binarize=False,
        )[0][:, 0]
        masks = (logits > self.mask_threshold).cpu().numpy()
        scores = result.iou_scores[0, :, 0].float().cpu().numpy()
        return masks, scores, {
            "sam2_encoder": (encoded - started) * 1000,
            "sam2_decoder": (perf_counter() - encoded) * 1000,
        }


def instance_id_image(masks):
    """Give each pixel a single ID, with smaller masks taking priority in overlaps."""
    areas = np.asarray([cv2.countNonZero(mask) for mask in masks.view(np.uint8)], dtype=np.int64)
    ids = np.zeros(masks.shape[1:], dtype=np.uint16)
    for index in np.argsort(-areas, kind="stable"):
        np.copyto(ids, np.uint16(index + 1), where=masks[index])
    return ids, areas
