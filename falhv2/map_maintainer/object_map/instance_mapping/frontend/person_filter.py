"""Segment people and reject instance masks that overlap them."""

from pathlib import Path

import cv2
import numpy as np


class PersonMask:
    def __init__(self, model_path: str, cfg: dict):
        from ultralytics import YOLO

        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        self.model = YOLO(model_path)
        self.cfg = cfg

    def predict(self, rgb: np.ndarray) -> np.ndarray:
        result = self.model.predict(
            source=cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            classes=[0],
            imgsz=int(self.cfg["image_size"]),
            conf=float(self.cfg["confidence"]),
            iou=float(self.cfg["iou_threshold"]),
            max_det=int(self.cfg["max_people"]),
            device=str(self.cfg["device"]),
            quantize=self.cfg["quantize"],
            retina_masks=True, rect=True, verbose=False,
        )[0]
        height, width = rgb.shape[:2]
        union = np.zeros((height, width), dtype=bool)
        if result.boxes is None or len(result.boxes) == 0 or result.masks is None:
            return union
        for mask in result.masks.data.cpu().numpy():
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            union |= mask > 0.5
        return union


def person_overlap(masks: np.ndarray, person_union: np.ndarray, threshold: float):
    if masks.ndim != 3 or masks.shape[1:] != person_union.shape:
        raise ValueError("Person and instance masks must use the same image grid")
    overlap = np.zeros(len(masks), dtype=np.int64)
    fraction = np.zeros(len(masks), dtype=np.float64)
    if len(masks) and person_union.any():
        area = np.count_nonzero(masks, axis=(1, 2))
        overlap = np.count_nonzero(masks[:, person_union], axis=1)
        np.divide(overlap, area, out=fraction, where=area > 0)
    return fraction > threshold, fraction, overlap
