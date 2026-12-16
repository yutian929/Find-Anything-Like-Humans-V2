"""Combine independent person detections with human silhouettes from SAM2."""

from pathlib import Path

import cv2
import numpy as np


HUMAN_LABELS = frozenset({
    "person", "people", "human", "pedestrian", "adult", "man", "woman", "child", "boy", "girl", "baby",
    "head", "hand", "arm", "leg", "foot",
})


def person_proposals(proposals):
    # Exact classes only. A label such as "person detector" is still an object.
    return np.asarray([p["label"].strip().casefold() in HUMAN_LABELS for p in proposals], dtype=bool)


def extend_people(confirmed, fragments, min_overlap):
    """Evaluate all fragments against the same seed to avoid growing through a chain of false positives."""
    if not fragments or not confirmed.any():
        return confirmed
    union = confirmed.copy()
    for mask in fragments:
        area = np.count_nonzero(mask)
        if area and np.count_nonzero(mask & confirmed) >= min_overlap * area:
            union |= mask
    return union


def pad_people(mask, pixels, depth, depth_limits, depth_jump_m):
    """Cover mixed edge pixels, keeping measured background behind the silhouette."""
    if not pixels or not mask.any():
        return mask
    padded = cv2.dilate(mask.view(np.uint8), None, iterations=pixels).view(bool)
    if depth is None:
        return padded
    lo, hi = depth_limits
    valid = (depth >= lo) & (depth <= hi)
    # Only the added rim can be waived. A missing measurement cannot prove separation.
    nearest = cv2.erode(np.where(mask & valid, depth, np.inf), None, iterations=pixels)
    padded &= mask | ~valid | (depth <= nearest + depth_jump_m)
    return padded


class PersonMask:
    def __init__(self, model_path: str, cfg: dict):
        from ultralytics import YOLO

        if not Path(model_path).is_file():
            raise FileNotFoundError(model_path)
        self.model = YOLO(model_path)
        self.cfg = cfg

    def predict(self, rgb: np.ndarray, *, seed=None) -> np.ndarray:
        return self.combine(self.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), seed)

    def supports_overlap(self):
        predictor = getattr(self.model, "predictor", None)
        return (getattr(predictor, "done_warmup", False) is True
                and hasattr(getattr(predictor, "_lock", None), "__enter__")
                and all(callable(getattr(predictor, k, None))
                        for k in ("preprocess", "inference", "postprocess")))

    def detect_on_stream(self, bgr, stream):
        from time import perf_counter
        import torch

        start = perf_counter()
        with torch.inference_mode(), torch.cuda.stream(stream):
            detection = self.detect(bgr, warmed=True)
            stream.synchronize()
        return detection, (perf_counter() - start) * 1000

    def detect(self, bgr, *, warmed=False):
        confidence = float(self.cfg["confidence"])
        fragment_confidence = float(self.cfg.get("fragment_confidence", confidence))
        if warmed:
            predictor = self.model.predictor
            # Same immutable settings and single-image batch as warmup. Avoid
            # Ultralytics' global CUDA profiling barriers between stages.
            with predictor._lock:
                images = [bgr]
                predictor.batch = (["image0.jpg"], images, [""])
                tensor = predictor.preprocess(images)
                output = predictor.inference(tensor)
                result = predictor.postprocess(output, tensor, images)[0]
        else:
            result = self.model.predict(
                source=bgr,
                classes=[0],
                imgsz=int(self.cfg["image_size"]),
                conf=min(confidence, fragment_confidence),
                iou=float(self.cfg["iou_threshold"]),
                max_det=int(self.cfg["max_people"]),
                device=str(self.cfg["device"]),
                quantize=self.cfg["quantize"],
                retina_masks=True, rect=True, verbose=False,
            )[0]
        height, width = bgr.shape[:2]
        union = np.zeros((height, width), dtype=bool)
        if result.boxes is None or len(result.boxes) == 0 or result.masks is None:
            return union, []
        fragments = []
        for mask, score in zip(result.masks.data.cpu().numpy(), result.boxes.conf.tolist()):
            if mask.shape != (height, width):
                mask = cv2.resize(mask.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
            if score >= confidence:
                union |= mask > 0.5
            else:
                fragments.append(mask > 0.5)
        return union, fragments

    def combine(self, detection, seed):
        union, fragments = detection
        if seed is not None:
            union = union | seed
        return extend_people(union, fragments, self.cfg.get("fragment_min_overlap", 0.05))


def person_overlap(masks: np.ndarray, person_union: np.ndarray, threshold: float):
    if masks.ndim != 3 or masks.shape[1:] != person_union.shape:
        raise ValueError("Person and instance masks must use the same image grid")
    overlap = np.zeros(len(masks), dtype=np.int64)
    fraction = np.zeros(len(masks), dtype=np.float64)
    if len(masks) and person_union.any():
        # Count only within the person bounds. Avoid materializing an N x H x W intersection.
        x, y, w, h = cv2.boundingRect(person_union.view(np.uint8))
        roi = np.s_[y:y+h, x:x+w]
        people = person_union[roi]
        area = np.zeros(len(masks), dtype=np.int64)
        for i, mask in enumerate(masks):
            overlap[i] = np.count_nonzero(mask[roi] & people)
            if overlap[i]:
                area[i] = np.count_nonzero(mask)
        np.divide(overlap, area, out=fraction, where=area > 0)
    return fraction > threshold, fraction, overlap
