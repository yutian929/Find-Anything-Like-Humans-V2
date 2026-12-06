"""YOLO segmentation and fast 2D removal of person Cubify proposals."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PersonSegmentation:
    boxes: np.ndarray
    scores: np.ndarray
    masks: np.ndarray


@dataclass(frozen=True)
class PersonFilterResult:
    keep: np.ndarray
    object_person_ratio: np.ndarray
    intersection_pixels: np.ndarray
    candidate: np.ndarray


class YoloPersonSegmenter:
    def __init__(self, model_path: str, cfg: dict):
        from ultralytics import YOLO

        self.cfg = cfg
        self.model = YOLO(model_path)

    def predict(self, rgb: np.ndarray) -> PersonSegmentation:
        # Ultralytics treats numpy images as OpenCV/BGR input.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        quantize = self.cfg.get("quantize")
        if quantize is None:
            # Accept the former boolean setting without passing Ultralytics its
            # deprecated `half` keyword.
            quantize = 16 if bool(self.cfg.get("half", True)) else 32
        results = self.model.predict(
            source=bgr,
            imgsz=self.cfg.get("image_size", 640),
            conf=float(self.cfg.get("confidence", 0.35)),
            iou=float(self.cfg.get("iou_threshold", 0.7)),
            classes=[int(self.cfg.get("person_class_id", 0))],
            max_det=int(self.cfg.get("max_people", 10)),
            device=str(self.cfg.get("device", "cuda")),
            quantize=quantize,
            rect=bool(self.cfg.get("rect", True)),
            retina_masks=True,
            verbose=False,
        )[0]
        height, width = rgb.shape[:2]
        if results.boxes is None or len(results.boxes) == 0:
            return PersonSegmentation(
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty(0, dtype=np.float32),
                masks=np.zeros((0, height, width), dtype=bool),
            )
        boxes = results.boxes.xyxy.float().cpu().numpy().astype(np.float32)
        scores = results.boxes.conf.float().cpu().numpy().astype(np.float32)
        if results.masks is None:
            masks = np.zeros((len(boxes), height, width), dtype=bool)
        else:
            masks = results.masks.data.detach().cpu().numpy()
            if masks.shape[1:] != (height, width):
                masks = np.stack([
                    cv2.resize(
                        mask, (width, height), interpolation=cv2.INTER_NEAREST
                    )
                    for mask in masks
                ])
            masks = masks > float(self.cfg.get("mask_threshold", 0.5))
        return PersonSegmentation(boxes=boxes, scores=scores, masks=masks)


class PersonSurfaceFilter:
    """Reject Cubify proposals whose SAM2 surface is mostly a person mask.

    Expanded 2D boxes are only a cheap broad-phase test.  The rejection
    decision is always made from the pixel overlap between the Cubify/SAM2
    mask and the union of YOLO person masks.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def _erode(self, mask: np.ndarray, key: str) -> np.ndarray:
        size = max(1, int(self.cfg.get(key, 1)))
        if size <= 1:
            return mask.astype(bool, copy=False)
        if size % 2 == 0:
            size += 1
        return cv2.erode(
            mask.astype(np.uint8), np.ones((size, size), np.uint8)
        ).astype(bool)

    @staticmethod
    def _mask_bounds(mask: np.ndarray) -> np.ndarray | None:
        ys, xs = np.nonzero(mask)
        if not len(xs):
            return None
        return np.array(
            [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1],
            dtype=np.float32,
        )

    @staticmethod
    def _intersects(box: np.ndarray, candidates: np.ndarray) -> bool:
        return bool(np.any(
            (box[2] > candidates[:, 0])
            & (box[0] < candidates[:, 2])
            & (box[3] > candidates[:, 1])
            & (box[1] < candidates[:, 3])
        ))

    def match(
        self, person_boxes: np.ndarray, person_masks: np.ndarray,
        cubify_boxes: np.ndarray, cubify_masks: np.ndarray,
    ) -> PersonFilterResult:
        box_count = len(cubify_masks)
        keep = np.ones(box_count, dtype=bool)
        ratios = np.zeros(box_count, dtype=np.float32)
        intersections = np.zeros(box_count, dtype=np.int32)
        candidates = np.zeros(box_count, dtype=bool)
        if not box_count or not len(person_masks):
            return PersonFilterResult(keep, ratios, intersections, candidates)

        person_masks = np.asarray(person_masks, dtype=bool)
        cubify_masks = np.asarray(cubify_masks, dtype=bool)
        if person_masks.ndim != 3 or cubify_masks.ndim != 3:
            return PersonFilterResult(keep, ratios, intersections, candidates)
        if person_masks.shape[1:] != cubify_masks.shape[1:]:
            return PersonFilterResult(keep, ratios, intersections, candidates)

        person_union = np.any(person_masks, axis=0)
        if not np.any(person_union):
            return PersonFilterResult(keep, ratios, intersections, candidates)

        expand = max(0.0, float(self.cfg.get("candidate_bbox_expand_px", 10)))
        person_boxes = np.asarray(person_boxes, dtype=np.float32).reshape(-1, 4)
        broad_boxes: list[np.ndarray] = []
        for index, mask in enumerate(person_masks):
            box = person_boxes[index].copy() if index < len(person_boxes) else None
            if box is None or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                box = self._mask_bounds(mask)
            if box is not None:
                box = box.astype(np.float32, copy=True)
                box[:2] -= expand
                box[2:] += expand
                broad_boxes.append(box)
        if not broad_boxes:
            return PersonFilterResult(keep, ratios, intersections, candidates)
        broad_boxes_array = np.stack(broad_boxes)

        cubify_boxes = np.asarray(cubify_boxes, dtype=np.float32).reshape(-1, 4)
        minimum_object = int(self.cfg.get("min_object_pixels", 50))
        minimum_person = int(self.cfg.get("min_person_pixels", 30))
        minimum_ratio = float(self.cfg.get("min_person_ratio", 0.65))

        for index, mask in enumerate(cubify_masks):
            box = cubify_boxes[index] if index < len(cubify_boxes) else None
            if box is None or not np.isfinite(box).all() or np.any(box[2:] <= box[:2]):
                box = self._mask_bounds(mask)
            if box is None or not self._intersects(box, broad_boxes_array):
                continue
            candidates[index] = True

            object_mask = self._erode(mask, "object_mask_erosion")
            object_pixels = int(np.count_nonzero(object_mask))
            if object_pixels < minimum_object:
                continue
            person_pixels = int(np.count_nonzero(object_mask & person_union))
            ratio = person_pixels / object_pixels
            intersections[index] = person_pixels
            ratios[index] = ratio
            if person_pixels >= minimum_person and ratio >= minimum_ratio:
                keep[index] = False

        return PersonFilterResult(keep, ratios, intersections, candidates)
