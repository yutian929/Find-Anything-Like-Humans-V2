"""Load a YOLOE-PF checkpoint and return detections in original image pixels."""

from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path
import re
from threading import Lock

import numpy as np
import torch
from torchvision.ops import nms
from ultralytics import YOLOE
from ultralytics.models.yolo.detect import DetectionPredictor

from .mask_overlap import contained_surface


SCENE_NOUNS = frozenset({
    "room", "ballroom", "bathroom", "bedroom", "classroom", "playroom", "restroom", "showroom",
    "floor", "flooring", "flloor",
})
INDOOR_SCENE_LABELS = frozenset({"hospital", "studio", "tea party"})


class BoxPredictor(DetectionPredictor):
    def postprocess(self, preds, img, orig_imgs, **kwargs):
        # Pass the detection tensor through Ultralytics without decoding mask prototypes.
        return super().postprocess(preds[0], img, orig_imgs, **kwargs)


def excluded_yolo_labels(labels, scene_filter, patterns, *, scene_labels=()):
    """Match complete detector phrases separately from explicit exclusion globs."""
    if not isinstance(scene_labels, (list, tuple)) or not all(isinstance(s, str) for s in scene_labels):
        raise ValueError("frontend.yolo.scene_labels must be a list of strings")

    def words(text):
        return tuple(re.findall(r"[^\W_]+", text.casefold()))

    phrases = {words(s) for s in scene_labels}
    exclusions = set()
    patterns = [pattern.casefold() for pattern in patterns]
    for label in labels:
        name = label.casefold()
        tokens = words(name)
        is_scene = scene_filter and tokens and (
            tokens in phrases or tokens[-1].removesuffix("s") in SCENE_NOUNS
        )
        if is_scene or any(fnmatchcase(name, pattern) for pattern in patterns):
            exclusions.add(label)
    return exclusions


def _filter_indoor_scenes(boxes, image_size):
    width, height = image_size
    scene_labels = Counter()
    objects = []
    for box in boxes:
        label = box["label"].casefold()
        x1, y1, x2, y2 = box["xyxy"]
        area_fraction = (x2 - x1) * (y2 - y1) / (width * height)
        if label == "living space" or (label in INDOOR_SCENE_LABELS and area_fraction >= 0.20):
            scene_labels[box["label"]] += 1
        else:
            objects.append(box)
    return objects, dict(scene_labels)


def filter_yolo_boxes(boxes, excluded_labels, nms_iou, max_det, *, indoor_image_size=None):
    excluded = Counter(box["label"] for box in boxes if box["label"] in excluded_labels)
    kept = [box for box in boxes if box["label"] not in excluded_labels]
    indoor_stats = {}
    if indoor_image_size is not None:
        kept, scene_labels = _filter_indoor_scenes(kept, indoor_image_size)
        indoor_stats["indoor_scene_filtered"] = scene_labels
    before_nms = len(kept)
    if nms_iou and before_nms > 1:
        coordinates = torch.tensor([box["xyxy"] for box in kept], dtype=torch.float32, device="cpu")
        scores = torch.tensor([box["score"] for box in kept], dtype=torch.float32, device="cpu")
        indices = nms(coordinates, scores, nms_iou).tolist()
        kept = [kept[index] for index in indices]
    nms_suppressed = before_nms - len(kept)
    if indoor_image_size is not None:
        names = [box["label"].casefold() for box in kept]
        objects = [box for box in kept if not contained_surface(box, names, kept)]
        indoor_stats["contained_surfaces"] = len(kept) - len(objects)
        indoor_stats["contained_table_tops"] = sum(name == "table top" for name in names) - sum(
            box["label"].casefold() == "table top" for box in objects
        )
        kept = objects
    result = kept[:max_det]
    return result, {
        "candidate_boxes": len(boxes),
        "excluded_labels": dict(excluded),
        "nms_suppressed": nms_suppressed,
        "capped_boxes": len(kept) - len(result),
        **indoor_stats,
    }


class YOLOEPFDetector:
    """Reuse one loaded detector across BGR uint8 images."""

    def __init__(
        self,
        weights,
        *,
        device="auto",
        precision="auto",
        imgsz=960,
        conf=0.25,
        nms_iou=0.55,
        max_det=48,
        scene_filter=True,
        scene_labels=(),
        exclude=(),
        indoor=True,
    ):
        if not 0 <= conf <= 1 or not 0 <= nms_iou <= 1:
            raise ValueError("Confidence and NMS IoU must be between 0 and 1.")
        if imgsz < 1 or max_det < 1:
            raise ValueError("Image size and max detections must be positive.")
        self.weights = Path(weights).expanduser().resolve()
        if not self.weights.is_file():
            raise FileNotFoundError(f"YOLOE-PF weights not found: {self.weights}")

        has_cuda = torch.cuda.is_available()
        if device == "auto":
            device = "cuda" if has_cuda else "cpu"
        self.device = torch.device(device)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Choose a CPU or CUDA device.")
        if self.device.type == "cuda" and (
            not has_cuda or (self.device.index is not None and self.device.index >= torch.cuda.device_count())
        ):
            raise ValueError(f"CUDA device unavailable: {self.device}")
        if precision == "auto":
            precision = "fp16" if self.device.type == "cuda" else "fp32"
        if precision not in ("fp16", "fp32") or (precision == "fp16" and self.device.type != "cuda"):
            raise ValueError("Use fp32 on CPU, or fp16/fp32 on CUDA.")
        self.precision = precision
        self.nms_iou = nms_iou
        self.max_det = max_det
        self.indoor = indoor

        model = YOLOE(str(self.weights))
        head = model.model.model[-1]
        if model.task != "segment" or not hasattr(head, "lrpc"):
            raise ValueError(f"Expected a YOLOE prompt-free segmentation checkpoint: {self.weights}")
        self.excluded_labels = excluded_yolo_labels(model.names.values(), scene_filter, exclude,
                                                   scene_labels=scene_labels)
        candidate_limit = max(max_det, head.max_det) if nms_iou or self.excluded_labels or indoor else max_det
        overrides = {
            "task": "segment",
            "mode": "predict",
            "device": str(self.device),
            "batch": 1,
            "imgsz": imgsz,
            "max_det": candidate_limit,
            "conf": conf,
            "nms": not head.end2end,
            "iou": 0.7,
            "agnostic_nms": True,
            "rect": True,
            "quantize": 16 if self.precision == "fp16" else None,
            "verbose": False,
            "save": False,
        }
        self.predictor = BoxPredictor(overrides=overrides)
        self.predictor.setup_model(model.model, verbose=False)
        self.device = self.predictor.device
        self._predict_lock = Lock()

    def predict(self, bgr: np.ndarray):
        """Return a list of boxes and postprocessing counts for one image."""
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size:
            raise ValueError("Expected a nonempty H×W×3 BGR uint8 image.")
        # Mapping and fast instant-search share this stateful predictor.
        with self._predict_lock:
            result = self.predictor(source=bgr)[0]
            boxes = result.boxes.data.float().cpu().numpy()
        height, width = bgr.shape[:2]
        candidates = []
        for row in boxes:
            if not np.isfinite(row).all():
                continue
            x1, y1, x2, y2 = row[:4].clip(0, [width, height, width, height]).tolist()
            if x2 <= x1 or y2 <= y1:
                continue
            class_id = int(row[5])
            candidates.append({
                "xyxy": [x1, y1, x2, y2],
                "score": float(row[4]),
                "class_id": class_id,
                "label": result.names[class_id],
            })
        return filter_yolo_boxes(
            candidates, self.excluded_labels, self.nms_iou, self.max_det,
            indoor_image_size=(width, height) if self.indoor else None,
        )
