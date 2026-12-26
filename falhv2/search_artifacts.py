"""Shared search result semantics and report writers."""

import base64
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4


_LOG = logging.getLogger(__name__)


def search_success(kind: str, result: dict) -> bool:
    """Report a retrieval hit independently of depth availability or file export."""
    if kind == "visual":
        return result.get("status") in ("found_latest", "found_historical")
    if result.get("status", "ok") != "ok":
        return False
    if kind == "instant":
        return bool(result.get("results"))
    if kind == "vector":
        # Some backends include below-threshold candidates in results.
        return bool(result.get("matched_ids"))
    raise ValueError(f"Unknown search kind: {kind}")


def encode_png(image) -> bytes:
    import cv2

    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Cannot encode search image as PNG")
    return png.tobytes()


def search_image_fields(rgb_png: bytes | None, bbox_png: bytes | None = None) -> dict[str, str | None]:
    """Return one full-resolution original and its optional marked counterpart."""
    return {
        "image_type": "rgb",
        "image_base64": base64.b64encode(rgb_png).decode("ascii") if rgb_png is not None else None,
        "bbox_base64": base64.b64encode(bbox_png).decode("ascii") if bbox_png is not None else None,
    }


def create_result_dir(output_root, kind, query):
    slug = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff_-]+", "_", query)[:24].strip("_") or "query"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = Path(output_root).expanduser().resolve() / "searches" / kind / f"{stamp}_{slug}_{uuid4().hex[:6]}"
    directory.mkdir(parents=True)
    return directory


def write_result(directory, result):
    path = directory / "result.json"
    result["result_json_path"] = str(path)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _annotate(rgb, bbox_path, query, row, metadata):
    from io import BytesIO

    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(BytesIO(rgb)) as original:
        image = Image.new("RGB", (original.width, original.height + 36), "#162437")
        image.paste(original.convert("RGB"))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = metadata["bbox_xyxy_px"]
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#ffd34a", width=3)
    timestamp = datetime.fromtimestamp(metadata["timestamp_ns"] / 1e9, timezone.utc)
    live = metadata.get("source") == "live_frame"
    tag = "Valen" if live else f"G{row['id']}"
    caption = f"{tag}  {row['score']:.4f}  |  {timestamp:%Y-%m-%d %H:%M:%S} UTC"
    try:
        font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 15, index=2)
        caption = f"{'即时观测' if live else '历史观测'}  |  {query[:15]}  |  {caption}"
    except OSError:
        font = ImageFont.load_default(size=15)
    draw.text((8, image.height - 30), caption, font=font, fill="white")
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(bbox_path), bgr):
        raise OSError(f"Could not write {bbox_path}")


def write_verification_pair(directory, pair):
    """Save the marked scene and unmarked crop, reusing any already encoded PNG."""
    import cv2

    paths = {}
    for name, pixels in zip(("bbox", "crop"), pair, strict=True):
        path = directory / f"{name}.png"
        if isinstance(pixels, bytes):
            path.write_bytes(pixels)
        elif not cv2.imwrite(str(path), pixels):
            raise OSError(f"Cannot write verification image: {path}")
        paths[f"{name}_path"] = str(path)
    return paths


def export_vector_result(output_root, read_evidence, query, result, *, kind="vector", verification_pair=None):
    # The map daemon writes vector reports before L4 receives its response.
    if kind == "vector":
        result["success"] = search_success(kind, result)
    started = perf_counter()
    try:
        directory = create_result_dir(output_root, kind, query)
        images = read_evidence(result["matched_ids"]) if result["matched_ids"] else {}
        matched = set(result["matched_ids"])
        image_bytes = 0
        for row in result["results"]:
            gid = row["id"]
            if gid not in matched:
                continue
            if gid not in images:
                row["evidence"] = {"status": "unavailable"}
                continue
            rgb, metadata = images[gid]
            instance_dir = directory
            if kind == "vector":
                instance_dir = directory / f"G{gid}"
                instance_dir.mkdir()
            rgb_path = instance_dir / "rgb.jpg"
            if verification_pair is not None:
                views = write_verification_pair(instance_dir, verification_pair)
            else:
                bbox_path = instance_dir / "bbox.png"
                _annotate(rgb, bbox_path, query, row, metadata)
                views = {"bbox_path": str(bbox_path)}
            rgb_path.write_bytes(rgb)
            image_bytes += len(rgb) + sum(Path(path).stat().st_size for path in views.values())
            row["evidence"] = {
                "source": "saved_observation", **metadata, "status": "available",
                "rgb_path": str(rgb_path), **views,
            }
        result["export"] = {
            "image_bytes": image_bytes,
            "elapsed_ms": round((perf_counter() - started) * 1000, 2),
        }
        write_result(directory, result)
    except OSError:
        _LOG.warning("%s search results could not be exported", kind, exc_info=True)
        result.pop("result_json_path", None)
        result["export_error"] = f"Could not write {kind} search artifacts; see server log"
