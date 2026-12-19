"""Local, interactive collection of visual references for exact queries."""

import argparse
import base64
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import logging
from pathlib import Path
import secrets
from threading import Lock
from time import monotonic
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .config import load_config
from .map_maintainer.object_map.instance_mapping.config import load_config as object_config
from .map_maintainer.object_map.instance_mapping.semantics import predefined as bank
from .map_maintainer.object_map.instance_mapping.semantics.search import validate_query_text, validate_threshold
from .map_maintainer.object_map.instance_mapping.semantics.session import EncoderSession


STATIC = Path(__file__).parent / "interfaces/web/static"
PNG_PREFIX = "data:image/png;base64,"
MAX_BODY = 16 * 1024 * 1024


def png(pixels):
    output = BytesIO()
    Image.fromarray(pixels).save(output, format="PNG", compress_level=2)
    return PNG_PREFIX + base64.b64encode(output.getvalue()).decode("ascii")


def decode(value, *, mask=False):
    if not isinstance(value, str) or not value.startswith(PNG_PREFIX):
        raise ValueError("需要 PNG 图像")
    try:
        raw = base64.b64decode(value[len(PNG_PREFIX):], validate=True)
        with Image.open(BytesIO(raw), formats=["PNG"]) as image:
            if max(image.size) > 2048 or image.width * image.height > 3_000_000:
                raise ValueError("图片过大")
            pixels = np.asarray(image.convert("RGB"))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("PNG 读取失败") from exc
    if not mask:
        return pixels
    if not np.isin(pixels, [0, 255]).all() or not (pixels == pixels[:, :, :1]).all():
        raise ValueError("掩码只能使用黑白两色")
    return pixels[:, :, 0] > 0


def decode_pair(data):
    rgb = decode(data.get("image"))
    mask = decode(data.get("mask"), mask=True)
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("请选择目标区域，图片与掩码尺寸必须一致")
    return rgb, mask


def export_pair(data):
    rgb, mask = decode_pair(data)
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, pixels in [("rgb.png", rgb), ("mask.png", mask.astype(np.uint8) * 255)]:
            with archive.open(name, "w") as file:
                Image.fromarray(pixels).save(file, format="PNG")
    return output.getvalue()


def segment(segmenter, rgb, coords):
    """Select a whole object from one foreground click, or a tight box."""
    import torch

    if len(coords) == 4:
        masks, _, _ = segmenter.predict(rgb[:, :, ::-1].copy(), [{"xyxy": coords}])
        return masks[0]
    with torch.inference_mode(), segmenter._autocast():
        inputs = segmenter.processor(images=rgb, input_points=[[[coords]]],
                                     input_labels=[[[1]]], return_tensors="pt")
        result = segmenter.model(
            pixel_values=inputs.pixel_values.to(segmenter.device),
            input_points=inputs.input_points.to(segmenter.device),
            input_labels=inputs.input_labels.to(segmenter.device),
            multimask_output=True,
        )
        best = result.iou_scores[0, 0].argmax().item()
        logits = segmenter.processor.post_process_masks(
            result.pred_masks.float(), inputs.original_sizes, binarize=False,
        )[0][0, best]
        return (logits > segmenter.mask_threshold).cpu().numpy()


class Studio:
    def __init__(self, system):
        self.l2 = system.l2
        self.cfg = object_config(system.l3["object_map"], models_dir=system.runtime["models_dir"])
        if not self.cfg.textregion.enabled:
            raise ValueError("请先启用 TextRegion")
        self.encoder = EncoderSession(self.cfg.textregion)
        self.segmenter = None
        self.lock = Lock()
        self.pending = {}

    def library(self, _):
        rows, skipped = [], 0
        for path in bank.directory().glob("*.npz"):
            try:
                ref = bank.read_file(path)
                validate_query_text(ref.query)
                if path != bank.bank_path(ref.query) or ref.encoder != bank.signature(self.cfg.textregion):
                    raise ValueError("Incompatible reference")
                rows.append(dict(query=ref.query, positive=len(ref.features), threshold=ref.threshold,
                                 negative=0 if ref.negatives is None else len(ref.negatives)))
            except (OSError, ValueError):
                skipped += 1
        return dict(rows=sorted(rows, key=lambda r: r["query"]), skipped=skipped,
                    threshold=self.cfg.search.predefined_threshold, directory=str(bank.directory()))

    def camera(self, _):
        from .robot_adapter.stream import latest_rgbd_pose

        try:
            frame = latest_rgbd_pose(self.l2, timeout_s=2.0)
        except TimeoutError as exc:
            raise ValueError("相机取帧超时，请检查 robot.sh 和相机连接，或上传照片") from exc
        return dict(image=png(frame.rgb))

    def select(self, data):
        rgb = decode(data.get("image"))
        coords = data.get("coords")
        h, w = rgb.shape[:2]
        if (not isinstance(coords, list) or len(coords) not in (2, 4)
                or any(type(c) is not int or not 0 <= c < limit
                       for c, limit in zip(coords, (w, h, w, h)))
                or len(coords) == 4 and (coords[0] >= coords[2] or coords[1] >= coords[3])):
            raise ValueError("请在画面中点选或框选目标")
        if self.segmenter is None:
            import torch
            from .map_maintainer.object_map.instance_mapping.frontend.segmenter import Sam2BoxSegmenter

            cfg = self.cfg.frontend["sam2"]
            self.segmenter = Sam2BoxSegmenter(cfg["model_path"], torch.device(self.cfg.textregion.device),
                                              "fp16", mask_threshold=cfg["mask_threshold"])
        mask = segment(self.segmenter, rgb, coords)
        if not mask.any():
            raise ValueError("未分出目标，请重新框选或使用画笔")
        return dict(mask=png(mask.astype(np.uint8) * 255))

    def encode(self, data):
        rgb, mask = decode_pair(data)
        self.pending = {k: v for k, v in self.pending.items() if v[0] > monotonic()}
        if len(self.pending) >= 256:
            raise ValueError("暂存区已满，请先保存或移除样本")
        vector = bank.normalize(self.encoder.encode(rgb, mask[None]))[0]
        token = secrets.token_urlsafe()
        self.pending[token] = (monotonic() + 7200, vector)
        return dict(token=token, dimension=len(vector),
                    fingerprint=sha256(rgb.tobytes() + mask.tobytes()).hexdigest())

    def discard(self, data):
        token = data.get("token")
        if isinstance(token, str):
            self.pending.pop(token, None)
        return {}

    def save(self, data):
        query, threshold = data.get("query"), data.get("threshold")
        validate_query_text(query)
        if threshold is not None:
            validate_threshold(threshold)
        pos, neg = data.get("positive"), data.get("negative")
        if not isinstance(pos, list) or not isinstance(neg, list) or not (pos or neg):
            raise ValueError("请先生成向量")
        tokens = pos + neg
        if not all(isinstance(k, str) for k in tokens) or len(set(tokens)) != len(tokens):
            raise ValueError("样本重复或无效")
        if any(k not in self.pending or self.pending[k][0] <= monotonic() for k in tokens):
            raise ValueError("样本已过期或已保存，请刷新页面并检查向量库")
        append = data.get("append") is True
        if not append and not pos:
            raise ValueError("新名称至少需要一个正例")

        def vectors(keys):
            return [self.pending[k][1] for k in keys] or None

        bank.save(query, vectors(pos), self.cfg.textregion, threshold,
                  negatives=vectors(neg), append=append)
        for key in tokens:
            del self.pending[key]
        return dict(saved=len(tokens))


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body, mime="application/json"):
        if isinstance(body, dict):
            body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime if mime == "application/zip" else mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        routes = {"/": ("reference.html", "text/html"), "/reference.js": ("reference.js", "text/javascript"),
                  "/reference.css": ("reference.css", "text/css")}
        if self.path not in routes:
            return self.send_error(404)
        name, mime = routes[self.path]
        self.respond(200, (STATIC / name).read_bytes(), mime)

    def do_POST(self):
        host = self.headers.get("Host", "")
        if (host.partition(":")[0] not in ("localhost", "127.0.0.1")
                or self.headers.get("Origin", "http://" + host) != "http://" + host
                or self.headers.get("X-Reference-UI") != "1"
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        app = self.server.studio
        routes = {"/api/library": app.library, "/api/camera": app.camera, "/api/select": app.select,
                  "/api/export": export_pair, "/api/encode": app.encode, "/api/discard": app.discard, "/api/save": app.save}
        if self.path not in routes:
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BODY:
                return self.respond(413, dict(error="请缩小图片后重试"))
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求格式不正确")
            with app.lock:
                result = routes[self.path](data)
        except FileExistsError:
            return self.respond(409, dict(error="名称已存在，请刷新向量库后核对"))
        except ValueError as exc:
            return self.respond(400, dict(error=str(exc)))
        except Exception as exc:
            logging.exception("Registration failed")
            return self.respond(500, dict(error=str(exc) or "操作失败，请检查服务日志"))
        self.respond(200, result, "application/zip" if self.path == "/api/export" else "application/json")


def main(argv=None, *, prog=None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--port", type=int, default=18768, help="Local HTTP port (default: 18768)")
    args = parser.parse_args(argv)
    studio = Studio(load_config(args.config, select_maps=False))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.studio = studio
        print(f"http://127.0.0.1:{server.server_port}/  {bank.directory()}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
