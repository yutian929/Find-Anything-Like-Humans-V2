"""Frame-bound browser annotation. Only process_jobs() calls shared GPU models."""
from __future__ import annotations

import base64
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

import cv2
import numpy as np

from .preset_vectors import encoder_signature


def image_url(rgb, extension='.jpg'):
    pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.shape[2] == 3 else rgb
    ok, encoded = cv2.imencode(extension, pixels)
    if not ok:
        raise ValueError('图像编码失败')
    mime = 'jpeg' if extension == '.jpg' else 'png'
    return f'data:image/{mime};base64,' + base64.b64encode(encoded).decode('ascii')


class RegionAnnotation:
    def __init__(self, store, cfg, on_saved):
        self.store, self.on_saved = store, on_saved
        hz = float(cfg.get('preview_hz', 5.))
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError('annotation.preview_hz must be positive')
        self.interval = 1. / hz
        self._last_frame = -float('inf')
        self._frames = OrderedDict()
        self._sessions = {}
        self._jobs = deque()
        self._lock = threading.Lock()
        self._closed = False
        self.server = None
        self._thread = None

    def publish_frame(self, frame):
        now = time.monotonic()
        if now - self._last_frame < self.interval:
            return
        rgb = frame.rgb.copy()
        rgb.setflags(write=False)
        with self._lock:
            self._frames[int(frame.frame_id)] = rgb
            while len(self._frames) > 16:
                self._frames.popitem(last=False)
        self._last_frame = now

    def live(self):
        with self._lock:
            if not self._frames:
                return dict(frame_id=None)
            frame_id = next(reversed(self._frames))
            rgb = self._frames[frame_id]
        return dict(frame_id=frame_id, width=rgb.shape[1], height=rgb.shape[0], image=image_url(rgb))

    def freeze(self, frame_id):
        with self._lock:
            now = time.monotonic()
            for key in list(self._sessions):
                if now - self._sessions[key]['touched'] > 900:
                    del self._sessions[key]
            if len(self._sessions) >= 8:
                raise ValueError('标注会话已满，请恢复预览释放旧会话')
            rgb = self._frames.get(int(frame_id))
            if rgb is None:
                raise ValueError('显示帧已过期，请恢复预览后重新冻结')
            session_id = uuid.uuid4().hex
            self._sessions[session_id] = dict(rgb=rgb, frame_id=int(frame_id),
                revision=0, mask=None, mask_id=None, overlay=None, box=None,
                busy=False, status='已冻结，请拖动画框', touched=now, saved_id=None)
        return dict(session_id=session_id, frame_id=int(frame_id), image=image_url(rgb))

    def state(self, session_id):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise ValueError('标注会话已失效，请恢复预览')
            session['touched'] = time.monotonic()
            return {key: session[key] for key in
                    ('revision', 'busy', 'status', 'mask_id', 'overlay', 'saved_id')}

    def cancel(self, session_id):
        with self._lock:
            self._sessions.pop(session_id, None)
            self._jobs = deque(job for job in self._jobs if job[1] != session_id)

    def submit(self, session_id, kind, *, box=None, mask_id=None, label=None):
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise ValueError('标注会话已失效')
            if self._closed or session['busy'] or len(self._jobs) >= 8:
                raise ValueError('任务处理中，请稍候')
            if kind == 'segment':
                box = np.asarray(box, dtype=np.float32)
                h, w = session['rgb'].shape[:2]
                if (box.shape != (4,) or not np.isfinite(box).all()
                        or not (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)):
                    raise ValueError('框选坐标无效')
                session.update(box=box.copy(), mask=None, mask_id=None, overlay=None, saved_id=None)
            elif kind == 'encode':
                if session['mask'] is None or mask_id != session['mask_id']:
                    raise ValueError('请先确认当前分割掩码')
                label = str(label or '').strip()
                if not label or len(label) > 120:
                    raise ValueError('请输入 1～120 个字符的样本名称')
                if session['saved_id']:
                    raise ValueError('该掩码已保存；重新画框可采集新样本')
            else:
                raise ValueError('未知任务')
            session['revision'] += 1
            session['touched'] = time.monotonic()
            session['busy'] = True
            session['status'] = '等待 SAM2 分割…' if kind == 'segment' else '等待 TextRegion 编码并保存…'
            self._jobs.append((kind, session_id, session['revision'], label))

    def process_jobs(self, sam2, encoder):
        """At most one job between frames; no model access on HTTP/UI threads."""
        with self._lock:
            if self._closed or not self._jobs:
                return
            kind, session_id, revision, label = self._jobs.popleft()
            session = self._sessions.get(session_id)
            if session is None or session['revision'] != revision:
                return
            rgb, box, mask = session['rgb'], session['box'], session['mask']
        try:
            if kind == 'segment':
                # Live SAM embeddings may belong to a newer frame. Re-encode the frozen RGB.
                sam2.set_image(rgb)
                masks, _ = sam2.predict_boxes(box[None])
                mask = np.asarray(masks[0], dtype=bool)
                if mask.shape != rgb.shape[:2] or not mask.any():
                    raise ValueError('分割结果为空，请重新画框')
                overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
                overlay[mask] = [40, 210, 70, 110]  # PNG is encoded by OpenCV as BGRA.
                overlay_url = image_url(overlay, '.png')
                with self._lock:
                    if self._sessions.get(session_id) is not session or session['revision'] != revision:
                        return
                    session.update(mask=mask, mask_id=uuid.uuid4().hex, overlay=overlay_url,
                                   busy=False, status='请核对绿色掩码；确认后填写名称并保存')
            else:
                vectors, valid = encoder.encode_regions(rgb, mask[None])
                if not bool(valid[0]) or len(vectors) != 1:
                    raise ValueError('掩码未产生有效区域向量，请重新分割')
                vector = vectors[0].detach().float().cpu().numpy()
                with self._lock:
                    if self._sessions.get(session_id) is not session or session['revision'] != revision:
                        return
                    record = self.store.save(label, vector, encoder_signature(encoder), rgb, mask,
                                             frame_id=session['frame_id'], box=box)
                    session.update(busy=False, saved_id=record['id'],
                                   status=f'已保存“{record["label"]}”，可在预定义检索中选择')
                self.on_saved()
        except Exception as exc:
            with self._lock:
                if self._sessions.get(session_id) is session and session['revision'] == revision:
                    session.update(busy=False, status=f'处理失败：{type(exc).__name__}: {exc}')

    def start(self, host, port):
        owner = self
        page = Path(__file__).with_name('region_annotation.html').read_bytes()

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def reply(self, status, payload, content_type='application/json; charset=utf-8'):
                body = payload if isinstance(payload, bytes) else json.dumps(
                    payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
                self.send_response(status)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                try:
                    url = urlsplit(self.path)
                    if url.path == '/':
                        self.reply(200, page, 'text/html; charset=utf-8')
                    elif url.path == '/api/live':
                        self.reply(200, owner.live())
                    elif url.path == '/api/session':
                        self.reply(200, owner.state(parse_qs(url.query).get('id', [''])[0]))
                    else:
                        self.reply(404, dict(error='未知路径'))
                except (ValueError, TypeError, KeyError) as exc:
                    self.reply(400, dict(error=str(exc)))
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def do_POST(self):
                try:
                    # The embedded page posts from this origin. Reject cross-origin writes.
                    origin = self.headers.get('Origin')
                    if origin and urlsplit(origin).netloc != self.headers.get('Host'):
                        raise ValueError('不接受跨域请求')
                    if self.headers.get_content_type() != 'application/json':
                        raise ValueError('请求必须使用 application/json')
                    length = int(self.headers.get('Content-Length', '0'))
                    if not 0 < length <= 8192:
                        raise ValueError('请求大小无效')
                    data = json.loads(self.rfile.read(length))
                    if self.path == '/api/freeze':
                        result = owner.freeze(data['frame_id'])
                    elif self.path == '/api/cancel':
                        owner.cancel(data['session_id'])
                        result = dict(ok=True)
                    elif self.path in ('/api/segment', '/api/encode'):
                        owner.submit(data['session_id'], self.path.rsplit('/', 1)[1],
                                     box=data.get('box'), mask_id=data.get('mask_id'), label=data.get('label'))
                        result = dict(ok=True)
                    else:
                        self.reply(404, dict(error='未知路径'))
                        return
                    self.reply(200, result)
                except (ValueError, TypeError, KeyError) as exc:
                    self.reply(400, dict(error=str(exc)))
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.server = ThreadingHTTPServer((host, int(port)), Handler)
        self._thread = threading.Thread(target=self.server.serve_forever,
                                        name='region-annotation-http', daemon=True)
        self._thread.start()
        return self.server.server_port

    def close(self):
        with self._lock:
            self._closed = True
            self._jobs.clear()
            self._sessions.clear()
            self._frames.clear()
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self._thread.join(timeout=2.)
