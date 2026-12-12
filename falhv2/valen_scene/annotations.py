"""A single-operator loopback service. Only explicit saves create supervision."""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .geometry import hint
from .ingest import session_dir
from .workspace import read_json, save_json


def checked_box(box, frame):
    if (not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box)
            or not 0 <= box[0] < box[2] <= frame["width"]
            or not 0 <= box[1] < box[3] <= frame["height"]):
        raise ValueError("请在图片内拖出有效框")
    return box


def validate(row, session):
    index, query = row["index"], row["query"]
    if type(index) is not int or not 0 <= index < len(session["frames"]) or query not in session["queries"]:
        raise ValueError("未知帧或查询")
    frame = session["frames"][index]
    vis, box, crops = row["visibility"], row["box"], row["crops"]
    if type(vis) is not int or vis not in (0, 1, 2):
        raise ValueError("请选择可见度")
    if vis:
        checked_box(box, frame)
    elif box is not None:
        raise ValueError("缺席样本不应有目标框")
    if not isinstance(crops, list):
        raise ValueError("裁剪列表无效")
    seen = set()
    for crop in crops:
        rect = tuple(checked_box(crop["box"], frame))
        if rect in seen or crop["choice"] not in ("match", "other", "uncertain"):
            raise ValueError("局部复核重复或无效")
        if not vis and crop["choice"] == "match":
            raise ValueError("缺席样本不能有匹配的裁剪框")
        seen.add(rect)


def labels(directory):
    path = directory / "labels.json"
    return read_json(path) if path.exists() else []


def update(directory, session, row, remove=False):
    if not remove:
        validate(row, session)
    saved = [r for r in labels(directory) if (r["index"], r["query"]) != (row["index"], row["query"])]
    if not remove:
        saved.append(row)
    save_json(directory / "labels.json", saved)
    return saved


def make_server(work, port):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, data, mime="application/json", status=200):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(data)

        def route(self, post=False):
            try:
                host = self.headers.get("Host", "")
                origin = self.headers.get("Origin")
                if host.split(":")[0] not in ("127.0.0.1", "localhost") or (origin and origin != "http://"+host):
                    return self.respond({"error": "仅限本机同源访问"}, status=403)
                url = urlsplit(self.path)
                params = parse_qs(url.query)
                if post and url.path != "/api/label":
                    return self.respond({}, status=404)
                if url.path == "/":
                    return self.respond(Path(__file__).with_name("label.html").read_bytes(),
                                        "text/html; charset=utf-8")
                if url.path == "/api/sessions":
                    return self.respond(sorted(p.parent.name for p in work.glob("sessions/*/session.json")))
                directory = session_dir(work, params["session"][0])
                session = read_json(directory / "session.json")
                if post:
                    size = int(self.headers.get("Content-Length", 0))
                    if not 0 < size <= 65536 or self.headers.get_content_type() != "application/json":
                        raise ValueError("标注请求应为 JSON")
                    body = json.loads(self.rfile.read(size))
                    return self.respond(update(directory, session, body["row"], body.get("remove", False)))
                if url.path == "/api/session":
                    return self.respond({"session": session, "labels": labels(directory)})
                i = int(params["index"][0])
                frames = session["frames"]
                if not 0 <= i < len(frames):
                    raise ValueError("帧号超出范围")
                if url.path == "/image":
                    return self.respond((directory / frames[i]["file"]).read_bytes(), "image/png")
                if url.path == "/api/hint":
                    rows = [r for r in labels(directory) if r["query"] == params["q"][0]
                            and r["box"] and 0 < abs(i-r["index"]) <= 10]
                    for r in sorted(rows, key=lambda r: abs(i-r["index"]))[:3]:
                        point = hint(directory, frames, r["index"], i, r["box"])
                        if point:
                            return self.respond({"point": point, "source": r["index"]})
                    return self.respond({})
                self.respond({}, status=404)
            except (ValueError, OSError, KeyError, IndexError, TypeError) as e:
                self.respond({"error": str(e)}, status=400)

        def do_GET(self):
            self.route()

        def do_POST(self):
            self.route(True)

        def log_message(self, *args):
            pass

    return HTTPServer(("127.0.0.1", port), Handler)


def serve(args):
    if not any(args.work.glob("sessions/*/session.json")):
        raise ValueError("没有录制，请先运行 ingest 或 demo")
    with make_server(args.work, args.port) as server:
        print(f"标注页面 http://127.0.0.1:{server.server_port}，按 Ctrl+C 结束", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def register(commands):
    p = commands.add_parser("label", help="在机器人本机回环地址打开标注服务")
    p.add_argument("--port", type=int, default=18778)
    p.set_defaults(run=serve)
