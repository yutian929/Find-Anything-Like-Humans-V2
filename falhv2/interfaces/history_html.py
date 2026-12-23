"""Offline, self-contained views of the HTTP search folders."""
from __future__ import annotations

from html import escape
import json
from urllib.parse import quote


_ROUTES = {"/v1/instant-search": "即时检索", "/v1/visual-search": "快照检索", "/v1/vector-search": "向量检索"}

_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f5f7f8;color:#182c36;font:16px/1.6 system-ui,sans-serif}
main{max-width:1060px;padding:36px 20px 60px;margin:auto}
header,section{margin-bottom:24px}
h1,h2,p,figure{margin:0;overflow-wrap:anywhere}
h1{font-size:28px;margin:8px 0}
h2{font-size:18px}
small,p,time{color:#566875;font-size:14px}
a{color:#09675d;text-decoration:none}
a:hover{text-decoration:underline}
.row,section,figure{background:white;border:1px solid #dae2e6;border-radius:12px;padding:16px 20px}
.row{display:grid;grid-template-columns:minmax(0,1fr) 14% 185px 255px;align-items:center;gap:12px;
     margin:10px 0;font-variant-numeric:tabular-nums;color:inherit}
.row:hover{border-color:#258578;text-decoration:none}
.row b{color:#09675d;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.status{padding:3px 10px;border-radius:20px;background:#edf1f4;color:#475660;font-size:14px}
.hit{background:#dff5eb;color:#096047}
.error{background:#ffece0;color:#953e09}
.head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
.images{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,365px),1fr));gap:16px;margin-bottom:24px}
img{display:block;width:100%;margin-top:12px;border-radius:6px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:12px 0 0;font:14px/1.55 monospace}
@media(max-width:720px){.row{grid-template-columns:minmax(0,1fr) auto;gap:5px 12px}
main{padding:20px 12px}.row,section,figure{padding:12px}h1{font-size:24px}}
"""


def _page(title, content):
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · FALHv2</title><style>{_STYLE}</style></head>
<body><main>{content}</main></body></html>
"""


def _query(request):
    query = request.get("query") if isinstance(request, dict) else None
    return query.strip() if isinstance(query, str) and query.strip() else "无查询词"


def _status(meta):
    if meta["http_status"] != 200:
        return '<span class="status error">错误</span>'
    if meta["success"]:
        return '<span class="status hit">命中</span>'
    return '<span class="status">未命中</span>'


def index_row(folder, meta):
    href = quote((folder / "查看.html").as_posix())
    stamp = escape(meta["started_at"][:19].replace("T", " "))
    return f"""<a class="row" href="{href}">
<b>{escape(_query(meta["request"]))}</b><span>{_ROUTES[meta["endpoint"]]}</span>
<time>{stamp}</time><span class="head"><small>{escape(str(meta["elapsed_ms"]))} ms · HTTP {int(meta["http_status"])}</small>
{_status(meta)}</span></a>"""


def index_page(rows):
    return _page("检索记录", f"""<header><small>FALHv2 / HTTP</small><h1>检索记录</h1>
<p>最近 {len(rows)} 条 · 点击一条记录查看详情。更早的记录可按日期打开文件夹查看。</p></header>
{''.join(rows)}""")


def _json_section(label, filename, data):
    body = escape(json.dumps(data, ensure_ascii=False, indent=2))
    return f"""<section><div class="head"><h2>{label}</h2><a href="{filename}">{filename} ↗</a></div>
<pre>{body}</pre></section>"""


def detail_page(meta, request, response, images):
    title = _query(request)
    header = f"""<header><div class="head"><a href="../../index.html">← 检索记录</a>
<a href="meta.json">#{meta["id"]} · meta.json ↗</a></div>
<h1>{escape(title)}</h1>
<p>{_ROUTES[meta["endpoint"]]} · {escape(meta["endpoint"])} · HTTP {meta["http_status"]} · {_status(meta)}</p>
<p>调用时间 {escape(meta["started_at"].replace("T", " "))}　耗时 {meta["elapsed_ms"]} ms</p></header>"""
    preview = dict(response)
    pictures = []
    for key, label in (("image_base64", "原图"), ("bbox_base64", "标注图")):
        if key in images:
            name = images[key]
            pictures.append(f'<figure><a href="{name}">{label} · {name} ↗<img src="{name}" alt="{label}"></a></figure>')
        if preview.get(key):
            preview[key] = images.get(key, "见 response.json")
    gallery = f'<div class="images">{"".join(pictures)}</div>' if pictures else ""
    return _page(title, header + gallery + _json_section("请求参数", "request.json", request)
                 + _json_section("返回结果", "response.json", preview))
