# FALHv2 检索 HTTP 接口

L5 直接调用 L4。除下列两种检索和健康检查外，同一服务还提供[锚点巡检接口](patrol_anchors.md#http-接口)。`POST /v1/patrol-anchors` 默认只预览，显式传入 `"dry_run":false` 可驱动底盘。`GET /v1/patrol-anchors` 可查进度。服务不接受任意坐标导航、地图重置或通用工具调用。

| HTTP 方法和路径 | 命令行 | L4 方法 | 检索对象 | 需要的服务 |
| --- | --- | --- | --- | --- |
| `POST /v1/visual-search` | `falhv2 visual-search "杯子"` | `valen_search` | 锚点快照，先最新、再历史 | 快照库、Valen |
| `POST /v1/instant-search` | `falhv2 instant-search "杯子"` | `instant_search` | 当前视野的一帧 RGB-D | 实时 L2，加上 Valen（默认）或本机 L3 向量服务（`fast`） |

L5 不再注册 `/v1/vector-search`。GET 和 POST 均返回 HTTP 404，不调用检索后端，也不新增调用历史。已有历史记录仍可查看。命令行向量检索、L4 的 `vector_query` 和即时检索的 `fast` 模式保持可用。

## 启动与接入

正常运行 `bash falhv2.sh up` 时，脚本会启动检索服务并打印地址。`bash falhv2.sh status` 显示进程状态，`bash falhv2.sh down` 一起停止服务。日志位于 `.run/api-serve.log`。本次启动可用 `--no-api` 关闭或用 `--api` 开启。

`configs/L5_agent.yaml` 中的 `http.enabled`、`http.host`、`http.port` 默认值分别为 `true`、`127.0.0.1`、`18767`。旧配置缺少 `http` 时沿用这些默认值。顶层 `enabled` 单独控制 Agent。

默认使用 `Valen-Team/Valen-Decision-1.5-4B`（`valen-4b`），快照检索和 `accurate` 即时检索共用 Valen 服务。离线加载时，如果默认模型的本地缓存缺少 `refs/main`，且只有一个包含 `config.json` 的快照，程序会直接加载该快照。若有多个版本，可用 `falhv2 valen-serve --model-id /path/to/snapshot` 明确指定。

单独运行 `falhv2 api-serve` 时，先启动 L2 和所选模式需要的后端。它允许用 `--host`、`--port` 覆盖配置。独立进程由启动它的终端管理，避免在同一端口重复启动。

推荐开发电脑通过 SSH 转发访问机器人的回环地址。保持此终端开启。

```bash
ssh -N -L 18767:127.0.0.1:18767 realman
```

在另一个终端发请求。健康检查只说明接口正在监听。

```bash
base=http://127.0.0.1:18767
curl -sS "$base/health"
curl -sS "$base/v1/instant-search" -H 'Content-Type: application/json' -d '{"query":"蓝色马克杯","mode":"fast","threshold":0.10}'
curl -sS "$base/v1/instant-search" -H 'Content-Type: application/json' -d '{"query":"蓝色马克杯","frame_timeout_s":2}'
curl -sS "$base/v1/visual-search" -H 'Content-Type: application/json' -d '{"query":"蓝色马克杯","only_views":[[0,1]]}'
```

如需在受信任内网直连，在启动前将 `http.host` 改为机器人内网 IPv4，并在进程环境设置 `FALHV2_API_TOKEN`。非回环监听必须设置令牌。使用无空格的可打印 ASCII 随机字符串，勿写入仓库。设置后所有 POST 请求都需要 `Authorization: Bearer <token>`，`GET /health` 仍可匿名访问。服务本身使用明文 HTTP，跨网络请使用 SSH 隧道或带 HTTPS 的反向代理。

巡检与检索使用同一令牌。设置令牌后，查询巡检进度的 GET 也需要鉴权。请只向有权发起机器人巡检的调用方提供访问权限。

## 检索请求

POST 使用 UTF-8 JSON 对象和 `Content-Type: application/json`，必须带 `Content-Length`，最多 16 KiB。未知字段会被拒绝。

| 字段 | 可用接口 | 规则 |
| --- | --- | --- |
| `query` | 全部 | 必填。去掉首尾空白后 1 至 512 个字符 |
| `export` | 全部 | 布尔值，HTTP 默认 `false`。设为 `true` 时额外将结果导出到服务端的 `outputs/searches/` 对应子目录。两种设置都会返回可用图片并保存调用历史 |
| `only_views` | visual | 可选的非负整数对数组，每对为站点索引与朝向索引。省略时检查全部已保存快照 |
| `mode` | instant | 仅支持 `accurate`（默认）和 `fast`，使用小写字符串 |
| `threshold` | instant 的 `fast` 模式 | 可选，范围为 -1 至 1，默认读 L4 的 `vector-search.default_threshold`（当前 0.10） |
| `frame_timeout_s` | instant | 等待有效帧的秒数，大于 0 且不超过 30，默认 2。模型推理另计 |

## 调用历史

在机器人运行目录下双击 `data/http_history/index.html` 可以离线查看最近 50 条记录。点击某一行看详情，刷新页面可看到新记录。更早的记录仍在日期文件夹里。复制到其他电脑时，保留相对目录结构即可打开页面和图片。

即时检索和快照检索的 POST 请求每次调用都按服务器本地日期单独保存一个文件夹，包括未命中、HTTP 4xx 和 5xx。文件夹名依次包含编号、时间、接口、查询词摘要和结果。是否启用 `export` 不影响留存。`GET /health`、其他路径、CLI 和直接调用 Python 方法不会产生记录。

```text
data/http_history/
├── index.html
└── 2026-12-23/
    └── 00000002_17-15-34_instant-search_矿泉水瓶_命中/
        ├── 查看.html       打开后直接查看本次请求、结果和图片
        ├── meta.json       时间、接口、状态码、命中标志和耗时
        ├── request.json    请求参数
        ├── response.json   完整 HTTP 响应正文，保留图片的 Base64
        ├── rgb.png         响应中的原图（有可用画面时）
        └── bbox.png        同一帧的标框图（命中时）
```

即时检索和快照检索的详情页都直接显示可用的图片，用图片文件名代替很长的 Base64 字符串。未命中时只保存可用的原图。没有可用快照或请求出错时，只生成页面和 JSON 文件。旧记录不会自动补图。

也可以在机器人上激活 `falhv2` 环境后用命令行读取。列表默认显示 20 条摘要，省略响应正文。

```bash
falhv2 search-history --limit 10
# 将 12 替换为列表中的 id。完整响应可能包含相机图像。
falhv2 search-history --id 12
```

| 字段 | 含义 |
| --- | --- |
| `id`、`endpoint` | 记录编号、请求的接口路径 |
| `started_at` | 服务器开始处理请求的本地时间，含毫秒和时区偏移 |
| `request` | 客户端实际传入的接口参数，保留原始查询词，不补默认值。只保留接口支持的字段。未通过鉴权、无法解析或未读到有效 JSON 对象时为 `null` |
| `http_status`、`success` | HTTP 状态码和检索命中标志。HTTP 200 也可能未命中 |
| `elapsed_ms` | 从进入 POST 处理函数到完成响应 JSON 编码的毫秒数，包含读取请求体、参数校验、检索和可选导出，不含历史落盘及网络发送时间 |
| `response` | 用 `--id` 读取的完整 HTTP 响应正文，包含两种检索的 `image_base64` 和 `bbox_base64`，错误时保留客户端收到的错误信息 |

文件在发送响应前写入。写入失败时，服务在 `.run/api-serve.log` 中报错并照常返回检索结果。历史不保存请求头或鉴权令牌。没有新增对外读取历史的 HTTP 接口。

服务重启、设备重启、地图切换和默认的 `bash falhv2.sh clear` 都保留历史文件夹。记录不会自动过期。两种检索同时保存完整响应和可用的 PNG，请按相机数据的权限要求管理该目录，并留意磁盘空间。

## 即时检索模式

每次请求只执行一种模式，返回一次 JSON。省略 `mode` 和显式传 `"mode":"accurate"` 完全相同。传入其他模式（包括 `parallel`）或给 `accurate` 传 `threshold` 都会收到 HTTP 400。所选后端不可用时直接返回错误，不会改用另一种模式。

| 模式 | 返回的 `method` | 命中规则 | 结果的 `score` |
| --- | --- | --- | --- |
| `accurate` | `valen_instant` | 整图存在概率 ≥ 0.5 且目标框有效 | 整图存在概率 |
| `fast` | `siglip2_instant` | 当帧最高分严格大于阈值 | 图文余弦相似度 |

`fast` 将本次取得的 RGB 图像发给机器人本机 L3 向量服务。YOLOE 无需指定查询类别即可生成候选框，沿用前端的场景过滤设置。SigLIP2 在这张图上提取每个矩形框的特征，与查询文本向量逐一比较。这个过程跳过 SAM2、建图跟踪和历史多视角重排，且不调用 Valen。快照和物体地图里已有的命中不会参与评分。两种模式的分数不能直接比较。

### `accurate` 即时检索的单次推理

原图只编码一次，在同一条 Valen 请求中提交 `present`（`predicate`）和 `region`（`bbox`）两个问题。整图存在概率低于 0.5 时直接返回未命中，即使模型同时给出了框。概率达到 0.5 时，目标框必须在像素取整前就有正的宽度和高度。无框或空框仍为未命中。框置信度仅供参考。

命中后直接用该框估计三维位置。标框图和裁剪图只用于显示或导出，不再送入模型。`accurate` 在整图判断平票时仍接受有效框。[快照检索](#快照检索)在平票时排除该帧。

升级后请移除请求中的 `predicate_min` 和 `bbox_min`，继续传入会收到 HTTP 400。CLI 同步移除了这两个选项。加载旧版 L4 YAML 时会忽略这两项及其带 `instant_` 前缀的版本。

## 如何读取结果

L4 统一判断检索是否命中。两种 HTTP 检索的响应、三种检索的命令行 JSON、Python `CapabilityRegistry` 返回字典和新导出的 `result.json` 都包含顶层布尔字段 `success`。即时检索的 `fast` 和 `accurate` 使用同一规则。开启导出时可从 `result_json_path` 读取文件路径。已有文件不会自动更新。

先检查调用是否正常完成。命令行退出码 0 或 HTTP 200 时，`success: true` 表示命中目标，`success: false` 表示没有命中。检索接口的 HTTP 4xx、5xx 和命令行返回的错误 JSON 都有 `success: false`，请读取 `error`。Python 调用仍可能抛出参数或依赖异常，返回错误字典时也会带上 `success: false`。健康检查 `GET /health` 不含该字段。

| 接口 | `success` 为 `true` 的条件 | 调用方注意事项 |
| --- | --- | --- |
| `/v1/instant-search` | 当前帧有满足所选模式条件的目标，`results` 非空 | 使用三维坐标前还需确认 `results[0].presence.localized` 为 `true` |
| `/v1/visual-search` | `status` 为 `found_latest` 或 `found_historical` | 历史命中仅表示曾拍到目标，不能据此判断它还在原处 |

### 两种检索的图片字段

`instant-search`（`fast` 和 `accurate`）与 `visual-search` 正常完成时都返回下面三个顶层图片字段。即时检索使用当前帧，快照检索命中时使用 `match` 对应帧。两张图都是全分辨率 PNG，使用标准 Base64 编码，不带 `data:image/png;base64,` 前缀。

| `success` | `image_type` | `image_base64` | `bbox_base64` |
| --- | --- | --- | --- |
| `true` | `rgb` | 无标注的原始彩色图 | 带最终命中框的整图，即使三维定位失败也返回 |
| `false` | `rgb` | 即时检索的当前帧，或快照检索实际检查过的最新一帧 | `null` |
| `false` 且 `status=no_snapshots` | `rgb` | `null` | `null` |

客户端可用 `result.get("bbox_base64") or result.get("image_base64")` 优先显示标框图，二者都为空时跳过图片显示。判断是否命中请读 `success`，`image_type` 固定为 `rgb`。

HTTP 默认 `"export": false`，例如 `{"query":"床"}` 即可取图并在 `data/http_history/` 查看本次调用。传 `{"query":"床","export":true}` 还会在 `outputs/searches/` 下另存一份含上述字段的 `result.json`，命中时另存图片。CLI 的 `--no-export` 和 Python 的 `export=False` 同样只关闭额外导出。取帧失败、服务忙或其他请求错误时没有图片字段，请先检查 HTTP 状态码或 `status`。

以下 Python 示例将可用的原图和标框图保存到调用方本机。快照检索只需将请求路径改为 `/v1/visual-search` 并移除 `mode` 参数。Python 返回字典、命令行 JSON 和 `result.json` 可按相同方式解码。

```python
import base64
from pathlib import Path

import requests

response = requests.post("http://127.0.0.1:18767/v1/instant-search",
                         json={"query": "蓝色马克杯", "mode": "fast"}, timeout=60)
response.raise_for_status()
result = response.json()
if result["image_base64"] is not None:
    Path("rgb.png").write_bytes(base64.b64decode(result["image_base64"], validate=True))
if result["bbox_base64"] is not None:
    Path("bbox.png").write_bytes(base64.b64decode(result["bbox_base64"], validate=True))
```

### 即时检索

下例展示 `accurate` 命中时的字段。数值仅用于说明，图片数据已截短。

```json
{
  "status": "ok",
  "success": true,
  "image_type": "rgb",
  "image_base64": "iVBORw0KGgo...",
  "bbox_base64": "iVBORw0KGgo...",
  "method": "valen_instant",
  "query_source": "text",
  "threshold": 0.5,
  "eligible_count": 1,
  "scored_count": 1,
  "matched_ids": [-1],
  "results": [{
    "key": "instant:17",
    "id": -1,
    "label": "蓝色马克杯",
    "state": "present",
    "score": 0.74,
    "raw_score": 0.74,
    "box": {"center": [1.21, 0.85, 0.74], "size": null, "yaw": null, "partial": true},
    "presence": {
      "evidence": "valen_frame",
      "source": "live_frame",
      "localized": true,
      "map_id": "room",
      "frame_id": 17,
      "timestamp_ns": 1797085308138499053,
      "bbox_xyxy_px": [120, 80, 210, 250],
      "bbox_confidence": 0.83,
      "image_present": 0.74,
      "present": 0.74
    }
  }]
}
```

每次请求临时订阅 `rgbd.pose`，在已到达的有效帧中取最新一帧。L2 默认接受帧龄不超过 500 毫秒、未来偏差不超过 100 毫秒的同步帧。即时检索不会遍历快照、查询向量库或写入地图。回放会话拒绝读取现场相机。通过脚本启动时自动继承会话，单独启动 API 或 CLI 时按项目约定传入 `FALHV2_SESSION=.run/map-session.json` 才会选择对应会话。

1. 每次最多返回一个目标。未命中时 `matched_ids` 和 `results` 均为空。`accurate` 的两个计数均为命中数。`fast` 的 `eligible_count` 是当帧候选框数，`scored_count` 是有效向量数，即使未命中也可能大于 0。
2. `results[0].box.center` 是地图系下以米为单位的 `[x,y,z]`。从框中心附近的有效深度取中位数，再用同帧内参和 `T_map_camera` 投影。这是可见表面的估计点，框偏差会影响位置。单帧无法恢复完整物体尺寸和朝向，因此 `size` 和 `yaw` 为 `null`。
3. 若目标已命中，但中心深度不足或分散，保留命中，`center` 为 `null` 且 `presence.localized` 为 `false`。调用方应先判断命中和坐标有效性。像素框右、下边界不包含在裁图内。
4. `id=-1` 只在本次响应有效，不可作为地图实例 ID。`label` 是查询词。`fast` 的 `presence.evidence` 为 `siglip2_frame`，`score` 和 `raw_score` 为相似度。`accurate` 的 `presence.evidence` 为 `valen_frame`，`threshold` 固定为 0.5。`score`、`raw_score`、`presence.image_present` 和为兼容保留的 `presence.present` 均为整图存在概率。查看旧记录时，`valen_verified` 表示当时执行了双图复核，旧版的 `score` 为复核概率。
5. 命中且开启导出时，可在 `results[0].evidence` 中读取原图、标框图和裁图的路径，分别为 `rgb_path`、`bbox_path` 和 `crop_path`。其中 `rgb.jpg` 是原图的 JPEG 版本，`bbox.png` 与 `bbox_base64` 解码得到的 PNG 完全一致。未命中时只写 `result.json`，可从 `image_base64` 取出原图。

### 本机向量检索（CLI 和 L3）

命令行向量检索以 `matched_ids` 非空为命中条件。

项目的 L3 配置启用 `semantic_search.complete_search`、`general_search` 和 `bilingual_check`，L4 将 `default_top_k` 设为空。默认对所有可用实例评分，按 `score > threshold` 筛选，再按分数降序、ID 升序返回。无命中时 `matched_ids` 与 `results` 均为空。分数是排序依据，不能解释成概率。返回的 `box.center` 是地图坐标系中的实例框中心，单位为米。

```json
{"query":"椅子","threshold":0.10,"export":false}
```

上例用于本机 L3 的 `POST /v1/vector_query`。按需传入 `top_k` 限制命中数量。L3 的 `POST /api/query` 使用 `text`、`top`。低层 Python 函数 `rank_text` 保留阈值前的排序供调试。Viser 默认只列出命中，勾选显示未命中分数可复核全部实例。

单模型 ViT-B-16-SigLIP2-256 地图默认用整句查询。先结合多视角分数和类别词向量，再用相似物体、邻近框及观测历史检查结果。若完成实例核验，`method` 为 `multiview_set_consistency`，`prior_score` 表示该实例修正前的分数，`adjustments` 可查看各项变动。缺少可用证据时保留前一阶段的结果和方法名。已有的离线词库为 `semantics/labels_b256.npz`。普通查询不执行按物品或颜色分区的规则。

L3 接口保留以下对照开关。

- `"complete_search":false,"general_search":true` 使用上一版普通检索，恢复候选输出。此时向量接口省略上限默认取前五，`results` 可能含阈值以下的候选，应按 `matched_ids` 判断。
- 同时关闭两项可使用旧版属性核验。启用 `complete_search` 会隐含启用普通检索。
- `"use_label_vectors":false` 跳过词库和依赖词库的校正。`"verify_matches":false` 关闭全部核验。服务端禁用的核验不能通过请求开启。

#### 按请求启用空间关系

L3 两个接口均支持布尔参数 `use_relations`，默认为 `false`。例如向 `POST /v1/vector_query` 发送以下请求。

```json
{"query":"离银灰色冰箱最近的那张沙发","use_relations":true,"use_templates":false,"threshold":0.10,"export":false}
```

空间关系试验使用原文和当前实例。启用时请关闭模板和 `include_absent`。关闭总开关 `verify_matches` 时不会启用空间核验。只有单模型新格式索引可用。支持部分中英文的“最近”“旁边”“在……上”单一关系。可与 `use_label_vectors=false` 一起使用。

命中可解析的句式时，会在原查询线程把整句或原有目标短语、新目标短语、参照物放进同一批次编码。在同一份索引上批量评分，依据方向框检验距离、接触和高度，使用 `adjustments.relation` 记录变化及 `anchor_ids` 标出采用的参照候选。实际应用空间核验时返回 `method=spatial_verified_top_two`。没有可信参照物时保留整句匹配。部分框、错标和多义参照可能导致漏检。

### 快照检索

运行 `falhv2 visual-search "瓶装牛奶"` 或向 `POST /v1/visual-search` 发送 `{"query":"瓶装牛奶"}` 即可。

先查最新快照。每张图在一次推理中同时得到存在概率和目标框。只有 `P(Yes) > P(No)` 且框在像素取整前宽高均为正的快照才成为候选。平票排除，框置信度不参与初筛。按 `only_views` 限定后的整轮候选数决定是否复核，批次大小不改变这个规则。

| 本轮候选数 | 处理方式 |
|---|---|
| 0 | 本轮未命中 |
| 1 | 直接命中，使用整图存在概率作为最终分数 |
| 2 或更多 | 对每张候选分别用标框整图和原图裁剪做双图复核。只保留复核 `P(Yes) > P(No)` 的候选，按复核概率降序排列，同分时按框置信度降序排列 |

仅当最新一轮没有候选或复核全部未通过时，才回查历史快照。历史轮单独计数并应用相同规则。

`checked` 逐帧记录整图存在概率 `image_present`、是否执行复核 `verification_performed` 和最终判定 `matched`。初筛排除的帧 `present` 为 `null`，直接命中的帧 `present` 等于 `image_present`，执行复核的帧 `present` 为复核概率，即使未通过也保留该值。`match`、`matches` 只包含最终命中。

命中最新或历史快照时，顶层的 `image_base64` 和 `bbox_base64` 对应排名第一的 `match`（即 `matches[0]`）。`matches` 和 `checked` 内不重复存放图片。未命中时，返回本次检查过的快照中 `timestamp_ns` 最大的原图，遵守 `only_views` 的视角限制。没有可用快照时两张图都为 `null`。

开启导出后，结果额外写入 `outputs/searches/visual/` 下的本次检索目录。命中时的 `rgb.png` 和 `bbox.png` 与响应中两张图解码得到的文件一致，`crop.png` 是未画框的目标裁图。裁图仅随导出保存。

`status` 为 `found_latest` 或 `found_historical` 时读取 `match.map_xyz_m_estimate`，深度不可靠时可能为 `null`。框中包含多个物体时，框中心的深度可能来自其他物体。`no_snapshots` 和 `not_found_in_snapshots` 均表示本次没有匹配。

## CLI 和错误处理

```bash
falhv2 instant-search "蓝色马克杯" --frame-timeout-s 2 --no-export
falhv2 instant-search "蓝色马克杯" --mode fast --threshold 0.10 --no-export
falhv2 visual-search "蓝色马克杯" --no-export
falhv2 vector-search "蓝色马克杯" --top-k 3 --no-export
```

CLI 默认导出，传 `--no-export` 关闭。检索正常执行但未命中时退出码为 0。检索后端报错、没有有效帧或发生回放冲突时以非零状态退出并打印错误 JSON。命令行语法错误仍由参数解析器报告。

HTTP 正常检索均返回 200。失败时读取 JSON 的 `error`。400 表示参数或请求体有误，401 表示鉴权失败，404 表示路径不存在，405 表示检索应使用 POST，408 表示读取请求超时，413 表示正文过大，415 表示需使用 JSON。409 表示回放会话不支持即时检索。快照和 `accurate` 即时检索共用一个 Valen 请求名额。`fast` 即时检索有一个独立名额，忙时返回 429，可稍后重试。502 表示后端处理失败，503 表示缺少有效帧或依赖服务不可用，500 表示服务内部错误。

## 单尺度向量检索

`object_map.semantic_search.evidence_check` 控制单独的证据校验。默认由下方的中英文校验一并启用。证据校验只在单模型 B/256 的普通文本全量检索生效，要求 `complete_search=true`、`verify_matches=true`、`use_label_vectors=true`、`use_templates=false`，并使用现有类别词表。空间关系模式、额外细节模型及缺少必要历史的实例沿用原评分。该配置不增加图像编码，不改变发布的建图索引。HTTP 请求不接受独立的证据校验开关，离线 Python 接口可通过 `rank_text(..., complete_search=True, evidence_check=True)` 或 `query_snapshot(..., complete_search=True, evidence_check=True)` 启用。

分数有改动的实例带有 `pre_check_score` 和 `adjustments` 明细。负值项 `class_gap`、`weak_word`、`weak_label` 分别衡量类别竞争、图像推断词支持不足、检测标签可靠性不足。正值项 `direct_support`、`joint_support` 只在领先分数较低且图文证据一致时生效。结果按未取整的 `score > threshold` 过滤，未指定 `top_k` 时返回所有过线实例。分数没有概率含义，仍可能多报和漏报。

### 中英文类别校验

项目默认设置 `object_map.semantic_search.bilingual_check: true`。旧配置缺少该字段时按关闭处理。它包含上一节的 `evidence_check`，同时打开两项也只执行一次。生效条件相同。可通过 Python 调用 `rank_text("椅子", complete_search=True, bilingual_check=True)` 或 `query_snapshot(map_dir, "椅子", complete_search=True, bilingual_check=True)`。HTTP 请求、离线地图命令行和 Viser 均沿用服务配置。

含汉字且长度不超过 64 个字符的查询会复用当前文本向量，并检查当前候选类别的中文向量和别名。校验使用随包的 `labels_zh_b256.npz`，首次读取后在进程内缓存。缺少该文件、没有匹配类别或不符合语言条件时沿用上轮分数。建图、图像编码和索引格式均保持不变。

受此项影响的候选带 `before_bilingual`、`chinese_similarity` 和 `alias_coverage`。在 `adjustments` 中，`name_support` 表示名称或独立领先证据的较大加分，`bilingual_conflict` 表示中英文对候选类别的判断存在冲突，`weak_match` 表示多种证据都较弱。分数仍按严格大于阈值筛选。若需要全部过线结果，请省略 `top_k`。
