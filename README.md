# FALHv2 (Find Anything Like Humans V2)

机器人无关的**五层架构双地图目标搜索系统**。核心业务仅依赖 `RobotAdapterBase` 抽象契约，与具体机器人底盘、相机和 ROS2 话题完全解耦；通过常驻维护 `object.db`（3D 物体分布图）与 `snapshot.db`（锚点视觉快照图），实现语义向量初筛与 VLM 视觉后检索。

---

## 一、五层架构

| 层级 | 模块路径 | 核心职责 |
| --- | --- | --- |
| **L5 搜索决策与接口** | `falhv2/agent/`、`falhv2/interfaces/` | [找物 Agent](docs/falhv2/search_agent_v1.md) 选择工具并核验结果，[HTTP 检索](docs/falhv2/search_api.md)与[锚点巡检](docs/falhv2/patrol_anchors.md#http-接口)直接调用 L4 |
| **L4 业务能力层** | `falhv2/capabilities/` | 锚点规划、Valen 快照与即时检索、SigLIP2 向量检索、导航控制、工具注册 |
| **L3 双地图维护层** | `falhv2/map_maintainer/` | 两个独立的 L2 流订阅者并行维护 `object.db` 与 `snapshot.db`；实例建图插件发布当前 3D 框 |
| **L2 机器人适配层** | `falhv2/robot_adapter/` | `RobotAdapterBase` 抽象基类、ZMQ IPC 控制请求与传感流、`realman` / `mock` 实现 |
| **L1 传感器与机器人平台** | 机器人底层 ROS2 栈 | RGB-D 相机、TF 树、SLAM 定位建图、Nav2 导航（由机器人本体服务提供） |

---

## 二、代码结构与功能树状图

```text
Find-Anything-Like-Humans-V2/
├── robot.sh                         # L2 机器人适配器启停脚本（自动定位 falhv2 环境）
├── falhv2.sh                        # 管理建图、Valen、Dashboard 与 L5 HTTP 服务
├── pyproject.toml                   # Python 包定义（pip install -e . 注册 falhv2 命令）
├── download_models.sh               # 模型权重下载脚本
│
├── configs/                         # 唯一配置源（falhv2/resources/configs 软链指向此处）
│   ├── falhv2.yaml                  # 总入口：机器人、各层配置文件与共享运行路径
│   ├── L2_robot_adapter.yaml        # 通用 IPC、RGB-D 同步和新鲜度门槛
│   ├── L3_map_maintainer.yaml       # 双地图路径、维护和抓拍策略
│   ├── L4_capabilities.yaml         # 规划、Valen、向量查询和导航参数
│   ├── L5_agent.yaml                # 独立的 HTTP 服务配置与 Agent 开关
│   ├── robots/realman.yaml          # RealMan 专属 ROS2 话题、坐标系、底盘尺寸与深度单位
│   └── requirements-unified-orin.txt # Jetson Orin 统一环境依赖清单
│
├── falhv2/                          # 可安装 Python 包
│   ├── cli.py                       # `falhv2` CLI 统一入口（支持全局 --config 与全部子命令）
│   ├── config.py                    # 统一加载并校验总配置、四层配置和机器人配置
│   ├── paths.py                     # 运行根目录、配置路径、models_dir 统一解析
│   │
│   ├── interfaces/search_api.py      # [L5] HTTP 即时检索与快照检索，默认 127.0.0.1:18767
│   ├── interfaces/patrol_api.py      # [L5] 锚点巡检与进度查询
│   ├── agent/                       # [L5] 搜索决策、模型、候选记忆与证据核验
│   │   └── base.py                  # AgentDecisionEngine 基类 & StubAgentDecisionEngine
│   │
│   ├── capabilities/                # [L4] 业务能力层
│   │   ├── registry.py              # CapabilityRegistry & OpenAI Tool Schemas
│   │   ├── world_view.py            # 双地图只读界面数据投影
│   │   ├── anchor_planning/         # 2D 安全区 + 3D 物体覆盖的字典序 MILP 锚点规划
│   │   ├── visual_search/           # Valen 存在判断、定位、双图复核及本地 CUDA 推理服务
│   │   ├── instant_search.py        # Valen 或 SigLIP2 单帧检索和地图坐标估计
│   │   ├── vector_search/           # SigLIP2 向量检索客户端（对接 :18761）
│   │   ├── navigation/              # 基于 L2 ZMQ 请求的锚点/坐标导航与位姿查询
│   │   └── workflows.py             # 主动找物体组合工作流
│   │
│   ├── map_maintainer/              # [L3] 双地图维护层
│   │   ├── daemon.py                # `falhv2 map-daemon` 常驻守护进程入口
│   │   ├── object_map/              # 地图 1：无类别 3D 物体分布图
│   │   │   ├── contracts.py         # L2 帧输入与完整物体地图输出约定
│   │   │   ├── maintainer.py        # 加载实例建图插件
│   │   │   ├── instance_mapping/    # 逐帧建图、内部续建和文本调试
│   │   │   └── store.py             # ObjectMapStore：当前无类别 3D 包围盒读写
│   │   ├── snapshot_map/            # 地图 2：锚点视觉快照图
│   │   │   ├── maintainer.py        # 仅读取 L2 RGB-D/pose 与锚点计划，到点稳定后抓拍
│   │   │   └── store.py             # SnapshotMapStore 门面
│   │   └── storage/                 # SQLite 公共字段与双地图异步写入器
│   │
│   ├── robot_adapter/               # [L2] 机器人适配层
│   │   ├── base.py                  # RobotAdapterBase 抽象基类
│   │   ├── service.py               # 适配器启动入口（唯一感知机器人型号的模块）
│   │   ├── ipc_server.py            # ZMQ IPC 控制请求服务端
│   │   ├── client.py                # 机器人无关的 L2 ZMQ 请求客户端
│   │   ├── telemetry.py             # ZMQ 轻量元数据订阅（实时位姿/栅格缓存）
│   │   ├── models.py                # 统一数据结构（GridData / RGBDFrame / CameraIntrinsics）
│   │   ├── camera_parameters.py     # 独立 RealSense 标定参数导出工具
│   │   ├── adapters/                # 具体机器人实现
│   │   │   ├── realman.py           # RealMan 适配器（毫秒级遥测位姿 + ROS2 桥接/导航）
│   │   │   └── mock.py              # 无硬件 Mock 适配器（用于离线开发与单测）
│   │   └── ros2/                    # RealMan 专属 ROS2 桥接与 Nav2 封装（L3/L4 不直接导入）
│   └── interfaces/web/              # 独立只读双地图 Web 界面（不属于 L3）
│
├── data/maps/                       # 运行时持久化目录（git 忽略）
│   ├── object.db                    # 当前无类别 3D 物体包围盒
│   ├── snapshot.db                  # 锚点计划、视角新鲜度、快照索引与游标
│   └── snapshots/                   # 锚点 RGB-D 快照文件
│
└── tests/                           # 当前架构单元测试
```

---

## 三、Get Started 快速上手

### 1. 环境配置

建议使用独立的 Conda 环境 `falhv2`（Python 3.10）：

```bash
# 1) 创建并激活环境
conda create -n falhv2 python=3.10 -y
conda activate falhv2

# 2) RealMan Orin：先安装本机 NVIDIA torch/torchvision wheel
# 将 WHEEL_DIR 设为存放以下两个 wheel 的实际目录
WHEEL_DIR=/path/to/torch-wheels
python -m pip install \
  "$WHEEL_DIR"/torch-2.5.0a0+872d972e41.nv24.8-cp310-cp310-linux_aarch64.whl \
  "$WHEEL_DIR"/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl

# 3) 安装唯一的 Orin 全量依赖清单
pip install -r configs/requirements-unified-orin.txt

# 4) 以可编辑模式安装 falhv2 包（注册 `falhv2` 全局命令）
pip install -e . --no-deps

# 5) 如需 Rerun 可视化，按 Orin 环境约定单独安装
pip install --no-deps rerun-sdk==0.31.4
```

> **提示**：非 Orin 开发或只跑 `mock` 单测，直接执行 `pip install -e .` 安装 `pyproject.toml` 中的核心依赖；实验性 Open3D 射线后端可另装 `open3d==0.20.0`。集成 L2 在运行启动脚本前请先执行 `conda activate falhv2`，以加载 TensorRT 动态库和课题二路径。

### 2. 准备模型权重

所有模型权重统一放在同一个根目录（默认 `/home/realman/ke2/models_weights`），通过 `configs/falhv2.yaml` 中的 `runtime.models_dir` 或环境变量 `FALHV2_MODELS_DIR` 一次性指定：

```text
<models_dir>/
├── huggingface/                         # 原始 Valen-Decision-1.5-4B 缓存
├── huggingface-ke2/                     # Orin 兼容目录，复用原始权重
├── cubifyanything/cutr_rgbd.pth         # 3D 框检测权重
├── sam2/sam2.1-hiera-small/             # SAM2 分割权重
├── SigLIP2/ViT-B-16-SigLIP2-256/        # SigLIP2 视觉-文本编码器
├── yolo/yolo26s-seg.pt                  # 人体分割过滤权重
└── lingbot-depth-trt/640x480/lingbot_depth_nt1200_fp16_qkv_opt2.engine
```

集成 L2 的 `L4_capabilities.yaml` 将 `hf_home` 指向 `huggingface-ke2`。这里的 `block_attention.py` 对可选的 `flash_attn` 导入做了异常处理，允许 Transformers 加载模型自带的 PyTorch 实现。保留原始 `huggingface` 目录，兼容目录中的权重链接依赖它。

如需自定义模型路径：

```bash
export FALHV2_MODELS_DIR=/your/path/to/models_weights
```

### 3. 启动服务

#### jicheng 开机自启与代码更新

集成机由 `realman` 用户的 `~/.config/systemd/user/falhv2.service` 统一管理。该用户已开启 `Linger`，开机无需登录。服务等待 `realman_master.service` 运行，激活 Conda 环境，先执行 `bash robot.sh jicheng`。栅格和 RGB-D 就绪后，再执行 `bash falhv2.sh up --keep-dual-map`，继续维护现有地图并按配置启动 Valen、地图界面和 HTTP API。

**修改后台 Python 代码或 YAML 配置后**，用 `realman` 登录 jicheng，在没有正在执行的导航或采集任务时运行以下命令。重启会短暂中断服务并重新加载模型，无需重启机器人，也无需先激活 Conda。

```bash
systemctl --user restart falhv2.service
systemctl --user status falhv2.service --no-pager
```

如果不想让终端等待启动完成，可用下面两条命令替代上面的同步重启。第一条提交重启任务后立即返回，第二条持续显示启动进度。按 Ctrl+C 退出日志查看，不会停止服务。

```bash
systemctl --user --no-block restart falhv2.service
journalctl --user-unit=falhv2.service -b -n 30 -f
```

同步重启时终端可能长时间没有输出。可在另一个终端查看上面的日志。若看到 `deactivating`，先等旧进程退出。若出现 `FALHv2 dashboard did not become ready` 或 `FALHv2 search API did not become ready`，检查对应的 `.run/dashboard.log` 或 `.run/api-serve.log`。启动脚本会在进程存活期间分别等待这两个服务的健康检查，等待上限各约 30 秒。

- 只改了已注册的网页静态文件，刷新浏览器即可。新增后端路由或修改服务端代码需要重启。
- 只改命令行工具的代码，下次执行该命令时生效。若后台服务也使用这段代码，仍需重启。
- 只有修改了 systemd 单元文件，才需在重启前执行 `systemctl --user daemon-reload`。
- `restart` 也会启动尚未运行的服务。只想等下次开机自动启动时，用 `systemctl --user enable falhv2.service`，用 `systemctl --user is-enabled falhv2.service` 确认。

**自启后仍可在终端使用 CLI。** 新开一个 SSH 终端后，激活同一个环境即可调用正在运行的服务。

```bash
cd ~/ke2/Find-Anything-Like-Humans-V2
source /rm_nvme/recordings/miniconda3/etc/profile.d/conda.sh
conda activate falhv2
falhv2 status
falhv2 pose
falhv2 list-anchors
falhv2 dashboard
```

`falhv2 save-frame`、`falhv2 snap` 和检索命令也可照常使用。前者保存文件，`snap` 会写入快照库，可先用 `falhv2 snap --dry-run` 预览。终端退出不影响自启服务。日常启停统一用 `systemctl --user`，避免重复运行下方的手动启停脚本。

服务显示 `active (exited)` 表示启动脚本已成功返回。启动失败后每 20 秒重试，启动完成后不会逐个监控后台进程。用 `falhv2 status` 查看实际健康状态。排查问题时可以查看启动日志和各组件日志。

```bash
journalctl --user-unit=falhv2.service -b -n 80 --no-pager
tail -n 30 .run/{robot-adapter,map-daemon,valen-serve,dashboard,api-serve}.log
```

#### 手动启动

以下步骤适用于未启用自启的设备或临时调试。若要在 jicheng 上手动切换地图、回放或直接运行脚本，先用 `systemctl --user stop falhv2.service` 停止整套服务。调试结束后，停止手动启动的进程，再用 `systemctl --user start falhv2.service` 恢复正常运行。

```bash
# Step 1: 集成 L2 默认使用 jicheng，离线调试用 mock
bash robot.sh jicheng
# bash robot.sh realman  # 原机配置
# bash robot.sh mock

# Step 2: 启动双地图维护服务、Valen、地图界面与 HTTP 检索
bash falhv2.sh up
```

集成 L2 使用 `configs/robots/jicheng.yaml`。适配器订阅 `/head_wide_cam`，要求驱动已把深度配准到彩色光学系。它按 CameraInfo 校正彩色畸变，保留零畸变深度，居中裁剪并等比缩放到 640×480。输出沿用原图时间戳和光学系，仍需图像时刻的地图到相机 TF。切换配置前先执行 `bash robot.sh down`。原机 `realman` 默认不做重采样。

集成机依赖仓库外的头部相机 TF 服务 `~/ke2/services/l2_head_camera_tf/`。可用 `systemctl --user is-active ke2-head-camera-tf` 查看状态，并运行 `~/ke2/services/l2_head_camera_tf/check.sh` 检查 TF 链路。多姿态外参标定尚未完成。

`jicheng` 加载已保存的导航地图时，L2 根据 `ros2.map_manifest`（默认 `~/maps/map_manifest.json`）跟随当前地图。收到 `/map` 或定期从 `/map_server/map` 刷新时，L2 检查当前地图的 YAML 和 PGM。若空闲阈值将灰度 205 误判为空闲，且原图按原配置解码的内容和坐标与 ROS 栅格完全一致，L2 在内存中按空闲阈值 0.196 恢复未知区。地图界面、`live-map` 和 `plan-anchors` 共用修正后的栅格。无需逐图改 YAML，也不会改写 ROS 地图或触发重新定位。

实时建图时直接使用 SLAM 数据。若切图期间地图清单尚未更新、文件缺失或栅格不匹配，L2 保留 ROS 原值并在后续取图时重试。在 `.run/robot-adapter.log` 中查找 `Restored` 查看恢复数量，查找 `Static grid check skipped` 排查未通过的校验。该处理仅针对普通、未反色的三值 PGM。底盘导航仍使用自身的地图配置。

`jicheng` 默认开启 `ros2.low_latency_rgbd`。仅动态 `/tf` 使用 Best Effort、深度 5，静态 TF 和地图订阅保持原配置。单个后台线程处理图像，忙时不追加解码任务，空闲后优先处理已有对应时刻 TF 和里程计的最新帧。修改开关在下次启动桥接进程时生效。

桥接日志每 10 秒打印累计计数。`expired` 是等待超时（`wait_timeout`）、排队超龄（`aged_in_queue`）和解码后超龄（`aged_in_decode`）之和。到达时已超龄的 `late_arrival` 计入 `invalid`。`superseded` 表示选中更新帧后主动跳过的旧帧。等待上限为 150 ms。原机的帧龄上限为 500 ms。

集成机在 `configs/robots/jicheng.yaml` 中设置 `historical_rgbd_max_age_ms: 2500` 和 `odom_history_s: 5`。桥接与下游读取使用同一个帧龄上限。建图使用 `rgbd.pose` 中按彩色图时间戳查询的底盘与相机 TF，以及该时刻附近的里程计。启动时需先积累历史数据，缺少对应位姿的图像会被丢弃。

`jicheng` 的 `get_pose()` 使用独立的 `tf.live` 消息（10 Hz），规划用的相机外参也从该消息读取。底盘和相机安装姿态分别检查 TF 源时间戳，超过 500 ms 或超前超过 100 ms 时对应查询失败。历史图像的位姿不参与实时查询。

### L5 HTTP 检索与锚点巡检

默认监听 `127.0.0.1:18767`。POST 接收 JSON 请求体。其他电脑可先运行 `ssh -N -L 18767:127.0.0.1:18767 jicheng`，再在本机调用。参数、返回示例和内网鉴权见 [HTTP 检索接口说明](docs/falhv2/search_api.md)。

#### HTTP 遍历锚点

`POST /v1/patrol-anchors` 读取当前地图已发布的计划，与 `falhv2 patrol-anchors` 共用执行逻辑。先用 `falhv2 list-anchors` 确认有锚点。空计划返回 409，接口不会自动规划。巡检与检索共用端口和令牌。

```bash
# 预览全量路线，不移动底盘
curl -sS http://127.0.0.1:18767/v1/patrol-anchors \
  -H 'Content-Type: application/json' -d '{"mode":"all","dry_run":true,"return_home":true}'

# 查询当前进度或最近一次 HTTP 执行结果
curl -sS http://127.0.0.1:18767/v1/patrol-anchors
```

`mode` 必填。`all` 重拍全部视角，`pending` 只补拍未访问或已过期的视角。省略 `dry_run` 时只预览，查看 `route` 和 `planned_views`。

**以下命令会驱动底盘**。确认现场适合移动后再执行。`return_home` 默认关闭，设为 `true` 时完成后返回出发位置和朝向。

```bash
curl -sS http://127.0.0.1:18767/v1/patrol-anchors \
  -H 'Content-Type: application/json' -d '{"mode":"all","dry_run":false,"return_home":true}'
```

POST 等到整次巡检结束才返回。看 `success`、`status` 和已确认抓拍的数量 `refreshed`。执行中用上面的 GET 查询进度，服务重启后记录清空。**断线不会停止巡检，请先查状态，避免自动重发。** 同一运行目录的 CLI 或 HTTP 已在巡检时，再次执行返回 429。单次导航超时 `timeout_s` 和重试开关 `retry_aborted` 见[巡检接口说明](docs/falhv2/patrol_anchors.md#http-接口)。

#### 即时检索与快照检索

L5 已关闭 `/v1/vector-search`，请求该路径返回 HTTP 404。命令行 `falhv2 vector-search` 和即时检索的 `fast` 模式仍可使用。

双击机器人运行目录下的 `data/http_history/index.html` 可以查看最近 50 次 HTTP 检索。每次调用都按日期单独保存一个文件夹，打开其中的 `查看.html` 可以看到时间、请求参数、耗时、返回结果和响应中的图片。服务和设备重启后仍保留全部记录。文件说明和耗时口径见[调用历史](docs/falhv2/search_api.md#调用历史)。

```bash
curl -sS http://127.0.0.1:18767/health
curl -sS http://127.0.0.1:18767/v1/instant-search -H 'Content-Type: application/json' -d '{"query":"蓝色马克杯","mode":"fast"}'
curl -sS http://127.0.0.1:18767/v1/instant-search -H 'Content-Type: application/json' -d '{"query":"蓝色马克杯"}'
curl -sS http://127.0.0.1:18767/v1/visual-search  -H 'Content-Type: application/json' -d '{"query":"蓝色马克杯"}'
```

两种 HTTP 检索均由 L4 判断是否命中。命令行 JSON、HTTP 响应、Python 返回字典和新导出的 `result.json` 都有顶层布尔字段 `success`。正常完成时，`true` 表示命中，`false` 表示未命中。命令行退出码 0 或 HTTP 200 只说明请求执行完成。检索报错的 JSON 也会返回 `success: false`，请读取 `error`。即时检索命中后，使用三维坐标前还需检查 `results[0].presence.localized`。快照检索的历史命中也算成功。

即时检索通过 `mode` 选择一种模式，每次请求只返回一份 JSON。省略 `mode` 等同于 `"accurate"`。两种模式都只看最新有效帧，最多返回一个目标。

- `fast` 使用本机 L3 常驻的 YOLOE 和 SigLIP2 检测并匹配当前画面中的候选框。只返回相似度最高且严格超过 `threshold` 的框，默认阈值为 0.10。分数是余弦相似度。
- `accurate` 只调用一次 Valen，同时判断目标是否存在并预测目标框。整图存在概率达到 0.5 且目标框有效就命中，分数为整图存在概率。否则直接返回未命中。框置信度只供参考。即时检索不进行双图复核。

快照检索按批次同时判断存在性和预测目标框。每轮只将 `Yes > No` 且框有效的快照列为候选，平票排除。整轮只有一张候选时直接命中，有多张时全部做双图复核，只保留复核结果为 `Yes > No` 的快照。先查最新快照，整轮没有最终命中才查历史快照。结果中的 `verification_performed` 表示该帧是否经过复核。

即时检索和快照检索正常完成时都返回 `image_type`（固定为 `rgb`）、原图 `image_base64` 和标框图 `bbox_base64`。两张图均为全分辨率 PNG 的纯 Base64 编码。即时检索使用当前帧，快照检索使用排名第一的 `match` 对应帧。未命中时标框图为 `null`，快照检索返回实际检查过的最新一帧原图。没有可用快照时两张图均为 `null`。

HTTP 默认保存调用历史和响应中的图片。`export` 默认值为 `false`，设为 `true` 会在 `outputs/searches/` 下额外导出结果。CLI 默认导出。关闭导出仍会收到图片，解码示例见[两种检索的图片字段](docs/falhv2/search_api.md#两种检索的图片字段)。

即时检索命中后从 `results[0].box.center` 读取地图系米制坐标。深度不可靠时该字段为 `null`，仍返回带框图片。未命中时 `results` 为空。回放会话拒绝即时检索。

> 实例建图配置位于 `configs/L3_map_maintainer.yaml` 的 `object_map` 段。内部续建、模型和调试配置见 [物体地图维护接口](docs/falhv2/object_map_maintainer_interface.md)。

在 `object_map.frontend.person` 中调整人体过滤。默认合并 YOLOE 人体及头、手、脚等部位的 SAM2 轮廓与独立分割器置信度达到 0.30 的人体掩码。置信度达到 0.05 的碎片，只有自身面积至少 5% 与已确认区域重合时才用于补全轮廓。碎片之间不能相互确认。轮廓向外扩展 1 像素。若新增边缘像素比相邻人体远，且实测深度差超过 `frontend.instance_geometry.depth_jump_m`（默认 0.12 米），该像素仍作为背景保留。丢弃人体候选和重叠面积超过自身 20% 的物体，其他物体仅扣除重叠像素。场景点云也排除这些像素。原始图像和分割调试视图仍可显示人，既有实例不会被追溯清除。
>
> **常用启动选项**：
> - `bash falhv2.sh up --no-api` 本次关闭检索和巡检 API，`--api` 可强制启动。也可以在独立终端运行 `falhv2 api-serve`。
> - `FALHV2_START_VALEN=0 bash falhv2.sh up`：不启动 Valen 服务（节省显存）；地图界面仍按 `dashboard.enabled` 启动。
> - `bash falhv2.sh up --no-dashboard`：此次不启动地图界面；`--dashboard=true` 可覆盖配置并强制启动。默认由 `configs/falhv2.yaml` 的 `dashboard.enabled: true` 控制。
> - `bash falhv2.sh up --reset-dual-map=true`：启动时删除并重建两个地图数据库和快照文件（默认保留）；`--reset-dual-map=false` 或 `--keep-dual-map` 可覆盖配置中的重置开关。
> - `bash falhv2.sh status`：查看地图界面及其他服务是否运行；`bash falhv2.sh down` 会一并停止地图界面。
> - `bash falhv2.sh logs` / `bash robot.sh logs`：实时查看服务日志。

从空白 FALHv2 状态重新开始：

```bash
bash falhv2.sh clear
bash falhv2.sh up
```

`clear` 先列出将清理的路径，输入 `y` 确认（直接回车或输入 `N` 取消）后停止 FALHv2 服务并删除双地图数据库、实例续建检查点、锚点快照、`outputs/` 导出、旧 `data/instance_mapping/live_*` 记录及 FALHv2 服务日志。非交互调用可使用 `bash falhv2.sh clear --yes`。`.run/*backup*` 人工备份默认保留；需要同时清理时加 `--include-backups`。机器人适配器、SLAM 地图、模型权重、配置和 `.run/robot-adapter.log` 不在清理范围内。清理后服务保持停止。

### 选择地图与归档

直接运行 `bash falhv2.sh up` 仍接收真机实时数据并继续默认地图。地图选项只对本次服务有效。切换前先运行 `bash falhv2.sh down`。

| 命令 | 行为 |
| --- | --- |
| `falhv2 map archive --name room-a` | 停止服务后，将默认地图移到 `data/maps/archives/room-a/`。默认地图腾空。 |
| `bash falhv2.sh up --map empty` | 默认地图有数据时先自动归档，然后从空图启动。 |
| `bash falhv2.sh up --new-map room-a` | 在存档目录新建空地图，现有默认地图保留。若名称已存在，报错。 |
| `bash falhv2.sh up --map room-a` | 在同一个存档上继续读写。若名称不存在，报错并提示如何创建。 |

归档包含实例检查点、双地图数据库和 SQLite 日志、锚点快照与检索证据。第一次归档时自动整理旧版 `data/maps/` 布局，之后默认地图位于 `data/maps/active/`。老目录迁移中断时，可以在停服务后运行 `falhv2 map recover` 完成归档。归档与自动归档都不覆盖同名目录。选中地图时，Dashboard、L3 和查询使用同一套路径。若要单独运行查询 CLI，可使用 `FALHV2_SESSION=.run/map-session.json falhv2 status`，其他查询命令也可用同样前缀。该文件由 `falhv2.sh up` 创建，由 `down` 清理。

### 用录制数据启动

在机器人正式仓库中启动回放接收端。第一次创建地图，之后换成 `--map replay-room` 续建。

```bash
bash falhv2.sh up --source replay --new-map replay-room
```

接收端就绪后，在另一个终端运行播放器。

```bash
cd /home/realman/ssd/l2_ros2_recording/replay_l2
./replay.sh mcap ../bags/l2_20261210_202108_186886396
```

- `--source replay` 要求显式指定 `--map NAME`、`--new-map NAME` 或 `--map empty`。其中 `--map empty` 会先归档默认地图，再用空的默认地图。临时试播可用 `--new-map` 保留默认地图。
- 默认使用 `ipc:///tmp/falhv2_recording_replay.ipc`，按录制速度接收。实例地图和快照地图各自保留一张最新待处理帧。回放结束后保存最后处理的状态，并保留查询与 Dashboard，直到执行 `bash falhv2.sh down`。
- 若需逐帧对照，把项目端设为 `--replay-delivery ack`，播放器加 `--delivery ack`。接收端在实例和快照处理结束后确认该帧，在最后的实例检查点提交后确认结束。若更换地址，项目端用 `--replay-endpoint`，播放器用 `--endpoint`，两侧使用同一专用 IPC。
- 帧时间沿用录制时钟。续建时，录制地图 ID 必须与检查点相同，首帧必须晚于检查点。`--map-id` 只应用于确知录制和存档使用同一坐标系的情况。完整重播可以另建一个空存档。
- 回放会话只读取录制的位姿和栅格，导航及依赖真机配置的锚点规划不可用。录制未包含栅格或位姿的时段，界面会缺少相应内容。

### 4. 常用命令

向量、快照和即时检索 CLI 默认分别导出到 `outputs/searches/vector/`、`outputs/searches/visual/` 和 `outputs/searches/instant/`。三条命令都可加 `--no-export`。向量检索只为过阈值且有代表图的实例导出标注，照片上标有拍摄时间。

```bash
# 查看双地图统计与各服务健康状态
falhv2 status

# 显示已运行的地图界面链接
falhv2 dashboard

# 预览观察锚点，保留当前计划和手动快照
falhv2 plan-anchors --dry-run

# 预览并跳过文件导出，只在终端输出统计数据
falhv2 plan-anchors --dry-run --no-export

# 遥控到位停稳后手动拍一张，原地转向后可再次执行
falhv2 snap

# 查看所有锚点视角及快照新鲜度（fresh / stale / unvisited）
falhv2 list-anchors

# 预览全部锚点的访问顺序，不下发导航目标
falhv2 patrol-anchors --all --dry-run

# 查询当前物体地图的语义向量（由 map-daemon 提供）
falhv2 vector-search "蓝色马克杯"
# 只输出 JSON 时加 --no-export

# Valen VLM 视觉后检索（查询 snapshot.db 锚点快照，输出 3D 坐标）
falhv2 visual-search "蓝色马克杯"

# 用当前 L2 帧定位，默认最多等待 2 秒取帧
# JSON 含整帧图片，重定向可避免在终端打印很长的 Base64
falhv2 instant-search "蓝色马克杯" --no-export > accurate.json
falhv2 instant-search "蓝色马克杯" --mode fast --threshold 0.10 --no-export > fast.json

# 查询当前机器人位姿
falhv2 pose

# 保存一帧实时 RGB-D、相机标定和曝光时刻的位姿
falhv2 save-frame

# 导航到指定锚点（先 --dry-run 校验，去掉 --dry-run 发送真实导航目标）
falhv2 navigate --station 0 --yaw 0 --dry-run

# 手动清空持久化物体地图（加 --all 同时清空锚点与快照库）
falhv2 map-reset
# falhv2 map-reset --all

# L5 默认沿用 active_search。可按次选 V1，只查快照，不移动。
falhv2 cmd --engine search_agent_v1 --no-move "帮我找蓝色马克杯"
```

#### 规划观察锚点

`falhv2 plan-anchors --dry-run` 只读取当前 L2 栅格、标定和 L3 物体框。预览结果写入 `outputs/anchor_plan_preview/`，返回 `published=false` 和 `plan_revision=null`。加 `--no-export` 可跳过文件导出。**单独使用 `--no-export` 仍会发布计划**。直接运行 `falhv2 plan-anchors` 会替换当前计划并清理未继承的旧快照。

- 默认以 0.25 米为初筛间距，保留地图原始分辨率做安全检查。优先评估每个连通区各网格块的代表点，在选中位置和接近阈值的物体附近回到原始栅格细化。使用 `--station-spacing-m 0` 可对照遍历距离内全部安全站位。两种方式均保留所有连通区，不校验从当前位置出发的路径。
- 观察模型使用实心轴对齐包围框。严格被其他框包围的目标在 `object_diagnostics` 中标记为 `enclosed_by_aabb`。总覆盖率始终按全部输入目标计算。即使存在不可覆盖目标，也会在有合格视角的目标集合上先减少站位，再减少照片。最优性仅针对已评估候选。`partial` 表示有目标未覆盖，`audit.status=passed` 表示高密度复核保留了候选计划的目标覆盖。
- `statistics.total_planning_seconds` 记录从安全格筛选到最终复核的耗时。`timing_s` 单列文件导出耗时。`--selection-time-limit-s` 只限制整数求解的共享预算，默认配置为 5 秒。
- 源码部署可在项目根目录用当前 Python 环境执行 `python setup.py build_ext --inplace` 构建可选的双精度射线加速模块，需要 C++ 编译器和 Python 头文件。未安装扩展时自动沿用 NumPy。可检查 `statistics.ray_backend` 确认实际后端。

#### 用本地备份规划三维凸包区域

`plan-anchors --region-scan` 只读取已保存的输入，校验压缩文件和重建场景的 SHA-256。它在创建实时客户端和地图存储之前返回，始终为 `published=false`。备份目录下须有 `plan-anchors/input.json.gz` 和 `plan-anchors/input.sha256`，也可以直接指定包含这两个文件的目录。

```bash
falhv2 plan-anchors --region-scan /path/to/scan --output-dir outputs/region-demo
```

输出路径须是新目录。省略 `--output-dir` 时按时间保存到 `outputs/region_plans/`。加 `--no-export` 只打印摘要。打开单文件 `index.html` 即可离线查看，`region_plan.json` 含物体框、凸包网格、站位、各方向的相机位姿、视锥、覆盖关系、未覆盖原因和逐物体对照，`parameters.yaml` 记录本次生效的参数与标定。

- **站位和朝向**。沿用备份的三态栅格、底盘外接圆与安全余量，默认只在采集点所在的四连通安全区选站。底盘从地图 +X 轴逆时针旋转，光心与光轴另计安装偏移、俯仰、偏航和横滚。图中金色箭头表示朝向，虚线圆表示转动安全半径。站位编号不代表访问顺序，栅格连通性不能保证实车可达。
- **区域大小**。从每个定向物体框的 8 个角点出发，按中心距离依次尝试合并相邻框。限制最近框间隙、任意两中心的水平距离和高差，同时要求至少一个共同站位与朝向能让全部角点满足画面留边，且各成员中心的距离和成像尺度合格。针孔视锥是凸集，因此角点全部入画能保证它们的三维凸包完整入画。最小参考细节像素按 `min(fx,fy) × 参考尺寸 / 成员中心光轴深度` 估算。视锥实线表示画幅，内侧虚线表示留边，绘制长度延伸至覆盖区域的最远顶点。
- **遮挡和照片选择**。射线与原始定向框求交，凸包间隙保留为空。整簇的可见面积比例以成员投影并集为分母，分子为首先击中簇内物体的面积。另按单个成员的无遮挡面积统计可见成员，同一照片必须通过两种比例和整簇面积门槛。没有合格照片的簇沿合并树拆开，保留未覆盖单体。求解器优先覆盖可行区域，再尽量减少站位、照片，最后在相同资源下择优。高密度复核不合格的覆盖关系会被剔除并尝试重选。
- **参数和对照**。编辑 [L4_capabilities.yaml](configs/L4_capabilities.yaml) 中的 `plan-anchors.region_planning`。命令行的 `--station-spacing-m`、`--yaw-step-deg` 只覆盖本次区域采样，`--selection-time-limit-s` 作用于两种方案。相机与底盘标定来自备份。对照行按同一逐物体规则复核两套照片。原方案采用备份的站位间距和 L4 的逐物体角步长，可使用全部安全区。同区对照只过滤原方案的跨区站位，未重新求解。成员达到可见面积阈值不代表逐物体复核合格。相机投影仅模拟已建图物体框之间的遮挡，未建模墙体高度、纹理和识别效果。

#### 遍历锚点

先用 `falhv2 patrol-anchors --all --dry-run` 查看 `route` 和计划拍摄的视角数 `planned_views`。FALHv2 按直线距离估算访问顺序，同一站的各个方向连续拍摄。预览不验证能否通行。执行时由 RealMan 的 Nav2 判断能否从当前位置到达目标，并负责路径规划和避障。

**以下命令会驱动底盘**。全量重拍用 `falhv2 patrol-anchors --all`，只补拍未访问或已过期的视角用 `falhv2 patrol-anchors --pending`。

巡检和返航时，底层明确返回 `aborted` 后，FALHv2 默认等待 1 秒，核对地图和计划后重试同一目标一次。加 `--no-retry` 可关闭。重试失败、其他导航失败或未确认抓拍时停止巡检。每个视角的尝试记录见 `visits[].attempts`，详见[巡检说明](docs/falhv2/patrol_anchors.md)。

#### 手动设置锚点快照

在真机上停稳，执行 `falhv2 snap`，保持静止直到命令返回。它等待命令发出后曝光的同步 RGB-D 帧，默认最多等 5 秒，可用 `--frame-timeout-s 10` 调整。需要在线的 L2 定位、相机和栅格。命令不会移动机器人，空快照库也可直接开始采集。

| 操作 | 命令 |
| --- | --- |
| 先看会归到哪个锚点和方向，不写入 | `falhv2 snap --dry-run` |
| 按默认阈值保存 | `falhv2 snap` |
| 在 40 厘米内归并，方向差 15° 以内算同向 | `falhv2 snap --radius-m 0.40 --yaw-tol-deg 15` |
| 强制在当前坐标新建锚点 | `falhv2 snap --new` |
| 只允许归入指定锚点，超出半径则报错 | `falhv2 snap --station 42 --radius-m 0.40` |
| 查看该锚点下已拍摄的有效方向 | `falhv2 list-anchors --station 42 --status fresh` |

将示例中的 42 换成返回的 `station_index`。默认先按底盘在地图中的平面位置选最近锚点，25 厘米内沿用该点，超出则新建（`new_station`）。在选定锚点内，按最短圆周角差匹配航向，10° 以内更新原方向（`refresh`），其余新增方向（`new_yaw`）。`yaw_index` 是方向编号，角度见 `yaw_deg`。归并保留锚点原坐标，快照保留曝光时真实的底盘和相机位姿。

结果直接进入当前 `snapshot.db`，可供地图界面和快照检索使用。每个方向保留首次和最新两张，L3 仍按原配置自动更新最新一张。重新执行 `plan-anchors` 会替换计划，未被新计划继承的手动视角也会移除。

#### 保存当前 RGB-D 帧

在运行 L2 的机器人上执行 `falhv2 save-frame`。每次在 `outputs/frames/` 下新建一个带拍摄时间的目录，终端 JSON 的 `directory` 给出绝对路径。用 `falhv2 save-frame -o ~/ke2/datasets` 可指定父目录。命令等候采集请求之后曝光的同步帧，默认最多等 5 秒，可用 `--frame-timeout-s 10` 调整。回放会话或超时会返回非零退出码。采集不移动机器人，也不读写双地图数据库。

| 文件 | 内容 |
| --- | --- |
| `rgb.png` | L2 输出的无损彩色图，与深度图像素对齐 |
| `depth.png` | L2 的原始 16 位深度值，乘以 `meta.json` 中的 `depth_scale_m` 得到米，0 表示无效 |
| `depth_m.npy` | 同一深度图的 float32 米制数组，可用 `np.load("depth_m.npy", allow_pickle=False)` 读取 |
| `depth_preview.png` | 0 至 5 米的伪彩色预览，无效像素为黑色，仅供查看 |
| `meta.json` | 纳秒时间戳、地图标识、相机内参、同步信息、速度和位姿。底盘 `robot_pose` 包含米制 x、y、z 和弧度、角度两种航向值 |

位姿和图像来自同一条 `rgbd.pose` 消息。`T_map_camera` 和 `T_map_base` 分别将相机光学坐标、底盘坐标变换到地图坐标，`T_base_camera` 将相机光学坐标变换到底盘坐标。

#### 地图视角与操作

界面默认随 `bash falhv2.sh up` 启动，启动完成后会打印可点击的 `http://127.0.0.1:18766/`；已启动时运行 `falhv2 dashboard` 也会打印该链接，不会再启动一个服务。开关为 `configs/falhv2.yaml` 的 `dashboard.enabled`；`up --dashboard=true|false`（或 `--no-dashboard`）可覆盖此次启动。刷新间隔由同一段的 `map_refresh_s`（栅格、物体框与锚点）、`cloud_refresh_s`（物体点云）、`pose_refresh_s`（机器人位姿）控制，单位均为秒。修改配置后重启地图界面并刷新浏览器；页面不可见时会暂停请求。

地图界面默认只监听机器人本机 `127.0.0.1:18766`。以集成机器人为例，开发电脑上运行 `ssh -L 18766:127.0.0.1:18766 jicheng`，再打开 `http://127.0.0.1:18766/`。连接其他设备时替换 SSH 主机名。页面叠加 L2 占据栅格、实例地图 `data/maps/object_map/checkpoint.sqlite3` 的抽样点云、`object.db` 的 3D 框、`snapshot.db` 的锚点和机器人实时位姿。底栏可独立开关图层。所有操作只改变浏览器视角，不发送机器人控制命令。

首次收到有效位姿时，画面以机器人为中心，短边显示约 8 米。定位尚未就绪时先显示可用地图。手动调整后，刷新数据不会自动跳回机器人。左下角标尺表示画面水平方向的地面距离。

| 操作 | 效果 |
| --- | --- |
| 左键拖动、单指拖动或方向键 | 平移地图 |
| 右键拖动、Shift + 左键拖动 | 水平旋转、上下调整俯仰。触屏可点右下角的旋转按钮切换单指操作 |
| 双击地图 | 把选中的地面位置移到中心，后续围绕这里旋转 |
| 滚轮、双指捏合 | 以指针或双指中点为中心缩放。加减按钮以画面中心缩放 |
| 定位机器人（R） | 一次性回到机器人当前的局部视角 |
| 跟随 | 持续将机器人放在中心。手动平移、双击换中心或偏离中心缩放会退出跟随 |
| 俯视（T） | 在俯视与倾斜视角之间切换，保留观察位置和缩放 |
| 全图（F） | 俯视整张地图 |

地图相机的独立回归测试可在装有 Node.js 的开发机运行 `node --test tests/test_dashboard_camera.mjs`。机器人运行地图界面无需 Node.js。

### 5. 停止服务

使用 systemd 的 jicheng 上，临时停止整套 FALHv2 服务用以下命令。下次开机仍会自动启动。

```bash
systemctl --user stop falhv2.service
```

若要取消今后的开机自启，执行 `systemctl --user disable falhv2.service`。该命令保留当前运行状态。

手动启动的服务按相反顺序停止。

```bash
bash falhv2.sh down
bash robot.sh down
```

---

## 四、配置与双地图持久化

- **两个数据库文件**：L3 在线运行时分别写入 `object.db` 的物体和 `snapshot.db` 的抓拍；L4 重规划时从 `object.db` 读取当前 3D 包围盒，直接从 L2 获取当前栅格与相机参数，随后把锚点计划写入 `snapshot.db`。RGB/深度文件保存在 `snapshots/`。
- **统一配置入口**：`configs/falhv2.yaml` 选择机器人、L2～L5 文件、共享运行路径及可视化刷新间隔。层文件相对总配置所在目录定位；数据与输出仍相对 `FALHV2_HOME` 指定的运行根目录（默认源码目录）。CLI 的 `--config` 优先于 `FALHV2_CONFIG`，启动脚本也接受 `FALHV2_CONFIG`。五层架构入口和旧离线 CLI 均默认通过 `falhv2.config.load_config` 加载总配置；旧离线任务的 Python 配置仍由其独立入口读取。`falhv2/resources/configs` 指向同一套配置，供安装包读取。
- **L2 与机器人边界**：`L2_robot_adapter.yaml` 保存 IPC 控制与传感流地址、同步和新鲜度阈值；`robots/realman.yaml` 只保存 RealMan 的 ROS2 环境、话题、坐标系、底盘与相机深度单位。L2 用 ZMQ IPC 控制 socket（REQ/ROUTER，msgpack，协议版本 2）及 PUB/SUB 数据流；L3/L4 通过统一适配接口访问。
- **ROS2 时间契约**：RealMan L2 以 RGB 时间戳查询相机与底盘 TF；默认要求 RGB/深度相差不超过 15 ms、里程计相差不超过 100 ms，未来偏差最多 100 ms。`realman` 图像帧龄上限为 500 ms，RPC 默认拒绝超过 2 秒的遥测。`jicheng` 允许 2500 ms 历史图像，实时 TF 单独检查。ZMQ 元数据记录各源时间戳与偏差。RPC 默认拒绝超过 30 秒未收到真实 `/map` 更新的栅格。桥接栅格心跳不会重置源更新时间。这些通用门槛在 `L2_robot_adapter.yaml` 配置，要求 ROS 时间戳与主机 Unix 时钟同步。
- **L3/L4/L5 所属配置**。双库及抓拍策略在 `L3_map_maintainer.yaml`，规划、检索和导航在 `L4_capabilities.yaml`。`L5_agent.yaml` 中 `http.enabled` 控制 HTTP 服务，顶层 `enabled: false` 保留给 Agent。实例建图参数在 `L3_map_maintainer.yaml` 的 `object_map` 段。
- **锚点观察阈值**。在 [L4_capabilities.yaml](configs/L4_capabilities.yaml) 的 `plan-anchors` 下设置光心到物体中心的距离范围（`min_distance_m`、`max_distance_m`）、最低入镜比例（`min_in_frame_fraction`）、最少可见像素（`min_visible_pixels`）和最低观察得分（`min_observation_score`）。运行 `falhv2 plan-anchors` 时使用这五项配置，L2 提供实时相机内参和安装姿态。修改配置后，已有计划保持不变，重新规划时才应用新值。
- **续建库**：实例建图插件把跟踪器状态另存为 `data/maps/object_map/checkpoint.sqlite3`。`object.db` 保存当前无类别 3D 包围盒。
- **双地图并行**：物体处理器向 L4 发布 `object.db`；快照处理器只依据 L2 RGB-D/pose 和已发布的锚点计划抓拍，不读取物体变化事件。机器人位姿匹配锚点时，每个符合条件的新帧都更新该视角的最新快照；数据库保留首次和最新两张。L4 锚点重规划读取当前 3D 包围盒、直接使用 L2 栅格与相机参数并发布新计划。L3 只在锚点计划变更标记变化时重读视角列表，不再定时查询 `snapshot.db`。

---

## 五、运行测试

```bash
# 新架构与验收测试（双地图、L2 Mock ZMQ、CLI、层级边界）
python -B -m unittest discover -s tests -p "test_*.py" -v

```
