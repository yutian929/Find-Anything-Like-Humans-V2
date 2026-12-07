# FALHv2 (Find Anything Like Humans V2)

机器人无关的**五层架构双地图目标搜索系统**。核心业务仅依赖 `RobotAdapterBase` 抽象契约，与具体机器人底盘、相机和 ROS2 话题完全解耦；通过常驻维护 `object.db`（3D 物体分布图）与 `snapshot.db`（锚点视觉快照图），实现语义向量初筛与 VLM 视觉后检索。

---

## 一、五层架构

| 层级 | 模块路径 | 核心职责 |
| --- | --- | --- |
| **L5 智能体交互决策层** | `falhv2/agent/` | 预留 `AgentDecisionEngine` 决策接口（`falhv2 cmd`），尚未接入大模型 |
| **L4 业务能力层** | `falhv2/capabilities/` | 锚点规划、Valen 视觉检索、SigLIP2 向量检索、导航控制、OpenAI 工具注册 |
| **L3 双地图维护层** | `falhv2/map_maintainer/` | 常驻维护 `object.db` 与 `snapshot.db`、便携式实例持久化、向量查询服务 |
| **L2 机器人适配层** | `falhv2/robot_adapter/` | `RobotAdapterBase` 抽象基类、ZMQ IPC 控制请求与传感流、`realman` / `mock` 实现 |
| **L1 传感器与机器人平台** | 机器人底层 ROS2 栈 | RGB-D 相机、TF 树、SLAM 定位建图、Nav2 导航（由机器人本体服务提供） |

---

## 二、代码结构与功能树状图

```text
Find-Anything-Like-Humans-V2/
├── robot.sh                         # L2 机器人适配器启停脚本（自动定位 falhv2 环境）
├── falhv2.sh                        # L3/L4 核心服务启停脚本（map-daemon + valen-serve）
├── pyproject.toml                   # Python 包定义（pip install -e . 注册 falhv2 命令）
├── download_models.sh               # 模型权重下载脚本
│
├── configs/                         # 唯一配置源（falhv2/resources/configs 软链指向此处）
│   ├── falhv2.yaml                  # 全局主配置：L2 地址、models_dir、双库路径、服务端口
│   ├── perception.yaml              # L3 感知管线参数（深度精修、检测、分割、追踪、滤波）
│   ├── robots/realman.yaml          # RealMan 专属配置（ROS2 话题、底盘尺寸、实时 CameraInfo 与动态相机 TF）
│   └── requirements-unified-orin.txt # Jetson Orin 统一环境依赖清单
│
├── falhv2/                          # 可安装 Python 包
│   ├── cli.py                       # `falhv2` CLI 统一入口（支持全局 --config 与全部子命令）
│   ├── paths.py                     # 运行根目录、配置路径、models_dir 统一解析
│   │
│   ├── agent/                       # [L5] 智能体交互决策层
│   │   └── base.py                  # AgentDecisionEngine 基类 & StubAgentDecisionEngine
│   │
│   ├── capabilities/                # [L4] 业务能力层
│   │   ├── registry.py              # CapabilityRegistry & OpenAI Tool Schemas
│   │   ├── anchor_planning/         # 2D 安全区 + 3D 物体覆盖的字典序 MILP 锚点规划
│   │   ├── visual_search/           # Valen VLM 二阶段视觉后检索 & 本地 CUDA 推理服务
│   │   ├── vector_search/           # SigLIP2 向量检索客户端（对接 :18761）
│   │   ├── navigation/              # 基于 L2 ZMQ 请求的锚点/坐标导航与位姿查询
│   │   └── workflows.py             # 主动找物体组合工作流
│   │
│   ├── map_maintainer/              # [L3] 双地图维护层
│   │   ├── daemon.py                # `falhv2 map-daemon` 常驻守护进程入口
│   │   ├── object_map/              # 地图 1：无类别 3D 物体分布图
│   │   │   ├── maintainer.py        # 实时感知→追踪→去重→状态更新主循环
│   │   │   ├── store.py             # ObjectMapStore 门面 & 无 pickle 便携式 Checkpoint
│   │   │   ├── perception/          # LingBot-Depth / Cubify / SAM2 / SigLIP2 / YOLO
│   │   │   ├── tracking/            # GlobalInstance / OBB / ReferenceView 多视角关联与状态机
│   │   │   ├── refinement/          # 掩码与 3D 框空间精修
│   │   │   └── vector_server.py     # HTTP 向量检索服务（默认 :18761）
│   │   ├── snapshot_map/            # 地图 2：锚点视觉快照图
│   │   │   ├── maintainer.py        # 到点防模糊抓拍 + 跨地图事件回放标脏 (stale)
│   │   │   └── store.py             # SnapshotMapStore 门面
│   │   ├── storage/world_store.py   # SQLite WAL 双库事务协调器（object.db / snapshot.db）
│   │   └── visualization/           # Rerun / 语义检索可视化
│   │
│   └── robot_adapter/               # [L2] 机器人适配层
│       ├── base.py                  # RobotAdapterBase 抽象基类
│       ├── service.py               # 适配器启动入口（唯一感知机器人型号的模块）
│       ├── ipc_server.py            # ZMQ IPC 控制请求服务端
│       ├── client.py                # 机器人无关的 L2 ZMQ 请求客户端
│       ├── telemetry.py             # ZMQ 轻量元数据订阅（实时位姿/栅格缓存）
│       ├── models.py                # 统一数据结构（GridData / RGBDFrame / CameraIntrinsics）
│       ├── adapters/                # 具体机器人实现
│       │   ├── realman.py           # RealMan 适配器（毫秒级遥测位姿 + ROS2 桥接/导航）
│       │   └── mock.py              # 无硬件 Mock 适配器（用于离线开发与单测）
│       └── ros2/                    # RealMan 专属 ROS2 桥接与 Nav2 封装（L3/L4 不直接导入）
│
├── data/maps/                       # 运行时持久化目录（git 忽略）
│   ├── object.db                    # 2D 栅格、全局物体、变更事件、追踪 Checkpoint 索引
│   ├── object_refs/                 # 版本化无 pickle 物体引用特征与点云 (msgpack+zlib)
│   ├── snapshot.db                  # 锚点计划、视角新鲜度、快照索引与游标
│   └── snapshots/                   # 锚点 RGB-D 快照文件
│
└── tests/                           # 单元测试（tests/ 新架构测试 + tests/legacy/ 兼容回归）
```

---

## 三、Get Started 快速上手

### 1. 环境配置

建议使用独立的 Conda 环境 `falhv2`（Python 3.10）：

```bash
# 1) 创建并激活环境
conda create -n falhv2 python=3.10 -y
conda activate falhv2

# 2) 安装运行依赖（Jetson Orin 平台请按已适配的统一清单安装）
pip install -r configs/requirements-unified-orin.txt

# 3) 以可编辑模式安装 falhv2 包（注册 `falhv2` 全局命令）
pip install -e . --no-deps
```

> **提示**：如果是首次在非 Orin 机器上开发或只跑 `mock` 单测，可直接 `pip install -e .` 安装核心依赖。`robot.sh` 与 `falhv2.sh` 会自动探测 `falhv2` Conda 环境，运行脚本前无需手动激活。

### 2. 准备模型权重

所有模型权重统一放在同一个根目录（默认 `/home/realman/ssd/models_weights`），通过 `configs/falhv2.yaml` 中的 `models_dir` 或环境变量 `FALHV2_MODELS_DIR` 一次性指定：

```text
<models_dir>/
├── huggingface/                         # Valen-Decision-1.5-0.8B 缓存目录
├── cubifyanything/cutr_rgbd.pth         # 3D 框检测权重
├── sam2/sam2.1-hiera-small/             # SAM2 分割权重
├── SigLIP2/ViT-B-16-SigLIP2-256/        # SigLIP2 视觉-文本编码器
├── yolo/yolo26s-seg.pt                  # 人体分割过滤权重
└── lingbot-depth-trt/640x480/lingbot_depth_nt1200_fp16_qkv_opt2.engine
```

如需自定义模型路径：

```bash
export FALHV2_MODELS_DIR=/your/path/to/models_weights
```

### 3. 启动服务

```bash
# Step 1: 启动 L2 机器人适配层（真机用 realman；无真机离线调试用 mock）
bash robot.sh realman
# bash robot.sh mock

# Step 2: 启动与机器人型号无关的 FALHv2 常驻服务（双地图维护 + Valen 服务）
bash falhv2.sh up
```

> **常用启动选项**：
> - `FALHV2_START_VALEN=0 bash falhv2.sh up`：仅启动双地图维护，不启动 Valen 服务（节省显存）。
> - `bash falhv2.sh up --reset-objects`：启动时清空上次持久化的物体实例（默认保留不清空）。
> - `bash falhv2.sh logs` / `bash robot.sh logs`：实时查看服务日志。

### 4. 常用命令

```bash
# 查看双地图统计与各服务健康状态
falhv2 status

# 基于当前 2D 栅格与 3D 物体规划观察锚点
falhv2 plan-anchors

# 查看所有锚点视角及快照新鲜度（fresh / stale / unvisited）
falhv2 list-anchors

# 快速语义向量检索（查询 object.db，毫秒级）
falhv2 vector-search "蓝色马克杯"

# Valen VLM 视觉后检索（查询 snapshot.db 锚点快照，输出 3D 坐标）
falhv2 visual-search "蓝色马克杯"

# 查询当前机器人位姿
falhv2 pose

# 导航到指定锚点（先 --dry-run 校验，去掉 --dry-run 发送真实导航目标）
falhv2 navigate --station 0 --yaw 0 --dry-run

# 手动清空持久化物体地图（加 --all 同时清空锚点与快照库）
falhv2 map-reset
# falhv2 map-reset --all

# L5 自然语言指令入口（接入 LLM 后可用，当前提示未配置）
falhv2 cmd "帮我找蓝色马克杯"
```

### 5. 停止服务

```bash
bash falhv2.sh down
bash robot.sh down
```

---

## 四、配置与双地图持久化

- **两个数据库文件**：运行时由 `ObjectMapStore` 与 `SnapshotMapStore` 分别写入 `object.db`（栅格、物体及变更事件）和 `snapshot.db`（锚点计划、视角状态及快照索引）；RGB/深度文件保存在 `snapshots/`，物体追踪引用保存在 `object_refs/`。
- **单一配置源**：所有配置均在 `configs/` 下维护（`falhv2/resources/configs` 为指向 `configs/` 的软链接，避免漂移）。离开源码目录部署时可用 `FALHV2_HOME` 指定数据与自定义配置目录。
- **L2 只使用 ZMQ**：`configs/falhv2.yaml` 的 `robot_adapter.rpc_endpoint` 指向本机 IPC 控制 socket（REQ/ROUTER，msgpack，协议版本 2）；`configs/robots/realman.yaml` 的 `stream_endpoint` 指向 RGB-D 和栅格的 PUB/SUB socket。启动脚本与 L3/L4 均使用控制 socket 查询健康状态和数据流地址。
- **默认重启不丢物体**：`configs/falhv2.yaml` 中 `map_maintainer.reset_objects_on_start: false`。物体状态变化或每隔 `checkpoint_interval_frames`（默认 30 帧）以及服务优雅退出时，均会以无 `pickle` 的 `msgpack + zlib` 格式落盘至 `data/maps/object_refs/`；重启时自动校验 SLAM 地图与相机标定签名后再恢复。
- **跨地图同步**：`object.db` 中的物体增删/位移事件会写入 `object_events`，`snapshot.db` 维护进程按游标回放事件，自动将受影响的锚点视角标为 `stale`。

### L2 ZMQ 接口与数据对齐

L2 使用两个本机 IPC socket。控制端点 `ipc:///tmp/falhv2_robot_rpc.ipc` 在 `configs/falhv2.yaml` 中设置；传感流端点 `ipc:///tmp/falhv2_robot_stream.ipc` 在 `configs/robots/realman.yaml` 中设置。上层先查询控制端点的 `health`，从响应中取得实际传感流地址。两端点都只接受 `ipc://`，没有 L2 HTTP 端口。

**控制请求（REQ → ROUTER，msgpack）：**每次请求发送一个 msgpack 字典 `{"version": 2, "method": "get_pose", "params": {}}`；响应是 `{"ok": true, "result": {...}}` 或 `{"ok": false, "error": "..."}`。`health` 返回 `protocol_version`、`stream_endpoint`、`grid_ready`、`rgbd_ready`，RealMan 还返回 `bridge_running`；其余方法为 `get_robot_spec`、`get_camera_calibration`、`get_pose`、`get_occupancy_grid`、`navigate_to_pose`。导航参数是 `x`、`y`、`yaw_rad`、`timeout_s`、`settle_s`、`dry_run`，目标坐标默认位于 `map` 帧。

**传感流（PUB → SUB，ZMQ multipart）：**

| Topic | 消息帧 | 内容 |
| --- | --- | --- |
| `rgbd.pose` | `[topic, msgpack(meta), rgb_bytes, depth_bytes]` | `meta.type="rgbd_pose"`，另含版本 2、`frame_id`/`timestamp_ns`、图像尺寸、`color_intr`/`depth_intr`、编码、`depth_scale_m`、`T_map_camera`、`T_map_base`、`T_base_camera`、速度、坐标帧名和同步状态。RGB 为按 `height × width × 3` 排列的 `uint8/rgb8`；深度为按 `height × width` 排列的小端 `uint16/z16`，乘 `depth_scale_m` 得米。 |
| `slam.grid` | `[topic, msgpack(grid)]` | `grid.type="slam_grid"`，另含 `map_id`、`revision`、`width`、`height`、`resolution`、`origin`、`rows`、`content_sha256`、`timestamp_ns`。`rows[0]` 是地图上边（+Y），`.`/`#`/`?` 分别为空闲/占据/未知。栅格更新时发布，并每 2 秒重发最近一份。 |

**对齐规则：**彩色压缩图和深度图按 ROS header 时间戳近似同步，默认最大偏差 `15 ms`。桥接节点用**彩色图时间戳**查询 `map ← camera` 与 `map ← base` 的 TF，最多等 `150 ms`；缺 TF 的帧丢弃。彩色图和深度图必须有一致的相机 frame 与宽高；两路 `CameraInfo` 使用最近收到的值，检查 frame、宽高、内参一致及零畸变，**未按图像时间戳匹配 CameraInfo**。发布前把彩色图解码为 RGB，深度整理为连续小端数组，计算 `T_base_camera = inverse(T_map_base) × T_map_camera`。`frame_id` 和 `timestamp_ns` 均取彩色图时间戳，`sync.depth_timestamp_ns` 保留原深度时间戳。`/odom` 速度使用最新收到的值，**没有按图像时间戳插值**；`slam.grid` 也独立于 RGB-D 发布，并不与每帧图像配对。若 ROS 栅格原点有旋转，发布前会重采样为轴对齐栅格。相机标定请求只接受最近 2 秒的 RGB-D/TF 元数据。

---

## 五、运行测试

```bash
# 新架构与验收测试（双地图、L2 Mock ZMQ、便携 Checkpoint、CLI、层级边界）
python -B -m unittest discover -s tests -p "test_*.py" -v

# 历史核心算法回归测试
python -B -m unittest discover -s tests/legacy -p "test_*.py"

# 前端编辑器与锚点查看器测试
node tests/legacy/test_editor_ui.cjs
node tests/legacy/test_anchor_viewer.cjs
```
