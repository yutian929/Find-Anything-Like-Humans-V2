# Find-Anything-Like-Humans-V2 (Unified v2)

面向 RealMan L2 机器人的**快慢双系统 + 统一 SQLite 双地图 + 找物 Agent 工具层**实现：
- **底层 ROS2 桥接（`falhv2/ros2_bridge`）**：对接 `/head_cam`（RGB-D）与 `/rm_app/rm_slam_nav`（TF 位姿、`/map` 2D 栅格、`/odom` 速度、Nav2 `/navigate_to_pose`）。
- **统一 SQLite 世界库（`falhv2/contracts/world_db.py`）**：基于 WAL 并发事务，在同一 `data/world/world.sqlite3` 中统一存储：
  1. `grid_map`（2D 占据栅格底座）
  2. `global_instances`（地图 1：无类别 3D 物体分布地图）
  3. `anchor_views` + `snapshots`（地图 2：锚点快照地图，含 `unvisited / fresh / stale` 状态与 `first / last` 图像深度索引）
- **快系统常驻进程（`falhv2/fast_system` | `conda: falhv2`）**：实时运行 LingBot TRT 深度精修、Cubify、SAM2、YOLO、SigLIP2 与 `InstanceManager`；同时通过 `SnapshotMaintainer` 完成**到位稳态自动采图**与**实例变动联动标 `stale`**，并在 `127.0.0.1:8082` 独立提供 `vector_query` 接口。
- **慢系统服务（`falhv2/slow_system` | `conda: falhv2`）**：包含基于字典序 MILP 的 `AnchorPlanner` 与基于 `Valen-Decision-1.5-0.8B` 原生 CUDA 的两阶段快照后检索服务。
- **Agent 标准工具层与 CLI（`falhv2/agent` & `falhv2/main.py`）**：将 `valen_search`、`vector_query`、`plan_anchors`、`list_anchors`、`navigate_to`、`get_world_status` 封装为可直接 CLI 调用、也可无缝挂载给大模型 Function Calling 的标准 JSON 工具。

---

## 快速使用（CLI）

### 1. 启动后台常驻服务（两个独立终端）

**终端 A — 快系统（3D 实例建图 + 快照自动维护 + 向量检索接口）：**
```bash
conda activate falhv2
cd /home/realman/ssd/Find-Anything-Like-Humans-V2
python -m falhv2 fast-daemon
```

**终端 B — Valen-0.8B 原生 CUDA 推理服务（可选常驻，免重复加载模型）：**
```bash
conda activate falhv2
cd /home/realman/ssd/Find-Anything-Like-Humans-V2
python -m falhv2 valen-serve
```

### 2. 直接通过 CLI 调用各项工具能力（在 `conda activate falhv2` 下）

```bash
# 查看统一世界数据库状态与服务在线情况
python -m falhv2 status

# （若未开快系统）单独从 ROS2 同步一次 /map 栅格与相机标定到 world.sqlite3
python -m falhv2 sync-ros-map

# 基于当前 world.sqlite3 中的栅格与 3D 物体规划最优观测锚点
python -m falhv2 plan-anchors

# 查看锚点列表及新鲜度状态 (unvisited / fresh / stale)
python -m falhv2 list-anchors

# 【主力检索】调用 Valen 在锚点快照地图中两阶段检索目标并解算 3D 坐标
python -m falhv2 valen-search --query "蓝色马克杯"

# 【独立向量检索】调用快系统 SigLIP2 接口检索实时 3D 实例
python -m falhv2 vector-query --query "蓝色马克杯"

# 读取机器人当前位姿 / 导航前往指定锚点（支持 --dry-run 安全预检）
python -m falhv2 pose
python -m falhv2 navigate --station 0 --yaw 0 --dry-run

# 确定性闭环找物（先查已有快照 -> 缺锚点自动规划 -> 可选自动巡检补拍）
python -m falhv2 active-find --query "蓝色马克杯"

# 导出供后续接入大模型使用的 OpenAI Function Calling Tool Schemas
python -m falhv2 tool-schemas
python -m falhv2 tool-call get_world_status
```

### 3. 运行回归测试

```bash
conda activate falhv2
python -B -m unittest discover -s falhv2/tests
```
