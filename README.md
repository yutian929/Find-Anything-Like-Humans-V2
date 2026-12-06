# FALHv2：五层架构

FALHv2 从机器人传感器和 ROS2 开始，依次由机器人适配层、双地图维护层、业务能力层和智能体决策层组成。业务代码只依赖 `RobotAdapterBase` 的位姿、相机、栅格、RGB-D 和导航契约，不直接依赖 RealMan 的话题或驱动。智能体层目前只定义接口，未接入大模型。

| 层级 | 目录 | 职责 |
| --- | --- | --- |
| L1 传感器与平台 | 机器人厂商 ROS2 栈 | RGB-D、TF、自定位、SLAM、Nav2 |
| L2 机器人适配 | `falhv2/robot_adapter/` | 统一 RPC + 最新帧流；`realman` 与 `mock` 实现 |
| L3 双地图维护 | `falhv2/map_maintainer/` | 常驻无类别物体地图、锚点快照地图、向量端点 |
| L4 业务能力 | `falhv2/capabilities/` | 锚点规划、视觉后检索、向量检索、导航与工具注册 |
| L5 智能体决策 | `falhv2/agent/` | `AgentDecisionEngine` 接口；尚未实现 |

## 部署与使用

在机器人计算机上，先安装 `configs/requirements-unified-orin.txt` 所列的运行依赖，再在仓库根目录执行 `pip install -e . --no-deps`。`--no-deps` 只用于依赖已按清单安装完的 Orin 环境。启动脚本需在已激活 `falhv2` 环境的 shell 中执行。

wheel 内带默认 YAML 配置；离开源码目录运行时，可用 `FALHV2_HOME` 指定可写的数据与自定义 `configs/` 目录，默认写到 `~/.local/share/falhv2`。RealMan 上的模型与 CUDA 依赖仍需按 Orin 清单准备。

```bash
# RealMan 的驱动、SLAM、相机、Nav2 由其 ROS2 平台服务启动并发布话题。
bash robot.sh realman
bash falhv2.sh up

falhv2 status
falhv2 plan-anchors
falhv2 list-anchors
falhv2 visual-search '蓝色马克杯'
falhv2 vector-search '蓝色马克杯'

bash falhv2.sh down
bash robot.sh down
```

导航前从 `falhv2 list-anchors` 输出中取 `station_index` 和 `yaw_index`，再执行 `falhv2 navigate --station <编号> --yaw <编号> --dry-run`；去掉 `--dry-run` 才会向 Nav2 发送真实目标。

`robot.sh` 启动 L2 适配进程并等待栅格和 RGB-D 就绪；RealMan 底层 ROS2 服务在部署环境中单独启动。`falhv2.sh up` 不接受机器人型号，只从 `configs/falhv2.yaml` 连接 L2，启动常驻地图维护、向量查询和 Valen 服务。缺少对象时规划结果可为 `empty_targets`；锚点未到访拍摄前，视觉后检索会返回无快照。`falhv2 cmd` 会明确提示智能体尚未配置。

`bash robot.sh mock` 提供无实机接口与流测试。`bash falhv2.sh status`、`bash falhv2.sh logs`、`bash falhv2.sh down` 用于服务管理。`falhv2 map-daemon --max-frames 1` 可执行一次有限帧验证；`--reset-objects` 仅在明确放弃原物体地图时使用。

## 配置与持久化

- `configs/robots/realman.yaml` 只配置 RealMan 话题、标定和平台参数。
- `configs/falhv2.yaml` 配置机器人中立的接口地址、双地图、算法与服务参数。
- `configs/perception.yaml` 保存感知模型和推理参数；L3 通过机器人适配接口取得传感与地图数据。
- `data/maps/object.db` 保存栅格、全局物体和变更事件；`data/maps/object_refs/` 保存版本化的物体引用特征与点云。
- `data/maps/snapshot.db` 保存锚点、视角、新鲜度与快照索引；`data/maps/snapshots/` 保存 RGB-D 快照文件。

两个 SQLite 库均使用 WAL。物体变化先写入 `object.db` 事件表，快照维护进程按游标回放事件，重启后能补标过期视角。恢复对象引用前会核对 SLAM 地图和相机标定；导航到锚点前会核对当前地图与规划来源。

## 验证

```bash
python -B -m unittest discover -s tests/legacy
python -B -m unittest discover -s tests
node tests/legacy/test_editor_ui.cjs
node tests/legacy/test_anchor_viewer.cjs
```

兼容旧的统一库读取接口与部分旧命令，但新部署应使用上述两个独立数据库和新入口。
