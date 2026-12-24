# FALHv2 包结构

仓库根目录 [README](../../README.md) 给出五层结构、启动方式和持久化说明。

- `robot_adapter/`：`RobotAdapterBase`、RealMan/Mock 实现、ROS2 到统一 RPC/ZMQ 的桥接。
- `map_maintainer/object_map/`：无类别物体算法接入接口与 object.db 持久化；`snapshot_map/`：锚点视角和快照维护。
- `capabilities/` 支持规划、快照检索、即时检索、向量检索、导航和 `CapabilityRegistry`。
- `interfaces/search_api.py` 和 `interfaces/patrol_api.py` 提供 [L5 HTTP 检索](search_api.md)和[锚点巡检](patrol_anchors.md#http-接口)，直接调用 L4。
- `agent/`：决策引擎接口占位；目前没有大模型执行器。
- `robot_adapter/models.py`：跨层使用的机器人中立数据类型。
- `map_maintainer/storage/`：双地图数据库实现；`resources/`：安装包内置配置和离线演示数据。

当前入口为 `falhv2`，物体地图由无类别 3D 包围盒接口定义。运行 `falhv2 --help` 查看命令；在仓库根目录运行 `tests/` 测试。
