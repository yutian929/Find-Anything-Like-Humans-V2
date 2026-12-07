# FALHv2 包结构

仓库根目录 [README](../../README.md) 给出五层结构、启动方式和持久化说明。

- `robot_adapter/`：`RobotAdapterBase`、RealMan/Mock 实现、ROS2 到统一 RPC/ZMQ 的桥接。
- `map_maintainer/object_map/`：无类别物体算法接入接口与 object.db 持久化；`snapshot_map/`：锚点视角和快照维护。
- `capabilities/`：规划、视觉检索、向量检索、导航和 `CapabilityRegistry`。
- `agent/`：决策引擎接口占位；目前没有大模型执行器。
- `robot_adapter/models.py`：跨层使用的机器人中立数据类型。
- `map_maintainer/storage/`：双地图数据库实现；`resources/`：安装包内置配置和离线演示数据。

旧的离线规划入口放在 `capabilities/legacy_cli.py`，旧测试集中在仓库根目录 `tests/legacy/`。运行 `falhv2 --help` 查看正式入口；在仓库根目录运行 `tests/` 与 `tests/legacy/` 两组测试。
