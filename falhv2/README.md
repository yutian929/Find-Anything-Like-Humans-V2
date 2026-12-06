# FALHv2 包结构

仓库根目录 [README](../README.md) 给出五层结构、启动方式和持久化说明。

- `robot_adapter/`：`RobotAdapterBase`、RealMan/Mock 实现、ROS2 到统一 RPC/ZMQ 的桥接。
- `map_maintainer/object/`：无类别物体检测、跟踪与持久化；`snapshot_map/`：锚点视角和快照维护。
- `capabilities/`：规划、视觉检索、向量检索、导航和 `CapabilityRegistry`。
- `agent/`：决策引擎接口占位；目前没有大模型执行器。
- `contracts/`：跨层数据契约与兼容导入；数据库实现位于 `map_maintainer/storage/`。

运行 `falhv2 --help` 查看入口；在仓库根目录运行两组 `unittest discover` 验证兼容性和新契约。
