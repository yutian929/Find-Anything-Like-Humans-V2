# 无类别物体地图维护接口

旧的检测、分割、跟踪实现已删除。L3 已实现 `object_map` 与 `snapshot_map` 两个独立的 L2 ZMQ 订阅线程。`configs/L3_map_maintainer.yaml` 中 `map_maintainer.object_algorithm_factory` 默认为 `null`；未配置插件时 `falhv2 map-daemon` 会在删除任何现有地图数据前明确报错。

## 输入

- L2 的 `falhv2.robot_adapter.models.RGBDFrame`：RGB、米制深度、相机内参、地图坐标系下的相机/底盘位姿、时间戳与地图 ID。
- L2 的 `GridData`：地图坐标系下的二维栅格、分辨率、原点和内容哈希。
- `ObjectMapStore.list_instances()`：上次写入的物体 ID、状态和八个 3D 角点，供新会话对照。历史数据只有几何与状态，不含旧算法的外观特征。跨会话匹配前必须确认机器人已在同一地图中正确定位。

## 输出

`object_map/contracts.py` 定义 `ObjectMapUpdate`：`frame_id`、`timestamp_ns` 和完整的 `globals` 列表。每个物体至少包含整数 `id`、`state`（present/uncertain/absent）和地图坐标系下米制的八个 `corners`，可选 `geometry_version`；更新还可提供 `deleted_global_ids`。

在线 `object_map` 线程通过 `ObjectMapStore.publish_instances(update, map_id=...)` 保存完整物体地图。**写入会替换数据库当前物体列表**：新算法须先把仍需保留的历史物体与新观测合并，并为匹配到的物体沿用旧 ID，才可提交。首次观测不能直接提交仅含当前视野的列表，否则旧物体会被删除。L4 每次重规划锚点时从 L2 读取当前栅格，并写入 `object.db` 供该次规划使用；L3 在线线程不写栅格。

`falhv2/robot_adapter/stream.py` 将 L2 的 `rgbd.pose` 和 `slam.grid` 消息解码成上述结构。`object_map` 线程可把最新同地图栅格交给算法插件，但只向 `object.db` 发布完整物体列表。`snapshot_map` 线程独立订阅 `rgbd.pose`，调用 `SnapshotMaintainer.on_frame(frame)`；它只读取 `snapshot.db` 中的锚点计划和 L2 帧中的 pose、RGB-D，不读取物体跟踪结果，也不会因物体变化自动标记快照。位姿匹配锚点时，每个符合条件的新帧都更新该视角的最新快照；不再判定离开或重新到访。L4 发布或清空锚点计划后会更新独立标记文件，L3 检测到标记变化时才重读视角列表。旧向量检索服务随算法移除，新算法需自行提供该端口或另行接入向量服务。

## 接入位置

在 Python 模块中提供 `create_algorithm(cfg)` 工厂，返回实现 `ObjectMapAlgorithm.process_frame(frame, grid, previous_objects) -> ObjectMapUpdate` 的对象，再将 `map_maintainer.object_algorithm_factory` 设为 `你的模块:create_algorithm`。`run_daemon` 先加载插件、检查 L2，再根据 `reset_dual_map_on_start` 决定是否清空双地图，最后启动两个并行线程。算法输出必须是完整物体地图；没有新目标时也要保留仍应存在的历史物体。配置来自 `configs/falhv2.yaml`。不再使用 `perception.yaml` 或跟踪器 checkpoint。
