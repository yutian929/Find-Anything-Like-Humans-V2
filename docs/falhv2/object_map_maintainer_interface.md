# 无类别物体地图维护接口

旧的检测、分割、跟踪实现已删除。当前 `falhv2 map-daemon` 会明确报 `NotImplementedError`；新算法接入前不会运行 L3 物体维护服务。已有 `object.db` 不会因这次代码清理而被删除。

## 输入

- L2 的 `falhv2.robot_adapter.models.RGBDFrame`：RGB、米制深度、相机内参、地图坐标系下的相机/底盘位姿、时间戳与地图 ID。
- L2 的 `GridData`：地图坐标系下的二维栅格、分辨率、原点和内容哈希。
- `ObjectMapStore.list_instances()`：上次写入的物体 ID、状态和八个 3D 角点，供新会话对照。历史数据只有几何与状态，不含旧算法的外观特征。跨会话匹配前必须确认机器人已在同一地图中正确定位。

## 输出

`object_map/contracts.py` 定义 `ObjectMapUpdate`：`frame_id`、`timestamp_ns` 和完整的 `globals` 列表。每个物体至少包含整数 `id`、`state`（present/uncertain/absent）和地图坐标系下米制的八个 `corners`，可选 `geometry_version`；更新还可提供 `deleted_global_ids`。

通过 `ObjectMapStore.upsert_grid(grid)` 保存栅格；通过 `ObjectMapStore.publish_instances(update, map_id=..., camera_config=...)` 或 `MapWriter.submit_instances(...)` 保存完整物体地图。**写入会替换数据库当前物体列表**：新算法须先把仍需保留的历史物体与新观测合并，并为匹配到的物体沿用旧 ID，才可提交。首次观测不能直接提交仅含当前视野的列表，否则旧物体会被删除。

快照地图仍使用 `SnapshotMaintainer.on_frame_and_tracking(raw_frame, depth_m, update)`；其中 `raw_frame` 是带 `meta`（含底盘位姿、运动速度及相机内参）的接收帧，不能直接传 `RGBDFrame`，接入者须从 L2 数据构造这一输入。写入器通过 `MapWriter` 将物体变化与快照事件分别送到 `object.db`、`snapshot.db`。上层规划与视觉检索从这两个数据库读取，不依赖旧检测算法。旧向量检索服务随算法移除，新算法需要自行接入该端口或提供新的向量服务。

## 接入位置

在 `falhv2/map_maintainer/object_map/maintainer.py` 实现 `run_daemon(cfg)`，由 `falhv2/map_maintainer/daemon.py` 的 `map-daemon` 命令调用。配置来自 `configs/falhv2.yaml`。不再使用 `perception.yaml` 或跟踪器 checkpoint。
