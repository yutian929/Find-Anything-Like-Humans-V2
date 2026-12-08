# 无类别物体地图接口

`object_map` 的识别与跟踪算法尚未实现。当前只确定 L3 插件、`object.db` 和 L4 的接口；`map-daemon` 默认因 `object_algorithm_factory: null` 而停止。

## L3 输入与输出

在 `configs/L3_map_maintainer.yaml` 中将 `map_maintainer.object_algorithm_factory` 配成 `module:create_algorithm`。工厂返回实现下列方法的对象：

```python
process_frame(frame: RGBDFrame, grid: GridData | None,
              previous_boxes: Sequence[ObjectBox]) -> ObjectMapUpdate
```

- `frame` 来自 L2 的 `rgbd.pose` 流，含 RGB、米制深度、相机内参、地图坐标系位姿、地图 ID、帧号和时间戳。
- `grid` 是 L2 最近发布的同地图栅格，暂未收到时为 `None`。它只供算法使用，不写入 `object.db`。
- `previous_boxes` 是上次发布的完整物体列表，供算法保持整数 ID。算法负责决定哪些盒子属于当前完整地图。
- 返回 `{"frame_id": int, "timestamp_ns": int, "boxes": [...]}`。每个 `ObjectBox` 为 `{"id": int, "corners_map": [[x, y, z], ...]}`，八个角点均以米为单位，位于 `map` 坐标系。没有类别、状态或外观字段。

L3 对每帧调用 `ObjectMapStore.replace_boxes(update, map_id=frame.map_id)`，原子替换当前全部盒子。

## object.db

新 schema 仅有两张表：

| 表 | 字段 | 含义 |
| --- | --- | --- |
| `object_meta` | `session_id`, `map_id`, `revision`, `updated_at_ns` | 当前物体地图的会话和版本 |
| `object_boxes` | `object_id`, `corners_map_json`, `min_x/y/z`, `max_x/y/z`, `frame_id`, `timestamp_ns` | 每个无类别 3D 包围盒的角点、角点派生范围和来源帧 |

`ObjectMapStore.read_boxes()` 返回 `{"map_id": ..., "revision": ..., "boxes": [{"id": ..., "corners_map": ...}]}`。旧 `object.db` schema 不兼容，也不迁移。`object.db` 不存 L2 栅格、相机标定、类别、物体状态、事件或旧跟踪 checkpoint。

## L4 读取边界

每次 `plan_anchors` 从 L2 请求**当前**占据栅格、机器人规格和相机标定，同时从 `object.db` 读取无类别 3D 盒子，将锚点计划写到 `snapshot.db`。不向 `object.db` 复制栅格或标定。`snapshot_map` 独立消费 L2 RGB-D 与位姿，在 `snapshot.db` 管理锚点和抓拍。
