# 无类别物体地图接口

`configs/L3_map_maintainer.yaml` 默认加载 `object_map/instance_mapping` 插件。它使用 YOLOE、SAM2、LingBot 和跨帧跟踪生成当前物体框。

## L3 输入与输出

在 `configs/L3_map_maintainer.yaml` 中将 `map_maintainer.object_algorithm_factory` 配成 `module:create_algorithm`。工厂返回实现下列方法的对象：

```python
process_frame(frame: RGBDFrame, grid: GridData | None,
              previous_boxes: Sequence[ObjectBox]) -> ObjectMapUpdate | None
```

- `frame` 来自实时 L2 或专用回放 IPC 的 `rgbd.pose` 流，含 RGB、米制深度、相机内参、地图坐标系位姿、地图 ID、帧号和原始采集时间戳。
- `grid` 是 L2 最近发布的同地图栅格，暂未收到时为 `None`。它只供算法使用，不写入 `object.db`。
- `previous_boxes` 是上次发布的完整物体列表，供算法保持整数 ID。算法负责决定哪些盒子属于当前完整地图。
- 返回 `{"frame_id": int, "timestamp_ns": int, "boxes": [...]}`。每个 `ObjectBox` 为 `{"id": int, "corners_map": [[x, y, z], ...]}`，八个角点均以米为单位，位于 `map` 坐标系。没有类别、状态或外观字段。

插件返回 `None` 时跳过发布，例如收到重复时间戳。对每个有效更新，L3 调用 `ObjectMapStore.replace_boxes(update, map_id=frame.map_id)`，原子替换当前全部盒子。

短时测试可用 `falhv2 map-daemon --max-frames N`。物体地图线程按成功写入的更新数计数，快照线程按有效输入帧数计数。两个线程均达到上限后，插件提交最后一批续建数据，随后 `map-daemon` 退出。省略该参数时，服务持续运行。

## object.db

新 schema 仅有两张表：

| 表 | 字段 | 含义 |
| --- | --- | --- |
| `object_meta` | `session_id`, `map_id`, `revision`, `updated_at_ns` | 当前物体地图的会话和版本 |
| `object_boxes` | `object_id`, `corners_map_json`, `min_x/y/z`, `max_x/y/z`, `frame_id`, `timestamp_ns` | 每个无类别 3D 包围盒的角点、角点派生范围和来源帧 |

`ObjectMapStore.read_boxes()` 返回 `{"map_id": ..., "revision": ..., "boxes": [{"id": ..., "corners_map": ...}]}`。旧 `object.db` schema 不兼容，也不迁移。`object.db` 不存 L2 栅格、相机标定、类别、物体状态、事件或旧跟踪 checkpoint。

## L4 读取边界

每次 `plan_anchors` 从 L2 请求**当前**占据栅格、机器人规格和相机标定，同时从 `object.db` 读取无类别 3D 盒子，将锚点计划写到 `snapshot.db`。不向 `object.db` 复制栅格或标定。`snapshot_map` 独立消费 L2 RGB-D 与位姿，在 `snapshot.db` 管理锚点和抓拍。

## 实例建图插件

实例建图参数位于 `configs/L3_map_maintainer.yaml` 的 `object_map` 段。实例建图的模型路径相对于 FALHv2 的 `models_dir`，可用 `FALHV2_MODELS_DIR` 覆盖。Jetson 运行需要能在 `falhv2` Python 环境中导入与设备 TensorRT 版本匹配的 `tensorrt`。启用辅助 TextRegion 时，需将 `weights.textregion_detail` 指向对应的本地 OpenCLIP 模型目录。

- 默认保存内部 `data/maps/object_map/checkpoint.sqlite3`。正常重启自动从当前库恢复 ID、点云和外观特征；显式重置会清除该库。续建使用原地图坐标系和特征配置。正常停服会提交最后处理完的帧，双地图重置同时清除物体续建库、两个地图数据库和抓拍。
- 跟踪使用经同步校验的实测深度和多帧几何证据确认遮挡、移除和移动。默认 `move_max_gap_s: null` 让关联时间窗按采样间隔调整。两次完整且几何一致的实测观测相隔达到 `confirm_deadline_s` 时可提前确认，其他候选仍按 `confirm_hits` 处理。
- 实例确认有绕重力轴旋转的部件后，对外的八角点框会同时包围主体和活动部件。内部续建库存储该部件的几何和深度参考。新版可读取旧续建库；回退到重构前版本时应恢复升级前的地图存档。
- `textregion_detail.enabled`、`semantic_search.viser_enabled`、`semantic_search.http_enabled` 和 `live.save_snapshot` 默认关闭。Viser 和 HTTP 可以独立启用，HTTP 的 `POST /api/query` 接收 `{"text": "椅子"}`。
- `falhv2 vector-search "蓝色马克杯"` 调用 `map-daemon` 上的 `POST http://127.0.0.1:18761/v1/vector_query`。兼容接口复用实时实例检索，独立于 `/api/query` 开关。将 `semantic_search.vector_api_port` 设为 `null` 可关闭。当前仅查询已有全局 ID 的实例。
- 实例代表图保存在续建库旁的 `evidence/<会话ID>/`，SQLite 记录帧号、拍摄时间和 2D 框。后台每次提交最多编码一张共享 JPEG，首次观测、质量明显提升或确认移动时更新。备份和恢复续建库时要一并处理代表图。清理或重置物体地图时会清理该目录。
- 启用 `live.save_snapshot` 后，正常退出时将 `map.json`、`instances.npz`、`summary.json` 写到 `outputs/object_map/live_*/`。离线文本检索和查看器使用同一导出目录。

```bash
python -m falhv2.map_maintainer.object_map.instance_mapping.cli query <导出目录> "椅子"
python -m falhv2.map_maintainer.object_map.instance_mapping.cli serve <导出目录>
```

### 深度融合与动态更新

- 默认同时开启 `frontend.depth.raw`、`repaired` 和 `fuse_observations`。前端以原始深度投影点云，在局部实测支持下使用修复深度补全表面。修复结果不可用或未通过校验时继续使用实测值。修复深度不能单独证明旧位置已清空。
- `frontend.overlap_observations` 允许 CPU 几何计算与同一帧的 CUDA 语义编码并行。跟踪前等两项完成，保持掩码、特征和观测一一对应。
- `tracking.refresh_surfaces` 与 `complement_views` 控制旧表面修剪和多视角补全。`verify_new_positions` 和 `check_shared_motion` 用于区分搬动、遮挡和视角变化。确认开合时保留主体，在打开时显示可见内部点，关闭后移除内部显示。
- Rerun 的融合模式只复制一份场景点云。修复深度不可用时清空对应面板。全局实例使用与地图发布一致的表面。

### 预热与深度分辨率

启动时，语义编码器与 YOLOE、SAM2、人体分割模型并行加载和预热。只运行已开启的模型。预热用的合成 RGB、提示框和掩码不进入跟踪、存储或可视化。CUDA 上的 ViT-B-16-SigLIP2-256 使用本地 safetensors 直接绑定到 meta 模型，遇到不兼容的参数或接口时回退到 OpenCLIP 标准加载。其他模型继续走标准加载。

`bash falhv2.sh up` 等待预热和建图服务就绪，回放时请在 `Replay ready` 后启动播放器。LingBot 在每种深度分辨率首次出现时按宽高选择 `weights.lingbot_depth` 中的 TensorRT 引擎，并在当前进程内复用。首次处理和切换到新分辨率时会有额外延迟。可在 `.run/map-daemon.log` 中查看 `Warmup complete` 和 `[depth-refine]` 耗时。

### Rerun 显示与跳帧

当前配置的 `object_map.rerun.mode` 为 `connect`。发送线程独占 Rerun 连接，每次提交同一帧的 RGB、深度、分割结果、相机位姿、点云、实例状态和诊断信息。建图线程复制可视化所需的快照后继续处理。发送中的帧保持完整，另外只保留一张待发送快照。发送跟不上时，新快照会整体替换旧快照。已经进入 SDK 的数据仍可能有传输延迟。

在 Frame status 中，`Input frames replaced before mapping` 统计进入建图前被更新输入替换的帧，`Pending Rerun frames replaced` 统计已建图但未发送就被替换的画面。`Snapshot` 和 `Queue wait` 分别是复制快照和等候发送线程的毫秒数，`Rerun enqueue` 包含画面编码和 SDK 提交，不含 Viewer 渲染。

`ack` 回放确认建图处理完成，不能保证远端显示每张画面。需要保留每张处理结果时使用 `save`，要处理每张回放输入时配合 `ack`。`save` 和 `spawn` 沿用同步提交，`off` 关闭可视化。退出时等候 connect 发送线程最多 3 秒，若接收端持续阻塞，末尾画面可能不完整。
