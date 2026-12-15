# 巡检锚点与更新快照

先在同一个地图会话启动 L2、L3 和 Nav2。使用命名地图时，在仓库根目录执行 `export FALHV2_SESSION="$PWD/.run/map-session.json"`。普通默认会话不需要设置此变量。

清空地图后，先让 L3 采集物体，确认 `falhv2 status` 中有栅格且物体数大于零，再运行 `falhv2 plan-anchors`。巡检每次读取当前快照库的计划，空计划不会驱动底盘。

```bash
# 预览当前位姿出发的路线，不向 Nav2 发目标
falhv2 patrol-anchors --all --dry-run

# 实际执行，全量重拍，包括 fresh
falhv2 patrol-anchors --all

# 实际执行，只补拍 unvisited 和 stale，--resume 是 --pending 的别名
falhv2 patrol-anchors --pending

# 若要回到本次出发的位置和朝向，执行时追加 --return-home
falhv2 patrol-anchors --all --return-home
```

以上实机命令按需选择一条。预览需要实时位姿和对应的栅格，不验证 Nav2 服务器是否就绪。真实执行还检查该地图的写入服务。单个目标的超时可用 `--timeout-s 90` 调整。

RealMan L2 的单点导航随目标指定项目自带的 `realman_navigate_to_pose.xml`。其中 `FollowPath` 选择普通导航的 `general_goal_checker`。安装两个到达判定器的控制器会拒绝未指定判定器的请求。若首站立即返回 `aborted`，可在机器人上的 `/tmp/ros/nav2.log` 检查 `current_goal_checker` 报错。行为树文件须能被同机的 Nav2 进程读取。

## 路线与抓拍

- 站间代价使用膨胀障碍物后的栅格最短路。对于最多 12 个可达站位，用动态规划最小化栅格路程，更多站位采用最近邻。每站连续采集各个方向，按进出方向安排旋转顺序。Nav2 负责实际行驶，实际路程可能变化。
- 标准错误输出进度，标准输出返回 JSON。检查 `route`、`estimated_distance_m`、`unreachable`、`refreshed` 和 `visits`。每个目标必须导航成功，且快照状态变为 fresh、抓拍时间戳更新，才计入完成数。
- 栅格与规划时一致时，初始路线跳过不可达视角。可达部分执行后，若还有不可达项则报告 `partial`。全部不可达时返回 `unreachable`。成功、可执行预览和无待补拍项目返回退出码 0，部分完成和失败返回非零。
- 启动或续拍时若栅格内容已更新，使用实时栅格校验本次请求的全部站点。每次派发前再检查栅格，内容再次变化时，从当前位姿检查剩余站点是否仍有安全路径。指定 `--return-home` 时也检查回到本次出发点的路径。全部可达就按原顺序继续，不重复已完成的视角。若有路径断开则返回 `unreachable`，不再派发目标。
- `grid_revalidations` 记录复核时的栅格版本、剩余视角数、不可达站点和返航路径是否中断。`route` 和 `estimated_distance_m` 保留本次启动时的计划。复核结果只在本次巡检中有效，不改写锚点计划或规划时的栅格摘要。
- 地图标识、栅格尺寸、分辨率、原点或锚点计划变化时停止。旧计划通过记录的站点栅格坐标与世界坐标核对地图几何，无法核对时需要重新运行 `falhv2 plan-anchors`。导航失败、未确认抓拍时也停止派发，失败时不自动返航。检查当前会话与地图后用 `--pending` 补拍。这个选项按当前快照状态筛选，之前已是 fresh 的视角若需重拍，请使用 `--all`。
- Ctrl+C 会阻止派发后续目标，已经由 Nav2 接受的目标可能仍在执行。
