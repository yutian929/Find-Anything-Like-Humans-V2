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

## 路线与抓拍

- 站间代价使用膨胀障碍物后的栅格最短路。对于最多 12 个可达站位，用动态规划最小化栅格路程，更多站位采用最近邻。每站连续采集各个方向，按进出方向安排旋转顺序。Nav2 负责实际行驶，实际路程可能变化。
- 标准错误输出进度，标准输出返回 JSON。检查 `route`、`estimated_distance_m`、`unreachable`、`refreshed` 和 `visits`。每个目标必须导航成功，且快照状态变为 fresh、抓拍时间戳更新，才计入完成数。
- 不可达视角不会下发。可达部分执行后，若还有不可达项则报告 `partial`。全部不可达时返回 `unreachable`。成功、可执行预览和无待补拍项目返回退出码 0，部分完成和失败返回非零。
- 地图或计划发生变化、导航失败、未确认抓拍时停止派发，失败时不自动返航。检查当前会话与地图后用 `--pending` 补拍。这个选项按当前快照状态筛选，之前已是 fresh 的视角若需重拍，请使用 `--all`。
- Ctrl+C 会阻止派发后续目标，已经由 Nav2 接受的目标可能仍在执行。
