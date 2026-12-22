# 巡检锚点与更新快照

先在同一个地图会话启动 L2、L3 和 Nav2。使用命名地图时，在仓库根目录执行 `export FALHV2_SESSION="$PWD/.run/map-session.json"`。普通默认会话不需要设置此变量。

清空地图后，先让 L3 采集物体，确认 `falhv2 status` 中有栅格且物体数大于零，再运行 `falhv2 plan-anchors`。巡检每次读取当前快照库的计划，空计划不会驱动底盘。

```bash
# 预览从当前位姿出发的访问顺序，不向 Nav2 发目标
falhv2 patrol-anchors --all --dry-run

# 实际执行，全量重拍，包括 fresh
falhv2 patrol-anchors --all

# 实际执行，只补拍 unvisited 和 stale，--resume 是 --pending 的别名
falhv2 patrol-anchors --pending

# 若要回到本次出发的位置和朝向，执行时追加 --return-home
falhv2 patrol-anchors --all --return-home
```

以上实机命令按需选择一条。预览需要实时位姿和对应的栅格，检查地图标识、栅格版本和锚点计划是否一致。预览不验证 Nav2 服务器是否就绪，也不验证起点或目标能否通行。真实执行还检查该地图的写入服务。每次导航尝试的超时可用 `--timeout-s 90` 调整。

## 导航重试

默认情况下，只有导航明确返回 `aborted` 时，巡检才等待 1 秒，重新核对地图、锚点计划和写入服务，然后重发同一目标一次。每个视角和可选的返航目标各有一次重试机会。单次巡检可加 `--no-retry` 关闭重试。独立的 `falhv2 navigate` 命令保持原有行为。

超时、取消、拒绝、通信异常或抓拍未确认时均不重试。重试前检查失败或按下 Ctrl+C 也会停止派发。重试仍失败时，巡检停止，不再派发其他视角或发起返航。

`visits[].attempts` 按顺序记录该视角各次导航的返回状态和底层提供的误差等信息。`nav_status` 取最后一次结果。例如，第一次返回 `aborted`，第二次返回 `succeeded` 且抓拍已确认，`refreshed` 只增加 1。返航记录见 `return_attempts` 和 `return_status`。

## 路线与抓拍

- FALHv2 只安排站位和朝向顺序，按真实起点与各站坐标之间的直线距离估算行程。最多 12 个站位用动态规划，更多站位采用最近邻。每站按进出方向安排旋转顺序。指定 `--return-home` 时，最后一个目标为原始出发位置和朝向。
- RealMan 的 Nav2 在执行每个导航目标时判断可达性、规划路径并避障。巡检不再根据本地膨胀栅格拒绝起点或跳过站位。即使预览成功，实际导航也可能失败。
- 标准错误输出进度，标准输出返回 JSON。`route` 和 `planned_views` 表示调度顺序和计划视角数。`distance_metric=euclidean` 表示 `leg_m`、`return_leg_m` 和 `estimated_distance_m` 按直线距离估算，不含绕行。`reachability_check=on_navigation` 表示执行时由底层判断。为兼容旧调用，`reachable_views` 沿用计划视角数，`unreachable` 为空列表，不能用这两个字段判断导航能否成功。
- 实际结果看 `visits` 和 `refreshed`。每个目标必须导航成功，且快照状态变为 fresh、抓拍时间戳更新，才计入完成数。底层拒绝或未能完成目标时，返回 `navigation_failed`，可查看 `failed_view.nav_status` 和 `failed_view.details`。完成、预览成功和无待补拍项目返回退出码 0，失败返回非零。
- 检查当前会话与地图后可用 `--pending` 补拍。这个选项按当前快照状态筛选，之前已是 fresh 的视角若需重拍，请使用 `--all`。
- Ctrl+C 会阻止派发后续目标，已经由 Nav2 接受的目标可能仍在执行。
