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

## HTTP 接口

`POST /v1/patrol-anchors` 和命令行共用 L4 巡检逻辑。它读取当前会话已发布的锚点，不会创建或替换计划。默认只预览。**明确传入布尔值 `"dry_run":false` 会允许机器人移动。**

与[检索服务](search_api.md#启动与接入)共用端口和鉴权。默认在机器人本机访问。开发电脑可先运行 `ssh -N -L 18767:127.0.0.1:18767 jicheng`，在另一终端调用。若已设置 `FALHV2_API_TOKEN`，下面的 POST 和 GET 都要加 `-H "Authorization: Bearer $FALHV2_API_TOKEN"`。

先预览全量路线。核对 `plan_revision`、`route`、`planned_views` 和 `estimated_distance_m`。执行时会重新读取计划和当前位姿。

```bash
url=http://127.0.0.1:18767/v1/patrol-anchors
curl -sS "$url" -H 'Content-Type: application/json' \
  -d '{"mode":"all","dry_run":true,"return_home":true}'
```

| JSON 字段 | 含义 |
| --- | --- |
| `mode` | 必填。`"all"` 重拍全部视角，`"pending"` 只拍未访问或过期的视角 |
| `dry_run` | 布尔值，默认 `true`。预览不会向 Nav2 发目标 |
| `return_home` | 布尔值，默认 `false`。设为 `true` 时全部成功后回到出发位置和朝向 |
| `timeout_s` | 单次导航尝试的超时秒数，大于 0 且不超过 3600。省略时读 L4 配置，当前为 90 秒 |
| `retry_aborted` | 布尔值，默认 `true`。仅对明确返回 `aborted` 的目标重试一次 |

**实际执行示例**。确认现场适合移动再运行。只需补拍时将 `all` 改成 `pending`。

```bash
curl -sS "$url" -H 'Content-Type: application/json' \
  -d '{"mode":"all","dry_run":false,"return_home":true}'
```

POST 会等到整次巡检结束才返回 JSON。客户端的读取超时需覆盖整个行程。**断开 HTTP 连接不会取消巡检，请勿自动重发执行请求。** 同一个运行目录下，HTTP 和 CLI 同时只能执行一次锚点巡检。该限制不覆盖独立的导航命令。

运行期间或断线后，可在另一终端查询进度。

```bash
curl -sS http://127.0.0.1:18767/v1/patrol-anchors
```

GET 只读。它返回当前 HTTP 服务进程最近一次非预览巡检的状态，预览不覆盖记录。服务刚启动时为 `idle`，执行中为 `running`。开始导航后可看 `refreshed`、`planned_views`、`station_index`、`yaw_index` 和 `attempt`。返航时 `returning_home` 为 `true`。结束后可按 `started_at` 核对同一次执行的完整结果。GET 不跟踪 CLI，服务重启后记录清空，巡检不写入检索历史。

POST 的 `success` 和命令行退出码一致。GET 查到已结束的巡检时也返回这一字段。查询本身成功时 GET 返回 HTTP 200，判断巡检结果要看响应内容。

| POST 状态码 | 结果 |
| --- | --- |
| 200 | `success=true`。预览成功为 `dry_run`，巡检完成为 `completed`，无需补拍为 `nothing_pending` |
| 400、401、413、415 | 参数错误、鉴权失败、正文超过 16 KiB 或缺少 JSON 内容类型。未知字段、重复字段和字符串形式的布尔值均会被拒绝 |
| 409 | 无锚点、回放会话、计划变化、地图或位姿不符合要求。先查看 `error` |
| 429 | 已有巡检在执行，新请求未排队 |
| 502、503、500 | 导航、抓拍、返航失败，依赖不可用或内部错误。查看 `status`、`error`、`refreshed`、`visits`、`failed_view` 和 `return_status` |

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
