# L5 找物决策引擎 V1

`falhv2.agent.SearchAgentV1` 通过 `AgentDecisionEngine.run` 接收自然语言和 L4 能力对象。可另传原始参考图和逐步记录回调。调用方负责取得任务、提供环境、结束回合和评测。引擎只消费当前请求与已完成的工具结果。

## 启用与检查

[统一配置](../../configs/L5_agent.yaml) 中 `enabled` 控制 Agent 总开关，`agent.engine` 默认 `active_search`，V1 的取值为 `search_agent_v1`。可通过 `--engine` 临时覆盖。HTTP 检索与巡检服务继续按原接口直接调用 L4。

本地模型需要与 GPU 匹配的 PyTorch、支持 Qwen3-VL 的 Transformers，以及离线权重。验证环境使用 PyTorch 2.6.0+cu124 和 Transformers 5.5.0。使用 `agent.v1.local.model` 的绝对路径，或把相对路径放在 `FALHV2_MODELS_DIR` 指向的目录中。设置 `local.device` 和 `dtype` 匹配硬件。启动本地 Valen，准备一对属于同一张地图的物体库与快照库。首次执行 V1 才加载 Qwen。

```bash
python -m falhv2 cmd --engine search_agent_v1 --no-move "帮我找冰箱"
```

`--no-move`、`--dry-run`、回放会话及 `agent.allow_navigation: false` 都只查快照，返回候选和 `no_live`。不调用实时取帧、导航、靠近或转向。允许移动时，接通实际部署的 L2、L3 后，去掉 `--no-move` 即可执行。V1 直接访问候选锚点，不插入沿途巡检。每次实际移动后都用新帧重新检查。

## 在应用中调用

```python
from falhv2.agent import build_agent_engine
from falhv2.capabilities.registry import CapabilityRegistry
from falhv2.config import load_config

cfg = load_config()
cfg.l5["agent"]["engine"] = "search_agent_v1"
engine = build_agent_engine(cfg.l5)
tools = CapabilityRegistry(cfg.path)  # 使用同一份配置
steps = []
result = engine.run("帮我找冰箱", tools, on_step=steps.append, allow_navigation=False)
print(result["status"], result["candidates"])
```

有参考图时传入 `reference_image=PIL.Image.open(...).convert("RGB")`。同一个引擎可顺序复用模型，每次请求单独建立候选、访问记录、证据和预算。回调收到步骤副本。坐标、候选、工具参数、简短依据和核验结果可以记录，模型密钥和整帧图像不进入步骤。

## 运行逻辑

1. [规划器](../../falhv2/agent/planner.py) 从文字或原始图片生成英文类别、外观和空间约束。模型选择的 ID 必须在本轮动作表中。
2. [控制器](../../falhv2/agent/search_agent.py) 先执行 `valen_search`。长描述检索无命中时可放宽到类别，原始约束保留到现场核对。参照物搜索通过 `only_views` 限定在已召回的视角。
3. [候选记忆](../../falhv2/agent/memory.py) 保留原生顺序与各张图。水平距离和高度差都足够小时才合并为同一物体假设。缺三维位置时保留独立候选。旧视角贴边或像素不足且没有新参照物时可跳过。
4. 原地或到站后调用 `instant_search`。L4 的 [靠近规划](../../falhv2/capabilities/navigation/approach.py) 使用当前位姿和测得的三维位置，依次尝试可达停靠点。有精确路径接口时调用 `can_reach(x, y)`，否则在按机器人尺寸膨胀的可通行栅格上检查连通性。无可达点则放弃靠近，保留当前帧。实际导航统一经过 `navigate_to`。
5. [核验器](../../falhv2/agent/verifier.py) 直接使用命中时 L4 返回的 RGB 原图。单个快照候选直接使用初判分，多候选才有框复核。实时检索使用单帧判定分。无法确定观察者方向或缺少同一视角下的参照物定位时，相关空间关系保留为未知。

## 参数和结果

| 配置项 | 作用 |
| --- | --- |
| `agent.v1.provider` | 默认 `local`。可选 `deepseek` 只处理文字决策，图像解析和现场核对继续使用本地模型。 |
| `limits.max_actions`、`max_visits`、`max_local_moves` | 每项工具总量、访问视角数、局部调向次数。后两项也可通过 `--max-visits` 和 `--max-steps` 覆盖。 |
| `min_return_calls` | 为移动和现场确认预留次数。有外观、空间或图像条件时另留一次。 |
| `max_candidates`、`max_context_checks`、`max_snapshot_checks` | 传给规划器的候选上限、参照物查询数和每次查询视角数。 |
| `same_instance_xy_m`、`same_instance_z_m` | 允许合并为同一物体假设的水平距离与高度差，单位为米。 |
| `border_px`、`min_detail_ratio` | 贴边像素阈值与复看所需的最小相对像素面积。 |
| `stop_distance_m`、`approach_tolerance_m` | 目标停靠距离和允许误差。另可设置靠近增量与最小移动距离。 |
| `allow_partial_stop` | 仅剩唯一现场候选且部分条件未知时允许停止，状态为 `partial`。 |

`confirmed` 表示实时类别命中且所列条件均获支持。仅有类别时证据为 `category_confirmed`。仅有历史命中会返回 `recalled_from_memory`。预算耗尽、现场证据缺失或候选耗尽时分别返回 `budget`、`observation_unavailable` 或 `unresolved`。任务评测独立处理，不能据此认定真实实例身份。

可选远程模式会发送目标文字与精简的决策状态，包含候选位置和工具结果。使用环境变量 `DEEPSEEK_API_KEY` 或运行 `python -m falhv2.agent.model_client` 交互配置私有密钥文件。文件位置由 `FALHV2_V1_KEY_FILE` 或 `agent.v1.deepseek.key_file` 指定。配置中只存变量名和路径。远程模式仍需本地视觉模型。

单元测试可执行 `python -m unittest discover -s tests -p test_search_agent_v1.py -v`，无需启动仿真、GPU 或模型服务。
