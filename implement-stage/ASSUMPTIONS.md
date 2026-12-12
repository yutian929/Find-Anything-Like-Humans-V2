# 设计约定

<!-- ASK mode: never -->

| ID | 需定事项 | 选择 | Class | Source |
|---|---|---|---|---|
| A01 | 开发隔离 | 独立 Git 副本、单独分支，不切换或修改 main，不向第三方推送 | interface | user |
| A02 | 工作空间 | `python -m falhv2.valen_scene`，提供 bash 快捷入口，默认 outputs/valen-scene。NDJSON/JSON、图片及模型在 Git 外 | interface | default |
| A03 | 采集和拆分 | 使用现有 record.sh 和 prepare_mcap.py 或图片、对齐 NPZ。显式指定录制名、房间/物品组和 train、val、test。相同组与相同像素不能跨集。帧内冗余过滤可关 | semantic | default |
| A04 | 监督含义 | 整图单目标可见度 1/2 与框，缺席 0 无框。局部 match/other/uncertain 独立标注。跳过、未确认的投影不训练。原图半开 xyxy，归一化，Q90 原图与裁剪各编码一次 | semantic | default |
| A05 | 辅助建议 | 同一录制内以中心深度和相机位姿做静态目标投影，仅提示人工确认。无有效深度直接跳过 | semantic | default |
| A06 | 标注体验 | 127.0.0.1 绑定，浏览器指针拖框，单标注员，本地持久化，SSH 隧道访问，无公网服务 | interface | default |
| A07 | 训练边界 | 官方 Valen 完整 1.5 0.8B，joint LoRA r8/alpha16，一轮，seed 42。独立环境显式启动，校验训练和验证数据，保留测试集。演示数据只供流程检查 | semantic | default |
| A08 | 上线与评估 | 官方导出至新目录，在单独端口测试，主动选择后才接入。评估以整图帧为单位，存在和框阈值默认 0.65/0.50、复核 match、IoU≥0.5 为正确命中。分别报负帧误报和局部复核准确率，不代替巡检成功率 | semantic | default |
| A09 | 训练机与设备 | 配置生成与实际执行分离。官方源码、本地模型目录及校验材料由运行参数指定，候选模型使用 18775，通过独立配置接入原 CLI | interface | default |
| A10 | 采样与重叠 | bag 每 0.5 秒取样，缩略图 40×30 对比上一个保留帧，平均像素差不足 2 则跳过，可用 --dedup 0 关闭。导出查组和相同编码媒体跨集。相似帧和同一实物由采集者分组 | semantic | default |
| A11 | 复核范围 | 每帧每查询保留一次整图判断，另标任意个局部框。辅助点在同录制最近 10 个保留帧中尝试最近 3 条同查询标注，需深度一致。候选帧级评估使用完整 RGB 输入，不给 JPEG 二次编码 | semantic | default |
| A12 | 演示与正式数据 | 以 --demo 选择演示导出，日常导出排除所有演示。允许分阶段导出，正式训练时检查 train 和 val 齐全。多次导出选新目录 | interface | default |
| A13 | 问题模板 | 将原两段纯问题构造函数抽到无依赖模块，原有客户端静态方法入口保留。训练从相同模板映射 SystemOne，JSONL 的 meta 保存来源、查询和帧号，用整图与裁剪的独立无损 PNG 供回归 | interface | default |
| A14 | 训练执行 | train 默认写配置和命令，--run 才启训练并验证。--smoke 单步检查允许演示，拒绝用该目录生成部署包。训练用官方仓库自带配置，完整训练移除默认步数上限 | interface | default |
| A15 | 合并自检 | merge 默认用验证图片构造静态短片和三类问题以执行官方数值一致性检查，可指定外部校验集。该检查不衡量视频任务精度或检索精度 | semantic | default |
| A16 | 上游指标 | 官方 evaluate 当前按概率向量计分。验证副本去除定位标签，保留整图三问题面；定位与端到端成绩使用合并模型的 score 单算。训练和正式验证源文件保留定位真值 | semantic | default |
| A17 | 实验指标与端口 | score 连本机健康检查中声明的模型，用单帧两阶段真调用和单独固定裁剪评测。报告以有标注的帧×查询为单位，过滤或拒绝均计漏检。计时包含客户端推理与复核，不含读取磁盘。仅在 val 上可额外补跑被拦框以比较门槛，门槛选择由使用方决定。候选目录单独生成，不自动替换默认配置 | semantic | default |
| A18 | 自采 NPZ | rgb 为 H×W×3 uint8，depth_mm 为对齐毫米深度，intrinsics 为 3×3，T_map_camera 为相机到地图的 4×4 变换，平移单位米，timestamp_ns 为纳秒 | interface | sweep |
| A19 | 执行环境 | 快捷脚本优先 VALEN_PYTHON。采集、标注和推理默认用机上的 falhv2 环境。train 和 merge 始终遵循当前 Python 或显式覆盖，避免误用运行环境 | interface | sweep |
| A20 | 文件数限制 | 机器人 SSD 的 inode 紧张，开发副本移到主目录并保留旧路径软链接。新增 pack 把每段录制的对齐帧写到单个 ZIP，可直接作为 ingest --source。大规模处理、标注、训练放在空间足够的机器上 | interface | default |
| A21 | Windows 入口 | 本地 valen.ps1 数据处理优先显式 VALEN_PYTHON、工作区 .venv 或已有 Codex Python，训练与合并遵循单独指定的解释器或当前 Python，不安装依赖 | interface | default |
