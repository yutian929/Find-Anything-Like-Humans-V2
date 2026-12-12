# RealMan 上手指南 · 采集、标注、微调和应用 Valen

**先试标 6 帧，再录自己的场景。** 分支 `feat/valen-scene-sft`，从 `924e709` 分出。所有命令都使用独立副本，不用切换原仓库的分支。原来的 `main`、服务和地图保持不变。

## 现在即可试标

在 Windows PowerShell 运行这条命令，保持窗口打开。

```powershell
ssh -t -o ExitOnForwardFailure=yes -L 18778:127.0.0.1:18778 realman 'cd ~/FALHv2-valen-scene-sft && bash valen.sh label'
```

打开 [标注页](http://127.0.0.1:18778)，选择 `pilot-202108`。这段真实录制有 6 帧、3 个查询，共 18 个判断。没有要求每张图都找到物体。点“跳过”表示未审核，点“缺席”后保存才是负例。按 Ctrl+C 结束服务，已保存的标注保留在机器人上。

**离线体验**　在 Windows 本地 `FALHv2\valen-scene-sft` 中运行 `.\valen.ps1 demo` 和 `.\valen.ps1 label`。使用同一个网址，先关闭上面的隧道。合成示例已附标注。它和机器人端试标是两套独立数据，标准导出自动排除合成样本。正式标注建议只选一台电脑，避免版本分散。

| 工作位置 | 任务 | 需要的环境 |
|---|---|---|
| 机器人 `~/FALHv2-valen-scene-sft` | 录制、打包、独立候选服务 | 已有 ROS Humble、`~/ssd/l2_ros2_recording` 和 falhv2 环境 |
| Windows `FALHv2\valen-scene-sft` | 导入、标注、导出 | Python 3.10+、Pillow ≥10、NumPy。`valen.ps1` 可用本地已有的 Codex Python |
| 独立 Linux NVIDIA 训练机 | LoRA、分类验证、合并 | 本分支代码、官方 Valen 源码、单独的 CUDA 训练环境和完整原生基座 |

机器人旧入口 `~/ssd/FALHv2-valen-scene-sft` 是指向主目录副本的软链接。部署时发现 SSD 可用空间约 625 GB，但曾仅余 7 个 inode。迁移副本后约剩 1,700 个。`df -h ~ ~/ssd` 看容量，`df -i ~ ~/ssd` 看还能创建多少文件。主目录所在分区当时约空余 3.3 GB。**大批录制留在 SSD，上机只生成一个 ZIP，训练集在电脑端展开。** 每次录制前检查余量。

## 1　机器人采集

先确认相机、TF 和定位正在工作。SSH 登录后运行下列命令，按 Ctrl+C 完整结束录制，等 `metadata.yaml` 写完。`record` 复用已有 ROS 录制器，不发送运动命令。每段换一个唯一名称。

```bash
cd ~/FALHv2-valen-scene-sft
BAGS="$HOME/ssd/l2_ros2_recording/bags"
bash valen.sh record --dry-run "$BAGS/roomA_01"
bash valen.sh record "$BAGS/roomA_01"
```

起步录三组，名称用 `roomA_01`、`roomB_01`、`roomC_01`。每组先录 30–60 秒，选 3–5 个常找物品，包含遮挡、远近、转头、不同光照、同类干扰物、移走目标后留下空桌。对同一位置交换纸杯、透明水瓶和浅色瓶，防止模型只记桌面位置。先取得现场采集授权，排除住户、人脸、病历、屏幕等不应入集的信息。

录制完将三组分别导出为 ZIP。默认间隔 0.5 秒。先试短片时可加 `--begin 10 --duration 3`。原工具按时间同步 RGB、深度、内参和位姿，缺少必要输入的帧会跳过。

```bash
cd ~/FALHv2-valen-scene-sft
for id in roomA_01 roomB_01 roomC_01
do
  bash valen.sh pack --bag "$HOME/ssd/l2_ros2_recording/bags/$id" \
    --period 0.5 --out "$HOME/ssd/valen-transfer/$id.zip"
done
```

小规模全程在机器人试验时，`bash valen.sh ingest --bag "$BAGS/roomA_01" --duration 15 --session demoA01 --group roomA --split train --queries 纸杯,矿泉水瓶` 可以直接导入。默认工作目录是副本下的 `outputs/valen-scene`。设置 `VALEN_WORK` 可改工作目录，导入、标注和导出应保持一致。

## 2　Windows 导入与分组

在本地分支根目录打开 PowerShell。以下为可改名的三组示例。多个录制拍了同一房间、相同布置或同一批实物时，请使用同一 `--group` 和同一 `--split`。房间不足时可以按不同录制组验证，结论只覆盖相应场景。

```powershell
New-Item -ItemType Directory -Path outputs/incoming -Force | Out-Null
foreach ($id in 'roomA_01','roomB_01','roomC_01') {
    scp "realman:/home/realman/ssd/valen-transfer/$id.zip" "outputs/incoming/$id.zip"
}
$q = '纸杯,矿泉水瓶,瓶装牛奶,浅色瓶子'
.\valen.ps1 ingest --source outputs/incoming/roomA_01.zip --session roomA_01 --group roomA --split train --queries $q
.\valen.ps1 ingest --source outputs/incoming/roomB_01.zip --session roomB_01 --group roomB --split val --queries $q
.\valen.ps1 ingest --source outputs/incoming/roomC_01.zip --session roomC_01 --group roomC --split test --queries $q
.\valen.ps1 label
```

- 如果 PowerShell 禁止运行脚本，可在装好依赖的解释器下用 `python -m falhv2.valen_scene` 替代 `.\valen.ps1`。Linux 可使用 `bash valen.sh`。脚本优先采用 `VALEN_PYTHON`。
- `--source` 也能读单层 JPG、PNG 或 NPZ 目录。只有图片时仍可标注和训练，缺少几何投影提示。NPZ 字段为 `rgb`（H×W×3 uint8）、`depth_mm`（H×W 毫米）、`intrinsics`（3×3）、`T_map_camera`（4×4 相机到地图，平移米）、`timestamp_ns`（纳秒）。
- 导入按文件名排序，将当前缩略图与上一个保留帧比较，40×30 RGB 平均绝对差低于 2 则跳过。小目标移位被滤掉时用 `--dedup 0`，`--limit 50` 可限制首批帧数。录制名重复会拒绝导入，避免覆盖标注。

## 3　标注与导出

打开 [标注页](http://127.0.0.1:18778)。每个查询独立保存，按 Enter 保存并前进，按左右键切换。“下一条未标”用来补漏。服务只监听 127.0.0.1，同一录制请由一人操作。

| 看到的内容 | 如何标 |
|---|---|
| 清楚或部分看见 | 直接框紧目标可见部分，再选清晰或部分可见。只接受一个目标框，多目标时尽量用描述消歧 |
| 确定没有 | 选缺席，不画整图目标框。可以另画容易错认的局部干扰框 |
| 无法确认身份 | 跳过该查询。例如包装看不清时，不凭颜色把浅色瓶标成牛奶 |
| 复核局部 | 复用当前目标框或点“画复核框”，只看下方裁剪选匹配、其他或难确定。每次点选新增一条裁剪样本，可删除后重标 |
| 图中有黄圈 | 附近同次录制中已确认框的三维点投影，仅供参考。移过的物体可能投错，须重新画框确认 |

标注在 `outputs/valen-scene/sessions/<session>/labels.json`。备份时带上每个录制的整个目录。不要提交图片、标注、权重或运行输出。第一次导出建议先人工抽查 30 条，确保每个集合均有正例、缺席、正确裁剪和混淆裁剪。

```powershell
.\valen.ps1 build --out outputs/scene-v1
.\valen.ps1 check --data outputs/scene-v1
tar -czf outputs/scene-v1.tar.gz -C outputs scene-v1
git archive --format=tar.gz --prefix=falhv2-scene/ -o outputs/feature.tar.gz HEAD
```

`summary.json` 显示各录制的已标数和总数。忽略未审核项，未产生记录的划分不会生成空文件。`train.jsonl`、`val.jsonl`、`test.jsonl` 使用 [Valen 格式](https://valen-team.github.io/docs/valen/data-format/)。整图为 `present/visibility/region`，缺席仍保留定位问题、去掉框标签。局部为 `identity`。`media/` 是模型输入 JPEG Q90，`raw/` 是无损回放图片。相同场景组和完全相同媒体跨集会报错，近重复实物仍需人工检查。再次导出请用新版本名。演示检查可运行 `.\valen.ps1 build --demo --out outputs/my-demo`。

## 4　独立训练机执行 LoRA

把 `feature.tar.gz` 和 `scene-v1.tar.gz` 传至获准存放数据的训练机。下列命令使用一个新的 Linux 工作目录，按实际 CUDA 驱动配套安装 PyTorch。机上 `falhv2` 是 Jetson 推理环境，训练依赖另装。可参考 [官方训练说明](https://valen-team.github.io/docs/valen/training/) 和 [官方依赖](https://github.com/Valen-Team/Valen/blob/main/pyproject.toml)。

```bash
tar -xzf feature.tar.gz
tar -xzf scene-v1.tar.gz
git clone https://github.com/Valen-Team/Valen.git Valen
git -C Valen rev-parse HEAD > valen-source-revision.txt
python3 -m venv train-env
source train-env/bin/activate
python -m pip install -e ./Valen
python -c 'import torch; print(torch.__version__,torch.cuda.is_available(),torch.cuda.is_bf16_supported())'
```

CUDA 和 BF16 检查均通过后准备完整基座。下面下载与 RealMan 对齐的 [0.8B 原生版](https://huggingface.co/Valen-Team/Valen-Decision-1.5-0.8B)。已有本地权重时，指定能读取到模型、分词器和自定义代码的完整目录，复制缓存时展开软链接。

```bash
hf download Valen-Team/Valen-Decision-1.5-0.8B \
  --revision e079395fe9b8e0763b384af403e636e91c1a1559 --local-dir base-08b
cd falhv2-scene
args=(--repo ../Valen --base ../base-08b --data ../scene-v1)
python -m falhv2.valen_scene check --data ../scene-v1
python -m falhv2.valen_scene train "${args[@]}" --out ../probe-v1 --smoke
python -m falhv2.valen_scene train "${args[@]}" --out ../probe-v1 --smoke --run
```

第一条 `train` 只写 `config.json`、`job.json` 和分类验证视图。后一条实际执行一个优化步骤并跑分类验证。检查 `../probe-v1/run/run_manifest.json`、`metrics.jsonl`，确认定位、决策、LoRA 和视觉 merger 对应参数组存在，在带正框的批次中检查定位梯度。单步结果不能导出部署。若显存紧张，先减 `--tokens`，保持单个样本仍能放入预算。

确认数据和梯度正常后正式训练与合并。训练使用完整训练和验证集，测试集只作文件一致性检查。基于官方 `sft_finetune_lora.json` 保留预训练的 Mixer、定位头和注意力结构，默认 joint、rank 8、alpha 16、BF16、seed 42、每步 8192 tokens、单个 microbatch 样本、1 个完整 epoch。可调 `--rank`、`--epochs`、`--tokens`、`--seed`。分类验证只在副本里去掉框监督，保留三问上下文。完整定位评估在下一节。

```bash
python -m falhv2.valen_scene train "${args[@]}" --out ../run-v1 --run
python -m falhv2.valen_scene merge --job ../run-v1 --out ../realman-valen-v1
```

训练中断时，保留环境、数据、基座及原路径，在官方仓库用 `python -m valen.train --config /绝对路径/run-v1/config.json --resume /绝对路径/run-v1/run/latest` 继续。分类验证命令见 `job.json`。更改配方请新建输出目录。

`merge` 调用[官方合并导出工具](https://valen-team.github.io/docs/valen/checkpoints/)，检查完整轮次、原生模型文件和 `COMPLETE.json`。默认用一张验证图和由它生成的静态短片做合并、重载数值校验。可加 `--checks /path/to/checks`，使用另备的 `general.jsonl` 与 `video.jsonl`。这些检查不衡量检索效果。复制合并后的整个目录，不要把 `run/latest` 当成模型。

## 5　RealMan 上试用与对照

把合并目录放到 `~/ssd/models_weights/realman-valen-v1`。将 `scene-v1.tar.gz` 放到独立副本的 `outputs`，确认主目录空间足够再解压。大数据集可放到有充足容量和 inode 的开发机上，通过 SSH 转发候选端口，在具备 FALHv2 推理依赖的环境中执行 `score`。模型目录应只使用可信训练产物，原生加载器会执行随模型提供的代码。

**机器人终端 A**　创建独立配置并在前台启动候选模型。当前主线的默认 Valen 端口为 18765，候选用 18775。配置目录已存在时直接用最后一条命令重新启动。

```bash
cd ~/FALHv2-valen-scene-sft
export VALEN_PYTHON="$HOME/miniconda3/envs/falhv2/bin/python"
bash valen.sh candidate --model "$HOME/ssd/models_weights/realman-valen-v1" \
  --port 18775 --out outputs/candidate-v1
"$VALEN_PYTHON" -m falhv2.cli --config outputs/candidate-v1/falhv2.yaml valen-serve
```

**机器人终端 B**　先确认模型路径。下面假设回放数据在机器人上。

```bash
cd ~/FALHv2-valen-scene-sft
curl -fsS http://127.0.0.1:18775/health
tar -xzf outputs/scene-v1.tar.gz -C outputs
bash valen.sh score --data outputs/scene-v1 --split val --grid --port 18775 \
  --expect "$HOME/ssd/models_weights/realman-valen-v1" --out outputs/candidate-val
```

`report.json` 含实际模型、帧级定位、缺席误报、复核次数、固定裁剪准确率、客户端含复核 P50/P95。`predictions.jsonl` 保留逐条框、分数、复核与错误。`--grid` 只允许验证集，额外复核被挡框，缓存后计算 20 组门槛。`verified_in_pipeline=false` 表示复核结果来自额外试跑或没有复核。门槛网格不含重新测时。

1. 先用同样的 `candidate` 命令给完整原版 0.8B 生成 `outputs/base` 配置，指定空闲端口如 18776。基座路径为 `~/ssd/models_weights/huggingface/hub/models--Valen-Team--Valen-Decision-1.5-0.8B/snapshots/e079395fe9b8e0763b384af403e636e91c1a1559`。一次只启动一套评估服务可减少资源干扰。
2. 在同一份验证集对比原版默认、原版调门槛、微调后调门槛。以相同缺席误报约束比较首选目标被接受且 IoU≥0.5 的比例，分母是所有可见正例。锁定门槛后在 `--split test` 上分别运行，不加 `--grid`。下列数字是默认值示例，按验证结果替换。
3. 选择新门槛后用 `candidate --predicate-min ... --bbox-min ...` 生成另一套配置。`score` 参数只影响评估，不改任何服务。即时查询依赖正在运行的 L2。快照检索需要该副本自己的快照库，勿直接挂载正在写入的生产地图。

```bash
bash valen.sh score --data outputs/scene-v1 --split test --port 18775 \
  --predicate-min 0.65 --bbox-min 0.50 --out outputs/candidate-test
"$HOME/miniconda3/envs/falhv2/bin/python" -m falhv2.cli \
  --config outputs/candidate-v1/falhv2.yaml instant-search "纸杯" --no-export
```

**是否投入使用**　确认原物体未被错认、移动物品后的表现、多个视角的历史回退、坐标是否落在物体表面，以及启动开销和延迟。帧级指标不代表完整找物成功率。仅在验证通过后显式选用候选配置。测试结束可停止独立服务，原配置和 `main` 无需回滚。`vector-search` 的 SigLIP2 不受 Valen 更新影响。

## 常见问题

| 现象 | 处理 |
|---|---|
| 打开网页没有录制 | 确认 `VALEN_WORK` 和录制所在机器一致。Windows 和机器人各有独立工作目录 |
| 画框后没有训练样本 | 选择可见度后按保存。缺席不需要空框。未审核项不会导出 |
| 两个集合有相同图片 | 把同一录制、实物或相同裁剪放回一侧，按其他房间重新划分 |
| 提示缺少 valen 或 peft | 在独立训练环境执行训练入口，使用 `python -m falhv2.valen_scene` 检查解释器。不要替换机器人环境的 torch |
| 返回空坐标 | 检查深度和位姿同步、框中心是否落在物体上。定位几何问题单独记录 |
| 需要复制给另一台机器 | 记录当前提交、数据版本和官方仓库提交。代码用 git archive，数据用单独压缩包，只传到获准使用的设备 |
