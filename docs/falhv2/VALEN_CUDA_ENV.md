# Valen 原生 CUDA 环境（RealMan Orin）

本文记录 2026-12-01 在 RealMan 上实测通过的 falhv2 原生 CUDA 环境。它不依赖 map conda 环境，也不使用 ONNX 后端。

## 已验证的平台与版本

| 项目 | 已验证值 |
|---|---|
| 系统 | Ubuntu 22.04.5 LTS，Linux 5.15.148-tegra，aarch64 |
| GPU | NVIDIA Orin |
| Python | 3.10.22 |
| CUDA runtime（PyTorch 报告） | 12.6 |
| PyTorch | 2.5.0a0+872d972e41.nv24.08 |
| torchvision | 0.20.0a0+afc54f7 |
| Transformers | 5.5.0 |
| Accelerate | 1.10.0 |
| huggingface-hub | 1.33.0 |
| tokenizers | 0.22.2 |
| safetensors | 0.8.0 |
| NumPy | 1.26.4 |
| OpenCV | 4.10.0.84 |
| Pillow | 12.3.0 |

已验证模型：

- Hugging Face ID：Valen-Team/Valen-Decision-1.5-0.8B
- 缓存 revision：e079395fe9b8e0763b384af403e636e91c1a1559
- RealMan 缓存根目录：/home/realman/ssd/models_weights/huggingface

## 快速重建环境

在 RealMan 上执行：

    source /home/realman/miniconda3/etc/profile.d/conda.sh
    conda create -n falhv2 python=3.10.22 -y
    conda activate falhv2

    cd /rm_nvme/recordings/user_home/Find-Anything-Like-Humans-V2

    # 使用 NVIDIA Jetson aarch64 wheel，不要换成 PyPI 通用 torch。
    python -m pip install \
      /home/realman/ssd/torch-install/torch-2.5.0a0+872d972e41.nv24.8-cp310-cp310-linux_aarch64.whl \
      /home/realman/ssd/torch-install/torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl

    # 可选：核对本机 wheel。
    sha256sum /home/realman/ssd/torch-install/{torch-2.5.0a0+872d972e41.nv24.8,torchvision-0.20.0a0+afc54f7}-cp310-cp310-linux_aarch64.whl
    # torch:       6f75fd2d2ef840ede1a90dbcf40a5458214bee26cc803fa510cda2e8978d972a
    # torchvision: e7c1f76f2eb085eff8284cc71f0198d79b6bd1360646b7298f0a2b7103096dc0

    python -m pip install -r configs/requirements-unified-orin.txt
    python -m pip install -e . --no-deps
    python -m pip check

已有 falhv2 环境时，只需激活并核对上述版本。当前旧环境的 pip check 会报告 dcf-tools 2.4.0 缺少 empy；它与 Valen 推理无关，新建的最小环境不应出现它。

## 离线模型配置

推荐始终使用模型 ID 加离线变量加载，不要把 snapshot 绝对路径传给 from_pretrained：

    export HF_HOME=/home/realman/ssd/models_weights/huggingface
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1

Transformers 5.5 的动态模块加载器会跟随 snapshot 软链接；直接传 snapshot 路径时可能错误地到 blobs 目录寻找相对导入文件。

## CUDA 加载方式

Jetson 上必须显式使用 eager attention：

    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        "Valen-Team/Valen-Decision-1.5-0.8B",
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype="auto",
        attn_implementation="eager",
    ).cuda().eval()

不要省略 attn_implementation="eager"。当前 NVIDIA Torch 2.5 预览构建的 scaled_dot_product_attention 没有 Transformers SDPA 路径使用的 enable_gqa 参数，否则会报：

    TypeError: scaled_dot_product_attention() got an unexpected keyword argument 'enable_gqa'

启动时出现 “The fast path is not available ... Falling back to torch implementation.” 不代表失败；它表示缺少可选的 FLA/causal-conv 快速实现，模型会回退到 PyTorch eager 实现。

## 最小 CUDA 自检

    HF_HOME=/home/realman/ssd/models_weights/huggingface \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    python - <<'PY'
    import torch
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        "Valen-Team/Valen-Decision-1.5-0.8B",
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype="auto",
        attn_implementation="eager",
    ).cuda().eval()

    print({
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0),
        "model_device": str(next(model.parameters()).device),
        "gpu_allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 3),
    })
    PY

预期 cuda_available 为 True，model_device 为 cuda:0。2026-12-01 实测模型加载约 3.3 秒，加载后显存约 1.64 GiB。

模型公开推理入口是 model.predict(request)，请求格式与 falhv2/capabilities/visual_search/model_clients/valen.py 的 /v1/decisions JSON 一致。

## 实测记录

使用仓库内模拟蓝色马克杯快照做两阶段验证（整图 predicate/score/bbox，再裁图 choice）：

- 模型加载：约 3.29 秒
- 两阶段推理：约 4.35 秒
- CUDA 显存：约 1.64 GiB
- present：约 0.9961
- bbox confidence：约 0.9941
- 裁图复核：match，概率约 0.9878

这些数值是一次模拟输入的运行记录，不是精度基准。

## 与 FALHv2 CLI 的关系

当前命令 `falhv2 valen-serve` 从 `configs/L4_capabilities.yaml` 读取模型与服务参数，提供 `/v1/decisions`；`falhv2 visual-search <query>` 通过该服务检索 `snapshot.db` 中的锚点图像。本页上面的模拟输入记录只说明原生 CUDA 推理曾在该环境运行，不代表实体机器人搜索效果。

## 独立快照批量推理（2026-12-08）

`visual-search` 按 `visual-search.batch_size`（当前为 4）分组快照。每张图单独构造 Decisions 请求；整图的 predicate/score/bbox 请求先组成一批，通过门槛后的裁剪图 choice 请求再组成一批。两阶段之间仍有数据依赖。

本地 CUDA 服务新增 `POST /v1/decisions/batch`：请求体为 `{"requests": [<Decisions 请求>, ...]}`，返回 `{"responses": [<对应结果>, ...]}`，顺序与输入一致。服务调用模型的 `forward_state_batch`，保留各图片独立的输入状态。`visual-search.batch_max_tokens`（当前为 32768）限制一次前向的补齐 token 总量；输入过长时模型会把请求拆成多个微批次。并发 HTTP 请求仍由共享模型锁串行进入推理；批处理发生在单个批量请求内部。

2026-12-08 在 RealMan Orin 上用两张 64×64 合成图验证：底层批量调用收到 2 个状态并返回 2 个结果；临时 HTTP 服务的整图批量检查与裁图批量验证也各返回 2 个结果。此检查只证明代码路径与接口可用，不是实际快照吞吐或识别准确率测试。

## 已知不兼容组合

- Transformers 4.57.1：没有 Qwen3_5Config。
- Transformers 5.20.2：要求 PyTorch >=2.6，会禁用当前 Jetson Torch 2.5。
- Transformers 5.10.4：FP8 路径访问当前 Torch 没有的 torch.float8_e8m0fnu。
- Transformers 5.5.0 + 默认 SDPA：缺少 enable_gqa，必须改用 eager attention。

环境复现时优先保持本文的已验证组合，不要只升级 Transformers 单个包。

四张独立的 640×480 合成图在同一次原生批量推理中返回四个结果，峰值 PyTorch 已分配显存约 1.92 GiB。编译后的单图序列长 457 token；四张 1280×720 合成图的单图序列长 1037 token。对应补齐总量 1828 和 4148，均低于 batch_max_tokens=32768，因而各自组成一个四行前向。真实相机图像的吞吐仍需另测。
