# GroovaMusic · ComfyUI T8

**简体中文** · [English](README.en.md) · [下载节点](https://github.com/T8mars/Comfyui-GroovaMusic-T8/releases/latest) · [官方权重](https://huggingface.co/inclusionAI/GroovaMusic/tree/e8be8feaf4056f5411bed72fd510f0a5ba0390f0)

把曲风和分段歌词变成 **48 kHz 立体声**。可直接演唱，也可先生成 ABC 乐谱。五个原生 ComfyUI 节点，复用当前 Python 和 PyTorch，直接连接内置音频预览与保存。

> **仅限本机非商业学术研究。** 请阅读[代码与模型许可](NOTICE.md)。禁止商用、生产部署、通过应用或接口为他人提供生成服务，以及把输出用于训练其他 AI 模型。具体例外见许可第 3(d) 条。

## 安装

1. 将[节点 ZIP](https://github.com/T8mars/Comfyui-GroovaMusic-T8/releases/latest) 解压到 `ComfyUI/custom_nodes/`，确认 `Comfyui-GroovaMusic-T8/__init__.py` 直接位于节点目录下。
2. 用 **ComfyUI 的 Python** 安装 `requirements.txt`。Windows 便携版可在整合包根目录执行以下命令。无需替换 Torch、Transformers 或安装 FlashAttention。

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\Comfyui-GroovaMusic-T8\requirements.txt
```

3. 在 [inclusionAI / GroovaMusic](https://huggingface.co/inclusionAI/GroovaMusic/tree/e8be8feaf4056f5411bed72fd510f0a5ba0390f0) 获取 Producer，保留许可和目录结构。需要约 12.4 GB 磁盘空间。

```text
ComfyUI/models/GroovaMusic/
├── config.json
├── LICENSE.txt
├── groova/
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer.json
│   └── tokenizer_config.json
└── msvae/
    ├── bigvgan_v2_48khz_25hz_base_vae64.json
    └── model.safetensors
```

已有权重可在 `ComfyUI/extra_model_paths.yaml` 登记模型根目录，两端可以读取同一份文件。`auto` 按注册顺序选取首个通过快速检查的目录。手动选择的目录不会自动切换。下载尚未完成时，可在 05 中选中对应目录查看缺件。

```yaml
music_library:
  groovamusic: D:/AI/models/GroovaMusic
```

4. 重启 ComfyUI，在模板中按 `GroovaMusic` 查找，或直接拖入 `example_workflows` 里的 JSON。先运行 [05 环境与模型检查](example_workflows/05-ZH-环境与模型检查.json)，再拖入 [01 中文短歌](example_workflows/01-ZH-中文短歌.json)。第一次生成会逐文件验证 SHA-256。检查节点打开「完整校验」可重新核对。

## 在画布上使用

![原生工作流，左侧加载，中间填词，右侧试听、保存并查看报告](docs/workflow.png)

图为 04 工作流在 CPU 上限时 2 秒的实测。右下角显示模型卸载状态。01 工作流默认上限 35 秒，使用 40 步采样。

| 工作流 | 用法 |
| --- | --- |
| [01 中文短歌](example_workflows/01-ZH-中文短歌.json) | 修改曲风和歌词后运行。试听和 FLAC 保存共用一次生成。 |
| [02 英文整曲](example_workflows/02-ZH-英文整曲与自动写谱.json) | 先写谱再演唱。用「预览任意」查看 ABC 及截断标记。 |
| [03 对照](example_workflows/03-ZH-同词同种子对照.json) | 左侧只填一次曲风和歌词。A 直接生成，B 沿用 A 的实际种子先写谱再生成。两路的时长上限可分别调整。 |
| [04 分块与卸载](example_workflows/04-ZH-分块解码与显存释放.json) | 每 10 秒分块解码。结束后只释放这个模型，在「卸载结果」查看状态。 |
| [05 排查](example_workflows/05-ZH-环境与模型检查.json) | 检查路径、缺件、依赖和精度支持，无需把权重加载为模型。 |

**曲风**可以描述语言、音色、乐器、情绪和速度。**歌词**中用 `[verse]`、`[chorus]`、`[bridge]`、`[outro]` 分段，保留换行。速度和调性是文字提示。公开的 Producer 只接受文本条件，无翻唱、克隆、LoRA 或外部谱面输入。

从 v1.0.0 更新后请从模板重新打开 03 或 04，已有工作流不会自动改线。保留旧图时，03 的两组参数仍要分别填写。

| 常用参数 | 建议 |
| --- | --- |
| 时长上限 | `0` 自动，或 `2–400` 秒。每个声学块约 0.16 秒，可提前自然结束。 |
| 种子 | 默认 `42`。做对照时固定参数、设备和种子。 |
| 采样 | 默认每块 `40` 步，CFG `1.5`。步数降低会改变音质。 |
| 自动写谱 | 默认关。开启后使用 ABC 预算 `3000`、温度 `0.8`、Top P `0.95`。输入加生成预算总计最多 9000 个标记。 |
| 分块秒数 | `0` 整曲峰值归一化。`1–30` 保持连续增益，音量可能偏小。画布在完成后输出整首音频。 |

## 性能与兼容

需要支持 V3 的 ComfyUI、Python 3.10+ 和 PyTorch SDPA。CUDA 路径要求原生支持 BF16 的 NVIDIA 设备。CPU 适合短时验证。`auto` 跟随 ComfyUI 设备。显存紧张时可尝试分块、缩短上限并释放其他闲置模型。

- `balanced` 合并 QKV 和门控投影，复用时间嵌入。`reference` 单独计算投影，用于对照。
- `cpu_int8` 使用 x86 处理器，动态量化流匹配网络中的线性层。适合近似预览，会改变结果。设备选 `auto` 或 `cpu`。
- `cuda_graph` 为实验选项，仅尝试捕获确定性的流匹配网络。条件不满足时回退，查看生成报告的 `effective_mode` 和 `fallback`。
- [验证记录与限制](docs/validation.md) · [本机 API 示例](docs/api/minimal.json) · [上游研究代码](https://github.com/inclusionAI/GroovaMusic)

制作 By T8star
