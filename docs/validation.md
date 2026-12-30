# GroovaMusic T8 · 验证记录 / Validation

[返回中文说明](../README.md) · [Back to English](../README.en.md)

## CPU 对照 / CPU comparison

这组短样本用于核对代码、输出格式和耗时。**尚未验证 CUDA、显存峰值、整曲速度或长段听感。** 开发环境中的一次测量不能预测其他设备表现。

These short runs check implementation, signal format and timing. **CUDA, peak VRAM, full-song latency and long-form listening quality remain untested.** Timings are single observations on one machine.

| 运行方式 / Run | 生成耗时 / Synthesis | 与上游 FP32 波形对照 / Raw waveform |
| --- | ---: | --- |
| [Upstream native](https://github.com/inclusionAI/GroovaMusic/tree/66899265f9ca97b04ef64fa3e4f9509c6efd1efd) | 266.42 s | Baseline |
| T8 `balanced` | 245.27 s | 184,320 个采样值逐点一致 / all sample values equal |
| T8 `cpu_int8` | 98.77 s | 近似预览，音频变化 / different audio, preview only |

- Windows x64, Intel Core Ultra 9 275HX, PyTorch 2.15.0+cpu, four intra-op threads, one inter-op thread. [Producer e8be8fe](https://huggingface.co/inclusionAI/GroovaMusic/tree/e8be8feaf4056f5411bed72fd510f0a5ba0390f0), BF16 backbone, FP32 MSVAE, no compilation. CPU INT8 replaces the projection layers of the flow transformer with dynamic quantized operators.
- [示例 01 / Example 01](../example_workflows/01-EN-short-song.json), unchanged style and lyrics, seed 42, direct generation, 40 flow steps, CFG 1.5, 2 s limit, 12 patches, whole-song normalization. Both channels have 92,160 frames at 48,000 Hz, or 1.92 seconds. Both direct paths used the same decode and normalization convention.
- 模型加载、校验及写盘均不计入表内。对照使用上游模型的直接生成方法及严格权重加载，跳过由权重完全覆盖的随机初始化。测量包含采样、解码、归一化和诊断钩子。最终的顺序读取优化仅改动了加载阶段。
- Times exclude loading, verification and file encoding. The upstream test invokes the native model directly, uses strict state loading and skips random initialization of parameters overwritten by the checkpoint. Timings include sampling, decoding, normalization and diagnostic hooks. The sequential weight reader changes the loading phase.
- Raw SHA-256 for upstream and balanced, little-endian planar float32, before FLAC conversion

  `3fde533ea0e21a41cbc9c01f5ce956cbf207ff3fb05c819ac022750e93274eb1`

## 接入验证 / Integration checks

| 环境 / Environment | 已核对 / Coverage |
| --- | --- |
| Windows x64, Python 3.12.10, Torch 2.15.0+cpu, safetensors 0.8.0, tokenizers 0.23.3 | 20 个测试通过，含缓存、分块边界、损坏权重、预览精度及卸载逻辑。20 tests passed, including cache, chunking, file integrity, quantized preview and handle lifetime. |
| ComfyUI 0.48.0, frontend 1.61.17, `--cpu` | 5 个原生节点、10 个模板。加载中英文画布后，核对参数和连线。实测生成、试听、FLAC、取消、重跑和单模型卸载。5 native nodes and 10 templates. Graph round-trips, preview, FLAC output, interrupt, retry and unload tested. |
| CPython 3.10.12 | 语法和 12 项独立测试通过。未实测此版本的推理。Parsed all Python files and passed 12 standard-library tests. Inference on this version is untested. |
| CUDA, CUDA Graph, low VRAM | 未做实机验证。仅测试 CPU 回退与调用逻辑。Hardware testing pending. Only fallback and mocked lifecycle checks have run. |

- 画布检查使用 40 步与 2 秒上限。两个音频控件均加载成功，原生 FLAC 解码后与上游波形的最大绝对误差为 0.00001526。一次 ComfyUI 内部生成耗时 309.44 秒，环境和开销与上表的独立脚本有差异。
- The 40-step ComfyUI check loaded both audio elements. Decoded FLAC differed from the upstream waveform by at most 0.00001526 in amplitude. One in-host run took 309.44 seconds for synthesis. The host and isolated benchmark have different overhead.
- 另用 8 个 ABC 标记和 3 步采样覆盖截断分支，上游与 `balanced` 的标记解码文本及原始波形一致。这里只验证短路径。A separate 8-token, 3-step diagnostic produced identical truncated score text and raw PCM. It does not evaluate complete score quality.

## 本机复测 / Reproduce locally

在节点目录中使用 ComfyUI 的 Python。将模型参数换成实际目录。下方脚本比较 T8 的三种 CPU 模式，`reference` 是分开执行投影的 T8 实现。官方基准需另用上面的研究代码。

Run from this repository using ComfyUI's Python. Replace the model path. The included tool measures three T8 implementations. `reference` uses separate projections. Reproducing the upstream baseline requires the separately linked research code.

```powershell
python tools/benchmark_cpu.py --model "D:\AI\models\GroovaMusic" --threads 4 --seconds 2 --steps 40 --modes reference balanced cpu_int8
```

`--runs 2` 会对同一模式重复生成并校验波形摘要。`--abc-tokens 8` 仅用来检查自动写谱路径和截断提示。日常研究可先用默认的 3,000 个 ABC 标记预算。不要把调试用的低步数当成推荐参数。

`--runs 2` checks reproducibility within a mode. `--abc-tokens 8` exercises the score and truncation paths. Use the default 3,000-token budget for normal score generation. Keep the 40-step default for comparisons. Exact outputs can vary across PyTorch versions, hardware and thread counts.
