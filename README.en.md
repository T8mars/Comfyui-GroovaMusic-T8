# GroovaMusic · ComfyUI T8

[简体中文](README.md) · **English** · [Download](https://github.com/T8mars/Comfyui-GroovaMusic-T8/releases/latest) · [Weights](https://huggingface.co/inclusionAI/GroovaMusic/tree/e8be8feaf4056f5411bed72fd510f0a5ba0390f0)

Generate **48 kHz stereo** songs from a style description and lyrics. Sing directly, or generate an ABC score first. Five native ComfyUI nodes use your existing Python and PyTorch environment and connect to standard audio previews and file outputs.

> **Local non-commercial academic research only.** Read the [code and model terms](NOTICE.md). Commercial use, production deployment, providing generation to others through an app or API, and using outputs to train other AI models are prohibited. See section 3(d) for narrow exceptions.

![Native ComfyUI graph with the loader on the left, song inputs in the center, and audio outputs and the report on the right](docs/workflow.png)

The screenshot shows workflow 04 with a 2-second CPU cap and a release confirmation. Workflow 01 ships with a 35-second cap and 40 sampling steps.

## Installation

1. Extract the [node ZIP](https://github.com/T8mars/Comfyui-GroovaMusic-T8/releases/latest) under `ComfyUI/custom_nodes/`. Check that `Comfyui-GroovaMusic-T8/__init__.py` is at the top level of the plugin.
2. Use **ComfyUI's Python** to install `requirements.txt`. The Windows portable command below runs from the portable root. Keep your current Torch and Transformers. A separate FlashAttention install is unnecessary.

```powershell
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\Comfyui-GroovaMusic-T8\requirements.txt
```

3. Get Producer from [inclusionAI / GroovaMusic](https://huggingface.co/inclusionAI/GroovaMusic/tree/e8be8feaf4056f5411bed72fd510f0a5ba0390f0). Keep the license and folder structure. Allow about 12.4 GB on disk.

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

To share existing weights, add the model root to `ComfyUI/extra_model_paths.yaml`.

```yaml
music_library:
  groovamusic: D:/AI/models/GroovaMusic
```

4. Restart ComfyUI and search for `GroovaMusic` in Templates, or drag in a JSON file from `example_workflows`. Run [05 Diagnostics](example_workflows/05-EN-diagnostics.json) before trying [01 Short song](example_workflows/01-EN-short-song.json). The first generation verifies file checksums. Use the full verification switch to repeat the check.

## On the canvas

| Example | What to try |
| --- | --- |
| [01 Short song](example_workflows/01-EN-short-song.json) | Change the lyrics and style. Preview and FLAC export share one generation. |
| [02 English song with ABC](example_workflows/02-EN-full-song-abc.json) | Plan a score, then sing. Inspect the ABC and truncation flag with Preview Any. |
| [03 Direct vs. ABC](example_workflows/03-EN-direct-vs-abc.json) | Edit the shared style and lyrics once. B uses the seed returned by A for score planning and synthesis. Adjust each time limit separately. |
| [04 Chunked decoding and release](example_workflows/04-EN-chunked-release.json) | Decode in 10-second pieces. Check Release status after synthesis. Only this model is unloaded. |
| [05 Diagnostics](example_workflows/05-EN-diagnostics.json) | Check the model path, files, dependencies and precision support without loading model tensors. |

`auto` selects the first registered folder that passes the quick check. Select an incomplete folder explicitly in 05 to see which files are missing. After updating from v1.0.0, open 03 or 04 from Templates to use the new wiring. Saved graphs retain their original connections.

Describe the language, vocal texture, instrumentation, mood and tempo in **Style prompt**. Structure **Lyrics** with line breaks and tags like `[verse]`, `[chorus]`, `[bridge]` and `[outro]`. Key and tempo are suggestions. The public Producer accepts text conditioning only. Covers, cloning, LoRA and external scores are unsupported.

| Control | Default and meaning |
| --- | --- |
| Max seconds | `0` for auto, or `2–400` seconds. Each patch covers 0.16 seconds. The model can end early. |
| Seed | `42`. Keep seed, settings and device fixed when comparing options. |
| Sampling | `40` steps per patch, CFG `1.5`. Reducing steps changes quality. |
| Plan ABC score | Off. When enabled, the defaults are `3000` tokens, temperature `0.8` and top-p `0.95`. The combined context budget is 9000 tokens. |
| Chunk seconds | `0` peak-normalizes the whole song. `1–30` preserves continuous gain and may sound quieter. ComfyUI receives the finished song. |

## Performance

Use a V3-capable ComfyUI build, Python 3.10+ and PyTorch with SDPA. CUDA requires an NVIDIA GPU with native BF16 support. Use CPU for short checks. `auto` follows the ComfyUI device. For memory pressure, try chunked decoding, a shorter limit and releasing idle models.

- `balanced` groups QKV and gate projections and reuses time embeddings. `reference` uses separate projections for comparison.
- `cpu_int8` is an approximate x86 preview mode. It dynamically quantizes linear layers inside the flow transformer and changes the output. Select `auto` or `cpu`.
- `cuda_graph` is experimental. It attempts to capture the deterministic flow estimator. Check `effective_mode` and `fallback` in the report.
- [Validation and limitations](docs/validation.md) · [Local API example](docs/api/minimal.json) · [Upstream research](https://github.com/inclusionAI/GroovaMusic)

By T8star
