from __future__ import annotations

import json
from importlib import metadata

from comfy_api.latest import io

from .runtime import Handle, Progress, choices, resolve
from .t8groova import VERSION, checkpoint
from .t8groova.params import DEVICES, LYRICS, MAX_SEED, PRESETS, PROMPT, Request, Sampling, native_bf16

GROUP = "audio/GroovaMusic · T8"
MODEL = io.Custom("T8_GROOVA_MODEL")
OPTIONS = io.Custom("T8_GROOVA_OPTIONS")
NOTICE = "Local non-commercial academic research only. 仅限本机非商业学术研究。"


def model_input():
    return io.Combo.Input("directory", options=list(choices()), default="auto",
                          tooltip="auto uses the first directory that passes the quick check. "
                                  "Set ComfyUI/models/GroovaMusic or register groovamusic in extra_model_paths.yaml.")


class Loader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="T8GroovaLoader", display_name="GroovaMusic · Load Model",
                         description=NOTICE + " Loads on first generation.", category=GROUP,
                         inputs=[model_input(), io.Combo.Input("device", options=list(DEVICES), default="auto"),
                                 io.Combo.Input("acceleration", options=list(PRESETS), default="balanced",
                                                tooltip="Packed projections / separate projections / experimental CUDA Graph / approximate CPU INT8 preview.")],
                         outputs=[MODEL.Output("model")])

    @classmethod
    def fingerprint_inputs(cls, directory="auto", **kwargs):
        return repr(checkpoint.identity(resolve(directory)))

    @classmethod
    def execute(cls, directory, device, acceleration):
        return io.NodeOutput(Handle(resolve(directory), device, acceleration))


class Generate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="T8GroovaGenerate", display_name="GroovaMusic · Generate Song",
                         description=NOTICE + " One stereo song, 48 kHz. Duration is a ceiling.", category=GROUP,
                         inputs=[
                             MODEL.Input("model"),
                             io.String.Input("style_prompt", default=PROMPT, multiline=True, dynamic_prompts=False,
                                             placeholder="曲风、语言、人声和乐器 / Style, voice and instruments",
                                             tooltip="Style, language, vocal character and instrumentation."),
                             io.String.Input("lyrics", default=LYRICS, multiline=True, dynamic_prompts=False,
                                             placeholder="分段歌词 / Lyrics\n[verse]\n…\n[chorus]\n…",
                                             tooltip="Enter lyrics here. Use [verse] and [chorus] on their own lines."),
                             io.Int.Input("seed", default=42, min=0, max=MAX_SEED, control_after_generate=True),
                             io.Boolean.Input("cot", display_name="Plan ABC score", default=False,
                                              tooltip="Plan the score first. Direct generation leaves the ABC output empty."),
                             io.Int.Input("seconds", display_name="Max seconds (0 = auto)", default=0, min=0,
                                          max=400, tooltip="0 or 2–400. The song can end naturally before this limit."),
                             OPTIONS.Input("options", optional=True)],
                         outputs=[io.Audio.Output("audio"), io.String.Output("abc"), io.Int.Output("used_seed"),
                                  io.Float.Output("duration"), io.String.Output("report")])

    @classmethod
    def validate_inputs(cls, seconds=None):
        # Linked inputs are supplied only at execution. ComfyUI skips built-in
        # bounds for this particular widget when a custom validator is defined.
        if seconds is None or (type(seconds) is int and (seconds == 0 or 2 <= seconds <= 400)):
            return True
        return "时长填 0 自动或 2–400 秒，短测建议 2 秒 / Use 0 (auto) or 2–400 seconds."

    @classmethod
    def execute(cls, model, style_prompt, lyrics, seed, cot, seconds, options=None):
        req = Request(style_prompt, lyrics, seed, cot, seconds, options if options is not None else Sampling())
        wave, info = model.run(req)
        # Keep the key facts visible in a short native Preview Any widget.
        details = {key: info[key] for key in ("seconds", "seed", "stop_reason", "effective_mode",
                                             "abc_truncated", "device", "elapsed") if key in info}
        details.update(info, settings=req.sampling.__dict__, plan_abc=cot, limit_seconds=seconds)
        abc = details.pop("abc")
        return io.NodeOutput({"waveform": wave, "sample_rate": 48000}, abc, seed, info["seconds"],
                             json.dumps(details, ensure_ascii=False, indent=2))


class Options(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="T8GroovaSampling", display_name="GroovaMusic · Sampling",
                         description="Optional. ABC controls apply only when planning is on.", category=GROUP,
                         inputs=[
                             io.Int.Input("steps", default=40, min=2, max=100, tooltip="Flow steps per audio patch."),
                             io.Float.Input("cfg", default=1.5, min=0.0, max=8.0, step=0.05),
                             io.Int.Input("abc_tokens", display_name="ABC token limit", default=3000, min=1, max=8192,
                                          tooltip="Only used with score planning. Reduce if the context budget is exceeded."),
                             io.Float.Input("temperature", display_name="ABC temperature", default=0.8, min=0.0, max=2.0, step=0.05,
                                            tooltip="Only for score planning. 0 uses greedy decoding."),
                             io.Float.Input("top_p", display_name="ABC top p", default=0.95, min=0.01, max=1.0, step=0.01,
                                            tooltip="Only for score planning with temperature above 0."),
                             io.Int.Input("chunk_seconds", default=0, min=0, max=30,
                                          tooltip="0 normalizes the full song. 1–30 decodes in chunks and preserves gain.")],
                         outputs=[OPTIONS.Output("options")])

    @classmethod
    def execute(cls, steps, cfg, abc_tokens, temperature, top_p, chunk_seconds):
        return io.NodeOutput(Sampling(steps, cfg, abc_tokens, temperature, top_p, chunk_seconds))


class Diagnostics(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="T8GroovaCheck", display_name="GroovaMusic · Check Setup",
                         description=NOTICE + " Connect Preview Any to read the report.", category=GROUP,
                         inputs=[model_input(), io.Boolean.Input("verify_hashes", default=False)],
                         outputs=[io.String.Output("report")])

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, directory, verify_hashes):
        import torch
        lines = [f"GroovaMusic T8 · {VERSION}"]
        for name in ("torch", "safetensors", "tokenizers"):
            try:
                lines.append(f"{name} {metadata.version(name)}")
            except metadata.PackageNotFoundError:
                lines.append(f"{name} · missing, install requirements.txt")
        import comfy.model_management as mm
        device = mm.get_torch_device()
        if device.type == "cuda":
            with torch.cuda.device(device):
                lines.append(f"{torch.cuda.get_device_name()} · native BF16 {native_bf16(torch.cuda)}")
        elif device.type != "cpu":
            lines.append(f"Unsupported device {device}. Select CPU on the loader.")
        else:
            lines.append("CPU · very slow, use short tests only")
        try:
            info = checkpoint.inspect(resolve(directory), deep=verify_hashes, force=verify_hashes,
                                      progress=Progress(verify_only=True))
            status = ("已完成 SHA-256 校验 / SHA-256 verified" if verify_hashes else
                      "快速检查通过 / Quick check passed" +
                      (" · SHA-256 已缓存 / cached" if info["sha256_verified"] else
                       " · SHA-256 未检查 / not checked"))
            lines[1:1] = [status, info["root"]]
            lines.append(json.dumps(info, ensure_ascii=False, indent=2))
        except (OSError, ValueError) as e:
            lines[1:1] = ["请检查模型目录 / Check model files", str(e), checkpoint.URL]
        lines.append(NOTICE)
        return io.NodeOutput("\n".join(lines))


class Release(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="T8GroovaRelease", display_name="GroovaMusic · Unload Model", category=GROUP,
                         description="Connect generated audio to release after inference. Only this model is released.",
                         inputs=[MODEL.Input("model"), io.Audio.Input("audio", optional=True)],
                         outputs=[io.String.Output("report")], is_output_node=True)

    @classmethod
    def fingerprint_inputs(cls, **kwargs):
        return float("nan")

    @classmethod
    def execute(cls, model, audio=None):
        return io.NodeOutput("GroovaMusic · released · 已卸载" if model.release()
                             else "GroovaMusic · already idle · 当前没有加载模型")
