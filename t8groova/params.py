# T8star implementation for GroovaMusic research, modified from the published architecture.
# Upstream materials © 2026 Ant Group. See GROOVAMUSIC-LICENSE.txt and MODEL-LICENSE.txt.
"""Validation shared by the two independent clients. Budgets are bounds, never a promise."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

PRESETS = ("balanced", "reference", "cuda_graph", "cpu_int8")
DEVICES = ("auto", "cuda", "cpu")
MAX_SEED = (1 << 53) - 1  # JS number, including browser workflow round trips.
PROMPT = "Mandarin indie pop, warm clear lead vocal, upright piano, soft brushed drums, an intimate chorus"
LYRICS = """[verse]
晚风推开窗 把一页纸吹远
一盏小小的灯 停在河岸边
[chorus]
我把远方折成船 让它靠在你身边
等一场细雨落完 我们就遇见"""


def native_bf16(cuda):
    """Ask for hardware support without the emulation fallback on recent PyTorch."""
    try:
        return cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        # Older PyTorch did not expose the keyword and only reported native support.
        return cuda.is_bf16_supported() and cuda.get_device_capability()[0] >= 8


def resolve_runtime(device, acceleration):
    if device not in DEVICES or acceleration not in PRESETS:
        raise ValueError("GroovaMusic · 无效的运行设置 / invalid runtime settings")
    if acceleration == "cpu_int8":
        if device == "cuda":
            raise ValueError("CPU INT8 预览请选择 CPU 或 auto / select CPU or auto for INT8 preview")
        return "cpu"
    return device


def bounded_int(name, value, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} · 请输入整数 / integer {lo}–{hi}")
    return value


def bounded_float(name, value, lo, hi):
    if type(value) not in (float, int) or not lo <= value <= hi or not math.isfinite(value):
        raise ValueError(f"{name} · 范围 / range {lo}–{hi}")


@dataclass(frozen=True)
class Sampling:
    steps: int = 40
    cfg: float = 1.5
    abc_tokens: int = 3000
    temperature: float = 0.8
    top_p: float = 0.95
    chunk_seconds: int = 0  # 0 = normalize the whole song, no early playback

    def __post_init__(self):
        bounded_int("steps", self.steps, 2, 100)
        bounded_float("CFG", self.cfg, 0.0, 8.0)
        bounded_int("abc_tokens", self.abc_tokens, 1, 8192)
        bounded_float("temperature", self.temperature, 0.0, 2.0)
        bounded_float("top_p", self.top_p, 0.01, 1.0)
        bounded_int("chunk_seconds", self.chunk_seconds, 0, 30)


@dataclass(frozen=True)
class Request:
    style_prompt: str
    lyrics: str
    seed: int = 42
    cot: bool = False
    seconds: int = 0
    sampling: Sampling = Sampling()

    def __post_init__(self):
        if not isinstance(self.sampling, Sampling):
            raise ValueError("sampling · 需要 GroovaMusic 采样设置")
        for key, val in (("style_prompt", self.style_prompt), ("lyrics", self.lyrics)):
            if not isinstance(val, str) or len(val) > 32000 or "\0" in val:
                raise ValueError(f"{key} · 请输入有效文本 / valid text required")
        if not self.style_prompt.strip():
            raise ValueError("请填写曲风 / Style prompt required")
        if not self.lyrics.strip():
            raise ValueError("请填写分段歌词 / Please enter structured lyrics")
        if type(self.cot) is not bool:
            raise ValueError("cot · 需要开关 / expected boolean")
        bounded_int("seed", self.seed, 0, MAX_SEED)
        bounded_int("seconds", self.seconds, 0, 400)
        if self.seconds == 1:
            raise ValueError("时长上限最少 2 秒，或使用 0 自动 / choose 0 or 2–400 s")

    @property
    def patches(self):
        return (self.seconds * 25 // 4) if self.seconds else 2500

    def as_dict(self):
        return asdict(self)

    @classmethod
    def parse(cls, obj):
        if not isinstance(obj, dict):
            raise ValueError("GroovaMusic · expected an object")
        args = dict(obj)
        settings = args.pop("sampling", {})
        try:
            return cls(**args, sampling=Sampling(**settings))
        except TypeError as e:
            raise ValueError("GroovaMusic · 参数缺失或多余 / unexpected or missing field") from e

    def prefix(self, tokenizer, ids, limit=9000):
        style = tokenizer.encode(self.style_prompt).ids
        lyrics = tokenizer.encode(self.lyrics).ids
        # The checkpoint registers nine structural tags (including [verse] and
        # [chorus]) as special tokens. They are legitimate musical input.
        if any(t >= 151643 and not 151671 <= t <= 151679 for t in style + lyrics):
            raise ValueError("请删除模型的特殊控制符 / Do not include special tokens")
        prefix = [ids["style_start_token"], *style, ids["style_end_token"],
                  ids["lyrics_start_token"], *lyrics, ids["lyrics_end_token"]]
        need = len(prefix) + self.patches + 1 + (self.sampling.abc_tokens + 2 if self.cot else 0)
        if need > limit:
            raise ValueError(f"输入总长 {need}/{limit}，超出 {need - limit}。请缩短歌词、时长上限或 ABC 预算。"
                             f" / Over budget by {need - limit} tokens. Reduce lyrics, seconds or ABC.")
        return prefix
