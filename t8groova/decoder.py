# T8star implementation for GroovaMusic research, modified from the published architecture.
# Upstream materials © 2026 Ant Group. See GROOVAMUSIC-LICENSE.txt and MODEL-LICENSE.txt.
"""Inference-only MSVAE synthesis. Fold weight normalization once on CPU."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open

from .backbone import frozen
from .checkpoint import VAE, VAE_CONFIG, read_json

RATE = 48000
FPS = 25
HOP = RATE // FPS
MARGIN = 2 * FPS


class Conv(nn.Module):
    def __init__(self, take, key, *, scale=1, dilation=1, bias=True):
        super().__init__()
        prefix = key + ".parametrizations.weight.original"
        magnitude, vector = take(prefix + "0"), take(prefix + "1")
        if hasattr(torch, "_weight_norm"):
            weight = torch._weight_norm(vector, magnitude, 0)
        else:
            weight = vector * (magnitude / vector.norm(dim=(1, 2), keepdim=True))
        self.weight = frozen(weight.contiguous())
        self.bias = frozen(take(key + ".bias")) if bias else None
        self.scale, self.dilation = scale, dilation
        self.padding = (weight.size(-1) - scale) * dilation // 2

    def forward(self, x):
        if self.scale > 1:
            return F.conv_transpose1d(x, self.weight, self.bias, self.scale, self.padding)
        return F.conv1d(x, self.weight, self.bias, padding=self.padding, dilation=self.dilation)


class Periodic(nn.Module):
    """Band-limited SnakeBeta using the two FIR kernels stored in the checkpoint."""
    def __init__(self, take, key):
        super().__init__()
        self.freq = frozen(take(key + ".act.alpha").exp().view(1, -1, 1))
        self.amplitude = frozen((take(key + ".act.beta").exp() + 1e-9).reciprocal().view(1, -1, 1))
        self.up = frozen(take(key + ".upsample.filter"))
        self.down = frozen(take(key + ".downsample.lowpass.filter"))

    def forward(self, x):
        c = x.size(1)
        hi = F.conv_transpose1d(F.pad(x, (5, 5), mode="replicate"),
                                self.up.expand(c, 1, -1), stride=2, groups=c)
        hi = hi[..., 15:-15] * 2
        hi = hi + self.amplitude * torch.sin(hi * self.freq).square()
        return F.conv1d(F.pad(hi, (5, 6), mode="replicate"),
                        self.down.expand(c, 1, -1), stride=2, groups=c)


class ResidualBank(nn.Module):
    def __init__(self, take, index, dilations):
        super().__init__()
        root = f"resblocks.{index}"
        self.blocks = nn.ModuleList(
            nn.Sequential(
                Periodic(take, f"{root}.activations.{2*j}"),
                Conv(take, f"{root}.convs1.{j}", dilation=d),
                Periodic(take, f"{root}.activations.{2*j+1}"),
                Conv(take, f"{root}.convs2.{j}"),
            ) for j, d in enumerate(dilations)
        )

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


class Decoder(nn.Module):
    def __init__(self, root):
        super().__init__()
        cfg = read_json(root / VAE_CONFIG)
        with safe_open(root / VAE, framework="pt", device="cpu") as f:
            keys = set(f.keys())

            def take(key):
                key = "decoder." + key
                keys.remove(key)
                # The released loader rounds the FP32 MSVAE through BF16 first.
                return f.get_tensor(key).bfloat16().float()

            self.pre = Conv(take, "conv_pre")
            self.stages = nn.ModuleList()
            banks = cfg["resblock_dilation_sizes"]
            for i, rate in enumerate(cfg["upsample_rates"]):
                up = Conv(take, f"ups.{i}.0", scale=rate)
                branches = nn.ModuleList(ResidualBank(take, i * len(banks) + j, ds)
                                         for j, ds in enumerate(banks))
                self.stages.append(nn.ModuleList([up, branches]))
            self.post = nn.Sequential(Periodic(take, "activation_post"),
                                      Conv(take, "conv_post", bias=False))
            if keys:
                raise ValueError("Unexpected MSVAE weights")

    def forward(self, z, check=None):
        x = self.pre(z.float())
        for up, banks in self.stages:
            if check:
                check()
            x = up(x)
            out = banks[0](x)
            for branch in banks[1:]:
                out.add_(branch(x))
            x = out / len(banks)
        y = self.post(x).clamp_(-1, 1)
        if y.shape != (1, 2, z.shape[-1] * HOP):
            raise ValueError(f"Unexpected MSVAE output shape {tuple(y.shape)}")
        return y


def decode_patches(patches, decoder, chunk_seconds, *, check=None, preview=None, on_decode=None):
    """Consume a bounded lookahead stream, retaining two seconds on each side.

    Non-streaming mode reproduces the reference 30 s window, 26 s stride.
    Decoded waveforms immediately leave the inference device in both modes.
    """
    pieces = []
    written = seen = start = 0
    stride = (chunk_seconds or 26) * FPS
    window = None
    # For a short non-streamed song the reference uses one untiled pass.
    pending = []

    def emit(end):
        nonlocal written, start, window
        left, right = max(written - MARGIN, 0), min(seen, end + MARGIN)
        if check:
            check()
        signal = decoder(window[..., left - start:right - start], check=check)
        chunk = signal[..., (written - left) * HOP:(end - left) * HOP].float().cpu().contiguous()
        if not torch.isfinite(chunk).all():
            raise ValueError("Non-finite audio / 音频中含无效数值")
        pieces.append(chunk)
        if preview and chunk_seconds:
            preview(chunk, end / FPS)
        written = end
        keep = max(end - MARGIN, 0)
        window = window[..., keep - start:].contiguous()
        start = keep

    for patch in patches:
        pending.append(patch)
        seen += patch.size(-1)
        if chunk_seconds and seen - written >= stride + MARGIN:
            window = torch.cat(([window] if window is not None else []) + pending, -1)
            pending.clear()
            emit(written + stride)
    if not seen:
        raise ValueError("No acoustic patches / 未生成音频")
    if on_decode:
        on_decode()
    if pending:
        window = torch.cat(([window] if window is not None else []) + pending, -1)
    if not chunk_seconds and seen <= 30 * FPS:
        stride = seen
    while written < seen:
        emit(min(written + stride, seen))
    wave = torch.cat(pieces, -1)
    peak = wave.abs().amax().item()
    if peak <= 1e-8:
        raise ValueError("Silent audio / 生成结果静音")
    if not chunk_seconds:
        wave.div_(peak)
    return wave
