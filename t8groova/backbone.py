# T8star implementation for GroovaMusic research, modified from the published architecture.
# Upstream materials © 2026 Ant Group. See GROOVAMUSIC-LICENSE.txt and MODEL-LICENSE.txt.
"""Frozen torch blocks for the three attention patterns in the Producer checkpoint."""
from __future__ import annotations

import math
import json
import torch
from safetensors import safe_open
from torch import nn
import torch.nn.functional as F

_HAS_GQA = "enable_gqa" in (F.scaled_dot_product_attention.__doc__ or "")


def frozen(t):
    return nn.Parameter(t, requires_grad=False)


class SequentialWeights:
    """Stream the pinned FP32 safetensors in offset order. Never map tensor payloads.

    safetensors validates the header before we allocate. The same CPU buffer
    feeds SHA-256 and conversion. All outputs own their storage independently.
    """
    def __init__(self, dtype):
        self.dtype = dtype
        self.values = {}
        self.loaded = False

    def read(self, file, consume):
        if self.values or self.loaded:
            raise ValueError("Unexpected repeated weight load")
        start = file.read(8)
        length = int.from_bytes(start, "little")
        if len(start) != 8 or not 0 < length <= 2 << 20:
            raise ValueError("Invalid Producer header size")
        header = file.read(length)
        if len(header) != length:
            raise ValueError("Truncated Producer header")
        consume(start)
        consume(header)
        info = json.loads(header)
        info.pop("__metadata__", None)
        with safe_open(file.name, framework="pt", device="cpu") as meta:
            if set(meta.keys()) != set(info):
                raise ValueError("Invalid tensor names")
            keys = sorted(info, key=lambda k: info[k]["data_offsets"][0])
            offset = 0
            for name in keys:
                entry = info[name]
                shape = meta.get_slice(name).get_shape()
                end = offset + math.prod(shape) * 4
                if (entry["dtype"] != "F32" or shape != entry["shape"]
                        or entry["data_offsets"] != [offset, end]):
                    raise ValueError("Expected contiguous FP32 parameters: " + name)
                offset = end

        block = memoryview(bytearray(8 << 20))
        for name in keys:
            shape = info[name]["shape"]
            count = math.prod(shape)
            dst = torch.empty(count, dtype=self.dtype, device="cpu")
            at = 0
            while at < count:
                n = min(count - at, len(block) // 4)
                payload = block[:n*4]
                if file.readinto(payload) != len(payload):
                    raise ValueError("Truncated Producer tensor: " + name)
                consume(payload)
                dst[at:at+n].copy_(torch.frombuffer(payload, dtype=torch.float32, count=n))
                at += n
            self.values[name] = dst.view(shape)
        if file.read(1):
            raise ValueError("Unexpected trailing Producer data")
        self.loaded = True

    def keys(self):
        return self.values.keys()

    def get_tensor(self, name):
        return self.values.pop(name)

    def close(self):
        self.values.clear()


class CPUPreviewLinear(nn.Module):
    """Approximate, CPU-only dynamic INT8. Quantize the repeated flow blocks only."""
    def __init__(self, op):
        super().__init__()
        try:
            if torch.backends.quantized.engine not in ("x86", "fbgemm", "onednn"):
                raise RuntimeError("no x86 quantized backend")
            fp = op.weight.detach().float()
            scales = fp.abs().amax(1).clamp_min_(1e-8).div_(127)
            weight = torch.quantize_per_channel(fp, scales, torch.zeros_like(scales, dtype=torch.int64),
                                                axis=0, dtype=torch.qint8)
            bias = op.bias.detach().float() if op.bias is not None else None
            self.packed = torch.ops.quantized.linear_prepack(weight, bias)
        except (AttributeError, TypeError, RuntimeError) as exc:
            raise RuntimeError("CPU INT8 不可用，请切换 balanced / CPU INT8 unavailable, use balanced") from exc

    def forward(self, x):
        if x.device.type != "cpu":
            raise ValueError("cpu_int8 requires CPU")
        return torch.ops.quantized.linear_dynamic(x.float(), self.packed, True).to(x.dtype)


class Reader:
    """Incremental safe tensor conversion. No second initialized copy of the network."""
    def __init__(self, handle, dtype, packed, linear=nn.Linear, progress=None, cpu_preview=False):
        self.handle = handle
        self.cpu_preview = cpu_preview
        self.remaining = set(handle.keys())
        self.count = len(self.remaining)
        self.dtype = dtype
        self.packed = packed
        self.linear_type = linear
        self.progress = progress

    def get(self, key):
        self.remaining.remove(key)
        value = self.handle.get_tensor(key)
        if not isinstance(self.handle, SequentialWeights):
            value = value.to(self.dtype, copy=True)
        if self.progress and len(self.remaining) % 8 == 0:
            self.progress("load", self.count - len(self.remaining), self.count)
        return value

    def linear(self, *names):
        def tensor(suffix):
            values = [self.get(p + suffix) for p in names]
            return values[0] if len(values) == 1 else torch.cat(values)
        weight = tensor(".weight")
        has_bias = names[0] + ".bias" in self.remaining
        op = self.linear_type(weight.shape[1], weight.shape[0], bias=has_bias,
                              device="meta", dtype=self.dtype)
        op.weight = frozen(weight)
        if has_bias:
            op.bias = frozen(tensor(".bias"))
        if self.cpu_preview and names[0].startswith("feat_decoder.estimator.decoder.layers."):
            return CPUPreviewLinear(op)
        return op

    def finish(self):
        if self.remaining:
            raise ValueError("Unexpected checkpoint keys: " + str(sorted(self.remaining)[:3]))


class Norm(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = frozen(weight)

    def forward(self, x):
        z = x.float()
        return self.weight * (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


def rotations(length, width, base, like, *, flow=False):
    # Qwen computes angles in FP32 from the cast frequency buffer. The flow
    # transformer instead stores the completed rotation table at inference dtype.
    freq = 1.0 / (base ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
    if not flow:
        freq = freq.to(like.dtype).float()
    angle = torch.outer(torch.arange(length, dtype=torch.float32), freq).repeat(1, 2)
    return angle.cos().to(like), angle.sin().to(like)


def rotate(x, pair, precise):
    if pair is None:
        return x
    a, b = pair
    v = x.float() if precise else x
    l, r = v.chunk(2, -1)
    return (v * a + torch.cat((-r, l), -1) * b).to(x.dtype)


class History:
    """A per-request KV buffer. Never retained on the cached weights."""
    def __init__(self, depth, length):
        self.capacity = length
        self.position = 0
        self.slots = [None] * depth

    def append(self, layer, k, v):
        end = self.position + k.shape[2]
        if end > self.capacity:
            raise ValueError("KV capacity exceeded")
        if self.slots[layer] is None:
            self.slots[layer] = k.new_empty(2, k.size(0), k.size(1), self.capacity, k.size(3))
        slot = self.slots[layer]
        slot[0, :, :, self.position:end].copy_(k)
        slot[1, :, :, self.position:end].copy_(v)
        return slot[0, :, :, :end], slot[1, :, :, :end]


class Block(nn.Module):
    def __init__(self, reader, name, heads, kv, flow):
        super().__init__()
        self.heads, self.kv, self.flow = heads, kv, flow
        self.pre = Norm(reader.get(name + ".input_layernorm.weight"))
        self.mid = Norm(reader.get(name + ".post_attention_layernorm.weight"))
        attn = name + ".self_attn."
        mlp = name + ".mlp."
        self.packed = reader.packed
        qkv = [attn + x + "_proj" for x in "qkv"]
        ff = [mlp + "gate_proj", mlp + "up_proj"]
        if self.packed:
            self.qkv = reader.linear(*qkv)
            self.gate_up = reader.linear(*ff)
        else:
            self.q, self.k, self.v = (reader.linear(n) for n in qkv)
            self.gate, self.up = (reader.linear(n) for n in ff)
        self.out = reader.linear(attn + "o_proj")
        self.down = reader.linear(mlp + "down_proj")

    def forward(self, x, pos, hist, index, mask):
        b, n, hidden = x.shape
        width = hidden // self.heads
        norm = self.pre(x)
        if self.packed:
            q, k, v = self.qkv(norm).split((hidden, width * self.kv, width * self.kv), -1)
        else:
            q, k, v = self.q(norm), self.k(norm), self.v(norm)
        q = rotate(q.view(b, n, self.heads, width).transpose(1, 2), pos, self.flow)
        k = rotate(k.view(b, n, self.kv, width).transpose(1, 2), pos, self.flow)
        v = v.view(b, n, self.kv, width).transpose(1, 2)
        if hist is not None:
            k, v = hist.append(index, k, v)
        causal = hist is not None and n > 1
        if self.kv != self.heads:
            # The native GQA fast path depends on the torch build. Repetition
            # remains useful on CPU and in older CUDA builds.
            if self.packed and q.is_cuda and _HAS_GQA:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            else:
                copies = self.heads // self.kv
                y = F.scaled_dot_product_attention(q, k.repeat_interleave(copies, 1),
                                                   v.repeat_interleave(copies, 1), is_causal=causal)
        else:
            y = F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous(),
                                               attn_mask=mask, is_causal=causal)
        x = x + self.out(y.transpose(1, 2).reshape(b, n, hidden))
        norm = self.mid(x)
        if self.packed:
            gate, up = self.gate_up(norm).chunk(2, -1)
        else:
            gate, up = self.gate(norm), self.up(norm)
        return x + self.down(F.silu(gate) * up)


class Stack(nn.Module):
    def __init__(self, reader, name, depth, heads, kv, *, flow=False):
        super().__init__()
        self.layers = nn.ModuleList(Block(reader, f"{name}.layers.{i}", heads, kv, flow)
                                    for i in range(depth))
        self.last = Norm(reader.get(name + ".norm.weight"))

    def forward(self, x, pos=None, hist=None, mask=None, masked_layers=0):
        if hist is not None and pos is not None:
            pos = tuple(t[hist.position:hist.position+x.shape[1]] for t in pos)
        for i, layer in enumerate(self.layers):
            x = layer(x, pos, hist, i, mask if i < masked_layers else None)
        if hist is not None:
            hist.position += x.size(1)
        return self.last(x)
