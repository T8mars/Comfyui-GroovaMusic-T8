# T8star implementation for GroovaMusic research, modified from the published architecture.
# Upstream materials © 2026 Ant Group. See GROOVAMUSIC-LICENSE.txt and MODEL-LICENSE.txt.
"""Local, single-song inference. All mutable generation state belongs to one call."""
from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path

import torch
from torch import nn
from tokenizers import Tokenizer

from .backbone import History, Reader, SequentialWeights, Stack, frozen, rotations
from .checkpoint import FILES, NET, REVISION, identity, inspect, read_json, verified_tokenizer
from .decoder import Decoder, RATE, decode_patches
from .flow import Estimator, Solver
from .params import PRESETS, Request, native_bf16


def _progress(*_):
    pass


def _check():
    pass


def choose_device(key):
    if key not in ("cuda", "cpu", "auto"):
        raise ValueError("Unknown device")
    if key == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if key == "cuda":
        raise RuntimeError("CUDA 不可用 / CUDA unavailable")
    return torch.device("cpu")


def dtype_for(device):
    if device.type == "cuda":
        with torch.cuda.device(device):
            if not native_bf16(torch.cuda):
                raise RuntimeError("当前显卡不支持 BF16 / BF16 GPU required. Select CPU for diagnostics.")
    elif device.type != "cpu":
        raise RuntimeError("GroovaMusic · 请选择 NVIDIA CUDA 或 CPU / unsupported device")
    return torch.bfloat16


class Producer(nn.Module):
    def __init__(self, root, mode="balanced", *, progress=_progress, linear=nn.Linear,
                 dtype=torch.bfloat16, receipt=None, request=None):
        super().__init__()
        if mode not in PRESETS:
            raise ValueError(f"Unsupported acceleration: {mode}")
        self.mode = mode
        root = Path(root).resolve()
        stamp = identity(root)
        self.manifest = inspect(root)
        self.tokenizer = Tokenizer.from_buffer(verified_tokenizer(root))
        self.ids = read_json(root / "groova/tokenizer_config.json")["groova_special_tokens"]
        if request is not None:
            request.prefix(self.tokenizer, self.ids, self.manifest["context"])
        with closing(SequentialWeights(dtype)) as handle:
            self.manifest = inspect(root, deep=True, progress=progress, receipt=receipt, main_reader=handle.read)
            if not handle.loaded:
                with (root / NET).open("rb") as stream:
                    def tick(_):
                        progress("load", stream.tell() * 8, FILES[NET][0] * 10)

                    handle.read(stream, tick)
            if identity(root) != stamp:
                raise ValueError("模型在加载时有变动 / Model changed during loading")
            cfg = read_json(root / "groova/config.json")
            def assembly(stage, i, n):
                progress(stage, n * 8 + i * 2, n * 10)

            r = Reader(handle, dtype, mode != "reference", linear=linear, progress=assembly,
                       cpu_preview=mode == "cpu_int8")
            self.embed = nn.Embedding.from_pretrained(r.get("base_lm._model.embed_tokens.weight"))
            self.abc_head = r.linear("abc_head")
            self.language = Stack(r, "base_lm._model", 28, 12, 2)
            self.residual = Stack(r, "residual_lm._model", 8, 12, 2)
            self.encoder = Stack(r, "feat_encoder.encoder", 12, 16, 16)
            self.anchor = nn.ParameterList([frozen(r.get("feat_encoder.special_token").reshape(1, 1, -1))])
            self.features = r.linear("feat_encoder.in_proj")
            self.project = r.linear("enc_to_lm_proj")
            self.flow = Estimator(r, cfg["dit_config"])
            self.quant_in = r.linear("fsq_layer.in_proj")
            self.quant_out = r.linear("fsq_layer.out_proj")
            self.fuse = r.linear("fusion_concat_proj")
            self.lm_proj = r.linear("lm_to_dit_proj")
            self.res_proj = r.linear("res_to_dit_proj")
            self.stop = nn.Sequential(r.linear("stop_proj"), nn.SiLU(), r.linear("stop_head"))
            r.finish()
        self.decoder = Decoder(root)
        if identity(root) != stamp:
            raise ValueError("加载时模型已更改，请重新运行 / Checkpoint changed, retry")
        self.eval()
        progress("load", 1, 1)

    def score(self, req, prefix, rope, rng, progress, check):
        opt = req.sampling
        limit = opt.abc_tokens
        dev = self.embed.weight.device
        kv = History(28, len(prefix) + 1 + limit)
        sequence = torch.tensor([prefix + [self.ids["abc_start_token"]]], device=dev)
        end = self.ids["abc_end_token"]
        tokens = []
        for i in range(limit):
            check()
            hidden = self.language(self.embed(sequence), rope, kv)
            logits = self.abc_head(hidden[:, -1]).float()
            end_score = logits[:, end].clone()
            logits[:, 151643:] = -torch.inf
            if i:
                logits[:, end] = end_score
            if opt.temperature == 0:
                sequence = logits.argmax(1, keepdim=True)
            else:
                ordered, indices = (logits / opt.temperature).sort(descending=True)
                reject = ordered.softmax(-1).cumsum(-1) > opt.top_p
                ordered[:, 1:].masked_fill_(reject[:, :-1], -torch.inf)
                choice = torch.multinomial(ordered.softmax(-1), 1, generator=rng)
                sequence = indices.gather(1, choice)
            value = sequence.item()
            if value == end:
                break
            tokens.append(value)
            progress("abc", len(tokens), limit)
        return tokens

    def acoustic(self, tokens, req, rope, generator, solver, info, progress, check):
        dev = self.embed.weight.device
        capacity = len(tokens) + req.patches
        mem, mem2 = History(28, capacity), History(8, capacity)
        text = self.embed(torch.tensor([tokens], dtype=torch.long, device=dev))
        states = self.language(text, rope, mem)
        combined = self.fuse(torch.cat((states, torch.zeros_like(states)), -1))
        side = self.residual(combined, hist=mem2)[:, -1]
        main = states[:, -1]
        context = main.new_zeros((1, 64, 16))
        valid = torch.zeros((1, 1, 16), device=dev, dtype=torch.bool)
        enc_pos = rotations(5, 64, 10000, main)
        for i in range(req.patches):
            check()
            conditioning = torch.cat([self.lm_proj(main), self.res_proj(side)], 1)
            patch = solver(conditioning, context, valid, generator, check)
            progress("audio", i + 1, req.patches)
            info["patches"] = i + 1
            yield patch
            if i > 10 and self.stop(main).argmax(-1).item() == 1:
                info["stop_reason"] = "natural"
                break
            if i + 1 == req.patches:
                break
            z = self.features(patch.transpose(1, 2))
            encoded = self.encoder(torch.cat([self.anchor[0], z], 1), enc_pos)
            embedding = self.project(encoded[:, :1])
            context = torch.cat([context[..., 4:], patch], -1)
            valid[..., -min(16, 4 * (i + 1)):] = True
            current = self.language(embedding, rope, mem)
            code = (self.quant_in(current).tanh() * 9).round() / 9
            main = self.quant_out(code)[:, -1]
            mixed = self.fuse(torch.cat([main[:, None], embedding], -1))
            side = self.residual(mixed, hist=mem2)[:, -1]

    @torch.inference_mode()
    def generate(self, req: Request, *, progress=_progress, check=_check, preview=None):
        start = time.monotonic()
        check()
        prefix = req.prefix(self.tokenizer, self.ids, self.manifest["context"])
        like = self.embed.weight
        rng = torch.Generator(device=like.device).manual_seed(req.seed)
        rope = rotations(self.manifest["context"], 128, 1000000, like)
        info = dict(engine="groovamusic", model_revision=REVISION, seed=req.seed, abc="",
                    abc_truncated=False, abc_tokens=0, stop_reason="limit", sample_rate=RATE,
                    channels=2, mode=self.mode, device=str(like.device), license=self.manifest["license"])
        if req.cot:
            progress("abc", 0, req.sampling.abc_tokens)
            score = self.score(req, prefix, rope, rng, progress, check)
            info.update(abc=self.tokenizer.decode(score), abc_tokens=len(score),
                        abc_truncated=len(score) == req.sampling.abc_tokens)
            prefix.extend([self.ids["abc_start_token"], *score, self.ids["abc_end_token"]])
        prefix.append(self.ids["audio_start_token"])
        progress("audio", 0, req.patches)
        mode = self.mode
        if mode == "cuda_graph" and (not like.is_cuda or any(
                p.device != like.device for p in self.flow.parameters())):
            mode = "balanced"
            info["fallback"] = "CUDA Graph requires all flow weights on one CUDA device"
        solver = Solver(self.flow, req.sampling, like, mode)
        patches = self.acoustic(prefix, req, rope, rng, solver, info, progress, check)
        with closing(patches):
            waveform = decode_patches(patches, self.decoder, req.sampling.chunk_seconds, check=check,
                                      preview=preview, on_decode=lambda: progress("decode", 0, 1))
        if mode == "cuda_graph" and solver.pred.reason:
            info["fallback"] = solver.pred.reason
            mode = "balanced"
        info["effective_mode"] = mode
        if mode == "cpu_int8":
            info["precision"] = "CPU INT8 preview · flow projection weights and activations only"
            info["approximate"] = True
        check()
        progress("decode", 1, 1)
        info.update(seconds=waveform.shape[-1] / RATE, elapsed=time.monotonic() - start)
        return waveform, info
