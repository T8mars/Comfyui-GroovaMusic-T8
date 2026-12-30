# T8star implementation for GroovaMusic research, modified from the published architecture.
# Upstream materials © 2026 Ant Group. See GROOVAMUSIC-LICENSE.txt and MODEL-LICENSE.txt.
"""Continuous patch sampler. Fixed-shape attention and request-local caches."""
from __future__ import annotations

import math

import torch
from torch import nn

from .backbone import Stack, rotations, frozen


class Estimator(nn.Module):
    def __init__(self, reader, cfg):
        super().__init__()
        prefix = "feat_decoder.estimator."

        def mlp(key):
            return nn.Sequential(reader.linear(prefix + key + ".linear_1"),
                                 nn.SiLU(), reader.linear(prefix + key + ".linear_2"))

        self.time = mlp("time_mlp")
        self.delta = mlp("delta_time_mlp")
        self.input = reader.linear(prefix + "in_proj")
        self.context = reader.linear(prefix + "cond_proj")
        self.output = reader.linear(prefix + "out_proj")
        self.depth_mask = cfg["cond_free_layers"]
        self.stack = Stack(reader, prefix + "decoder", cfg["num_layers"],
                           cfg["num_heads"], cfg["num_heads"], flow=True)
        stats = cfg["cfm_config"]
        self.noise_amp = stats["history_noise_amax"]
        # Keep these two constants together as a leaf for ComfyUI offloading.
        values = [stats["history_noise_" + key] for key in ("mean", "std")]
        self.stats = nn.ParameterList([frozen(torch.tensor(values, dtype=reader.dtype).reshape(2, 1, 64, 1))])

    def forward(self, x, history, mu, time, pos, mask):
        # 2 conditioning rows + time + 16 history frames + 4 new frames.
        x = self.input(x.transpose(1, 2).contiguous())
        hist = self.context(history.transpose(1, 2).contiguous())
        tokens = torch.cat((mu.view(2, 2, -1), time[:, None], hist, x), 1)
        state = self.stack(tokens, pos, mask=mask, masked_layers=self.depth_mask)
        return self.output(state[:, -4:]).transpose(1, 2).contiguous()


class Replay:
    """Opt-in graph of the deterministic estimator only. No random ops in capture."""
    def __init__(self, op):
        self.op = op
        self.graph = None
        self.reason = ""
        self.calls = 0

    def __call__(self, *args):
        self.calls += 1
        if self.graph is None:
            if self.reason:
                return self.op(*args)
            if not args[0].is_cuda:
                self.reason = "CUDA Graph unavailable on CPU"
                return self.op(*args)
            try:
                with torch.cuda.device(args[0].device):
                    main = torch.cuda.current_stream()
                    side = torch.cuda.Stream()
                    side.wait_stream(main)
                    with torch.cuda.stream(side):
                        self.inputs = tuple(a.clone() for a in args)
                        for _ in range(3):
                            self.op(*self.inputs)
                    main.wait_stream(side)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=side):
                        self.output = self.op(*self.inputs)
                    self.graph = graph
            except (RuntimeError, AttributeError) as exc:
                self.reason = (str(exc) or "CUDA Graph unavailable").splitlines()[0][:180]
                self.inputs = ()
                return self.op(*args)
        for buf, source in zip(self.inputs, args):
            buf.copy_(source)
        self.graph.replay()
        # The solver retains the previous prediction in its momentum.
        return self.output.clone()


class Solver:
    def __init__(self, net, sampling, like, mode):
        self.net = net
        self.cfg = sampling.cfg
        self.steps = sampling.steps
        self.mode = mode
        pos = rotations(23, 96, 10000, like, flow=True)
        mask = torch.ones((23, 23), dtype=torch.bool, device=like.device)
        mask[:3, 3:19] = False
        mask[19:, 3:19] = False

        # Keep the graph and cached tensors request-local. A bound self.predict
        # would retain this solver and its device allocations until cyclic GC.
        def predict(signal, context, cond, time):
            return net(signal, context, cond, time, pos, mask)

        self.pred = Replay(predict) if mode == "cuda_graph" else predict
        self.mean, self.std = net.stats[0].float().unbind(0)
        times = torch.linspace(1, 0, self.steps + 1, device=like.device, dtype=like.dtype)
        times = times + ((times * (math.pi / 2)).cos() - 1 + times)
        self.times = []
        t = times[0]
        for next_t in times[1:].unbind():
            dt = t - next_t
            self.times.append((t, dt))
            t = t - dt
        self.bands = (torch.arange(768, device=like.device, dtype=like.dtype) *
                      (-math.log(10000) / 767)).exp()
        self.cache = {}

    def embedding(self, index, t):
        if index in self.cache:
            return self.cache[index]
        phase = (1000 * t.expand(2, 1)) * self.bands
        features = torch.cat([phase.sin(), phase.cos()], 1)
        if not hasattr(self, "zero") or self.mode == "reference":
            delta = torch.zeros_like(phase)
            self.zero = self.net.delta(torch.cat([delta.sin(), delta.cos()], 1))
        time = self.net.time(features) + self.zero
        if self.mode != "reference":
            self.cache[index] = time
        return time

    def __call__(self, cond, history, valid, generator, check):
        signal = torch.randn((1, 64, 4), generator=generator, device=cond.device, dtype=cond.dtype)
        noise = torch.randn(history.shape, generator=generator, device=cond.device, dtype=cond.dtype)
        history32 = history.float()
        paired = torch.cat((cond, torch.zeros_like(cond)))
        momentum = 0.0
        # The initial zero-velocity interval requires no transformer calls.
        skip = max(1, int((self.steps + 1) * 0.04))
        for index in range(skip, self.steps):
            if check and (index - skip) % 4 == 0:
                check()
            t, dt = self.times[index]
            amount = self.net.noise_amp * t.float().clamp(0, 1)
            noisy = history32 + ((1 - amount.square()).sqrt() - 1) * (history32 - self.mean)
            noisy = noisy + amount * self.std * noise.float()
            noisy = torch.where(valid, noisy, 0.0).to(signal.dtype)
            yes, no = self.pred(signal.repeat(2, 1, 1), noisy.repeat(2, 1, 1), paired,
                                self.embedding(index, t)).chunk(2, 0)
            if index < self.steps // 2:
                scale = (yes * no).flatten(1).sum(1) / (no.square().flatten(1).sum(1) + 1e-8)
                baseline = no * scale.view(1, 1, 1)
                velocity = baseline + self.cfg * (yes - baseline)
            else:
                momentum = (yes - no) + (-0.5) * momentum
                normal = yes.float()
                normal = normal / (normal.norm(dim=(1, 2), keepdim=True) + 1e-8)
                parallel = (momentum.float() * normal).sum((1, 2), keepdim=True) * normal
                velocity = yes + (self.cfg - 1.0) * (momentum.float() - parallel).to(yes.dtype)
            signal = signal - dt * velocity
        return signal
