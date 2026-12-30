"""Tiny synthetic CPU tests. No checkpoint or ComfyUI installation is required."""
import unittest
import hashlib
import tempfile
from pathlib import Path
from safetensors.torch import save_file
import weakref
from unittest.mock import Mock

import torch

from t8groova.backbone import CPUPreviewLinear, History, Reader, SequentialWeights, Stack, rotations
from t8groova.decoder import HOP, decode_patches
from t8groova.flow import Replay, Solver
from t8groova.params import Sampling


class SyntheticWeights(dict):
    def get_tensor(self, name):
        return self[name]


def tiny_network(packed):
    vals = SyntheticWeights()
    rng = torch.Generator(device="cpu").manual_seed(73)

    def add(name, *shape):
        vals["net." + name] = torch.randn(shape, generator=rng) * 0.15

    for i in range(2):
        layer = f"layers.{i}."
        for name, size in zip("qkv", [32, 16, 16]):
            add(layer + f"self_attn.{name}_proj.weight", size, 32)
            add(layer + f"self_attn.{name}_proj.bias", size)
        add(layer + "self_attn.o_proj.weight", 32, 32)
        add(layer + "input_layernorm.weight", 32)
        add(layer + "post_attention_layernorm.weight", 32)
        add(layer + "mlp.gate_proj.weight", 48, 32)
        add(layer + "mlp.up_proj.weight", 48, 32)
        add(layer + "mlp.down_proj.weight", 32, 48)
    add("norm.weight", 32)
    reader = Reader(vals, torch.float32, packed)
    net = Stack(reader, "net", 2, 4, 2)
    reader.finish()
    return net


class Inference(unittest.TestCase):
    def test_projection_packing_and_incremental_prefill(self):
        text = torch.linspace(-0.4, 0.6, 7*32).reshape(1, 7, 32)
        pos = rotations(7, 8, 10000, text)
        ref = tiny_network(False)
        fast = tiny_network(True)
        expected = ref(text, pos, History(2, 7))
        torch.testing.assert_close(fast(text, pos, History(2, 7)), expected)
        history = History(2, 7)
        chunks = [fast(text[:, :4], pos, history)]
        for at in range(4, 7):
            chunks.append(fast(text[:, at:at+1], pos, history))
        torch.testing.assert_close(torch.cat(chunks, dim=1), expected)
        self.assertEqual(history.position, 7)
        self.assertFalse(any(p.requires_grad for p in fast.parameters()))
        with self.assertRaisesRegex(ValueError, "capacity"):
            history.append(0, torch.ones(1, 2, 1, 8), torch.ones(1, 2, 1, 8))

    def test_sequential_weights_single_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "weights.safetensors"
            tensors = {"b": torch.arange((1 << 21) + 1, dtype=torch.float32),
                       "a": torch.linspace(-2, 3, 160).view(8, 20)}
            save_file(tensors, path)
            handle = SequentialWeights(torch.bfloat16)
            digest = hashlib.sha256()
            with path.open("rb") as f:
                handle.read(f, digest.update)
            self.assertEqual(digest.digest(), hashlib.sha256(path.read_bytes()).digest())
            reader = Reader(handle, torch.bfloat16, False)
            for key in ("b", "a"):
                self.assertTrue(torch.equal(reader.get(key), tensors[key].bfloat16()))
            reader.finish()
            self.assertEqual(len(handle.keys()), 0)
            save_file({"wrong": torch.zeros(4, dtype=torch.float16)}, path)
            with path.open("rb") as f, self.assertRaisesRegex(ValueError, "FP32"):
                SequentialWeights(torch.bfloat16).read(f, digest.update)

    def test_only_flow_stack_is_quantized(self):
        if torch.backends.quantized.engine not in ("x86", "fbgemm", "onednn"):
            self.skipTest("optional CPU INT8 backend unavailable")
        a = "feat_decoder.estimator.decoder.layers.0.q_proj"
        b = "base_lm._model.layers.0.q_proj"
        w = torch.linspace(-1, 1, 32 * 64).view(32, 64)
        r = Reader(SyntheticWeights({a + ".weight":w, b + ".weight":w}),
                   torch.bfloat16, True, cpu_preview=True)
        quantized, regular = r.linear(a), r.linear(b)
        r.finish()
        self.assertIsInstance(quantized, CPUPreviewLinear)
        self.assertIsInstance(regular, torch.nn.Linear)
        x = torch.full((2, 23, 64), 0.5, dtype=torch.bfloat16)
        y = quantized(x)
        self.assertEqual(y.dtype, x.dtype)
        self.assertEqual(tuple(y.shape), (2, 23, 32))
        self.assertGreater(float(torch.nn.functional.cosine_similarity(
            regular(x).float().flatten(), y.float().flatten(), dim=0)), 0.99)

    def test_cpu_replay_fallback(self):
        op = Mock(side_effect=lambda x: 2*x)
        replay = Replay(op)
        x = torch.ones(1)
        self.assertEqual(float(replay(x)), 2.0)
        self.assertIn("CPU", replay.reason)
        self.assertEqual(float(replay(x)), 2.0)
        self.assertEqual(op.call_count, 2)

    def test_graph_solver_does_not_retain_model(self):
        net = Mock(stats=[torch.zeros(2, 1, 64, 1)])
        solver = Solver(net, Sampling(steps=2), torch.zeros(1), "cuda_graph")
        live = weakref.ref(solver)
        del solver
        self.assertIsNone(live())

    def test_sampler_cache_no_rng_leak(self):
        class Flow:
            stats = [torch.zeros(2, 1, 64, 1)]
            noise_amp = 0.8

            def __init__(self):
                self.time = Mock(side_effect=lambda x: x[:, :1])
                self.delta = Mock(side_effect=lambda x: x[:, :1])

            def __call__(self, signal, context, cond, time, pos, mask):
                return signal * 0.1 + time.unsqueeze(-1) + cond.unsqueeze(-1) + context[..., -4:]

        rng_before = torch.random.get_rng_state()
        results = []
        for mode in ("balanced", "reference"):
            net = Flow()
            solver = Solver(net, Sampling(steps=8), torch.zeros(1), mode)
            rng = torch.Generator(device="cpu").manual_seed(1)
            for i in range(2):
                results.append(solver(torch.ones(1, 1), torch.zeros(1, 64, 16),
                                      torch.ones(1, 1, 16, dtype=torch.bool), rng, lambda: None))
            self.assertEqual(net.time.call_count, 7 if mode == "balanced" else 14)
            self.assertEqual(net.delta.call_count, 1 if mode == "balanced" else 14)
        torch.testing.assert_close(results[0], results[2])
        torch.testing.assert_close(results[1], results[3])
        self.assertFalse(torch.equal(results[0], results[1]))
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))

    def test_chunk_boundaries_and_gain(self):
        def decode(x, check):
            return x.expand(1, 2, -1).repeat_interleave(HOP, dim=-1)

        for count in (1, 7, 19, 24, 187, 188, 412):
            values = torch.linspace(-0.25, 0.5, count*4).view(1, 1, -1)
            expected = decode(values, None)
            for chunk in (0, 1, 3, 10, 30):
                with self.subTest(count=count, chunk=chunk):
                    preview = []
                    wave = decode_patches(values.split(4, dim=-1), decode, chunk,
                                          preview=lambda x, end: preview.append((x, end)))
                    self.assertEqual(wave.device.type, "cpu")
                    self.assertEqual(wave.dtype, torch.float32)
                    if chunk:
                        self.assertTrue(torch.equal(wave, expected))
                        self.assertTrue(torch.equal(wave, torch.cat([x for x, _ in preview], -1)))
                        self.assertAlmostEqual(preview[-1][1], count*0.16)
                    else:
                        self.assertEqual(len(preview), 0)
                        self.assertTrue(torch.equal(wave, expected/expected.abs().max()))

    def test_invalid_or_interrupted_audio(self):
        def decode(x, check):
            return x
        for x in ([], [torch.zeros(1, 2, 4)], [torch.full((1, 2, 4), float("nan"))]):
            with self.assertRaises(ValueError):
                decode_patches(x, decode, 0)
        with self.assertRaises(InterruptedError):
            decode_patches([torch.ones(1, 2, 4)], decode, 1, check=Mock(side_effect=InterruptedError()))
