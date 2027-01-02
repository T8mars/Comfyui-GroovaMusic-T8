"""Run from the repository root with python -m unittest discover -s tests."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from t8groova import checkpoint as ck
from t8groova.params import MAX_SEED, Request, Sampling, native_bf16, resolve_runtime


TOKENS = {name + "_" + side + "_token": i + 151650 for i, (name, side) in enumerate(
    [(n, s) for n in ("style", "lyrics", "abc", "audio") for s in ("start", "end")])}


class Inputs(unittest.TestCase):
    def test_tokenizer_checked_before_parsing(self):
        name = "groova/tokenizer.json"
        data = b'{"ok":true}\n'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(ck.FILES, {
                name: (len(data), hashlib.sha256(data).hexdigest())}):
            p = Path(tmp) / name
            p.parent.mkdir()
            p.write_bytes(data.replace(b"\n", b"\r\n"))
            self.assertEqual(ck.verified_tokenizer(tmp), data)
            p.write_bytes(data.replace(b"ok", b"no"))
            with self.assertRaisesRegex(ValueError, "tokenizer.json"):
                ck.verified_tokenizer(tmp)

    def test_roundtrip(self):
        r = Request("pop", "[verse]\n小船", MAX_SEED, True, 180, Sampling(32, 1.0, 40, 0.0, 1.0, 10))
        self.assertEqual(r, Request.parse(r.as_dict()))
        self.assertEqual(r.patches, 1125)
        self.assertEqual(Request("a", "b").patches, 2500)
        self.assertEqual(Request("a", "b", seconds=2).patches, 12)

    def test_bf16_probe_without_a_gpu(self):
        emulated = SimpleNamespace(is_bf16_supported=lambda including_emulation=True: including_emulation)
        self.assertFalse(native_bf16(emulated))
        legacy = SimpleNamespace(is_bf16_supported=lambda: True, get_device_capability=lambda: (7, 5))
        self.assertFalse(native_bf16(legacy))
        legacy.get_device_capability = lambda: (8, 0)
        self.assertTrue(native_bf16(legacy))

    def test_preview_device_policy(self):
        self.assertEqual(resolve_runtime("auto", "cpu_int8"), "cpu")
        self.assertEqual(resolve_runtime("auto", "balanced"), "auto")
        self.assertEqual(resolve_runtime("cpu", "cuda_graph"), "cpu")
        with self.assertRaises(ValueError):
            resolve_runtime("cuda", "cpu_int8")
        with self.assertRaises(ValueError):
            resolve_runtime("unknown", "balanced")

    def test_bad_arguments(self):
        for kw in ({"style_prompt": ""}, {"lyrics": "\n "}, {"seconds": 1}, {"seconds": -1},
                   {"seconds": 401}, {"seed": MAX_SEED + 1}, {"seed": False}, {"seed": 1.5},
                   {"seed": -1}, {"lyrics": "a\0b"}, {"cot": "false"}, {"cot": 1}, {"unknown": 1},
                   {"sampling": []}, {"sampling": {"arbitrary": "foo"}}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Request.parse({"style_prompt": "a", "lyrics": "b", **kw})
        for kw in ({"cfg": float("nan")}, {"steps": 1}, {"steps": True}, {"steps": 101},
                   {"abc_tokens": 0}, {"abc_tokens": 8193}, {"temperature": float("inf")},
                   {"top_p": 0}, {"cfg": -1}, {"chunk_seconds": 31}, {"chunk_seconds": 0.5}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Sampling(**kw)

    def test_exact_budget(self):
        t = SimpleNamespace(encode=lambda x: SimpleNamespace(ids=[1]*len(x)))
        for cot in [True, False]:
            r = Request("ab", "cd", cot=cot, seconds=180)
            limit = 8 + 1125 + 1 + 3002 * int(cot)
            self.assertEqual(len(r.prefix(t, TOKENS, limit)), 8)
            with self.assertRaisesRegex(ValueError, "by 1"):
                r.prefix(t, TOKENS, limit-1)
        t.encode = lambda x: SimpleNamespace(ids=list(range(151671, 151680)))
        self.assertEqual(len(r.prefix(t, TOKENS)), 22)
        t.encode = lambda x: SimpleNamespace(ids=[151643])
        with self.assertRaisesRegex(ValueError, "special tokens"):
            r.prefix(t, TOKENS)

    def test_workflows(self):
        root = Path(__file__).resolve().parents[1]
        for lang in ("zh", "en"):
            files = sorted((root / "example_workflows").glob(f"*-{lang.upper()}-*.json"))
            self.assertEqual(len(files), 5)
            for path in files:
                graph = json.loads(path.read_text(encoding="utf8"))
                nodes = {n["id"]: n for n in graph["nodes"]}
                for idx, src, slot, dst, pin, typ in graph["links"]:
                    self.assertEqual(nodes[dst]["inputs"][pin]["link"], idx)
                    self.assertIn(idx, nodes[src]["outputs"][slot]["links"])
                    self.assertEqual(nodes[src]["outputs"][slot]["type"], typ)
                for n in nodes.values():
                    if n["type"] == "T8GroovaGenerate":
                        style, words, seed, control, cot, seconds = n["widgets_values"]
                        self.assertEqual(control, "fixed")
                        Request(style, words, seed, cot, seconds)
                    if n["type"] == "T8GroovaSampling":
                        Sampling(*n["widgets_values"])
        api = json.loads((root / "docs/api/minimal.json").read_text(encoding="utf8"))
        self.assertEqual(api["3"]["inputs"]["audio"], api["4"]["inputs"]["audio"])

    def test_shared_comparison_and_visible_release(self):
        graphs = Path(__file__).resolve().parents[1] / "example_workflows"
        for path in graphs.glob("*.json"):
            graph = json.loads(path.read_text(encoding="utf8"))
            nodes = {n["id"]: n for n in graph["nodes"]}
            links = {idx: (src, slot, dst, pin) for idx, src, slot, dst, pin, _ in graph["links"]}
            scale = graph["extra"]["ds"]["scale"]
            dx, dy = graph["extra"]["ds"]["offset"]
            self.assertGreaterEqual(scale, 0.65)
            for node in nodes.values():
                x, y = node["pos"]
                width, height = node["size"]
                self.assertGreater((x + dx) * scale, 55)
                self.assertGreater((y + dy - 30) * scale, 90)
                self.assertLess((x + dx + width) * scale, 1020)
                self.assertLess((y + dy + height) * scale, 715)
                self.assertEqual(len(node["inputs"]), len({i["name"] for i in node["inputs"]}))
                for pin, socket in enumerate(node["inputs"]):
                    if socket["link"]:
                        self.assertEqual(links[socket["link"]][2:], (node["id"], pin))
            if path.name.startswith("03-"):
                a, b = sorted((n for n in nodes.values() if n["type"] == "T8GroovaGenerate"),
                              key=lambda n: n["widgets_values"][4])
                def source(n, name):
                    return links[next(i["link"] for i in n["inputs"] if i["name"] == name)][:2]
                self.assertFalse(a["widgets_values"][4])
                self.assertTrue(b["widgets_values"][4])
                self.assertEqual(source(a, "model"), source(b, "model"))
                self.assertEqual(source(b, "seed"), (a["id"], 2))
                for field in ("style_prompt", "lyrics"):
                    self.assertEqual(source(a, field), source(b, field))
                    self.assertEqual(nodes[source(a, field)[0]]["type"], "PrimitiveStringMultiline")
                self.assertNotEqual(source(a, "style_prompt"), source(a, "lyrics"))
            if path.name.startswith("04-"):
                release, = (n for n in nodes.values() if n["type"] == "T8GroovaRelease")
                self.assertTrue(release["inputs"][1]["link"])
                wire, = release["outputs"][0]["links"]
                self.assertEqual(nodes[links[wire][2]]["type"], "PreviewAny")

    def test_health_check_and_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "模型 library" / "groova"
            receipt = Path(tmp) / "user" / "receipt"
            entries = {"config.json": dict(model_type="groovamusic", sampling_rate=48000, audio_channels=2),
                       "groova/config.json": dict(patch_size=4, feat_dim=64, max_length=9000),
                       "groova/tokenizer_config.json": dict(groova_special_tokens=TOKENS)}
            files = {}
            for k in ck.FILES:
                b = json.dumps(entries.get(k, {})).encode().ljust(500)
                files[k] = (len(b), hashlib.sha256(b).hexdigest())
                where = root / k
                where.parent.mkdir(exist_ok=True, parents=True)
                where.write_bytes(b)
            with patch.object(ck, "FILES", files), patch.object(ck, "_VERIFIED", set()):
                self.assertFalse(ck.inspect(root)["sha256_verified"])
                with self.assertRaisesRegex(ValueError, "parent"):
                    ck.inspect(root / "groova")
                self.assertTrue(ck.inspect(root, deep=True, receipt=receipt)["sha256_verified"])
                ck._VERIFIED.clear()
                with patch.object(ck, "_verify", wraps=ck._verify) as verify:
                    ck.inspect(root, deep=True, receipt=receipt)
                    verify.assert_not_called()
                    ck.inspect(root, deep=True, receipt=receipt, force=True)
                    verify.assert_called_once()
                (root / ck.NET).write_bytes(b"x"*500)
                with self.assertRaisesRegex(ValueError, "checksum"):
                    ck.inspect(root, deep=True, receipt=receipt)
                (root / ck.NET).write_bytes(b"version https://git-lfs.github.com/spec/v1")
                (root / ck.VAE).unlink()
                with self.assertRaisesRegex(ValueError, "Git LFS"):
                    ck.inspect(root)
                with self.assertRaisesRegex(ValueError, "msvae/model"):
                    ck.inspect(root)
