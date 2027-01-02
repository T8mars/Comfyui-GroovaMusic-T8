"""Model selection and lifetime without opening a real device or serving ComfyUI."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import t8groova


class Runtime(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.roots = []
        self.mm = Mock()
        package = ModuleType("test_plugin")
        host = SimpleNamespace(models_dir=str(self.home), get_folder_paths=lambda _: self.roots,
                               add_model_folder_path=Mock())
        modules = {
            "test_plugin": package, "test_plugin.t8groova": t8groova,
            "test_plugin.t8groova.params": __import__("t8groova.params", fromlist=["params"]),
            "comfy": SimpleNamespace(model_management=self.mm), "comfy.model_management": self.mm,
            "comfy.utils": SimpleNamespace(ProgressBar=Mock()), "folder_paths": host,
        }
        filename = Path(__file__).resolve().parents[1] / "runtime.py"
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("test_plugin.runtime", filename)
            self.api = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.api)
        host.add_model_folder_path.assert_called_once_with("groovamusic", str(self.home / "GroovaMusic"))

    def test_directory_aliases_and_nested_versions(self):
        self.assertEqual(self.api.choices(), {"auto": self.home / "GroovaMusic"})
        root = self.home / "外部 模型"
        names = [root / "auto", root / "one", root / "one (2)", self.home / "other" / "one"]
        for folder in names:
            (folder / "groova").mkdir(parents=True)
        self.roots.extend([root, root / "one", self.home / "missing", names[3]])
        paths = self.api.choices()
        self.assertEqual(len(paths), len(names) + 1)
        self.assertEqual(paths["auto"], names[0].resolve())
        self.assertEqual({v for k, v in paths.items() if k != "auto"}, {n.resolve() for n in names})
        with self.assertRaises(ValueError):
            self.api.resolve("../../unregistered")

    def test_auto_skips_broken_first_directory_but_keeps_it_selectable(self):
        missing = self.home / "incomplete"
        ready = self.home / "complete"
        last = self.home / "other"
        for folder in (missing, ready, last):
            (folder / "groova").mkdir(parents=True)
            self.roots.append(folder)

        def verify_directory(folder):
            if folder == missing:
                raise ValueError("missing msvae")
            if folder == last:
                raise AssertionError("stop inspecting once a usable root has been found")

        with patch.object(self.api.checkpoint, "inspect", side_effect=verify_directory):
            self.assertEqual(self.api.resolve("auto"), ready.resolve())
            self.assertEqual(self.api.resolve("incomplete"), missing.resolve())
            self.assertEqual(self.api.resolve("other"), last.resolve())

    def test_misregistered_tensor_subfolder_is_diagnosable(self):
        wrong = self.home / "download" / "groova"
        wrong.mkdir(parents=True)
        (wrong / "model.safetensors").touch()
        self.roots.append(wrong)
        self.assertEqual(self.api.resolve("auto"), wrong.resolve())
        with self.assertRaisesRegex(ValueError, "parent"):
            self.api.checkpoint.inspect(self.api.resolve("auto"))

    def test_standalone_verification_uses_whole_progress_bar(self):
        progress = self.api.Progress(verify_only=True)
        progress("verify", 50, 100)
        progress.bar.update_absolute.assert_called_once_with(500, 1000)
        progress("verify", 100, 100)
        progress.bar.update_absolute.assert_called_with(1000, 1000)
        self.assertEqual(self.mm.throw_exception_if_processing_interrupted.call_count, 2)

    def test_one_handle_can_release_without_affecting_others(self):
        with patch.object(self.api.checkpoint, "inspect"):
            h = self.api.Handle(self.home, "cpu", "balanced")
        self.assertFalse(h.release())
        h.patcher = SimpleNamespace(load_device=SimpleNamespace(type="cpu"))
        self.assertTrue(h.release())
        self.assertFalse(h.release())
        self.mm.soft_empty_cache.assert_not_called()
        other = SimpleNamespace(load_device=SimpleNamespace(type="cuda"))
        handle = SimpleNamespace(load_device=SimpleNamespace(type="cuda"))
        h.patcher = handle
        self.assertTrue(h.release())
        self.mm.unload_model_and_clones.assert_called_once_with(handle)
        self.assertIs(self.mm.unload_model_and_clones.call_args.args[0], handle)
        self.assertIsNot(self.mm.unload_model_and_clones.call_args.args[0], other)
        self.mm.soft_empty_cache.assert_called_once_with()

    def test_release_on_interrupt_during_generation(self):
        with patch.object(self.api.checkpoint, "inspect"):
            h = self.api.Handle(self.home, "cpu", "cpu_int8")
        h.patcher = SimpleNamespace(load_device=SimpleNamespace(type="cpu"))
        h._prepare = Mock()
        h._prepare.return_value.generate.side_effect = InterruptedError("cancel")
        with self.assertRaises(InterruptedError):
            h.run(object())
        self.assertIsNone(h.patcher)
        self.assertIsNone(h.stamp)

    def test_interrupt_checked_even_on_throttled_progress(self):
        progress = self.api.Progress()
        progress("verify", 0, 1)
        progress("verify", 0, 1)
        progress("decode", 1, 1)
        self.assertEqual(self.mm.throw_exception_if_processing_interrupted.call_count, 3)
        progress.bar.update_absolute.assert_called_with(1000, 1000)
