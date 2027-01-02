"""Model lifetime belongs to the ComfyUI graph. No services, subprocesses or import hooks."""
from __future__ import annotations

import gc
import threading
import time
from pathlib import Path

import folder_paths
import comfy.model_management as mm
from comfy.utils import ProgressBar

from .t8groova import checkpoint
from .t8groova.params import resolve_runtime

CATEGORY = "groovamusic"
DEFAULT = Path(folder_paths.models_dir) / "GroovaMusic"
folder_paths.add_model_folder_path(CATEGORY, str(DEFAULT))


def choices():
    result, seen = {}, set()
    roots = folder_paths.get_folder_paths(CATEGORY)
    for raw in roots:
        try:
            path = Path(raw).expanduser()
            children = sorted(path.iterdir(), key=lambda f: f.name.casefold()) if path.is_dir() else []
        except (OSError, RuntimeError):
            continue
        for p in [path] + children:
            try:
                if not p.is_dir():
                    continue
                # Keep an explicitly registered tensor subfolder visible so the
                # check node can point at its parent instead of an unrelated path.
                misplaced = (p == path and p.name.lower() in ("groova", "msvae")
                             and (p / "model.safetensors").is_file())
                if not misplaced and not any((p / d).is_dir() for d in ("groova", "msvae")):
                    continue
                key = p.resolve()
                if key in seen:
                    continue
                seen.add(key)
                name = p.name or "GroovaMusic"
                label = name
                suffix = 1
                while label == "auto" or label in result:
                    suffix += 1
                    label = f"{name} ({suffix})"
                result[label] = key
            except (OSError, RuntimeError):
                continue
    return {"auto": next(iter(result.values()), DEFAULT), **result}


def resolve(name):
    paths = choices()
    if name not in paths:
        raise ValueError("请选择已注册的模型目录 / Select a registered GroovaMusic directory")
    if name == "auto" and len(paths) > 2:
        # Preserve registration order and never read weight contents here.
        # Keep explicit selections exact, including broken ones for diagnostics.
        for label, path in paths.items():
            if label == "auto":
                continue
            try:
                checkpoint.inspect(path)
            except (ValueError, OSError, RuntimeError):
                continue
            return path
    return paths[name]


class Progress:
    def __init__(self, *, verify_only=False):
        self.verify_only = verify_only
        self.bar = ProgressBar(1000)
        self.last, self.at = -1, 0.0

    def __call__(self, stage, current, total):
        mm.throw_exception_if_processing_interrupted()
        start, width = {"verify": (0, 1000 if self.verify_only else 60), "load": (60, 90), "abc": (150, 160),
                        "audio": (310, 640), "decode": (950, 50)}[stage]
        step = start + min(width, int(width * current / max(1, total)))
        now = time.monotonic()
        if step > self.last and (now - self.at >= 0.12 or step == 1000):
            self.bar.update_absolute(step, 1000)
            self.last, self.at = step, now


class Handle:
    """Lazy loading avoids pinning a model for a workflow that only checks files."""
    def __init__(self, directory, device, acceleration):
        self.directory = directory
        self.device = resolve_runtime(device, acceleration)
        self.mode = acceleration
        self.patcher = None
        self.stamp = None
        self.lock = threading.RLock()
        checkpoint.inspect(directory)

    def _prepare(self, progress, request):
        import torch
        import comfy.ops
        from comfy.model_patcher import ModelPatcher
        try:
            from .t8groova.producer import Producer, dtype_for
        except ImportError as exc:
            raise RuntimeError(
                "请用 ComfyUI 的 Python 安装本节点 requirements.txt 并重启。"
                f" / Install this node's requirements.txt and restart ComfyUI. ({exc})"
            ) from exc
        device = mm.get_torch_device() if self.device != "cpu" else torch.device("cpu")
        if self.device == "cuda" and device.type != "cuda":
            raise RuntimeError("ComfyUI 未启用 CUDA / ComfyUI is not using CUDA")
        tag = checkpoint.identity(self.directory), str(device)
        if self.patcher is not None and tag != self.stamp:
            self.release()
        if self.patcher is None:
            with torch.inference_mode(False), torch.no_grad():
                network = Producer(self.directory, self.mode, progress=progress,
                                   dtype=dtype_for(device), linear=comfy.ops.manual_cast.Linear, request=request)
                self.patcher = ModelPatcher(network, load_device=device, offload_device=torch.device("cpu"))
                self.stamp = tag
        if device.type == "cuda":
            # ComfyUI can keep individual Linear layers offloaded under memory pressure.
            mm.load_models_gpu([self.patcher], memory_required=1536 << 20)
        return self.patcher.model

    def run(self, request):
        with self.lock:
            progress = Progress()
            try:
                network = self._prepare(progress, request)
                return network.generate(request, progress=progress, check=mm.throw_exception_if_processing_interrupted)
            except BaseException:
                self.release()
                raise

    def release(self):
        with self.lock:
            patch, self.patcher = self.patcher, None
            self.stamp = None
            if patch is None:
                return False
            on_gpu = patch.load_device.type == "cuda"
            if on_gpu:
                if hasattr(mm, "unload_model_and_clones"):
                    mm.unload_model_and_clones(patch)
                else:
                    patch.detach()
            del patch
            gc.collect()
            if on_gpu:
                mm.soft_empty_cache()
            return True
