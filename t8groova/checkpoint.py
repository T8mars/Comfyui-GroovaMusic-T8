# T8star implementation for GroovaMusic research, modified from the published architecture.
# Upstream materials © 2026 Ant Group. See GROOVAMUSIC-LICENSE.txt and MODEL-LICENSE.txt.
"""Offline, data-only checkpoint inspection. Never execute files from model directories."""
from __future__ import annotations

import hashlib
import json
import threading
import os
import tempfile
from pathlib import Path

REVISION = "e8be8feaf4056f5411bed72fd510f0a5ba0390f0"
URL = "https://huggingface.co/inclusionAI/GroovaMusic"
VAE_CONFIG = "msvae/bigvgan_v2_48khz_25hz_base_vae64.json"
NET = "groova/model.safetensors"
VAE = "msvae/model.safetensors"
FILES = {
    "config.json": (442, "334e431867935884f606ef5c8f55219887e2ff77b82fa1afa74ddb9c138c27c8"),
    "groova/config.json": (5019, "b7ad28654492d00ef0ff4f64dd94c62ae0c94fa7f76d4d5bb7cec1f75b162a2c"),
    "groova/tokenizer.json": (11425601, "f74c773082ca10b1a3de414f50491886b7f380f4b9557c84ef6d777e09a252fe"),
    "groova/tokenizer_config.json": (259, "49009cb154499ecd9921e01b2fb85862ce8d1993c5ecb457a9b4170e5f34d34c"),
    VAE_CONFIG: (413, "85b340016efa20c8af11d87d758e821dc7bbb54026a2dfd84666203c0ba18cc7"),
    NET: (11926718704, "c324494bf8e9df856544b7a02f56df593c6d57677fc422bd0db09bacfb38acd6"),
    VAE: (454412752, "4bed0c26ff52d8c0262a8988946e2b2bcb0fc574ad5464a3c329be9f694cc9de"),
}
TOTAL = sum(s for s, _ in FILES.values())
_LOCK = threading.Lock()
_VERIFIED = set()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def verified_tokenizer(root):
    """Validate the tokenizer before handing any bytes to the native parser."""
    name = "groova/tokenizer.json"
    size, expected = FILES[name]
    with (Path(root) / name).open("rb") as f:
        data = f.read(2 * size + 1).replace(b"\r\n", b"\n")
    if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 不匹配 / checksum mismatch: {name} · {REVISION[:10]}")
    return data


def identity(root):
    stamps = []
    for name in FILES:
        try:
            s = (Path(root) / name).stat()
            stamps.append((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
        except OSError:
            stamps.append(None)
    return str(Path(root).resolve()), tuple(stamps)


def _verify(root, progress, main_reader=None):
    consumed = 0
    for name, (_, sha) in FILES.items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as f:
            # For JSON, normalize line endings in a single bounded read so CRLF
            # cannot straddle two hash blocks. Tensor files are always streamed.
            block = 8 << 20 if name in (NET, VAE) else 32 << 20
            def absorb(buf):
                nonlocal consumed
                digest.update(buf if name in (NET, VAE) else buf.replace(b"\r\n", b"\n"))
                consumed += len(buf)
                if progress:
                    progress("verify", min(consumed, TOTAL), TOTAL)

            if name == NET and main_reader is not None:
                main_reader(f, absorb)
            else:
                while buf := f.read(block):
                    absorb(buf)
        if digest.hexdigest() != sha:
            raise ValueError(f"SHA-256 不匹配 / checksum mismatch: {name} · {REVISION[:10]}")


def _receipt_key(stamp):
    """Use only with an app-owned cache, never with records supplied by a checkpoint."""
    return hashlib.sha256(json.dumps([REVISION, FILES, stamp], sort_keys=True).encode()).hexdigest()


def _remembered(path, stamp):
    if not path or any(not info or not info[1] for info in stamp[1]):
        return False
    try:
        with Path(path).open("rb") as f:
            return f.read(65) == _receipt_key(stamp).encode()
    except OSError:
        return False


def _remember(path, stamp):
    if not path:
        return
    temp = None
    try:
        Path(path).parent.mkdir(exist_ok=True, parents=True)
        with tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False) as buf:
            temp = Path(buf.name)
            buf.write(_receipt_key(stamp).encode())
        os.replace(temp, path)
    except OSError:
        if temp:
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass


def inspect(root, *, deep=False, progress=None, force=False, receipt=None, main_reader=None):
    root = Path(root).expanduser().resolve()
    if (root.name.lower() in ("groova", "msvae") and not (root / "groova").is_dir()
            and (root.parent / "groova").is_dir()):
        raise ValueError(f"请选择包含 groova 和 msvae 的上一级目录 / Select parent: {root.parent}")
    stamp = identity(root)
    errors = []
    for (name, (size, _)), info in zip(FILES.items(), stamp[1]):
        if info is None or not (root / name).is_file():
            errors.append(f"缺少 / missing {name}")
        elif info[2] < 180:
            errors.append(f"文件太小，检查 Git LFS / incomplete {name}")
        elif name in (NET, VAE) and size != info[2]:
            errors.append(f"{name} 长度错误 / expected {size} bytes")
        elif name.endswith(".json") and info[2] > max(size * 2, 8192):
            errors.append(f"配置大小异常 / unexpected size {name}")
    if errors:
        raise ValueError(f"GroovaMusic · {root}\n" + "\n".join(errors))
    manifest = read_json(root / "config.json")
    if (not isinstance(manifest, dict) or manifest.get("model_type") != "groovamusic"
            or manifest.get("sampling_rate") != 48000 or manifest.get("audio_channels") != 2):
        raise ValueError("GroovaMusic config.json · 需要 48 kHz 立体声 Producer / expected stereo Producer")
    config = read_json(root / "groova/config.json")
    if (not isinstance(config, dict) or config.get("patch_size") != 4 or config.get("feat_dim") != 64
            or config.get("max_length") != 9000):
        raise ValueError("不兼容的模型配置 / incompatible groova/config.json")
    tokenizer = read_json(root / "groova/tokenizer_config.json")
    tokens = tokenizer.get("groova_special_tokens") if isinstance(tokenizer, dict) else None
    if not isinstance(tokens, dict) or any(type(tokens.get(f"{kind}_{side}_token")) is not int
            for kind in ("lyrics", "style", "abc", "audio")
            for side in (("start",) if kind == "audio" else ("start", "end"))):
        raise ValueError("分词器控制符缺失 / Invalid groova/tokenizer_config.json")
    if deep:
        with _LOCK:
            if force:
                _VERIFIED.discard(stamp)
                if receipt is not None and _remembered(receipt, stamp):
                    Path(receipt).unlink(missing_ok=True)
            if stamp not in _VERIFIED:
                if not _remembered(receipt, stamp):
                    _verify(root, progress, main_reader)
                if identity(root) != stamp:
                    raise ValueError("校验期间文件发生变化，请重试 / model files changed")
                if len(_VERIFIED) >= 32:
                    _VERIFIED.clear()
                _VERIFIED.add(stamp)
            _remember(receipt, stamp)
    return {"root": str(root), "bytes": TOTAL, "revision": REVISION, "sha256_verified": stamp in _VERIFIED or _remembered(receipt, stamp),
            "sample_rate": 48000, "channels": 2, "dtype": "BF16 / FP32 decoder",
            "context": config.get("max_length"), "license": "Non-commercial academic research only"}
