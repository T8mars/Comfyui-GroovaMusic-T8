"""Local CPU comparison. Run from a checkout with --model <directory>. No network."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["HIP_VISIBLE_DEVICES"] = "-1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seconds", type=int, default=2)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--abc-tokens", type=int, default=0, help="0 = direct")
    p.add_argument("--modes", nargs="+", choices=["reference", "balanced", "cpu_int8"],
                   default=["reference", "balanced"])
    p.add_argument("--runs", type=int, default=1)
    args = p.parse_args()
    if args.runs < 1 or args.threads < 1 or args.abc_tokens < 0:
        p.error("Use positive runs, positive thread counts and a non-negative score budget.")
    import torch
    from t8groova.checkpoint import inspect
    from t8groova.params import LYRICS, PROMPT, Request, Sampling
    from t8groova.producer import Producer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    req = Request(PROMPT, LYRICS, 42, bool(args.abc_tokens), args.seconds,
                  Sampling(steps=args.steps, abc_tokens=args.abc_tokens or 3000))
    start = time.perf_counter()
    manifest = inspect(args.model, deep=True)
    print(json.dumps(dict(torch=torch.__version__, threads=args.threads, revision=manifest["revision"],
                          checksum_seconds=round(time.perf_counter()-start, 3))), flush=True)
    first = {}
    for mode in args.modes:
        start = time.perf_counter()
        model = Producer(args.model, mode, request=req)
        loaded = time.perf_counter() - start
        for run in range(args.runs):
            start = time.perf_counter()
            signal, info = model.generate(req)
            elapsed = time.perf_counter() - start
            assert signal.device.type == "cpu" and tuple(signal.shape[:2]) == (1, 2)
            assert torch.isfinite(signal).all() and signal.abs().max() > 0
            sha = hashlib.sha256(signal.contiguous().numpy().tobytes()).hexdigest()
            if first.setdefault(mode, sha) != sha:
                raise RuntimeError(f"Non-reproducible audio for {mode}")
            print(json.dumps(dict(mode=mode, run=run+1, steps=args.steps, seed=req.seed,
                                  frames=signal.shape[-1], audio_seconds=info["seconds"],
                                  abc_tokens=info["abc_tokens"], stop_reason=info["stop_reason"],
                                  load_seconds=round(loaded, 3), generation_seconds=round(elapsed, 3),
                                  real_time_factor=round(elapsed/info["seconds"], 3), pcm_f32_sha256=sha,
                                  rms=round(signal.square().mean().sqrt().item(), 6))), flush=True)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
