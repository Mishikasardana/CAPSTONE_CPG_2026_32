#!/usr/bin/env python3
"""Bounded, checkpoint-free A100 BF16 GPU readiness characterization.
Synthetic GEMM kernels only. Not model inference, training, or paper-quality speed claims.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path
import signal
import sys
import time

os.umask(0o077)
STOP = False
SHAPES = [(256, 2048), (128, 4096), (64, 8192)]


def on_stop(_signum, _frame):
    global STOP
    STOP = True


def write_json(path, obj):
    with open(path, "x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, sort_keys=True)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--interval-seconds", type=int, default=300)
    p.add_argument("--burst-seconds", type=float, default=6.0)
    args = p.parse_args()

    if args.self_test:
        assert len(SHAPES) == 3 and len({n for _, n in SHAPES}) == 3
        assert all(m > 0 and k >= m for m, k in SHAPES)
        print("SUTRADHAR_237_SYNTHETIC_SELF_TEST_PASS", flush=True)
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable in this Python environment; no job started")
    if hasattr(torch.cuda, "is_bf16_supported") and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable on CUDA device; no job started")
    torch.cuda.set_device(0)
    free_b, total_b = torch.cuda.mem_get_info()
    device = torch.cuda.get_device_name(0)
    print("GPU_DEVICE", device, "FREE_GIB", round(free_b / 2**30, 2), flush=True)
    if free_b < 4 * 2**30:
        raise RuntimeError("Less than 4 GiB free; leaving GPU to other processes")
    if args.check:
        print("SUTRADHAR_237_GPU_CHECK_PASS", flush=True)
        return
    if args.out is None or args.hours <= 0 or args.hours > 8:
        raise ValueError("Pass a new --out directory and --hours within (0,8]")
    if not (60 <= args.interval_seconds <= 3600 and 1 <= args.burst_seconds <= 20):
        raise ValueError("Invalid interval or burst bounds")
    if args.out.exists():
        raise FileExistsError(f"Output must be new: {args.out}")
    args.out.mkdir(parents=True, mode=0o700)
    signal.signal(signal.SIGTERM, on_stop)
    signal.signal(signal.SIGINT, on_stop)
    torch.manual_seed(237)
    # Deterministic inputs, not deterministic timings. No real-model tokens/data used.
    metadata = {
        "description": "Synthetic BF16 GEMM soak only; no SUTRADHAR checkpoint/data used",
        "device": device, "torch": torch.__version__,
        "free_gib_initial": round(free_b / 2**30, 3),
        "total_gib": round(total_b / 2**30, 3),
        "duration_hours": args.hours, "interval_seconds": args.interval_seconds,
        "burst_seconds_per_shape": args.burst_seconds, "shapes": SHAPES,
        "start_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "training": False, "evaluation": False, "checkpoint_access": False,
    }
    write_json(args.out / "metadata.json", metadata)
    end = time.monotonic() + args.hours * 3600
    records = 0
    print("SUTRADHAR_237_SOAK_STARTED", "OUTPUT", args.out, flush=True)
    with (args.out / "samples.jsonl").open("x", encoding="utf-8") as f:
        while not STOP and time.monotonic() < end:
            cycle_start = time.monotonic()
            for m, k in SHAPES:
                if STOP or time.monotonic() >= end:
                    break
                with torch.inference_mode():
                    x = torch.randn(m, k, device="cuda:0", dtype=torch.bfloat16)
                    w = torch.randn(k, k, device="cuda:0", dtype=torch.bfloat16)
                    y = x @ w
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    iters = 0
                    while not STOP and time.monotonic() - started < args.burst_seconds:
                        y = x @ w
                        iters += 1
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - started
                    finite = bool(torch.isfinite(y).all().item())
                    free_now, _ = torch.cuda.mem_get_info()
                    sample = {
                        "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                        "m": m, "k": k, "iterations": iters,
                        "elapsed_seconds": round(elapsed, 4),
                        "tflops_theoretical_dense_gemm": round(2 * m * k * k * iters / elapsed / 1e12, 4),
                        "output_finite": finite,
                        "cuda_peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
                        "cuda_free_gib": round(free_now / 2**30, 4),
                    }
                    f.write(json.dumps(sample, sort_keys=True) + "\n")
                    f.flush()
                    records += 1
                    print("SAMPLE", records, json.dumps(sample), flush=True)
                    del x, w, y
                    torch.cuda.empty_cache()
                    if not finite:
                        raise RuntimeError("Non-finite synthetic GEMM output")
            while not STOP and time.monotonic() < end and time.monotonic() - cycle_start < args.interval_seconds:
                time.sleep(min(5, args.interval_seconds - (time.monotonic() - cycle_start), end - time.monotonic()))
    write_json(args.out / "completion.json", {
        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "samples": records,
        "stop_reason": "user_signal" if STOP else "duration_reached",
        "benchmark_only": True,
    })
    print("SUTRADHAR_237_SOAK_COMPLETE", "SAMPLES", records, flush=True)


if __name__ == "__main__":
    main()
