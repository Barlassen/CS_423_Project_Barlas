"""CPU latency of all four methods on the same laptop and the same frames.

The same N SmartDoc test frames (evenly spaced over the sorted split) are
loaded into memory once. Each method first runs on WARMUP frames without
timing, then predict() is timed on every frame. The time covers everything
inside predict(), so resizing and normalization of the learned models are
included; reading the image from disk is not.

Two thread settings are measured:

    single   torch.set_num_threads(1) and cv2.setNumThreads(1)  (main comparison)
    default  the library defaults of this machine

Learned models always run on the CPU. Their parameter count and the size of
the weight file are reported as well.

    python scripts/cpu_timing.py
    python scripts/cpu_timing.py --methods m1 m3 --frames 50

Writes results/cpu_timing.csv, .md, .tex and results/cpu_timing_machine.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_eval import DEFAULT_WEIGHTS, LEARNED, METHOD_LABELS, METHODS, REPO, weights_path  # noqa: E402

N_FRAMES = 200
WARMUP = 10
THREAD_MODES = ("single", "default")


def select_frames(samples: list, n: int) -> list:
    if len(samples) <= n:
        return list(samples)
    idx = np.unique(np.linspace(0, len(samples) - 1, n).round().astype(int))
    return [samples[i] for i in idx]


def set_threads(mode: str, defaults: dict) -> dict:
    import torch

    if mode == "single":
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        # The GCD backend of OpenCV on macOS ignores 1; 0 makes it sequential.
        if cv2.getNumThreads() != 1:
            cv2.setNumThreads(0)
    elif mode == "default":
        torch.set_num_threads(defaults["torch"])
        cv2.setNumThreads(defaults["opencv"])
    else:
        raise ValueError(f"unknown thread mode {mode!r}")
    return {"torch_threads": torch.get_num_threads(), "opencv_threads": cv2.getNumThreads()}


def time_method(method, images: list[np.ndarray], warmup: int = WARMUP) -> dict:
    for image in images[:warmup]:
        method.predict(image)

    times = np.empty(len(images))
    misses = 0
    for i, image in enumerate(images):
        t0 = time.perf_counter()
        pred = method.predict(image)
        times[i] = (time.perf_counter() - t0) * 1000.0
        if pred is None:
            misses += 1
    return {
        "n_frames": len(images),
        "median_ms": float(np.median(times)),
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std(ddof=1)) if len(times) > 1 else 0.0,
        "p90_ms": float(np.percentile(times, 90)),
        "no_detection": misses,
    }


def count_parameters(method) -> int | None:
    model = getattr(method, "model", None)
    if model is None or not hasattr(model, "parameters"):
        return None
    return int(sum(p.numel() for p in model.parameters()))


def model_info(method, weights: Path | None) -> dict:
    info = {"params": count_parameters(method), "weights_mb": None}
    if weights is not None and Path(weights).exists():
        info["weights_mb"] = Path(weights).stat().st_size / 1e6
    return info


def run_timing(methods: dict, images: list[np.ndarray], modes=THREAD_MODES,
               warmup: int = WARMUP, defaults: dict | None = None) -> pd.DataFrame:
    """`methods` maps a key to (label, method instance, weights path or None)."""
    import torch

    defaults = defaults or {"torch": torch.get_num_threads(), "opencv": cv2.getNumThreads()}
    rows = []
    try:
        for mode in modes:
            threads = set_threads(mode, defaults)
            for key, (label, method, weights) in methods.items():
                stats = time_method(method, images, warmup)
                rows.append({"method": key, "method_label": label, "threads": mode, **threads,
                             **stats, **model_info(method, weights)})
                print(f"{label:22s} {mode:8s} median {stats['median_ms']:8.1f} ms  "
                      f"mean {stats['mean_ms']:8.1f} ms")
    finally:
        set_threads("default", defaults)
    return pd.DataFrame(rows)


def cpu_name() -> str:
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                 capture_output=True, text=True, check=True)
            return out.stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def machine_info(defaults: dict) -> dict:
    import torch

    return {
        "cpu": cpu_name(),
        "logical_cpus": os.cpu_count(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "torch_default_threads": defaults["torch"],
        "opencv_default_threads": defaults["opencv"],
        "date": date.today().isoformat(),
    }


def _num(v, digits=1):
    return "-" if v is None or pd.isna(v) else f"{v:.{digits}f}"


def _params(v):
    return "-" if v is None or pd.isna(v) else f"{v / 1e6:.2f}M"


def write_outputs(df: pd.DataFrame, machine: dict, out_dir) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "cpu_timing.csv", index=False, float_format="%.6g")
    with open(out_dir / "cpu_timing_machine.json", "w") as f:
        json.dump(machine, f, indent=2)
    (out_dir / "cpu_timing.md").write_text(markdown_table(df, machine))
    (out_dir / "cpu_timing.tex").write_text(latex_table(df, machine))


def markdown_table(df: pd.DataFrame, machine: dict) -> str:
    n = int(df["n_frames"].max())
    lines = [
        "# CPU time per frame",
        "",
        f"{machine['cpu']}, {machine['logical_cpus']} logical CPUs, {machine['os']}; "
        f"Python {machine['python']}, torch {machine['torch']}, OpenCV {machine['opencv']}. "
        f"{n} SmartDoc test frames, measured on {machine['date']}. "
        "Time of predict(), including the preprocessing inside it.",
        "",
        "| Method | Threads | Median (ms) | Mean (ms) | Std (ms) | Params | Weights (MB) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        threads = f"{r['threads']} (torch {r['torch_threads']}, OpenCV {r['opencv_threads']})"
        lines.append(f"| {r['method_label']} | {threads} | {_num(r['median_ms'])} | {_num(r['mean_ms'])} "
                     f"| {_num(r['std_ms'])} | {_params(r['params'])} | {_num(r['weights_mb'])} |")
    lines.append("")
    return "\n".join(lines)


def latex_table(df: pd.DataFrame, machine: dict) -> str:
    n = int(df["n_frames"].max())
    single = df[df["threads"] == "single"].set_index("method")
    default = df[df["threads"] == "default"].set_index("method")
    lines = [
        "% Written by scripts/cpu_timing.py; do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{CPU time per frame (ms) on {machine['cpu']}, median over {n} SmartDoc test "
        r"frames, preprocessing included. Single: one thread for PyTorch and OpenCV.}",
        r"\label{tab:timing}",
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Method & Single & Default & Params & Size (MB) \\",
        r"\midrule",
    ]
    for key in dict.fromkeys(df["method"]):
        r = single.loc[key] if key in single.index else default.loc[key]
        s = _num(single.loc[key, "median_ms"]) if key in single.index else "--"
        d = _num(default.loc[key, "median_ms"]) if key in default.index else "--"
        params = _params(r["params"]).replace("-", "--")
        size = _num(r["weights_mb"]).replace("-", "--")
        lines.append(rf"{r['method_label']} & {s} & {d} & {params} & {size} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def build_methods(keys, seed: int, weights_root) -> dict:
    from docloc_core.evaluate import load_method

    methods = {}
    for key in keys:
        weights = None
        kwargs = {}
        if key in LEARNED:
            weights = weights_path(key, seed, weights_root)
            if not weights.exists():
                print(f"{key}: weights not found at {weights}, skipped")
                continue
            kwargs = {"weights": str(weights), "device": "cpu"}
        try:
            method = load_method(METHODS[key], kwargs)
        except ImportError as e:
            print(f"{key}: cannot import {METHODS[key]} ({e}), skipped")
            continue
        methods[key] = (METHOD_LABELS[key], method, weights)
    return methods


def main(argv=None) -> int:
    import torch

    ap = argparse.ArgumentParser(description="Measure CPU time per frame for all methods.")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--seed", type=int, default=0, help="which seed's weights to time for M3/M4")
    ap.add_argument("--frames", type=int, default=N_FRAMES)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--modes", nargs="+", default=list(THREAD_MODES), choices=list(THREAD_MODES))
    ap.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA)")
    ap.add_argument("--weights-root", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--out", default=str(REPO / "results"))
    args = ap.parse_args(argv)

    from docloc_core.data import load, read_image

    # Defaults must be read before anything changes the thread counts.
    defaults = {"torch": torch.get_num_threads(), "opencv": cv2.getNumThreads()}

    samples = select_frames(load("smartdoc", split="test", root=args.root), args.frames)
    if not samples:
        print("No SmartDoc test frames found.")
        return 1
    print(f"Loading {len(samples)} frames")
    images = [read_image(s) for s in samples]

    methods = build_methods(args.methods, args.seed, args.weights_root)
    if not methods:
        print("No method could be loaded.")
        return 1

    df = run_timing(methods, images, args.modes, args.warmup, defaults)
    machine = machine_info(defaults)
    machine.update({"frames": [s.sample_id for s in samples], "warmup": args.warmup,
                    "seed": args.seed})
    write_outputs(df, machine, args.out)
    print(f"Wrote cpu_timing.csv/.md/.tex and cpu_timing_machine.json to {args.out}")
    return 0 if len(methods) == len(args.methods) else 1


if __name__ == "__main__":
    sys.exit(main())
