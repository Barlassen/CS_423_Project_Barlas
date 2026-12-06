"""Collect the metrics.json files of the training runs into one table.

    python scripts/training_log.py
    python scripts/training_log.py --weights ~/CS423/weights --device-label "Apple M2 MPS"

Writes results/training_log.csv with one row per model and seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_eval import DEFAULT_WEIGHTS, LEARNED, REPO, SEEDS  # noqa: E402

COLUMNS = ["model", "seed", "epochs", "best_epoch", "best_val_ji", "best_val_frac_ji_ge_0.9",
           "wall_time_min", "device", "torch", "n_train", "n_val", "batch_size", "lr"]


def collect(weights_root: Path, device_label: str | None = None) -> pd.DataFrame:
    rows = []
    for model in LEARNED:
        for seed in SEEDS:
            path = Path(weights_root) / f"{model}_s{seed}" / "metrics.json"
            if not path.exists():
                print(f"missing: {path}")
                continue
            m = json.loads(path.read_text())
            rows.append({
                "model": model,
                "seed": seed,
                "epochs": m["epochs_run"],
                "best_epoch": m["best_epoch"],
                "best_val_ji": round(m["best_val_ji"], 4),
                "best_val_frac_ji_ge_0.9": round(m["best_val_frac_ji_ge_0.9"], 4),
                "wall_time_min": round(m["wall_time_s"] / 60, 1),
                "device": device_label or m["device"],
                "torch": m["torch"],
                "n_train": m["n_train"],
                "n_val": m["n_val"],
                "batch_size": m["args"]["batch_size"],
                "lr": m["args"]["lr"],
            })
    return pd.DataFrame(rows, columns=COLUMNS)


def main(argv=None):
    p = argparse.ArgumentParser(description="Collect training metrics into results/training_log.csv.")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument("--device-label", default=None, help="replaces the torch device name, e.g. 'Apple M2 MPS'")
    p.add_argument("--out", type=Path, default=REPO / "results" / "training_log.csv")
    args = p.parse_args(argv)

    table = collect(args.weights, args.device_label)
    if table.empty:
        print("no finished runs found")
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))
    print(f"total training time: {table['wall_time_min'].sum():.1f} min -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
