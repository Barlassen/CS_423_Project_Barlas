"""Final evaluation of all four methods under the same protocol.

Runs every method on the SmartDoc test split, the MIDV-500 subset and the
campus photos (skipped while empty) with docloc_core.evaluate.run, one output
folder per run:

    <out-root>/m1, m2, m3_s0, m3_s1, m3_s2, m4_s0, m4_s1, m4_s2

and then collects the per-frame results into summary tables:

    results/summary_table.csv / .md / .tex    per method and test set
    results/summary_by_group.csv              per background / capture condition / surface

For the learned methods the tables give mean +- std over the seeds (std of the
per-seed values, ddof=1).

    python scripts/full_eval.py --skip-existing
    python scripts/full_eval.py --runs m3_s0 m4_s0 --every-nth 10 --out-root /tmp/quick
    python scripts/full_eval.py --aggregate-only
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.path.expanduser("~/CS423"))
DEFAULT_OUT_ROOT = WORKSPACE / "results" / "final"
DEFAULT_WEIGHTS = Path(os.environ.get("DOCLOC_WEIGHTS") or WORKSPACE / "weights")

METHODS = {
    "m1": "docloc_core.methods.m1_contour:ContourM1",
    "m2": "docloc_hough.m2:HoughM2",
    "m3": "docloc_learned.m3:SegM3",
    "m4": "docloc_learned.m4:HeatmapM4",
}
LEARNED = ("m3", "m4")
METHOD_LABELS = {
    "m1": "M1 contour",
    "m2": "M2 Hough",
    "m3": "M3 segmentation",
    "m4": "M4 corner heatmaps",
}
SETS = ("smartdoc:test", "midv500:test", "campus:test")
SET_LABELS = {
    "smartdoc:test": "SmartDoc test",
    "midv500:test": "MIDV-500",
    "campus:test": "Campus",
}
SEEDS = (0, 1, 2)
RUN_RE = re.compile(r"^(m[1-4])(?:_s(\d+))?$")
METRICS = ("mean_ji", "frac_ji_ge_0.9", "mean_corner_err", "failures")


@dataclass
class RunSpec:
    name: str
    method: str
    spec: str
    kwargs: dict = field(default_factory=dict)
    weights: Path | None = None
    seed: int | None = None


def weights_path(method: str, seed: int, weights_root=DEFAULT_WEIGHTS) -> Path:
    return Path(weights_root) / f"{method}_s{seed}" / "best.pt"


def make_run(name: str, weights_root=DEFAULT_WEIGHTS, device: str = "cpu") -> RunSpec:
    m = RUN_RE.match(name)
    if not m:
        raise ValueError(f"bad run name {name!r}, expected m1, m2, m3_s<seed> or m4_s<seed>")
    method, seed = m.group(1), m.group(2)
    if method in LEARNED:
        if seed is None:
            raise ValueError(f"run {name!r} needs a seed, e.g. {method}_s0")
        w = weights_path(method, int(seed), weights_root)
        return RunSpec(name, method, METHODS[method], {"weights": str(w), "device": device}, w, int(seed))
    if seed is not None:
        raise ValueError(f"{method} is deterministic and has no seeds")
    return RunSpec(name, method, METHODS[method])


def default_runs(seeds=SEEDS) -> list[str]:
    return ["m1", "m2"] + [f"{m}_s{s}" for m in LEARNED for s in seeds]


def load_sets(sets, every_nth: int, root=None):
    from docloc_core.data import load

    samples, skipped = [], {}
    for spec in sets:
        dataset, _, split = spec.partition(":")
        try:
            part = load(dataset, split=split or None, every_nth=every_nth, root=root)
        except FileNotFoundError as e:
            print(f"Skipping {spec}: data not found ({e})")
            skipped[spec] = f"data not found: {e}"
            continue
        if not part:
            print(f"Skipping {spec}: no samples (set is empty)")
            skipped[spec] = "empty"
            continue
        print(f"{spec}: {len(part)} frames")
        samples.extend(part)
    return samples, skipped


def evaluate_run(run: RunSpec, samples, out_dir: Path, extra: dict) -> bool:
    from docloc_core.evaluate import load_method, run as evaluate

    if run.weights is not None and not run.weights.exists():
        print(f"[{run.name}] skipped: weights not found at {run.weights}")
        return False
    try:
        method = load_method(run.spec, run.kwargs)
    except ImportError as e:
        print(f"[{run.name}] skipped: cannot import {run.spec} ({e})")
        return False

    info = dict(extra, method_spec=run.spec, kwargs=run.kwargs, run=run.name)
    if run.seed is not None:
        info["seed"] = run.seed
    _, summary = evaluate(method, samples, out_dir, extra_summary=info)
    for name, s in summary["sets"].items():
        print(f"[{run.name}] {name}: n={s['n']} mean JI={s['mean_ji']:.4f} "
              f"JI>=0.9={s['frac_ji_ge_0.9']:.3f} failures={s['failures']}")
    return True


# Aggregation

def find_runs(out_root) -> dict[str, Path]:
    """Map run name -> per_frame.csv for every finished run under out_root."""
    runs = {}
    for d in sorted(Path(out_root).iterdir()):
        csv_path = d / "per_frame.csv"
        if d.is_dir() and RUN_RE.match(d.name) and csv_path.exists():
            runs[d.name] = csv_path
    return runs


def read_per_frame(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"background": str, "condition": str, "surface": str})
    if df["ok"].dtype != bool:
        df["ok"] = df["ok"].astype(str).str.lower().isin(["true", "1"])
    return df


def run_stats(df: pd.DataFrame) -> list[dict]:
    """Per set and per group statistics of one run, as flat rows."""
    from docloc_core.evaluate import summarize

    rows = []
    for set_name, entry in summarize(df).items():
        rows.append({"set": set_name, "group_key": "", "group": "", **_pick(entry)})
        for key, groups in entry.get("groups", {}).items():
            for value, stats in groups.items():
                rows.append({"set": set_name, "group_key": key, "group": value, **_pick(stats)})
    return rows


def _pick(stats: dict) -> dict:
    out = {"n": stats["n"]}
    for k in METRICS:
        v = stats[k]
        out[k] = np.nan if v is None else float(v)
    return out


def aggregate(run_csvs: dict[str, Path]) -> pd.DataFrame:
    """Combine runs into one row per (method, set, group); seeds become mean and std."""
    per_run = []
    for name, path in run_csvs.items():
        m = RUN_RE.match(name)
        if not m:
            continue
        for row in run_stats(read_per_frame(path)):
            per_run.append({"method": m.group(1), "run": name, **row})
    if not per_run:
        return pd.DataFrame()
    long = pd.DataFrame(per_run)

    rows = []
    keys = ["method", "set", "group_key", "group"]
    for (method, set_name, group_key, group), part in long.groupby(keys, sort=False):
        ns = sorted(part["n"].unique())
        if len(ns) > 1:
            print(f"warning: {method} {set_name} {group or ''}: frame counts differ between runs {ns}")
        row = {
            "method": method,
            "method_label": METHOD_LABELS[method],
            "set": set_name,
            "group_key": group_key,
            "group": group,
            "n_frames": int(part["n"].max()),
            "n_runs": len(part),
            "runs": " ".join(sorted(part["run"])),
        }
        for k in METRICS:
            values = part[k].astype(float)
            row[k] = values.mean()
            row[k + "_std"] = values.std(ddof=1) if len(values) > 1 else np.nan
        rows.append(row)

    out = pd.DataFrame(rows)
    out["_m"] = out["method"].map(list(METHODS).index)
    out["_s"] = out["set"].map(lambda s: SETS.index(s) if s in SETS else len(SETS))
    out = out.sort_values(["_s", "group_key", "group", "_m"]).drop(columns=["_m", "_s"])
    return out.reset_index(drop=True)


def _fmt(value, std, digits=3, scale=1.0, tex=False):
    if value is None or pd.isna(value):
        return "--" if tex else "-"
    s = f"{value * scale:.{digits}f}"
    if std is not None and not pd.isna(std):
        pm = r" \pm " if tex else " ± "
        s += f"{pm}{std * scale:.{digits}f}"
    return f"${s}$" if tex else s


def _cells(row, tex=False):
    return [
        _fmt(row["mean_ji"], row["mean_ji_std"], 3, tex=tex),
        _fmt(row["frac_ji_ge_0.9"], row["frac_ji_ge_0.9_std"], 1, 100, tex=tex),
        _fmt(row["mean_corner_err"], row["mean_corner_err_std"], 2, 100, tex=tex),
        _fmt(row["failures"], row["failures_std"], 1 if row["n_runs"] > 1 else 0, tex=tex),
    ]


HEADER = ["Method", "Runs", "JI", "JI >= 0.9 (%)", "Corner err. (% diag.)", "No detection"]


def write_tables(table: pd.DataFrame, out_dir) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overall = table[table["group_key"] == ""].drop(columns=["group_key", "group"])
    overall.to_csv(out_dir / "summary_table.csv", index=False, float_format="%.6g")
    table[table["group_key"] != ""].to_csv(out_dir / "summary_by_group.csv", index=False,
                                           float_format="%.6g")
    (out_dir / "summary_table.md").write_text(markdown_table(overall))
    (out_dir / "summary_table.tex").write_text(latex_table(overall))


def markdown_table(overall: pd.DataFrame) -> str:
    lines = [
        "# Results on the test sets",
        "",
        "JI is measured in the document frame on SmartDoc and in image coordinates elsewhere. "
        "Corner error is the mean corner distance divided by the page diagonal, "
        "over frames with a detection. "
        "Learned methods: mean ± std over seeds. No detection: frames without a prediction.",
        "",
    ]
    for set_name, part in overall.groupby("set", sort=False):
        lines += [f"## {SET_LABELS.get(set_name, set_name)} ({int(part['n_frames'].max())} frames)", ""]
        lines.append("| " + " | ".join(HEADER) + " |")
        lines.append("|" + "|".join(["---"] + ["---:"] * (len(HEADER) - 1)) + "|")
        for _, row in part.iterrows():
            cells = [row["method_label"], str(row["n_runs"])] + _cells(row)
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def latex_table(overall: pd.DataFrame) -> str:
    lines = [
        "% Written by scripts/full_eval.py from the per-frame results; do not edit by hand.",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Localization results on the test sets. Learned methods: mean $\pm$ std over "
        r"seeds. JI on SmartDoc in the document frame, elsewhere in image coordinates. "
        r"$\CE$ in \% of the page diagonal, over frames with a detection.}",
        r"\label{tab:results}",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"Method & $\JI$ & $\JI{\geq}0.9$ (\%) & $\CE$ (\%) & No det. \\",
    ]
    for set_name, part in overall.groupby("set", sort=False):
        label = SET_LABELS.get(set_name, set_name)
        lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{label}}} ({int(part['n_frames'].max())} frames)}} \\")
        for _, row in part.iterrows():
            # Short method names (M1 to M4) so that the table fits in one IEEE column.
            lines.append(" & ".join([row["method"].upper()] + _cells(row, tex=True)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate all methods and build the summary tables.")
    ap.add_argument("--runs", nargs="+", default=None,
                    help="runs to evaluate (default: m1 m2 m3_s0..2 m4_s0..2)")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--every-nth", type=int, default=1)
    ap.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA)")
    ap.add_argument("--weights-root", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    ap.add_argument("--table-dir", default=str(REPO / "results"))
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not rerun runs that already have a summary.json")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args(argv)

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    names = args.runs or default_runs(args.seeds)
    runs = [make_run(n, args.weights_root, args.device) for n in names]

    if not args.aggregate_only:
        todo = [r for r in runs if not (args.skip_existing and (out_root / r.name / "summary.json").exists())]
        for r in runs:
            if r not in todo:
                print(f"[{r.name}] exists, skipped")
        if todo:
            samples, skipped = load_sets(args.sets, args.every_nth, args.root)
            extra = {"requested_sets": args.sets, "every_nth": args.every_nth, "skipped": skipped}
            if not samples:
                print("No test samples found; nothing to evaluate.")
                return 1
            for r in todo:
                evaluate_run(r, samples, out_root / r.name, extra)

    run_csvs = {k: v for k, v in find_runs(out_root).items() if k in names}
    missing = [n for n in names if n not in run_csvs]
    table = aggregate(run_csvs)
    if table.empty:
        print(f"No finished runs under {out_root}")
        return 1
    write_tables(table, args.table_dir)
    print(f"Aggregated {len(run_csvs)} runs: {' '.join(run_csvs)}")
    print(f"Wrote summary_table.csv/.md/.tex and summary_by_group.csv to {args.table_dir}")
    with open(Path(args.table_dir) / "summary_runs.json", "w") as f:
        json.dump({"runs": sorted(run_csvs), "missing": missing}, f, indent=2)
    if missing:
        print(f"Missing from the tables: {' '.join(missing)}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
