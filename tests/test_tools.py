import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import cpu_timing  # noqa: E402
import demo  # noqa: E402
import full_eval  # noqa: E402

COLUMNS = ["sample_id", "dataset", "split", "background", "doc_type", "condition", "surface",
           "ji", "corner_err", "time_ms", "ok", "px0", "py0", "px1", "py1", "px2", "py2", "px3", "py3"]


def write_run(root: Path, name: str, smartdoc_ji, midv_ji):
    """Fake per_frame.csv: JI 0 means a missed frame."""
    rows = []
    for dataset, jis in (("smartdoc", smartdoc_ji), ("midv500", midv_ji)):
        for i, ji in enumerate(jis):
            ok = ji > 0
            rows.append({
                "sample_id": f"{dataset}_{i}", "dataset": dataset, "split": "test",
                "background": f"background0{i % 2 + 1}" if dataset == "smartdoc" else "",
                "doc_type": "x", "condition": "TS" if dataset == "midv500" else "", "surface": "",
                "ji": ji, "corner_err": (1 - ji) / 10 if ok else np.nan, "time_ms": 1.0, "ok": ok,
                **{c: (1.0 if ok else np.nan) for c in COLUMNS[11:]},
            })
    d = root / name
    d.mkdir(parents=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(d / "per_frame.csv", index=False)


@pytest.fixture
def runs(tmp_path):
    write_run(tmp_path, "m1", [0.95, 0.85, 0.0, 0.92], [0.5, 0.0])
    write_run(tmp_path, "m3_s0", [0.96, 0.94, 0.90, 0.80], [0.7, 0.9])
    write_run(tmp_path, "m3_s1", [0.98, 0.96, 0.92, 0.82], [0.8, 0.0])
    (tmp_path / "notes").mkdir()  # not a run folder, must be ignored
    return tmp_path


def _row(table, method, set_name):
    sel = table[(table["method"] == method) & (table["set"] == set_name) & (table["group_key"] == "")]
    assert len(sel) == 1
    return sel.iloc[0]


def test_find_runs_ignores_other_folders(runs):
    assert sorted(full_eval.find_runs(runs)) == ["m1", "m3_s0", "m3_s1"]


def test_aggregate_classical(runs):
    table = full_eval.aggregate(full_eval.find_runs(runs))
    r = _row(table, "m1", "smartdoc:test")
    assert r["n_frames"] == 4 and r["n_runs"] == 1
    assert r["mean_ji"] == pytest.approx((0.95 + 0.85 + 0 + 0.92) / 4)
    assert r["frac_ji_ge_0.9"] == pytest.approx(0.5)
    # corner error only over detected frames
    assert r["mean_corner_err"] == pytest.approx(np.mean([0.005, 0.015, 0.008]))
    assert r["failures"] == 1
    assert np.isnan(r["mean_ji_std"])


def test_aggregate_seeds_mean_and_std(runs):
    table = full_eval.aggregate(full_eval.find_runs(runs))
    r = _row(table, "m3", "smartdoc:test")
    s0, s1 = np.mean([0.96, 0.94, 0.90, 0.80]), np.mean([0.98, 0.96, 0.92, 0.82])
    assert r["n_runs"] == 2
    assert r["mean_ji"] == pytest.approx((s0 + s1) / 2)
    assert r["mean_ji_std"] == pytest.approx(np.std([s0, s1], ddof=1))
    assert r["frac_ji_ge_0.9"] == pytest.approx(0.75)
    assert r["frac_ji_ge_0.9_std"] == pytest.approx(0.0)

    m = _row(table, "m3", "midv500:test")
    assert m["failures"] == pytest.approx(0.5)
    assert m["failures_std"] == pytest.approx(np.std([0, 1], ddof=1))


def test_aggregate_groups(runs):
    table = full_eval.aggregate(full_eval.find_runs(runs))
    g = table[(table["method"] == "m1") & (table["group_key"] == "background")]
    assert set(g["group"]) == {"background01", "background02"}
    b1 = g[g["group"] == "background01"].iloc[0]
    assert b1["mean_ji"] == pytest.approx((0.95 + 0.0) / 2)
    assert (table[table["group_key"] == "condition"]["group"] == "TS").all()


def test_write_tables(runs, tmp_path):
    table = full_eval.aggregate(full_eval.find_runs(runs))
    out = tmp_path / "tables"
    full_eval.write_tables(table, out)
    csv = pd.read_csv(out / "summary_table.csv")
    assert len(csv) == 4  # 2 methods x 2 sets
    assert list(csv["method"]) == ["m1", "m3", "m1", "m3"]  # SmartDoc first, then MIDV-500
    md = (out / "summary_table.md").read_text()
    assert "M3 segmentation" in md and " ± " in md
    tex = (out / "summary_table.tex").read_text()
    assert r"\pm" in tex and r"\toprule" in tex and "MIDV-500" in tex
    assert (out / "summary_by_group.csv").exists()


def test_main_aggregate_only(runs, tmp_path):
    out = tmp_path / "tables"
    code = full_eval.main(["--aggregate-only", "--out-root", str(runs), "--table-dir", str(out),
                           "--runs", "m1", "m3_s0", "m3_s1"])
    assert code == 0
    assert (out / "summary_table.tex").exists()


def test_make_run():
    r = full_eval.make_run("m4_s2", weights_root="/w")
    assert r.seed == 2 and r.kwargs == {"weights": "/w/m4_s2/best.pt", "device": "cpu"}
    assert full_eval.make_run("m1").weights is None
    with pytest.raises(ValueError):
        full_eval.make_run("m3")
    with pytest.raises(ValueError):
        full_eval.make_run("m2_s0")
    assert full_eval.default_runs() == ["m1", "m2", "m3_s0", "m3_s1", "m3_s2", "m4_s0", "m4_s1", "m4_s2"]


class FakeMethod:
    name = "fake"

    def __init__(self, miss_every=0):
        self.calls = 0
        self.miss_every = miss_every

    def predict(self, image_bgr):
        self.calls += 1
        if self.miss_every and self.calls % self.miss_every == 0:
            return None
        h, w = image_bgr.shape[:2]
        return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)


def test_time_method_counts_warmup_and_misses():
    images = [np.zeros((32, 48, 3), np.uint8)] * 20
    m = FakeMethod(miss_every=5)
    stats = cpu_timing.time_method(m, images, warmup=10)
    assert m.calls == 30
    assert stats["n_frames"] == 20
    assert stats["no_detection"] == 4
    assert 0 <= stats["median_ms"] < 50 and stats["mean_ms"] >= 0


def test_run_timing_modes_and_thread_restore(tmp_path):
    import torch

    defaults = {"torch": torch.get_num_threads(), "opencv": cv2.getNumThreads()}
    images = [np.zeros((32, 48, 3), np.uint8)] * 5
    methods = {"m1": ("Fake", FakeMethod(), None)}
    df = cpu_timing.run_timing(methods, images, warmup=2)
    assert list(df["threads"]) == ["single", "default"]
    single = df[df["threads"] == "single"].iloc[0]
    assert single["torch_threads"] == 1
    assert single["opencv_threads"] in (0, 1)
    assert df["params"].isna().all()
    assert torch.get_num_threads() == defaults["torch"]
    assert cv2.getNumThreads() == defaults["opencv"]

    machine = cpu_timing.machine_info(defaults)
    cpu_timing.write_outputs(df, machine, tmp_path)
    assert len(pd.read_csv(tmp_path / "cpu_timing.csv")) == 2
    assert "Fake" in (tmp_path / "cpu_timing.tex").read_text()
    assert machine["torch"] in (tmp_path / "cpu_timing.md").read_text()


def test_model_info_counts_parameters(tmp_path):
    import torch

    class WithModel(FakeMethod):
        model = torch.nn.Linear(3, 2)

    w = tmp_path / "best.pt"
    w.write_bytes(b"0" * 2_000_000)
    info = cpu_timing.model_info(WithModel(), w)
    assert info["params"] == 8
    assert info["weights_mb"] == pytest.approx(2.0)


def test_select_frames_evenly_spaced():
    picked = cpu_timing.select_frames(list(range(1000)), 200)
    assert len(picked) == 200 and picked[0] == 0 and picked[-1] == 999
    assert cpu_timing.select_frames([1, 2, 3], 200) == [1, 2, 3]


def test_demo_scan_and_no_detection():
    image = np.full((300, 400, 3), 40, np.uint8)
    cv2.rectangle(image, (80, 60), (320, 240), (255, 255, 255), -1)

    class Fixed:
        def predict(self, image_bgr):
            return np.array([[80, 60], [320, 60], [320, 240], [80, 240]], np.float32)

    corners, page, figure = demo.scan(image, Fixed(), long_side=200, height=150)
    assert page.shape[1] == 200 and figure.shape[0] == 150
    assert page[50:100, 50:150].mean() > 250  # the white page fills the output

    class Nothing:
        def predict(self, image_bgr):
            return None

    corners, page, figure = demo.scan(image, Nothing(), height=150)
    assert corners is None and page is None and figure.shape[0] == 150
