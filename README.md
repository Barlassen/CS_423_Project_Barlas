# CS 423 Project: learned methods

Part of our CS 423 term project *Where Does Geometry Break? Classical vs.
Learned Document Localization for Smartphone Scanning*.

This repository contains `docloc_learned`, the two learned methods:

- M3: a U-Net with an ImageNet-pretrained MobileNetV3 encoder predicts the page
  mask, and a quadrilateral is fitted to the mask.
- M4: the same encoder with a 4-channel heatmap head; each corner is the
  soft-argmax of its heatmap.

Both use a 384 x 384 input and are trained on SmartDoc 2015 Challenge 1
(every 5th training frame). The best epoch is chosen on the validation split,
and every model is trained with three seeds. It also holds the scripts for the
full evaluation of all four methods, CPU timing and a small demo.

Data loading, metrics, rectification and the evaluation runner come from
[docloc-core](https://github.com/Barlassen/CS_423_Project_Gursel). The Hough
method and the analysis code are in
[CS_423_Project_Cihangir](https://github.com/Barlassen/CS_423_Project_Cihangir).

## Installation

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

If the docloc-core repository is cloned next to this one, install it first with
`pip install -e ../CS_423_Project_Gursel` and then install this package with
`pip install -e ".[dev]" --no-deps` so the local copy is used.

The encoder is `tu-mobilenetv3_large_100` in segmentation-models-pytorch
(timm's `mobilenetv3_large_100` ImageNet weights, downloaded on first use).

## Data and weights

Datasets are not stored in the repository. Set `DOCLOC_DATA` to the data folder
(default `~/CS423/data`); see the docloc-core README for download and preparation.
Trained weights are kept outside the repository as well.

## Training

Build the 384 px caches of the SmartDoc train and validation splits once, then
train each model and seed:

```bash
python -m docloc_learned.dataset --splits train val
python -m docloc_learned.train --model m3 --seed 0 --epochs 6 --device mps --out ~/CS423/weights/m3_s0
python -m docloc_learned.train --model m4 --seed 0 --epochs 12 --device mps --out ~/CS423/weights/m4_s0
```

We trained M3 for 6 epochs and M4 for 12 epochs (seeds 0, 1, 2; batch size 16,
AdamW, learning rate 5e-4 with cosine decay) on an Apple M2 laptop, which takes
about 25 minutes per run. The epoch with the best validation JI is kept. Each
run writes `best.pt`, `metrics.json` and a per-epoch `log.csv`.

`python scripts/training_log.py --device-label "Apple M2 MPS"` collects the
runs into `results/training_log.csv`; the per-epoch logs are copied to
`results/train_logs/`. `notebooks/train_colab.ipynb` runs the same training on
a Colab GPU (same epochs and settings); the runs reported here were trained on
the laptop.

## Evaluation

All four methods are evaluated with `docloc_core.evaluate` on the SmartDoc test
split (every frame), the MIDV-500 subset and the campus photos. The campus set
is skipped while it is empty.

```bash
python scripts/full_eval.py --skip-existing
```

This writes one folder per run (`m1`, `m2`, `m3_s0` to `m3_s2`, `m4_s0` to
`m4_s2`) under `~/CS423/results/final`, each with `per_frame.csv` and
`summary.json`, and then builds the tables in `results/`:

- `summary_table.csv`, `.md`, `.tex`: per method and test set, mean ± std over
  the seeds for M3 and M4
- `summary_by_group.csv`: the same per SmartDoc background and MIDV-500 capture
  condition
- `summary_runs.json`: which runs went into the tables

`python scripts/full_eval.py --aggregate-only` rebuilds the tables from existing
runs. On our laptop, with an M3 and an M4 run going in parallel on the CPU,
one M3 run over the 8055 test frames took about 25 minutes and one M4 run about
13 minutes. `results/final/<run>/` keeps a copy
of each run's `summary.json` and the gzipped `per_frame.csv`.

The `time_ms` column of the per-frame files is not used for the speed
comparison: the M3 and M4 runs were evaluated two at a time. CPU time is
measured separately:

```bash
python scripts/cpu_timing.py --frames 500
```

It runs every method on the same 500 evenly spaced SmartDoc test frames, after
10 warm-up frames, with one thread and with the library default thread counts,
and writes `results/cpu_timing.csv`, `.md`, `.tex` and
`results/cpu_timing_machine.json` (CPU, library versions, frame list). Run it
with nothing else running and the laptop plugged in.

## Demo

```bash
python scripts/demo.py photo.jpg --method m3 --weights ~/CS423/weights/m3_s0/best.pt --out scan.png
```

The demo finds the corners, rectifies the page with `docloc_core.rectify` and
saves the photo with the detected quadrilateral next to the rectified page.
`--rectified page.png` also saves the page alone. `results/demo/` has two
examples made with M3 (seed 0, the best seed on validation): a SmartDoc test
frame on background 05 (`background05_datasheet005_0042`, JI 0.880 in the
evaluation) and a MIDV-500 frame (`01_alb_id_TS01_16`, JI 0.920). We will add
examples from our own phone photos once they are taken.

## Results

Test results (`results/summary_table.md`). JI is measured in the document frame
on SmartDoc and in image coordinates on MIDV-500. Corner error is in percent of
the page diagonal, over frames with a detection. M3 and M4: mean ± std over
three seeds.

| Method | SmartDoc JI | SmartDoc JI >= 0.9 (%) | SmartDoc corner err. (%) | MIDV-500 JI | MIDV-500 JI >= 0.9 (%) | MIDV-500 no detection |
|---|---:|---:|---:|---:|---:|---:|
| M1 contour | 0.782 | 75.0 | 24.98 | 0.242 | 0.1 | 834 |
| M2 Hough | 0.767 | 67.3 | 10.49 | 0.690 | 53.6 | 210 |
| M3 segmentation | 0.984 ± 0.001 | 97.9 ± 0.5 | 0.51 ± 0.03 | 0.414 ± 0.092 | 9.7 ± 2.0 | 161.0 ± 210.8 |
| M4 corner heatmaps | 0.952 ± 0.004 | 94.5 ± 0.2 | 1.72 ± 0.22 | 0.275 ± 0.059 | 3.1 ± 3.2 | 0.0 ± 0.0 |

SmartDoc has 5055 test frames and MIDV-500 3000. M3 meets our goal of JI >= 0.95
on the SmartDoc test split. On MIDV-500, which no method was trained or tuned
on, both learned models fall far behind M2.

CPU time per frame on an Apple M2 (`results/cpu_timing.md`, median over 500
SmartDoc test frames):

| Method | 1 thread (ms) | Default threads (ms) | Params | Weights (MB) |
|---|---:|---:|---:|---:|
| M1 contour | 4.3 | 1.2 | - | - |
| M2 Hough | 14.0 | 7.4 | - | - |
| M3 segmentation | 156.9 | 146.9 | 6.69M | 27.0 |
| M4 corner heatmaps | 64.3 | 78.9 | 3.12M | 12.7 |

The campus photos have not been taken yet, so there are no campus results.

## Report

`docs/report/method_m3_m4.tex` describes the learned methods and their
training, and `docs/report/results.tex` the main results and timing. The
tables in `docs/report/tables/` are copies of `results/summary_table.tex` and
`results/cpu_timing.tex`; copy them again after rerunning the scripts. The
shared preamble and bibliography are in the docloc-core repository.
