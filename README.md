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
Colab.

## Evaluation

```bash
python scripts/full_eval.py --skip-existing   # all methods on all test sets
python scripts/cpu_timing.py                  # CPU latency, model size
python scripts/demo.py photo.jpg --method m3 --out scan.png
```

## Status

Both learned models are trained. The full test evaluation and the CPU timing
have not been run yet.
