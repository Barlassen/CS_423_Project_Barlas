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
pip install -e ".[dev,aug]"
pytest
```

If the docloc-core repository is cloned next to this one, install it first with
`pip install -e ../CS_423_Project_Gursel` and then install this package with
`pip install -e ".[dev,aug]" --no-deps` so the local copy is used.

The encoder is `tu-mobilenetv3_large_100` in segmentation-models-pytorch
(timm's `mobilenetv3_large_100` ImageNet weights, downloaded on first use).

## Data and weights

Datasets are not stored in the repository. Set `DOCLOC_DATA` to the data folder
(default `~/CS423/data`); see the docloc-core README for download and preparation.
Trained weights are kept outside the repository as well.

## Status

Work in progress. Training, evaluation commands and results will be added as
the models are finished.
