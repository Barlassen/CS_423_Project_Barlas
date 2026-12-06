"""Model lookup used by the training and evaluation scripts.

Every model module provides

    build(encoder_name, pretrained) -> nn.Module
    loss(outputs, batch) -> scalar tensor
    decode(outputs, orig_hw) -> list of (4, 2) float32 corner arrays in
        original image pixels (TL, TR, BR, BL), one per batch item
    a predictor class implementing docloc_core.api.Method
        (constructor takes weights=<path>, device='cpu')

The batch format is described in docloc_learned.common.
"""
from __future__ import annotations

import importlib

MODELS = {
    "m3": "docloc_learned.m3",
    "m4": "docloc_learned.m4",
}

PREDICTORS = {
    "m3": "SegM3",
    "m4": "HeatmapM4",
}


def get_module(name: str):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}, expected one of {sorted(MODELS)}")
    return importlib.import_module(MODELS[name])


def get_predictor(name: str):
    return getattr(get_module(name), PREDICTORS[name])
