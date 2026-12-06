"""Settings and preprocessing shared by M3, M4 and the training code.

Both models see the whole frame resized to INPUT_SIZE x INPUT_SIZE (no
padding, so the aspect ratio is not kept). Corners are stored normalized by
the original width and height, which makes mapping predictions back to the
original image a single multiplication.

Training batches are dicts with these entries:

    image    float32 (B, 3, S, S), RGB, normalized with IMAGENET_MEAN / IMAGENET_STD
    mask     float32 (B, 1, S, S), 1 inside the page quadrilateral, 0 elsewhere
    corners  float32 (B, 4, 2), (x, y) / (width, height) in TL, TR, BR, BL
             document order; values can fall outside [0, 1] when part of the
             page is cut off by the frame

with S = INPUT_SIZE.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

INPUT_SIZE = 384
ENCODER = "tu-mobilenetv3_large_100"  # timm mobilenetv3_large_100.ra_in1k through smp
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess(image_bgr: np.ndarray, size: int = INPUT_SIZE) -> torch.Tensor:
    """BGR uint8 image -> normalized (3, size, size) float tensor."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    x = rgb.astype(np.float32) / 255.0
    x = (x - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def normalize_corners(corners: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
    h, w = orig_hw
    return (np.asarray(corners, np.float32).reshape(4, 2) / np.array([w, h], np.float32))


def denormalize_corners(corners: np.ndarray, orig_hw: tuple[int, int]) -> np.ndarray:
    h, w = orig_hw
    return (np.asarray(corners, np.float32).reshape(4, 2) * np.array([w, h], np.float32))
