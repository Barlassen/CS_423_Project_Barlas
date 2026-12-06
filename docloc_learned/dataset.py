"""SmartDoc training data for M3 and M4.

Decoding full 1920x1080 frames every epoch is slow, so each split is resized
once to INPUT_SIZE x INPUT_SIZE and cached under <data root>/cache:

    smartdoc_<split>_n<every_nth>_<size>.jpg.npy   all frames as JPEG (q95) bytes, concatenated
    smartdoc_<split>_n<every_nth>_<size>.npz       offsets, corners, sizes and sample ids

Corners in the cache are in resized pixels (plain resize, so x and y are
scaled separately). The page mask is not stored; it is rasterized from the
corners when a sample is loaded, after augmentation, so image, mask and
corners always agree.

Coordinates are continuous: pixel (i, j) covers [i, i + 1) x [j, j + 1), so
scaling by size / width maps the whole frame onto the resized frame.

Build the caches with

    python -m docloc_learned.dataset --splits train val
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from docloc_core.data import data_root, load, read_image

from .common import INPUT_SIZE, preprocess

JPEG_QUALITY = 95


def cache_paths(split: str, every_nth: int = 5, size: int = INPUT_SIZE, root=None) -> tuple[Path, Path]:
    stem = data_root(root) / "cache" / f"smartdoc_{split}_n{every_nth}_{size}"
    return stem.with_suffix(".jpg.npy"), stem.with_suffix(".npz")


def _encode(sample, size: int):
    image = read_image(sample)
    h, w = image.shape[:2]
    small = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise RuntimeError(f"JPEG encoding failed for {sample.sample_id}")
    corners = sample.corners * np.array([size / w, size / h], np.float32)
    return buf.reshape(-1), corners, (h, w)


def build_cache(split: str, every_nth: int = 5, size: int = INPUT_SIZE, root=None,
                workers: int = 8, overwrite: bool = False) -> Path:
    images_path, meta_path = cache_paths(split, every_nth, size, root)
    if meta_path.exists() and images_path.exists() and not overwrite:
        return meta_path

    samples = load("smartdoc", split, every_nth=every_nth, root=root)
    if not samples:
        raise RuntimeError(f"no SmartDoc samples for split {split!r}")

    # cv2 releases the GIL while decoding, so threads are enough here.
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(lambda s: _encode(s, size), samples))

    lengths = np.array([len(r[0]) for r in results], np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    images_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to temporary names first so an interrupted build never leaves a
    # cache that looks complete.
    tmp_images = images_path.with_name(images_path.name + ".tmp.npy")
    tmp_meta = meta_path.with_name(meta_path.name + ".tmp.npz")
    np.save(tmp_images, np.concatenate([r[0] for r in results]))
    np.savez(
        tmp_meta,
        offsets=offsets,
        corners=np.stack([r[1] for r in results]).astype(np.float32),
        orig_hw=np.array([r[2] for r in results], np.int32),
        doc_size=np.array([s.doc_size for s in samples], np.int32),
        orig_corners=np.stack([s.corners for s in samples]).astype(np.float32),
        sample_id=np.array([s.sample_id for s in samples]),
        background=np.array([s.meta["background"] for s in samples]),
        size=np.int32(size),
    )
    os.replace(tmp_images, images_path)
    os.replace(tmp_meta, meta_path)
    return meta_path


class CachedFrames:
    """Read access to one cache. The JPEG buffer is memory-mapped."""

    def __init__(self, split: str, every_nth: int = 5, size: int = INPUT_SIZE, root=None):
        self.images_path, meta_path = cache_paths(split, every_nth, size, root)
        if not meta_path.exists():
            raise FileNotFoundError(f"{meta_path} not found; run python -m docloc_learned.dataset first")
        with np.load(meta_path) as meta:
            self.offsets = meta["offsets"]
            self.corners = meta["corners"]
            self.orig_hw = meta["orig_hw"]
            self.doc_size = meta["doc_size"]
            self.orig_corners = meta["orig_corners"]
            self.sample_id = meta["sample_id"]
            self.background = meta["background"]
            self.size = int(meta["size"])
        self._buffer = None

    def __len__(self):
        return len(self.offsets) - 1

    def image(self, i: int) -> np.ndarray:
        # Opened lazily so the object can be sent to DataLoader workers.
        if self._buffer is None:
            self._buffer = np.load(self.images_path, mmap_mode="r")
        data = np.asarray(self._buffer[self.offsets[i]:self.offsets[i + 1]])
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_buffer"] = None
        return state


def rasterize_mask(corners: np.ndarray, size: int) -> np.ndarray:
    """uint8 mask, 1 for pixels whose center lies inside the quad.

    cv2.fillPoly also fills every pixel the outline touches, which makes the
    page about half a pixel too large on each side, so the even-odd test is
    done directly on the pixel centers.
    """
    pts = np.asarray(corners, np.float64).reshape(-1, 2)
    centers = np.arange(size) + 0.5
    inside = np.zeros((size, size), bool)
    for (x1, y1), (x2, y2) in zip(pts, np.roll(pts, -1, axis=0)):
        crosses = (y1 > centers) != (y2 > centers)  # rows this edge crosses
        if not crosses.any():
            continue
        x_at = x1 + (centers - y1) * (x2 - x1) / (y2 - y1 if y2 != y1 else 1.0)
        inside ^= crosses[:, None] & (centers[None, :] < x_at[:, None])
    return inside.astype(np.uint8)


def _apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    # H acts on pixel-center coordinates, the corners are continuous.
    p = (np.asarray(pts, np.float64) - 0.5).reshape(-1, 1, 2)
    return (cv2.perspectiveTransform(p, H).reshape(-1, 2) + 0.5).astype(np.float32)


def random_homography(size: int, rng: np.random.Generator, max_rotation: float = 10.0,
                      scale_range=(0.9, 1.1), max_shift: float = 0.05,
                      max_perspective: float = 0.04) -> np.ndarray:
    """Small rotation, scale and shift around the center plus corner jitter."""
    c = (size - 1) / 2.0
    angle = rng.uniform(-max_rotation, max_rotation)
    scale = rng.uniform(*scale_range)
    A = cv2.getRotationMatrix2D((c, c), angle, scale)
    A[:, 2] += rng.uniform(-max_shift, max_shift, 2) * size

    src = np.array([[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]], np.float32)
    dst = src @ A[:, :2].T + A[:, 2]
    dst += rng.uniform(-max_perspective, max_perspective, (4, 2)) * size
    return cv2.getPerspectiveTransform(src, dst.astype(np.float32)).astype(np.float64)


def color_augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = image.astype(np.float32)
    if rng.random() < 0.8:
        alpha = rng.uniform(0.7, 1.3)  # contrast
        beta = rng.uniform(-30, 30)    # brightness
        img = img * alpha + beta
    if rng.random() < 0.5:
        hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8, 8)) % 180
        hsv[..., 1] *= rng.uniform(0.7, 1.3)
        img = cv2.cvtColor(np.clip(hsv, 0, [179, 255, 255]).astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.5))
    return img


def augment(image: np.ndarray, corners: np.ndarray, rng: np.random.Generator,
            p_geometric: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Random geometric and color changes. Corners keep their document order."""
    size = image.shape[0]
    if rng.random() < p_geometric:
        H = random_homography(size, rng)
        image = cv2.warpPerspective(image, H, (size, size), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        corners = _apply_homography(H, corners)
    return color_augment(image, rng), corners


class SmartDocCache(Dataset):
    """Batches in the format described in docloc_learned.common.

    Each item also carries doc_size (for the document-frame JI) and its index
    in the cache.
    """

    def __init__(self, split: str, every_nth: int = 5, size: int = INPUT_SIZE, root=None,
                 augment: bool = False, indices=None):
        self.frames = CachedFrames(split, every_nth, size, root)
        self.size = self.frames.size
        self.augment = augment
        self.indices = np.arange(len(self.frames)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        i = int(self.indices[k])
        image = self.frames.image(i)
        corners = self.frames.corners[i].copy()
        if self.augment:
            # Seeded per worker by the training script through np.random.
            rng = np.random.default_rng(np.random.randint(0, 2**31))
            image, corners = augment(image, corners, rng)
        mask = rasterize_mask(corners, self.size)
        return {
            "image": preprocess(image, self.size),
            "mask": torch.from_numpy(mask.astype(np.float32))[None],
            "corners": torch.from_numpy(corners / np.float32(self.size)),
            "doc_size": torch.from_numpy(self.frames.doc_size[i].astype(np.float32)),
            "index": i,
        }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the resized SmartDoc caches used for training.")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--every-nth", type=int, default=5)
    parser.add_argument("--size", type=int, default=INPUT_SIZE)
    parser.add_argument("--root", default=None, help="data root (default: $DOCLOC_DATA)")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    for split in args.splits:
        path = build_cache(split, args.every_nth, args.size, args.root, args.workers, args.overwrite)
        frames = CachedFrames(split, args.every_nth, args.size, args.root)
        mb = frames.images_path.stat().st_size / 2**20
        print(f"{split}: {len(frames)} frames, {mb:.0f} MB -> {path}")


if __name__ == "__main__":
    main()
