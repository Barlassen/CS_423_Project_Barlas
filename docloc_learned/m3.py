"""M3: page segmentation with a U-Net, then a quadrilateral fitted to the mask."""
from __future__ import annotations

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F

from docloc_core.api import order_corners

from .common import ENCODER, INPUT_SIZE, preprocess

MIN_AREA_FRAC = 0.002  # components smaller than this share of the mask are ignored


def build(encoder_name: str = ENCODER, pretrained: bool = True) -> torch.nn.Module:
    # timm encoders ("tu-") take True; the ImageNet tag is part of the timm name.
    weights = None
    if pretrained:
        weights = True if encoder_name.startswith("tu-") else "imagenet"
    return smp.Unet(encoder_name, encoder_weights=weights, classes=1)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    inter = (prob * target).sum(1)
    dice = (2 * inter + eps) / (prob.sum(1) + target.sum(1) + eps)
    return 1 - dice.mean()


def loss(outputs: torch.Tensor, batch: dict) -> torch.Tensor:
    mask = batch["mask"]
    return F.binary_cross_entropy_with_logits(outputs, mask) + dice_loss(outputs, mask)


def fit_quad(hull: np.ndarray) -> np.ndarray:
    """Four vertices approximating a convex hull (in mask pixel coordinates)."""
    hull = hull.reshape(-1, 1, 2).astype(np.float32)
    perimeter = cv2.arcLength(hull, True)
    # Grow epsilon until the polygon has 4 vertices.
    for frac in np.arange(0.005, 0.2, 0.005):
        approx = cv2.approxPolyDP(hull, frac * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32)
        if len(approx) == 3:
            # Skipped from 5+ to 3: one corner is almost on the line between
            # its neighbours (strong perspective). Put back the hull point
            # farthest outside the triangle.
            return _add_fourth_vertex(approx.reshape(3, 2), hull.reshape(-1, 2))
        if len(approx) < 3:
            break
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)


def _add_fourth_vertex(tri: np.ndarray, points: np.ndarray) -> np.ndarray:
    tri = tri.astype(np.float64)
    center = tri.mean(axis=0)
    best, best_edge, best_dist = None, 0, -1.0
    for j in range(3):
        a, b = tri[j], tri[(j + 1) % 3]
        n = np.array([b[1] - a[1], a[0] - b[0]]) / (np.linalg.norm(b - a) + 1e-9)
        if n @ (center - a) > 0:
            n = -n  # point away from the triangle
        dist = (points - a) @ n
        k = int(np.argmax(dist))
        if dist[k] > best_dist:
            best, best_edge, best_dist = points[k], j, dist[k]
    return np.insert(tri, best_edge + 1, best, axis=0).astype(np.float32)


def _edge_lines(quad: np.ndarray):
    """Outward unit normals n and offsets c of the edges (n . x = c), or None."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    x, y = q[:, 0], q[:, 1]
    sign = np.sign(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    t = np.roll(q, -1, axis=0) - q
    length = np.linalg.norm(t, axis=1)
    if sign == 0 or np.any(length < 1e-6):
        return None
    normals = sign * np.stack([t[:, 1], -t[:, 0]], axis=1) / length[:, None]
    return normals, np.sum(normals * q, axis=1)


def _intersect_edges(normals: np.ndarray, offsets: np.ndarray, quad: np.ndarray, max_move: float) -> np.ndarray:
    """Corner i is where edge i - 1 meets edge i.

    Returns quad unchanged if a corner would move more than max_move, which
    happens when two neighbouring edges are almost parallel.
    """
    out = np.empty((4, 2))
    for i in range(4):
        A = np.array([normals[i - 1], normals[i]])
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        out[i] = np.linalg.solve(A, [offsets[i - 1], offsets[i]])
    if np.abs(out - quad).max() > max_move:
        return quad
    return out.astype(np.float32)


def refine_quad(quad: np.ndarray, points: np.ndarray, max_dist: float = 2.0,
                max_move: float = 8.0) -> np.ndarray:
    """Refit each edge as a least-squares line through the nearby contour points.

    The vertices from approxPolyDP are single contour pixels, which is coarse
    at 384 px (one pixel is about five in a SmartDoc frame). Only points close
    to the edge and away from its ends are used, so dents from fingers or
    occluders do not pull the line.
    """
    lines = _edge_lines(quad)
    if lines is None:
        return quad
    normals, offsets = lines[0].copy(), lines[1].copy()
    pts = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.asarray(quad, np.float64).reshape(4, 2)
    for i in range(4):
        a, t = q[i], q[(i + 1) % 4] - q[i]
        along = (pts - a) @ t / (t @ t)
        dist = np.abs(pts @ normals[i] - offsets[i])
        near = pts[(dist <= max_dist) & (along > 0.1) & (along < 0.9)]
        if len(near) < 5:
            continue
        vx, vy, x0, y0 = cv2.fitLine(near.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        n = np.array([vy, -vx], np.float64)
        if n @ normals[i] < 0:
            n = -n
        normals[i], offsets[i] = n, n @ [x0, y0]
    return _intersect_edges(normals, offsets, quad, max_move)


def to_region_boundary(quad: np.ndarray) -> np.ndarray:
    """Move edges fitted through boundary pixel centers out to the region boundary.

    Along an edge with unit normal n, the centers of the outermost pixels lie
    on average 0.5 * max(|n_x|, |n_y|) inside the true edge (0.5 px for an
    axis-aligned edge, about 0.35 px at 45 degrees).
    """
    lines = _edge_lines(quad)
    if lines is None:
        return quad
    normals, offsets = lines
    return _intersect_edges(normals, offsets + 0.5 * np.abs(normals).max(axis=1), quad, 2.0)


def mask_to_quad(mask: np.ndarray) -> np.ndarray | None:
    """Quad around the largest component of a binary mask, or None.

    Coordinates are pixel-center coordinates of the mask.
    """
    mask = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[k, cv2.CC_STAT_AREA] < MIN_AREA_FRAC * mask.size:
        return None
    component = (labels == k).astype(np.uint8)
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    quad = refine_quad(fit_quad(cv2.convexHull(contour)), contour)
    return to_region_boundary(quad)


def decode(outputs: torch.Tensor, orig_hw, threshold: float = 0.5) -> list[np.ndarray | None]:
    """Corners in original image pixels for every item of the batch.

    orig_hw is one (height, width) for the whole batch or a list with one per
    item. Items without a usable mask give None.
    """
    prob = torch.sigmoid(outputs.detach().float()).cpu().numpy()[:, 0]
    if isinstance(orig_hw, tuple) or np.ndim(orig_hw) == 1:
        orig_hw = [tuple(orig_hw)] * len(prob)

    quads = []
    for p, (h, w) in zip(prob, orig_hw):
        quad = mask_to_quad(p > threshold)
        if quad is None:
            quads.append(None)
            continue
        mh, mw = p.shape
        # mask pixel centers -> continuous coordinates -> original image
        quad = (quad + 0.5) * np.array([w / mw, h / mh], np.float32)
        quads.append(order_corners(quad))
    return quads


class SegM3:
    name = "M3"

    def __init__(self, weights, device: str = "cpu", threshold: float = 0.5):
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        self.size = int(ckpt.get("input_size", INPUT_SIZE))
        self.model = build(ckpt.get("encoder", ENCODER), pretrained=False)
        self.model.load_state_dict(ckpt["model"])
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.threshold = threshold

    def predict(self, image_bgr: np.ndarray) -> np.ndarray | None:
        x = preprocess(image_bgr, self.size)[None].to(self.device)
        with torch.inference_mode():
            logits = self.model(x)
        return decode(logits, image_bgr.shape[:2], self.threshold)[0]
