"""M4: corner heatmap regression.

The MobileNetV3 encoder from M3 feeds a small FPN-style decoder that goes back
to stride 4 (96 x 96 for a 384 input) and predicts one heatmap per corner in
TL, TR, BR, BL order. Each corner is the soft-argmax of its heatmap, so the
whole model is trained end to end on corner coordinates.

We do not use smp.Unet(classes=4) here: it decodes to full resolution, which
costs extra decoder layers and a softmax over 147k pixels per corner, while the
soft-argmax already gives sub-pixel positions from a stride-4 map.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from segmentation_models_pytorch.encoders import get_encoder

from docloc_learned.common import ENCODER, INPUT_SIZE, denormalize_corners, preprocess

NUM_CORNERS = 4
DECODER_CHANNELS = 64
SIGMA = 2.0  # std of the target gaussians, in heatmap pixels
HEATMAP_WEIGHT = 0.01


def _conv_bn_relu(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class CornerHeatmapNet(nn.Module):
    def __init__(self, encoder_name: str = ENCODER, pretrained: bool = True,
                 channels: int = DECODER_CHANNELS, temperature: float = 1.0):
        super().__init__()
        weights = None
        if pretrained:
            # timm encoders ("tu-...") take True; the tag in the name picks the weights
            weights = True if encoder_name.startswith("tu-") else "imagenet"
        self.encoder = get_encoder(encoder_name, in_channels=3, depth=5, weights=weights)
        # encoder outputs: input, then strides 2, 4, 8, 16, 32; we use 4..32
        enc_ch = self.encoder.out_channels[2:]
        self.lateral = nn.ModuleList(nn.Conv2d(c, channels, 1) for c in enc_ch)
        self.smooth = nn.Sequential(_conv_bn_relu(channels, channels),
                                    _conv_bn_relu(channels, channels))
        self.head = nn.Conv2d(channels, NUM_CORNERS, 1)
        # Fixed softmax temperature; the network can still sharpen the maps by
        # scaling its logits.
        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)[2:]
        p = self.lateral[-1](feats[-1])
        for lat, f in zip(reversed(self.lateral[:-1]), reversed(feats[:-1])):
            p = F.interpolate(p, size=f.shape[-2:], mode="bilinear", align_corners=False)
            p = p + lat(f)
        return self.head(self.smooth(p)) / self.temperature


def build(encoder_name: str = ENCODER, pretrained: bool = True, **kwargs) -> nn.Module:
    return CornerHeatmapNet(encoder_name, pretrained, **kwargs)


def _grid(h: int, w: int, device, dtype):
    # pixel centres in normalized [0, 1] image coordinates
    xs = (torch.arange(w, device=device, dtype=dtype) + 0.5) / w
    ys = (torch.arange(h, device=device, dtype=dtype) + 0.5) / h
    return xs, ys


def spatial_softmax(logits: torch.Tensor) -> torch.Tensor:
    b, k, h, w = logits.shape
    return logits.reshape(b, k, h * w).softmax(-1).reshape(b, k, h, w)


def soft_argmax(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 4, H, W) logits -> normalized (B, 4, 2) corners and the probability maps.

    The result is an expectation over pixel centres, so every corner stays
    inside the image (within [0.5/W, 1 - 0.5/W]). Pages that are cut off by
    the frame therefore get their missing corners clamped to the border.
    """
    prob = spatial_softmax(logits)
    xs, ys = _grid(*logits.shape[-2:], logits.device, logits.dtype)
    x = (prob.sum(-2) * xs).sum(-1)
    y = (prob.sum(-1) * ys).sum(-1)
    return torch.stack([x, y], -1), prob


def gaussian_targets(corners: torch.Tensor, h: int, w: int, sigma: float = SIGMA) -> torch.Tensor:
    """Gaussians with peak 1 centred on the normalized corners, shape (B, 4, h, w)."""
    xs, ys = _grid(h, w, corners.device, corners.dtype)
    cx = corners[..., 0, None] * w  # (B, 4, 1) in heatmap pixels
    cy = corners[..., 1, None] * h
    gx = torch.exp(-((xs * w - cx) ** 2) / (2 * sigma**2))  # (B, 4, w)
    gy = torch.exp(-((ys * h - cy) ** 2) / (2 * sigma**2))  # (B, 4, h)
    return gy[..., :, None] * gx[..., None, :]


def loss(outputs: torch.Tensor, batch: dict, heatmap_weight: float = HEATMAP_WEIGHT,
         sigma: float = SIGMA) -> torch.Tensor:
    target = batch["corners"].to(outputs.device, outputs.dtype)
    pred, prob = soft_argmax(outputs)
    coord_loss = (pred - target).abs().mean()

    # Heatmap term: the probability map is scaled so a perfect gaussian of
    # width sigma has peak 1, then compared with the target by squared error
    # summed over the map. Corners outside the frame are left out here because
    # a softmax map cannot represent them; the L1 term still pulls them to the
    # border.
    h, w = outputs.shape[-2:]
    gauss = gaussian_targets(target, h, w, sigma)
    scaled = prob * (2 * np.pi * sigma**2)
    inside = ((target >= 0) & (target <= 1)).all(-1).to(outputs.dtype)  # (B, 4)
    hm_err = ((scaled - gauss) ** 2).sum((-2, -1))
    hm_loss = (hm_err * inside).sum() / inside.sum().clamp(min=1)

    return coord_loss + heatmap_weight * hm_loss


def decode(outputs: torch.Tensor, orig_hw) -> list[np.ndarray]:
    """Corners in original image pixels, one (4, 2) array per batch item.

    orig_hw is either one (height, width) pair for the whole batch or a
    sequence with one pair per item.
    """
    with torch.no_grad():
        corners, _ = soft_argmax(outputs.float())
    corners = corners.cpu().numpy()
    hw = np.asarray(orig_hw, dtype=np.int64).reshape(-1, 2)
    if len(hw) == 1:
        hw = np.repeat(hw, len(corners), axis=0)
    return [denormalize_corners(c, (int(h), int(w))) for c, (h, w) in zip(corners, hw)]


def _state_dict(ckpt):
    if isinstance(ckpt, dict):
        for key in ("model", "state_dict"):
            if key in ckpt:
                return ckpt[key]
    return ckpt


class HeatmapM4:
    name = "M4"

    def __init__(self, weights: str | None = None, device: str = "cpu",
                 encoder_name: str = ENCODER, input_size: int = INPUT_SIZE):
        self.device = torch.device(device)
        self.input_size = input_size
        self.model = build(encoder_name, pretrained=False)
        if weights is not None:
            ckpt = torch.load(weights, map_location="cpu", weights_only=True)
            self.model.load_state_dict(_state_dict(ckpt))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, image_bgr: np.ndarray) -> np.ndarray | None:
        x = preprocess(image_bgr, self.input_size).unsqueeze(0).to(self.device)
        out = self.model(x)
        # Soft-argmax keeps every corner inside the image, so this method never
        # predicts a corner beyond the frame border (unlike M2). It always
        # returns a quadrilateral, never None.
        return decode(out, image_bgr.shape[:2])[0].astype(np.float32)
