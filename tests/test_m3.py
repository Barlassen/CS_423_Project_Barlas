import json

import numpy as np
import torch

from docloc_core.api import Method
from docloc_core.metrics import ji_image
from docloc_learned import m3, train
from docloc_learned.dataset import rasterize_mask


def test_mask_to_quad_recovers_quad():
    corners = np.array([[60, 40], [300, 70], [280, 330], [50, 310]], np.float32)
    mask = rasterize_mask(corners, 384)
    mask[5:12, 5:12] = 1  # small blob that must be ignored
    quad = m3.mask_to_quad(mask)
    assert quad.shape == (4, 2)
    assert ji_image(quad + 0.5, corners) > 0.98


def test_mask_to_quad_empty():
    assert m3.mask_to_quad(np.zeros((64, 64), np.uint8)) is None


def test_decode_scales_to_original_image():
    corners = np.array([[40, 50], [330, 40], [340, 320], [30, 330]], np.float32)
    mask = rasterize_mask(corners, 384).astype(np.float32)
    logits = torch.from_numpy((mask * 20 - 10)[None, None])
    (quad,) = m3.decode(logits, (1080, 1920))
    expected = corners * np.array([1920 / 384, 1080 / 384], np.float32)
    assert ji_image(quad, expected) > 0.98
    # geometric order TL, TR, BR, BL
    assert quad[0].sum() == quad.sum(axis=1).min()


def test_loss_prefers_correct_mask():
    mask = torch.zeros(2, 1, 32, 32)
    mask[:, :, 8:24, 8:24] = 1
    batch = {"mask": mask}
    good = m3.loss(mask * 20 - 10, batch)
    bad = m3.loss(10 - mask * 20, batch)
    assert good < 0.05 < bad


def test_predictor_from_checkpoint(tmp_path):
    model = m3.build(pretrained=False)
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "encoder": m3.ENCODER, "input_size": 384}, path)
    predictor = m3.SegM3(weights=path, device="cpu")
    assert isinstance(predictor, Method)
    out = predictor.predict(np.zeros((240, 320, 3), np.uint8))
    assert out is None or out.shape == (4, 2)


def test_training_loop_runs(fake_root, monkeypatch):
    # every_nth=1 so the tiny fake set is used as is
    out = fake_root / "run"
    train.main(["--model", "m3", "--out", str(out), "--epochs", "1", "--batch-size", "2",
                "--every-nth", "1", "--data-root", str(fake_root), "--workers", "0",
                "--device", "cpu", "--no-pretrained"])
    metrics = json.loads((out / "metrics.json").read_text())
    assert (out / "best.pt").exists()
    assert metrics["best_epoch"] == 1 and metrics["n_train"] == 6 and metrics["n_val"] == 4
    assert 0.0 <= metrics["best_val_ji"] <= 1.0
