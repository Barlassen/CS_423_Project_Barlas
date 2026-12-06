import numpy as np
import torch

from docloc_learned import m4
from docloc_learned.common import INPUT_SIZE


def _peaked(points, h=96, w=96, height=30.0):
    """Logits with a single sharp peak per corner at the given normalized points."""
    logits = torch.zeros(1, 4, h, w)
    for k, (x, y) in enumerate(points):
        logits[0, k, int(y * h), int(x * w)] = height
    return logits


def test_output_shape():
    model = m4.build(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, INPUT_SIZE, INPUT_SIZE))
    assert tuple(out.shape) == (2, 4, INPUT_SIZE // 4, INPUT_SIZE // 4)


def test_soft_argmax_peaks():
    pts = [(0.1, 0.2), (0.8, 0.15), (0.9, 0.9), (0.05, 0.75)]
    corners, prob = m4.soft_argmax(_peaked(pts))
    assert torch.allclose(prob.sum((-2, -1)), torch.ones(1, 4))
    # the peak sits in a pixel whose centre is within half a pixel of the point
    assert np.abs(corners[0].numpy() - np.array(pts)).max() <= 0.5 / 96 + 1e-6


def test_soft_argmax_stays_inside():
    corners, _ = m4.soft_argmax(torch.randn(3, 4, 96, 96) * 10)
    assert corners.min() > 0 and corners.max() < 1


def test_decode_to_pixels():
    pts = [(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)]
    out = _peaked(pts).repeat(2, 1, 1, 1)
    single = m4.decode(out, (480, 640))
    per_item = m4.decode(out, [(480, 640), (960, 1280)])
    expected = np.array(pts) * [640, 480]
    assert len(single) == 2 and single[0].shape == (4, 2)
    assert np.abs(single[1] - expected).max() < 640 / 96
    assert np.allclose(per_item[1], per_item[0] * 2, atol=1e-3)


def test_gaussian_target_peak():
    corners = torch.tensor([[[0.5, 0.5], [0.1, 0.9], [0.0, 0.0], [1.2, 0.5]]])
    g = m4.gaussian_targets(corners, 96, 96)
    assert g.shape == (1, 4, 96, 96)
    assert g[0, 0].max() > 0.9
    assert g[0, 3].max() < 1e-6  # far outside the frame


def test_loss_decreases():
    torch.manual_seed(0)
    model = m4.build(pretrained=False)
    model.train()
    batch = {
        "image": torch.randn(2, 3, 128, 128),
        "corners": torch.tensor([
            [[0.2, 0.2], [0.8, 0.25], [0.75, 0.8], [0.15, 0.85]],
            [[0.3, 0.1], [0.9, 0.2], [0.85, 0.9], [-0.05, 0.7]],
        ]),
    }
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(15):
        opt.zero_grad()
        value = m4.loss(model(batch["image"]), batch)
        value.backward()
        opt.step()
        losses.append(value.item())
    assert np.isfinite(losses).all()
    assert losses[-1] < 0.7 * losses[0]


def test_predictor_without_weights():
    method = m4.HeatmapM4(weights=None)
    img = np.random.default_rng(0).integers(0, 255, (300, 400, 3), dtype=np.uint8)
    pred = method.predict(img)
    assert pred.shape == (4, 2) and pred.dtype == np.float32
    assert (pred[:, 0] >= 0).all() and (pred[:, 0] <= 400).all()
    assert (pred[:, 1] >= 0).all() and (pred[:, 1] <= 300).all()


def test_predictor_loads_checkpoint(tmp_path):
    model = m4.build(pretrained=False)
    path = tmp_path / "m4.pt"
    torch.save({"model": model.state_dict()}, path)
    method = m4.HeatmapM4(weights=str(path))
    img = np.zeros((240, 320, 3), np.uint8)
    assert method.predict(img).shape == (4, 2)
