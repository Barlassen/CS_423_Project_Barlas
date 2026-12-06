import numpy as np
import pytest

from docloc_learned import registry
from docloc_learned.common import (
    INPUT_SIZE,
    denormalize_corners,
    normalize_corners,
    preprocess,
)


def test_preprocess_shape_and_range():
    img = np.full((480, 640, 3), 255, np.uint8)
    x = preprocess(img)
    assert tuple(x.shape) == (3, INPUT_SIZE, INPUT_SIZE)
    # white pixels map to (1 - mean) / std per channel
    assert np.allclose(x[:, 0, 0].numpy(), [2.2489, 2.4286, 2.64], atol=1e-3)


def test_corner_round_trip():
    corners = np.array([[10, 20], [600, 15], [630, 470], [5, 460]], np.float32)
    hw = (480, 640)
    norm = normalize_corners(corners, hw)
    assert norm.max() <= 1.0
    assert np.allclose(denormalize_corners(norm, hw), corners)


def test_registry_names():
    assert set(registry.MODELS) == {"m3", "m4"}
    assert set(registry.PREDICTORS) == set(registry.MODELS)
    with pytest.raises(KeyError):
        registry.get_module("m5")
