import numpy as np

from docloc_learned.dataset import (
    CachedFrames,
    SmartDocCache,
    augment,
    build_cache,
    cache_paths,
    rasterize_mask,
)


def test_rasterize_mask_area():
    corners = np.array([[10, 10], [30, 10], [30, 20], [10, 20]], np.float32)
    mask = rasterize_mask(corners, 40)
    assert mask.sum() == 20 * 10
    assert mask[15, 20] == 1 and mask[5, 5] == 0


def test_build_cache_and_items(fake_root):
    build_cache("train", every_nth=1, size=64, root=fake_root, workers=2)
    images_path, meta_path = cache_paths("train", 1, 64, fake_root)
    assert images_path.exists() and meta_path.exists()

    frames = CachedFrames("train", every_nth=1, size=64, root=fake_root)
    assert len(frames) == 6
    assert frames.image(0).shape == (64, 64, 3)
    # corners are scaled separately in x and y
    scale = np.array([64 / 192, 64 / 108], np.float32)
    assert np.allclose(frames.corners, frames.orig_corners * scale, atol=1e-4)

    item = SmartDocCache("train", every_nth=1, size=64, root=fake_root)[0]
    assert tuple(item["image"].shape) == (3, 64, 64)
    assert tuple(item["mask"].shape) == (1, 64, 64)
    assert tuple(item["corners"].shape) == (4, 2)
    assert np.allclose(item["corners"].numpy() * 64, frames.corners[0])
    assert np.allclose(item["doc_size"].numpy(), [2100, 2970])


def test_augment_keeps_image_and_corners_aligned():
    size = 128
    corners = np.array([[30, 25], [100, 30], [95, 105], [35, 100]], np.float32)
    image = np.zeros((size, size, 3), np.uint8)
    image[rasterize_mask(corners, size) > 0] = 255
    rng = np.random.default_rng(3)
    for _ in range(10):
        out, new = augment(image, corners, rng, p_geometric=1.0)
        page = out.mean(axis=2) > 127
        mask = rasterize_mask(new, size) > 0
        iou = (page & mask).sum() / (page | mask).sum()
        assert iou > 0.95
        # still TL, TR, BR, BL: no flips, only small rotations
        assert new[0, 0] < new[1, 0] and new[3, 0] < new[2, 0]
        assert new[0, 1] < new[3, 1] and new[1, 1] < new[2, 1]
