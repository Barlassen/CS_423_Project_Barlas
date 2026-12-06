import csv

import cv2
import numpy as np
import pytest

FIELDS = ["sample_id", "split", "background", "doc_type", "doc_id", "video", "frame_index",
          "image_path", "doc_w", "doc_h", "tl_x", "tl_y", "tr_x", "tr_y", "br_x", "br_y", "bl_x", "bl_y"]


def draw_page(corners, hw=(108, 192)):
    image = np.full((*hw, 3), 40, np.uint8)
    cv2.fillPoly(image, [np.round(corners).astype(np.int32)], (230, 230, 230))
    return image


@pytest.fixture
def fake_root(tmp_path):
    """A tiny SmartDoc-like data root: 6 training and 4 validation frames."""
    rng = np.random.default_rng(0)
    rows = []
    for doc_id, n in (("001", 6), ("004", 4)):
        folder = tmp_path / "raw" / "smartdoc" / f"doc{doc_id}"
        folder.mkdir(parents=True)
        for k in range(n):
            base = np.array([[50, 20], [140, 25], [135, 90], [55, 85]], np.float32)
            corners = base + rng.uniform(-5, 5, base.shape).astype(np.float32)
            rel = f"raw/smartdoc/doc{doc_id}/frame_{k:04d}.png"
            cv2.imwrite(str(tmp_path / rel), draw_page(corners))
            row = {
                "sample_id": f"background01_datasheet{doc_id}_{k:04d}", "split": "",
                "background": "background01", "doc_type": "datasheet", "doc_id": doc_id,
                "video": f"background01_datasheet{doc_id}", "frame_index": k, "image_path": rel,
                "doc_w": 2100, "doc_h": 2970,
            }
            row.update({f: f"{v:.3f}" for f, v in zip(FIELDS[10:], corners.reshape(-1))})
            rows.append(row)
    (tmp_path / "smartdoc").mkdir()
    with open(tmp_path / "smartdoc" / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path
