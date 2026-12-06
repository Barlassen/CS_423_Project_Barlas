"""Scan a single photo with one of the methods.

Finds the page corners, rectifies the page with docloc_core.rectify and saves
the input with the detected quadrilateral next to the rectified page.

    python scripts/demo.py photo.jpg --method m4 --out scan.png
    python scripts/demo.py photo.jpg --method m3 --weights ~/CS423/weights/m3_s1/best.pt
    python scripts/demo.py photo.jpg --method m1 --rectified page.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_eval import DEFAULT_WEIGHTS, LEARNED, METHOD_LABELS, METHODS, weights_path  # noqa: E402

CORNER_NAMES = ("TL", "TR", "BR", "BL")
QUAD_COLOR = (0, 200, 0)
TL_COLOR = (0, 0, 255)


def draw_quad(image: np.ndarray, corners: np.ndarray, thickness: int | None = None) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    t = thickness or max(2, round(max(h, w) / 400))
    # Corners may lie far outside the image; clip so the int conversion stays sane.
    pts = np.clip(np.asarray(corners, np.float64).reshape(4, 2), -10 * max(h, w), 10 * max(h, w))
    pts = np.round(pts).astype(np.int32)
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, QUAD_COLOR, t, cv2.LINE_AA)
    for i, (x, y) in enumerate(pts):
        color = TL_COLOR if i == 0 else QUAD_COLOR
        cv2.circle(out, (int(x), int(y)), 3 * t, color, -1, cv2.LINE_AA)
        cv2.putText(out, CORNER_NAMES[i], (int(x) + 4 * t, int(y) - 4 * t),
                    cv2.FONT_HERSHEY_SIMPLEX, t / 2.5, color, t, cv2.LINE_AA)
    return out


def _fit_height(image: np.ndarray, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    return cv2.resize(image, (max(1, round(w * height / h)), height), interpolation=cv2.INTER_AREA)


def side_by_side(left: np.ndarray, right: np.ndarray, height: int = 900, gap: int = 16) -> np.ndarray:
    left, right = _fit_height(left, height), _fit_height(right, height)
    spacer = np.full((height, gap, 3), 255, np.uint8)
    return np.hstack([left, spacer, right])


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.putText(out, text, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def load_demo_method(key: str, weights=None, device: str = "cpu"):
    from docloc_core.evaluate import load_method

    kwargs = {}
    if key in LEARNED:
        weights = Path(weights) if weights else weights_path(key, 0, DEFAULT_WEIGHTS)
        if not weights.exists():
            raise FileNotFoundError(f"weights not found: {weights}")
        kwargs = {"weights": str(weights), "device": device}
    return load_method(METHODS[key], kwargs)


def scan(image: np.ndarray, method, long_side: int = 1200, height: int = 900):
    """Return (corners or None, rectified page or None, side-by-side figure)."""
    from docloc_core.rectify import warp_document

    corners = method.predict(image)
    if corners is None:
        left = label(_fit_height(image, height), "no page found")
        return None, None, left
    corners = np.asarray(corners, np.float32).reshape(4, 2)
    page = warp_document(image, corners, long_side=long_side)
    return corners, page, side_by_side(draw_quad(image, corners), page, height)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Detect and rectify the page in one photo.")
    ap.add_argument("image")
    ap.add_argument("--method", default="m4", choices=list(METHODS))
    ap.add_argument("--weights", default=None, help="weights for m3/m4 (default: seed 0)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="side-by-side figure (default: <image>_<method>.png)")
    ap.add_argument("--rectified", default=None, help="also save the rectified page here")
    ap.add_argument("--long-side", type=int, default=1200)
    ap.add_argument("--height", type=int, default=900, help="height of the figure")
    args = ap.parse_args(argv)

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        print(f"cannot read {args.image}")
        return 1
    try:
        method = load_demo_method(args.method, args.weights, args.device)
    except FileNotFoundError as e:
        print(e)
        return 1
    corners, page, figure = scan(image, method, args.long_side, args.height)

    src = Path(args.image)
    out = Path(args.out) if args.out else src.with_name(f"{src.stem}_{args.method}.png")
    cv2.imwrite(str(out), figure)
    if corners is None:
        print(f"{METHOD_LABELS[args.method]}: no page found; wrote {out}")
        return 2
    print(f"{METHOD_LABELS[args.method]} corners (TL, TR, BR, BL):")
    for name, (x, y) in zip(CORNER_NAMES, corners):
        print(f"  {name}: {x:8.1f} {y:8.1f}")
    if args.rectified:
        cv2.imwrite(args.rectified, page)
        print(f"wrote {args.rectified}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
