"""Sample grid: one image per class, each corruption, with and without preprocessing."""
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, CORRUPTIONS, PRE_DEFAULT, imread, imwrite, preprocess

ROOT = Path(__file__).absolute().parents[1]


def main(pre=PRE_DEFAULT):
    test = (ROOT / "data/yolo/splits/test.txt").read_text().split()
    picks = [next(n for n in test if n.startswith(c)) for c in CLASSES]
    rows = []
    for n in picks:
        stem = Path(n).stem
        row = [imread(ROOT / "data/corrupted" / c / "images" / f"{stem}.png") for c in CORRUPTIONS]
        rows.append(np.hstack(row))
        rows.append(np.hstack([preprocess(x, **pre) for x in row]))
    grid = np.vstack(rows)
    head = np.full((30, grid.shape[1]), 255, np.uint8)
    for i, c in enumerate(CORRUPTIONS):
        cv2.putText(head, c, (i * 200 + 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    out = ROOT / "results" / "corruption_grid.png"
    imwrite(out, np.vstack([head, grid]))
    print(out)


if __name__ == "__main__":
    main()
