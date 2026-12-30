"""Error analysis (seed 0, INT8 clean-calibrated): pick the test images with
the most missed defects under noise sigma=0.08 for the baseline, and draw
ground truth (green), baseline detections and gated-median detections
(conf >= 0.25) side by side. Writes results/errors/*.png and errors.csv."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, imread, imwrite, preprocess
from eval_onnx import OnnxBackend
from evalcore import CONF_OP, box_iou, decode, nms, read_labels, to_input

ROOT = Path(__file__).absolute().parents[1]
OUT = ROOT / "results" / "errors"


def detect(be, g, pre=None):
    x = to_input(preprocess(g, **pre) if pre else g)
    d = nms(*decode(be.infer(x)))
    d[:, :4] *= g.shape[0] / 640.0
    return d[d[:, 4] >= CONF_OP]


def draw(g, boxes, color, gt=None):
    im = cv2.cvtColor(cv2.resize(g, (400, 400), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    for b in boxes:
        x1, y1, x2, y2 = (np.array(b[1:5] if gt is not None else b[:4]) * 2).astype(int)   # etiket: cls, x1..y2
        cv2.rectangle(im, (x1, y1), (x2, y2), color, 2)
        name = CLASSES[int(b[5])][:8] if gt is None else CLASSES[int(b[0])][:8]
        cv2.putText(im, name, (x1 + 2, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return im


def missed(det, gt):
    if len(gt) == 0:
        return 0
    if len(det) == 0:
        return len(gt)
    iou = box_iou(gt[:, 1:], det[:, :4]) * (gt[:, :1] == det[:, 5][None, :])
    return int((iou.max(1) < 0.5).sum())


def main(n=6, corruption="noise_l"):
    OUT.mkdir(parents=True, exist_ok=True)
    be = OnnxBackend(ROOT / "models/s0/int8_clean.onnx")
    gated = json.loads((ROOT / "results/preprocess_gated.json").read_text())
    folder = ROOT / "data/corrupted" / corruption
    cand = []
    for p in sorted((folder / "images").glob("*.png")):
        g = imread(p)
        gt = read_labels(folder / "labels" / (p.stem + ".txt"), 200, 200)
        d0 = detect(be, g)
        cand.append((missed(d0, gt), p, g, gt, d0))
    cand.sort(key=lambda t: -t[0])
    picked, seen = [], set()
    for t in cand:                       # one image per class where possible
        cls = t[1].stem.rsplit("_", 1)[0]
        if cls not in seen:
            picked.append(t); seen.add(cls)
        if len(picked) == n:
            break
    rows = []
    for m0, p, g, gt, d0 in picked:
        d1 = detect(be, g, gated)
        clean = imread(ROOT / "data/corrupted/clean/images" / p.name)
        dc = detect(be, clean)
        panel = np.hstack([draw(clean, gt, (0, 200, 0), gt=True), draw(clean, dc, (255, 120, 0)),
                           draw(g, d0, (0, 0, 255)), draw(g, d1, (255, 0, 255))])
        imwrite(OUT / f"{p.stem}_{corruption}.png", panel)
        rows.append({"image": p.stem, "corruption": corruption, "n_gt": len(gt),
                     "missed_clean": missed(dc, gt), "missed_baseline": m0, "missed_gated": missed(d1, gt),
                     "false_pos_baseline": max(len(d0) - (len(gt) - m0), 0)})
        print(rows[-1])
    with open(OUT / "errors.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
