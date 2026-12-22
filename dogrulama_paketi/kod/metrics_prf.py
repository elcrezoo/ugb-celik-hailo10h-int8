"""Precision, recall, F1 and a detection confusion matrix from saved detections.

Operating point: confidence >= 0.25, IoU >= 0.5 (the same point as the per-class
recall in evalcore.py). Matching is the usual detection-confusion-matrix rule:
each ground-truth box is paired with at most one detection of IoU >= 0.5
(highest IoU first, any class). A pair with the right class is a TP; a pair with
the wrong class is a class confusion (FP for the predicted class, FN for the true
class); an unpaired detection is a background FP; an unpaired ground truth is a
missed FN.

Inputs : a detections pickle {key: {image_stem: det[n,6] = x1,y1,x2,y2,conf,cls}}
         written by eval_hailo.py --dets or eval_dets_pc.py
Outputs: <prefix>prf.csv   one row per key and class (+ "all"): TP, FP, FN, P, R, F1
         <prefix>confusion.npz  confusion matrices per key (7x7, last row/col = background)
"""
import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from common import CLASSES, imread
from evalcore import box_iou, read_labels

ROOT = Path(__file__).absolute().parents[1]
CONF, IOU = 0.25, 0.5
NC = len(CLASSES)


def confusion(det, gt):
    """(NC+1)x(NC+1) matrix, rows = predicted class, cols = true class; index NC = background."""
    m = np.zeros((NC + 1, NC + 1), int)
    det = det[det[:, 4] >= CONF]
    if len(gt) and len(det):
        iou = box_iou(gt[:, 1:], det[:, :4])
        g, d = np.nonzero(iou >= IOU)
        pairs = sorted(zip(g, d), key=lambda x: -iou[x[0], x[1]])
        ug, ud = set(), set()
        for gi, di in pairs:
            if gi in ug or di in ud:
                continue
            ug.add(gi); ud.add(di)
            m[int(det[di, 5]), int(gt[gi, 0])] += 1
    else:
        ug, ud = set(), set()
    for gi in range(len(gt)):
        if gi not in ug:
            m[NC, int(gt[gi, 0])] += 1
    for di in range(len(det)):
        if di not in ud:
            m[int(det[di, 5]), NC] += 1
    return m


def prf_from_matrix(m):
    rows = []
    tp = np.diag(m)[:NC]
    fp = m[:NC, :].sum(1) - tp
    fn = m[:, :NC].sum(0) - tp
    for c in range(NC):
        rows.append((CLASSES[c], tp[c], fp[c], fn[c]))
    rows.append(("all", tp.sum(), fp.sum(), fn.sum()))
    out = []
    for name, t, f, n in rows:
        p = t / (t + f) if t + f else 0.0
        r = t / (t + n) if t + n else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"class": name, "tp": int(t), "fp": int(f), "fn": int(n), "precision": p, "recall": r, "f1": f1})
    return out


def gt_for(corruption, cache={}):
    if corruption not in cache:
        folder = ROOT / "data" / "corrupted" / corruption
        g = {}
        for p in sorted((folder / "images").glob("*.png")):
            h, w = imread(p).shape[:2]
            g[p.stem] = read_labels(folder / "labels" / (p.stem + ".txt"), w, h)
        cache[corruption] = g
    return cache[corruption]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pickles", nargs="+")
    ap.add_argument("--platform", required=True, help="label written to the csv, e.g. hailo10h or pc_ort")
    ap.add_argument("--out", required=True, help="output prefix, e.g. results/hailo_")
    a = ap.parse_args()
    rows, mats = [], {}
    for pk in a.pickles:
        dets = pickle.load(open(pk, "rb"))
        for key, per_img in dets.items():
            seed, model, pre, cor = key
            gts = gt_for(cor)
            m = sum(confusion(per_img[s], gts[s]) for s in gts)
            mats["|".join(map(str, key))] = m
            for r in prf_from_matrix(m):
                rows.append({"platform": a.platform, "seed": seed, "model": model, "preprocess": pre, "corruption": cor, **r})
    pd.DataFrame(rows).to_csv(f"{a.out}prf.csv", index=False)
    np.savez_compressed(f"{a.out}confusion.npz", **mats)
    df = pd.DataFrame(rows)
    print(df[df["class"] == "all"].groupby(["model", "preprocess", "corruption"])[["precision", "recall", "f1"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
