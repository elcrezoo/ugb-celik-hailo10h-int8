"""Generic evaluation loop: run a backend over one image folder, optionally
with median+CLAHE preprocessing, and return metrics plus timing.

Backends implement `infer(img640x640x3_uint8) -> {stride: (box, cls)}`.
"""
import time
from pathlib import Path

import numpy as np

from common import imread, preprocess
from evalcore import Accumulator, decode, nms, read_labels, to_input


def run_folder(backend, folder: Path, pre: dict | None, keep_dets=False):
    acc = Accumulator()
    t_pre, t_inf, t_post = [], [], []
    dets = {}
    imgs = sorted((folder / "images").glob("*.png"))
    for p in imgs:
        g = imread(p)
        h, w = g.shape
        gt = read_labels(folder / "labels" / (p.stem + ".txt"), w, h)
        t0 = time.perf_counter()
        if pre is not None:
            g = preprocess(g, **pre)
        x = to_input(g)
        t1 = time.perf_counter()
        raw = backend.infer(x)
        t2 = time.perf_counter()
        boxes, scores = decode(raw)
        det = nms(boxes, scores)
        t3 = time.perf_counter()
        det[:, [0, 2]] *= w / 640.0
        det[:, [1, 3]] *= h / 640.0
        acc.add(det, gt)
        if keep_dets:
            dets[p.stem] = det
        t_pre.append(t1 - t0); t_inf.append(t2 - t1); t_post.append(t3 - t2)
    m = acc.result()
    ms = lambda a: 1000.0 * float(np.median(a))
    m.update({"n_images": len(imgs), "ms_pre": ms(t_pre), "ms_infer": ms(t_inf), "ms_post": ms(t_post)})
    m["ms_total"] = m["ms_pre"] + m["ms_infer"] + m["ms_post"]
    m["fps"] = 1000.0 / m["ms_total"]
    return (m, dets) if keep_dets else m
