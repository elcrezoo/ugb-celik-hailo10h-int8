"""Model-agnostic evaluation core (numpy + OpenCV only, runs on PC and Pi).

The detector is run up to the six raw head tensors of YOLO11's Detect layer
(per stride: 64-channel DFL box logits and nc-channel class logits). The
same decoding, NMS and mAP code is then used for the FP32 ONNX reference on
the PC and the INT8 HEF on the Hailo-10H, so the conditions differ only in
the model, not in the measurement.
"""
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES

IMGSZ = 640
STRIDES = (8, 16, 32)
REG_MAX = 16
CONF_EVAL = 0.001   # Ultralytics val settings, for mAP
IOU_NMS = 0.7
MAX_DET = 300
CONF_OP = 0.25      # operating point for per-class recall
IOU_THS = np.linspace(0.5, 0.95, 10)


# ---------------------------------------------------------------- input
def to_input(gray: np.ndarray) -> np.ndarray:
    """200x200 gray uint8 -> 640x640x3 uint8 (NEU images are square, so a
    plain resize equals Ultralytics' letterbox)."""
    x = cv2.resize(gray, (IMGSZ, IMGSZ), interpolation=cv2.INTER_LINEAR)
    return np.repeat(x[:, :, None], 3, axis=2)


def read_labels(path: Path, w: int, h: int) -> np.ndarray:
    """YOLO txt -> array [n, 5] = cls, x1, y1, x2, y2 in pixels."""
    rows = [l.split() for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 5), np.float32)
    a = np.array(rows, np.float32)
    c, xc, yc, bw, bh = a.T
    return np.stack([c, (xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h], 1)


# ---------------------------------------------------------------- decode
def _softmax(x, axis):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def decode(raw: dict, nc: int = len(CLASSES)) -> tuple:
    """raw: {stride: (box[H,W,64], cls[H,W,nc])} float32, NHWC without batch.
    Returns boxes [N,4] (x1y1x2y2, 640-space) and scores [N,nc]."""
    boxes, scores = [], []
    proj = np.arange(REG_MAX, dtype=np.float32)
    for s in STRIDES:
        b, c = raw[s]
        h, w = b.shape[:2]
        d = _softmax(b.reshape(h, w, 4, REG_MAX), -1) @ proj      # l,t,r,b in grid units
        gy, gx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
        x1 = (gx - d[..., 0]) * s
        y1 = (gy - d[..., 1]) * s
        x2 = (gx + d[..., 2]) * s
        y2 = (gy + d[..., 3]) * s
        boxes.append(np.stack([x1, y1, x2, y2], -1).reshape(-1, 4))
        scores.append((1 / (1 + np.exp(-np.clip(c, -50, 50)))).reshape(-1, nc))
    return np.concatenate(boxes), np.concatenate(scores)


def nms(boxes, scores, conf=CONF_EVAL, iou=IOU_NMS, max_det=MAX_DET):
    """Class-aware NMS (multi-label like Ultralytics val). Returns [n,6]:
    x1,y1,x2,y2,score,cls."""
    i, j = np.nonzero(scores > conf)
    if i.size == 0:
        return np.zeros((0, 6), np.float32)
    b, sc, cl = boxes[i], scores[i, j], j.astype(np.float32)
    # offset boxes per class so cv2's NMS never mixes classes
    off = b + cl[:, None] * 4096.0
    xywh = np.concatenate([off[:, :2], off[:, 2:] - off[:, :2]], 1)
    # cv2's top_k caps candidates BEFORE suppression, so cap afterwards instead
    # (Ultralytics keeps up to 30000 candidates, then max_det after NMS).
    if len(sc) > 30000:
        o = np.argsort(-sc)[:30000]
        b, sc, cl, xywh = b[o], sc[o], cl[o], xywh[o]
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), conf, iou)
    keep = np.array(keep, dtype=np.int64).reshape(-1)[:max_det]
    return np.concatenate([b[keep], sc[keep, None], cl[keep, None]], 1).astype(np.float32)


# ---------------------------------------------------------------- metrics
def box_iou(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(2)
    aa = (a[:, 2:] - a[:, :2]).prod(1)
    ab = (b[:, 2:] - b[:, :2]).prod(1)
    return inter / (aa[:, None] + ab[None, :] - inter + 1e-9)


def match(det, gt):
    """Ultralytics-style matching. Returns tp [n_det, 10] bool."""
    tp = np.zeros((len(det), len(IOU_THS)), bool)
    if len(det) == 0 or len(gt) == 0:
        return tp
    iou = box_iou(gt[:, 1:], det[:, :4])
    correct_cls = gt[:, :1] == det[:, 5][None, :]
    iou = iou * correct_cls
    for k, t in enumerate(IOU_THS):
        g, d = np.nonzero(iou >= t)
        if g.size:
            m = np.stack([g, d, iou[g, d]], 1)
            m = m[m[:, 2].argsort()[::-1]]
            m = m[np.unique(m[:, 1], return_index=True)[1]]
            m = m[np.unique(m[:, 0], return_index=True)[1]]
            tp[m[:, 1].astype(int), k] = True
    return tp


def _ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return np.trapezoid(np.interp(x, mrec, mpre), x) if hasattr(np, "trapezoid") else np.trapz(np.interp(x, mrec, mpre), x)


class Accumulator:
    def __init__(self, nc=len(CLASSES)):
        self.nc = nc
        self.tp, self.conf, self.pcls, self.tcls = [], [], [], []
        self.op_hits = np.zeros(nc)   # gt matched at IoU .5 by a det with conf >= CONF_OP

    def add(self, det, gt):
        self.tp.append(match(det, gt))
        self.conf.append(det[:, 4])
        self.pcls.append(det[:, 5])
        self.tcls.append(gt[:, 0])
        d = det[det[:, 4] >= CONF_OP]
        if len(d) and len(gt):
            iou = box_iou(gt[:, 1:], d[:, :4]) * (gt[:, :1] == d[:, 5][None, :])
            for gi in np.nonzero((iou >= 0.5).any(1))[0]:
                self.op_hits[int(gt[gi, 0])] += 1

    def result(self):
        tp = np.concatenate(self.tp)
        conf = np.concatenate(self.conf)
        pcls = np.concatenate(self.pcls)
        tcls = np.concatenate(self.tcls)
        order = np.argsort(-conf)
        tp, pcls = tp[order], pcls[order]
        ap = np.zeros((self.nc, len(IOU_THS)))
        n_gt = np.array([(tcls == c).sum() for c in range(self.nc)])
        for c in range(self.nc):
            sel = pcls == c
            if n_gt[c] == 0 or sel.sum() == 0:
                continue
            ctp = tp[sel].cumsum(0)
            cfp = (~tp[sel]).cumsum(0)
            rec = ctp / n_gt[c]
            prec = ctp / (ctp + cfp)
            for k in range(len(IOU_THS)):
                ap[c, k] = _ap(rec[:, k], prec[:, k])
        out = {"map50_95": float(ap.mean()), "map50": float(ap[:, 0].mean())}
        for c, name in enumerate(CLASSES):
            out[f"ap50_95_{name}"] = float(ap[c].mean())
            out[f"recall_{name}"] = float(self.op_hits[c] / max(n_gt[c], 1))
        return out
