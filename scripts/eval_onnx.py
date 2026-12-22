"""FP32 reference on the PC with ONNX Runtime, using the 'heads' graph and
the same decode/NMS/mAP code as the Hailo evaluation.

Usage:
  python scripts/eval_onnx.py --split test            -> results/fp32_test.csv
  python scripts/eval_onnx.py --split val --seeds 0   (used by tune_preprocess)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from common import CORRUPTIONS, PRE_DEFAULT
from evalcore import STRIDES
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]


class OnnxBackend:
    def __init__(self, path: Path):
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"] if prov is None else prov)
        self.inp = self.sess.get_inputs()[0].name

    def infer(self, x):
        t = (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        outs = self.sess.run(None, {self.inp: t})   # order: (cv2.0, cv3.0, cv2.1, cv3.1, cv2.2, cv3.2), NCHW
        raw = {}
        for i, s in enumerate(STRIDES):
            raw[s] = (outs[2 * i][0].transpose(1, 2, 0), outs[2 * i + 1][0].transpose(1, 2, 0))
        return raw


def load_pre():
    f = ROOT / "results" / "preprocess.json"
    return json.loads(f.read_text()) if f.exists() else PRE_DEFAULT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    base = ROOT / "data" / ("corrupted" if a.split == "test" else "corrupted_val")
    pre = load_pre()
    rows = []
    for s in a.seeds:
        be = OnnxBackend(ROOT / "models" / f"s{s}" / "heads.onnx")
        for c in CORRUPTIONS:
            for use_pre in (False, True):
                m = run_folder(be, base / c, pre if use_pre else None)
                rows.append({"model": "fp32", "calib": "-", "preprocess": use_pre, "seed": s, "corruption": c, **m})
                print(s, c, use_pre, f"mAP50-95={m['map50_95']:.4f} mAP50={m['map50']:.4f}")
    out = ROOT / "results" / f"fp32_{a.split}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
