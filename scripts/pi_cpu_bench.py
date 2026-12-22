"""Raspberry Pi 5 CPU measurements (ONNX Runtime, 4 threads): accuracy and
per-image latency of the preprocessing variants with the FP32 and INT8
models of one seed. Stand-in for the Hailo-10H run until the DFC is
available; uses the same runner/decode/mAP code.

Usage on the Pi: ~/ugb/.venv/bin/python scripts/pi_cpu_bench.py --seed 0
Writes results/pi_cpu_s{seed}.csv
"""
import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort

from common import CORRUPTIONS
from evalcore import STRIDES
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]


class OrtBackend:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        x = np.zeros((640, 640, 3), np.uint8)
        for _ in range(5):
            self.infer(x)

    def infer(self, x):
        t = (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        o = self.s.run(None, {self.inp: t})
        return {s: (o[2 * i][0].transpose(1, 2, 0), o[2 * i + 1][0].transpose(1, 2, 0)) for i, s in enumerate(STRIDES)}


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pres = {"none": None,
            "fixed": json.loads((ROOT / "results/preprocess_fixed.json").read_text()),
            "gated": json.loads((ROOT / "results/preprocess_gated.json").read_text())}
    runs = [("fp32", "heads.onnx", ["none"]), ("int8_clean", "int8_clean.onnx", list(pres)),
            ("int8_mixed", "int8_mixed.onnx", list(pres))]
    out = ROOT / "results" / f"pi_cpu_s{a.seed}.csv"
    rows = []
    for mname, f, plist in runs:
        be = OrtBackend(ROOT / "models" / f"s{a.seed}" / f)
        for pname in plist:
            for c in CORRUPTIONS:
                m = run_folder(be, ROOT / "data/corrupted" / c, pres[pname])
                rows.append({"device": "pi5_cpu", "model": mname, "preprocess": pname, "seed": a.seed,
                             "corruption": c, **m, "temp": sh(["vcgencmd", "measure_temp"]),
                             "throttled": sh(["vcgencmd", "get_throttled"])})
                print(mname, pname, c, f"mAP={m['map50_95']:.4f} pre={m['ms_pre']:.2f} "
                      f"inf={m['ms_infer']:.1f} post={m['ms_post']:.1f} ms", flush=True)
                with open(out, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
