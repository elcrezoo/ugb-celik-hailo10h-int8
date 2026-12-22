"""INT8 evaluation on the Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H).

Same conditions as the PC run (eval_all.py), for every seed on the 7 test sets:
  model int8_clean / int8_mixed (HEF calibrated on clean / mixed images)
  preprocess none / fixed (median 3x3 + CLAHE) / gated (noise-gated median)
Proposal conditions: 1 = int8_clean/none, 2 = int8_clean/fixed,
3 = int8_mixed/none, 4 = int8_mixed/fixed; added: int8_*/gated.
Rows use the same columns as results/pc_test.csv, plus temp/throttled.

Expects on the Pi: ~/ugb/{scripts,data/corrupted,hef,
results/preprocess_fixed.json, results/preprocess_gated.json}
HEF names: hef/yolo11n_s{seed}_{calib}.hef
Usage: python3 scripts/eval_hailo.py [--seeds 0 1 2] [--dets]
"""
import argparse
import csv
import json
import pickle
import subprocess
from pathlib import Path

import numpy as np
from hailo_platform import FormatType, VDevice

from common import CORRUPTIONS
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]


class HailoBackend:
    def __init__(self, vdevice, hef_path: Path):
        self.im = vdevice.create_infer_model(str(hef_path))
        self.im.set_batch_size(1)
        for o in self.im.outputs:
            o.set_format_type(FormatType.FLOAT32)
        self.cm = self.im.configure()
        self.cim = self.cm.__enter__()
        self.b = self.cim.create_bindings()
        self.outs = {}
        for o in self.im.outputs:
            h, w, c = o.shape
            stride = 640 // h
            kind = "box" if c == 64 else "cls"
            buf = np.empty(o.shape, np.float32)
            self.b.output(o.name).set_buffer(buf)
            self.outs[(stride, kind)] = buf
        assert len(self.outs) == 6, list(self.outs)
        # warm-up
        x = np.zeros(self.im.input().shape, np.uint8)
        for _ in range(20):
            self.infer(x)

    def infer(self, x):
        self.b.input().set_buffer(np.ascontiguousarray(x))
        self.cim.run([self.b], 10000)
        return {s: (self.outs[(s, "box")].copy(), self.outs[(s, "cls")].copy()) for s in (8, 16, 32)}

    def close(self):
        self.cm.__exit__(None, None, None)


def throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "n/a"


def temp():
    try:
        return subprocess.run(["vcgencmd", "measure_temp"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--calibs", nargs="+", default=["clean", "mixed"])
    ap.add_argument("--out", default="hailo_test.csv", help="file name under results/")
    ap.add_argument("--dets", action="store_true", help="save detections for error analysis")
    a = ap.parse_args()
    pres = {
        "none": None,
        "fixed": json.loads((ROOT / "results" / "preprocess_fixed.json").read_text()),
        "gated": json.loads((ROOT / "results" / "preprocess_gated.json").read_text()),
    }
    out_csv = ROOT / "results" / a.out
    rows, all_dets = [], {}
    with VDevice() as vd:
        for s in a.seeds:
            for calib in a.calibs:
                be = HailoBackend(vd, ROOT / "hef" / f"yolo11n_s{s}_{calib}.hef")
                for pname, pre in pres.items():
                    for c in CORRUPTIONS:
                        m, d = run_folder(be, ROOT / "data" / "corrupted" / c, pre, keep_dets=True)
                        rows.append({"model": f"int8_{calib}", "preprocess": pname, "seed": s,
                                     "corruption": c, **m, "temp": temp(), "throttled": throttled()})
                        if a.dets:
                            all_dets[(s, f"int8_{calib}", pname, c)] = d
                        print(s, calib, pname, c, f"mAP50-95={m['map50_95']:.4f} ms={m['ms_total']:.2f}", flush=True)
                        with open(out_csv, "w", newline="") as f:
                            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                            wr.writeheader()
                            wr.writerows(rows)
                be.close()
    if a.dets:
        with open(out_csv.with_suffix(".dets.pkl"), "wb") as f:
            pickle.dump(all_dets, f)
    print(out_csv)


if __name__ == "__main__":
    main()
