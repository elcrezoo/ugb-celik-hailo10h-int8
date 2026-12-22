"""Re-run the PC test evaluation (ONNX Runtime) and keep the detections, so that
precision / recall / F1 and confusion matrices can be computed (metrics_prf.py).
The mAP values it prints must equal results/pc_test.csv (same code, same models).

Output: results/pc_test_dets.pkl  {(seed, model, preprocess, set): {stem: det}}
Usage : python scripts/eval_dets_pc.py [--seeds 0 1 2]
"""
import argparse
import pickle
from pathlib import Path

import pandas as pd

from common import CORRUPTIONS
from eval_all import MODELS, pre_configs
from eval_onnx import OnnxBackend
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    ref = pd.read_csv(ROOT / "results" / "pc_test.csv").set_index(["seed", "model", "preprocess", "corruption"]).map50_95
    pres = pre_configs()
    dets, worst = {}, 0.0
    for s in a.seeds:
        for mname, f in MODELS.items():
            be = OnnxBackend(ROOT / "models" / f"s{s}" / f)
            for pname, pre in pres.items():
                if mname == "fp32" and pname != "none":
                    continue
                for c in CORRUPTIONS:
                    m, d = run_folder(be, ROOT / "data" / "corrupted" / c, pre, keep_dets=True)
                    dets[(s, mname, pname, c)] = d
                    diff = abs(m["map50_95"] - ref[(s, mname, pname, c)])
                    worst = max(worst, diff)
                    print(s, mname, pname, c, f"{m['map50_95']:.4f} (csv diff {diff:.1e})", flush=True)
    with open(ROOT / "results" / "pc_test_dets.pkl", "wb") as fh:
        pickle.dump(dets, fh)
    print("largest difference to pc_test.csv:", worst)


if __name__ == "__main__":
    main()
