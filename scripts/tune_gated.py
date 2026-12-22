"""Validation-only tuning of the noise-gated median filter (an addition to
the proposal, motivated by tune_preprocess.py: an always-on filter hurts
clean images more than it helps corrupted ones).

Writes results/preprocess_gated.json and results/preprocess_gated_grid.csv.
"""
import itertools
import json
from pathlib import Path

import pandas as pd

from common import CORRUPTIONS
from eval_onnx import OnnxBackend
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]
GRID = {"median_k": [3, 5], "noise_thr": [0.04, 0.05, 0.06], "clahe_clip": [0.0, 1.0]}

if __name__ == "__main__":
    be = OnnxBackend(ROOT / "models/s0/heads.onnx")
    base = ROOT / "data/corrupted_val"
    rows = []
    for k, thr, clip in itertools.product(*GRID.values()):
        pre = {"median_k": k, "noise_thr": thr, "clahe_clip": clip, "clahe_tile": 8}
        sc = {c: run_folder(be, base / c, pre)["map50_95"] for c in CORRUPTIONS}
        rows.append({**pre, **sc, "mean": sum(sc.values()) / len(sc)})
        print(pre, round(rows[-1]["mean"], 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results/preprocess_gated_grid.csv", index=False)
    b = df.sort_values("mean", ascending=False).iloc[0]
    choice = {"median_k": int(b.median_k), "noise_thr": float(b.noise_thr),
              "clahe_clip": float(b.clahe_clip), "clahe_tile": 8}
    (ROOT / "results/preprocess_gated.json").write_text(json.dumps(choice, indent=2))
    print("chosen", choice, round(b["mean"], 4))
