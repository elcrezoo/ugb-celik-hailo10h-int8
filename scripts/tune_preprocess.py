"""Choose median/CLAHE parameters on the VALIDATION split only (test is not
touched). Objective: mean mAP@50-95 over the 7 validation sets (clean + 6
corruptions) with the FP32 seed-0 model, so the filter is not allowed to
buy robustness by hurting clean images too much.

Writes results/preprocess.json and results/preprocess_grid.csv.
"""
import itertools
import json
from pathlib import Path

import pandas as pd

from common import CORRUPTIONS
from eval_onnx import OnnxBackend
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]
GRID = {"median_k": [0, 3, 5], "clahe_clip": [0.0, 1.0, 2.0, 3.0], "clahe_tile": [4, 8]}


def main(seed=0):
    be = OnnxBackend(ROOT / "models" / f"s{seed}" / "heads.onnx")
    base = ROOT / "data" / "corrupted_val"
    rows = []
    # no-preprocessing baseline
    base_scores = {c: run_folder(be, base / c, None)["map50_95"] for c in CORRUPTIONS}
    rows.append({"median_k": "none", "clahe_clip": "none", "clahe_tile": "none", **base_scores,
                 "mean": sum(base_scores.values()) / len(base_scores)})
    print("none", rows[-1]["mean"])
    for k, clip, tile in itertools.product(*GRID.values()):
        if clip == 0.0 and tile != GRID["clahe_tile"][0]:
            continue  # tile size is irrelevant without CLAHE
        if k == 0 and clip == 0.0:
            continue
        pre = {"median_k": k, "clahe_clip": clip, "clahe_tile": tile}
        sc = {c: run_folder(be, base / c, pre)["map50_95"] for c in CORRUPTIONS}
        rows.append({**pre, **sc, "mean": sum(sc.values()) / len(sc)})
        print(pre, round(rows[-1]["mean"], 4))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "preprocess_grid.csv", index=False)
    best = df.iloc[1:].sort_values("mean", ascending=False).iloc[0]
    choice = {"median_k": int(best.median_k), "clahe_clip": float(best.clahe_clip), "clahe_tile": int(best.clahe_tile)}
    (ROOT / "results" / "preprocess.json").write_text(json.dumps(choice, indent=2))
    print("chosen", choice, "val mean", best["mean"], "vs none", rows[0]["mean"])


if __name__ == "__main__":
    main()
