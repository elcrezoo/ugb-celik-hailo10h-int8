"""Full test-set experiment on the PC (ONNX Runtime, CPU).

models      : fp32 (reference), int8_clean (calibrated on clean images),
              int8_mixed (calibrated on 512 clean + 512 corrupted)
preprocess  : none, fixed (median 3x3 + CLAHE, the proposal's method,
              parameters chosen on validation), gated (noise-gated median,
              chosen on validation)

Proposal conditions: 1 = int8_clean/none, 2 = int8_clean/fixed,
3 = int8_mixed/none, 4 = int8_mixed/fixed; added: int8_*/gated.
Writes results/pc_test.csv (one row per model x preprocess x seed x set).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from common import CORRUPTIONS
from eval_onnx import OnnxBackend
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]
MODELS = {"fp32": "heads.onnx", "int8_clean": "int8_clean.onnx", "int8_mixed": "int8_mixed.onnx"}


def pre_configs():
    return {
        "none": None,
        "fixed": json.loads((ROOT / "results/preprocess_fixed.json").read_text()),
        "gated": json.loads((ROOT / "results/preprocess_gated.json").read_text()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--split", default="test", choices=["test", "val"])
    a = ap.parse_args()
    base = ROOT / "data" / ("corrupted" if a.split == "test" else "corrupted_val")
    pres = pre_configs()
    out = ROOT / "results" / f"pc_{a.split}.csv"
    rows = []
    for s in a.seeds:
        for mname, f in MODELS.items():
            be = OnnxBackend(ROOT / "models" / f"s{s}" / f)
            for pname, pre in pres.items():
                for c in CORRUPTIONS:
                    m = run_folder(be, base / c, pre)
                    rows.append({"model": mname, "preprocess": pname, "seed": s, "corruption": c, **m})
                    print(s, mname, pname, c, f"{m['map50_95']:.4f}", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
