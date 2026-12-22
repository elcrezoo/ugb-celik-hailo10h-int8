"""Tables and figures from results/pc_test.csv (default) or, with
--src hailo_test.csv --prefix hailo_, from the Hailo-10H run on the Pi.
The Hailo CSV has no FP32 rows, so the FP32 reference rows are taken from
pc_test.csv (same model, ONNX Runtime FP32) and labelled as such.

Outputs (results/):
  table_map.csv        mAP@50-95 mean ± std over seeds, per model/preprocess/set
  table_rpc.csv        rPC = mAP(corrupted) / mAP(clean, same model, no preprocessing)
  table_class.csv      per-class AP@50-95 under noise_h for the main conditions
  fig_map.png          grouped bar chart
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CLASSES, CORRUPTIONS

ROOT = Path(__file__).absolute().parents[1]
R = ROOT / "results"
SETS = list(CORRUPTIONS)
COND = [("fp32", "none"), ("int8_clean", "none"), ("int8_clean", "fixed"), ("int8_mixed", "none"),
        ("int8_mixed", "fixed"), ("int8_clean", "gated"), ("int8_mixed", "gated")]
LABEL = {("fp32", "none"): "FP32 (ref)", ("int8_clean", "none"): "1 INT8 baseline",
         ("int8_clean", "fixed"): "2 +median/CLAHE", ("int8_mixed", "none"): "3 corrupted calib",
         ("int8_mixed", "fixed"): "4 calib+median/CLAHE", ("int8_clean", "gated"): "5 +gated median",
         ("int8_mixed", "gated"): "6 calib+gated median"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="pc_test.csv")
    ap.add_argument("--prefix", default="", help="prefix for output file names")
    ap.add_argument("--out", default=str(R))
    a = ap.parse_args()
    out = Path(a.out)
    df = pd.read_csv(R / a.src)
    if "fp32" not in set(df.model):
        pc = pd.read_csv(R / "pc_test.csv")
        df = pd.concat([pc[pc.model == "fp32"], df], ignore_index=True)
    g = df.groupby(["model", "preprocess", "corruption"])
    mean, std = g.map50_95.mean().unstack()[SETS], g.map50_95.std().unstack()[SETS]
    rows = []
    for k in COND:
        r = {"condition": LABEL[k]}
        for c in SETS:
            r[c] = f"{mean.loc[k, c]:.3f} ± {std.loc[k, c]:.3f}"
        cm = df[(df.model == k[0]) & (df.preprocess == k[1]) & (df.corruption != "clean")]
        per_seed = cm.groupby("seed").map50_95.mean()
        r["corrupted_mean"] = f"{per_seed.mean():.3f} ± {per_seed.std():.3f}"
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / f"{a.prefix}table_map.csv", index=False)

    # rPC per seed: corrupted mAP / clean mAP of the same model without preprocessing
    base = df[(df.preprocess == "none") & (df.corruption == "clean")].set_index(["model", "seed"]).map50_95
    df["rpc"] = df.apply(lambda x: x.map50_95 / base[(x.model, x.seed)], axis=1)
    rp = df.groupby(["model", "preprocess", "corruption"]).rpc.agg(["mean", "std"]).unstack()
    rows = []
    for k in COND:
        rows.append({"condition": LABEL[k], **{c: f"{rp.loc[k, ('mean', c)]:.2f} ± {rp.loc[k, ('std', c)]:.2f}" for c in SETS}})
    pd.DataFrame(rows).to_csv(out / f"{a.prefix}table_rpc.csv", index=False)

    rows = []
    for c in ("clean", "noise_l", "noise_h"):
        for k in COND:
            sub = df[(df.model == k[0]) & (df.preprocess == k[1]) & (df.corruption == c)]
            rows.append({"set": c, "condition": LABEL[k],
                         **{n: f"{sub[f'ap50_95_{n}'].mean():.3f}" for n in CLASSES},
                         **{f"recall_{n}": f"{sub[f'recall_{n}'].mean():.2f}" for n in CLASSES}})
    pd.DataFrame(rows).to_csv(out / f"{a.prefix}table_class.csv", index=False)

    # Figure: colour-blind-safe palette (Okabe-Ito)
    pal = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w = 0.8 / len(COND)
    x = np.arange(len(SETS))
    for i, k in enumerate(COND):
        ax.bar(x + (i - len(COND) / 2 + 0.5) * w, mean.loc[k].values, w, yerr=std.loc[k].values,
               color=pal[i], label=LABEL[k], capsize=2, error_kw={"lw": 0.7})
    ax.set_xticks(x, ["clean", "noise σ=.08", "noise σ=.18", "blur σ=1", "blur σ=3", "dark γ=1.8", "dark γ=2.5"])
    ax.set_ylabel("mAP@50-95 (test, 3 seeds)")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / f"{a.prefix}fig_map.png", dpi=200)
    print(pd.read_csv(out / f"{a.prefix}table_map.csv").to_string(index=False))


if __name__ == "__main__":
    main()
