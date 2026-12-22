"""Compare the ONNX Runtime INT8 simulation on the PC with the real Hailo-10H.

Inputs : results/pc_test.csv, results/hailo_test.csv (+ results/pi_timing.csv)
Outputs: results/table_platform.csv  mAP@50-95 mean over seeds, PC-INT8 vs Hailo, per condition/set
         results/table_hailo_timing.csv  per-image time on the Pi (median of per-run medians)
         results/fig_platform.png       clean vs corrupted-mean, both platforms
Usage  : python scripts/compare_platforms.py [--hailo hailo_test.csv] [--out results]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import CORRUPTIONS

ROOT = Path(__file__).absolute().parents[1]
R = ROOT / "results"
COND = [("int8_clean", "none", "1 INT8 baseline"), ("int8_clean", "fixed", "2 +median/CLAHE"),
        ("int8_mixed", "none", "3 corrupted calib"), ("int8_mixed", "fixed", "4 calib+median/CLAHE"),
        ("int8_clean", "gated", "5 +gated median"), ("int8_mixed", "gated", "6 calib+gated median")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hailo", default="hailo_test.csv")
    ap.add_argument("--out", default=str(R))
    a = ap.parse_args()
    out = Path(a.out)
    pc = pd.read_csv(R / "pc_test.csv")
    hl = pd.read_csv(R / a.hailo if not Path(a.hailo).is_absolute() else a.hailo)
    seeds = sorted(hl.seed.unique())
    pc = pc[pc.seed.isin(seeds)]
    rows = []
    for m, p, lab in COND:
        for c in list(CORRUPTIONS) + ["corrupted_mean"]:
            def val(df):
                d = df[(df.model == m) & (df.preprocess == p)]
                if c == "corrupted_mean":
                    s = d[d.corruption != "clean"].groupby("seed").map50_95.mean()
                else:
                    s = d[d.corruption == c].set_index("seed").map50_95
                return s
            s_pc, s_hl = val(pc), val(hl)
            diff = (s_hl - s_pc).dropna()
            rows.append({"condition": lab, "set": c, "pc_int8": s_pc.mean(), "pc_std": s_pc.std(),
                         "hailo": s_hl.mean(), "hailo_std": s_hl.std(), "hailo_minus_pc": diff.mean(),
                         "n_seeds": len(diff)})
    t = pd.DataFrame(rows)
    t.round(4).to_csv(out / "table_platform.csv", index=False)
    wide = t.pivot(index="condition", columns="set", values="hailo").reindex([c[2] for c in COND])
    print("Hailo-10H mAP@50-95 (mean over seeds", seeds, ")")
    print(wide[list(CORRUPTIONS) + ["corrupted_mean"]].round(3).to_string())
    print("\nHailo minus PC INT8:")
    print(t.pivot(index="condition", columns="set", values="hailo_minus_pc")
          .reindex([c[2] for c in COND])[list(CORRUPTIONS) + ["corrupted_mean"]].round(3).to_string())

    # timing on the Pi (per-run medians from eval runs, then median over runs)
    tm = hl.groupby("preprocess")[["ms_pre", "ms_infer", "ms_post", "ms_total"]].median()
    tm["fps"] = 1000.0 / tm.ms_total
    tm.round(2).to_csv(out / "table_hailo_timing.csv")
    print("\nPi 5 + Hailo-10H per-image time (ms, median):")
    print(tm.round(2).to_string())
    print("temps:", hl.temp.iloc[0], "...", hl.temp.iloc[-1], "| throttled values:", sorted(set(hl.throttled)))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    x = np.arange(len(COND))
    for ax, c, ttl in ((axs[0], "clean", "clean test set"), (axs[1], "corrupted_mean", "mean of 6 corrupted sets")):
        d = t[t.set == c].set_index("condition").reindex([k[2] for k in COND])
        ax.bar(x - 0.2, d.pc_int8, 0.4, yerr=d.pc_std, color="#56B4E9", label="PC, ONNX Runtime INT8", capsize=2)
        ax.bar(x + 0.2, d.hailo, 0.4, yerr=d.hailo_std, color="#D55E00", label="Pi 5 + Hailo-10H", capsize=2)
        ax.set_xticks(x, [k[2].split(" ", 1)[0] for k in COND])
        ax.set_xlabel("condition")
        ax.set_title(ttl, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("mAP@50-95 (test)")
    axs[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_platform.png", dpi=200)


if __name__ == "__main__":
    main()
