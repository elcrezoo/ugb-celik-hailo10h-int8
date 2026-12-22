"""Short latency benchmark on the Raspberry Pi 5 CPU (about one minute).

Accuracy does not depend on the machine, so only time is measured here.
Conditions are interleaved image by image, so heat and clock changes affect
all of them equally. Temperature, clock and throttle flags are logged.

Writes results/pi_timing.csv (medians) and results/pi_timing_health.csv.
"""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from common import imread, preprocess
from evalcore import decode, nms, to_input
from pi_cpu_bench import OrtBackend

ROOT = Path(__file__).absolute().parents[1]


def vc(*a):
    return subprocess.run(["vcgencmd", *a], capture_output=True, text=True).stdout.strip().split("=")[-1]


def save(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=50)
    a = ap.parse_args()
    pres = {"none": None}
    for k in ("fixed", "gated"):
        pres[k] = json.loads((ROOT / f"results/preprocess_{k}.json").read_text())
    models = {"fp32": OrtBackend(ROOT / "models/s0/heads.onnx"),
              "int8": OrtBackend(ROOT / "models/s0/int8_clean.onnx")}
    sets = {c: [imread(p) for p in sorted((ROOT / "data/corrupted" / c / "images").glob("*.png"))[::9]]
            for c in ("clean", "noise_l")}
    filt = {(p, c): [] for p in pres for c in sets}
    stage = {m: {"resize": [], "infer": [], "post": []} for m in models}
    health, t0, i = [], time.time(), 0
    while time.time() - t0 < a.seconds:
        for c, imgs in sets.items():
            g = imgs[i % len(imgs)]
            for p, cfg in pres.items():
                t = time.perf_counter()
                if cfg is not None:
                    preprocess(g, **cfg)
                filt[p, c].append(time.perf_counter() - t)
            for m, be in models.items():
                t1 = time.perf_counter()
                x = to_input(g)
                t2 = time.perf_counter()
                raw = be.infer(x)
                t3 = time.perf_counter()
                nms(*decode(raw))
                t4 = time.perf_counter()
                for k, v in zip(("resize", "infer", "post"), (t2 - t1, t3 - t2, t4 - t3)):
                    stage[m][k].append(v)
        if i % 10 == 0:
            health.append({"t": round(time.time() - t0, 1), "temp": vc("measure_temp"),
                           "arm_hz": vc("measure_clock", "arm"), "throttled": vc("get_throttled")})
            print(health[-1], flush=True)
        i += 1
    ms = lambda v: round(1000 * float(np.median(v)), 3)
    rows = [{"part": f"filter_{p}", "set": c, "median_ms": ms(v),
             "p95_ms": round(1000 * float(np.percentile(v, 95)), 3), "n": len(v)} for (p, c), v in filt.items()]
    rows += [{"part": f"{m}_{k}", "set": "clean+noise_l", "median_ms": ms(v),
              "p95_ms": round(1000 * float(np.percentile(v, 95)), 3), "n": len(v)}
             for m, d in stage.items() for k, v in d.items()]
    save(ROOT / "results/pi_timing.csv", rows)
    save(ROOT / "results/pi_timing_health.csv", health)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
