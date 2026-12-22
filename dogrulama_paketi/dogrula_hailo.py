"""Raspberry Pi 5 + AI HAT+ 2 (Hailo-10H) üzerinde doğrulama.

Bu klasörü Pi'ye kopyalayıp çalıştırın:
    python3 dogrula_hailo.py            # temiz + gürültü σ=0,08, ön işlemesiz ve kapılı medyan
    python3 dogrula_hailo.py --tam      # 7 test kümesi
Gerekenler: HailoRT 5.1.x ve hailo_platform, numpy, opencv-python.
"""
import argparse
import json
import sys
from pathlib import Path

import csv

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE / "kod"))
from hailo_platform import VDevice  # noqa: E402

from eval_hailo import HailoBackend, temp, throttled  # noqa: E402
from runner import run_folder  # noqa: E402

SETS = ["clean", "noise_l", "noise_h", "blur_l", "blur_h", "dark_l", "dark_h"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tam", action="store_true")
    a = ap.parse_args()
    sets = SETS if a.tam else ["clean", "noise_l"]
    with open(HERE / "beklenen_sonuclar_tohum0.csv", encoding="utf-8") as f:
        exp = {(r["model"], r["preprocess"], r["corruption"]): float(r["map50_95"]) for r in csv.DictReader(f)}
    pres = {"none": None, "gated": json.loads((HERE / "model/preprocess_gated.json").read_text())}
    rows = []
    with VDevice() as vd:
        be = HailoBackend(vd, HERE / "model/yolo11n_s0_clean.hef")
        for pname, pre in pres.items():
            for c in sets:
                m = run_folder(be, HERE / "veri/test_kumeleri" / c, pre)
                e = exp[("hailo_int8_clean", pname, c)]
                ok = abs(m["map50_95"] - e) < 0.002
                rows.append({"on_isleme": pname, "kume": c, "mAP50-95": round(m["map50_95"], 4), "beklenen": round(e, 4),
                             "uyum": "EVET" if ok else "HAYIR", "ms_toplam": round(m["ms_total"], 1), "FPS": round(m["fps"], 1)})
                print(f"Hailo-10H  {pname:5s} {c:8s} mAP50-95 {m['map50_95']:.4f}  beklenen {e:.4f}  {'✓' if ok else '✗'}  "
                      f"{m['ms_total']:.1f} ms/görüntü ({m['fps']:.1f} FPS)")
        be.close()
    (HERE / "ciktilar").mkdir(exist_ok=True)
    with open(HERE / "ciktilar/olcumler_hailo.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{temp()}  {throttled()}")


if __name__ == "__main__":
    main()
