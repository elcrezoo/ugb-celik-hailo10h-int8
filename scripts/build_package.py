"""Builds dogrulama_paketi/: a self-contained folder to re-check the train/test
split and the test results (PC, optionally the Pi + Hailo-10H) in front of others.
Usage: python scripts/build_package.py
"""
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
P = ROOT / "dogrulama_paketi"


def main():
    if P.exists():
        for sub in ("veri", "model", "kod"):
            shutil.rmtree(P / sub, ignore_errors=True)
    (P / "kod").mkdir(parents=True, exist_ok=True)
    # code (copies of the evaluation code used in the study)
    for f in ("common.py", "evalcore.py", "runner.py", "metrics_prf.py", "eval_hailo.py"):
        shutil.copy(ROOT / "scripts" / f, P / "kod" / f)
    # data: full YOLO dataset (train/val/test images + labels + split lists) and the 7 test sets
    shutil.copytree(ROOT / "data/yolo/images", P / "veri/yolo/images")
    shutil.copytree(ROOT / "data/yolo/labels", P / "veri/yolo/labels")
    shutil.copytree(ROOT / "data/yolo/splits", P / "veri/yolo/splits")
    (P / "veri/yolo/neu.yaml").write_text(
        "path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
        "  0: crazing\n  1: inclusion\n  2: patches\n  3: pitted_surface\n  4: rolled-in_scale\n  5: scratches\n", encoding="utf-8")
    shutil.copytree(ROOT / "data/corrupted", P / "veri/test_kumeleri")
    # models of seed 0
    (P / "model").mkdir()
    shutil.copy(ROOT / "runs/yolo11n_s0/weights/best.pt", P / "model/yolo11n_s0_best.pt")
    shutil.copy(ROOT / "models/s0/heads.onnx", P / "model/yolo11n_s0_fp32.onnx")
    shutil.copy(ROOT / "models/s0/int8_clean.onnx", P / "model/yolo11n_s0_int8_temiz_kalibrasyon.onnx")
    shutil.copy(ROOT / "hef/yolo11n_s0_clean.hef", P / "model/yolo11n_s0_clean.hef")
    for f in ("preprocess_fixed.json", "preprocess_gated.json"):
        shutil.copy(ROOT / "results" / f, P / "model" / f)
    # expected values from the study (seed 0)
    pc = pd.read_csv(ROOT / "results/pc_test.csv")
    pc = pc[pc.seed == 0][["model", "preprocess", "corruption", "map50_95", "map50"]]
    hl = pd.read_csv(ROOT / "results/hailo_test.csv")
    hl = hl[hl.seed == 0][["model", "preprocess", "corruption", "map50_95", "map50"]].assign(model=lambda d: "hailo_" + d.model)
    pd.concat([pc, hl]).to_csv(P / "beklenen_sonuclar_tohum0.csv", index=False)
    print("package:", sum(f.stat().st_size for f in P.rglob("*") if f.is_file()) / 1e6, "MB")


if __name__ == "__main__":
    main()
