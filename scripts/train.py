"""Train YOLO11n on NEU-DET with three seeds (the proposal planned Colab;
the same Ultralytics code runs here on the local RTX 4050).

Usage: python scripts/train.py [--seeds 0 1 2] [--epochs 150]
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).absolute().parents[1]
IMGSZ = 640


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    for s in a.seeds:
        model = YOLO("yolo11n.pt")
        model.train(
            data=str(ROOT / "data" / "yolo" / "neu.yaml"),
            imgsz=IMGSZ, epochs=a.epochs, batch=a.batch, patience=50,
            seed=s, deterministic=True, workers=4,
            project=str(ROOT / "runs"), name=f"yolo11n_s{s}", exist_ok=True,
            plots=True, verbose=False,
        )


if __name__ == "__main__":
    main()
