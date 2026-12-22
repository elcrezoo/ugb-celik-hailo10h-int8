"""Sanity check: our numpy decode/NMS/mAP on the ONNX head graph vs.
Ultralytics' own validator on the clean test split (seed 0)."""
import time
from pathlib import Path

from eval_onnx import OnnxBackend
from runner import run_folder

ROOT = Path(__file__).absolute().parents[1]

if __name__ == "__main__":
    t = time.time()
    m = run_folder(OnnxBackend(ROOT / "models/s0/heads.onnx"), ROOT / "data/corrupted/clean", None)
    print(f"ours        mAP50-95 {m['map50_95']:.4f}  mAP50 {m['map50']:.4f}  "
          f"ms pre/inf/post {m['ms_pre']:.1f}/{m['ms_infer']:.1f}/{m['ms_post']:.1f}  ({time.time()-t:.0f}s)", flush=True)
    from ultralytics import YOLO
    r = YOLO(str(ROOT / "runs/yolo11n_s0/weights/best.pt")).val(
        data=str(ROOT / "data/yolo/neu.yaml"), split="test", imgsz=640, batch=16,
        workers=0, verbose=False, plots=False)
    print(f"ultralytics mAP50-95 {r.box.map:.4f}  mAP50 {r.box.map50:.4f}", flush=True)
