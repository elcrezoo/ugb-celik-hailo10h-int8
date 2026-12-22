"""Compile the YOLO11n 'heads' ONNX to Hailo-10H HEF files (run in WSL2
with the Hailo Dataflow Compiler 5.x installed).

Two calibration sets, both from the TRAIN split only (seed 42):
  clean : 1024 clean training images
  mixed : 512 clean + 512 corrupted training images (corruption and level
          drawn uniformly from the six test corruptions)

Output: hef/yolo11n_s{seed}_{calib}.hef  and  hef/*_quantized.har (for the
emulator fallback described in the proposal).

Usage (inside WSL): python scripts/compile_hef.py --seeds 0 1 2
"""
import argparse
import json
from pathlib import Path

import numpy as np
from hailo_sdk_client import ClientRunner

from compile_hef_data import calib_images

ROOT = Path(__file__).absolute().parents[1]

MODEL_SCRIPT = """
normalization1 = normalization([0.0, 0.0, 0.0], [255.0, 255.0, 255.0])
model_optimization_flavor(optimization_level=1, compression_level=0)
model_optimization_config(calibration, batch_size=8, calibset_size=1024)
"""


def calib_set(kind: str) -> np.ndarray:
    # NHWC float32 in 0..255 (normalization is inside the model script)
    return np.stack(list(calib_images(kind))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--calibs", nargs="+", default=["clean", "mixed"])
    a = ap.parse_args()
    out = ROOT / "hef"
    out.mkdir(exist_ok=True)
    sets = {k: calib_set(k) for k in a.calibs}
    for s in a.seeds:
        mdir = ROOT / "models" / f"s{s}"
        meta = json.loads((mdir / "end_nodes.json").read_text())
        for k in a.calibs:
            name = f"yolo11n_s{s}_{k}"
            runner = ClientRunner(hw_arch="hailo10h")
            runner.translate_onnx_model(
                str(mdir / "heads.onnx"), name,
                start_node_names=[meta["input"]],
                end_node_names=meta["end_node_names"],
                net_input_shapes={meta["input"]: [1, 3, 640, 640]},
            )
            runner.load_model_script(MODEL_SCRIPT)
            runner.optimize(sets[k])
            runner.save_har(str(out / f"{name}_quantized.har"))
            hef = runner.compile()
            (out / f"{name}.hef").write_bytes(hef)
            print("compiled", name, flush=True)


if __name__ == "__main__":
    main()
