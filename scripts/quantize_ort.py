"""INT8 post-training quantization with ONNX Runtime (stand-in for the
Hailo DFC until Developer Zone access is available).

Same two calibration sets as compile_hef.py (train split only, seed 42):
  clean : 1024 clean training images
  mixed : 512 clean + 512 corrupted training images
Static QDQ quantization, per-channel INT8 weights, UINT8 activations,
MinMax calibration.

Output: models/s{seed}/int8_{calib}.onnx
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import version_converter
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

sys.path.insert(0, str(Path(__file__).absolute().parent))
from compile_hef_data import calib_images  # noqa: E402

ROOT = Path(__file__).absolute().parents[1]


class Reader(CalibrationDataReader):
    def __init__(self, imgs, name):
        self.it = iter(imgs)
        self.name = name

    def get_next(self):
        x = next(self.it, None)
        if x is None:
            return None
        return {self.name: (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--calibs", nargs="+", default=["clean", "mixed"])
    a = ap.parse_args()
    for s in a.seeds:
        d = ROOT / "models" / f"s{s}"
        # per-channel QDQ needs opset >= 13 (export used opset 11 for Hailo)
        op13 = d / "heads_op13.onnx"
        onnx.save(version_converter.convert_version(onnx.load(str(d / "heads.onnx")), 13), str(op13))
        pre = d / "heads_pre.onnx"
        quant_pre_process(str(op13), str(pre), skip_symbolic_shape=True)
        for k in a.calibs:
            out = d / f"int8_{k}.onnx"
            quantize_static(str(pre), str(out), Reader(calib_images(k), "images"),
                            quant_format=QuantFormat.QDQ, per_channel=True,
                            weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                            calibrate_method=CalibrationMethod.MinMax)
            print("quantized", out, flush=True)


if __name__ == "__main__":
    main()
