"""Calibration image sets shared by the Hailo DFC and the ONNX Runtime
quantizer, so both INT8 paths see exactly the same images (train split only)."""
from pathlib import Path

import numpy as np

from common import CORRUPTIONS, corrupt_by_name, imread
from evalcore import to_input

ROOT = Path(__file__).absolute().parents[1]
SEED = 42
N_CALIB = 1024


def calib_images(kind: str):
    """Yield 640x640x3 uint8 images.
    clean: first 1024 of the shuffled train split
    mixed: 512 clean + 512 corrupted (corruption/level uniform over the six)"""
    names = (ROOT / "data/yolo/splits/train.txt").read_text().split()
    rng = np.random.default_rng(SEED)
    names = list(rng.permutation(names))
    cors = [c for c in CORRUPTIONS if c != "clean"]
    src = ROOT / "data/yolo/images/train"
    if kind == "clean":
        for n in names[:N_CALIB]:
            yield to_input(imread(src / n))
    elif kind == "mixed":
        for n in names[:512]:
            yield to_input(imread(src / n))
        for n in names[512:1024]:
            c = cors[int(rng.integers(len(cors)))]
            yield to_input(corrupt_by_name(imread(src / n), c, rng))
    else:
        raise ValueError(kind)
