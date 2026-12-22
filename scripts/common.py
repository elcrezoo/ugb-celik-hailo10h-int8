"""Shared definitions: classes, corruptions and classical preprocessing.

Used on the PC (data generation, FP32 reference) and on the Raspberry Pi
(evaluation), so it depends only on numpy and OpenCV.
"""
import cv2
import numpy as np

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

# Corruption levels. Noise and blur follow the ImageNet-C scale
# (Hendrycks & Dietterich, 2019): gaussian_noise severity 1 and 3 use
# sigma = 0.08 and 0.18; gaussian_blur severity 1 and 3 use sigma = 1 and 3.
# Darkness is a gamma curve out = in ** gamma (gamma > 1 darkens).
CORRUPTIONS = {
    "clean": None,
    "noise_l": ("noise", 0.08),
    "noise_h": ("noise", 0.18),
    "blur_l": ("blur", 1.0),
    "blur_h": ("blur", 3.0),
    "dark_l": ("dark", 1.8),
    "dark_h": ("dark", 2.5),
}


def imread(path, flags=cv2.IMREAD_GRAYSCALE):
    """cv2.imread that also works on non-ASCII Windows paths."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def imwrite(path, img):
    ok, buf = cv2.imencode("." + str(path).rsplit(".", 1)[-1], img)
    assert ok, path
    buf.tofile(str(path))


def corrupt(img: np.ndarray, kind: str, level: float, rng: np.random.Generator) -> np.ndarray:
    """Apply one corruption to a uint8 image (gray or BGR). Returns uint8."""
    x = img.astype(np.float32) / 255.0
    if kind == "noise":
        x = x + rng.normal(0.0, level, size=x.shape).astype(np.float32)
    elif kind == "blur":
        x = cv2.GaussianBlur(x, (0, 0), sigmaX=level, sigmaY=level, borderType=cv2.BORDER_REFLECT)
    elif kind == "dark":
        x = np.power(x, level)
    else:
        raise ValueError(kind)
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def corrupt_by_name(img, name, rng):
    spec = CORRUPTIONS[name]
    return img if spec is None else corrupt(img, spec[0], spec[1], rng)


# Default preprocessing parameters; tune_preprocess.py picks the final
# values on the validation split and writes them to results/preprocess.json.
PRE_DEFAULT = {"median_k": 3, "clahe_clip": 2.0, "clahe_tile": 8}


_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_sigma(gray: np.ndarray) -> float:
    """Fast Gaussian-noise std estimate (Immerkaer, 1996), in 0..1 units."""
    h, w = gray.shape
    conv = cv2.filter2D(gray.astype(np.float32) / 255.0, -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT)
    return float(np.sqrt(np.pi / 2) * np.abs(conv[1:-1, 1:-1]).sum() / (6 * (w - 2) * (h - 2)))


def preprocess(img: np.ndarray, median_k=3, clahe_clip=2.0, clahe_tile=8, noise_thr=None) -> np.ndarray:
    """Median filter followed by CLAHE. Works on gray or BGR uint8 images.
    If noise_thr is set, the median filter is applied only when the
    estimated noise std exceeds it (noise-gated variant)."""
    gray_in = img.ndim == 2
    g = img if gray_in else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if noise_thr is not None and noise_sigma(g) < noise_thr:
        median_k = 0
    if median_k and median_k > 1:
        g = cv2.medianBlur(g, int(median_k))
    if clahe_clip and clahe_clip > 0:
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip), tileGridSize=(int(clahe_tile), int(clahe_tile)))
        g = clahe.apply(g)
    return g if gray_in else cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
