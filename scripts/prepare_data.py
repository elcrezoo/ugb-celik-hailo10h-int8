"""Convert NEU-DET (Pascal VOC) to YOLO format, make a class-balanced
70/15/15 split with seed 42, and write corrupted copies of the test split.

Output:
  data/yolo/images/{train,val,test}/*.jpg, data/yolo/labels/...
  data/yolo/splits/{train,val,test}.txt   (file names, for reproducibility)
  data/yolo/neu.yaml
  data/corrupted/<corruption>/images/*.jpg + labels/ (test split only)
"""
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from common import CLASSES, CORRUPTIONS, corrupt_by_name, imread, imwrite

ROOT = Path(__file__).absolute().parents[1]
RAW = ROOT / "data" / "raw" / "NEU-DET"
OUT = ROOT / "data" / "yolo"
COR = ROOT / "data" / "corrupted"
COR_VAL = ROOT / "data" / "corrupted_val"
SEED = 42


def voc_to_yolo(xml_path: Path):
    r = ET.parse(xml_path).getroot()
    w = float(r.find("size/width").text)
    h = float(r.find("size/height").text)
    lines = []
    for o in r.findall("object"):
        c = CLASSES.index(o.find("name").text.strip())
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(w, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(h, max(y1, y2))
        lines.append(f"{c} {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
    return lines


def main():
    imgs = sorted((RAW / "IMAGES").glob("*.jpg"))
    assert len(imgs) == 1800, len(imgs)
    by_cls = {c: [] for c in CLASSES}
    for p in imgs:
        by_cls[p.stem.rsplit("_", 1)[0]].append(p)
    rnd = random.Random(SEED)
    split = {"train": [], "val": [], "test": []}
    for c in CLASSES:
        items = sorted(by_cls[c])
        assert len(items) == 300, (c, len(items))
        rnd.shuffle(items)
        split["train"] += items[:210]
        split["val"] += items[210:255]
        split["test"] += items[255:]

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "splits").mkdir(parents=True)
    for s, items in split.items():
        (OUT / "images" / s).mkdir(parents=True)
        (OUT / "labels" / s).mkdir(parents=True)
        for p in items:
            shutil.copy2(p, OUT / "images" / s / p.name)
            lab = voc_to_yolo(RAW / "ANNOTATIONS" / (p.stem + ".xml"))
            (OUT / "labels" / s / (p.stem + ".txt")).write_text("\n".join(lab) + "\n")
        (OUT / "splits" / f"{s}.txt").write_text("\n".join(p.name for p in items) + "\n")
        print(s, len(items))

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (OUT / "neu.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n")

    # Corrupted copies (fixed seed per corruption so they are reproducible).
    # Test copies are for the final results; validation copies are only for
    # choosing the preprocessing parameters.
    for sname, base, off in (("test", COR, 0), ("val", COR_VAL, 100)):
        if base.exists():
            shutil.rmtree(base)
        for ci, name in enumerate(CORRUPTIONS):
            rng = np.random.default_rng(SEED + off + ci)
            di, dl = base / name / "images", base / name / "labels"
            di.mkdir(parents=True)
            dl.mkdir(parents=True)
            for p in split[sname]:
                img = imread(p)
                out = corrupt_by_name(img, name, rng)
                # PNG keeps the corruption exact (JPEG would smooth the noise)
                imwrite(di / (p.stem + ".png"), out)
                shutil.copy2(OUT / "labels" / sname / (p.stem + ".txt"), dl / (p.stem + ".txt"))
            print("corrupted", sname, name)


if __name__ == "__main__":
    main()
