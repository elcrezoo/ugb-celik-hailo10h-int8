"""Export each trained seed to ONNX, plus a 'heads' ONNX cut at the six raw
Detect-head convolutions (the same graph the Hailo DFC compiles).

Output per seed: models/s{seed}/best.onnx, models/s{seed}/heads.onnx,
models/s{seed}/end_nodes.json
"""
import json
import shutil
from pathlib import Path

import onnx
from onnx.utils import Extractor
from ultralytics import YOLO

ROOT = Path(__file__).absolute().parents[1]
IMGSZ = 640


def head_outputs(model: onnx.ModelProto):
    """Find the last Conv of cv2.{i} (box, 64 ch) and cv3.{i} (cls) branches."""
    outs = {}
    for n in model.graph.node:
        if n.op_type != "Conv":
            continue
        name = n.name
        for i in range(3):
            for br in ("cv2", "cv3"):
                if f"/{br}.{i}/{br}.{i}.2/Conv" in name and "one2one" not in name:
                    outs[(i, br)] = (n.name, n.output[0])
    assert len(outs) == 6, outs
    order = [(i, br) for i in range(3) for br in ("cv2", "cv3")]
    return [outs[k] for k in order]


def main(seeds=(0, 1, 2)):
    for s in seeds:
        pt = ROOT / "runs" / f"yolo11n_s{s}" / "weights" / "best.pt"
        out = ROOT / "models" / f"s{s}"
        out.mkdir(parents=True, exist_ok=True)
        f = YOLO(str(pt)).export(format="onnx", imgsz=IMGSZ, opset=11, simplify=True, dynamic=False)
        shutil.copy2(f, out / "best.onnx")
        m = onnx.load(str(out / "best.onnx"))
        heads = head_outputs(m)
        inp = m.graph.input[0].name
        sub = Extractor(m).extract_model([inp], [t for _, t in heads])
        onnx.save(sub, str(out / "heads.onnx"))
        (out / "end_nodes.json").write_text(json.dumps(
            {"input": inp, "end_node_names": [n for n, _ in heads], "end_tensors": [t for _, t in heads]}, indent=2))
        print("seed", s, "->", out)


if __name__ == "__main__":
    main()
