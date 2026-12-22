"""Doğrulama betiği: eğitim/test ayrımını ve test sonuçlarını yeniden üretir.

Çalıştırma (bu klasörde):
    python dogrula.py               # hızlı: temiz + gürültü σ=0,08, FP32 ve INT8, ön işlemesiz ve kapılı medyan
    python dogrula.py --tam         # 7 test kümesinin tamamı
    python dogrula.py --ultralytics # ek olarak Ultralytics'in kendi test doğrulaması (best.pt)

Gerekenler: Python 3.10+, numpy, opencv-python, onnxruntime, pandas (Ultralytics yalnız --ultralytics için).
Çıktılar: ciktilar/olcumler.csv, ciktilar/ornek_tahminler/*.png
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

HERE = Path(__file__).absolute().parent
sys.path.insert(0, str(HERE / "kod"))
from common import CLASSES, imread, imwrite  # noqa: E402
from evalcore import STRIDES, read_labels  # noqa: E402
from metrics_prf import confusion, prf_from_matrix  # noqa: E402
from runner import run_folder  # noqa: E402

SET_TR = {"clean": "Temiz", "noise_l": "Gürültü σ=0,08", "noise_h": "Gürültü σ=0,18", "blur_l": "Bulanıklık σ=1",
          "blur_h": "Bulanıklık σ=3", "dark_l": "Karanlık γ=1,8", "dark_h": "Karanlık γ=2,5"}


class Onnx:
    def __init__(self, path):
        self.s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.i = self.s.get_inputs()[0].name

    def infer(self, x):
        o = self.s.run(None, {self.i: (x.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]})
        return {s: (o[2 * k][0].transpose(1, 2, 0), o[2 * k + 1][0].transpose(1, 2, 0)) for k, s in enumerate(STRIDES)}


def check_split():
    sp = {k: set((HERE / f"veri/yolo/splits/{k}.txt").read_text().split()) for k in ("train", "val", "test")}
    print("\n1) Eğitim / doğrulama / test ayrımı")
    for k, v in sp.items():
        per = pd.Series([n.rsplit("_", 1)[0] for n in v]).value_counts().to_dict()
        print(f"   {k:5s}: {len(v):4d} görüntü  sınıf başına: {per}")
    ok = not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"])
    print("   Kümeler arasında ortak görüntü:", "YOK (ayrım doğru)" if ok else "VAR (HATA)")
    test_imgs = {p.stem for p in (HERE / "veri/test_kumeleri/clean/images").glob("*.png")}
    same = test_imgs == {Path(n).stem for n in sp["test"]}
    print("   Bozulmuş test kümeleri test listesinden mi üretilmiş:", "EVET" if same else "HAYIR (HATA)")
    return ok and same


def draw(img_gray, det, gt, path):
    im = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)
    im = cv2.resize(im, (400, 400), interpolation=cv2.INTER_NEAREST)
    f = 400 / img_gray.shape[0]
    for c, x1, y1, x2, y2 in gt:
        cv2.rectangle(im, (int(x1 * f), int(y1 * f)), (int(x2 * f), int(y2 * f)), (0, 200, 0), 2)
    for x1, y1, x2, y2, conf, c in det[det[:, 4] >= 0.25]:
        cv2.rectangle(im, (int(x1 * f), int(y1 * f)), (int(x2 * f), int(y2 * f)), (0, 0, 230), 1)
        cv2.putText(im, f"{CLASSES[int(c)][:7]} {conf:.2f}", (int(x1 * f), max(10, int(y1 * f) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 230), 1)
    imwrite(path, im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tam", action="store_true")
    ap.add_argument("--ultralytics", action="store_true")
    a = ap.parse_args()
    out = HERE / "ciktilar"
    (out / "ornek_tahminler").mkdir(parents=True, exist_ok=True)
    split_ok = check_split()
    sets = list(SET_TR) if a.tam else ["clean", "noise_l"]
    exp = pd.read_csv(HERE / "beklenen_sonuclar_tohum0.csv").set_index(["model", "preprocess", "corruption"])
    import json
    pres = {"none": None, "gated": json.loads((HERE / "model/preprocess_gated.json").read_text())}
    models = {"fp32": HERE / "model/yolo11n_s0_fp32.onnx", "int8_clean": HERE / "model/yolo11n_s0_int8_temiz_kalibrasyon.onnx"}
    print("\n2) Test ölçümü (tohum 0, 270 test görüntüsü, PC işlemcisi)")
    rows = []
    for mname, mp in models.items():
        be = Onnx(mp)
        for pname, pre in pres.items():
            if mname == "fp32" and pname != "none":
                continue
            for c in sets:
                t0 = time.time()
                m, dets = run_folder(be, HERE / "veri/test_kumeleri" / c, pre, keep_dets=True)
                # precision / recall / F1 at IoU 0.5, confidence 0.25
                folder = HERE / "veri/test_kumeleri" / c
                mat = 0
                for stem, d in dets.items():
                    g = imread(folder / "images" / f"{stem}.png")
                    gt = read_labels(folder / "labels" / f"{stem}.txt", g.shape[1], g.shape[0])
                    mat = mat + confusion(d, gt)
                allr = prf_from_matrix(mat)[-1]
                e = exp.loc[(mname, pname, c)].map50_95
                ok = abs(m["map50_95"] - e) < 0.002
                rows.append({"model": mname, "on_isleme": pname, "kume": SET_TR[c], "mAP50-95": round(m["map50_95"], 4),
                             "beklenen": round(e, 4), "uyum": "EVET" if ok else "HAYIR", "mAP50": round(m["map50"], 4),
                             "kesinlik": round(allr["precision"], 3), "duyarlilik": round(allr["recall"], 3), "F1": round(allr["f1"], 3),
                             "sure_s": round(time.time() - t0, 1)})
                print(f"   {mname:10s} {pname:5s} {SET_TR[c]:16s} mAP50-95 {m['map50_95']:.4f}  beklenen {e:.4f}  "
                      f"{'✓' if ok else '✗'}   P {allr['precision']:.3f} R {allr['recall']:.3f} F1 {allr['f1']:.3f}")
                if mname == "int8_clean":
                    for stem in list(dets)[:: 45][:6]:
                        g = imread(folder / "images" / f"{stem}.png")
                        gt = read_labels(folder / "labels" / f"{stem}.txt", g.shape[1], g.shape[0])
                        draw(g, dets[stem], gt, out / "ornek_tahminler" / f"{c}_{pname}_{stem}.png")
    df = pd.DataFrame(rows)
    df.to_csv(out / "olcumler.csv", index=False, encoding="utf-8-sig")
    print(f"\nSonuç: ayrım {'doğru' if split_ok else 'HATALI'}, {int((df.uyum == 'EVET').sum())}/{len(df)} ölçüm çalışmadaki değerle aynı.")
    print("Ayrıntı: ciktilar/olcumler.csv; örnek tahminler (yeşil = gerçek, kırmızı = tahmin): ciktilar/ornek_tahminler/")
    if a.ultralytics:
        from ultralytics import YOLO
        r = YOLO(str(HERE / "model/yolo11n_s0_best.pt")).val(data=str(HERE / "veri/yolo/neu.yaml"), split="test", imgsz=640, batch=16,
                                                               workers=0, plots=False, verbose=False)
        print(f"\n3) Ultralytics test doğrulaması (kendi ölçüm kodu, 672 dolgulu giriş): mAP50-95 {r.box.map:.4f}, mAP50 {r.box.map50:.4f}, "
              f"kesinlik {r.box.mp:.3f}, duyarlılık {r.box.mr:.3f}")


if __name__ == "__main__":
    main()
