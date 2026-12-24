"""All report figures and tables -> sekiller_ve_tablolar/ (Turkish labels).

Inputs : results/pc_test.csv, results/hailo_test.csv, results/{pc,hailo}_prf.csv,
         results/hailo_confusion.npz, results/pi_timing.csv, runs/yolo11n_s*/results.csv,
         data/yolo/splits, results/corruption_grid.png, results/errors/*.png
Outputs: sekiller_ve_tablolar/sekiller/Sekil_NN_*.png (300 dpi)
         sekiller_ve_tablolar/tablolar/Tablo_NN_*.csv and Tum_Tablolar.xlsx
Usage  : python scripts/make_figures.py
"""
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(Path(__file__).absolute().parent / "akademik"))
from mpl_akademik import DESEN, OI, SERI_STIL, kaydet, panel, stil_uygula  # noqa: E402

from common import CLASSES, CORRUPTIONS  # noqa: E402

R = ROOT / "results"
OUT = ROOT / "sekiller_ve_tablolar"
FIG, TAB = OUT / "sekiller", OUT / "tablolar"
SETS = list(CORRUPTIONS)
SET_TR = {"clean": "Temiz", "noise_l": "Gürültü σ=0,08", "noise_h": "Gürültü σ=0,18", "blur_l": "Bulanıklık σ=1",
          "blur_h": "Bulanıklık σ=3", "dark_l": "Karanlık γ=1,8", "dark_h": "Karanlık γ=2,5"}
SET_KISA = {"clean": "Temiz", "noise_l": "G .08", "noise_h": "G .18", "blur_l": "B 1", "blur_h": "B 3",
            "dark_l": "K 1,8", "dark_h": "K 2,5"}
CLS_TR = {"crazing": "Çatlak ağı (crazing)", "inclusion": "Kalıntı (inclusion)", "patches": "Leke (patches)",
          "pitted_surface": "Oyuk yüzey (pitted)", "rolled-in_scale": "Hadde tufalı (rolled-in)", "scratches": "Çizik (scratches)"}
COND = [("int8_clean", "none", "1 INT8 temel"), ("int8_clean", "fixed", "2 Medyan + CLAHE"),
        ("int8_mixed", "none", "3 Bozuk kalibrasyon"), ("int8_mixed", "fixed", "4 Kalibrasyon + medyan/CLAHE"),
        ("int8_clean", "gated", "5 Kapılı medyan"), ("int8_mixed", "gated", "6 Kalibrasyon + kapılı medyan")]
FP32 = ("fp32", "none", "FP32 referans")
TABLES = {}


def tr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def pm(m, s, n=3):
    return f"{tr(m, n)} ± {tr(s, n)}"


def save_table(name, df):
    TABLES[name] = df
    df.to_csv(TAB / f"{name}.csv", index=False, encoding="utf-8-sig")


def load():
    pc = pd.read_csv(R / "pc_test.csv")
    hl = pd.read_csv(R / "hailo_test.csv")
    return pc, hl


def agg(df, model, pre, sets=SETS):
    d = df[(df.model == model) & (df.preprocess == pre)]
    out = {}
    for c in sets:
        s = d[d.corruption == c].map50_95
        out[c] = (s.mean(), s.std())
    cm = d[d.corruption != "clean"].groupby("seed").map50_95.mean()
    out["cor"] = (cm.mean(), cm.std())
    return out


# ---------------------------------------------------------------- data split
def fig_split():
    C = CLASSES
    rows = []
    for sp in ("train", "val", "test"):
        names = (ROOT / f"data/yolo/splits/{sp}.txt").read_text().split()
        img = Counter(n.rsplit("_", 1)[0] for n in names)
        box = Counter()
        for n in names:
            for l in (ROOT / f"data/yolo/labels/{sp}" / (Path(n).stem + ".txt")).read_text().splitlines():
                if l.strip():
                    box[C[int(l.split()[0])]] += 1
        for c in C:
            rows.append({"split": sp, "class": c, "images": img[c], "boxes": box[c]})
    df = pd.DataFrame(rows)
    sp_tr = {"train": "Eğitim", "val": "Doğrulama", "test": "Test"}
    t = df.pivot(index="class", columns="split", values=["images", "boxes"])
    tab = pd.DataFrame({"Sınıf": [CLS_TR[c] for c in C]})
    for sp in ("train", "val", "test"):
        tab[f"{sp_tr[sp]} görüntü"] = [int(t.loc[c, ("images", sp)]) for c in C]
        tab[f"{sp_tr[sp]} kutu"] = [int(t.loc[c, ("boxes", sp)]) for c in C]
    tot = {"Sınıf": "Toplam", **{k: int(tab[k].sum()) for k in tab.columns[1:]}}
    save_table("Tablo_01_veri_bolunmesi", pd.concat([tab, pd.DataFrame([tot])], ignore_index=True))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    x = np.arange(len(C))
    for ax, what, lab, h in ((axs[0], "images", "Görüntü sayısı", "a"), (axs[1], "boxes", "Kutu (hata) sayısı", "b")):
        for i, sp in enumerate(("train", "val", "test")):
            ax.bar(x + (i - 1) * 0.27, [t.loc[c, (what, sp)] for c in C], 0.27, label=sp_tr[sp], **DESEN[i])
        ax.set_xticks(x, [c.split("_")[0].replace("rolled-in", "rolled") for c in C], rotation=30, ha="right")
        ax.set_ylabel(lab)
        panel(ax, h, "Görüntü" if what == "images" else "Etiketli kutu")
    axs[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(1.1, 1.28))
    kaydet(fig, FIG / "Sekil_01_veri_bolunmesi_sinif_dagilimi.png", kategorik_x=axs)


# ---------------------------------------------------------------- training
def fig_training():
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    rows = []
    for s in (0, 1, 2):
        d = pd.read_csv(ROOT / f"runs/yolo11n_s{s}/results.csv")
        d.columns = [c.strip() for c in d.columns]
        st = SERI_STIL[s] | {"marker": None}
        axs[0].plot(d.epoch, d["train/box_loss"] + d["train/cls_loss"] + d["train/dfl_loss"], **st, label=f"Tohum {s} eğitim")
        axs[0].plot(d.epoch, d["val/box_loss"] + d["val/cls_loss"] + d["val/dfl_loss"], color=st["color"], ls=":", lw=1.0)
        axs[1].plot(d.epoch, d["metrics/mAP50-95(B)"], **st, label=f"Tohum {s}")
        axs[2].plot(d.epoch, d["metrics/precision(B)"], **st)
        axs[2].plot(d.epoch, d["metrics/recall(B)"], color=st["color"], ls=":", lw=1.0)
        b = d["metrics/mAP50-95(B)"].idxmax()
        p, r = d["metrics/precision(B)"][b], d["metrics/recall(B)"][b]
        rows.append({"Tohum": s, "Epoch": len(d), "En iyi epoch": int(d.epoch[b]),
                     "Doğrulama mAP@50-95": tr(d["metrics/mAP50-95(B)"][b]), "Doğrulama mAP@50": tr(d["metrics/mAP50(B)"][b]),
                     "Kesinlik": tr(p), "Duyarlılık": tr(r), "F1": tr(2 * p * r / (p + r)),
                     "Eğitim süresi (dk)": tr(d.time.iloc[-1] / 60, 1)})
    axs[0].set_ylabel("Toplam kayıp"); axs[0].set_xlabel("Epoch"); panel(axs[0], "a", "Kayıp")
    axs[1].set_ylabel("mAP@50-95"); axs[1].set_xlabel("Epoch"); panel(axs[1], "b", "Doğrulama mAP")
    axs[2].set_ylabel("Değer"); axs[2].set_xlabel("Epoch"); panel(axs[2], "c", "Kesinlik ve duyarlılık")
    axs[1].legend(loc="lower right")
    fig.subplots_adjust(wspace=0.38)
    kaydet(fig, FIG / "Sekil_05_egitim_egrileri.png")
    save_table("Tablo_03_egitim_sonuclari_dogrulama", pd.DataFrame(rows))
    args = {}
    for l in (ROOT / "runs/yolo11n_s0/args.yaml").read_text().splitlines():
        if ":" in l:
            k, v = l.split(":", 1)
            args[k.strip()] = v.strip()
    hp = [("Model", "YOLO11n (COCO ön eğitimli yolo11n.pt)"), ("Giriş boyutu", "640 × 640"), ("Epoch", args["epochs"]),
          ("Erken durdurma sabrı", args["patience"]), ("Yığın (batch)", args["batch"]),
          ("Optimizasyon", "AdamW (otomatik seçim), öğrenme oranı 0,001, momentum 0,9"),
          ("Ağırlık azaltma", args["weight_decay"].replace(".", ",")), ("Isınma", f"{args['warmup_epochs'].replace('.', ',')} epoch"),
          ("Veri artırma", "mozaik (son 10 epoch kapalı), yatay çevirme 0,5, ölçek 0,5, öteleme 0,1, HSV"),
          ("Karışık duyarlık (AMP)", "açık"), ("Tohumlar", "0, 1, 2 (deterministik mod)"),
          ("Eğitim donanımı (PC)", "Intel Core i7-13650HX, NVIDIA RTX 4050 Laptop GPU; Ultralytics 8.4.249, PyTorch 2.11"),
          ("Benzetim (PC)", "ONNX Runtime 1.26.0, statik INT8 (QDQ), aynı bilgisayarda"),
          ("Hailo derlemesi", "Hailo Dataflow Compiler 5.1.0, WSL2 Ubuntu 22.04, yalnız işlemci"),
          ("Kenar test donanımı", "Raspberry Pi 5 (8 GB) + Raspberry Pi AI HAT+ 2 (Hailo-10H NPU), HailoRT 5.1.1"),
          ("Kenar işlemci referansı", "Raspberry Pi 5 işlemcisi (Cortex-A76), ONNX Runtime 1.32.0, FP32 ve INT8")]
    save_table("Tablo_02_egitim_ayarlari", pd.DataFrame(hp, columns=["Ayar", "Değer"]))


# ---------------------------------------------------------------- mAP tables
def tables_map(pc, hl):
    for name, df, include_fp32 in (("Tablo_04_PC_ONNX_INT8_mAP", pc, True), ("Tablo_05_Hailo10H_mAP", hl, False)):
        rows = []
        conds = ([FP32] if include_fp32 else []) + COND
        for m, p, lab in conds:
            a = agg(df, m, p)
            rows.append({"Durum": lab, **{SET_TR[c]: pm(*a[c]) for c in SETS}, "Bozuk ort.": pm(*a["cor"])})
        save_table(name, pd.DataFrame(rows))
    # rPC on Hailo
    base = hl[(hl.preprocess == "none") & (hl.corruption == "clean")].set_index(["model", "seed"]).map50_95
    hl = hl.copy()
    hl["rpc"] = hl.apply(lambda x: x.map50_95 / base[(x.model, x.seed)], axis=1)
    rows, mat = [], []
    for m, p, lab in COND:
        d = hl[(hl.model == m) & (hl.preprocess == p)]
        v = [d[d.corruption == c].rpc.mean() for c in SETS[1:]]
        mat.append(v)
        rows.append({"Durum": lab, **{SET_TR[c]: tr(x, 2) for c, x in zip(SETS[1:], v)}})
    save_table("Tablo_06_Hailo10H_rPC", pd.DataFrame(rows))
    mat = np.array(mat)
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1.1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, tr(mat[i, j], 2), ha="center", va="center", fontsize=8, color="white" if mat[i, j] > 0.7 else "black")
    ax.set_xticks(range(6), [SET_TR[c] for c in SETS[1:]], rotation=25, ha="right")
    ax.set_yticks(range(6), [c[2] for c in COND])
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("rPC")
    kaydet(fig, FIG / "Sekil_12_Hailo10H_rPC_isi_haritasi.png", kategorik_x=[ax], kategorik_y=[ax])


def fig_map_bars(pc, hl):
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    series = [(pc, *FP32)] + [(hl, *c) for c in COND]
    w = 0.8 / len(series)
    x = np.arange(len(SETS))
    styles = [dict(color="#9E9E9E", hatch="", edgecolor="black", lw=0.5)] + DESEN + [dict(color=OI[5], hatch="++", edgecolor="black", lw=0.5)]
    for i, (df, m, p, lab) in enumerate(series):
        a = agg(df, m, p)
        ax.bar(x + (i - len(series) / 2 + 0.5) * w, [a[c][0] for c in SETS], w, yerr=[a[c][1] for c in SETS],
               label=lab + (" (PC)" if df is pc else ""), capsize=1.5, error_kw={"lw": 0.6}, **styles[i])
    ax.set_xticks(x, [SET_TR[c] for c in SETS], rotation=15)
    ax.set_ylabel("mAP@50-95 (test)")
    ax.set_ylim(0, 0.45)
    ax.legend(ncol=4, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    kaydet(fig, FIG / "Sekil_06_Hailo10H_bozulma_basina_mAP.png", kategorik_x=[ax])


def radar(ax, labels, series, rmax):
    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    ang += ang[:1]
    for (lab, vals, st) in series:
        v = list(vals) + [vals[0]]
        ax.plot(ang, v, label=lab, **st)
        ax.fill(ang, v, color=st["color"], alpha=0.06)
    ax.set_xticks(ang[:-1], labels, fontsize=7.5)
    ax.set_ylim(0, rmax)
    ax.set_yticks(np.linspace(0, rmax, 5)[1:], [tr(t, 2) for t in np.linspace(0, rmax, 5)[1:]], fontsize=6.5)
    ax.set_rlabel_position(360 / len(labels) / 2)
    ax.tick_params(axis="x", pad=6)


def fig_radars(pc, hl):
    # (a) conditions over the 7 sets, (b) per-class AP under noise σ=0.08
    fig = plt.figure(figsize=(7.4, 3.7))
    ax1 = fig.add_subplot(1, 2, 1, projection="polar")
    ax2 = fig.add_subplot(1, 2, 2, projection="polar")
    sel = [FP32, COND[0], COND[1], COND[2], COND[4]]
    ser = []
    for i, (m, p, lab) in enumerate(sel):
        df = pc if m == "fp32" else hl
        a = agg(df, m, p)
        st = (dict(color="#7F7F7F", ls="-", marker="o", ms=3) if m == "fp32" else SERI_STIL[i - 1] | {"ms": 3})
        ser.append((lab, [a[c][0] for c in SETS], st))
    fig.subplots_adjust(wspace=0.55)
    radar(ax1, [SET_KISA[c] for c in SETS], ser, 0.45)
    ax1.set_title("(a) Bozulma kümeleri", loc="left", pad=22)
    ser = []
    for i, (m, p, lab) in enumerate(sel):
        df = pc if m == "fp32" else hl
        d = df[(df.model == m) & (df.preprocess == p) & (df.corruption == "noise_l")]
        st = (dict(color="#7F7F7F", ls="-", marker="o", ms=3) if m == "fp32" else SERI_STIL[i - 1] | {"ms": 3})
        ser.append((lab, [d[f"ap50_95_{c}"].mean() for c in CLASSES], st))
    radar(ax2, [c.split("_")[0].replace("rolled-in", "rolled") for c in CLASSES], ser, 0.5)
    ax2.set_title("(b) Sınıf AP, gürültü σ=0,08", loc="left", pad=22)
    ax2.legend(loc="upper center", bbox_to_anchor=(-0.15, -0.08), ncol=3, fontsize=7.5)
    fig.savefig(FIG / "Sekil_07_radar_bozulma_ve_sinif.png"); plt.close(fig)

    # class AP table (Hailo): clean and noise_l
    rows = []
    for setname in ("clean", "noise_l", "noise_h"):
        for m, p, lab in [FP32] + COND:
            df = pc if m == "fp32" else hl
            d = df[(df.model == m) & (df.preprocess == p) & (df.corruption == setname)]
            rows.append({"Küme": SET_TR[setname], "Durum": lab, **{CLS_TR[c]: tr(d[f'ap50_95_{c}'].mean()) for c in CLASSES}})
    save_table("Tablo_09_sinif_bazinda_AP", pd.DataFrame(rows))

    # radar of P / R / F1 per condition (Hailo, clean and corrupted mean)
    prf = pd.read_csv(R / "hailo_prf.csv")
    fig = plt.figure(figsize=(7.4, 3.6))
    for k, (cset, h) in enumerate((("clean", "a"), ("cor", "b"))):
        ax = fig.add_subplot(1, 2, k + 1, projection="polar")
        ser = []
        for i, (m, p, lab) in enumerate(COND):
            d = prf[(prf["class"] == "all") & (prf.model == m) & (prf.preprocess == p)]
            d = d[d.corruption == "clean"] if cset == "clean" else d[d.corruption != "clean"]
            ser.append((lab, [d.precision.mean(), d.recall.mean(), d.f1.mean()], SERI_STIL[i] | {"ms": 3}))
        radar(ax, ["Kesinlik", "Duyarlılık", "F1"], ser, 0.8)
        fig.subplots_adjust(wspace=0.55)
        ax.set_title(f"({h}) " + ("Temiz" if cset == "clean" else "Bozuk kümelerin ortalaması"), loc="left", pad=22)
        if k == 1:
            ax.legend(loc="upper center", bbox_to_anchor=(-0.15, -0.08), ncol=3, fontsize=7.5)
    fig.savefig(FIG / "Sekil_10_radar_kesinlik_duyarlilik_F1.png"); plt.close(fig)


def fig_platform(pc, hl):
    rows = []
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    x = np.arange(len(COND))
    for ax, c, h, ttl in ((axs[0], "clean", "a", "Temiz test"), (axs[1], "cor", "b", "Bozuk kümelerin ortalaması")):
        pv = [agg(pc, m, p)[c] for m, p, _ in COND]
        hv = [agg(hl, m, p)[c] for m, p, _ in COND]
        ax.bar(x - 0.2, [v[0] for v in pv], 0.4, yerr=[v[1] for v in pv], label="PC, ONNX Runtime INT8", capsize=2, **DESEN[1])
        ax.bar(x + 0.2, [v[0] for v in hv], 0.4, yerr=[v[1] for v in hv], label="Raspberry Pi 5 + Hailo-10H", capsize=2, **DESEN[0])
        ax.set_xticks(x, [k[2].split(" ")[0] for k in COND])
        ax.set_xlabel("Durum")
        ax.set_ylabel("mAP@50-95")
        panel(ax, h, ttl)
    axs[0].legend(loc="lower center", bbox_to_anchor=(1.1, 1.08), ncol=2, fontsize=8)
    kaydet(fig, FIG / "Sekil_08_platform_karsilastirmasi_PC_Hailo.png", kategorik_x=axs)
    for m, p, lab in COND:
        for c in SETS + ["cor"]:
            a, b = agg(pc, m, p)[c], agg(hl, m, p)[c]
            rows.append({"Durum": lab, "Küme": SET_TR.get(c, "Bozuk ort."), "PC ONNX INT8": pm(*a), "Hailo-10H": pm(*b),
                         "Fark (Hailo − PC)": tr(b[0] - a[0])})
    save_table("Tablo_07_PC_ve_Hailo_karsilastirmasi", pd.DataFrame(rows))


def fig_prf():
    hp = pd.read_csv(R / "hailo_prf.csv")
    pp = pd.read_csv(R / "pc_prf.csv") if (R / "pc_prf.csv").exists() else None
    rows = []
    sources = ([("PC", pp, [FP32] + COND)] if pp is not None else []) + [("Hailo-10H", hp, COND)]
    for plat, df, conds in sources:
        for m, p, lab in conds:
            d = df[(df["class"] == "all") & (df.model == m) & (df.preprocess == p)]
            for cname, sub in (("Temiz", d[d.corruption == "clean"]), ("Bozuk ort.", d[d.corruption != "clean"])):
                sub = sub.assign(acc=sub.tp / (sub.tp + sub.fp + sub.fn))
                g = sub.groupby("seed")[["precision", "recall", "f1", "acc"]].mean()
                rows.append({"Platform": plat, "Durum": lab, "Küme": cname, "Kesinlik": pm(g.precision.mean(), g.precision.std()),
                             "Duyarlılık": pm(g.recall.mean(), g.recall.std()), "F1": pm(g.f1.mean(), g.f1.std()),
                             "Tespit doğruluğu TP/(TP+FP+FN)": pm(g.acc.mean(), g.acc.std())})
    save_table("Tablo_08_kesinlik_duyarlilik_F1", pd.DataFrame(rows))
    # per-class F1 on Hailo, clean and noise σ=.08
    rows = []
    for c in ("clean", "noise_l"):
        for m, p, lab in COND:
            d = hp[(hp.model == m) & (hp.preprocess == p) & (hp.corruption == c)]
            rows.append({"Küme": SET_TR[c], "Durum": lab, **{CLS_TR[k]: tr(d[d["class"] == k].f1.mean()) for k in CLASSES}})
    save_table("Tablo_10_Hailo10H_sinif_bazinda_F1", pd.DataFrame(rows))
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    x = np.arange(len(COND))
    for ax, c, h, ttl in ((axs[0], "clean", "a", "Temiz test"), (axs[1], "cor", "b", "Bozuk kümelerin ortalaması")):
        for i, met in enumerate(("precision", "recall", "f1")):
            v = []
            for m, p, _ in COND:
                d = hp[(hp["class"] == "all") & (hp.model == m) & (hp.preprocess == p)]
                d = d[d.corruption == "clean"] if c == "clean" else d[d.corruption != "clean"]
                v.append(d.groupby("seed")[met].mean())
            ax.bar(x + (i - 1) * 0.27, [s.mean() for s in v], 0.27, yerr=[s.std() for s in v], capsize=1.5,
                   label={"precision": "Kesinlik", "recall": "Duyarlılık", "f1": "F1"}[met], **DESEN[i])
        ax.set_xticks(x, [k[2].split(" ")[0] for k in COND])
        ax.set_xlabel("Durum")
        panel(ax, h, ttl)
    axs[0].set_ylabel("Değer (IoU ≥ 0,5; güven ≥ 0,25)")
    axs[1].legend(fontsize=7.5)
    kaydet(fig, FIG / "Sekil_09_Hailo10H_kesinlik_duyarlilik_F1.png", kategorik_x=axs)


def fig_confusion():
    z = np.load(R / "hailo_confusion.npz")
    keys = list(z.keys())

    def summed(model, pre, cor):
        return sum(z[k] for k in keys if k.split("|")[1:] == [model, pre, cor])
    panels = [("int8_clean", "none", "clean", "a", "INT8 temel, temiz"), ("int8_clean", "none", "noise_l", "b", "INT8 temel, gürültü σ=0,08"),
              ("int8_clean", "gated", "noise_l", "c", "Kapılı medyan, gürültü σ=0,08")]
    labs = [c.split("_")[0].replace("rolled-in", "rolled") for c in CLASSES] + ["arka plan"]
    fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.9))
    for ax, (m, p, c, h, ttl) in zip(axs, panels):
        mat = summed(m, p, c).astype(float)
        col = mat.sum(0, keepdims=True)
        norm = np.divide(mat, col, out=np.zeros_like(mat), where=col > 0) * 100
        norm[:, -1] = 0
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
        for i in range(7):
            for j in range(6):
                if norm[i, j] >= 0.5:
                    ax.text(j, i, f"{norm[i, j]:.0f}", ha="center", va="center", fontsize=6, color="white" if norm[i, j] > 55 else "black")
            if mat[i, 6] > 0 and i < 6:
                ax.text(6, i, f"{int(mat[i, 6] / 3)}", ha="center", va="center", fontsize=6, color="#555555")
        ax.set_xticks(range(7), labs, rotation=60, fontsize=6.5)
        ax.set_yticks(range(7), labs, fontsize=6.5)
        ax.grid(False)
        ax.set_xlabel("Gerçek sınıf", fontsize=8)
        panel(ax, h, ttl)
    axs[0].set_ylabel("Tahmin", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "Sekil_11_Hailo10H_karisiklik_matrisleri.png"); plt.close(fig)


def fig_timing(hl):
    t = pd.read_csv(R / "pi_timing.csv").set_index("part").median_ms
    hn = hl[hl.preprocess == "none"][["ms_pre", "ms_infer", "ms_post"]].median()
    hg = hl[hl.preprocess == "gated"][["ms_pre", "ms_infer", "ms_post"]].median()
    rows = [("Pi 5 CPU, FP32 (ONNX Runtime)", t["fp32_resize"], t["fp32_infer"], t["fp32_post"]),
            ("Pi 5 CPU, INT8 (ONNX Runtime)", t["int8_resize"], t["int8_infer"], t["int8_post"]),
            ("Pi 5 + Hailo-10H, INT8", hn.ms_pre, hn.ms_infer, hn.ms_post),
            ("Pi 5 + Hailo-10H, INT8 + kapılı medyan", hg.ms_pre, hg.ms_infer, hg.ms_post)]
    df = pd.DataFrame(rows, columns=["Yapılandırma", "Girdi hazırlama (ms)", "Çıkarım (ms)", "Son işleme (ms)"])
    df["Toplam (ms)"] = df.iloc[:, 1:4].sum(1)
    df["FPS"] = 1000 / df["Toplam (ms)"]
    out = df.copy()
    for c in out.columns[1:]:
        out[c] = out[c].map(lambda v: tr(v, 1))
    save_table("Tablo_11_sure_olcumleri", out)
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    y = np.arange(len(df))[::-1]
    left = np.zeros(len(df))
    for i, (c, lab) in enumerate((("Girdi hazırlama (ms)", "Girdi hazırlama"), ("Çıkarım (ms)", "Çıkarım"), ("Son işleme (ms)", "Son işleme"))):
        ax.barh(y, df[c], left=left, label=lab, height=0.6, **DESEN[i])
        left += df[c].values
    for yy, tot, fps in zip(y, df["Toplam (ms)"], df["FPS"]):
        ax.text(tot + 2, yy, f"{tr(tot, 1)} ms ({tr(fps, 1)} FPS)", va="center", fontsize=8)
    ax.set_yticks(y, df["Yapılandırma"])
    ax.set_xlabel("Görüntü başına süre (ms, medyan)")
    ax.set_xlim(0, left.max() * 1.3)
    ax.legend(loc="lower right", fontsize=7.5)
    kaydet(fig, FIG / "Sekil_13_sure_karsilastirmasi.png", kategorik_y=[ax])


def fig_corruptions():
    from common import imread, preprocess
    names = ["crazing_119", "pitted_surface_171", "scratches_141"]
    fig, axs = plt.subplots(len(names), 7, figsize=(7.4, 3.5))
    for i, n in enumerate(names):
        for j, c in enumerate(SETS):
            axs[i, j].imshow(imread(ROOT / f"data/corrupted/{c}/images/{n}.png"), cmap="gray", vmin=0, vmax=255)
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            for sp in axs[i, j].spines.values():
                sp.set_visible(False)
            if i == 0:
                axs[i, j].set_title(SET_TR[c], fontsize=7.5)
        axs[i, 0].set_ylabel(n.rsplit("_", 1)[0].split("_")[0].replace("pitted", "pitted"), fontsize=8)
    fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.05, right=0.995, top=0.92, bottom=0.01)
    fig.savefig(FIG / "Sekil_02_bozulma_ornekleri.png"); plt.close(fig)
    # preprocessing example
    fx = json.loads((R / "preprocess_fixed.json").read_text())
    gt = json.loads((R / "preprocess_gated.json").read_text())
    from common import noise_sigma
    fig, axs = plt.subplots(2, 4, figsize=(7.4, 4.0))
    for i, c in enumerate(("clean", "noise_l")):
        g = imread(ROOT / f"data/corrupted/{c}/images/scratches_141.png")
        ims = [g, preprocess(g, **fx), preprocess(g, **gt)]
        ttl = ["Girdi", "Sabit medyan 3×3 + CLAHE", "Kapılı medyan 5×5"]
        for j, (im, t) in enumerate(zip(ims, ttl)):
            axs[i, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            axs[i, j].set_title(t if i == 0 else "", fontsize=8)
        axs[i, 0].set_ylabel(f"{SET_TR[c]}\nσ̂ = {tr(noise_sigma(g), 3)}", fontsize=8)
        axs[i, 3].hist(g.ravel(), bins=64, color=OI[1], alpha=0.6, label="girdi")
        axs[i, 3].hist(ims[1].ravel(), bins=64, color=OI[0], alpha=0.5, label="medyan + CLAHE")
        axs[i, 3].set_yticks([])
        axs[i, 3].set_title("Gri düzey histogramı" if i == 0 else "", fontsize=8)
        for j in range(3):
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
    axs[0, 3].legend(fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIG / "Sekil_04_on_isleme_ornegi.png"); plt.close(fig)


def fig_flow():
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.set_xlim(0, 100); ax.set_ylim(3, 99); ax.axis("off")

    def kutu(x0, x1, yc, h, baslik, alt, renk, ust=0.18, asagi=0.20):
        ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0.5", fc=renk, ec="black",
                                    lw=0.8, alpha=0.25))
        ax.text((x0 + x1) / 2, yc + h * ust, baslik, ha="center", va="center", fontsize=8.2, weight="bold")
        ax.text((x0 + x1) / 2, yc - h * asagi, alt, ha="center", va="center", fontsize=7.2)

    ar = dict(arrowstyle="-|>", lw=1.0, color="black", shrinkA=0, shrinkB=0)
    def ok(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=ar)
    def cizgi(xs, ys):
        ax.plot(xs, ys, color="black", lw=1.0)

    H = 9.5
    kutu(20, 80, 93, H, "1. Veri", "NEU-DET, 1800 görüntü, 6 sınıf; eğitim / doğrulama / test = 1260 / 270 / 270", "#BBBBBB")
    ok(50, 88.2, 50, 84.0)
    kutu(20, 80, 79, H, "2. Eğitim", "YOLO11n, 150 epoch, 3 tohum (RTX 4050); ONNX'e aktarım (FP32)", OI[1])
    ok(50, 74.2, 50, 70.0)
    kutu(20, 80, 65, H, "3. INT8 nicemleme", "kalibrasyon yalnız eğitim görüntüleriyle: temiz 1024 / karışık 512 + 512", OI[0])
    cizgi([50, 50], [60.2, 57.0]); cizgi([26, 74], [57.0, 57.0])
    ok(26, 57.0, 26, 53.8); ok(74, 57.0, 74, 53.8)
    kutu(4, 48, 49, H, "4a. Bilgisayar (benzetim)", "ONNX Runtime statik INT8", OI[2])
    kutu(52, 96, 49, H, "4b. Kenar cihaz", "Hailo DFC → HEF; Raspberry Pi 5 + Hailo-10H", OI[2])
    cizgi([26, 26], [44.2, 41.0]); cizgi([74, 74], [44.2, 41.0]); cizgi([26, 74], [41.0, 41.0])
    ok(50, 41.0, 50, 38.3)
    kutu(30, 70, 33.5, H, "5. Test çıkarımı", "6 durum × 3 tohum × 7 test kümesi", OI[4])
    kutu(1, 25, 33.5, 13, "Test kümeleri", "temiz + gürültü, bulanıklık,\nkaranlık (2 şiddet)", "#BBBBBB", ust=0.28, asagi=0.14)
    kutu(75, 99, 33.5, 13, "Ön işleme", "yok / medyan + CLAHE /\nkapılı medyan", OI[4], ust=0.28, asagi=0.14)
    ok(25.6, 33.5, 29.4, 33.5); ok(74.4, 33.5, 70.6, 33.5)
    ok(50, 28.7, 50, 24.5)
    kutu(26, 74, 19.5, H, "6. Ortak değerlendirme (aynı Python kodu)", "kutu çözme, NMS; mAP, P / R / F1, rPC, süre", OI[5])
    ax.text(50, 7.5, "Durumlar: 1 INT8 temel, 2 medyan + CLAHE, 3 bozuk (karışık) kalibrasyon, 4 = 2 + 3,\n"
            "5 kapılı medyan, 6 = 3 + 5", ha="center", va="center", fontsize=7.5, style="italic")
    fig.savefig(FIG / "Sekil_03_yontem_akisi.png", bbox_inches="tight", pad_inches=0.05); plt.close(fig)


def copies():
    from common import imread
    names = ["scratches_141", "pitted_surface_171", "patches_128"]
    fig, axs = plt.subplots(len(names), 1, figsize=(7.4, 6.2))
    for ax, n in zip(axs, names):
        im = imread(R / "errors" / f"{n}_noise_l.png", 1)[:, :, ::-1]
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(n.rsplit("_", 1)[0].replace("_", " "), fontsize=8)
    for k, t in enumerate(["Gerçek etiket", "Temiz görüntü, tahmin", "Gürültü σ=0,08, tahmin", "Gürültü + kapılı medyan"]):
        axs[0].text((k + 0.5) / 4, 1.04, t, transform=axs[0].transAxes, ha="center", fontsize=8)
    fig.subplots_adjust(hspace=0.05, left=0.05, right=0.995, top=0.95, bottom=0.01)
    fig.savefig(FIG / "Sekil_14_hata_analizi_ornekleri.png"); plt.close(fig)
    for p in sorted((R / "errors").glob("*.png")):
        shutil.copy(p, FIG / f"Ek_hata_analizi_{p.stem}.png")


def versions():
    v = (ROOT / "results" / "versions.txt").read_text().splitlines() if (ROOT / "results/versions.txt").exists() else []
    rows = [("Python (PC)", "3.12.10"), ("PyTorch", "2.11.0+cu128"), ("Ultralytics", "8.4.249"), ("ONNX", "1.24.0"),
            ("ONNX Runtime (PC)", "1.26.0"), ("OpenCV (PC)", "5.1.0"), ("NumPy (PC)", "2.5.5"), ("pandas", "3.1.2"),
            ("Matplotlib", "3.11.2"), ("Hailo Dataflow Compiler", "5.1.0 (WSL2 Ubuntu 22.04, Python 3.10, CPU)"),
            ("HailoRT ve hailo_platform", "5.1.1 (Pi)"), ("Python (Pi)", "3.13.5"), ("ONNX Runtime (Pi)", "1.32.0"),
            ("OpenCV (Pi)", "4.10.0"), ("NumPy (Pi)", "2.2.4"), ("İşletim sistemi (Pi)", "Raspberry Pi OS, Debian 13 (trixie), çekirdek 6.18"),
            ("Donanım (PC)", "Intel Core i7-13650HX, NVIDIA RTX 4050 Laptop"), ("Donanım (kenar)", "Raspberry Pi 5 (8 GB) + AI HAT+ 2 (Hailo-10H)")]
    save_table("Tablo_12_yazilim_ve_donanim", pd.DataFrame(rows, columns=["Bileşen", "Sürüm / ayrıntı"]))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    stil_uygula(9)
    pc, hl = load()
    fig_split()
    fig_training()
    tables_map(pc, hl)
    fig_map_bars(pc, hl)
    fig_radars(pc, hl)
    fig_platform(pc, hl)
    fig_prf()
    fig_confusion()
    fig_timing(hl)
    fig_corruptions()
    fig_flow()
    copies()
    versions()
    with pd.ExcelWriter(TAB / "Tum_Tablolar.xlsx") as xw:
        for name, df in sorted(TABLES.items()):
            df.to_excel(xw, sheet_name=name.replace("Tablo_", "T")[:31], index=False)
    print("figures:", len(list(FIG.glob("*.png"))), "tables:", len(TABLES))


if __name__ == "__main__":
    main()
