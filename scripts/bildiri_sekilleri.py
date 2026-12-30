"""Bildiriye özel şekiller (sütun genişliği 8,2 cm, sayfa genişliği 17,4 cm için çizilir; küçültülünce yazılar okunur kalır).

Çıktılar _work/bildiri_sekiller/ altına:
  b_bozulma_ornekleri.png  test kümelerinden örnekler (sütun)
  b_akis.png               kapılı ön işleme ve Hailo-10H çıkarım hattı (sütun)
  b_sigma_esik.png         doğrulama kümesinde σ̂ dağılımları ve τ eşiği (sütun)
  b_on_isleme.png          ön işleme örneği ve gri düzey histogramı (sütun)
  b_hata_ornekleri.png     hata analizi örnekleri, kalın kutular (sütun)
  b_karisiklik.png         karışıklık matrisleri (sayfa genişliği)
Kullanım: python scripts/bildiri_sekilleri.py
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KOK = Path(__file__).absolute().parents[1]
sys.path.insert(0, str(KOK / "scripts"))
sys.path.insert(0, str(KOK / "scripts" / "akademik"))
from common import CLASSES, imread, noise_sigma, preprocess  # noqa: E402
from mpl_akademik import OI, kaydet, stil_uygula  # noqa: E402

R = KOK / "results"
CIK = KOK / "_work" / "bildiri_sekiller"
SUTUN_IN = 3.25
SETS = ["clean", "noise_l", "noise_h", "blur_l", "blur_h", "dark_l", "dark_h"]
KISA = {"clean": "Temiz", "noise_l": "G 0,08", "noise_h": "G 0,18", "blur_l": "B 1", "blur_h": "B 3",
        "dark_l": "K 1,8", "dark_h": "K 2,5"}
SINIF_TR = {"crazing": "çatlak ağı", "inclusion": "kalıntı", "patches": "leke", "pitted_surface": "oyuk yüzey",
            "rolled-in_scale": "hadde tufalı", "scratches": "çizik"}


def tr(x, n=3):
    return f"{x:.{n}f}".replace(".", ",")


def bozulma_ornekleri():
    adlar = ["crazing_119", "pitted_surface_171", "scratches_141"]
    fig, axs = plt.subplots(len(adlar), 7, figsize=(SUTUN_IN, 1.62))
    for i, n in enumerate(adlar):
        for j, c in enumerate(SETS):
            ax = axs[i, j]
            ax.imshow(imread(KOK / f"data/corrupted/{c}/images/{n}.png"), cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(KISA[c], fontsize=6.5, pad=2)
        axs[i, 0].set_ylabel(SINIF_TR[n.rsplit("_", 1)[0]].replace(" ", "\n"), fontsize=6.5, labelpad=2)
    fig.subplots_adjust(wspace=0.04, hspace=0.05, left=0.085, right=0.998, top=0.9, bottom=0.005)
    fig.savefig(CIK / "b_bozulma_ornekleri.png"); plt.close(fig)


def akis():
    """Çıkarım hattı: σ̂ kestirimi -> kapı -> (5×5 medyan) -> Hailo-10H -> çözme + NMS. Süreler Pi ölçümlerinden."""
    from matplotlib.patches import FancyBboxPatch
    hl = pd.read_csv(R / "hailo_test.csv")
    g = hl[hl.preprocess == "gated"][["ms_pre", "ms_infer", "ms_post"]].median()
    gt = json.loads((R / "preprocess_gated.json").read_text())
    fig, ax = plt.subplots(figsize=(SUTUN_IN, 3.05))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    ok_ = dict(arrowstyle="-|>", lw=0.9, color="black", shrinkA=0, shrinkB=0)

    def kutu(x0, x1, y0, y1, ust, alt, renk, karar=False):
        if karar:
            xc, yc = (x0 + x1) / 2, (y0 + y1) / 2
            ax.add_patch(plt.Polygon([(xc, y1), (x1, yc), (xc, y0), (x0, yc)], fc=renk, ec="black", lw=0.8, alpha=0.3))
        else:
            ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.6,rounding_size=1.5",
                                        fc=renk, ec="black", lw=0.8, alpha=0.3))
        if alt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + (y1 - y0) * 0.17, ust, ha="center", va="center", fontsize=7.2,
                    weight="bold")
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 - (y1 - y0) * 0.2, alt, ha="center", va="center", fontsize=6.4)
        else:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2, ust, ha="center", va="center", fontsize=7.2, weight="bold")

    def ok(x0, y0, x1, y1, yazi=None, dx=0, dy=0):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=ok_)
        if yazi:
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, yazi, fontsize=6.6, ha="center", va="center", style="italic")

    kutu(22, 78, 89, 99, "Gri düzey görüntü I", "200 × 200 piksel, kameradan", "#BBBBBB")
    ok(50, 89, 50, 83.5)
    kutu(22, 78, 73, 83.5, "Gürültü kestirimi", "Immerkær: σ̂ = Eşitlik (10)", OI[1])
    ok(50, 73, 50, 68.5)
    kutu(34, 66, 52, 68.5, f"σ̂ > {tr(gt['noise_thr'], 2)} ?", None, OI[3], karar=True)
    ok(66, 60.25, 84, 60.25); ok(84, 60.25, 84, 52.5, "evet", dx=5, dy=5.5)
    kutu(72, 96, 43.5, 52.5, f"{gt['median_k']} × {gt['median_k']} medyan", None, OI[0])
    ax.plot([34, 16, 16], [60.25, 60.25, 40], color="black", lw=0.9)
    ax.text(25, 63.3, "hayır", fontsize=6.6, ha="center", style="italic")
    ax.text(16, 46, "I olduğu\ngibi", fontsize=6.2, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.6))
    ax.plot([84, 84], [43.5, 40], color="black", lw=0.9)
    ax.plot([16, 84], [40, 40], color="black", lw=0.9)
    ok(50, 40, 50, 36.5)
    kutu(18, 82, 25, 36.5, "Hailo-10H (INT8 HEF)", "YOLO11n, Detect öncesi 6 ham çıkış", OI[2])
    ok(50, 25, 50, 20.5)
    kutu(18, 82, 9, 20.5, "Kutu çözme + NMS (Python, Pi 5)", "güven ≥ 0,25, IoU 0,7 → tespitler", OI[4])
    ax.text(50, 2.2, f"Medyan süreler (Pi 5): ön işleme {tr(g.ms_pre, 1)} ms, NPU {tr(g.ms_infer, 1)} ms, "
            f"son işleme {tr(g.ms_post, 1)} ms", fontsize=5.9, ha="center", va="center")
    fig.subplots_adjust(left=0.03, right=0.97, top=0.995, bottom=0.005)
    fig.savefig(CIK / "b_akis.png"); plt.close(fig)


def sigma_dagilim():
    """Doğrulama kümesinde σ̂: temiz, bulanık/karanlık ve iki gürültü düzeyi; τ kesikli çizgiyle."""
    yol = R / "val_sigma_hat.json"
    if not yol.exists():
        tum = {}
        for s in SETS:
            ims = sorted((KOK / "data/corrupted_val" / s / "images").iterdir())
            tum[s] = [noise_sigma(cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)) for f in ims]
        yol.write_text(json.dumps(tum))
    v = {k: np.array(x) for k, x in json.loads(yol.read_text()).items()}
    thr = json.loads((R / "preprocess_gated.json").read_text())["noise_thr"]
    gruplar = [("Temiz", v["clean"], "#7F7F7F", ""),
               ("Bulanıklık ve karartma (4 küme)", np.concatenate([v[k] for k in ("blur_l", "blur_h", "dark_l", "dark_h")]),
                OI[1], "////"),
               ("Gürültü σ = 0,08", v["noise_l"], OI[0], ""),
               ("Gürültü σ = 0,18", v["noise_h"], OI[3], "....")]
    fig, ax = plt.subplots(figsize=(SUTUN_IN, 1.95))
    bins = np.arange(0, 0.19, 0.004)
    for ad, x, renk, desen in gruplar:
        ax.hist(x, bins=bins, weights=np.full(len(x), 100 / len(x)), color=renk, alpha=0.75, hatch=desen,
                edgecolor="black", lw=0.3, label=ad)
    ax.axvline(thr, color="black", ls="--", lw=1.0)
    ax.text(thr + 0.002, 63, f"τ = {tr(thr, 2)}", fontsize=7, va="top")
    ax.set_xlabel("Kestirilen gürültü σ̂"); ax.set_ylabel("Görüntü oranı (%)")
    ax.set_xlim(0, 0.19); ax.set_ylim(0, 65)
    ax.legend(fontsize=6.2, loc="upper right", frameon=False)
    fig.tight_layout(pad=0.2)
    kaydet(fig, CIK / "b_sigma_esik.png")


def on_isleme():
    fx = json.loads((R / "preprocess_fixed.json").read_text())
    gt = json.loads((R / "preprocess_gated.json").read_text())
    fig, axs = plt.subplots(2, 4, figsize=(SUTUN_IN, 2.0), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.25]))
    for i, c in enumerate(("clean", "noise_l")):
        g = imread(KOK / f"data/corrupted/{c}/images/scratches_141.png")
        ims = [g, preprocess(g, **fx), preprocess(g, **gt)]
        for j, (im, bas) in enumerate(zip(ims, ["Girdi", "Medyan 3×3\n+ CLAHE", "Kapılı\nmedyan 5×5"])):
            axs[i, j].imshow(im, cmap="gray", vmin=0, vmax=255)
            axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            for sp in axs[i, j].spines.values():
                sp.set_visible(False)
            if i == 0:
                axs[i, j].set_title(bas, fontsize=6.6, pad=2)
        axs[i, 0].set_ylabel(f"{'Temiz' if c == 'clean' else 'G 0,08'}\nσ̂ = {tr(noise_sigma(g), 3)}", fontsize=6.6,
                             labelpad=2)
        h = axs[i, 3]
        h.hist(g.ravel(), bins=48, range=(0, 255), color=OI[1], alpha=0.65, label="girdi")
        h.hist(ims[1].ravel(), bins=48, range=(0, 255), color=OI[0], alpha=0.55, label="medyan + CLAHE")
        h.grid(False); h.set_yticks([]); h.set_xlim(0, 255); h.set_xticks([0, 128, 255])
        h.tick_params(axis="x", labelsize=6, pad=1)
        if i == 0:
            h.set_title("Gri düzey\nhistogramı", fontsize=6.6, pad=2)
            h.set_xticklabels([])
    axs[1, 3].legend(fontsize=5.4, loc="upper left", frameon=False, handlelength=1.0, borderaxespad=0.1)
    fig.subplots_adjust(wspace=0.08, hspace=0.08, left=0.075, right=0.995, top=0.86, bottom=0.07)
    fig.savefig(CIK / "b_on_isleme.png"); plt.close(fig)


def hata_ornekleri():
    """Hata analizi (tohum 0, temiz kalibrasyonlu INT8, Hailo-10H çıktıları): kalın kutular, renk anahtarı başlıkta."""
    import pickle
    from evalcore import read_labels, CONF_OP
    hd = pickle.load(open(R / "hailo_test_s0.dets.pkl", "rb"))

    def hailo(on, kume, n):
        d = np.asarray(hd[(0, "int8_clean", on, kume)][n])
        return d[d[:, 4] >= CONF_OP] if len(d) else d
    renk = [(0, 170, 0), (230, 120, 0), (220, 30, 30), (200, 0, 200)]   # RGB: etiket, temiz, gürültülü, kapılı

    def ciz(g, kutular, rgb, etiket=False):
        im = cv2.cvtColor(cv2.resize(g, (400, 400), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)
        for b in kutular:
            x1, y1, x2, y2 = (np.array(b[1:5] if etiket else b[:4]) * 2).astype(int)
            cv2.rectangle(im, (x1, y1), (x2, y2), (255, 255, 255), 9)
            cv2.rectangle(im, (x1, y1), (x2, y2), rgb, 5)
        return im

    adlar = ["scratches_141", "pitted_surface_171", "patches_128"]
    fig, axs = plt.subplots(len(adlar), 4, figsize=(SUTUN_IN, 2.72))
    for i, n in enumerate(adlar):
        g = imread(KOK / f"data/corrupted/noise_l/images/{n}.png")
        temiz = imread(KOK / f"data/corrupted/clean/images/{n}.png")
        gt = read_labels(KOK / f"data/corrupted/noise_l/labels/{n}.txt", 200, 200)
        paneller = [ciz(temiz, gt, renk[0], True), ciz(temiz, hailo("none", "clean", n), renk[1]),
                    ciz(g, hailo("none", "noise_l", n), renk[2]), ciz(g, hailo("gated", "noise_l", n), renk[3])]
        for j, im in enumerate(paneller):
            axs[i, j].imshow(im); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            for sp in axs[i, j].spines.values():
                sp.set_visible(False)
        axs[i, 0].set_ylabel(SINIF_TR[n.rsplit("_", 1)[0]].replace(" ", "\n"), fontsize=6.6, labelpad=2)
    for j, bas in enumerate(["Gerçek etiket", "Temiz, tahmin", "G 0,08, tahmin", "G 0,08 + kapılı"]):
        axs[0, j].set_title(bas, fontsize=6.6, pad=2, color=np.array(renk[j]) / 255 * 0.8)
    fig.subplots_adjust(wspace=0.04, hspace=0.04, left=0.075, right=0.998, top=0.93, bottom=0.005)
    fig.savefig(CIK / "b_hata_ornekleri.png"); plt.close(fig)


def karisiklik():
    z = np.load(R / "hailo_confusion.npz")
    anahtar = list(z.keys())

    def toplam(m, p, c):
        return sum(z[k] for k in anahtar if k.split("|")[1:] == [m, p, c])
    paneller = [("int8_clean", "none", "clean", "(a) INT8 temel, temiz"),
                ("int8_clean", "none", "noise_l", "(b) INT8 temel, gürültü σ = 0,08"),
                ("int8_clean", "gated", "noise_l", "(c) Kapılı medyan, gürültü σ = 0,08")]
    et = [SINIF_TR[c] for c in CLASSES] + ["arka plan"]
    fig, axs = plt.subplots(1, 3, figsize=(6.85, 2.75))
    for k, (ax, (m, p, c, bas)) in enumerate(zip(axs, paneller)):
        mat = toplam(m, p, c).astype(float)
        sut = mat.sum(0, keepdims=True)
        yuz = np.divide(mat, sut, out=np.zeros_like(mat), where=sut > 0) * 100
        yuz[:, -1] = 0
        ax.imshow(yuz, cmap="Blues", vmin=0, vmax=100)
        for i in range(7):
            for j in range(6):
                if yuz[i, j] >= 0.5:
                    ax.text(j, i, f"{yuz[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if yuz[i, j] > 55 else "black")
            if mat[i, 6] > 0 and i < 6:
                ax.text(6, i, f"{mat[i, 6] / 3:.0f}", ha="center", va="center", fontsize=7, color="#444444",
                        style="italic")
        ax.axvline(5.5, color="#888888", lw=0.6); ax.axhline(5.5, color="#888888", lw=0.6)
        ax.set_xticks(range(7), et, rotation=55, ha="right", rotation_mode="anchor", fontsize=6.8)
        ax.set_yticks(range(7), et if k == 0 else [], fontsize=6.8)
        ax.grid(False); ax.set_xlabel("Gerçek sınıf", fontsize=7.5, labelpad=1)
        ax.set_title(bas, fontsize=7.5, loc="left", pad=3)
    axs[0].set_ylabel("Tahmin", fontsize=7.5)
    fig.subplots_adjust(wspace=0.06, left=0.095, right=0.995, top=0.92, bottom=0.27)
    fig.savefig(CIK / "b_karisiklik.png"); plt.close(fig)


def main():
    CIK.mkdir(parents=True, exist_ok=True)
    stil_uygula(7.5)
    for f in (bozulma_ornekleri, akis, sigma_dagilim, on_isleme, hata_ornekleri, karisiklik):
        f(); print(f.__name__)


if __name__ == "__main__":
    main()
