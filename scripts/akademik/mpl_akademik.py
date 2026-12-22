"""Renkli akademik matplotlib stili (Okabe–Ito, renk körlüğüne uygun; gri baskı için çizgi tipi/işaretçi yedeği).

Kullanım:
    import sys; sys.path.insert(0, "<skill>/scripts")
    from mpl_akademik import stil_uygula, SERI_STIL, DESEN, ondalik_virgul, panel, kaydet
    stil_uygula()
    fig, ax = plt.subplots(figsize=(7.2, 3.0))         # tam sayfa genişlik ≈ 16–17 cm
    ax.plot(x, y, **SERI_STIL[0], label="Model A")
    ax.bar(x, h, **DESEN[1], label="Model B")
    panel(ax, "a", "PCA, 4 boyut")                      # "(a) PCA, 4 boyut", sol üst; grafiğin genel başlığı yok
    kaydet(fig, "figures/s01.png", tr=True)             # Türkçe belge: eksenlerde ondalık virgül

Kurallar: seriler renk + çizgi tipi + işaretçi ile ayrılır (renk tek başına yetmez); çubuklarda renk + tarama deseni;
ısı haritasında tek tonlu "Blues"/"Reds";
şekil içi yazı Times New Roman; suptitle kullanılmaz (açıklama Word'deki şekil başlığında).
"""
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# sırayla kullan; en önemli seri (ör. önerilen yöntem) 0 numara: düz siyah, dolu daire
OI = ["#D55E00", "#0072B2", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#000000"]   # Okabe–Ito, sabit sıra
SERI_STIL = [
    dict(color=OI[0], ls="-", marker="o", mfc=OI[0], mec=OI[0]),
    dict(color=OI[1], ls="--", marker="s", mfc=OI[1], mec=OI[1]),
    dict(color=OI[2], ls="-.", marker="^", mfc="white", mec=OI[2]),
    dict(color=OI[3], ls=":", marker="D", mfc="white", mec=OI[3]),
    dict(color=OI[4], ls=(0, (5, 1, 1, 1, 1, 1)), marker="v", mfc="white", mec=OI[4]),
    dict(color=OI[5], ls=(0, (1, 1)), marker="P", mfc=OI[5], mec=OI[5]),
]
REFERANS = dict(color="#9E9E9E", ls="-", lw=2.2)   # üst referans / taban çizgisi

DESEN = [
    dict(color=OI[0], hatch="", edgecolor="black", lw=0.5),
    dict(color=OI[1], hatch="", edgecolor="black", lw=0.5),
    dict(color=OI[2], hatch="////", edgecolor="black", lw=0.5),
    dict(color=OI[3], hatch="....", edgecolor="black", lw=0.5),
    dict(color=OI[4], hatch="xxxx", edgecolor="black", lw=0.5),
    dict(color="#D9D9D9", hatch="\\\\", edgecolor="black", lw=0.5),
]


def stil_uygula(boyut=10):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": boyut, "axes.titlesize": boyut, "axes.labelsize": boyut, "legend.fontsize": boyut - 1.5,
        "xtick.labelsize": boyut - 1, "ytick.labelsize": boyut - 1,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "black", "axes.linewidth": 0.8,
        "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
        "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
        "lines.linewidth": 1.4, "lines.markersize": 5.5, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.dpi": 300, "hatch.linewidth": 0.6, "image.cmap": "Blues",
    })


def panel(ax, harf, metin=""):
    ax.set_title(f"({harf}) {metin}".strip(), loc="left")


def ondalik_virgul(ax, x=True, y=True):
    """Sayısal eksenlerde ondalık virgül. Kategorik eksene uygulama (etiketleri siler)."""
    f = FuncFormatter(lambda v, _: (f"{v:g}" if abs(v) >= 1e-9 else "0").replace(".", ",").replace("-", "−"))
    if y and ax.get_yscale() == "linear":
        ax.yaxis.set_major_formatter(f)
    if x and ax.get_xscale() == "linear":
        ax.xaxis.set_major_formatter(f)


def kaydet(fig, yol, tr=True, kategorik_x=(), kategorik_y=()):
    """tr=True: sayısal eksenlere ondalık virgül. kategorik_x/y: virgül uygulanmayacak eksen nesneleri."""
    if tr:
        for ax in fig.axes:
            ondalik_virgul(ax, x=ax not in kategorik_x, y=ax not in kategorik_y)
    fig.savefig(yol); plt.close(fig)
    return yol
