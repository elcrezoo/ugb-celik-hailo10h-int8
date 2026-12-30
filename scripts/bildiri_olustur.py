"""İki sütunlu kısa bildiri (Word). Sayılar ana raporla aynı kaynaktan (results/) okunur.

Kullanım: python scripts/bildiri_olustur.py   ->  rapor/UGB_Bildiri.docx
PDF için:  powershell -File scripts/akademik/docx_pdf.ps1 -Docx rapor/UGB_Bildiri.docx
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402

sys.path.insert(0, str(Path(__file__).absolute().parent))
sys.path.insert(0, str(Path(__file__).absolute().parent / "akademik"))
import rapor_olustur as R  # noqa: E402
from mpl_akademik import DESEN, OI, SERI_STIL, REFERANS, kaydet, stil_uygula  # noqa: E402

ROOT = R.ROOT
OUT = ROOT / "rapor"
FIGB = ROOT / "_work" / "bildiri_sekiller"
YAZI = "Times New Roman"
t, T, pct, A, PRF, COND, FP = R.t, R.T, R.pct, R.A, R.PRF, R.COND, R.FP
hl, pc, hp = R.hl, R.pc, R.hp
SETS = R.SETS
SET_KISA = {"clean": "Temiz", "noise_l": "G 0,08", "noise_h": "G 0,18", "blur_l": "B 1", "blur_h": "B 3",
            "dark_l": "K 1,8", "dark_h": "K 2,5"}
DURUM = {1: "1 INT8 temel", 2: "2 Medyan + CLAHE", 3: "3 Bozuk kalibrasyon", 4: "4 Kalibrasyon + medyan/CLAHE",
         5: "5 Kapılı medyan", 6: "6 Kalibrasyon + kapılı medyan"}


# ---------------------------------------------------------------- belge yardımcıları
class Bildiri:
    def __init__(self, kaynaklar):
        self.d = Document()
        self.kaynaklar, self.sira = kaynaklar, []
        self.n = {"tablo": 0, "sekil": 0}
        st = self.d.styles["Normal"]
        st.font.name = YAZI; st.font.size = Pt(10); st.font.color.rgb = RGBColor(0, 0, 0)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), YAZI)
        pf = st.paragraph_format; pf.space_before = Pt(0); pf.space_after = Pt(3); pf.line_spacing = 1.0
        for ad, kalin, italik, once in (("Heading 1", True, False, 9), ("Heading 2", False, True, 6)):
            h = self.d.styles[ad]
            h.font.name = YAZI; h.font.size = Pt(10); h.font.bold = kalin; h.font.italic = italik
            h.font.color.rgb = RGBColor(0, 0, 0)
            rpr = h.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts"); rpr.append(rf)
            for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rf.set(qn(a), YAZI)
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if rf.get(qn(a)) is not None:
                    del rf.attrib[qn(a)]
            h.paragraph_format.space_before = Pt(once); h.paragraph_format.space_after = Pt(3)
            h.paragraph_format.keep_with_next = True
        s = self.d.sections[0]
        s.page_width, s.page_height = Cm(21.0), Cm(29.7)
        s.left_margin = s.right_margin = s.top_margin = Cm(1.8); s.bottom_margin = Cm(2.0)
        self._sayfa_no(s)

    # metin: **kalın**, __italik__
    def _yaz(self, par, metin, boyut=None, kalin=False, italik=False):
        for parca in re.split(r"(\*\*.+?\*\*|__.+?__)", metin):
            if not parca:
                continue
            k, i = kalin, italik
            if parca.startswith("**"):
                parca, k = parca[2:-2], True
            elif parca.startswith("__"):
                parca, i = parca[2:-2], True
            r = par.add_run(parca); r.bold = k; r.italic = i
            if boyut:
                r.font.size = Pt(boyut)
        return par

    def p(self, metin, girinti=True, hiza=AL.JUSTIFY, boyut=None, sonra=None, kalin=False, italik=False, once=None):
        par = self.d.add_paragraph()
        par.alignment = hiza
        if girinti:
            par.paragraph_format.first_line_indent = Cm(0.4)
        if sonra is not None:
            par.paragraph_format.space_after = Pt(sonra)
        if once is not None:
            par.paragraph_format.space_before = Pt(once)
        return self._yaz(par, metin, boyut, kalin, italik)

    def ortala(self, metin, boyut, kalin=False, italik=False, sonra=0):
        par = self.p(metin, girinti=False, hiza=AL.CENTER, boyut=boyut, sonra=sonra, kalin=kalin, italik=italik)
        par.paragraph_format.line_spacing = 1.15
        return par

    def yazarlar(self, bloklar):
        """ML bildirisindeki gibi yan yana yazar blokları: kalın ad, italik birim satırları ('*' ile), düz şehir/ORCID."""
        from docx.oxml import parse_xml
        from docx.oxml.ns import nsdecls
        tb = self.d.add_table(rows=1, cols=len(bloklar)); tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb._tbl.tblPr.append(parse_xml(f'<w:tblBorders {nsdecls("w")}>' + "".join(
            f'<w:{k} w:val="nil"/>' for k in ("top", "left", "bottom", "right", "insideH", "insideV")) + "</w:tblBorders>"))
        for hucre, blok in zip(tb.rows[0].cells, bloklar):
            hucre.width = Cm(17.4 / len(bloklar))
            for i, satir in enumerate(blok):
                par = hucre.paragraphs[0] if i == 0 else hucre.add_paragraph()
                par.alignment = AL.CENTER
                pf = par.paragraph_format; pf.space_after = Pt(0); pf.first_line_indent = Cm(0); pf.line_spacing = 1.0
                if i == 0:
                    self._yaz(par, satir, boyut=10, kalin=True); pf.space_after = Pt(2)
                elif satir.startswith("*"):
                    self._yaz(par, satir[1:], boyut=8.5, italik=True)
                else:
                    self._yaz(par, satir, boyut=8.5)
        self.d.add_paragraph().paragraph_format.space_after = Pt(4)

    def baslik(self, metin, duzey=1):
        return self.d.add_heading(metin, duzey)

    def madde(self, metin):
        par = self.d.add_paragraph(style="List Bullet")
        par.alignment = AL.JUSTIFY
        par.paragraph_format.space_after = Pt(2)
        return self._yaz(par, metin)

    def iki_sutun(self):
        # Buraya kadarki bölüm tek sütun; yeni bölüm (aynı sayfada) iki sütun
        cols = self.d.sections[0]._sectPr.xpath("./w:cols")
        if cols:
            cols[0].set(qn("w:space"), "720")
        s = self.d.add_section(WD_SECTION.CONTINUOUS)
        c = s._sectPr.xpath("./w:cols")
        c = c[0] if c else OxmlElement("w:cols")
        if c.getparent() is None:
            s._sectPr.append(c)
        c.set(qn("w:num"), "2"); c.set(qn("w:space"), "397")

    def _sayfa_no(self, s):
        par = s.footer.paragraphs[0]; par.alignment = AL.CENTER
        r = par.add_run()
        for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
            if tag:
                e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
            else:
                e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)
        r.font.size = Pt(10)

    # IEEE atıf, numara ilk atıf sırasına göre
    def c(self, *anahtarlar):
        out = []
        for k in anahtarlar:
            if k not in self.kaynaklar:
                raise KeyError(k)
            if k not in self.sira:
                self.sira.append(k)
            out.append(self.sira.index(k) + 1)
        out = sorted(set(out)); parca, i = [], 0
        while i < len(out):
            j = i
            while j + 1 < len(out) and out[j + 1] == out[j] + 1:
                j += 1
            parca.append(f"[{out[i]}]–[{out[j]}]" if j - i >= 2 else ", ".join(f"[{x}]" for x in out[i:j + 1]))
            i = j + 1
        return ", ".join(parca)

    def tablo(self, baslik, sutunlar, satirlar, genislik, not_=None, vurgu=(), boyut=7.5):
        self.n["tablo"] += 1
        cap = self.p(f"**Tablo {self.n['tablo']}.** {baslik}", girinti=False, hiza=AL.CENTER, boyut=8, sonra=3, once=4)
        cap.paragraph_format.keep_with_next = True
        tb = self.d.add_table(rows=1, cols=len(sutunlar)); tb.alignment = WD_TABLE_ALIGNMENT.CENTER
        tb.autofit = False
        for i, s in enumerate(sutunlar):
            tb.rows[0].cells[i].text = s
        for sat in satirlar:
            cells = tb.add_row().cells
            for i, v in enumerate(sat):
                cells[i].text = str(v)
        son = len(tb.rows) - 1
        for ri, row in enumerate(tb.rows):
            for ci, cell in enumerate(row.cells):
                cell.width = Cm(genislik[ci])
                tcpr = cell._tc.get_or_add_tcPr(); kb = OxmlElement("w:tcBorders")
                for kenar, w in (("top", 12 if ri == 0 else None), ("bottom", 8 if ri == 0 else (12 if ri == son else None))):
                    if w:
                        e = OxmlElement(f"w:{kenar}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), str(w))
                        e.set(qn("w:color"), "000000"); kb.append(e)
                tcpr.append(kb)
                mar = OxmlElement("w:tcMar")
                for kenar in ("left", "right"):
                    e = OxmlElement(f"w:{kenar}"); e.set(qn("w:w"), "40"); e.set(qn("w:type"), "dxa"); mar.append(e)
                tcpr.append(mar)
                for pp in cell.paragraphs:
                    f = pp.paragraph_format
                    f.space_after = Pt(0.5); f.space_before = Pt(0.5); f.line_spacing = 1.0
                    f.keep_with_next = ri < son
                    pp.alignment = AL.LEFT if ci == 0 else AL.CENTER
                    for rn in pp.runs:
                        rn.font.size = Pt(boyut); rn.bold = ri == 0 or (ri - 1) in vurgu
        if not_:
            self.p(not_, girinti=False, hiza=AL.LEFT, boyut=7, sonra=6, once=2)
        else:
            self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def sekil(self, dosya, aciklama, genislik=8.2):
        self.n["sekil"] += 1
        par = self.d.add_paragraph(); par.alignment = AL.CENTER
        par.paragraph_format.keep_with_next = True; par.paragraph_format.space_before = Pt(4)
        par.add_run().add_picture(str(dosya), width=Cm(genislik))
        self.p(f"**Şekil {self.n['sekil']}.** {aciklama}", girinti=False, hiza=AL.CENTER, boyut=8, sonra=6)

    def kaynakca(self):
        self.baslik("Kaynaklar", 1)
        for i, k in enumerate(self.sira, 1):
            par = self.d.add_paragraph(); par.alignment = AL.LEFT
            f = par.paragraph_format
            f.left_indent = Cm(0.75); f.first_line_indent = Cm(-0.75); f.space_after = Pt(1.5)
            f.tab_stops.add_tab_stop(Cm(0.75))
            self._yaz(par, f"[{i}]\t" + self.kaynaklar[k], boyut=8)


# ---------------------------------------------------------------- bildiriye özel şekiller
def sekiller():
    FIGB.mkdir(parents=True, exist_ok=True)
    stil_uygula(8)
    # (1) temel modele göre fark: her durumun mAP'i eksi durum 1'in mAP'i, tohum başına; çubuk ortalama, çizgi std
    def tohum(k, s):
        m, p = COND[k]
        d = hl[(hl.model == m) & (hl.preprocess == p) & (hl.corruption == s)]
        return d.set_index("seed")["map50_95"].sort_index()
    fig, ax = plt.subplots(figsize=(3.3, 2.15))
    x = np.arange(len(SETS)); w = 0.26
    for i, k in enumerate((2, 3, 5)):
        fark = np.array([(tohum(k, s) - tohum(1, s)).values for s in SETS])
        ax.bar(x + (i - 1) * w, fark.mean(1), w, yerr=fark.std(1, ddof=1), capsize=1.6,
               error_kw=dict(lw=0.6, capthick=0.6), label=DURUM[k], **DESEN[[0, 2, 1][i]])
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x, [SET_KISA[s] for s in SETS])
    ax.set_ylabel("Δ mAP@50-95 (durum 1'e göre)")
    ax.legend(fontsize=6.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, handlelength=1.4, columnspacing=0.8)
    f1 = kaydet(fig, FIGB / "b_map_kumeler.png", kategorik_x=[ax])

    # (2) tohum başına temiz mAP: temiz ve karışık kalibrasyon, iki platform
    fig, axs = plt.subplots(1, 2, figsize=(3.3, 2.0), sharey=True)
    for ax, df, ad in ((axs[0], pc, "(a) Bilgisayar (ORT INT8)"), (axs[1], hl, "(b) Hailo-10H")):
        p = df[(df.corruption == "clean") & (df.preprocess == "none")].pivot_table(index="seed", columns="model", values="map50_95")
        s = np.arange(len(p)); w = 0.38
        ax.bar(s - w / 2, p["int8_clean"], w, label="Temiz kalibrasyon", **DESEN[1])
        ax.bar(s + w / 2, p["int8_mixed"], w, label="Karışık kalibrasyon", **DESEN[0])
        ax.set_xticks(s, [f"Tohum {i}" for i in p.index], fontsize=6.5)
        for xx, (a_, b_) in enumerate(zip(p["int8_clean"], p["int8_mixed"])):
            for dx, v in ((-w / 2, a_), (w / 2, b_)):
                ax.text(xx + dx, v + 0.002, t(v), ha="center", va="bottom", fontsize=5, rotation=90)
        ax.set_ylim(0.30, 0.435); ax.set_title(ad, loc="left", fontsize=7.5)
    axs[0].set_ylabel("Temiz mAP@50-95")
    fig.legend(*axs[1].get_legend_handles_labels(), fontsize=6.3, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2)
    f2 = kaydet(fig, FIGB / "b_tohum_kalibrasyon.png", kategorik_x=list(axs))
    return f1, f2


# ---------------------------------------------------------------- metin
def main():
    OUT.mkdir(exist_ok=True)
    f_map, f_tohum = sekiller()
    b = Bildiri(R.KAYNAK)
    c = b.c

    fp_clean = A(pc, FP)
    h = {k: (A(hl, k), A(hl, k, "cor")) for k in COND}
    p_ = {k: (A(pc, k), A(pc, k, "cor")) for k in COND}
    gain5 = (h[5][1] / h[1][1] - 1) * 100
    nz = {k: A(hl, k, "noise_l") for k in COND}
    nzh = {k: A(hl, k, "noise_h") for k in COND}
    _c = hl[(hl.corruption == "clean") & (hl.preprocess == "none")].pivot_table(index="seed", columns="model", values="map50_95")
    hs_c, hs_m = _c["int8_clean"], _c["int8_mixed"]
    s_kotu = int((hs_c - hs_m).idxmax())
    _p = pc[(pc.corruption == "clean") & (pc.preprocess == "none")].pivot_table(index="seed", columns="model", values="map50_95")
    f1 = {k: (PRF(hp, k), PRF(hp, k, "cor")) for k in COND}
    f1nz = {k: PRF(hp, k, "noise_l") for k in COND}
    rnz = {k: PRF(hp, k, "noise_l", "recall") for k in COND}
    tm = pd.read_csv(R.TB / "Tablo_11_sure_olcumleri.csv")
    tms = [float(x.replace(",", ".")) for x in tm["Toplam (ms)"]]
    fps = [float(x.replace(",", ".")) for x in tm["FPS"]]
    kayip1 = (1 - h[1][1] / h[1][0]) * 100

    # ---- başlık bloğu (tek sütun)
    b.ortala("Kenar Yapay Zekâ Çipinde Çelik Yüzey Hata Tespitinin Bozulmalara Dayanıklılığı: Klasik Ön İşleme ve "
             "Bozuk Görüntülerle Kalibrasyonun Hailo-10H Üzerinde Karşılaştırılması", 17, kalin=True, sonra=6)
    b.ortala("Robustness of Steel Surface Defect Detection on an Edge AI Chip: Comparing Classical Preprocessing and "
             "Corruption-Aware Calibration on the Hailo-10H", 12, italik=True, sonra=10)
    b.yazarlar([
        ["Enes BOZKURT", "*Mekatronik Mühendisliği Anabilim Dalı", "*Lisansüstü Eğitim Enstitüsü", "*Karabük Üniversitesi",
         "Karabük, Türkiye", "ORCID: 0009-0008-8304-6157"],
        ["Dr. Öğr. Üyesi İdris KAHRAMAN", "*Bilgisayar Mühendisliği Bölümü", "*Bilgisayar ve Bilişim Bilimleri Fakültesi",
         "*Karabük Üniversitesi", "Karabük, Türkiye", "ORCID: 0000-0003-1121-0153"],
        ["Prof. Dr. Raif BAYIR", "*Mekatronik Mühendisliği Bölümü", "*Mühendislik ve Doğa Bilimleri Fakültesi",
         "*Karabük Üniversitesi", "Karabük, Türkiye", "ORCID: 0000-0003-3155-8771"],
    ])
    b.iki_sutun()

    # ---- öz / abstract
    b.p(f"**Özet:** Bu çalışmanın amacı, 8 bitlik tamsayıya (INT8) nicemlenmiş bir nesne tespit modelinin bir kenar "
        f"yapay zekâ çipinde, kamera görüntüsü bozulduğunda ne kadar başarılı kaldığını ölçmek ve kaybı azaltacak iki "
        f"yöntemi karşılaştırmaktır. NEU-DET çelik yüzey hata veri kümesinde üç tohumla eğitilen YOLO11n modeli INT8'e "
        f"nicemlenmiş ve Raspberry Pi 5'e takılı Hailo-10H işlemcisinde çalıştırılmıştır. Altı durum (önlemsiz model, her "
        f"görüntüye medyan filtre ve CLAHE, bozuk görüntülerle kalibrasyon, bunların birleşimi ve yalnız gürültü tahmini "
        f"eşiği aşınca uygulanan kapılı medyan) Gauss gürültüsü, bulanıklık ve karartma içeren yedi test kümesinde "
        f"ölçülmüştür. Önlemsiz modelin temiz mAP@50-95 değeri {T(h[1][0], 'dir')} (FP32: {t(fp_clean)}); bozuk "
        f"kümelerin ortalaması {T(h[1][1], 'e')} inmektedir. Bozuk görüntülerle kalibrasyon bozuk kümelerde kazanç "
        f"sağlamamış, Hailo-10H'de bir tohumda temiz doğruluğu {T(hs_c[s_kotu], 'den')} {T(hs_m[s_kotu], 'e')} "
        f"düşürmüştür; bu kayıp bilgisayardaki INT8 benzetiminde görülmemiştir. Sabit medyan + CLAHE temiz doğruluğu "
        f"{T(h[2][0], 'e')} indirmiştir. Kapılı medyan temiz doğruluğu korurken bozuk ortalamayı {pct(gain5)} artırmış "
        f"({t(h[5][1])}), σ = 0,08 gürültüde F1 değerini {T(f1nz[1], 'den')} {T(f1nz[5], 'e')} çıkarmıştır. Hailo-10H'de "
        f"görüntü başına süre {t(tms[2], 1)} ms'dir ({t(fps[2], 1)} FPS).", girinti=False)
    b.p("**Anahtar Kelimeler:** INT8 nicemleme, kenar yapay zekâ, Hailo-10H, YOLO11n, çelik yüzey hatası, gürültü "
        "dayanıklılığı, medyan filtre", girinti=False, sonra=6)
    b.p(f"**Abstract:** This study measures how well an INT8-quantized object detector on an edge AI chip holds up when "
        f"camera images are degraded, and compares two simple remedies. A YOLO11n model trained on the NEU-DET steel "
        f"surface defect dataset with three seeds was quantized to INT8 and run on a Hailo-10H accelerator attached to a "
        f"Raspberry Pi 5. Six settings (plain model, median filter plus CLAHE on every image, calibration with corrupted "
        f"images, their combination, and a noise-gated median filter applied only when the estimated noise level is high) "
        f"were measured on seven test sets with Gaussian noise, blur and darkening. The plain model reached a clean "
        f"mAP@50-95 of {h[1][0]:.3f} (FP32: {fp_clean:.3f}) and {h[1][1]:.3f} on average over corrupted sets. Calibration "
        f"with corrupted images gave no gain and, on the Hailo-10H, lowered clean accuracy from {hs_c[s_kotu]:.3f} to "
        f"{hs_m[s_kotu]:.3f} for one seed, a loss the PC simulation did not show. Fixed median + CLAHE lowered clean "
        f"accuracy to {h[2][0]:.3f}. The noise-gated median kept clean accuracy and raised the corrupted mean by "
        f"{gain5:.0f}% ({h[5][1]:.3f}); at σ = 0.08 noise, F1 rose from {f1nz[1]:.3f} to {f1nz[5]:.3f}. End-to-end "
        f"latency on the Hailo-10H was {tms[2]:.1f} ms per image ({fps[2]:.1f} FPS).", girinti=False)
    b.p("**Keywords:** INT8 quantization, edge AI, Hailo-10H, YOLO11n, steel surface defects, noise robustness, "
        "median filter", girinti=False, sonra=6)

    # ---- 1 Giriş
    b.baslik("1. Giriş", 1)
    b.p(f"Çelik sac üretiminde çatlak ağı, kalıntı, leke, oyuk yüzey, hadde tufalı ve çizik gibi yüzey hataları hat "
        f"üzerindeki kameralarla izlenir. NEU-DET {c('neu')} bu altı hata için kutu etiketleri sunan yaygın bir kıyas "
        f"kümesidir {c('lv')}. Tek aşamalı YOLO ailesi {c('yolo')} gerçek zamanlı çalışabildiği için bu alanda sık "
        f"kullanılmaktadır {c('zou')}.")
    b.p(f"Modelin hattın yanında, düşük maliyetli bir kenar cihazında çalışması için ağırlıkların ve ara çıkışların "
        f"32 bitlik ondalıklı sayılardan (FP32) 8 bitlik tamsayılara (INT8) indirgenmesi gerekir; bu işleme nicemleme denir "
        f"{c('jacob', 'krish', 'nagel')}. Nicemlenmiş modellerin doğal bozulmalara karşı daha kırılgan olabileceği "
        f"sınıflandırmada {c('robustmq')} ve nesne tespitinde, özellikle gürültü altında {c('karimov')} gösterilmiştir. "
        f"Bu bozulmalara karşı iki yol düşünülebilir: girdiyi klasik filtrelerle iyileştirmek ya da nicemleme "
        f"sırasında kalibrasyon kümesine bozuk görüntüler katmak.")
    b.p("Bu çalışmanın amacı, bu iki yolu aynı model, aynı veri ve aynı ölçüm koduyla gerçek bir kenar sinir ağı "
        "işlemcisi (NPU) üzerinde karşılaştırmaktır. Dört araştırma sorusu (AS) ele alınmıştır:")
    b.madde("**AS1.** INT8 YOLO11n'in doğruluğu gürültü, bulanıklık ve karanlık altında ne kadar düşmektedir?")
    b.madde("**AS2.** Bozuk görüntülerle kalibrasyon, bozuk girdilerde doğruluğu artırmakta mıdır?")
    b.madde("**AS3.** Medyan filtre ve CLAHE temiz görüntülere zarar vermeden kullanılabilir mi?")
    b.madde("**AS4.** Hailo-10H sonuçları bilgisayardaki INT8 benzetimiyle örtüşmekte midir ve görüntü başına süre "
            "nedir?")
    b.p(f"Bildiğimiz kadarıyla bu çalışma, endüstriyel bir tespit görevinde klasik ön işlemeyi ve bozuk görüntülerle "
        f"kalibrasyonu gerçek bir kenar NPU'su üzerinde aynı deney düzeninde karşılaştıran ilk çalışmalardan biridir. "
        f"Seçmeli ön işleme fikri daha önce Hailo-8L üzerinde sınıflandırmada {c('lee')} ve öğrenilen bir kapıyla "
        f"tespitte {c('na')} kullanılmıştır; bu çalışmada tek eşikli basit bir biçimi INT8 bir dedektöre uyarlanmıştır.")

    # ---- 2 İlgili çalışmalar
    b.baslik("2. İlgili Çalışmalar", 1)
    b.p(f"**Kenar cihazda çelik hata tespiti.** Wang ve arkadaşları NEU-DET'te eğittikleri YOLOv11 modelini nicemleyip "
        f"RK3568 NPU'suna taşımış {c('wang')}, Akhmedov ve arkadaşları YOLO11 modellerinin INT8 nicemlemeyle bir Jetson "
        f"cihazındaki doğruluk-hız dengesini incelemiştir {c('akhmedov')}. Bu çalışmalarda bozuk girdi testi yoktur.")
    b.p(f"**Bozulmalara dayanıklılık.** Hendrycks ve Dietterich gürültü, bulanıklık ve aydınlatma bozulmalarını içeren bir "
        f"kıyas düzeni önermiş {c('hendrycks')}, Michaelis ve arkadaşları bunu nesne tespitine taşıyarak rPC ölçütünü "
        f"tanımlamıştır {c('michaelis')}. Karimov ve arkadaşları YOLO modellerinde gürültünün en zararlı bozulma "
        f"olduğunu ve bozulmaya duyarlı kalibrasyonun tutarlı kazanç sağlamadığını COCO ve TensorRT üzerinde "
        f"göstermiştir {c('karimov')}. Choi ve arkadaşları nicemlenmiş bir gürültü giderici ağı dedektörün önüne "
        f"eklemiştir {c('choi')}; bu yol ikinci bir derin ağ gerektirir. Lee ve Sohn, Raspberry Pi 5 ve Hailo-8L "
        f"üzerinde Immerkær gürültü tahminini de içeren seçmeli klasik ön işlemeyi sınıflandırmada sınamıştır "
        f"{c('lee')}. Bondarenko ve arkadaşları cam kap kusur tespitini Hailo-8L üzerinde bulanıklık ve aydınlatma "
        f"değişimi altında test etmiştir {c('bondarenko')}.")
    b.p(f"**Kalibrasyon.** Zhang ve Shang, bozulma türlerine göre dengelenmiş bir kalibrasyon kümesinin YOLOv8n'de INT8 "
        f"kaybını azalttığını bildirmiştir; çalışma hakemli olmayan bir ön baskıdır {c('zhang')}.")
    b.p("**Araştırma boşluğu.** İncelenen çalışmalar ya genel veri kümeleri ve masaüstü hızlandırıcılarla sınırlıdır ya "
        "da kalibrasyonu ve klasik ön işlemeyi aynı protokolde karşılaştırmamaktadır. Bu çalışma iki yolu endüstriyel "
        "bir tespit görevinde, Hailo-10H üzerinde birlikte ele almaktadır.")

    # ---- 3 Yöntem
    b.baslik("3. Materyal ve Yöntem", 1)
    b.baslik("3.1. Veri Kümesi ve Bozulmalar", 2)
    b.p(f"NEU-DET {c('neu')} her sınıftan 300 olmak üzere 1800 gri düzey görüntü içerir. Görüntüler sınıf dengesi "
        f"korunarak 1260 eğitim, 270 doğrulama ve 270 test görüntüsüne ayrılmıştır. Ön işleme ayarları ve kapı eşiği "
        f"doğrulama kümesinde seçilmiş, test kümesi yalnız son ölçümde kullanılmıştır. Test görüntülerine üç bozulma iki "
        f"şiddette eklenmiştir {c('hendrycks')}: Gauss gürültüsü (σ = 0,08 ve 0,18), Gauss bulanıklığı (σ = 1 ve 3 "
        f"piksel) ve gama ile karartma (γ = 1,8 ve 2,5). Temiz kümeyle birlikte yedi test kümesi elde edilmiştir (Şekil 1).")
    b.sekil(R.F / "Sekil_02_bozulma_ornekleri.png", "Örnek test görüntüleri ve uygulanan altı bozulma.")
    b.baslik("3.2. Model, Nicemleme ve Hailo-10H", 2)
    b.p(f"YOLO11n {c('yolo11', 'ultra')} COCO ön eğitimli ağırlıklardan başlatılarak 150 epoch eğitilmiş, eğitim 0, 1 "
        f"ve 2 tohumlarıyla üç kez tekrarlanmıştır. Daha yeni YOLO26 {c('sapkota')} yerine YOLO11n seçilmiştir, çünkü "
        f"kullanılan derleyici sürümünün Hailo-10H model havuzunda YOLO11n hazır bulunmakta, YOLO26 ise ancak sonraki "
        f"bir sürümde eklenmektedir {c('hailomz')}. Model, Detect katmanının altı ham çıkışında kesilerek ONNX'e "
        f"aktarılmıştır; böylece kutu çözme, NMS ve ölçüt hesapları her iki platformda aynı Python koduyla yapılmıştır.")
    b.p(f"İki kalibrasyon kümesi kullanılmıştır: eğitim kümesinden 1024 temiz görüntü (temiz kalibrasyon) ve 512 temiz "
        f"ile 512 bozuk görüntü (karışık kalibrasyon). Bilgisayarda ONNX Runtime {c('ort')} statik INT8 nicemlemesi, kenar "
        f"cihaz için Hailo Dataflow Compiler 5.1.0 {c('hailo')} kullanılmış; her tohum ve kalibrasyon türü için ayrı bir "
        f"HEF dosyası derlenmiştir. HEF dosyaları Raspberry Pi 5'e takılı AI HAT+ 2 kartındaki Hailo-10H işlemcisinde "
        f"{c('rpi')} HailoRT 5.1.1 ile çalıştırılmıştır.")
    b.baslik("3.3. Ön İşleme Yöntemleri", 2)
    b.p(f"**Sabit ön işleme**, her görüntüye 3 × 3 medyan filtre {c('huang')} ve ardından CLAHE {c('pizer', 'zuiderveld')} "
        f"(kırpma sınırı 1,0, 8 × 8 karo) uygular. **Kapılı ön işleme**, görüntünün gürültü düzeyini Immerkær yöntemiyle "
        f"{c('immerkaer')} tek geçişte tahmin eder (σ̂); σ̂ > 0,06 ise 5 × 5 medyan filtre uygulanır, aksi halde görüntüye "
        f"dokunulmaz. Doğrulama kümesinde temiz görüntülerin %95'i 0,034'ün altında, σ = 0,08 gürültülü görüntülerin "
        f"%95'i 0,072'nin üzerinde kalmış; eşik bu iki dağılımın arasından seçilmiştir. Şekil 2'de iki yöntemin "
        f"etkisi görülmektedir: sabit ön işleme temiz görüntünün gri düzey dağılımını da değiştirirken kapılı ön "
        f"işleme temiz görüntüyü aynen bırakmaktadır.")
    b.sekil(R.F / "Sekil_04_on_isleme_ornegi.png", "Ön işleme örneği: üst satır temiz, alt satır σ = 0,08 gürültülü "
                                                     "görüntü. Kapılı medyan temiz görüntüde devreye girmez.")
    b.baslik("3.4. Deney Tasarımı ve Ölçütler", 2)
    b.p(f"Altı durum (Tablo 1) her tohumun modeliyle yedi test kümesinde ölçülmüştür; Hailo-10H üzerinde toplam 126 "
        f"ölçüm yapılmıştır. Ana ölçüt mAP@50-95'tir {c('coco')}. Ayrıca güven eşiği 0,25 ve IoU eşiği 0,5 çalışma "
        f"noktasında kesinlik, duyarlılık ve F1 hesaplanmıştır {c('voc', 'padilla')}. Sınıflandırmadaki doğruluk "
        f"(accuracy) tespitte tanımlı olmadığı için kullanılmamıştır; tespitte doğru biçimde boş bırakılan arka plan "
        f"bölgelerinin sayısı (TN) belirsizdir.")
    b.tablo("Karşılaştırılan durumlar", ["Durum", "Kalibrasyon", "Ön işleme"],
            [["1 INT8 temel", "Temiz", "Yok"], ["2 Medyan + CLAHE", "Temiz", "Sabit"],
             ["3 Bozuk kalibrasyon", "Karışık", "Yok"], ["4 Kalibrasyon + sabit", "Karışık", "Sabit"],
             ["5 Kapılı medyan", "Temiz", "Kapılı"], ["6 Kalibrasyon + kapılı", "Karışık", "Kapılı"]],
            [3.4, 2.2, 2.2], boyut=8)

    # ---- 4 Bulgular
    b.baslik("4. Bulgular", 1)
    b.baslik("4.1. Hailo-10H Üzerinde mAP", 2)
    b.p(f"Tablo 2 ve Şekil 3, Hailo-10H sonuçlarını FP32 referansla birlikte vermektedir. Nicemleme temiz doğruluğu "
        f"çok az etkilemiştir (FP32 {t(fp_clean)}, INT8 {t(h[1][0])}). Bozulmalarda kayıp büyüktür: önlemsiz modelin bozuk "
        f"ortalaması temiz değerin yaklaşık {pct(100 - kayip1)} kadarıdır. En zararlı bozulma gürültüdür; σ = 0,08'de "
        f"mAP {T(nz[1], 'e')}, σ = 0,18'de {T(nzh[1], 'e')} düşmektedir.")
    b.p(f"Bozuk kalibrasyon (durum 3) bozuk ortalamayı artırmamış, {T(h[1][1], "den")} {T(h[3][1], "e")} indirmiştir. Sabit medyan + CLAHE "
        f"(durum 2) gürültüde mAP'i {T(nz[1], 'den')} {T(nz[2], 'e')} çıkarmış, ancak temiz değeri {T(h[2][0], 'e')} "
        f"düşürmüştür. Kapılı medyan (durum 5) temiz, bulanık ve karanlık kümelerde durum 1 ile neredeyse aynı kalırken "
        f"gürültülü kümelerde mAP'i {t(nz[5])} ve {T(nzh[5], 'e')} yükseltmiş, bozuk ortalamayı {pct(gain5)} artırmıştır.")
    rows = [["FP32 (PC)"] + [t(A(pc, FP, s)) for s in SETS] + [t(A(pc, FP, "cor"))]]
    for k in COND:
        rows.append([str(k)] + [t(A(hl, k, s)) for s in SETS] + [t(h[k][1])])
    b.tablo("Hailo-10H üzerinde test mAP@50-95 (3 tohumun ortalaması)",
            ["Durum"] + [SET_KISA[s] for s in SETS] + ["Bozuk ort."], rows,
            [1.25, 0.82, 0.82, 0.82, 0.8, 0.8, 0.82, 0.82, 0.95], vurgu=(5,), boyut=7,
            not_="G: Gauss gürültüsü (σ), B: bulanıklık (σ, piksel), K: karartma (γ). Durum numaraları Tablo 1'deki "
                 "gibidir. FP32 bilgisayarda ölçülmüştür.")
    b.sekil(f_map, "Test kümelerine göre mAP@50-95. Gri çizgi bilgisayardaki FP32 referanstır; diğerleri "
                   "Hailo-10H üzerindeki durumlardır.")
    b.baslik("4.2. Bilgisayar ve Hailo-10H Karşılaştırması", 2)
    b.p(f"Temiz kalibrasyonlu modellerde Hailo-10H ile bilgisayardaki INT8 benzetimi arasındaki temiz mAP farkı "
        f"{t(h[1][0] - p_[1][0])} puandır. Karışık kalibrasyonda ise sonuç tohuma bağlıdır (Şekil 4): tohum {s_kotu} için "
        f"Hailo-10H'de temiz mAP {T(hs_c[s_kotu], 'den')} {T(hs_m[s_kotu], 'e')} düşmüş, bilgisayarda aynı tohumda "
        f"{t(_p['int8_clean'][s_kotu])} ve {t(_p['int8_mixed'][s_kotu])} ölçülmüştür. Diğer iki tohumda iki kalibrasyon "
        f"arasındaki fark 0,005 puanın altındadır. Derleyicinin raporladığı çıkış sinyal-gürültü oranı da bu tohumda "
        f"karışık kalibrasyonda belirgin biçimde düşüktür (yaklaşık 10–11 dB, temiz kalibrasyonda 17–18 dB).")
    b.sekil(f_tohum, "Tohum başına temiz mAP@50-95: temiz ve karışık kalibrasyon. Kayıp yalnız Hailo-10H'de ve "
                     "tek tohumda görülmektedir.")
    b.baslik("4.3. Kesinlik, Duyarlılık ve F1", 2)
    b.p(f"Bozulmalar altında kesinlik görece korunurken duyarlılık düşmektedir; model bozuk görüntülerde yanlış tahmin "
        f"üretmekten çok hataları kaçırmaktadır (Tablo 3). σ = 0,08 gürültüde durum 1'in duyarlılığı {T(rnz[1], 'dir')}; "
        f"kapılı medyan bunu {T(rnz[5], 'e')}, F1 değerini {T(f1nz[1], 'den')} {T(f1nz[5], 'e')} çıkarmaktadır. "
        f"Şekil 5'teki örneklerde gürültülü görüntüde kaçırılan çizik, kalıntı ve oyuk yüzey hataları kapılı medyandan "
        f"sonra yeniden bulunmaktadır.")
    b.tablo("Hailo-10H üzerinde F1 ve duyarlılık (güven ≥ 0,25, IoU ≥ 0,5)",
            ["Durum", "F1 temiz", "F1 bozuk ort.", "R, G 0,08", "F1, G 0,08"],
            [[DURUM[k], t(f1[k][0]), t(f1[k][1]), t(rnz[k]), t(f1nz[k])] for k in (1, 2, 3, 5)],
            [2.4, 1.15, 1.45, 1.5, 1.5], vurgu=(3,), not_="R: duyarlılık (recall).")
    b.sekil(R.F / "Sekil_14_hata_analizi_ornekleri.png", "Hata analizi örnekleri (σ = 0,08 gürültü). "
            "Sütunlar: gerçek etiket, temiz görüntüde, gürültülü görüntüde ve kapılı medyan sonrasında tahmin.")
    b.baslik("4.4. Süre Ölçümleri", 2)
    b.p(f"Pi 5 işlemcisinde INT8 model {t(tms[1], 1)} ms sürerken Hailo-10H ile uçtan uca süre {T(tms[2], 'e', 1)} "
        f"inmektedir (Tablo 4). Bu sürenin yaklaşık 28 ms'si NPU çağrısı, 11 ms'si Python'daki kutu çözme ve NMS adımıdır. "
        f"Kapılı medyanın ek yükü 1 ms'nin altındadır.")
    b.tablo("Raspberry Pi 5 üzerinde görüntü başına süre (medyan)", ["Yapılandırma", "Toplam (ms)", "FPS"],
            [["Pi 5 CPU, FP32", t(tms[0], 1), t(fps[0], 1)], ["Pi 5 CPU, INT8", t(tms[1], 1), t(fps[1], 1)],
             ["Pi 5 + Hailo-10H, INT8", t(tms[2], 1), t(fps[2], 1)],
             ["Hailo-10H + kapılı medyan", t(tms[3], 1), t(fps[3], 1)]], [4.0, 1.9, 1.9], boyut=8)

    # ---- 5 Tartışma
    b.baslik("5. Tartışma", 1)
    b.baslik("5.1. Bulguların Yorumlanması", 2)
    b.p(f"Kalibrasyonun bozuk kümelerde kazanç sağlamaması Karimov ve arkadaşlarının bulgusuyla {c('karimov')} uyumludur. "
        f"Kalibrasyon yalnızca aktivasyon ölçeklerini belirler; gürültünün bozduğu öznitelikleri düzeltemez. Hailo-10H'de "
        f"tek tohumda görülen kayıp, derleyicinin ölçekleri kalibrasyon kümesindeki uç değerlere göre seçmesiyle "
        f"açıklanabilir; bu neden ayrıca doğrulanmamıştır. Ruangsang ve Aramvith de en küçük-en büyük değer "
        f"kalibrasyonuyla nicemlenen bir INT8 dedektörün on tohumdan birinde çöktüğünü bildirmiştir {c('ruangsang')}. "
        f"Bilgisayardaki benzetim bu kaybı göstermediği için INT8 kararları hedef donanımda doğrulanmalıdır.")
    b.p("Sabit filtre, modelin eğitildiği görüntü dağılımını değiştirdiği için temiz görüntüde zarar vermektedir. "
        "Kapılı yöntemde ise CLAHE kullanılmamakta ve 5 × 5 medyan filtre yalnızca gürültü ölçüldüğünde devreye "
        "girmektedir; temiz görüntüye dokunulmadığı için bu zarar oluşmamaktadır. İki yöntem filtre boyutu ve CLAHE "
        "bakımından da farklı olduğundan aradaki fark yalnızca uygulanma zamanına bağlanamaz. Yine de çalışmanın "
        "sorusu \"filtre mi, kalibrasyon mu?\" yerine \"filtre ne zaman?\" biçimine dönüşmektedir.")
    b.baslik("5.2. Literatürle Karşılaştırma", 2)
    b.p(f"Zhang ve Shang dengelenmiş bir kalibrasyon kümesiyle küçük bir kazanç bildirmiştir {c('zhang')}; bu çalışmada "
        f"bozuk görüntüler rastgele seçilmiş, ayrı bir dengeleme adımı kullanılmamıştır. Choi ve arkadaşlarının ikinci "
        f"bir ağ kullanan yaklaşımına {c('choi')} karşın kapılı medyan tek bir eşikle ve 1 ms'nin altında ek yükle "
        f"çalışmaktadır. Lee ve Sohn'un sınıflandırmadaki seçmeli ön işleme bulgusu {c('lee')} burada nesne tespitine ve "
        f"INT8 bir NPU'ya taşınmıştır.")
    b.baslik("5.3. Sınırlılıklar", 2)
    b.p("Bozulmalar yapay olarak eklenmiştir ve gerçek kamera gürültüsü Gauss dağılımına tam uymayabilir. Kapı yalnız "
        "gürültüye yanıt verir; bulanıklık ve karanlık için kazanç yoktur. Kapı eşiği farklı bir kamerada yeniden "
        "ayarlanmalıdır. Hailo derlemesinde optimizasyon düzeyi 1 kullanılmış, daha yüksek düzeyler denenmemiştir. "
        "Deneyler yalnız YOLO11n ile yapılmış, YOLO26 gibi daha yeni mimarilerle tekrarlanmamıştır.")

    # ---- 6 Sonuç
    b.baslik("6. Sonuç ve Öneriler", 1)
    _a = lambda k, c: A(hl, k, c)
    _vs = __import__("json").loads((R.R / "val_sigma_hat.json").read_text())
    _gec = {k: (np.array(_vs[k]) > 0.06).mean() * 100 for k in _vs}
    b.p(f"Bu çalışmada 8 bitlik tamsayıya nicemlenmiş YOLO11n dedektörü Raspberry Pi 5 + Hailo-10H üzerinde altı "
        f"bozulma altında sınanmış, klasik ön işleme ile bozuk görüntülerle kalibrasyon aynı deney düzeninde "
        f"karşılaştırılmıştır. Nicemleme temiz doğruluğu az etkilemiştir (FP32 {t(fp_clean)}, INT8 {t(h[1][0])}). "
        f"Bozulmalar ise doğruluğu büyük ölçüde düşürmüştür ve en zararlısı gürültüdür (AS1): önlemsiz modelin "
        f"mAP@50-95 değeri σ = 0,08 gürültüde {T(t(_a(1, 'noise_l')), 'e')}, σ = 0,18 gürültüde {T(t(_a(1, 'noise_h')), 'e')} "
        f"inmiştir. Aynı modelde güçlü bulanıklıkta değer {t(_a(1, 'blur_h'))}, güçlü karartmada {t(_a(1, 'dark_h'))} "
        f"olarak ölçülmüştür.")
    b.p(f"Bozuk görüntülerle kalibrasyon bozuk kümelerde kazanç sağlamamıştır (AS2); bozuk ortalama "
        f"{T(t(h[1][1]), 'den')} {T(t(h[3][1]), 'e')} düşmüştür. Tohum 0'da karışık kalibrasyon Hailo-10H'de temiz "
        f"doğruluğu {T(t(hs_c[0]), 'den')} {T(t(hs_m[0]), 'e')} düşürmüş, bilgisayardaki INT8 benzetimi bu kaybı "
        f"göstermemiştir. Bu sonuç, nicemlenmiş bir modelin doğruluğunun yalnız benzetimle değil hedef donanımda da "
        f"ölçülmesi gerektiğini göstermektedir.")
    b.p(f"Her görüntüye uygulanan medyan filtre ve CLAHE, temiz doğruluğu {T(t(h[2][0]), 'e')} düşürmüştür. Kapılı "
        f"medyan ise temiz doğruluğu korumuş ({t(h[5][0])}) ve bozuk ortalamayı {T(t(h[1][1]), 'den')} "
        f"{T(t(h[5][1]), 'e')} çıkarmıştır; bu, {pct(gain5)} artıştır (AS3). σ = 0,08 gürültüde mAP@50-95 "
        f"{T(t(nz[1]), 'den')} {T(t(nz[5]), 'e')}, F1 {T(t(f1nz[1]), 'den')} {T(t(f1nz[5]), 'e')} yükselmiştir. "
        f"Kapının başarısı eşiğin bozulma türlerini ayırabilmesine dayanır: doğrulama kümesinde σ = 0,08 gürültülü "
        f"görüntülerin neredeyse tamamı (%{t(_gec['noise_l'], 1)}) eşiği aşarken bulanık ve karartılmış görüntülerin hiçbiri "
        f"aşmamıştır. Hailo-10H ile uçtan uca süre {t(tms[2], 1)} ms'dir ({t(fps[2], 1)} FPS) ve kapılı medyan bu "
        f"süreye 1 ms'den az ekler (AS4). Çalışma kısmen başarılıdır: gürültü kaynaklı kayıp ucuz bir yöntemle "
        f"azaltılmış, bulanıklık ve karartmada kazanç elde edilememiştir.")
    b.p("Uygulama için üç öneri çıkmaktadır. Model temiz görüntülerle nicemlenmeli ve kalibrasyon kümesine bozuk "
        "görüntü katmanın etkisi hedef donanımda birden fazla tohumla sınanmalıdır. Filtre her görüntüye değil, "
        "yalnız gürültü kestirimi eşiği aştığında uygulanmalı; eşik kullanılan kameranın gürültü düzeyine göre "
        "yeniden ayarlanmalıdır. Kalite denetiminde kaçırılan hata yanlış alarmdan daha maliyetli olduğundan "
        "bozulma altında duyarlılık, mAP ile birlikte izlenmelidir.")
    b.p("Gelecek çalışmalarda bulanıklık ve karartma için de kapılı yöntemler denenmelidir; örneğin Laplace varyansıyla "
        "ölçülen bulanıklıkta keskinleştirme, düşük ortalama parlaklıkta gama düzeltmesi uygulanabilir. Yöntem gerçek "
        "üretim hattı görüntüleri ve gerçek kamera gürültüsüyle sınanmalı, gürültü artırmalı eğitimle "
        "karşılaştırılmalıdır. Hailo derleyicisinin daha yüksek optimizasyon düzeyleri, YOLO26 gibi yeni "
        "mimariler ve son işlemenin NPU'ya ya da derlenmiş koda taşınması da incelenmesi gereken konulardır.")

    b.kaynakca()
    yol = OUT / "UGB_Bildiri.docx"
    b.d.save(yol)
    print(yol)


if __name__ == "__main__":
    main()
