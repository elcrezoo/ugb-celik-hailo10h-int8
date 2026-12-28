"""Akademik Word belgesi yardımcıları (python-docx).

Kullanım:
    import sys; sys.path.insert(0, "<skill>/scripts")
    from docx_akademik import Belge
    b = Belge(kaynaklar={"cortes": "C. Cortes and V. Vapnik, “Support-vector networks,” ..."})
    b.kapak_karabuk(baslik="...", ders="MAKİNE ÖĞRENMESİ", rapor_turu="DÖNEM PROJESİ ÖN DEĞERLENDİRME RAPORU",
                    yazar="Enes BOZKURT", no="2628133005", sorumlu="Doç. Dr. Yasin ORTAKCI", tarih="Aralık 2026")
    b.icindekiler_sayfasi()
    b.govde_baslat()                       # yeni bölüm, sayfa numaraları
    b.baslik("1. Giriş", 1)
    b.p(f"SVM {b.atif('cortes')} ...")     # -> [1]
    b.tablo("Başlık", satirlar, sutunlar, not_="Not: ...")
    b.sekil("figures/s01.png", "Açıklama.")
    b.kaynakca()
    b.kaydet("rapor.docx")

Biçim: Times New Roman, siyah, 12 pt, 1,5 aralık, iki yana yaslı; tablo başlığı üstte, şekil başlığı altta, ortalı;
üç çizgili tablo; IEEE atıf (her kaynak ayrı köşeli parantez, ilk atıf sırasına göre numara).
Sayı + ek: metne sayı yazarken scripts/sayi_ek.py içindeki sayi(x, "e"|"den"|"de"|"dir"|"in") kullanılır;
ek, sayının okunuşuna göre seçilir (0,146'ya, 0,405'ten).
Gereken paket: python-docx.
"""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

YAZI = "Times New Roman"
ORTA = WD_ALIGN_PARAGRAPH.CENTER
SOL = WD_ALIGN_PARAGRAPH.LEFT
IKI = WD_ALIGN_PARAGRAPH.JUSTIFY


def _font(stil, boyut, kalin=None, italik=None):
    stil.font.name = YAZI; stil.font.size = Pt(boyut); stil.font.color.rgb = RGBColor(0, 0, 0)
    rpr = stil.element.get_or_add_rPr(); rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts"); rpr.append(rf)
    for k in ["w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"]:
        rf.set(qn(k), YAZI)
    for k in ["w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"]:
        if rf.get(qn(k)) is not None:
            del rf.attrib[qn(k)]
    if kalin is not None:
        stil.font.bold = kalin
    if italik is not None:
        stil.font.italic = italik


def _alan(run, komut, yer_tutucu=""):
    for tag, txt in [("begin", None), (None, komut), ("separate", None), ("t", yer_tutucu), ("end", None)]:
        if tag in ("begin", "separate", "end"):
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); run._r.append(e)
        elif tag == "t":
            if txt:
                t = OxmlElement("w:t"); t.text = txt; run._r.append(t)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; run._r.append(e)


def _kenar(hucre, **taraflar):
    tcPr = hucre._tc.get_or_add_tcPr(); b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for taraf, kal in taraflar.items():
        e = OxmlElement(f"w:{taraf}"); e.set(qn("w:val"), "single" if kal else "nil")
        if kal:
            e.set(qn("w:sz"), str(kal)); e.set(qn("w:color"), "000000"); e.set(qn("w:space"), "0")
        b.append(e)



def tr_buyuk(s):
    """Türkçe büyük harf: i -> İ, ı -> I (str.upper() i harfini I yapar).
    Rakam ya da iç büyük harf içeren teknik adlar (Hailo-10H, YOLO11n, INT8) Latin kuralıyla
    büyütülür; böylece "HAİLO" gibi hatalar oluşmaz."""
    import re
    def kelime(w):
        if re.search(r"\d", w) or re.search(r"[A-Z].*[A-Z]", w[1:] if w else w):
            return w.upper()
        return w.replace("i", "İ").replace("ı", "I").upper()
    return " ".join(kelime(w) for w in s.split(" "))

class Belge:
    def __init__(self, kaynaklar=None, boyut=12, aralik=1.5, kenar_cm=2.5):
        self.d = Document(); self.kaynaklar = kaynaklar or {}; self.sira = []
        self.sayac = {"sekil": 0, "tablo": 0}
        st = self.d.styles["Normal"]; _font(st, boyut)
        pf = st.paragraph_format; pf.space_after = Pt(6); pf.space_before = Pt(0); pf.line_spacing = aralik
        for h, it in [("Heading 1", False), ("Heading 2", False), ("Heading 3", True)]:
            _font(self.d.styles[h], boyut, kalin=True, italik=it)
            hp = self.d.styles[h].paragraph_format
            hp.space_before = Pt(12); hp.space_after = Pt(6); hp.line_spacing = aralik; hp.keep_with_next = True
        _font(self.d.styles["List Bullet"], boyut)
        for ad in ["TOC 1", "TOC 2"]:
            try:
                s = self.d.styles[ad]
            except KeyError:
                s = self.d.styles.add_style(ad, WD_STYLE_TYPE.PARAGRAPH); s.base_style = self.d.styles["Normal"]
            _font(s, 11); s.paragraph_format.space_after = Pt(0); s.paragraph_format.line_spacing = 1.15
        for sec in self.d.sections:
            sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(kenar_cm)

    # ---------- metin ----------
    def p(self, metin, kalin=False, italik=False, hiza=None, boyut=None, aralik=None, sonra=None, girinti=True):
        """**kalın** ve __italik__ işaretlerini tanır."""
        par = self.d.add_paragraph()
        for i, parca in enumerate(metin.split("**")):
            for j, alt in enumerate(parca.split("__")):
                r = par.add_run(alt); r.bold = kalin or i % 2 == 1; r.italic = italik or j % 2 == 1
                if boyut:
                    r.font.size = Pt(boyut)
        par.alignment = IKI if hiza is None else hiza
        if hiza is None and girinti:
            par.paragraph_format.first_line_indent = Cm(1.0)
        if aralik:
            par.paragraph_format.line_spacing = aralik
        if sonra is not None:
            par.paragraph_format.space_after = Pt(sonra)
        return par

    def ortala(self, metin, boyut=12, kalin=False, sonra=0):
        return self.p(metin, kalin=kalin, hiza=ORTA, boyut=boyut, aralik=1.15, sonra=sonra)

    def bos(self, n=1):
        for _ in range(n):
            self.d.add_paragraph().paragraph_format.space_after = Pt(0)

    def baslik(self, metin, duzey=1, yeni_sayfa=False):
        h = self.d.add_heading(metin, duzey)
        if yeni_sayfa:
            h.paragraph_format.page_break_before = True
        return h

    def madde(self, metin):
        par = self.d.add_paragraph(style="List Bullet")
        for i, parca in enumerate(metin.split("**")):
            par.add_run(parca).bold = i % 2 == 1
        par.alignment = IKI
        return par

    # ---------- atıf ----------
    def atif(self, *anahtarlar):
        """IEEE: her kaynak ayrı köşeli parantez; numara ilk atıf sırasına göre."""
        out = []
        for k in anahtarlar:
            if k not in self.kaynaklar:
                raise KeyError(f"Kaynak tanımlı değil: {k}")
            if k not in self.sira:
                self.sira.append(k)
            out.append(self.sira.index(k) + 1)
        out = sorted(set(out))
        # ardışık üç ve fazlası aralık: [2]–[4]
        parcalar, i = [], 0
        while i < len(out):
            j = i
            while j + 1 < len(out) and out[j + 1] == out[j] + 1:
                j += 1
            if j - i >= 2:
                parcalar.append(f"[{out[i]}]–[{out[j]}]")
            else:
                parcalar.extend(f"[{x}]" for x in out[i:j + 1])
            i = j + 1
        return ", ".join(parcalar)

    def kaynakca(self, baslik="Kaynaklar"):
        self.baslik(baslik, 1)
        for i, k in enumerate(self.sira, 1):
            par = self.d.add_paragraph(); par.alignment = IKI
            pf = par.paragraph_format
            pf.left_indent = Cm(0.9); pf.first_line_indent = Cm(-0.9); pf.line_spacing = 1.15; pf.space_after = Pt(4)
            pf.tab_stops.add_tab_stop(Cm(0.9))
            for j, parca in enumerate(f"[{i}]\t{self.kaynaklar[k]}".split("__")):
                r = par.add_run(parca); r.font.size = Pt(10); r.italic = j % 2 == 1
        kullanilmayan = set(self.kaynaklar) - set(self.sira)
        if kullanilmayan:
            raise ValueError(f"Kaynakçada olup atıf yapılmayan kaynaklar: {sorted(kullanilmayan)}")

    # ---------- tablo ve şekil ----------
    def tablo(self, baslik, satirlar, sutunlar, vurgu=None, genislik=None, not_=None, sola=(0,)):
        """Üç çizgili tablo. Başlık üstte ve ortalı. vurgu: kalın yazılacak veri satırı indeksleri."""
        self.sayac["tablo"] += 1
        cap = self.p(f"**Tablo {self.sayac['tablo']}.** {baslik}", hiza=ORTA, boyut=10, aralik=1.15, sonra=4)
        cap.paragraph_format.keep_with_next = True; cap.paragraph_format.space_before = Pt(6)
        t = self.d.add_table(rows=1, cols=len(sutunlar)); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, c in enumerate(sutunlar):
            t.rows[0].cells[i].text = str(c)
        for s in satirlar:
            cells = t.add_row().cells
            for i, v in enumerate(s):
                cells[i].text = str(v)
        son = len(t.rows) - 1
        for ri, row in enumerate(t.rows):
            for ci, c in enumerate(row.cells):
                _kenar(c, top=12 if ri == 0 else None, bottom=8 if ri == 0 else (12 if ri == son else None), left=None, right=None)
                for pp in c.paragraphs:
                    f = pp.paragraph_format
                    f.space_after = Pt(1); f.space_before = Pt(1); f.line_spacing = 1.0; f.first_line_indent = Cm(0)
                    # Uzun tablolar sayfalar arasında bölünebilir (başlık satırı tekrarlanır);
                    # kısa tablolar tek parça tutulur.
                    f.keep_with_next = ri < son if son <= 15 else ri < 3
                    pp.alignment = SOL if ci in sola else ORTA
                    for rn in pp.runs:
                        rn.font.size = Pt(10); rn.font.name = YAZI
                        rn.bold = ri == 0 or bool(vurgu and (ri - 1) in vurgu)
        if son > 15:
            from docx.oxml import OxmlElement
            from docx.oxml.ns import qn
            for ri, row in enumerate(t.rows):
                trpr = row._tr.get_or_add_trPr()
                cs = OxmlElement("w:cantSplit"); trpr.append(cs)
                if ri == 0:
                    th = OxmlElement("w:tblHeader"); trpr.append(th)
        if genislik:
            for row in t.rows:
                for c, w in zip(row.cells, genislik):
                    c.width = Cm(w)
        if not_:
            self.p(not_, hiza=SOL, boyut=9, aralik=1.0, sonra=10).paragraph_format.space_before = Pt(3)
        else:
            self.d.add_paragraph().paragraph_format.space_after = Pt(4)
        return self.sayac["tablo"]

    def sekil(self, dosya, aciklama, genislik_cm=16.0):
        """Şekil ve altında ortalı başlık."""
        self.sayac["sekil"] += 1
        self.d.add_picture(str(dosya), width=Cm(genislik_cm))
        pr = self.d.paragraphs[-1]; pr.alignment = ORTA
        pr.paragraph_format.keep_with_next = True; pr.paragraph_format.space_before = Pt(6); pr.paragraph_format.line_spacing = 1.0
        self.p(f"**Şekil {self.sayac['sekil']}.** {aciklama}", hiza=ORTA, boyut=10, aralik=1.15, sonra=12)
        return self.sayac["sekil"]

    # ---------- sayfa düzeni ----------
    def kapak_karabuk(self, baslik, ders, rapor_turu, yazar, no, sorumlu, tarih,
                      enstitu="LİSANSÜSTÜ EĞİTİM ENSTİTÜSÜ", abd="MEKATRONİK MÜHENDİSLİĞİ ANABİLİM DALI"):
        """Tek sayfalık kurumsal kapak. tarih yalnız 'Ay Yıl' olmalı (ör. 'Aralık 2026')."""
        for s in ["T.C.", "KARABÜK ÜNİVERSİTESİ", enstitu, abd]:
            self.ortala(s, 12, True)
        self.bos(4); self.ortala(tr_buyuk(baslik), 14, True, sonra=18); self.bos(1)
        self.ortala(f"{tr_buyuk(ders)} DERSİ", 12, True); self.ortala(tr_buyuk(rapor_turu), 12, True)
        self.bos(4)
        self.ortala("Hazırlayan", 12, True); self.ortala(yazar); self.ortala(f"Öğrenci No: {no}", sonra=12)
        self.ortala("Ders Sorumlusu", 12, True); self.ortala(sorumlu)
        self.bos(3); self.ortala("KARABÜK", 12, True); self.ortala(tarih, 12, True)

    def icindekiler_sayfasi(self, baslik="İÇİNDEKİLER"):
        self.d.add_section(WD_SECTION.NEW_PAGE)
        self.ortala(baslik, 12, True, sonra=12)
        _alan(self.d.add_paragraph().add_run(), 'TOC \\o "1-2" \\h \\z \\u',
              "İçindekiler: Word'de alana sağ tıklayıp \"Alanı Güncelleştir\" seçin.")

    def govde_baslat(self):
        """Yeni sayfada başlayan, alt ortada sayfa numaralı bölüm."""
        sec = self.d.add_section(WD_SECTION.NEW_PAGE); sec.footer.is_linked_to_previous = False
        par = sec.footer.paragraphs[0]; par.alignment = ORTA
        r = par.add_run(); r.font.name = YAZI; r.font.size = Pt(10); _alan(r, "PAGE")
        return sec

    def kaydet(self, yol):
        self.d.save(str(yol))
        return yol
