"""Genişletilmiş bildiriyi birleştirir.

Girdi:  rapor/UGB_Bildiri.docx                      (scripts/bildiri_olustur.py çıktısı: başlık, öz, giriş, tartışma, sonuç)
        bildiri_kaynak/Bildiri_Genisletilmis_Bolumler.docx (ilgili çalışmalar, kuramsal yöntem, deneysel çalışma,
                                                     bulgular ve 49 maddelik kaynakça)
Çıktı:  rapor/UGB_Bildiri_Genisletilmis.docx

Düzen: başlık + öz + 1. Giriş (oluşturulan bildiriden) -> 2.-5. bölümler (genişletilmiş dosyadan)
-> 6. Tartışma ve 7. Sonuç (oluşturulan bildiriden; kaynak numaraları yeni listeye göre) -> Kaynaklar (genişletilmiş).
Genişletilmiş dosyadaki düşük çözünürlüklü görseller özgün şekil dosyalarıyla değiştirilir.
"""
import copy
import re
from pathlib import Path

import docx
from docx.oxml.ns import qn

ROOT = Path(__file__).absolute().parents[1]
FIG = ROOT / "sekiller_ve_tablolar" / "sekiller"
FIGB = ROOT / "_work" / "bildiri_sekiller"
TABAN = ROOT / "rapor" / "UGB_Bildiri.docx"
EK = ROOT / "bildiri_kaynak" / "Bildiri_Genisletilmis_Bolumler.docx"
CIKTI = ROOT / "rapor" / "UGB_Bildiri_Genisletilmis.docx"

# genişletilmiş dosyadaki görseller sırayla: Şekil 1-6
GORSEL = [FIG / "Sekil_02_bozulma_ornekleri.png", FIG / "Sekil_04_on_isleme_ornegi.png", FIGB / "b_map_kumeler.png",
          FIG / "Sekil_14_hata_analizi_ornekleri.png", FIG / "Sekil_11_Hailo10H_karisiklik_matrisleri.png",
          FIGB / "b_tohum_kalibrasyon.png"]
ATIF = {"9": "9", "10": "10", "16": "31", "18": "25", "33": "49"}   # tartışmadaki eski -> yeni numaralar
BASLIK = [("5. Tartışma", "6. Tartışma"), ("5.1. ", "6.1. "), ("5.2. ", "6.2. "), ("5.3. ", "6.3. "),
          ("6. Sonuç", "7. Sonuç")]


def metin(el):
    return "".join(t.text or "" for t in el.iter(qn("w:t")))


def ilk(govde, onek, bas=0):
    for i, el in enumerate(govde):
        if i >= bas and el.tag == qn("w:p") and metin(el).startswith(onek):
            return i
    raise ValueError(onek)


def main():
    t = docx.Document(TABAN)
    e = docx.Document(EK)
    tg = list(t.element.body.iterchildren())
    eg = list(e.element.body.iterchildren())
    son_sect = tg[-1]                                    # gövdenin son sectPr'ı (iki sütun)
    assert son_sect.tag == qn("w:sectPr")

    i_iliskili = ilk(tg, "2. İlgili Çalışmalar")
    i_tart = ilk(tg, "5. Tartışma")
    i_kay = ilk(tg, "Kaynaklar", i_tart)
    j_kay = ilk(eg, "Kaynaklar")

    bas = tg[:i_iliskili]
    tartisma = tg[i_tart:i_kay]
    ek_govde = eg[:j_kay]
    ek_kaynak = [x for x in eg[j_kay:] if x.tag != qn("w:sectPr")]

    # görselleri özgün dosyalarla değiştir
    rid_yeni = {}
    sira = [b.get(qn("r:embed")) for x in ek_govde for b in x.iter(qn("a:blip"))]
    assert len(sira) == len(GORSEL), (len(sira), len(GORSEL))
    for rid, yol in zip(sira, GORSEL):
        rid_yeni[rid], _ = t.part.get_or_add_image(str(yol))

    pgsz = son_sect.find(qn("w:pgSz")); pgmar = son_sect.find(qn("w:pgMar"))

    def ek_kopya(x):
        y = copy.deepcopy(x)
        for b in y.iter(qn("a:blip")):
            b.set(qn("r:embed"), rid_yeni[b.get(qn("r:embed"))])
        for sp in y.iter(qn("w:sectPr")):                # ek dosyanın bölüm sonları: sürekli, aynı sayfa düzeni
            for ref in sp.findall(qn("w:headerReference")) + sp.findall(qn("w:footerReference")):
                sp.remove(ref)
            for ad, kaynak in (("w:pgSz", pgsz), ("w:pgMar", pgmar)):
                eski = sp.find(qn(ad))
                if eski is not None:
                    sp.replace(eski, copy.deepcopy(kaynak))
            tip = sp.find(qn("w:type"))
            if tip is None:
                tip = sp.makeelement(qn("w:type"), {}); sp.insert(0, tip)
            tip.set(qn("w:val"), "continuous")
        return y

    def tartisma_kopya(x):
        y = copy.deepcopy(x)
        ts = list(y.iter(qn("w:t")))
        for eski, yeni in BASLIK:
            if ts and metin(y).startswith(eski):
                ts[0].text = ts[0].text.replace(eski, yeni, 1)
        for tt in ts:
            if tt.text and "[" in tt.text:
                tt.text = re.sub(r"\[(\d+)\]", lambda m: f"[{ATIF[m.group(1)]}]", tt.text)
        return y

    govde = t.element.body
    for x in tg:
        govde.remove(x)
    for x in bas:
        govde.append(x)
    for x in ek_govde:
        govde.append(ek_kopya(x))
    for x in tartisma:
        govde.append(tartisma_kopya(x))
    for x in ek_kaynak:
        govde.append(ek_kopya(x))
    govde.append(son_sect)
    t.save(CIKTI)
    print(CIKTI)


if __name__ == "__main__":
    main()
