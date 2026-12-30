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


SUTUN_YUZEN = False   # sütun şekillerini yüzen yapmak geniş tablolarla aynı sayfada okuma sırasını bozuyor
SUTUN = 4734   # sütun genişliği (twip): (17,4 cm - 0,7 cm aralık) / 2


def _sect_sutun(el):
    sp = el.find(qn("w:pPr") + "/" + qn("w:sectPr")) if el.tag == qn("w:p") else None
    if sp is None:
        return None
    c = sp.find(qn("w:cols"))
    return int(c.get(qn("w:num"), "1")) if c is not None else 1


def genis_yuzdur(ogeler, pgmar, pgsz):
    """Sayfa genişliğindeki tablo ve şekiller tek sütunlu ara bölümlerdedir; bu bölümler sütunları dengelerken boşluk
    bırakır. Her geniş öğe grubu (başlık + tablo/şekil + not) iki sütunu kaplayan ve sayfanın üstüne yerleşen yüzen
    tek hücreli bir tabloya alınır, ara bölüm sonları kaldırılır. Böylece metin iki sütunda kesintisiz akar."""
    W = qn
    genislik = int(pgsz.get(W("w:w"))) - int(pgmar.get(W("w:left"))) - int(pgmar.get(W("w:right")))
    cikis, i = [], 0
    while i < len(ogeler):
        x = ogeler[i]
        if _sect_sutun(x) is not None:
            # bu paragraf bir bölümü bitirir; sonraki bölüm tek sütunluysa grup başlar
            j = i + 1
            while j < len(ogeler) and _sect_sutun(ogeler[j]) is None:
                j += 1
            if j < len(ogeler) and _sect_sutun(ogeler[j]) == 1:
                grup = [g for g in ogeler[i + 1:j] if not (g.tag == W("w:p") and not metin(g).strip()
                                                           and not list(g.iter(W("w:drawing"))))]
                sekil = any(list(g.iter(W("w:drawing"))) for g in grup)
                cikis.append(_yuzen(grup, genislik, alt=sekil))   # geniş şekil sayfa altına, geniş tablo üstüne
                i = j + 1                                   # grubu bitiren bölüm sonu paragrafı da atlanır
                continue
            i += 1                                          # iki sütunlu bölümü bitiren boş paragraf atlanır
            continue
        # sütun genişliğindeki şekil (görsel + başlık): satır içinde sütuna sığmayınca boşluk bırakmasın diye
        # sütunun üstüne yüzen öğe olarak konur
        if (SUTUN_YUZEN and x.tag == W("w:p") and list(x.iter(W("w:drawing"))) and i + 1 < len(ogeler)
                and metin(ogeler[i + 1]).startswith("Şekil ")):
            cikis.append(_yuzen([x, ogeler[i + 1]], SUTUN, sutun=True))
            i += 2
            continue
        cikis.append(x)
        i += 1
    return cikis


def _yuzen(grup, genislik, sutun=False, alt=False):
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    tbl = parse_xml(
        f'<w:tbl {nsdecls("w")}><w:tblPr>'
        f'<w:tblpPr w:leftFromText="0" w:rightFromText="0" w:topFromText="{227 if alt else 0}" '
        f'w:bottomFromText="{0 if alt else 227}" w:vertAnchor="margin" w:horzAnchor="{'text' if sutun else 'margin'}" '
        f'w:tblpXSpec="center" w:tblpYSpec="{'bottom' if alt else 'top'}"/>'
        '<w:tblOverlap w:val="never"/>'
        f'<w:tblW w:w="{genislik}" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/>'
        '<w:tblCellMar><w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
        f'</w:tblPr><w:tblGrid><w:gridCol w:w="{genislik}"/></w:tblGrid>'
        f'<w:tr><w:trPr><w:cantSplit/></w:trPr><w:tc><w:tcPr><w:tcW w:w="{genislik}" w:type="dxa"/></w:tcPr>'
        '</w:tc></w:tr></w:tbl>')
    tc = tbl.find(qn("w:tr")).find(qn("w:tc"))
    for g in grup:
        tc.append(g)
    if grup[-1].tag != qn("w:p"):
        tc.append(parse_xml(f'<w:p {nsdecls("w")}/>'))
    return tbl


KAYDIR = (("Tablo 5. ", 1),)
SEKIL_KAYDIR = (("Şekil 6. ", 2),)   # Şekil 6, 5.6 başlığı ve paragrafından sonra (8. sayfanın başı)   # (başlık başı, kaç öğe sonraya demirleneceği): sayfa düzenine göre ayarlanır

USLUP = [
    (r"(\w+) ve arkadaşlarının", r"\1 vd.'nin"),
    (r"(\w+) ve arkadaşları", r"\1 vd."),
    ("daha büyük bir adımla, yani daha kaba temsil edilir", "daha büyük bir adımla ve dolayısıyla daha kaba temsil edilir"),
    ("Burada a ağın ham çıkışıdır ve YOLO11'de n = 15'tir.", "Eşitlik (1)'de a ağın ham çıkışını göstermektedir; YOLO11'de n = 15'tir."),
]


def uslup_duzelt(belge):
    """ML bildirisindeki revizelerle uyum: yazar atfı 'vd.' kalıbıyla, eşitlik açıklaması 'Eşitlik (n)'de' kalıbıyla."""
    for p in belge.element.body.iter(qn("w:p")):
        ts = list(p.iter(qn("w:t")))
        tam = "".join(t.text or "" for t in ts)
        yeni = tam
        for a, b in USLUP:
            yeni = re.sub(a, b, yeni)
        if yeni == tam:
            continue
        # değişen aralığı içeren ilk ve son run arasında metni ilk run'a toplar (biçim aynı paragraf metni içinde)
        bas = next(k for k in range(len(tam)) if k >= len(yeni) or tam[k] != yeni[k])
        son_t, son_y = len(tam), len(yeni)
        while son_t > bas and son_y > bas and tam[son_t - 1] == yeni[son_y - 1]:
            son_t -= 1; son_y -= 1
        poz, i1, i2 = 0, None, None
        for k, t in enumerate(ts):
            n = len(t.text or "")
            if i1 is None and poz + n > bas:
                i1, o1 = k, poz
            if poz + n >= son_t:
                i2, o2 = k, poz
                break
            poz += n
        parca = "".join(ts[k].text or "" for k in range(i1, i2 + 1))
        bas_r, son_r = bas - o1, son_t - o1
        ts[i1].text = parca[:bas_r] + yeni[bas:son_y] + parca[son_r:]
        ts[i1].set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        for k in range(i1 + 1, i2 + 1):
            ts[k].text = ""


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
    for x in genis_yuzdur([ek_kopya(x) for x in ek_govde], pgmar, pgsz):
        govde.append(x)
    for x in tartisma:
        govde.append(tartisma_kopya(x))
    for x in ek_kaynak:
        govde.append(ek_kopya(x))
    govde.append(son_sect)
    # son sayfada iki sütunu dengelemek için kaynakçadan sonra sürekli bölüm sonu
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    sp = copy.deepcopy(son_sect)
    for ref in sp.findall(qn("w:headerReference")) + sp.findall(qn("w:footerReference")):
        sp.remove(ref)
    p_son = parse_xml(f'<w:p {nsdecls("w")}><w:pPr/></w:p>')
    p_son.find(qn("w:pPr")).append(sp)
    son_sect.addprevious(p_son)
    tip = son_sect.find(qn("w:type"))
    if tip is None:
        tip = son_sect.makeelement(qn("w:type"), {}); son_sect.insert(0, tip)
    tip.set(qn("w:val"), "continuous")
    # Tablo 5 kendisinden sonraki paragrafa demirlendiğinde sığmayıp o paragrafı sonraki sayfaya itiyor ve 6. sayfada
    # sütun boşluğu kalıyor; bir paragraf sonraya alınınca paragraf 6. sayfada başlar, tablo 7. sayfanın üstünde kalır
    # Şekil 6 için de aynısı: 5.6 başlığı ve ilk paragrafı 7. sayfanın sağ sütununu doldurur
    for bas_, adim in KAYDIR:
        tb = next(x for x in govde.findall(qn("w:tbl")) if bas_ in metin(x)[:400])
        hedef = tb
        for _ in range(adim):
            hedef = hedef.getnext()
        hedef.addnext(tb)
    # satır içi tablolar sütun ya da sayfa arasında bölünmesin: son satır dışındaki satırlar sonrakiyle birlikte tutulur
    for tb in govde.findall(qn("w:tbl")):
        if tb.find(qn("w:tblPr") + "/" + qn("w:tblpPr")) is not None:
            continue
        satirlar = tb.findall(qn("w:tr"))
        for tr in satirlar:
            trpr = tr.find(qn("w:trPr"))
            if trpr is None:
                trpr = tr.makeelement(qn("w:trPr"), {}); tr.insert(0, trpr)
            if trpr.find(qn("w:cantSplit")) is None:
                trpr.append(trpr.makeelement(qn("w:cantSplit"), {}))
        for tr in satirlar[:-1]:
            for par in tr.iter(qn("w:p")):
                ppr = par.find(qn("w:pPr"))
                if ppr is None:
                    ppr = par.makeelement(qn("w:pPr"), {}); par.insert(0, ppr)
                if ppr.find(qn("w:keepNext")) is None:
                    ppr.insert(0, ppr.makeelement(qn("w:keepNext"), {}))
    # satır içi şekli (görsel + başlık) sonraki öğelerin arkasına alır: sütun sonuna sığmayan şekil boşluk bırakmasın
    for bas_, adim in SEKIL_KAYDIR:
        ps = list(govde.iterchildren())
        k = next(i for i, x in enumerate(ps) if metin(x).startswith(bas_))
        hedef = ps[k + adim]
        for x in (ps[k], ps[k - 1]):
            hedef.addnext(x)
    # şekil başlığı bölünmesin, görsel başlığıyla aynı sütunda kalsın
    def _ppr(par):
        ppr = par.find(qn("w:pPr"))
        if ppr is None:
            ppr = par.makeelement(qn("w:pPr"), {}); par.insert(0, ppr)
        return ppr
    for par in govde.iter(qn("w:p")):
        m = metin(par)
        if re.match(r"(Şekil|Tablo) \d+\. ", m):
            ppr = _ppr(par)
            if ppr.find(qn("w:keepLines")) is None:
                ppr.insert(0, ppr.makeelement(qn("w:keepLines"), {}))
            if m.startswith("Tablo") and ppr.find(qn("w:keepNext")) is None:
                ppr.insert(0, ppr.makeelement(qn("w:keepNext"), {}))
        if list(par.iter(qn("w:drawing"))):
            ppr = _ppr(par)
            if ppr.find(qn("w:keepNext")) is None:
                ppr.insert(0, ppr.makeelement(qn("w:keepNext"), {}))
    uslup_duzelt(t)
    t.save(CIKTI)
    print(CIKTI)


if __name__ == "__main__":
    main()
