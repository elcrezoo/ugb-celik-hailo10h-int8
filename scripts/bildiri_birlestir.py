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
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn

ROOT = Path(__file__).absolute().parents[1]
FIG = ROOT / "sekiller_ve_tablolar" / "sekiller"
FIGB = ROOT / "_work" / "bildiri_sekiller"
TABAN = ROOT / "rapor" / "UGB_Bildiri.docx"
EK = ROOT / "bildiri_kaynak" / "Bildiri_Genisletilmis_Bolumler.docx"
CIKTI = ROOT / "rapor" / "UGB_Bildiri_Genisletilmis.docx"

# genişletilmiş dosyadaki görseller sırayla (eski Şekil 1-6); bildiri için sütun genişliğinde yeniden çizilmiş sürümler
GORSEL = [FIGB / "b_bozulma_ornekleri.png", FIGB / "b_on_isleme.png", FIGB / "b_map_kumeler.png",
          FIGB / "b_hata_ornekleri.png", FIGB / "b_karisiklik.png", FIGB / "b_tohum_kalibrasyon.png"]
# yeni şekiller: (sonrasına eklenecek paragrafın başı, görsel, başlık metni)
YENI_SEKIL = [
    ("Dedektör filtrelenmemiş görüntülerle", FIGB / "b_akis.png",
     "Kapılı ön işleme ile Raspberry Pi 5 + Hailo-10H üzerindeki çıkarım hattı. Süreler görüntü başına medyan "
     "değerlerdir."),
    ("Sabit ön işleme her görüntüye", FIGB / "b_sigma_esik.png",
     "Doğrulama kümesinde kestirilen gürültü düzeyinin (σ̂) dağılımı. Kesikli çizgi kapı eşiğidir; bulanıklık ve "
     "karartma kümeleri birlikte gösterilmiştir."),
]
ESKI_YENI = {1: 2, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8}   # yeni şekiller 1 ve 3 numarayı alır
# numaralar yenilendikten sonra uygulanan metin değişiklikleri (yeni şekillere atıf, yeniden çizilen şekillerin başlıkları)
METIN = [
    ("Kapı, bu maliyeti yalnız filtrenin beklenen yararının yüksek olduğu görüntülerde öder.",
     "Kapı, bu maliyeti yalnız filtrenin beklenen yararının yüksek olduğu görüntülerde öder. Kapılı ön işlemenin "
     "kenar cihazdaki çıkarım hattıyla birlikte akışı Şekil 1'de verilmiştir."),
    ("eşik bu iki dağılımın arasından seçilmiştir.",
     "eşik bu iki dağılımın arasından seçilmiştir (Şekil 3). Bulanık ve karartılmış doğrulama görüntülerinin hiçbiri "
     "eşiği aşmadığından kapı bu kümelerde filtreyi devreye sokmaz."),
    ("Tablo 2 ve Şekil 5, Hailo-10H sonuçlarını FP32 referansla birlikte vermektedir.",
     "Tablo 2, Hailo-10H sonuçlarını FP32 referansla birlikte vermektedir; Şekil 5 ise her durumun temel modele "
     "göre farkını test kümesi bazında göstermektedir."),
    ("Örnek test görüntüleri ve uygulanan altı bozulma.",
     "Örnek test görüntüleri ve uygulanan altı bozulma. G: gürültü (σ), B: bulanıklık (σ, piksel), K: karartma (γ)."),
    ("Test kümelerine göre mAP@50-95. Gri çizgi bilgisayardaki FP32 referanstır; diğerleri Hailo-10H üzerindeki "
     "durumlardır.",
     "Hailo-10H üzerinde durumların temel modele (durum 1) göre mAP@50-95 farkı. Çubuklar üç tohumun ortalaması, "
     "hata çizgileri tohumlar arası standart sapmadır."),
    ("ve kapılı medyan sonrasında tahmin.",
     "ve kapılı medyan sonrasında tahmin (tohum 0, bilgisayardaki INT8 benzetimi). Kutu renkleri sütun "
     "başlıklarıyla aynıdır."),
    ("tohum başına toplam 262)", "tohum başına toplam 263)"),   # karışıklık verisinden: 263,3
    (" Sınıflar: crazing çatlak ağı, inclusion kalıntı, patches leke, pitted oyuk yüzey, rolled hadde tufalı, "
     "scratches çizik.", ""),
]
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


KAYDIR = (("Tablo 5. ", 3), ("Tablo 4. ", 3), ("Şekil 7. ", 2))
SEKIL_KAYDIR = (("Şekil 3. ", 4), ("Şekil 4. ", 4), ("Şekil 6. ", 6), ("Şekil 8. ", 2))   # Şekil 6, 5.6 başlığı ve paragrafından sonra (8. sayfanın başı)   # (başlık başı, kaç öğe sonraya demirleneceği): sayfa düzenine göre ayarlanır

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


def _ek_turu(sayi_, ek_):
    sys.path.insert(0, str(ROOT / "scripts" / "akademik"))
    from sayi_ek import EKLER, TURLER, son_sozcuk
    eks = EKLER[son_sozcuk(str(sayi_))]
    tur = next(k for k, i in TURLER.items() if eks[i] == ek_)
    return tur


def numara_yenile(govde):
    """'Şekil N' ve eki: eski numara -> yeni numara, ek okunuşa göre yeniden seçilir (ör. Şekil 2'de -> Şekil 4'te)."""
    sys.path.insert(0, str(ROOT / "scripts" / "akademik"))
    from sayi_ek import ek as ek_

    def f(m):
        n = ESKI_YENI[int(m.group(1))]
        if m.group(2):
            return "Şekil " + ek_(str(n), _ek_turu(m.group(1), m.group(2)))
        return f"Şekil {n}"
    for tt in govde.iter(qn("w:t")):
        if tt.text and "Şekil " in tt.text:
            tt.text = re.sub(r"Şekil (\d+)(?:'([a-zçğıöşü]+))?", f, tt.text)


def metin_degistir(govde):
    for eski, yeni in METIN:
        bulundu = 0
        for tt in govde.iter(qn("w:t")):
            if tt.text and eski in tt.text:
                tt.text = tt.text.replace(eski, yeni); bulundu += 1
                tt.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        assert bulundu == 1, (eski, bulundu)


def boyut_duzelt(par, yol, cx=None):
    """Görselin en-boy oranını dosyaya göre ayarlar (değiştirilen görsellerin eski oranı kalmasın)."""
    from PIL import Image
    w, h = Image.open(yol).size
    for ad in ("wp:extent", "a:ext"):
        for e in par.iter(qn(ad)):
            if e.getparent().tag == qn("a:off"):
                continue
            c = cx or int(e.get("cx"))
            e.set("cx", str(c)); e.set("cy", str(int(c * h / w)))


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
    yol_rid = dict(zip(sira, GORSEL))
    for rid, yol in zip(sira, GORSEL):
        rid_yeni[rid], _ = t.part.get_or_add_image(str(yol))

    pgsz = son_sect.find(qn("w:pgSz")); pgmar = son_sect.find(qn("w:pgMar"))

    def ek_kopya(x):
        y = copy.deepcopy(x)
        for b in y.iter(qn("a:blip")):
            yol = yol_rid[b.get(qn("r:embed"))]
            b.set(qn("r:embed"), rid_yeni[b.get(qn("r:embed"))])
            boyut_duzelt(y, yol)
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
    # yeni şekiller: mevcut bir sütun şeklinin paragraf ve başlığı örnek alınarak eklenir
    ornek = next(x for x in govde.iterchildren() if metin(x).startswith("Şekil 1. "))
    ornek_res = ornek.getprevious()
    numara_yenile(govde)
    yeni_no = {0: 1, 1: 3}
    for k, (bas_, yol, baslik) in enumerate(YENI_SEKIL):
        hedef = next(x for x in govde.iterchildren() if x.tag == qn("w:p") and metin(x).startswith(bas_))
        res = copy.deepcopy(ornek_res)
        rid, _ = t.part.get_or_add_image(str(yol))
        for bl in res.iter(qn("a:blip")):
            bl.set(qn("r:embed"), rid)
        for dp in res.iter(qn("wp:docPr")):
            dp.set("id", str(100 + k)); dp.set("name", f"Picture {100 + k}")
        boyut_duzelt(res, yol)
        cap = copy.deepcopy(ornek)
        rs = [r for r in cap.findall(qn("w:r")) if r.find(qn("w:t")) is not None]
        rs[0].find(qn("w:t")).text = f"Şekil {yeni_no[k]}. "
        rs[1].find(qn("w:t")).text = baslik
        for r in rs[2:]:
            cap.remove(r)
        hedef.addnext(res); res.addnext(cap)
    metin_degistir(govde)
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
