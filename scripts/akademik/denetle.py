"""Akademik metin denetleyici: yapay zeka izleri, terminoloji, atıf biçimi, font ve renk.

Kullanım:  python denetle.py belge.docx [--json]
           python denetle.py metin.md
Çıkış kodu: 0 = ihlal yok, 1 = uyarı var. Her bulgu "[KURAL] konum: alıntı -> öneri" biçiminde yazılır.
EK-UYUMU kuralı sayıdan sonraki eki okunuşa göre denetler (scripts/sayi_ek.py).
Uyarı kesin hata değildir; her satırı okuyup karar ver (bkz. references/insansi-yazim.md).
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from sayi_ek import denetle_metin as _ek_denetle  # noqa: E402

KURALLAR = [
    # (kod, regex, öneri, büyük/küçük harf duyarsız mı)
    ("TERIM", r"\bDVM\b|\bDVR\b|\bKDVM\b", "SVM / SVR / QSVM kullan", False),
    ("TERIM", r"\bTBA\b", "PCA kullan", False),
    ("ATIF", r"\[\d+\s*,\s*\d+(?:\s*,\s*\d+)*\]", "IEEE: her kaynak ayrı parantez [1], [2]", False),
    ("ATIF", r"\[\d+\s*-\s*\d+\]", "aralık [2]–[4] biçiminde", False),
    ("YZ-KUTU", r"bir bakışta|önemli noktalar|key takeaways|at a glance|özetle:", "özet kutusu/etiketi kaldır", True),
    ("YZ-BELGE", r"\b20\d\d taraması|bu rapor(da)? (yeniden|baştan)|bu bölüm(de)? (yeniden|güncellen)|aşağıda özetlenmiştir", "belgeden değil konudan bahset", True),
    ("YZ-SOHBET", r"\belbette\b|umarım (yardımcı|faydalı)|harika bir soru|kısacası|şimdi .{0,20}bakalım|certainly!|i hope this helps", "sohbet artığı", True),
    ("YZ-DEGIL", r"(sadece|yalnızca)\s+\S+(\s+\S+){0,4}\s+değil,?\s+(aynı zamanda|ayrıca)|not (just|only) .{1,40} but (also)?", "'X değil Y' kalıbı: doğrudan Y'yi yaz", True),
    ("YZ-SISIRME", r"kritik öneme sahip|hayati öneme|kilit (bir )?rol|çığır açan|devrim niteliğinde|derinlemesine|mercek altına|ışık tut|kapı arala|yol gösterici|altını çiz|sinerji|paradigma değişimi|eşsiz bir|son derece önemli|olarak karşımıza çıkmaktadır|önemli bir yer tutmaktadır", "şişirilmiş ifade: somut bilgi yaz", True),
    ("YZ-SISIRME-EN", r"\bdelve|\bcrucial\b|\bpivotal\b|\bintricate\b|\btapestry\b|\blandscape\b|\bfoster|\bleverag|\bseamless|\bshowcas|\bunderscor|\btestament\b|\brealm\b|\bholistic\b|plays a (key|crucial|pivotal) role|it is worth noting", "İngilizce YZ kelimesi", True),
    ("YZ-SAVUNMA", r"açık olmak gerekirse|şunu belirtmek gerekir ki|belirtmekte fayda var|unutulmamalıdır ki|to be clear", "gereksiz ön savunma", True),
    ("YZ-ISARET", r"[→⇒✓✔✗❌✅🔹•►]|[\U0001F300-\U0001FAFF]", "ok/emoji/işaret kullanma", False),
    ("TIRE", r"\s—\s|\s–\s(?=[^\d])|—", "uzun tire ile cümle bağlama: nokta, virgül, iki nokta ya da parantez", False),
    ("KONUSMA", r"\b(baya|bayağı|aslında|yani|işte|tabii ki|falan)\b", "konuşma dili", True),
    ("KISI", r"\b(biz|bizim|ben|benim)\b|yaptık\b|bulduk\b|gösterdik\b", "Türkçe akademik metinde üçüncü kişi edilgen kullan", True),
    ("SAYI", r"p\s*=\s*0[,.]000\b", "p < 0,001 yaz", False),
    ("TARIH", r"\b\d{1,2}[./]\d{1,2}[./]20\d\d\b", "kapakta gün yazma: 'Aralık 2026'", False),
]
KALIN_ETIKET = re.compile(r"^\s*[\-•*]?\s*\*\*[^*]{1,40}:\*\*")


def paragraflar_docx(yol):
    from docx import Document
    from docx.shared import RGBColor
    d = Document(yol); out, bicim = [], []
    for i, p in enumerate(d.paragraphs, 1):
        out.append((f"p{i}", p.text))
        runs = [r for r in p.runs if r.text.strip()]
        if (runs and runs[0].bold and re.match(r"^[^:]{1,40}:", p.text) and len(p.text) > 60 and not p.style.name.startswith("Heading")
                and not re.match(r"^(Anahtar Kelimeler|Keywords|Not|Note|Tablo \d+|Şekil \d+|Table \d+|Figure \d+)\b", p.text)):
            bicim.append(("YZ-ETIKET", f"p{i}", p.text[:60], "kalın etiketli paragraf/madde: düz metne çevir"))
        for r in runs:
            ad = r.font.name or (p.style.font.name if p.style.font else None)
            if ad and ad != "Times New Roman":
                bicim.append(("FONT", f"p{i}", r.text[:40], f"font {ad}: Times New Roman olmalı")); break
            if r.font.color is not None and r.font.color.type is not None and r.font.color.rgb not in (None, RGBColor(0, 0, 0)):
                bicim.append(("RENK", f"p{i}", r.text[:40], f"renkli yazı {r.font.color.rgb}: siyah olmalı")); break
    for ti, t in enumerate(d.tables, 1):
        for row in t.rows:
            for c in row.cells:
                out.append((f"tablo{ti}", c.text))
                if c._tc.tcPr is not None and c._tc.tcPr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}shd") is not None:
                    shd = c._tc.tcPr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}shd")
                    fill = shd.get("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}fill")
                    if fill and fill.lower() not in ("auto", "ffffff"):
                        bicim.append(("RENK", f"tablo{ti}", c.text[:40], f"gölgeli hücre {fill}: kutu/renk kullanma"))
    for st in ["Normal", "Heading 1", "Heading 2"]:
        try:
            s = d.styles[st]
            if s.font.color is not None and s.font.color.type is not None and s.font.color.rgb not in (None, RGBColor(0, 0, 0)):
                bicim.append(("RENK", f"stil:{st}", "", f"stil rengi {s.font.color.rgb}: siyah olmalı"))
            if s.font.name and s.font.name != "Times New Roman":
                bicim.append(("FONT", f"stil:{st}", "", f"stil fontu {s.font.name}"))
        except KeyError:
            pass
    return out, bicim


def paragraflar_metin(yol):
    metin = Path(yol).read_text(encoding="utf8")
    out, bicim = [], []
    for i, satir in enumerate(metin.splitlines(), 1):
        out.append((f"satır{i}", satir))
        if KALIN_ETIKET.match(satir) and not re.match(r"^\s*\*\*(Anahtar Kelimeler|Keywords|Not|Note)\b", satir):
            bicim.append(("YZ-ETIKET", f"satır{i}", satir[:60], "kalın etiketli madde: düz metne çevir"))
    return out, bicim


def uclu(metin):
    """Ardışık üç sıfat/isim + 've' kalıbı (zayıf işaret)."""
    return re.findall(r"\b\w+,\s+\w+\s+ve\s+\w+\b", metin)


def denetle(yol):
    yol = str(yol)
    paras, bulgular = (paragraflar_docx(yol) if yol.lower().endswith(".docx") else paragraflar_metin(yol))
    bulgular = list(bulgular)
    for konum, metin in paras:
        if not metin.strip():
            continue
        for kod, rx, oneri, ci in KURALLAR:
            for m in re.finditer(rx, metin, flags=re.IGNORECASE if ci else 0):
                bas = max(0, m.start() - 25)
                bulgular.append((kod, konum, metin[bas:m.end() + 25].replace("\n", " "), oneri))
    # sayıdan sonra gelen ekin okunuşa uyumu (0,146'ya; 0,405'ten)
    for konum, metin in paras:
        for yazilan, oneri in _ek_denetle(metin):
            bulgular.append(("EK-UYUMU", konum, yazilan, f"okunuşa göre: {oneri}"))
    # paragraf başı tekrarları
    onceki = None; tekrar = 0
    for konum, metin in paras:
        if konum.startswith("tablo"):
            onceki = None; continue
        ilk = " ".join(metin.split()[:2]).lower()
        if ilk and ilk == onceki:
            tekrar += 1
            if tekrar >= 2:
                bulgular.append(("TEKRAR", konum, metin[:50], "art arda aynı başlangıç"))
        else:
            tekrar = 0
        onceki = ilk
    # 'ayrıca' yoğunluğu
    tum = " ".join(m for _, m in paras)
    n_ayrica = len(re.findall(r"\bayrıca\b", tum, re.IGNORECASE)); n_kel = max(1, len(tum.split()))
    if n_ayrica / n_kel > 1 / 400:
        bulgular.append(("YOGUNLUK", "belge", f"'ayrıca' {n_ayrica} kez", "bağlaçları çeşitlendir"))
    n_uclu = len(uclu(tum))
    if n_uclu > max(5, n_kel // 800):
        bulgular.append(("UCLU", "belge", f"{n_uclu} adet 'A, B ve C' kalıbı", "üçlü sıralamaları gözden geçir (zayıf işaret)"))
    return bulgular


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(2)
    b = denetle(sys.argv[1])
    if "--json" in sys.argv:
        print(json.dumps([dict(kural=k, konum=ko, alinti=a, oneri=o) for k, ko, a, o in b], ensure_ascii=False, indent=1))
    else:
        for k, ko, a, o in b:
            print(f"[{k}] {ko}: …{a}… -> {o}")
        print(f"\nToplam {len(b)} uyarı.")
    sys.exit(1 if b else 0)
