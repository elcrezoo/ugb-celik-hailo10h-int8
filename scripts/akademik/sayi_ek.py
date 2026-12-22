"""Sayıdan sonra gelen Türkçe ekin okunuşa göre seçilmesi.

Türkçede ek, sayının yazılışına değil okunuşuna uyar: 0,405 "sıfır virgül dört yüz beş" okunur, ek son sözcüğe
("beş") göre seçilir: 0,405'e, 0,405'ten, 0,405'tir. 0,180 "yüz seksen" -> 0,180'e; 0,146 "altı" -> 0,146'ya.

Kullanım:
    from sayi_ek import ek, sayi
    ek("0,146", "e")        -> "0,146'ya"
    sayi(0.146, "den", 3)   -> "0,146'dan"   (ondalık virgülle biçimlendirir)
    ek("%24", "e")          -> "%24'e"
Türler: "e" (yönelme), "den" (ayrılma), "de" (bulunma), "dir" (ek-fiil), "in" (ilgi).
"""
import re

_BIR = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"]
_ON = ["", "on", "yirmi", "otuz", "kırk", "elli", "altmış", "yetmiş", "seksen", "doksan"]
#            yönelme, ayrılma, bulunma, ek-fiil, ilgi
EKLER = {
    "sıfır": ("a", "dan", "da", "dır", "ın"), "bir": ("e", "den", "de", "dir", "in"),
    "iki": ("ye", "den", "de", "dir", "nin"), "üç": ("e", "ten", "te", "tür", "ün"),
    "dört": ("e", "ten", "te", "tür", "ün"), "beş": ("e", "ten", "te", "tir", "in"),
    "altı": ("ya", "dan", "da", "dır", "nın"), "yedi": ("ye", "den", "de", "dir", "nin"),
    "sekiz": ("e", "den", "de", "dir", "in"), "dokuz": ("a", "dan", "da", "dur", "un"),
    "on": ("a", "dan", "da", "dur", "un"), "yirmi": ("ye", "den", "de", "dir", "nin"),
    "otuz": ("a", "dan", "da", "dur", "un"), "kırk": ("a", "tan", "ta", "tır", "ın"),
    "elli": ("ye", "den", "de", "dir", "nin"), "altmış": ("a", "tan", "ta", "tır", "ın"),
    "yetmiş": ("e", "ten", "te", "tir", "in"), "seksen": ("e", "den", "de", "dir", "in"),
    "doksan": ("a", "dan", "da", "dır", "ın"), "yüz": ("e", "den", "de", "dür", "ün"),
    "bin": ("e", "den", "de", "dir", "in"), "milyon": ("a", "dan", "da", "dur", "un"),
}
TURLER = {"e": 0, "den": 1, "de": 2, "dir": 3, "in": 4}


def son_sozcuk(metin: str) -> str:
    """Sayının okunuşundaki son sözcük ('0,180' -> 'seksen', '1500' -> 'yüz', '%24' -> 'dört')."""
    parca = re.sub(r"[^0-9,.]", "", metin)
    if "," in parca:
        parca = parca.split(",")[-1]          # ondalık kısım okunur
    parca = parca.replace(".", "")            # binlik ayırıcı
    n = int(parca or 0)
    if n == 0:
        return "sıfır"
    if n % 10:
        return _BIR[n % 10]
    if n % 100:
        return _ON[(n // 10) % 10]
    if n % 1000:
        return "yüz"
    return "bin" if n % 1_000_000 else "milyon"


def ek(metin: str, tur: str) -> str:
    return f"{metin}'{EKLER[son_sozcuk(metin)][TURLER[tur]]}"


def sayi(x: float, tur: str, basamak: int = 3) -> str:
    return ek(f"{x:.{basamak}f}".replace(".", ","), tur)


def ek_turu(eksiz: str):
    """Yazılmış ekin türünü bulur ('ya' -> 'e', 'tan' -> 'den'); tanınmazsa None."""
    for tur, i in TURLER.items():
        if any(eksiz == v[i] for v in EKLER.values()):
            return tur
    return None


def denetle_metin(metin: str):
    """Metindeki 'sayı'ek' örneklerinden okunuşa uymayanları döndürür: [(yazılan, önerilen), ...]."""
    out = []
    for m in re.finditer(r"(%?\d[\d.,]*)'([a-zçğıöşü]+)", metin):
        sayi_, ek_ = m.group(1).rstrip(".,"), m.group(2)
        for uz in (4, 3, 2, 1):                       # ek birden çok ek içerebilir: 'deki', 'tekiyle'
            tur = ek_turu(ek_[:uz])
            if tur:
                dogru = EKLER[son_sozcuk(sayi_)][TURLER[tur]]
                if ek_[:uz] != dogru and not (tur == "de" and ek_.startswith(dogru)):
                    out.append((m.group(0), f"{sayi_}'{dogru}{ek_[uz:]}"))
                break
    return out
