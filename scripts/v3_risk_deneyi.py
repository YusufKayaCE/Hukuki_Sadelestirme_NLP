"""V3 puanlamasından sonra geliştirilen çevrimdışı tanı deneyi.

python -X utf8 scripts/v3_risk_deneyi.py
Veriyi, puanları ve üretim kodunu değiştirmez. V3 sonucu genelleme ölçümü değildir.
"""
import csv
import re
from collections import Counter
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "data" / "processed"
D = P / "degerlendirme_v3"


def oku(yol):
    with yol.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def normal(metin):
    return " ".join(metin.translate(str.maketrans("IİâîûÂÎÛ", "ıiaiuaiu")).lower().split())


# Kaynakta anlamı kritik bir kalıp varsa adayda hangi kavramı aramalıyız?
# Kalıplar tanı amaçlı, cümle veya madde numarası kullanılmıyor.
KAVRAMLAR = (
    ("şikâyet koşulu", r"\bşikayet\w* (?:üzerine|üstüne|halinde)", r"\bşikayet|\byakınma"),
    ("dava açma", r"\bdava (?:ed|et|aç)", r"\bdava\b|\bdavası"),
    ("yargılamanın iadesi", r"\byargılamanın iade", r"\byargılamanın (?:iade|yenilen)|\byeniden yargıla"),
    ("mülkiyet", r"\bmalik(?:tir|lerdir)\b", r"\b(?:malik|sahip|sahib|mülkiyetin[ie]|aittir)"),
    ("süre başlangıcı", r"\b(?:izleyen|takip eden|itibaren|başlayarak)\s+\w+(?: \w+)? "
     r"(?:gün|hafta|ay|yıl|sene|saat)\w*", r"\b(?:izleyen|takip eden|itibaren|başla\w*|sonra\w*|üstünden)\b"),
    ("ödenti", r"\bödenti", r"\b(?:ödenti|aidat)"),
    ("sebebin sona ermesi", r"\b(?:sebep|sebebi|sebepleri?|nedeni?|gerekçe(?:si)?) (?:sona er|ortadan kalk|bit)",
     r"\b(?:sebep|sebeb|neden|gerekçe)"),
)
# İki ayrı sözcük aynı metinde geçebilir. Yalnız yeni eklenen riskli karşılığa bak.
KARISANLAR = (
    ("beyan ve vaat", r"\bbeyan\w* bulun", r"\b(?:söz ver|vaat|vadet)"),
    ("sözleşmenin ifası", r"\bsözleşme\w* ifa", r"\bsözleşme\w* (?:yapıl|kurul|imzalan)"),
    ("yargı hükmü", r"\bhüküm ver|\bkarar ve hüküm|\bkesinleş\w* (?:olan )?hüküm",
     r"\bkural ver|\bkarar ve kural|\bkesinleş\w* (?:olan )?kural"),
    ("süreç ve süre", r"\bsürec[ei]\b", r"\bsürede\b"),
)


def uyarilar(kaynak, aday):
    k, a = normal(kaynak), normal(aday)
    riskler = [ad for ad, once, sonra in KAVRAMLAR if re.search(once, k) and not re.search(sonra, a)]
    riskler.extend(ad for ad, once, sonra in KARISANLAR
                   if re.search(once, k) and not re.search(sonra, k) and re.search(sonra, a))
    return riskler


def veri():
    kaynak = {r["original"] for r in oku(P / "test_modern_kaynak_v3.csv")}
    anahtar = oku(D / "anahtar.csv")
    formlar = []
    for ad in ("ben", "hukukcu"):
        satirlar = oku(D / f"form_{ad}.csv")
        form = {r["no"]: r for r in satirlar}
        assert len(form) == len(satirlar) == len(anahtar)
        formlar.append(form)
    for ad in ("E3", "E1"):
        adaylar = {r["original"]: r["output"] for r in oku(P / f"insan_v3_cikti_{ad}.csv")}
        assert set(adaylar) == kaynak and len(kaynak) == 100
        for r in anahtar:
            if ad not in r["sistem"].split("|"):
                continue
            n, k, a = r["no"], r["original"], r["output"]
            assert adaylar.pop(k) == a
            puanlar = []
            for form in formlar:
                assert (form[n]["kaynak"], form[n]["aday"]) == (k, a)
                puanlar.append(int(form[n]["anlam"]))
            yield ad, int(n), min(puanlar), uyarilar(k, a)
        assert not adaylar


if __name__ == "__main__":
    satirlar = list(veri())
    for sistem in ("E3", "E1"):
        secim = [(n, puan, uyari) for ad, n, puan, uyari in satirlar if ad == sistem]
        print(sistem, "en düşük anlam puanı ve uyarı durumu", Counter((p, bool(u)) for _, p, u in secim))
        for n, puan, uyari in secim:
            if uyari:
                print(n, puan, ", ".join(uyari))
    for ad, dosya in (("v2 insan onaylı", "test_modern_insan_v2.csv"), ("sentetik eğitim", "sentetik_modern_sade.csv")):
        ciftler = [r for r in oku(P / dosya) if r.get("kume", "egitim") == "egitim"]
        uyari = [uyarilar(r["original"], r["simplified"]) for r in ciftler]
        print(ad, len(ciftler), "uyarı alan", sum(map(bool, uyari)), Counter(x for u in uyari for x in u))
