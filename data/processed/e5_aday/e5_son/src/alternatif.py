"""Kaynak aynen kaldığında sınırlı, izlenebilir ifade değişiklikleri."""
import logging
import re

from .nli import satir, sf, yerel_nli

logger = logging.getLogger(__name__)

# Ekleri tahmin etme. Yalnızca tanımlı tam biçimler değişebilir.
_KARSILIK = {
    "evvelki": "önceki", "vukubulur": "gerçekleşir",
    "mukavele": "sözleşme", "muteber olmaz": "geçerli olmaz",
    "vazifesini": "görevini", "üçüncü şahıslara": "üçüncü kişilere",
    "iktisadi": "ekonomik", "bu kıymet": "bu değer",
    "doğrudan doğruya": "doğrudan", "şahıs": "kişi",
    "muhtevasına": "içeriğine", "aynı şahısta": "aynı kişide",
    "mesul olur": "sorumlu olur", "muvafakatini": "onayını",
    "muvafakati": "onayı", "olsa dahi": "olsa bile", "müddetçe": "sürece",
    "bununla beraber": "bununla birlikte", "davet olunabilir": "çağrılabilir",
    "acele hallerde": "acil durumlarda",
    "gerek görür ise": "gerek görürse", "belirtmek suretiyle": "belirterek",
    "icabettiği müddetçe": "gerektiği sürece",
    "ispat edilemezse": "kanıtlanamazsa", "ispat ederse": "kanıtlarsa",
    "ispat olunmadıkça": "kanıtlanmadıkça", "ölmüş ise": "ölmüşse",
    "yapmış oldukları": "yaptıkları", "geçmeksizin": "geçmeden",
    "emniyetli bir şekilde": "güvenli biçimde", "vesikayı": "belgeyi",
    "ne miktarda": "ne kadar",
    "sebeplerle": "nedenlerle", "sebebiyle": "nedeniyle",
    "hususunda": "konusunda", "hususlarda": "konularda", "hususlar": "konular",
    "bu haktan faydalanmak": "bu haktan yararlanmak",
    "ayrık durumlar": "istisnalar",
    "atanan kimse": "atanan kişi",
    "bakımından bir tehlikeye": "için bir tehlikeye",
    "yerine getirmekle yükümlüdür": "yerine getirmek zorundadır",
    "ödemekle yükümlüdür": "ödemek zorundadır",
}
_DESEN = re.compile(r"(?<![\w'’\-])(?:" + "|".join(
    re.escape(x) for x in sorted(_KARSILIK, key=len, reverse=True)) + r")(?![\w'’\-])")
_ALINTI = re.compile(r"""["“”«»‘]|(?<!\w)['’]""")
_SESLI = re.compile("[aeıioöuüâîû]")


_EK = {
    "salahiyetleri": "yetkileri", "salahiyetli": "yetkili",
    "salahiyetlidir": "yetkilidir", "mukaveleleri": "sözleşmeleri",
    "her nevi": "her türlü", "ittihaz edebilir": "alabilir",
    "yalnız başlarına": "tek başlarına", "sürekli olarak": "sürekli",
    "edilmemiş ise": "edilmemişse", "gösterebilirler": "gösterebilir",
    "yahut": "ya da", "herhangi bir suretle": "herhangi bir yolla",
    "dikkate alınmak suretiyle": "dikkate alınarak",
    "sınırlanmış ise": "sınırlanmışsa", "başvurulmaksızın": "başvurulmadan",
    "hareket etmek suretiyle": "davranarak", "almak suretiyle": "alarak",
    "tam olarak": "bütünüyle", "çok güç olan": "çok zor olan",
    "hukuka aykırı olarak ve": "hukuka aykırı ve",
}
_GENIS = {**_KARSILIK, **_EK}
_GENIS_DESEN = re.compile(r"(?<![\w'’\-])(?:" + "|".join(
    re.escape(x) for x in sorted(_GENIS, key=len, reverse=True)) + r")(?![\w'’\-])")


def adaylar(kaynak, ek=False):
    """En çok üç farklı eşleme, birleşik ve tekli seçenekler. Alıntılara dokunma."""
    from .anlam_koruma import kucuk
    if _ALINTI.search(kaynak) or len(kaynak) > 2000:
        return
    k = kucuk(kaynak)
    if len(k) != len(kaynak):
        return
    secenek = []
    for m in (_GENIS_DESEN if ek else _DESEN).finditer(k):
        a, b = m.span()
        eski = kaynak[a:b]
        yeni = _GENIS[m[0]]
        if eski != m[0]:
            if a or eski[1:] != m[0][1:]:
                continue
            yeni = ("İ" if yeni[0] == "i" else yeni[0].upper()) + yeni[1:]
        # Bir terimin yinelendiği yerlerde çelişkili adlandırma oluşturma.
        if len(re.findall(r"\b"+re.escape(m[0])+r"\b", k)) != 1:
            continue
        secenek.append((a,b,eski,yeni))
        if len(secenek) == 3:
            break
    gruplar = [[x] for x in secenek]
    if len(secenek) > 1:
        gruplar.append(secenek)
    for grup in gruplar:
        metin = kaynak
        for a,b,_,yeni in reversed(grup):
            metin = metin[:a] + yeni + metin[b:]
        yield metin, [f"{x} → {y}" for _,_,x,y in grup]


def sec(kaynak, olc=None, ek=False):
    from .model import anlam_denetimi, anlam_uyarilari
    from .anlam_koruma import kucuk
    uygun = []
    from .son_koruma import riskler
    for metin, degisim in (adaylar(kaynak,True) if ek else adaylar(kaynak)):
        if riskler(kaynak,metin):
            continue
        if anlam_denetimi(kaynak,metin) or anlam_uyarilari(kaynak,metin):
            continue
        if sf.atesman(metin) < sf.atesman(kaynak):
            continue
        i,j,c,d = (olc or yerel_nli())(kaynak,metin)
        if not all(0 <= p <= 1 for p in (i,j,c,d)) or min(i,j) < .60 or max(c,d) >= .10:
            continue
        sonuc = satir(kaynak,metin,(i,j,c,d))
        if sonuc["kritik"] or sonuc["nli_risk"]:
            continue
        kazanc = len(_SESLI.findall(kucuk(kaynak))) - len(_SESLI.findall(kucuk(metin)))
        puan = (sonuc["anlam"] + .03*len(degisim) + .01*max(-3,min(3,kazanc)))
        uygun.append((puan,metin,degisim))
    return max(uygun,default=None)


def uygula(detaylar, olc=None, *, onceki="", sonraki=""):
    """Aynen kalan her cümle için, NLI ve kurallardan geçen bir alternatif varsa onu kullan.

    Değişen cümle komşularıyla birlikte bir kez daha ölçülür: tek başına doğru görünen değişiklik, önceki cümlenin
    terimiyle çelişebilir. Hata olursa kaynak korunur.
    """
    sonuc = list(detaylar)
    for n, x in enumerate(detaylar):
        if (x["status"] not in ("ayni", "korundu") or not x["model_output"].strip() or x["original"] != x["output"]):
            continue
        try:
            aday = sec(x["original"], olc, ek=bool(x.get("son_koruma")))
            if not aday:
                continue
            _, metin, degisim = aday
            once = [d["original"] for d in detaylar[max(0, n-1):n]]
            sonra = [d["original"] for d in detaylar[n+1:n+2]]
            if not once and onceki:
                once = [onceki]
            if not sonra and sonraki:
                sonra = [sonraki]
            if once or sonra:
                a, b = (" ".join(once + [s] + sonra) for s in (x["original"], metin))
                p = (olc or yerel_nli())(a, b)
                if len(p) != 4 or not all(0 <= v <= 1 for v in p):
                    continue
                if min(p[:2]) < .60 or max(p[2:]) >= .10 or satir(a, b, p)["kritik"]:
                    continue
            sonuc[n] = dict(x, output=metin, status="sade", alternatif=degisim,
                            model_ret=x["reason"], reason="", warnings={}, dropped=[])
        except FileNotFoundError as hata:
            logger.info("Alternatif aranmadı: %s", hata)
            return list(detaylar)
        except Exception as hata:
            logger.warning("Alternatif doğrulanamadı, kaynak korundu. %s", hata)
    return sonuc
