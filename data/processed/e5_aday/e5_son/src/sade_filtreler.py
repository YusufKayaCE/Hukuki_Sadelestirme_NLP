"""
Sadeleştirme çiftleri için ortak filtre ölçüleri (tek kaynak).

Uygulama, veri hazırlama betikleri ve Colab defterleri aynı dosyayı kullanır. Colab'a kopyalanırken `metrics.py` ve
`preprocessor.py` de aynı klasöre konur. `scripts/sade_filtreler.py` yalnız eski yollar için köprüdür.

Testler: tests/test_sade_filtreler.py
"""
import re

try:
    from .metrics import atesman_readability
except ImportError:  # Colab'da dosyalar tek klasöre kopyalanır
    from metrics import atesman_readability

_TR = str.maketrans("İIÇĞÖŞÜ", "iıçğöşü")


def kucuk(s: str) -> str:
    """Türkçe büyük/küçük harf dönüşümü (İ->i, I->ı) ile küçük harf."""
    return s.translate(_TR).lower()


# Olumsuzluk ekleri ve sözcükleri. Kaynak ile hedefte aynı sayıda olmalı (olumsuz hükmü olumluya çeviren ya da
# olumsuzluk ekleyen çıktıyı yakalamak için). Ek, bir fiil kökünün ardından gelmelidir: "mezat", "mezun" ve "mazeret"
# olumsuz değildir.
_OLUMSUZ = re.compile(
    r"\b\w+(?:maksızın|meksizin|madan|meden(?![iî])|mamış|memiş|m[ıiuü]yor|m[aı]yan|m[ei]yen|m[aı]yarak|m[ei]yerek|"
    r"m[aı]yaca[kğ]|m[ei]yece[kğ]|mayabil|meyebil|mayıp|meyip|mayınca|meyince|mayış|meyiş|(?:madı|medi)(?!r)|"
    r"(?<!\bna)maz(?!an)|mez|mamak|memek|mama|meme)\w*\b|\b\w+m[ae]s[ıi]n(?:lar|ler)?\b|"
    r"\b(?:değil|hiçbir|yasa[kğ]|aykırı|yok(?!sul|sun|la))\w*\b")
# "hükmeden", "tamamı" gibi sözcüklerde kökün son sesi olumsuzluk ekine benzer.
_BENZER_KOK = re.compile(r"\b(hük|az|zul|res)med|\btamam")
# Bunlar olumsuz ek ya da anlam taşır ama hükmü olumsuz yapmaz: "ihtilaf" yerine "anlaşmazlık" yazılabilir,
# "hiçbir kimse yapamaz" ile "kimse yapamaz" aynı hükümdür, "yapılmadan önce" ise "yapılmasından önce" demektir.
_YUKLEMSIZ = re.compile(r"\b(?:(?:uyuşmazlı|anlaşmazlı|dokunulmazlı)[kğ]|taşınmaz(?!sa)|hiçbir)\w*\b|"
                        r"\b\w+(?:madan|meden)(?=\s+(?:önce|evvel))|\byok (?=(?:ol|et|ed)\w)")


def olumsuz(s: str) -> int:
    """Metindeki olumsuzluk ifadesi sayısı."""
    return len(_OLUMSUZ.findall(_BENZER_KOK.sub(lambda m: m[1] + "met" if m[1] else "tüm", kucuk(s))))


def olumsuzluk_farkli(kaynak: str, hedef: str) -> bool:
    """Olumsuzluk sayısı, hükmü olumsuz yapmayan sözcükler sayılsa da sayılmasa da farklıysa True."""
    return (olumsuz(kaynak) != olumsuz(hedef) and
            olumsuz(_YUKLEMSIZ.sub(" ", kucuk(kaynak))) != olumsuz(_YUKLEMSIZ.sub(" ", kucuk(hedef))))


_KELIME = re.compile(r"\w+")
# Madde/fıkra/bent atıfları: sadeleştirmede aynen kalması gereken, kopya sayılmaması gereken token'lar
_ATIF = re.compile(r"^(?:\d+|madde\w*|fıkra\w*|bent\w*|bend\w*|"
                   r"inci|ıncı|uncu|üncü|nci|ncı|ncu|ncü|"
                   r"(?:bir|iki|üç|dörd|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|elli)(?:inci|nci|üncü|ncü|ıncı|ncı|uncu|ncu)\w*)$")
# Bent harfi: "(a)" ya da satır/söz başında "b)". Tek harfli sözcükler ("o" zamiri) içerik sayılır.
_BENT_HARFI = re.compile(r"\([a-zçğıöşü]\)|(?:^|(?<=\s))[a-zçğıöşü]\)")


def _icerik_sozcukleri(s: str) -> list:
    return [w for w in _KELIME.findall(_BENT_HARFI.sub(" ", kucuk(s))) if not _ATIF.match(w)]


def kopya_orani(kaynak: str, hedef: str) -> float:
    """Hedefin atıf dışı sözcüklerinden kaynakta aynen geçenlerin oranı."""
    k = set(_icerik_sozcukleri(kaynak))
    h = _icerik_sozcukleri(hedef)
    return sum(w in k for w in h) / len(h) if h else 0.0


_BIRLER = {"bir": 1, "iki": 2, "üç": 3, "dört": 4, "beş": 5, "altı": 6, "yedi": 7, "sekiz": 8, "dokuz": 9}
_ONLAR = {"on": 10, "yirmi": 20, "otuz": 30, "kırk": 40, "elli": 50, "altmış": 60, "yetmiş": 70, "seksen": 80,
          "doksan": 90}
_CARPANLAR = {"yüz": 100, "bin": 1000, "milyon": 10**6, "milyar": 10**9}
_BICIMBIRIM = sorted({**_BIRLER, **_ONLAR, **_CARPANLAR}, key=len, reverse=True)
_SIRA_KESIR = {"birinci": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5, "altıncı": 6, "yedinci": 7,
               "sekizinci": 8, "dokuzuncu": 9, "onuncu": 10,
               "yarısı": "1/2", "yarı": "1/2", "üçte": "1/3", "dörtte": "1/4"}
_RAKAM = re.compile(r"\d+(?:[.,]\d+)*")


def _bicimbirimler(sozcuk: str, ek_serbest: bool = False):
    """Sözcüğü sayı biçimbirimlerine ayırır ("onbeş" -> [on, beş]); ayrılamıyorsa None.
    ek_serbest: sondaki eki kabul et ("yüzde ikisine" -> [iki])."""
    parca, i = [], 0
    while i < len(sozcuk):
        b = next((m for m in _BICIMBIRIM if sozcuk.startswith(m, i)), None)
        if b is None:
            return parca if ek_serbest and parca else None
        parca.append(b)
        i += len(b)
    return parca


def _deger(parcalar: list) -> int:
    toplam = simdiki = 0
    for p in parcalar:
        if p == "yüz":
            simdiki = (simdiki or 1) * 100
        elif p in _CARPANLAR:
            toplam += (simdiki or 1) * _CARPANLAR[p]
            simdiki = 0
        else:
            simdiki += _BIRLER.get(p) or _ONLAR[p]
    return toplam + simdiki


def sayilar(s: str) -> list:
    """Metindeki farklı sayılar (rakam ya da sözcük), sıralı ve normalleştirilmiş.
    Bitişik/ayrık yazım ("onbeş", "on beş", "15") aynı sayıdır; tekrar sayılmaz (küme karşılaştırması).
    Tek başına "bir" belirsizlik sıfatı olarak çok yaygın olduğu için sayılmaz."""
    bulunan, grup = set(), []

    def kapat():
        if grup and grup != [["bir"]]:
            if grup[0] == ["bir"] and len(grup) > 1 and grup[1][0] not in _CARPANLAR:
                grup.pop(0)   # "bir on gün" gibi: baştaki "bir" belirsizlik sıfatı
            bulunan.add(str(_deger([p for g in grup for p in g])))
        grup.clear()

    sozcukler = re.findall(r"\d+(?:[.,]\d+)*|\w+|[^\w\s]", kucuk(s))
    for i, w in enumerate(sozcukler):
        if _RAKAM.fullmatch(w):
            kapat()
            bulunan.add(w.replace(".", "").replace(",", ""))
            continue
        if w in _SIRA_KESIR:
            kapat()
            bulunan.add(str(_SIRA_KESIR[w]))
            continue
        p = _bicimbirimler(w, ek_serbest=i > 0 and sozcukler[i - 1] == "yüzde")
        if p and not (w == "yüz" and i + 1 < len(sozcukler) and sozcukler[i + 1] == "de"):
            grup.append(p)
            if len(p) and not _bicimbirimler(w):   # ekli sözcük ("ikisine") grubu kapatır
                kapat()
            continue
        kapat()
    kapat()
    return sorted(bulunan)


def icerik_korunumu(kaynak: str, hedef: str) -> float:
    """Kaynaktaki uzun sözcüklerin (ilk 5 harf, kök yaklaşımı) hedefte bulunma oranı."""
    kok = lambda t: {w[:5] for w in _KELIME.findall(kucuk(t)) if len(w) >= 5}
    k, h = kok(kaynak), kok(hedef)
    return len(k & h) / max(1, len(k))




def atesman(t: str) -> float:
    """Ateşman okunabilirlik puanı (yüksek = kolay). Hesap `metrics.atesman_readability` içindedir."""
    return atesman_readability(t)["score"]


# Spec S26: hukuk terimleri sadeleştirmede aynen kalır (açıklama eklenmez). Kaynakta geçen terim hedefte
# de geçmelidir. Desenler kök düzeyinde: çekim ekleri ve ünsüz yumuşaması (zilyet -> zilyedi) serbest.
# "hapis hakk" yalnızca hapis hakkı terimini yakalar; "hapis cezası" bu kurala girmez.
HUKUK_TERIMLERI = {
    "intifa": r"\bintifa", "işgören": r"\biş ?gören", "muaccel": r"\bmuaccel",
    "yeniden finansman": r"\byeniden finansman", "altsoy": r"\balt ?soy", "üstsoy": r"\büst ?soy",
    "zilyet": r"\bzily[ae]", "garame": r"\bgarame", "ehliyet": r"\behliyet",
    "hapis hakkı": r"\bhapis hakk", "istinaf": r"\bistinaf",
    # S32 (kalite denetimi v3). "ayni" (aynî, ayın olarak) "aynı" (özdeş) ile karışmaz: ı/i farklı.
    # Borçlu temerrüdü "gecikme" olabilir (S26 izinli); alacaklının temerrüdü ayrı kurumdur.
    # Karşılıklar kalite denetiminde doğru sayıldı: sağlararası ~ "sağlığında", itibarî değer ~ "nominal değer".
    "sağlararası": r"\bsağlar ?arası|\bsağlığında", "itibari": r"\bitibar[iî]\b|\bnominal", "ayni": r"\bayn[iî]\b",
    "alacaklının temerrüdü": r"\balacaklı(?:nın)? temerrüd",
    # Aşama 1 üretici denetimi (2026-11-26). (kaynak deseni, hedef deseni): karşılık yalnız hedefte aranır.
    # resen ~ kendiliğinden ("hemen" hata; "doğrudan" kaynaktaki "doğrudan dava" ile karıştığı için kabul edilmez),
    # terkin ~ silme,
    # zımni ~ örtülü/üstü kapalı ("gizli" hata), "haksız bir fiil" ("haksız bir şey" hata).
    "haksız fiil": r"\bhaksız (?:bir )?fiil",
    "zımni": (r"\bzımn[iî]", r"\bzımn[iî]|\börtülü|\büstü kapalı"),
    "resen": (r"\bre'?s[ei]n\b", r"\bre'?s[ei]n\b|\bkendiliğinden"),
    "terkin": (r"\bterkin", r"\bterkin|\bsilin|\bsilme"),
}
_TERIM = {ad: tuple(re.compile(x) for x in ((d, d) if isinstance(d, str) else d))
          for ad, d in HUKUK_TERIMLERI.items()}


def terim_kaybi(kaynak: str, hedef: str) -> list:
    """Kaynakta geçip hedefte (karşılığıyla da) geçmeyen hukuk terimleri (boş liste = terimler korunmuş).
    HUKUK_TERIMLERI değeri tek desen (kaynak ve hedef için aynı) ya da (kaynak deseni, hedef deseni)."""
    k, h = kucuk(kaynak), kucuk(hedef)
    return [ad for ad, (dk, dh) in _TERIM.items() if dk.search(k) and not dh.search(h)]


# Spec S32: kip korunumu.
# (1) İzin ("-ebilir": yapabilir, isteyebilir) kaynakta varsa hedefte izin ya da izin karşılığı (hakkı, yetkili,
#     mümkün, serbest) bulunmalı; "ifa edilebilir" -> "ödenir" izni zorunluluğa çevirir.
# (2) Zorunluluğun olumsuzu ("zorunda değildir", "gerekmez") sayısı aynı kalmalı: "açıklamamakla yükümlüdür" ->
#     "açıklamak zorunda değildir" olumsuzluk sayısını korur ama anlamı tersine çevirir.
# Yalnızca yüklem biçimi: "-ebilir(ler)" ardından yan cümle/cümle sonu gelirse ya da "-ebilirse". Sıfat/isim
# biçimleri ("doğurabilecek şekilde", "yapılabilmesi", "açıkça görülebilir bir yer") kip bildirmez; denetimde
# yanlış ret üretiyordu.
_IZIN = re.compile(r"\b\w+[ae]bilir(?:ler)?\b(?=\s*(?:[.,;:)!]|$|ve\b|veya\b|ya\b|ancak\b|fakat\b|ise\b))"
                   r"|\b\w+[ae]bilirse\w*")
_IZIN_KARSILIGI = re.compile(r"\b(?:hak(?:kı|kına|kını|kının)|yetki\w*|mümkün\w*|serbest\w*|ihtimal\w*|olası\w*)\b")
_ZORUNLULUK_OLUMSUZU = re.compile(r"\b(?:zorunda|yükümlü|mecbur|zorunlu)\w*\s+değil|\bgerek(?:mez|memekte)")


def kip_kaybi(kaynak: str, hedef: str) -> list:
    """Kaynaktaki kipin (izin, zorunluluğun olumsuzu) hedefte bozulduğu durumlar (boş liste = korunmuş)."""
    k, h = kucuk(kaynak), kucuk(hedef)
    sorun = []
    if _IZIN.search(k) and not (_IZIN.search(h) or _IZIN_KARSILIGI.search(h)):
        sorun.append("izin")
    if len(_ZORUNLULUK_OLUMSUZU.findall(k)) != len(_ZORUNLULUK_OLUMSUZU.findall(h)):
        sorun.append("zorunluluk_olumsuzu")
    # Ters yön (Aşama 1, 2026-11-26): "davet eder" -> "davet edebilir" gibi kesin hükmün izne dönmesi.
    # Kaynakta hiçbir -ebil biçimi ya da izin karşılığı yoksa hedefte çekimli izin kipi olmamalı.
    if _IZIN.search(h) and not re.search(r"[ae]bil", k) and not _IZIN_KARSILIGI.search(k):
        sorun.append("izin_eklenmesi")
    return sorun


# Spec S32: kapsam sözcükleri. Kaynakta geçen (kaynak deseni) hedefte kendisi ya da izinli karşılığıyla
# (hedef deseni) bulunmalı; "lehine" düşünce hükmün kimin yararına olduğu belirsizleşir.
KAPSAM_SOZCUKLERI = {
    "lehine": (r"\bleh(?:ine|inde|te)\b", r"\bleh(?:ine|inde|te)\b|\byararına"),
    # "borçlu aleyhine takip" ~ "borçluya karşı takip" denetimde doğru sayıldı
    "aleyhine": (r"\baleyh(?:ine|inde|te)\b", r"\baleyh(?:ine|inde|te)\b|\bzararına|\bkarşı\b"),
    "yalnız": (r"\byalnız(?:ca)?\b|\bsadece\b", r"\byalnız(?:ca)?\b|\bsadece\b"),
    "en az": (r"\ben az\b|\basgari\b", r"\ben az\b|\basgari\b|\ben düşük"),
    "en çok": (r"\ben (?:çok|fazla)\b|\bazami\b", r"\ben (?:çok|fazla)\b|\bazami\b|\ben yüksek"),
    "hariç": (r"\bhariç|\bmüstesna", r"\bhariç|\bmüstesna|\bdışında|\bistisna"),
    "dahil": (r"\bd[aâ]hil\b", r"\bd[aâ]hil\b|\biçinde\b|\bkapsar"),
    "kısmen": (r"\bkısmen\b", r"\bkısmen\b|\bbir kısm"),
    "tamamen": (r"\btamamen\b|\btümüyle\b|\bbütünüyle\b", r"\btamamen\b|\btümüyle\b|\bbütünüyle\b|\btamamı|\btümü"),
    # Aşama 1 (2026-11-26): kısıtlayıcı "ancak" (= yalnızca bu koşulla) düşünce tek koşul yeter koşula döner
    # ("taşınırlar, ancak zilyetliğin devriyle rehnedilebilir"). Cümle başı ve "ancak," bağlaçtır (= fakat),
    # sayılmaz; bağlaç anlamındaki cümle içi "ancak" için hedefte ama/fakat kabul edilir. "X için Y gerekir/şarttır"
    # kısıtı koruyan geçerli bir yeniden yazımdır; sıfat "gerekli" (ör. "gerekli olan miktar") karşılık değildir.
    "ancak": (r"(?<![.;:]\s)(?<!^)\bancak\b(?!\s*,)",
              r"\bancak\b|\byalnız|\bsadece\b|\bbir tek\b|\bama\b|\bfakat\b|\bgerek(?:ir|mektedir)\b|\bşart(?:tır|ıyla)\b|\bkoşuluyla\b"),
}
_KAPSAM = {ad: (re.compile(k), re.compile(h)) for ad, (k, h) in KAPSAM_SOZCUKLERI.items()}


def kapsam_kaybi(kaynak: str, hedef: str) -> list:
    """Kaynakta geçip hedefte (karşılığıyla da) geçmeyen kapsam sözcükleri (boş liste = korunmuş)."""
    k, h = kucuk(kaynak), kucuk(hedef)
    return [ad for ad, (dk, dh) in _KAPSAM.items() if dk.search(k) and not dh.search(h)]


_META = re.compile(r"(?:^|\s)(?:sadeleştiril\w*|açıklama:|not:|kanun metni|işte\b|metin:|[ab]:)|[*#\n]", re.I)

# kontrol() ret nedenleri ("" = geçti)
RET_BICIM = "bicim"
RET_SAYI = "sayi"
RET_OLUMSUZLUK = "olumsuzluk"
RET_TERIM = "terim"
RET_KIP = "kip"
RET_KAPSAM = "kapsam"
RET_UZUNLUK = "uzunluk"
RET_KOPYA = "kopya"
RET_ICERIK = "icerik"
RET_OKUNABILIRLIK = "okunabilirlik"
# Anlamı ya da biçimi bozan retler: insan onaylı test setinde bilinçli onay ister
ANLAM_RISKI_RETLERI = (RET_BICIM, RET_SAYI, RET_OLUMSUZLUK)

# Eşikler: spec S13 + S25
MAX_KOPYA = 0.80   # 0,70'ten yükseltildi (2026-11-23): sürüm 3 adaylarının medyan kopya oranı 0,76; %67'si kopyadan kalıyordu
MIN_ATESMAN_KAZANCI = 3.0
UZUNLUK_ARALIGI = (0.5, 1.4)
MIN_ICERIK = 0.30


def kontrol(kaynak: str, hedef: str) -> str:
    """Boş string = geçti; değilse ilk başarısız kuralın adı (RET_* sabitleri)."""
    if not hedef or not hedef.endswith((".", "!")) or _META.search(hedef):
        return RET_BICIM
    if sayilar(kaynak) != sayilar(hedef):
        return RET_SAYI
    if olumsuzluk_farkli(kaynak, hedef):
        return RET_OLUMSUZLUK
    if terim_kaybi(kaynak, hedef):
        return RET_TERIM
    if kip_kaybi(kaynak, hedef):
        return RET_KIP
    if kapsam_kaybi(kaynak, hedef):
        return RET_KAPSAM
    oran = len(hedef.split()) / max(1, len(kaynak.split()))
    if not (UZUNLUK_ARALIGI[0] <= oran <= UZUNLUK_ARALIGI[1]):
        return RET_UZUNLUK
    if kopya_orani(kaynak, hedef) > MAX_KOPYA:
        return RET_KOPYA
    if icerik_korunumu(kaynak, hedef) < MIN_ICERIK:
        return RET_ICERIK
    if atesman(hedef) - atesman(kaynak) < MIN_ATESMAN_KAZANCI:
        return RET_OKUNABILIRLIK
    return ""
