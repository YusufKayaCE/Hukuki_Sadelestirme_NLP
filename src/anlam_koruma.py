"""Uygulama çıktısı için yapısal kontroller. Eğitimdeki filtre eşiklerini değiştirmez."""
from collections import Counter
import re

if __package__:
    from .sade_filtreler import kucuk, sayilar, olumsuz, olumsuzluk_farkli, kapsam_kaybi as _temel_kapsam
else:  # src/model.py doğrudan yüklendiğinde scripts dizini arama yolundadır.
    from sade_filtreler import kucuk, sayilar, olumsuz, olumsuzluk_farkli, kapsam_kaybi as _temel_kapsam


def kapsam_kaybi(kaynak, hedef):
    """Dondurulmuş eğitim filtresini değiştirmeden sınır yazımlarını eşleştir."""
    def duzelt(s):
        return re.sub(r"\b(azam|asgar)î\b", r"\1i", kucuk(s))
    return _temel_kapsam(duzelt(kaynak), duzelt(hedef))


_BENT = re.compile(r"(?<!\w)(?:\(\s*)?([a-zçğıöşü]|\d+)\s*\)")
_NOKTALI_BENT = re.compile(r"(?:^|[;:,\n])\s*(\d+|[a-zçğıöşü])\.(?=\s)")


def _bent_isaretleri(metin: str) -> list:
    # Tek başına "15. madde" gibi bir atfı liste olarak yorumlama.
    isaretler = list(_BENT.finditer(metin))
    noktali = list(_NOKTALI_BENT.finditer(metin))
    if len(noktali) >= 2:
        isaretler = sorted(isaretler + noktali, key=lambda m: m.start())
    return isaretler


def etiketleri_koru(kaynak, aday):
    """Yalnız eşleşmiş etiketlerin yazımını kaynaktan al. Eksik etiketi uydurma."""
    once = list(_BENT.finditer(kucuk(kaynak)))
    sonra = list(_BENT.finditer(kucuk(aday)))
    if not once or [x[1] for x in once] != [x[1] for x in sonra]:
        return aday
    parcalar, son = [], 0
    for a,b in zip(once, sonra):
        parcalar.extend((aday[son:b.start()], kaynak[a.start():a.end()]))
        son = b.end()
    return "".join(parcalar) + aday[son:]


def _bentler(metin: str) -> list:
    isaretler = _bent_isaretleri(metin)
    sonuc = []
    for i, m in enumerate(isaretler):
        son = isaretler[i + 1].start() if i + 1 < len(isaretler) else len(metin)
        # Etiket kalmış ama içerik tamamen düşmüşse bunu da fark et.
        dolu = bool(re.search(r"\w", metin[m.end():son]))
        sonuc.append((m[1], dolu))
    return sonuc


_YURT_DISI = re.compile(r"\b(?:yurt ?dışında|yabancı (?:bir )?(?:ülke(?:ler)?de|memleket(?:te|lerde)))(?:ki\w*)?\b")
_ISTISNALAR = {
    "dışlama": re.compile(r"\b(?:hariç\w*|müstesna\w*|(?<!\byurt )dışında\w*|istisna(?:dır|lar\w*|sı\w*)?"
                          r"(?!\s+(?:dışında|hariç)))\b"),
    "saklı hüküm": re.compile(r"\b(?:saklı(?:dır|dırlar|\s+kal\w*|\s+olmak üzere)|(?:hükümler|kurallar)[ıi]? (?:geçerli kalır|geçerliliğini korur))\b"),
    "aksi": re.compile(r"\b(?:(?:aksi|tersi)(?:ne|ni|nin)?|başka yönde|başka türlü(?= karar))\b"),
    "olumsuz koşul": re.compile(
        r"\b(?:yoksa|yokluğu h[aâ]linde(?! uygulanacak)|değil(?:se| ise)|\w+(?:madıkça|medikçe|maz(?:lar)?(?:sa| ise)|mez(?:ler)?(?:se| ise)|m[ıiuü]yorsa|"
        r"(?:mamış|memiş)(?:sa|se|\s+ise|larsa|lerse|\s+olması\s+(?:şartıyla|koşuluyla|h[aâ]linde|durumunda)|\s+oldukları takdirde|\s+bulunuyorsa)|"
        r"(?:madığında|mediğinde)|(?:madığı|mediği|maması|memesi|mamaları|memeleri|mayan|meyen)\s+"
        r"(?:tak[dt]irde|h[âa]l(?:in)?de|h[âa]llerde|durum(?:un)?da|durumlarda|sürece|zaman|anda|üzerine)))\b"
    ),
}


_ONDALIK = re.compile(r"\b\d+(?:[.,]\d+)+\b")


# Tarihleri sayı kümesinden ayır. 01.02.2020 ile 1 Şubat 2020 eşdeğerdir,
# ancak gün ve ayın yer değiştirmesi aynı rakam kümesini üretir.
_AYLAR = "ocak şubat mart nisan mayıs haziran temmuz ağustos eylül ekim kasım aralık".split()
_TARIH = re.compile(
    r"(?<![\w./-])(?:(\d{1,2})([./-])(\d{1,2})\2(\d{4})|"
    r"(\d{1,2})\s+(" + "|".join(_AYLAR) + r")\s+(\d{4})|"
    r"(\d{4})-(\d{2})-(\d{2}))(?!\w|[./-]\d)")
_TARIH_YON = re.compile(
    r"(?:['’](?:den|dan|ten|tan|a|e|ya|ye))?\s+(?:tarih\w*\s+|gün\w*\s+)?"
    r"(önce|evvel|sonra|itibaren|başlayarak|kadar|dek)\b")


def _tarihler(s):
    sonuc = []
    for m in _TARIH.finditer(s):
        if m[1]:
            gun, ay, yil = m[1], int(m[3]), m[4]
        elif m[5]:
            gun, ay, yil = m[5], _AYLAR.index(m[6])+1, m[7]
        else:
            gun, ay, yil = m[10], int(m[9]), m[8]
        yon = _TARIH_YON.match(s, m.end())
        yon = yon[1] if yon else ""
        sonuc.append((int(yil), ay, int(gun), {"evvel":"önce","dek":"kadar","başlayarak":"itibaren"}.get(yon,yon)))
    return sonuc


def _ondaliklar(metin: str) -> Counter:
    # sayilar() ayırıcıları kaldırdığı için 1,5 ile 15 aynı görünebilir.
    degerler = Counter()
    for s in _ONDALIK.findall(_TARIH.sub(" ", metin)):
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
            continue  # Türkçe binlik gruplama
        degerler[s.replace(".", "") if "," in s else s.replace(".", ",")] += 1
    return degerler


_BIRIM = r"iş\s*gün|gün|hafta|ay|yıl|sene|saat|dakika|saniye"
_SURE = re.compile(
    rf"\b(?P<birim>{_BIRIM})"
    r"(?P<ek>[üuıi]|s[ıi]|y?[ae]|[dt][ae]n?|l[üiıu]k(?:t[üiıu]r)?|[dt][üiıu]r|"
    r"[üıi]n(?:[ae]|d[ae]n?)|üdür|üdürler|ıdır|idir)?\b"
)
_TOKEN = re.compile(r"\d+(?:[.,]\d+)*|\w+|[^\w\s]")
_SINIR = re.compile(r"\b(en az|en çok|en fazla|en geç|en erken|asgar[iî]|azam[iî])\s*$")
_YON = re.compile(r"\s+(?:geçtikten\s+)?(önce\w*|evvel\w*|sonra\w*|içinde|içerisinde|boyunca|süreyle|kadar|dek)\b")
_TEK_BIRIM = re.compile(r"(?<![\w.,])1(?=\s+" + _SURE.pattern + r")")


def sayilar_degisti(kaynak: str, cikti: str) -> bool:
    """'bir' genel sayı filtresinde atlanır. Süre olarak 1 ile eşdeğerliğini ayrıca denetle."""
    # Yalnız tanınan süre birimleri önünde dönüşüm yap. Birim ve adet _sureler'de ayrıca sınanır.
    def duzelt(s):
        s = _TARIH.sub(" ", kucuk(s))
        s = re.sub(r"\bilk(?=\s+(?:derece|fıkra|bent|bend|madde|aşama))", "birinci", s)
        return sayilar(_TEK_BIRIM.sub("bir", s))
    return (_tarihler(kucuk(kaynak)) != _tarihler(kucuk(cikti))
            or duzelt(kaynak) != duzelt(cikti))


_ORTAK_SURE = re.compile(
    r"\b((?:itibaren|başlayarak) (?:bir|1))(?= ve her (?:h[aâ]lde|durumda) "
    r"(?:\w+ ){1,6}(?:itibaren|başlayarak) (?:\d+|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on) "
    r"(yıl|ay|hafta|gün) içinde\b)")


def _sureler(metin: str) -> list:
    """Sayı ve birim eşleşmesini, tekrarları, sınırı ve zaman yönünü koru."""
    metin = sinir_yazimi(metin)
    metin = _TARIH.sub(" tarih ", metin)
    # “... itibaren bir ve her hâlde ... itibaren on yıl içinde”:
    # ilk sayının ortak birimini yalnız iki açık başlangıç varsa tamamla.
    metin = _ORTAK_SURE.sub(r"\1 \2", metin)
    # “İki yılın ve ... on yılın geçmesiyle” iki ayrı süre içerir.
    metin = re.sub(r"\b(ay|yıl)ın(?=\s+(?:geçmesi\w*|ve her h[aâ]lde)\b)", r"\1", metin)
    sonuc = []
    for m in _SURE.finditer(metin):
        # Birimin hemen solundaki sayı sözcükleri. "on beş" ve "onbeş" aynı.
        sol = metin[max(0, m.start() - 90):m.start()]
        parcalar = []
        for w in reversed(list(_TOKEN.finditer(sol))):
            if w[0] != "bir" and not sayilar(w[0]):
                break
            parcalar.insert(0, w[0])
            bas = w.start()
        if not parcalar:
            continue
        sayi = sayilar(" ".join(parcalar)) or ["1"]
        birim = re.sub(r"\s+", "", m["birim"])
        if birim == "sene":
            birim = "yıl"
        sinir = _SINIR.search(sol[:bas])
        sinir = sinir[1].replace("î","i") if sinir else ""
        sinir = {"asgari": "en az", "azami": "en çok", "en fazla": "en çok"}.get(sinir, sinir)
        yon = _YON.match(metin, m.end())
        yon = yon[1] if yon else ""
        if yon.startswith(("önce", "evvel")):
            yon = "önce"
        elif yon.startswith("sonra"):
            yon = "sonra"
        elif yon in ("içinde", "içerisinde") or (m["ek"] or "").endswith(("da", "de", "ta", "te")):
            yon = "içinde"
        elif yon in ("boyunca", "süreyle"):
            yon = "boyunca"
        elif yon == "dek":
            yon = "kadar"
        if re.search(r"\bher (?:defasında|seferinde|uzatma)\s*$",sol[:bas]):
            sinir = "her işlem " + sinir
        sonuc.append((sayi, birim, sinir, yon))
    # Tek işlem için sınır ayrı cümleye taşınabilir. Toplam süreyle
    # değerleri yer değiştirirse işaretli süreler yine eşleşmeyecektir.
    sonuc.sort(key=lambda x: x[2].startswith("her işlem "))
    return sonuc


# Yalnız tanımlı taraf adları ve çekimler. Sözcük sırasını özne göstergesi sayma.
_TARAFLAR = (
    ("kiracı", "kiraya veren"), ("alacaklı", "borçlu"), ("satıcı", "alıcı"),
    ("davacı", "davalı"), ("işveren", "işçi"), ("sanık", "mağdur"),
    ("tüketici", "sağlayıcı"),
)
_TARAF = re.compile(
    r"\b(" + "|".join(ad for cift in _TARAFLAR for ad in cift) +
    r"|kiralayan|sanığ)(?:lar|ler)?(ya|ye|a|e|yı|yi|yu|yü|ı|i|u|ü|nın|nin|nun|nün|ın|in|un|ün|"
    r"dan|den|tan|ten|da|de|ta|te|yla|yle|la|le)?\b"
)


def _taraflar(metin: str) -> dict:
    roller = {}
    for m in _TARAF.finditer(metin):
        ad = {"kiralayan": "kiraya veren", "sanığ": "sanık"}.get(m[1], m[1])
        ek = m[2] or ""
        if ek in ("ya", "ye", "a", "e"):
            rol = "yönelme"
        elif ek in ("dan", "den", "tan", "ten"):
            rol = "ayrılma"
        elif not ek:
            rol = "yalın"
        else:
            rol = "diğer"
        roller.setdefault(ad, set()).add(rol)
    return roller


def taraf_kontrolu(kaynak: str, cikti: str) -> tuple:
    """Kesin karşıt taraf değişimi için ret, diğer ad değişimleri için inceleme uyarısı."""
    eski, yeni = _taraflar(kucuk(kaynak)), _taraflar(kucuk(cikti))
    for a, b in _TARAFLAR:
        once, sonra = {a, b} & eski.keys(), {a, b} & yeni.keys()
        if len(once) == len(sonra) == 1 and once != sonra:
            return "taraf değişti", []
    for ad in eski.keys() & yeni.keys():
        if (eski[ad] != yeni[ad] and len(eski[ad]) == len(yeni[ad]) == 1
                and "diğer" not in eski[ad] | yeni[ad]):
            return "tarafın cümledeki rolü değişti", []
    return "", sorted(eski.keys() ^ yeni.keys())


# Sadece aynı nesneyle kurulan “ipotekten başka / ipotek dışında” gibi
# dönüşümleri tanı. Farklı bir istisnanın düşmesini sayı farkı gizlememeli.
_BASKA = re.compile(r"\b(senet|ipotek|bildirimi|akçe)(?:ten|nden|den) başka\b")
_NESNE_DISINDA = re.compile(r"\b(senet|ipotek|bildirimi|akçe) (?:dışında|hariç)\b")


def _istisna_metni(s):
    return _BASKA.sub(r"\1 dışında", s)


def _rucu_esdeger(k, h):
    desen = _ISTISNALAR["saklı hüküm"]
    return (len(desen.findall(k)) == 1 and not desen.search(h)
            and "rücu hakkı saklıdır" in k and bool(re.search(r"\brücu hakkını korur(?:lar)?\b", h)))


def _ortak_kosul(k, h, eski, yeni):
    # “... edilmediği veya ... açmadığı takdirde” iki olumsuz koşul
    # içerir. Açılımda her iki fiilin de olumsuz kaldığını doğrula.
    if eski != 1 or yeni != 2:
        return False
    k, h = (re.sub(r"\bel (?=konul)", "el", s) for s in (k, h))
    m = re.search(r"\b(\w+?)(?:madığı|mediği) (?:veya|ya da) (?:\w+ ){1,8}?"
                  r"(\w+?)(?:madığı|mediği) (?:takdirde|h[aâ]llerde)\b", k)
    if not m:
        return False

    def olumsuz_kok(kok):
        return re.escape(kok) + r"(?:madığında|mediğinde|mazsa|mezse)"

    return bool(re.search(r"\b" + olumsuz_kok(m[1]) + r" (?:veya|ya da) (?:\w+ ){1,8}?"
                          + olumsuz_kok(m[2]) + r"\b", h))


def yapisal_risk(kaynak: str, cikti: str) -> str:
    """Risk yüksekse özgün cümleye dönüş gerekçesini ver."""
    k, h = kucuk(kaynak), kucuk(cikti)
    if _bentler(k) != _bentler(h):
        return "bent işaretleri, sırası veya içeriği değişti"
    if _ondaliklar(k) != _ondaliklar(h):
        return "ondalık değer değişti"
    if _sureler(k) != _sureler(h):
        return "süre, birim veya zaman sınırı değişti"
    # Coğrafi yer bildiren “yurt dışında”yı istisna gibi sayma. Ancak
    # kaynakta yurt dışı şartı varsa hedefte de bu şartı ara.
    if len(_YURT_DISI.findall(k)) != len(_YURT_DISI.findall(h)):
        return "kapsam — yurt dışı koşulu değişti"
    dis_k, dis_h = _istisna_metni(k), _istisna_metni(h)
    if Counter(_NESNE_DISINDA.findall(dis_k)) != Counter(_NESNE_DISINDA.findall(dis_h)):
        return "istisna — dışarıda tutulan unsur değişti"
    for ad, desen in _ISTISNALAR.items():
        a, b = (dis_k, dis_h) if ad == "dışlama" else (k, h)
        eski, yeni = len(desen.findall(a)), len(desen.findall(b))
        if eski == yeni:
            continue
        if ad == "olumsuz koşul" and (_cift_olumsuz_acildi(k, h) or _ortak_kosul(k, h, eski, yeni)):
            continue
        if ad == "saklı hüküm" and _rucu_esdeger(k, h):
            continue
        return f"istisna veya koşul ifadesi değişti ({ad})"
    return taraf_kontrolu(k, h)[0]


# Yalnız uygulama ve E5 değerlendirmesi için. Eğitim kaydı eleme kurallarından ayrı.
_KORUNAN = {
    "sulh": r"\bsulh(?:u\w*|a|e|tan|ten|la|ta|un|le)?\b",
    "taksir": r"\btaksir\w*\b",
    "bilinçli taksir": r"\bbilinçli taksir\w*",
    "kast": r"\b(?:kasten|kas[ıi]tl[ıi]\w*|kast(?:ı(?:n(?:ın|dan|a|ı|da)?)?|a|la)?|kas[ıi]t)\b",
    "olası kast": r"\bolası kas(?:t|ıt)\w*",
    "kesin hüküm": r"\bkesin (?:hüküm|hükm\w+)\b",
    "özel belge": r"\bözel belge\w*",
    "resmî belge": r"\bresm[iî] belge\w*",
    "deniz alacağı": r"\bdeniz alaca[kğ]\w*",
    "aynı işveren": r"\baynı işveren\w*",
    "ispat": r"\b(?:ispat\w*|kanıt\w*|isbat\w*)\b",
    "ilam": r"\bil[aâ]m\w*",
    "kovuşturma": r"\bkovuşturma\w*",
    "hapis cezası": r"\b(?:hapis(?:le|ten|te)?|haps[ie]\w*)\b(?! hakk)",
    "adlî para cezası": r"\badl[iî] para ceza\w*",
    "idarî para cezası": r"\bidar[iî] para ceza\w*",
    "müebbet": r"\b(?:müebbet\w*|ömür boyu(?:nca)?(?=\s+(?:hapis|haps|ceza)))\b",
    "ağırlaştırılmış müebbet": r"\bağırlaştırılmış (?:müebbet\w*|ömür boyu(?:nca)?(?=\s+(?:hapis|haps|ceza)))\b",
    "şerh": r"\bşerh\w*",
    "şikâyet koşulu": r"\b(?:şik[aâ]yet\w* (?:üzerine|koşuluyla|şartıyla|h[aâ]linde|bağlı\w*)|şik[aâ]yet (?:edilirse|ederse)|şik[aâ]yetçi olursa)\b",
}
_ACIL = re.compile(r"\b(?:derh[aâ]l|hemen|gecikmeksizin|gecikmeden|gecikme olmaksızın|vakit (?:kaybetmeden|geçirmeksizin|geçirilmeden))\b")
_ODUN = re.compile(r"\b(?:(?!yasa\b|piyasa\b|kimse\b)\w+(?:sa(?:lar)?|se(?:ler)?) (?:bile|dahi|da|de)|"
                   r"rağmen|karşın|bakılmaksızın|bakmaksızın|bakılmadan)\b")
_ISTEM = re.compile(r"\b(?:(?:istem|talep|talebi|istemi|istek|isteği) "
                    r"(?:h[aâ]linde|durumunda|üzerine|olursa|varsa|edilirse)|"
                    r"istenirse|isterse|isterlerse|dilerse|isteyince|talep ederse|isteğiyle|talebiyle|istemiyle)\b")
_ISTEM_SAHIBI = re.compile(
    r"\b(h[aâ]kim|mahkeme|savcı|işveren|işçi|kiracı|borçlu|alacaklı)(?:n?[ıiuü]n)? "
    r"(?:(?:istemi|talebi|isteği)(?:yle| üzerine)|isterse|dilerse|isteyince|talep ederse)\b")
_YAPTIRIM = re.compile(r"\b(?:hapis|(?:adl[iî] |idar[iî] )?para ceza\w*)\b")
_SIRA_NO = {ad:str(i) for i,ad in enumerate(
    "ilk birinci ikinci üçüncü dördüncü beşinci altıncı yedinci sekizinci dokuzuncu onuncu".split())}
_SIRA_NO["ilk"] = "1"
_EK = r"(?:['’]?\s*[ıiuü]?nc[ıiuü]|\.)"
_NO = r"(?:\d+(?:\s*/\s*[\da-zçğıöşü]+)*(?:" + _EK + r")?|" + "|".join(_SIRA_NO) + r")"
_BAGLANTI = r"(?:\s*(?:,|[-–—])\s*|\s+(?:ve|veya|ya da|ile|il[aâ])\s+)"
_DIZI = rf"{_NO}(?:{_BAGLANTI}{_NO})*"
_ATIF = re.compile(
    rf"\b(?:(?P<dizi>{_DIZI})\s+(?P<tur>derece|fıkra|ben[td]|madde|aşama|sayılı|numaralı|hukuk daire|ceza daire)\w*"
    rf"|(?P<on>madde|md\.|m\.|fıkra|f\.)\s*(?P<no>\d+(?:/\w+)*))")
_MADDE_NO = re.compile(_NO)
_KANUN_ADI = re.compile(
    r"\b(türk ceza kanunu|ceza muhakemesi kanunu|hukuk muhakemeleri kanunu|"
    r"türk medeni kanunu|türk borçlar kanunu|türk ticaret kanunu|"
    r"tck|cmk|hmk|tmk|tbk|ttk)(?:nun|nın|na|nda|ndan|nu)?\b")
_KISALTMA = dict(zip(("türk ceza kanunu","ceza muhakemesi kanunu","hukuk muhakemeleri kanunu",
                       "türk medeni kanunu","türk borçlar kanunu","türk ticaret kanunu"),
                      ("tck","cmk","hmk","tmk","tbk","ttk")))


def _sira_atiflari(s):
    # Her numarayı ilgili türle bağla. Liste, aralık ve tekrar ayrımını koru.
    sonuc = []
    s = _TARIH.sub(" ", s)
    s = re.sub(r"\b(tck|cmk|hmk|tmk|tbk|ttk)\s+(?=\d+(?:/\d+)?(?!\d|\s*(?:\.|['’]?[ıiuü]?nc[ıiuü])?\s+madde))",
               r"\1 m. ", s)
    for m in _ATIF.finditer(s):
        if m["on"]:
            ad = "fıkra" if m["on"].startswith("f") else "madde"
            dizi = m["no"]
        else:
            ad = {"bend":"bent","numaralı":"sayılı"}.get(m["tur"],m["tur"])
            dizi = m["dizi"]
        son = 0
        for n in _MADDE_NO.finditer(dizi):
            bag = dizi[son:n.start()].strip()
            if bag in ("ilâ","ila","-","–","—"):
                sonuc.append(("aralık",ad))
            elif bag in ("veya","ya da"):
                sonuc.append(("alternatif",ad))
            deger = _SIRA_NO.get(n[0], re.sub(_EK + r"$","", n[0]).replace(" ",""))
            if ad == "madde" and re.fullmatch(r"\d+/\d+", deger):
                madde, fikra = deger.split("/")
                sonuc.extend(((madde,ad),(fikra,"fıkra")))
            else:
                sonuc.append((deger,ad))
            son = n.end()
    return sonuc


_MERCI = re.compile(
    r"\b(bölge adliye mahkeme|bölge idare mahkeme|yargıtay|danıştay|"
    r"anayasa mahkeme|ilk derece mahkeme|birinci derece mahkeme|1\. derece mahkeme|"
    r"istinaf|temyiz|bam\b|bim\b)\w*")
_USUL = re.compile(r"\b(?:(ancak|sadece|yalnızca|yalnız) )?(?:(?:esas|ana) )?(?:hükümle|kararla) birlikte\b")


def _merciler(s):
    s = re.sub(r"\b1['’]?\s*i?nci derece\b","ilk derece",s)
    # Bir başvuru yolunun yanında anılan başvurucu yeni bir merci değildir.
    if "temyiz dilekçe" in s:
        s = re.sub(r"\btemyiz edenin bulunduğu\b", "başvuranın bulunduğu", s)
    adlar = {"birinci derece mahkeme":"ilk derece mahkeme","1. derece mahkeme":"ilk derece mahkeme",
             "bam":"bölge adliye mahkeme","bim":"bölge idare mahkeme"}
    # Art arda aynı merciye yapılan göndermeler tek ifadede toplanabilir.
    sonuc = []
    for m in _MERCI.finditer(s):
        ad = adlar.get(m[1], m[1])
        if not sonuc or sonuc[-1] != ad:
            sonuc.append(ad)
    return sonuc


_SAYI_SOZ = r"(?:bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on|yirmi|otuz|kırk|elli|altmış|yetmiş|seksen|doksan|yüz|bin|milyon|milyar)"
_MIKTAR = rf"(?:\d+(?:[.,]\d+)*|{_SAYI_SOZ}(?:\s*{_SAYI_SOZ}){{0,7}})"
_LIMIT = re.compile(
    rf"\b(en az|en çok|en fazla|en geç|en erken|asgar[iî]|azam[iî])\s+(?:%|yüzde\s*)?({_MIKTAR})\b")
_EK_LIMIT = re.compile(
    rf"\b({_MIKTAR})(?:['’]?(?:dan|den|tan|ten)|\s+(?:{_BIRIM}|kişi|lira|tl)(?:dan|den|tan|ten))"
    r"\s+(?:daha\s+)?(fazla|az|çok|aşağı|yukarı|kısa|uzun)\b")
_FIIL_LIMIT = re.compile(
    rf"\b({_MIKTAR})\s+(?:{_BIRIM}|kişi|lira|tl)(?:y?[ıiuü])?\s+"
    r"(geçemez|aşamaz|(?:geçmemek|aşmamak) (?:üzere|şartıyla|koşuluyla|koşulu ile|şartı ile))\b")
_TUTAR = re.compile(rf"\b({_MIKTAR})\s*(tl|türk lira\w*|lira\w*|avro\w*|euro|dolar\w*)\b")
_YUZDE = re.compile(rf"(?:%|\byüzde)\s*({_MIKTAR})\b")
_OLUSUM = re.compile(r"\b(?:oluşumun gerçekleştiği|oluştuğu|oluşum) (?:tarih|gün)\w* (?:itibaren|başlayarak)\b")
_BASLANGIC = re.compile(
    r"\b(tebliğ|bildir|tefhim|ilan|ilân|öğren|başvuru|kesinleş|yayım|yayın)"
    r"\w*(?:\s+(?:tarih|gün)\w*)?\s+"
    rf"(itibaren|başlayarak|sonra|önce|evvel|(?<=[dt][ae]n )(?={_MIKTAR}\s+(?:{_BIRIM})\s+(?:önce|evvel|sonra)\b))")


def _olaylar(s):
    s = re.sub(r"\b(tarih|gün)(ten|den) başlar\b", r"\1\2 itibaren", s)
    s = re.sub(r"\bsonra başlayarak\b", "itibaren", s)
    s = re.sub(r"\bbildirimde bulunulması tarihinden\b", "bildirimden", s)
    s = re.sub(r"\böğrendiği takdirde,? bu tarihten\b", "öğrendiği tarihten", s)
    s = re.sub(r"\byayımından(?=\s+"+_MIKTAR+r"\s+(?:"+_BIRIM+r")\s+sonra\b)", "yayımından itibaren", s)
    # “Öğrenildikten sonra üç ay geçmesi” ve “öğrenilmesinden itibaren
    # üç ayın geçmesi” aynı olaydan itibaren geçen süreyi anlatır.
    s = re.sub(r"(\b\w+dikten) sonra(?=\s+"+_MIKTAR+r"\s+(?:"+_BIRIM+r")(?:ın)?\s+geçmesi)",r"\1 itibaren",s)
    return [(ad.replace("â","a").replace("yayın","yayım"),
             {"başlayarak":"itibaren", "evvel":"önce"}.get(yon,yon)) for ad, yon in _BASLANGIC.findall(s)]


def _miktar(s):
    return tuple(sayilar(s)) or ("1",)


_OLUMSUZ_SINIR = re.compile(
    rf"\b({_MIKTAR})\s+({_BIRIM})(?:dan|den|tan|ten) (az|aşağı|kısa|fazla|çok|uzun) "
    r"olmamak (?:üzere|şartıyla|koşuluyla|koşulu ile|şartı ile)\b")
_ASAN = re.compile(rf"\b({_MIKTAR})\s+({_BIRIM})[ıiuü] aşkın\b")


def sinir_yazimi(s):
    """Olumsuz kalıp doğrudan sayısal eşiğe bağlıysa yönünü koruyarak aç."""
    return _OLUMSUZ_SINIR.sub(
        lambda m: ("en az " if m[3] in ("az","aşağı","kısa") else "en çok ") + m[1]+" "+m[2], s)


def _sinirlar(s):
    s = sinir_yazimi(s)
    s = re.sub(r"\bbirden (?:çoksa|fazlaysa)\b", "birden fazla ise", s)
    if "tek hakemli" in s:
        s = re.sub(r"(?<!birden )\bçok hakemli\b", "birden çok hakemli", s)
    ad = {"asgari":"en az","azami":"en çok","en fazla":"en çok"}
    sonuc = [(m.start(),ad.get(m[1].replace("î","i"),m[1]),_miktar(m[2])) for m in _LIMIT.finditer(s)]
    for m in _ASAN.finditer(s):
        sonuc.append((m.start(),">",_miktar(m[1])))
    for m in _EK_LIMIT.finditer(s):
        op = ">" if m[2] in ("fazla","çok","uzun","yukarı") else "<"
        if re.match(r"\s+olamaz\b",s[m.end():]):
            op = "en çok" if op == ">" else "en az"
        sonuc.append((m.start(),op,_miktar(m[1])))
    for m in _FIIL_LIMIT.finditer(s):
        sonuc.append((m.start(),"en çok",_miktar(m[1])))
    return [(op,n) for _,op,n in sorted(sonuc)]


def _tutarlar(s):
    return [(_miktar(n), "tl" if ad.startswith(("tl","lira","türk")) else
             "avro" if ad.startswith(("avro","euro")) else "dolar") for n,ad in _TUTAR.findall(s)]


def _atif_riskleri(k,h):
    if _tarihler(k) != _tarihler(h):
        yield "sayı — tarih veya tarihe bağlı zaman yönü değişti"
    def atiflar(s):
        refs = _sira_atiflari(s)
        # Mahkeme derecesini bir kanun/madde dizisinin parçası sayma.
        return ([x for x in refs if x[1] != "derece"], [x for x in refs if x[1] == "derece"])
    if atiflar(k) != atiflar(h):
        yield "sıra veya atıf değişti"
    def kanunlar(s):
        return [_KISALTMA.get(x,x) for x in _KANUN_ADI.findall(s.replace("î","i"))]
    if kanunlar(k) != kanunlar(h):
        yield "sıra — atıf yapılan kanun değişti"
    def kiyas(s):
        # İstinaf hükümlerinin temyizde kıyasen uygulanma yönü açık olmalı.
        return ("kıyas yoluyla" in s and
                re.search(r"\bistinaf(?: yolu ile|la) ilgili\b",s) and
                re.search(r"\btemyiz(?:de de| yolunda da)\b",s))
    if (_merciler(k) != _merciler(h) and not
            (kiyas(k) and kiyas(h) and sorted(_merciler(k)) == sorted(_merciler(h)) == ["istinaf","temyiz"])):
        yield "sıra — mahkeme veya kanun yolu değişti"
    if _merciler(k) and list(map(bool,_USUL.findall(k))) != list(map(bool,_USUL.findall(h))):
        yield "kapsam — hükümle birlikte başvuru şartı değişti"
    # Sınırla sayı arasında “sözleşmenin sona ermesinden” gibi bir
    # olay bulunabilir. “En geç” ifadesini “geçici” ile karıştırma.
    zaman_siniri = r"\ben (?:erken|geç)\b"
    if re.findall(zaman_siniri, k) != re.findall(zaman_siniri, h):
        yield "süre — en erken veya en geç sınırı değişti"
    if _sinirlar(k) != _sinirlar(h):
        yield "sayı — alt veya üst sınır değişti"
    if _tutarlar(k) != _tutarlar(h):
        yield "sayı — tutar veya para birimi değişti"
    if [_miktar(x) for x in _YUZDE.findall(k)] != [_miktar(x) for x in _YUZDE.findall(h)]:
        yield "sayı — yüzde değeri değişti"
    if _OLUSUM.search(k) and not _OLUSUM.search(h):
        yield "süre — oluşum tarihi kayboldu"
    if (_sureler(k) or _sureler(h)) and _olaylar(k) != _olaylar(h):
        yield "süre — başlangıç olayı değişti"


_TARAF_ADI = r"(?:işçi|işveren|alıcı|satıcı|davacı|davalı|sanık|mağdur|avukat|çocuk|üye|kiracı|tüketici|borçlu|alacaklı)"
_HARIC = re.compile(rf"\b({_TARAF_ADI})(?:lar|ler)?(?:ın|in|un|ün|nın|nin)? (?:hariç|dışında|müstesna)\b")
_OLUMSUZ_FIIL = re.compile(r"\b(\w{2,}?)(?:madı|medi|(?:mayacak|meyecek)(?:tır|tir)?|mıyor|miyor|muyor|müyor|maz|mez)(?:lar|ler)?\b")
_KISIT = {"ancak", "yalnızca", "yalnız", "sadece"}
_KOSUL = re.compile(r"\b(?:şartıyla|koşuluyla|kaydıyla|şartı ile|koşulu ile|şarttır|şartı aranır)\b")
_KOSUL_KARSILIGI = re.compile(r"\b(?:gerekir|gereklidir|h[aâ]linde|durumunda|takdirde|ise|ancak|saklı kal\w*|şartına bağlı|\w+(?:sa|se))\b")
_CEZA_DEGISIM = {
    "indirim": r"\b(?:indiri[ml]\w*|azalt\w*|düşür\w*|hafiflet\w*)",
    "artırım": r"\b(?:art[ıi]r\w*|arttır\w*|yükselt\w*|ağırlaştırıl[ıa]\w*)",
}


def _cift_olumsuz_acildi(k, h):
    """Yalnız aynı koşul ve sonuçla kurulan 'ancak ...-rsa ...-r' dönüşümünü tanı."""
    if olumsuz(k) != 2 or olumsuz(h) != 0:
        return False

    def sozcukler(s):
        return re.findall(r"\w+|[^\w\s]", re.sub(r"\byazılı (şekilde|biçimde)\b", "yazılı", s).rstrip("."))

    kaynak, hedef = sozcukler(k), sozcukler(h)
    sinir = [i for i, w in enumerate(hedef) if w in _KISIT]
    if len(sinir) != 1 or _KISIT.intersection(kaynak) or len(hedef) != len(kaynak) + 1:
        return False
    hedef.pop(sinir[0])
    kosul = [i for i, w in enumerate(kaynak) if w.endswith(("madıkça", "medikçe"))]
    if len(kosul) != 1 or sinir[0] > kosul[0] or kosul[0] >= len(kaynak) - 1:
        return False
    i = kosul[0]
    kok = re.sub(r"(madıkça|medikçe)$", "", kaynak[i])
    sonuc = re.fullmatch(r"(\w+?)m[ae]z(lar|ler)?", kaynak[-1])
    if not kok or not sonuc or not re.fullmatch(re.escape(kok) + r"[aeıiuü]?rs[ae]", hedef[i]):
        return False
    if not re.fullmatch(sonuc[1] + r"[aeıiuü]?r" + (sonuc[2] or ""), hedef[-1]):
        return False
    return kaynak[:i] == hedef[:i] and kaynak[i+1:-1] == hedef[i+1:-1]


def olumsuzluk_degisti(kaynak, cikti):
    # Gecikmeden, derhâl ve hemen aynı zaman talimatı olabilir.
    def duzelt(s):
        s = _ACIL.sub("hemen", sinir_yazimi(kucuk(s)))
        return re.sub(r"\bters düşmedikçe\b", "aykırı düşmedikçe", s)
    k, h = duzelt(kaynak), duzelt(cikti)
    return olumsuzluk_farkli(k, h) and not _cift_olumsuz_acildi(k, h)


# Aynı yaptırım farklı fiillerle ifade edilebilir. Olumsuz takdir (vermeyebilir)
# kesin cezasızlıktan ayrıdır. Sadece çekimli sonuçları sınıflandır.
_CEZA_SONUC = {
    "cezasızlık": r"ceza(?:ya|sına) (?:hükmolunmaz|hükmedilmez)|cezayı almaz|ceza(?:sı)? (?:verilmez|almaz|uygulanmaz)|cezalandırılmaz|ceza verilmesine yer yoktur|cezadan muaftır",
    "ceza": r"hapis cezası,\s+(?:\w+\s+){1,24}kişiye (?:verilir|uygulanır)|ceza(?:ya|sına) (?:hükmolunur|hükmedilir)|cezayı alır|ceza(?:sı)? (?:verilir|alır|uygulanır|kesilir)|cezalandırılır|hapis verilir",
    "takdir": r"ceza(?:ya|sına) (?:hükmolunabilir|hükmedilebilir)|cezayı alabilir|ceza(?:sı)? (?:verilebilir|alabilir|uygulanabilir)|cezalandırılabilir|hapis verilebilir",
    "ceza vermeme yetkisi": r"ceza(?:ya|sına) (?:hükmolunmayabilir|hükmedilmeyebilir)|cezayı almayabilir|ceza(?:sı)? (?:da )?verilmeyebilir|cezalandırılmayabilir",
}
_CEZA_KALIPLARI = {ad: re.compile(rf"\b(?:{p})(?:lar|ler)?\b") for ad,p in _CEZA_SONUC.items()}
_TARAF_SONUC = re.compile(
    r"\b(davacı|davalı|işçi|işveren|kiracı|kiraya veren|borçlu|alacaklı|sanık|kefil|satıcı|tüketici|alıcı)"
    r"(?:nın|nin|nun|nün|ın|in|un|ün)?\b\s*,?\s*(?:\w+\s+){0,3}?"
    r"(sorumlu (?:değildir|değil|olmadığı|olduğu)|sorumludur|ceza (?:verilmez|verilir|alır|almaz)|"
    r"(?:ödemek|başvurmak) zorundadır|öder|ödemez|ödeyebilir|ödeyemez|başvurabilir|başvuramaz)\b")
_ZORUNLU = re.compile(r"\b(?:zorundadır|yükümlüdür|mecburdur|zorunludur|şarttır|gerekmektedir|gerekir|\w+m[ae]l[ıi]d[ıi]r)(?:lar|ler)?\b")
_SERBEST = re.compile(
    r"\b(?:\w+[ae]bilir(?:ler)?(?!\s+olma)|yetkili(?:dir)?|hakkına (?:da )?sahiptir|"
    r"hakkı vardır|mümkündür|isteğe bağlıdır|ihtiyaridir|ihtiyarîdir|serbesttir)\b")
_KOSUL_FIIL = re.compile(r"\b(\w{2,}?)(m[ıiuü]yorsa|m[ae]zs[ae]|madığı|mediği)\b")


def _taraf_sonuclari(s):
    sonuclar = {}
    for m in _TARAF_SONUC.finditer(s):
        # “İşçi çalıştıran işveren” öbeğinde işçi, çalıştıran kişi değildir.
        if re.match(r"\s+çalıştıran\b", s[m.end(1):]):
            continue
        # Arada başka bir taraf varsa ilk adı ikinci fiille ilişkilendirme.
        if re.search(r"\b(?:davacı|davalı|işçi|işveren|kiracı|borçlu|alacaklı|sanık|kefil|satıcı|tüketici|alıcı)\b",s[m.end(1):m.start(2)]):
            continue
        fiil=m[2]
        tur = ("sorumluluk" if fiil.startswith("sorumlu") else "ceza" if fiil.startswith("ceza")
               else "başvuru" if fiil.startswith("başvur") else "ödeme")
        olumsuz=bool(re.search(r"(?:değil|olmadığı|maz|mez)",fiil))
        sonuclar.setdefault((m[1],tur),set()).add((olumsuz, fiil.endswith("zorundadır"), fiil.endswith("bilir")))
    return sonuclar


def _kosullu_cezalar(s):
    # Yalnız açık koşul sınırlarını kullan. Aynı sonuçlar farklı koşullara
    # taşındığında cümle genelindeki olumlu ve olumsuz sayıları değişmez.
    bolumler = re.split(r"\b(\w{3,}(?:rsa|rse|zsa|zse|ysa|yse))\b", s)
    sonuc = {}
    for kosul, metin in zip(bolumler[1::2], bolumler[2::2]):
        parca = re.split(r"[.;!?]", metin, 1)[0]
        for ad, desen in _CEZA_KALIPLARI.items():
            if desen.search(parca):
                sonuc.setdefault(kosul, set()).add(ad)
    return sonuc


def _sonuc_riskleri(k,h):
    eski = {ad for ad,p in _CEZA_KALIPLARI.items() if p.search(k)}
    yeni = {ad for ad,p in _CEZA_KALIPLARI.items() if p.search(h)}
    if eski != yeni:
        if ("cezasızlık" in eski) != ("cezasızlık" in yeni):
            yield "olumsuzluk — cezasızlık sonucu değişti veya kayboldu"
        elif eski and yeni:
            yield "kip — yaptırımın kesinliği değişti"
        else:
            yield "kip — yaptırım sonucu eklendi veya kayboldu"
    if eski:
        ilk, son = _kosullu_cezalar(k), _kosullu_cezalar(h)
        if any(ilk[x] != son[x] for x in ilk.keys() & son.keys()):
            yield "kip — koşula bağlanan yaptırım değişti"
        elif len(ilk) > 1 and ilk.keys() - son.keys():
            yield "kip — yaptırım koşullarından biri doğrulanamadı"
    if ((_ZORUNLU.search(k) and not _SERBEST.search(k) and _SERBEST.search(h) and not _ZORUNLU.search(h)) or
            (_ZORUNLU.search(h) and not _SERBEST.search(h) and _SERBEST.search(k) and not _ZORUNLU.search(k))):
        yield "kip — takdir ile zorunluluk değişmiş olabilir"
    once,sonra=_taraf_sonuclari(k),_taraf_sonuclari(h)
    if any(tur == diger for _,tur in once.keys() - sonra.keys()
           for _,diger in sonra.keys() - once.keys()):
        yield "kip — hukuki sonucun bağlandığı taraf değişti"
    elif len(once) > 1 and once.keys() - sonra.keys():
        yield "kip — taraflardan birinin sonucu doğrulanamadı"
    for taraf,tur in sorted(once.keys() & sonra.keys()):
        if once[taraf,tur].isdisjoint(sonra[taraf,tur]):
            ters = {x[0] for x in once[taraf,tur]}.isdisjoint(x[0] for x in sonra[taraf,tur])
            yield ("olumsuzluk" if ters else "kip") + f" — {taraf} için {tur} yönü değişti"
    # İki ayrı koşulun olumlu/olumsuz biçimi yer değiştirince toplam sabit kalır.
    for a,b in ((k,h),(h,k)):
        for m in _KOSUL_FIIL.finditer(a):
            kok=m[1]
            if m[0] in b:
                continue
            son = r"d[ıiuü]ğ[ıiuü]" if m[2].endswith("ği") or m[2].endswith("ğı") else r"(?:[ıiuü]?yor|[aeıiuü]?r)s[ae]"
            if re.search(rf"\b{kok}{son}\b",b):
                yield "olumsuzluk — koşul veya sıfat fiilin yönü değişti"
                return


def _olumsuzluk_ters(k, h):
    # İki cümlede toplam olumsuzluk sayısı aynı kalsa da fiil değişebilir.
    if _cift_olumsuz_acildi(k, h) or _cift_olumsuz_acildi(h, k):
        return False
    for fiil in _OLUMSUZ_FIIL.finditer(k):
        kok = fiil[1]
        if fiil[0] in ("taşınmaz", "çıkmaz"):
            continue
        # "yapılamaz" için kök "yapıl"dır: yeterlik ekini de at.
        kokler = kok + (f"|{kok[:-1]}" if len(kok) > 3 and kok[-1] in "ae" else "")
        if re.search(rf"\b(?:{kokler})(?:dı|di|du|dü|tı|ti|tu|tü|y?(?:acak|ecek)(?:tır|tir)?|[ıiuü]?yor|[aeıiuü]?r)(?:lar|ler)?\b", h):
            if kok not in {m[1] for m in _OLUMSUZ_FIIL.finditer(h)}:
                return True
    return False


def _yazim_uyarisi(k, h):
    if "söz konusu" in k and "iş konusu" in h and "iş konusu" not in k:
        yield "yazım — söz konusu ifadesi iş konusu olmuş olabilir"
    # Yalnız iç harfte tek eksilme/değişim. Ek ve sözcük sonu değişikliklerini atla.
    eskiler = Counter(re.findall(r"\b\w{5,}\b", k))
    yeniler = Counter(re.findall(r"\b\w{5,}\b", h))
    adaylar = sorted(yeniler - eskiler)
    for a in sorted(eskiler - yeniler):
        if len(a) < 6:
            continue
        for b in adaylar:
            if a[:1] != b[:1] or a[-2:] != b[-2:]:
                continue
            if a.startswith("istem") and b.startswith("isteğ"):
                continue
            if len(a) == len(b) and sum(x != y for x, y in zip(a,b)) == 1:
                if a.translate(_SAPKA) != b.translate(_SAPKA):
                    yield f"yazım veya terim — {a} / {b}"
            elif len(a) == len(b)+1 and any(a[:i]+a[i+1:] == b for i in range(1,len(a)-2)):
                yield f"yazım veya terim — {a} / {b}"


_SAPKA = str.maketrans("âîû", "aiu")


def _bent_icerigi(s):
    # Etiketler yerinde kalsa bile içerik başka bende taşınmış olabilir.
    isaretler = _bent_isaretleri(s)
    return [s[m.end():isaretler[i+1].start() if i+1 < len(isaretler) else len(s)].strip(" ,;:.")
            for i, m in enumerate(isaretler)]


# Liste başı, etiketli gövdeler ve ortak sonuç ayrı kapsam alanlarıdır.
# “(a) bendinde” gibi atıflar etiket denetiminde kalır, yeni görev sayılmaz.
_YUKLEMLER = {
    "karar": r"karar ver|hükmet|hükmed",
    "bildirim": r"bildir|anlat|açıkla|söyle",
    "talep": r"isten|iste|talep ed",
    "seçim": r"seç|belirle|yapıl",
    "uygulama": r"uygula",
    "sunma": r"sun|ibraz ed|teslim ed|ver",
    "okuma": r"oku",
    "ödeme": r"öde",
    "ret": r"redded|ret ed",
    "kabul": r"kabul ed",
    "yasak": r"yasak",
    "ceza": r"cezalandır|ceza(?:sı)? ver",
    "zorunluluk": r"zorunlu|zorunda|yükümlü|şarttır|gerekir",
    "içerik": r"içer|bulun|yer al|ara[nr]",
}
_ORTAK_SON = re.compile(
    r"\b(?:" + "|".join(f"(?P<y{i}>{p})" for i,p in enumerate(_YUKLEMLER.values()))
    + r")\w*(?:\s+(?:zorundadır|zorunludur|gerekir|yükümlüdür))?[.!?:;,\s]*$")
_BAG = re.compile(
    r"\b(?:(?<!lerde )(?<!larda )ise|\w+(?:rsa|rse|zsa|zse|ysa|yse|acaksa|ecekse|dığında|diğinde|dıkça|dikçe)|"
    r"h[âa]l(?:ler)?inde|durum(?:un|ların)da|durumlarda|takdirde|koşuluyla|şartıyla|sürece)\b")
_BENT_SINIR = {
    "sınırlama": r"ancak|yalnız(?:ca)?|sadece",
    "karşıtlık": r"rağmen|karşın|olsalar da|olsa da",
    "öncelik": r"önce|evvel",
    "sonralık": r"sonra|ardından",
    "talep koşulu": r"(?:tale[bp]\w*|iste[ğk]\w*) (?:üzerine|halinde|hâlinde)|isteğiyle|talebiyle|istenirse|isterse|isterlerse|dilerse|isteyince|talep ederse",
    "izin koşulu": r"(?:izni|izin) (?:olmadan|almadan)|izinsiz",
    "alternatif": r"veya|ya da|yahut",
}
_SINIRLAR = {ad: re.compile(rf"\b(?:{p})\b") for ad,p in _BENT_SINIR.items()}


def _ortak_son(s):
    m = _ORTAK_SON.search(s)
    if not m:
        return None
    ad = list(_YUKLEMLER)[int(m.lastgroup[1:])]
    # “cezası verilir” ile “cezalandırılır” ve etkin/edilgen izin biçimleri.
    return ad, bool(_SERBEST.search(m[0])), bool(_ZORUNLU.search(m[0])), bool(olumsuz(m[0]))


def _izler(s):
    return {w[:4] for w in re.findall(r"\w{4,}", s)
            if w not in {"veya","için","olan","olarak","birinin","gibi","ise","ancak","sonra"}}


def _kosul_kaybi(a, b):
    if not _KOSUL.search(a) or _KOSUL.search(b) or _KOSUL_KARSILIGI.search(b):
        return False
    if re.search(r"\bsaklı kalmak (?:şartıyla|kaydıyla)\b", a) and "saklıdır" in b:
        return False
    return not (re.search(r"\bşarttır\b", a) and re.search(r"\bzorundadır\b", b))


def _bolge_riski(a, b, ortak_eklendi=False):
    if a == b:
        return ""
    for ad, p in _ISTISNALAR.items():
        if ad != "olumsuz koşul" and len(p.findall(a)) != len(p.findall(b)):
            return "istisna alanı değişti"
    for ad, p in _SINIRLAR.items():
        if p.search(a) and not p.search(b):
            return ad + " kayboldu"
    if _BAG.search(a) and not _BAG.search(b):
        return "koşul kayboldu"
    if Counter(_HARIC.findall(a)) != Counter(_HARIC.findall(b)):
        return "istisna başka tarafa bağlandı"
    if taraf_kontrolu(a,b)[0]:
        return "hükmün tarafı değişti"
    if _kosul_kaybi(a, b):
        return "şart kayboldu"
    if not ortak_eklendi and _SERBEST.search(a) and not _SERBEST.search(b):
        return "izin veya takdir kayboldu"
    if _ZORUNLU.search(a) and not _ZORUNLU.search(b):
        return "zorunluluk kayboldu"
    if ((not ortak_eklendi and any(_sonuc_riskleri(a,b)))
            or _olumsuzluk_ters(a,b) or _olumsuzluk_ters(b,a)):
        return "sonuç veya koşul yönü değişti"
    if len(a.split()) >= 6 and len(b.split()) * 2 < len(a.split()) and len(_izler(a) & _izler(b)) < 2:
        return "içeriğin önemli bölümü eksildi"
    return ""


def _liste_kapsami(k, h):
    isaret = _bent_isaretleri(k)
    hedef = _bent_isaretleri(h)
    if not isaret or _bentler(k) != _bentler(h):
        return ""
    once, sonra = _bent_icerigi(k), _bent_icerigi(h)
    # Fıkra numarası alt bentlerin parçası değildir. Numarayı girişte
    # tutarak “(1) a) ... b) ...” listesinin denetimini sürdür.
    if (len(isaret) >= 3 and isaret[0].start() == 0 and isaret[0][1].isdigit()
            and k.startswith("(") and isaret[1][1].isalpha()):
        isaret, hedef = isaret[1:], hedef[1:]
        once, sonra = once[1:], sonra[1:]
    if any(not x or re.match(r"ben[td](?:ler|te|ten|in|i\b)", x) for x in once):
        return ""
    if len(isaret) == 1:
        if isaret[0].start() == 0:
            risk = _bolge_riski(once[0], sonra[0])
            if risk:
                return f"bent — {isaret[0][1]}) {risk}"
        return ""
    bas, yeni_bas = k[:isaret[0].start()].strip(), h[:hedef[0].start()].strip()
    # Yüklem son bentten girişe taşınabilir. Sadece bağımlı listede
    # buna izin ver. Her biri tam cümle olan bentlerin yüklemini taşıma.
    bagli = not re.search(r"[.!?]\s*$", k[isaret[0].end():isaret[1].start()])
    ortak = _ortak_son(once[-1]) if bagli else None
    if ortak and re.search(r"\bmahkeme\w*", k) and not re.search(r"\bmahkeme\w*", h):
        return "bent — ortak hükümde mahkeme kayboldu"
    tasindi = ortak and ortak == _ortak_son(yeni_bas) and ortak != _ortak_son(sonra[-1])
    if ortak and not tasindi and ortak != _ortak_son(sonra[-1]):
        return "bent — ortak yüklem kayboldu veya kipi değişti"
    if _izler(bas) and not re.search(r"[a-zçğıöşü]", yeni_bas):
        return "bent — başlangıç bağlamı kayboldu"
    if ortak and not tasindi:
        for i in range(len(once)-1):
            # Örn. “a) X, b) Y sunulur” -> “a) X. b) Y sunulur”.
            ara = h[hedef[i].end():hedef[i+1].start()]
            if re.search(r"[.!?]\s*(?:ayrıca\s*)?$", ara) and _ortak_son(sonra[i].removesuffix(" ayrıca")) != ortak:
                return "bent — ortak yüklem yalnız sonraki bentlere bağlandı"
    risk = _bolge_riski(bas, yeni_bas, tasindi)
    if risk:
        return "bent — girişte " + risk
    izler = [_izler(x) for x in once]
    sayim = Counter(w for grup in izler for w in grup)
    hedef_sayim = Counter(w for x in sonra for w in _izler(x))
    for i, (a,b) in enumerate(zip(once,sonra)):
        if a == b:
            continue
        # Öne alınan ortak hükümdeki süre ve istisnalar son bende ait değildir.
        yerel = b
        if tasindi and i == len(once)-1:
            yerel += " " + yeni_bas
        risk = _bolge_riski(a, yerel)
        if risk:
            return f"bent — {isaret[i][1]}) {risk}"
        if sayilar_degisti(a, yerel) or _sureler(a) != _sureler(yerel):
            return "bent — sayı veya süre başka alana taşındı"
        for kosul in _BAG.findall(a):
            if len(kosul) >= 5 and kosul not in b and kosul in h:
                return "bent — koşul başka alana taşındı"
        ozgun = {w for w in izler[i] if sayim[w] == 1}
        if ozgun and not ozgun & _izler(yerel) and any(hedef_sayim[w] for w in ozgun):
            return "bent — içerik başka etikete taşındı"
    return ""


def _bolum_kaybi(k, h):
    # “İsterse” kişinin kendi seçimini de anlatabilir. Açık talebi salt tercihle karşılamayız.
    if "isterse" in k and "dilerse" in h:
        h = re.sub(r"\bdilerse\b", "isterse", h)
    # Tam cümlelerde ve noktalı virgülle ayrılan uzun görevlerde,
    # kalan metnin uzunluğu düşmese bile tüm bir parçanın yok oluşunu ara.
    for ad in ("talep koşulu", "izin koşulu"):
        desen = _SINIRLAR[ad]
        if desen.search(k) and not desen.search(h):
            return "hüküm — " + ad + " kayboldu"
    if ";" in k and k.count(";") == h.count(";") and not _bent_isaretleri(k):
        for a,b in zip(k.split(";"), h.split(";")):
            risk = _bolge_riski(a,b)
            if risk:
                return "hüküm — " + risk
    if len(k.split()) < 18:
        return ""
    parcalar = re.split(r";|(?<!\d)\.(?=\s)", k)
    if len(parcalar) < 2:
        return ""
    kalan = _izler(h)
    izler = [_izler(x) for x in parcalar]
    sayim = Counter(w for grup in izler for w in grup)
    for iz in izler:
        ozgun = {w for w in iz if sayim[w] == 1}
        if len(ozgun) >= 4 and not ozgun & kalan:
            return "hüküm — bağımsız bölüm veya görev kayboldu"
    return ""


def _bent_riski(k, h):
    once, sonra = _bent_icerigi(k), _bent_icerigi(h)
    if _bentler(k) != _bentler(h):
        return "bent işaretleri, sırası veya içeriği değişti"
    if not once:
        return ""
    kapsam = _liste_kapsami(k, h)
    if kapsam or len(once) == 1:
        return kapsam
    for a, b in zip(once, sonra):
        if a == b:
            continue
        # Ortak sonuç cümlesi son bentten listenin başına taşınabilir.
        if ((b and b in once) or (sayilar_degisti(a, b) and sayilar(b))
                or any(not re.search(p, a) and re.search(p, b) and re.search(p,k)
                       for p in _KORUNAN.values())):
            return "bentlerde içerik veya yükümlülük yer değiştirdi"
    return ""


# Yakın yazımlı sözcükler farklı hukuki kavramlara karşılık gelebilir.
# Denetim kaynağa bağlıdır. Tek başına “özlü”, “ayılma” veya “iş” hata değildir.
_SOZLU = re.compile(r"\b(?:sözlü(?!k)\w*|sözle|söz şeklinde|ağızdan|şifah[iî]\w*)\b")
_OZLU = re.compile(r"\bözlü\w*\b")
_TEK_COGUL = re.compile(r"\bbir geçici işçiler\b")
_YANILMA = re.compile(r"\b(?:yanılma\w*|yanılgı\w*|yanılmış\w*|yanıldığı\w*)\b")
_GECICI = re.compile(
    r"\b(?:geçici(?: olarak| süreyle| süreli)? (?:çalışan )?(?:işçi(?!lik)\w*|çalışan\w*|personel\w*)"
    r"|geçici iş ilişkisi\w* (?:ile |kapsamında )?çalışan\w*)\b")
_ISCI = re.compile(r"\bişçi(?!lik)\w*\b")
_GEREK = re.compile(r"\bgerekli gör(?:me\w*|ülme\w*) üzerine\b")
_AMAC = re.compile(r"\bgerekli gör(?:me\w*|ülme\w*) (?:için|amacıyla)\b")
_ULASIM = re.compile(r"\b(?:ulaşım|taşımacılı[kğ]|taşıma|nakliyat|trafi[kğ])\w*\b")
_YOL = re.compile(r"\b(demir\s*yol|raylı sistem|tren|deniz|hava|kara)(?:\s*yol)?"
                  r"(?:u|uyla|unda|undan|unu|ları\w*|dan|den|de|da|le|yla|deki|daki)?\b")
_ARALIK = re.compile(
    rf"\b(?:{_MIKTAR}|{_NO})\s*(?:il[aâ]|[-–—])\s*"
    rf"(?=(?:{_NO}\s*(?:il[aâ]|[-–—])\s*)+{_NO}\s+(?:madde|fıkra|ben[td])\w*)")


def _yollar(s):
    sonuc = set()
    for m in _YOL.finditer(s):
        ad = m[1]
        if ad.startswith(("demir","raylı","tren")):
            ad = "demiryolu"
        sonuc.add(ad)
    return sonuc


def kavram_riskleri(k, h):
    """Türkçe küçük harfe çevrilmiş kaynak ve adayı karşılaştır."""
    if k == h:
        return
    if _ARALIK.search(h) and not _ARALIK.search(k):
        yield "sıra — madde veya fıkra aralığına fazladan sınır eklendi"
    if _SOZLU.search(k) and (not _SOZLU.search(h) or (
            len(_SOZLU.findall(h)) < len(_SOZLU.findall(k))
            and len(_OZLU.findall(h)) > len(_OZLU.findall(k)))):
        yield "terim kaybı — sözlü ifade biçimi"
    if _GEREK.search(k) and _AMAC.search(h) and not _GEREK.search(h):
        yield "koşul — gerekli görme şartı amaca dönüştü"
    if _YANILMA.search(k) and not _YANILMA.search(h):
        yield "terim kaybı — yanılma"
    # Bir başka bentte korunan “geçici işçi” ilk bentteki kaybı gizlemesin.
    if _GECICI.search(k):
        if _TEK_COGUL.search(h) and not _TEK_COGUL.search(k):
            yield "sayı — geçici işçiler ifadesine tekil sayı eklendi"
        def kapsam(s):
            return len(_GECICI.findall(s)), len(_ISCI.findall(_GECICI.sub(" ",s)))
        once, genel = kapsam(k)
        sonra, yeni_genel = kapsam(h)
        if not sonra or (sonra < once and yeni_genel > genel):
            yield "kapsam — geçici işçi niteliği kayboldu"
    if _ULASIM.search(k):
        once = _yollar(k)
        if len(once) >= 2:
            sonra = _yollar(h)
            if once != sonra:
                fark = ", ".join(sorted(once ^ sonra))
                yield "kapsam — ulaşım türleri değişti (" + fark + ")"


# Birbirinin yerine geçince hükmü değiştiren sözcükler. Biri kaynakta, öteki yalnız çıktıda ise anlam değişmiştir.
_KARSIT = tuple((ad, re.compile(rf"\b(?:{a})"), re.compile(rf"\b(?:{b})")) for ad, a, b in (
    ("ret ve kabul", r"redd[ie]\w*|ret\b", r"kabul(?:ü\w*|e)?\b"),
    ("dönemin başı ve sonu", r"(?:ay|yıl|hafta|gün|dönem|süre|sözleşme)\w* baş(?:ı|ın|lan)\w*",
     r"(?:ay|yıl|hafta|gün|dönem|süre|sözleşme)\w* (?:son(?:u|un)|biti)\w*"),
    ("fesih ve iptal", r"fes(?:ih|hi|he)\w*", r"iptal\w*"),
    ("taşınır ve taşınmaz", r"(?:taşınır|menkul)\w*", r"(?:taşınmaz|gayrimenkul)\w*"),
))
_O_ANDA = re.compile(r"\b\w+(?:d|t)[ıiuü]ğ[ıiuü] (?:tarihte|günde|gün|anda?|sırada)\b")
_KADAR = re.compile(r"\b\w+[ıiuü]nc[ae]y[ae] (?:kadar|dek|değin)\b")
_ONCEKI = re.compile(r"\b(?:kadar|dek|değin|önce\w*|sürece|boyunca|iken|henüz)\b")
_SONRAKI = re.compile(r"\bsonra\w*|\bitibaren\b|\bbaşlayarak\b|\bberi\b|\btakib\w*")
_OGRENME = re.compile(r"\böğren\w+(?:(?: tarih| gün)\w*)? (?:itibaren|başlayarak|sonra)\b")
_OGRENME_KARSILIGI = re.compile(r"\b(?:öğren|haber|bilgi|fark|duy|ıttıla|muttali)\w*")
_BAGLAC = re.compile(r"\b(\w{3,}) (ve|veya|ya da) (?=(\w{3,}))")
# Yargı ve şirket organları ile temsilciler. İlk desen yalın (özne olabilen), ikincisi ekli biçimdir.
_ORGANLAR = {ad: (re.compile(rf"\b{y}\b"), re.compile(rf"\b{e}")) for ad, y, e in (
    ("hâkim", r"h[âa]kim(?! (?:şirket|teşebbüs|durum|ortak|ol))", r"h[âa]kim(?:in|e|i|den|ler\w*)\b"),
    ("savcı", r"savcı(?:sı|lık|lığı)?", r"savcı(?:nın|ya|yı|dan|sına|sının|sını|sından|lar\w*|lığ\w{2,})\b"),
    ("noter", r"noter", r"noter(?:in|e|i|den|ler\w*)\b"),
    ("bilirkişi", r"bilirkişi", r"bilirkişi(?:nin|ye|yi|den|ler\w*)\b"),
    ("tanık", r"tanık", r"tanı(?:ğın|ğa|ğı|ktan|klar\w*)\b"),
    ("vasi", r"vas[iî]", r"vas[iî](?:nin|ye|yi|den|ler\w*)\b"),
    ("vesayet altındaki kişi", r"vesayet altındaki kişi", r"vesayet altındaki kişi(?:nin|ye|yi|den|ler\w*)\b"),
    ("kayyım", r"kayy[ıu]m", r"kayy[ıu]m(?:ın|un|a|ı|u|dan|lar\w*)\b"),
    ("genel kurul", r"genel kurul", r"genel kurul(?:un|a|u|dan|ca)\b"),
    ("yönetim kurulu", r"yönetim kurulu", r"yönetim kurulu(?:nun|na|nu|ndan|nca)\b"),
    ("denetçi", r"denetçi", r"denetçi(?:nin|ye|yi|den|ler\w*)\b"),
    ("mirasçı", r"mirasçı", r"mirasçı(?:nın|ya|yı|dan)\b"),
    ("miras bırakan", r"miras ?bırakan|muris", r"(?:miras ?bırakan|muris)(?:ın|a|ı|dan|in|e|i|ten)\b"),
)}


def _organlar(s):
    return {ad: rol for ad, (yalin, ekli) in _ORGANLAR.items()
            if (rol := frozenset((["yalın"] if yalin.search(s) else []) + (["ekli"] if ekli.search(s) else [])))}


def _karsitlik_riskleri(k, h):
    """Cümlenin geri kalanı aynı kalsa bile hükmü değiştiren sözcük ve kişi değişiklikleri."""
    for ad, x, y in _KARSIT:
        for a, b in ((x, y), (y, x)):
            if a.search(k) and not b.search(k) and b.search(h) and not a.search(h):
                yield f"karşıt anlam — {ad} yer değiştirdi"
    if not _SONRAKI.search(k) and re.search(r"\bsonra\b", h):
        if _O_ANDA.search(k) and not _O_ANDA.search(h):
            yield "süre — olay anı sonrası olarak değişti"
        if _KADAR.search(k) and not _ONCEKI.search(h):
            yield "süre — bitiş sınırı başlangıç oldu"
    if _OGRENME.search(k) and not _OGRENME_KARSILIGI.search(h):
        yield "süre — başlangıç olayı (öğrenme) değişti"
    once, sonra = _organlar(k), _organlar(h)
    if once.keys() - sonra.keys() and sonra.keys() - once.keys():
        yield ("taraf — " + ", ".join(sorted(once.keys() - sonra.keys())) + " yerine "
               + ", ".join(sorted(sonra.keys() - once.keys())) + " geldi")
    ortak = sorted(once.keys() & sonra.keys())
    yalin, ekli = frozenset(["yalın"]), frozenset(["ekli"])
    if (any(once[x] == yalin and sonra[x] == ekli for x in ortak)
            and any(once[x] == ekli and sonra[x] == yalin for x in ortak)):
        yield "taraf — kişi veya organların cümledeki rolü yer değiştirdi"


def _baglac_uyarisi(k, h):
    # Onaylı çiftlerde "ve" ile "veya" çoğu kez anlam değişmeden yer değiştiriyor. Bu yüzden yalnız uyarı.
    for m in _BAGLAC.finditer(k):
        ters = ("veya", "ya da") if m[2] == "ve" else ("ve",)
        ayni = ("ve",) if m[2] == "ve" else ("veya", "ya da", "yahut")
        if any(f"{m[1]} {x} {m[3]}" in h for x in ters) and not any(f"{m[1]} {x} {m[3]}" in h for x in ayni):
            yield f"bağlaç — {m[1]} {m[2]} {m[3]}"


# "Bu hükmün uygulanmayacağı kabul edilir" -> "Bu kural uygulanmayacağı kabul edilir": yan cümlenin öznesi tamlayan
# ekini yitirmiş. Boşa uyarı vermemek için yalnız "bu/şu/o" ile başlayan özne ve edilgen ana fiil aranır.
_TAMLAYAN = r"\w+(?:ın|in|un|ün)"
_EKSIZ_OZNE = re.compile(
    rf"\b(?:bu|şu|o) (?!{_TAMLAYAN}\b)\w{{3,}} (?:(?!{_TAMLAYAN}\b)\w+ ){{0,6}}?\w+(?:[ae]ca[ğ][ıi]|ece[ğ]i|[dt][ıiuü]ğ[ıiuü]) "
    r"(?:kabul edil|anlaşıl|belirtil|ifade edil|kararlaştırıl|öngörül|varsayıl|saptan|kanıtlan|ispatlan)")


def _ek_uyarisi(k, h):
    if _EKSIZ_OZNE.search(h) and not _EKSIZ_OZNE.search(k) and re.search(rf"\b(?:bu|şu|o) {_TAMLAYAN}\b", k):
        yield "dil bilgisi — yan cümlenin öznesinde -ın/-in eki eksik olabilir"


_ACIZ_SONUCU = re.compile(
    r"\bkesin aciz belgesi(?:yle| ile| alınmasıyla| alınması ile) (?:sonuçlan|bit|sona er)\w*")


def ek_denetim(kaynak, cikti):
    """İki liste döndürür. İlkinde kaynağı koru, ikincisinde karşılaştırma iste."""
    k, h = (" ".join(kucuk(s).split()) for s in (kaynak, cikti))
    kritik, incele = [], []
    if k == h:
        return kritik, incele
    kritik.extend(_sonuc_riskleri(k,h))
    if _olumsuzluk_ters(k,h) or _olumsuzluk_ters(h,k):
        kritik.append("olumsuzluk — fiilin yönü değişti")
    if _HARIC.search(k) and _HARIC.search(h) and Counter(_HARIC.findall(k)) != Counter(_HARIC.findall(h)):
        kritik.append("istisna — hariç tutulan taraf değişti")
    if _kosul_kaybi(k, h):
        kritik.append("koşul — şart veya kayıt düşmüş olabilir")
    if re.search(r"\bceza\w*", k):
        for ad, desen in _CEZA_DEGISIM.items():
            if re.search(desen, k) and not re.search(desen, h):
                if re.search(r"\bceza\w*(?: \w+){0,2} " + desen, k):
                    kritik.append("yaptırım — cezada " + ad + " kayboldu")
                else:
                    incele.append("yaptırım — " + ad)
    if _ACIZ_SONUCU.search(k) and not _ACIZ_SONUCU.search(h):
        kritik.append("koşul — takibin kesin aciz belgesiyle sonuçlanması doğrulanamadı")
    if re.search(r"\biddia\w*", k) and not re.search(r"\b(?:iddia\w*|ileri sür\w*|öne sür\w*|savun\w*)", h):
        incele.append("iddia ile gerçekleşmiş olgu ayrımı")
    if re.search(r"\bsicile (?:yazıl|kaydedil|işlen)\w*", k) and not re.search(r"\bsicile (?:yaz|kay|işle)\w*", h):
        incele.append("sicile kayıt işlemi")
    if re.search(r"\böngörülmüşse\b", k) and not re.search(r"\b(?:öngör|kararlaştır|belirtil|yazıl|düzenlen)\w*", h):
        incele.append("öngörülen işlem ile gerçekleşen işlem")
    for ad, desen in _KORUNAN.items():
        once, sonra = len(re.findall(desen, k)), len(re.findall(desen, h))
        if ad == "sulh" and re.search(r"\bsulh (?:zaman|dönem)", k) and re.search(r"\bbarış(?:ta| zaman| dönem)", h):
            sonra += 1
        if ad == "kovuşturma" and re.search(r"\bdava\w* (?:yürütül|görül|açıl)", h):
            sonra += 1
        if ad == "ilam" and re.search(r"\bmahkeme karar\w*", h):
            sonra += 1
        if not once and not sonra:
            continue
        if once and not sonra:
            kritik.append("terim kaybı — " + ad)
        elif not once and ad in ("taksir", "bilinçli taksir", "kast", "olası kast", "müebbet",
                                 "ağırlaştırılmış müebbet", "adlî para cezası", "idarî para cezası"):
            kritik.append("terim eklendi — " + ad)
        elif once > sonra:
            incele.append("tekrarlanan terim — " + ad)

    if bool(_ACIL.search(k)) != bool(_ACIL.search(h)):
        kritik.append("süre — derhâl işlem koşulu değişti")
    if len(re.findall(r"\byüzde\b|%",k)) != len(re.findall(r"\byüzde\b|%",h)):
        kritik.append("sayı — yüzde işareti veya oran değişti")
    kritik.extend(_atif_riskleri(k,h))
    kritik.extend(kavram_riskleri(k,h))
    kritik.extend(_karsitlik_riskleri(k,h))
    if (re.search(r"\bbazılarına uymaktan\b", k) and "muaf" in k
            and not re.search(r"\b(?:bazı\w*|bir kısm\w*|kimilerine)\b", h)):
        kritik.append("kapsam — muafiyetin sınırlı olduğu doğrulanamadı")
    if ("yargıtay başkan ve üyeleri ile kanunen" in k
            and not re.search(r"\byargıtay başkan\w* ve üyeleri (?:ile|ve|yanında)", h)):
        incele.append("kapsam — başkan ve üyelerin kendileri de sayılmalı")
    # “Bildiği hâlde” bir karşıtlığı karşılayabilir. Tek başına her “hâlde” karşıtlık değildir.
    # Hak yokluğu aynı eyleme bağlanmalı. Alakasız bir "hakkı olmadan"
    # başka bir karşıtlığın düşmesini gizlememeli.
    def hak_yoklugu(m):
        return "hakkı olmadan" if m[1] + " hakkı olmadan" in h else m[0]
    odun = re.sub(r"\b(\w+) hakkı olmamasına (?:rağmen|karşın)\b", hak_yoklugu, k)
    if _ODUN.search(odun) and not (_ODUN.search(h) or re.search(r"\b\w+[dt][ıiuü]ğ[ıiuü] h[aâ]lde\b", h)):
        kritik.append("koşul — olsa bile veya buna rağmen anlamı kayıp")
    if _ISTEM.search(k):
        def sahipler(s):
            return {ad.replace("â", "a") for ad in _ISTEM_SAHIBI.findall(s)}
        if sahipler(h) - sahipler(k):
            kritik.append("taraf — istemin sahibi değişmiş olabilir")
        elif not _ISTEM.search(h):
            if sahipler(k):
                kritik.append("hüküm — tarafın istem koşulu kayboldu")
            else:
                incele.append("istem veya talep koşulu")
    if re.search(r"\bdevlet\b", k) and not re.search(r"\bdevlet\w*", h):
        if set(_taraflar(h)) - set(_taraflar(k)):
            kritik.append("taraf — Devlet yerine başka bir taraf geldi")
        else:
            incele.append("Devletin rolü")
    if re.search(r"\bdava\w* konusuz kal", k) and not re.search(r"\bdava\w* konusuz kal", h):
        incele.append("davanın konusuz kalması")
    if re.search(r"\bdava(?:nın|yı|ya)?\b", k) and not re.search(r"\bdava(?!cı|lı)\w*", h) and re.search(r"\bduruşma\w*", h):
        kritik.append("terim kaybı — dava yerine duruşma")
    if re.search(r"\bgeçici işçi\b(?! çalıştır)", k) and not re.search(r"\bgeçici işçi(?:yle)?\b(?! çalıştır)", h):
        incele.append("geçici işçinin rolü")
    if _YAPTIRIM.search(k) and _YAPTIRIM.search(h):
        if (re.search(r"\b(?:kişi|kimse|fail|eden|yapan|işleyen)\w*", k)
                and re.match(r"^(?:\d+|bir|iki|üç|dört|beş|altı|yedi|sekiz|dokuz|on)\s+(?:yıl|ay|gün)", h)
                and not re.search(r"\b(?:kişi|kimse|fail|eden|yapan|işleyen)\w*", h)):
            kritik.append("yaptırım — fiil veya fail düşmüş olabilir")
    bent = _bent_riski(k, h)
    if bent:
        kritik.append(bent)
    bolum = _bolum_kaybi(k, h)
    if bolum:
        kritik.append(bolum)
    if not kritik:
        incele.extend(_yazim_uyarisi(k,h))
        incele.extend(_baglac_uyarisi(k,h))
        incele.extend(_ek_uyarisi(k,h))
    return kritik, incele
