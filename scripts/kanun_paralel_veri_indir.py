"""
Gerçek sadeleştirme verisi: ESKİ kanun metni -> YENİ (dili sadeleştirilmiş) kanun metni.

Türkiye'de bazı temel kanunlar yeniden yazılırken dilleri de sadeleştirildi. Aynı hükmün
1926 tarihli eski metni ile bugünkü metni, insanların (kanun koyucunun) yazdığı gerçek bir
"zor -> sade" çiftidir. Örnek (Borçlar Kanunu md. 1):

  818  : "İki taraf karşılıklı ve birbirine uygun surette rızalarını beyan ettikleri takdirde, akit tamam olur."
  6098 : "Sözleşme, tarafların iradelerini karşılıklı ve birbirine uygun olarak açıklamalarıyla kurulur."

Bu betik LLM ya da kural ile metin ÜRETMEZ. Yalnızca:
  1. Eski ve yeni kanun metinlerini indirir,
  2. Maddelere ve cümlelere böler,
  3. Aynı hükmü anlatan eski/yeni cümleleri benzerlikle eşleştirir (hizalama),
  4. Yeni metni eskisinden zor olan ya da neredeyse aynı olan çiftleri eler.

Kaynaklar (yalnızca robots.txt'nin izin verdiği adresler kullanılır, istekler arasında bekleme yapılır):
  - Eski (mülga) kanunlar : WIPO Lex (wipo.int) kanun sayfasındaki Türkçe PDF.
  - Yeni kanunlar         : Hugging Face "hasankursun/turkish-legislation-corpus" (CC BY 4.0,
                            mevzuat.gov.tr'den derlenmiş yürürlükteki kanunlar).
  - Elle ekleme           : data/external/kanunlar/<kanun_no>.pdf veya .txt dosyası varsa
                            indirme yapılmaz, o dosya kullanılır (ör. 743.pdf, 1086.txt).
    Not: mevzuat.gov.tr'nin robots.txt dosyası PDF yollarının otomatik indirilmesine izin
    vermediği için betik oradan indirmez; tarayıcıdan elle indirip bu klasöre koyabilirsiniz.

Kanun metinleri FSEK m.31 gereği serbestçe çoğaltılabilir.

Çıktı: data/processed/kanun_paralel_ciftler.csv
       data/processed/kanun_paralel_inceleme.csv  (eşik altında kalan, elle bakılacak örnekler)

Kullanım:
  pip install scikit-learn pypdf
  python scripts/kanun_paralel_veri_indir.py
  python scripts/kanun_paralel_veri_indir.py --esik 0.40 --sadece 818-6098
"""
import argparse
import difflib
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import urllib.robotparser
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from guvenli_yaz import YARDIM, csv_yaz  # noqa: E402
from src.metrics import atesman_readability  # noqa: E402

EXT_DIR = os.path.join(ROOT, "data", "external", "kanunlar")
OUT_CSV = os.path.join(ROOT, "data", "processed", "kanun_paralel_ciftler.csv")
REVIEW_CSV = os.path.join(ROOT, "data", "processed", "kanun_paralel_inceleme.csv")
DICT_PATH = os.path.join(ROOT, "data", "legal_dictionary.json")

USER_AGENT = "hukuk-sadelestirme-veri/1.0 (akademik NLP projesi)"
BEKLEME_SN = 2.0

HF_YENI_KANUNLAR = ("https://huggingface.co/datasets/hasankursun/turkish-legislation-corpus/"
                    "resolve/main/turkish_legislation_cleaned.jsonl")

# wipo      : https://www.wipo.int/wipolex/en/legislation/details/<id>  (Türkçe PDF bağlantısı içerir)
# wipo_text : https://www.wipo.int/wipolex/en/text/<id>                 (kanun metni doğrudan HTML olarak)
# Elle konmuş dosya her zaman önceliklidir: data/external/kanunlar/<no>.pdf | .txt | .html
# esik: cümle benzerlik eşiği. Eşleşmeler elle incelenerek seçildi: 818/1086'da eski kelimeler yüzünden
# doğru çiftlerin benzerliği düşük kalır (0.35 yeterli); 5237 TCK içerikçe de yeniden yazıldığı için
# 0.50'nin altında farklı hükümler eşleşiyor; 6102 TTK'da 0.40 altı gürültülü.
KANUN_CIFTLERI = [
    {"ad": "Borçlar", "eski": 818, "yeni": 6098, "eski_wipo": 3864, "eski_wipo_text": None, "yeni_wipo_text": 499204, "esik": 0.35},
    {"ad": "Ceza", "eski": 765, "yeni": 5237, "eski_wipo": 3872, "eski_wipo_text": None, "yeni_wipo_text": None, "esik": 0.50},
    {"ad": "Ticaret", "eski": 6762, "yeni": 6102, "eski_wipo": 11080, "eski_wipo_text": None, "yeni_wipo_text": 499247, "esik": 0.40},
    {"ad": "Usul", "eski": 1086, "yeni": 6100, "eski_wipo": None, "eski_wipo_text": 499150, "yeni_wipo_text": None, "esik": 0.35},
    {"ad": "Ceza Muhakemesi", "eski": 1412, "yeni": 5271, "eski_wipo": 3871, "eski_wipo_text": None, "yeni_wipo_text": None, "esik": 0.45},
    # 743 sayılı Kanunu Medeni'nin internette serbestçe indirilebilen Latin harfli tam metni bulunamadı
    # (1926 baskıları Osmanlı harfli). Elle eklenirse kullanılır.
    {"ad": "Medeni", "eski": 743, "yeni": 4721, "eski_wipo": None, "eski_wipo_text": None, "yeni_wipo_text": None, "esik": 0.35},
]

# Otomatik indirme olmazsa tarayıcıda açılacak sayfalar
ELLE_INDIRME = {
    818: "https://www.wipo.int/wipolex/en/legislation/details/3864",
    765: "https://www.wipo.int/wipolex/en/legislation/details/3872",
    6762: "https://www.wipo.int/wipolex/en/legislation/details/11080",
    1086: "https://www.wipo.int/wipolex/en/text/499150",
    1412: "https://www.wipo.int/wipolex/en/legislation/details/3871",
}


# --------------------------------------------------------------------------------------
# İndirme (robots.txt'ye uyarak)
# --------------------------------------------------------------------------------------
_robots: Dict[str, urllib.robotparser.RobotFileParser] = {}
_son_istek: Dict[str, float] = {}


def izinli_mi(url: str) -> bool:
    p = urllib.parse.urlparse(url)
    base = f"{p.scheme}://{p.netloc}"
    if base not in _robots:
        rp = urllib.robotparser.RobotFileParser()
        try:
            req = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=30) as r:
                rp.parse(r.read().decode("utf-8", "ignore").splitlines())
        except Exception:
            rp.parse([])  # robots.txt yoksa her şey serbest
        _robots[base] = rp
    return _robots[base].can_fetch(USER_AGENT, url)


def getir(url: str) -> Tuple[bytes, str]:
    """(içerik, son_adres). Yönlendirmeler izlenir."""
    if not izinli_mi(url):
        raise PermissionError(f"robots.txt bu adrese izin vermiyor: {url}")
    host = urllib.parse.urlparse(url).netloc
    bekle = BEKLEME_SN - (time.time() - _son_istek.get(host, 0))
    if bekle > 0:
        time.sleep(bekle)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=180) as r:
        data, son = r.read(), r.geturl()
    _son_istek[host] = time.time()
    return data, son


def pdf_mi(data: bytes) -> bool:
    return data[:1024].lstrip().startswith(b"%PDF")


def pdf_metni(path: str) -> str:
    from pypdf import PdfReader

    return "\n".join((p.extract_text() or "") for p in PdfReader(path).pages)


def html_metni(html_icerik: str) -> str:
    """HTML sayfadan düz metin (script/stil atılır, blok etiketleri satır sonu olur)."""
    t = re.sub(r"(?is)<(script|style|noscript|head)[^>]*>.*?</\1>", " ", html_icerik)
    t = re.sub(r"(?i)<br\s*/?>|</(p|div|li|tr|h[1-6])>", "\n", t)
    t = re.sub(r"<[^>]+>", " ", t)
    return html.unescape(t)


def _pdf_linkleri(sayfa: str) -> List[str]:
    # Bağlantı HTML'de &amp; ile, gömülü JSON'da \u0026 ve \/ ile kaçışlı olabilir
    sayfa = sayfa.replace("\\u0026", "&").replace("\\/", "/").replace("\\u002F", "/")
    sayfa = html.unescape(html.unescape(sayfa))
    bulunan = re.findall(r"https://wipolex-res\.wipo\.int/edocs/lexdocs/laws/tr/tr/[a-z0-9_]+\.pdf[^\"'\s<>\\)]*", sayfa)
    return list(dict.fromkeys(bulunan))


def dogru_kanun_mu(metin: str, no: int) -> bool:
    """Metnin başında kanun numarası geçiyor mu? (WIPO, mülga kanunun PDF'i yerine onun yerini alan
    yeni kanunun sayfasına yönlendirebiliyor; yanlış kanunu eski metin sanmamak için kontrol edilir.)"""
    bas = re.sub(r"\s+", " ", metin[:4000])
    return re.search(rf"(?<!\d){no}(?!\d)", bas) is not None


_wipo_sayfa: Dict[int, str] = {}


def wipo_sayfasi(wipo_id: int) -> str:
    if wipo_id not in _wipo_sayfa:
        data, _ = getir(f"https://www.wipo.int/wipolex/en/legislation/details/{wipo_id}")
        _wipo_sayfa[wipo_id] = data.decode("utf-8", "ignore")
    return _wipo_sayfa[wipo_id]


def wipo_sayfa_metni(wipo_id: int, no: int) -> Optional[str]:
    """WIPO Lex kanun sayfası, kanunun tam metnini HTML olarak da içerir (<div class="htmlView ...">)."""
    sayfa = wipo_sayfasi(wipo_id)
    i = sayfa.find("htmlView")
    if i < 0:
        return None
    j = min([k for k in (sayfa.find("</main", i), sayfa.find("<footer", i)) if k > 0] or [len(sayfa)])
    metin = html_metni(sayfa[sayfa.find(">", i) + 1:j])
    baslik = re.search(r"(?is)<title>(.*?)</title>", sayfa)
    baslik_uyuyor = bool(baslik and re.search(rf"No\.?\s*{no}(?!\d)", baslik.group(1)))
    if not (baslik_uyuyor or dogru_kanun_mu(metin, no)):
        print(f"  WIPO {wipo_id} sayfasındaki metin {no} sayılı kanuna ait görünmüyor; kullanılmadı.")
        return None
    return metin if len(_MADDE_RE.findall(metin)) >= 20 else None


def wipo_pdf_indir(wipo_id: int, no: int, hedef: str) -> bool:
    linkler = _pdf_linkleri(wipo_sayfasi(wipo_id))
    linkler = [l for l in linkler if "Signature=" in l]  # imzasız bağlantı HTML sayfaya yönlendirir
    if not linkler:
        print(f"  WIPO {wipo_id}: sayfada imzalı Türkçe PDF bağlantısı bulunamadı")
        return False
    for link in linkler:
        data, son = getir(link)
        if not pdf_mi(data):
            print(f"  PDF yerine HTML sayfa döndü (son adres: {son[:80]})")
            continue
        with open(hedef, "wb") as f:  # yalnızca gerçek PDF kaydedilir
            f.write(data)
        if dogru_kanun_mu(pdf_metni(hedef), no):
            return True
        os.remove(hedef)
        print(f"  {link.split('?')[0].rsplit('/', 1)[-1]} başka bir kanuna ait; atlandı.")
    return False


def wipo_text_indir(text_id: int) -> Optional[str]:
    data, _ = getir(f"https://www.wipo.int/wipolex/en/text/{text_id}")
    sayfa = data.decode("utf-8", "ignore")
    i = sayfa.find("htmlView")
    metin = html_metni(sayfa[i:] if i >= 0 else sayfa)
    return metin if len(_MADDE_RE.findall(metin)) >= 20 else None


_hf_cache: Optional[Dict[int, str]] = None


def hf_yeni_kanun(no: int) -> Optional[str]:
    global _hf_cache
    if _hf_cache is None:
        path = os.path.join(EXT_DIR, "turkish_legislation_cleaned.jsonl")
        if not os.path.exists(path) or os.path.getsize(path) < 1_000_000:
            print("[İNDİRİLİYOR] yürürlükteki kanunlar (Hugging Face, ~34 MB)")
            data, _ = getir(HF_YENI_KANUNLAR)
            with open(path, "wb") as f:
                f.write(data)
        _hf_cache = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                n = r.get("law_number")
                if n in (None, ""):
                    m = re.search(r"MevzuatNo=(\d+)", r.get("url") or "")
                    n = m.group(1) if m else None
                try:
                    n = int(n)
                except (TypeError, ValueError):
                    continue
                if n not in _hf_cache:
                    _hf_cache[n] = r.get("text") or ""
        print(f"  Hugging Face derlemesinde {len(_hf_cache)} kanun var.")
    return _hf_cache.get(no)


def yerel_dosya(no: int) -> Optional[str]:
    for ext in (".txt", ".html", ".htm", ".pdf"):
        p = os.path.join(EXT_DIR, f"{no}{ext}")
        if not os.path.exists(p):
            continue
        ham = open(p, "rb").read()
        if ext == ".pdf":
            if not pdf_mi(ham):
                print(f"[UYARI] {p} gerçek bir PDF değil (önceki denemeden kalan HTML olabilir); siliniyor.")
                os.remove(p)
                continue
            metin = pdf_metni(p)
            if len(metin.strip()) < 2000:
                print(f"[UYARI] {p} seçilebilir metin içermiyor (taranmış görüntü olabilir); yok sayılıyor.")
                continue
        else:
            metin = ham.decode("utf-8", "ignore")
            if ext != ".txt":
                metin = html_metni(metin)
        print(f"[YEREL] {p}")
        return metin
    return None


def kanun_metni(no: int, wipo_id: Optional[int] = None, wipo_text: Optional[int] = None,
                hf: bool = False) -> Optional[str]:
    """Sıra: elle konmuş dosya -> WIPO metin sayfası -> WIPO PDF -> Hugging Face derlemesi."""
    metin = yerel_dosya(no)
    if metin:
        return metin
    denemeler = []
    if wipo_text:
        denemeler.append((f"WIPO metin {wipo_text}", lambda: wipo_text_indir(wipo_text)))
    if wipo_id:
        def _pdf():
            p = os.path.join(EXT_DIR, f"{no}.pdf")
            return pdf_metni(p) if wipo_pdf_indir(wipo_id, no, p) else None
        denemeler.append((f"WIPO sayfa {wipo_id}", lambda: wipo_sayfa_metni(wipo_id, no)))
        denemeler.append((f"WIPO PDF {wipo_id}", _pdf))
    if hf:
        denemeler.append(("Hugging Face", lambda: hf_yeni_kanun(no)))
    for ad, fn in denemeler:
        print(f"[İNDİRİLİYOR] {no} sayılı kanun ({ad})")
        try:
            metin = fn()
        except Exception as e:  # ağ hatası, robots.txt reddi vb.
            print(f"  hata: {type(e).__name__}: {e}")
            metin = None
        if metin and len(metin.strip()) > 2000:
            return metin
        print(f"  {ad}: metin alınamadı")
    return None


def elle_indirme_notu(no: int) -> str:
    kaynak = ELLE_INDIRME.get(no)
    hedef = os.path.join(EXT_DIR, f"{no}.pdf")
    if kaynak:
        return (f"    Elle eklemek için: {kaynak} adresini tarayıcıda açın, Türkçe PDF'i indirip\n"
                f"    {hedef} olarak kaydedin (metin sayfasıysa Ctrl+S ile {no}.html olarak kaydedin).")
    return f"    Elle eklemek için kanun metnini {hedef} (veya .txt/.html) olarak kaydedin."


# --------------------------------------------------------------------------------------
# Maddelere ve cümlelere bölme
# --------------------------------------------------------------------------------------
_MADDE_RE = re.compile(r"(?<![A-Za-zÇĞİÖŞÜçğıöşü])(MADDE|Madde)\s+(\d+)\s*[-–—]\s*")
_DEGISIKLIK_RE = re.compile(r"\(\s*(?:Değişik|Değişiklik|Ek|Mülga|İptal|Mükerrer|Yeniden düzenleme)\b[^()]{0,200}\)\s*", re.I)
_DIPNOT_RE = re.compile(r"\(\s*\d{1,3}\s*\)(?=\s*[.,;:]|\s*$)")


# PDF/HTML sayfa üst-alt bilgisi: "[04.11.2011 19:19:51] Mevzuat Bilgi Sistemi", "12:22:51] BORÇLAR KANUNU",
# "14:11:19] Başbakanlık Mevzuatı Geliştirme ve Yayın Genel Müdürlüğü" gibi; cümlelerin ortasına karışır.
_SAYFA_BILGISI_RE = re.compile(
    r"\[?(?:\d{1,2}\.\d{1,2}\.\d{4}\s+)?\d{1,2}:\d{2}:\d{2}\]\s*"
    r"(?:Mevzuat Bilgi Sistemi|Başbakanlık Mevzuatı Geliştirme ve Yayın Genel Müdürlüğü|"
    r"(?:[A-ZÇĞİÖŞÜÂÎÛ'’]+\s+){0,6}KANUNU(?![a-zçğıöşü]))?\s*")


def metni_temizle(t: str) -> str:
    t = _SAYFA_BILGISI_RE.sub(" ", t)
    t = t.replace("­", "").replace("\xa0", " ")
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)               # satır sonu tirelemesi
    t = re.sub(r"^\s*\d{1,4}\s*$", " ", t, flags=re.M)         # sayfa numaraları
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def maddelere_bol(metin: str) -> Dict[int, str]:
    """{madde_no: metin}. Atıfları ('Madde 5 - ' gibi) yakalamamak için numaraların artan
    sırada gitmesi şartı aranır; ek/geçici maddeler alınmaz."""
    metin = metni_temizle(metin)
    maddeler: Dict[int, str] = {}
    son, bas, aktif = 0, None, None
    for m in _MADDE_RE.finditer(metin):
        no = int(m.group(2))
        once = metin[max(0, m.start() - 10):m.start()].replace("İ", "i").replace("I", "ı").lower()
        if "ek " in once or "geçici" in once or not (son < no <= son + 40):
            continue
        if aktif is not None:
            maddeler[aktif] = metin[bas:m.start()]
        aktif, bas, son = no, m.end(), no
    if aktif is not None:
        maddeler[aktif] = metin[bas:bas + 6000]
    temiz = {}
    for no, govde in maddeler.items():
        govde = _DEGISIKLIK_RE.sub("", govde)
        govde = _DIPNOT_RE.sub("", govde)
        # Sondaki bir sonraki maddenin kenar başlığını at ('... olur. Sözleşmenin kurulması 1. Genel olarak')
        bitisler = list(re.finditer(r"[a-zçğıöşüâîû)]\.", govde))
        if bitisler and len(govde[bitisler[-1].end():].split()) < 20:
            govde = govde[:bitisler[-1].end()]
        govde = re.sub(r"\s+", " ", govde).strip()
        if len(govde.split()) >= 4 and "mülga" not in govde[:40].lower():
            temiz[no] = govde
    return temiz


_CUMLE_RE = re.compile(r"(?<=[.:])\s+(?=\(?\d+\)\s|[A-ZÇĞİÖŞÜÂÎÛ])")


_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_GOMULU_MADDE_RE = re.compile(r"^.*\b(?:MADDE|Madde)\s+\d+(?:/[A-Za-zÇĞİÖŞÜçğıöşü])?\s*[.]?\s*[-–—]\s*")
_SON_BASLIK_RE = re.compile(r"(?<=[a-zçğıöşüâîû)]\.)\s+(?:\d+|[a-zçğıöşü]|[IVX]+|[A-ZÇĞİÖŞÜ])\s*[-.)–]?(?:\s+[^.]*)?$")


def cumle_temizle(c: str) -> str:
    """PDF/HTML dönüşümünden kalan artıkları atar: adres satırı, cümleye karışmış madde başlığı
    ('... Borç senedi MADDE 605- Kumar oynayan ...'), sondaki bölüm/bent başlığı ('... olur. 2.')."""
    c = _URL_RE.sub(" ", c)
    c = _SAYFA_BILGISI_RE.sub(" ", c)
    c = _DEGISIKLIK_RE.sub("", c)
    c = _GOMULU_MADDE_RE.sub("", c)
    m = _SON_BASLIK_RE.search(c)
    if m and len(c[m.start():].split()) <= 8:
        c = c[:m.start()]
    c = re.sub(r":\s*(?:\d+|[a-zçğıöşü])\s*[.)-]?\s*$", ":", c)   # liste girişinden sonra kalan '1.'
    c = re.sub(r"\s+", " ", c).strip()
    c = re.sub(r"(?<=\w)\s+(?=[,.;:])", "", c)
    return c


def cumlelere_bol(govde: str) -> List[str]:
    out = []
    for c in _CUMLE_RE.split(govde):
        c = cumle_temizle(c)
        c = re.sub(r"^\(\d+\)\s*", "", c.strip())             # fıkra numarası
        c = re.sub(r"^[a-zçğıöşü1-9]\)\s*", "", c)              # bent harfi
        if c and (c[0].islower() or c.isupper()):               # yarım cümle ya da başlık
            continue
        if 5 <= len(c.split()) <= 90:
            out.append(c)
    return out


# --------------------------------------------------------------------------------------
# Hizalama
# --------------------------------------------------------------------------------------
def _tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def eslesme_normalleyici():
    """Benzerlik hesabında eski terimleri bugünkü karşılıklarına çevirir (yalnızca eşleştirme
    içindir; çıktı metinleri DEĞİŞTİRİLMEZ). Böylece 'akit' ile 'sözleşme' eşleşebilir."""
    harita = {"akit": "sözleşme", "akdin": "sözleşmenin", "akdi": "sözleşmeyi", "mukavele": "sözleşme",
              "rıza": "irade", "beyan": "açıklama", "tazmin": "giderim", "zarar ve ziyan": "zarar",
              "hâkim": "hakim", "dava ikame": "dava aç", "müruru zaman": "zamanaşımı", "mütevellit": "doğan",
              "ifa": "ifa", "temerrüt": "temerrüt", "salahiyet": "yetki", "mezun": "yetkili"}
    try:
        for e in json.load(open(DICT_PATH, encoding="utf-8"))["terms"]:
            plain = (e.get("plain") or "").split("/")[0].strip()
            if plain and len(e["term"]) > 3:
                harita.setdefault(_tr_lower(e["term"]), _tr_lower(plain))
    except Exception:
        pass
    anahtarlar = sorted(harita, key=len, reverse=True)
    desen = re.compile(r"\b(" + "|".join(re.escape(k) for k in anahtarlar) + r")")

    def norm(s: str) -> str:
        s = _tr_lower(s).replace("â", "a").replace("î", "i").replace("û", "u")
        return desen.sub(lambda m: harita[m.group(1)], s)

    return norm


def hizala(eski: Dict[int, str], yeni: Dict[int, str], esik: float, madde_agirligi: float = 0.15
           ) -> Tuple[List[Dict], List[Dict]]:
    from sklearn.feature_extraction.text import TfidfVectorizer

    norm = eslesme_normalleyici()
    e_cum = [(no, c) for no, g in eski.items() for c in cumlelere_bol(g)]
    y_cum = [(no, c) for no, g in yeni.items() for c in cumlelere_bol(g)]
    if not e_cum or not y_cum:
        return [], []
    e_no = sorted(eski)
    y_no = sorted(yeni)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    vec.fit([norm(eski[n]) for n in e_no] + [norm(yeni[n]) for n in y_no])

    # Madde düzeyi benzerlik: aynı hükmü anlatan madde çiftine ek puan verilir
    A = (vec.transform([norm(eski[n]) for n in e_no]) @ vec.transform([norm(yeni[n]) for n in y_no]).T).toarray()
    e_idx = {n: i for i, n in enumerate(e_no)}
    y_idx = {n: i for i, n in enumerate(y_no)}

    E = vec.transform([norm(c) for _, c in e_cum])
    Y = vec.transform([norm(c) for _, c in y_cum])
    S = (E @ Y.T).toarray().astype("float32")
    bonus = A[[e_idx[n] for n, _ in e_cum]][:, [y_idx[n] for n, _ in y_cum]].astype("float32")
    C = S + madde_agirligi * bonus

    best_y = C.argmax(axis=1)
    best_e = C.argmax(axis=0)
    ciftler, inceleme = [], []
    for i, j in enumerate(best_y):
        if best_e[j] != i:  # karşılıklı en iyi eşleşme değilse alma
            continue
        kayit = {
            "original": e_cum[i][1], "simplified": y_cum[j][1],
            "eski_madde": e_cum[i][0], "yeni_madde": y_cum[j][0],
            "benzerlik": round(float(S[i, j]), 3), "madde_benzerligi": round(float(bonus[i, j]), 3),
        }
        if S[i, j] >= esik:
            ciftler.append(kayit)
        elif S[i, j] >= esik - 0.10:
            inceleme.append(kayit)
    return ciftler, inceleme


_ESKI_KELIMELER = ["takdirde", "mecburdur", "mecbur", "surette", "sarih", "zımni", "addolunur", "tayin",
                   "tevfikan", "mugayir", "ika ", "ikame", "vukuu", "mütevellit", "ahkâm", "ahkam", "müddet",
                   "hitam", "zail", "salahiyet", "mezun", "akit", "akd", "rıza", "beyan", "dermeyan", "mukavele",
                   "teseyyüp", "mutazarrır", "ittihaz", "nazara", "dahi", "lazımdır", "lâzımdır", "mütekabil"]


def arkaik_sayisi_fn():
    """Metindeki eski/ağır terim sayısı (sözlükteki terimler + sık geçen Osmanlıca kalıplar)."""
    terimler = set(_ESKI_KELIMELER)
    try:
        for e in json.load(open(DICT_PATH, encoding="utf-8"))["terms"]:
            if e.get("replace", True) and len(e["term"]) > 3:
                terimler.add(_tr_lower(e["term"]))
    except Exception:
        pass
    desen = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(terimler, key=len, reverse=True)) + r")")
    return lambda s: len(desen.findall(_tr_lower(s)))


def kalite_filtresi(df: pd.DataFrame, min_kazanc: Optional[float]) -> pd.DataFrame:
    """Yeni metin eski metinden daha az eski/ağır terim içermeli (Ateşman bu iş için uygun
    değil: 'akit, rıza' gibi kısa Osmanlıca kelimeler formülde 'kolay' görünür)."""
    if df.empty:
        return df
    norm = lambda s: re.sub(r"[^\w]", "", _tr_lower(s))  # noqa: E731
    df = df.copy()
    df["neredeyse_ayni"] = [difflib.SequenceMatcher(None, norm(a), norm(b)).ratio() > 0.93
                            for a, b in zip(df["original"], df["simplified"])]
    df["uzunluk_orani"] = df["simplified"].str.split().str.len() / df["original"].str.split().str.len()
    df["atesman_kaynak"] = df["original"].map(lambda t: atesman_readability(t)["score"])
    df["atesman_hedef"] = df["simplified"].map(lambda t: atesman_readability(t)["score"])
    df["atesman_kazanc"] = (df["atesman_hedef"] - df["atesman_kaynak"]).round(2)
    say = arkaik_sayisi_fn()
    df["arkaik_kaynak"] = df["original"].map(say)
    df["arkaik_hedef"] = df["simplified"].map(say)
    maske = (~df["neredeyse_ayni"]) & df["uzunluk_orani"].between(0.5, 1.7) & (df["arkaik_hedef"] <= df["arkaik_kaynak"])
    if min_kazanc is not None:
        maske &= df["atesman_kazanc"] >= min_kazanc
    return df[maske].drop(columns=["neredeyse_ayni"])


def cikti_yollari(sadece: Optional[str]) -> Tuple[str, str]:
    """Tek kanun seçilince ana dosyalar değişmez; ad sonuna kanun çifti eklenir."""
    if not sadece:
        return OUT_CSV, REVIEW_CSV
    if sadece not in {f"{k['eski']}-{k['yeni']}" for k in KANUN_CIFTLERI}:
        raise SystemExit(f"Bilinmeyen kanun çifti: {sadece}")
    return tuple(y.replace(".csv", f"_{sadece}.csv") for y in (OUT_CSV, REVIEW_CSV))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--esik", type=float, default=None,
                    help="Tüm kanunlar için cümle benzerlik eşiği (varsayılan: kanuna özel değerler)")
    ap.add_argument("--min-kazanc", type=float, default=None,
                    help="İsteğe bağlı: Ateşman(yeni) - Ateşman(eski) en az bu kadar olsun (varsayılan: kapalı)")
    ap.add_argument("--sadece", default=None,
                    help="Ör. 818-6098 (yalnızca bu kanun çifti; sonuç ayrı dosyaya yazılır)")
    ap.add_argument("--yenile", action="store_true", help=YARDIM)
    args = ap.parse_args()
    out_csv, review_csv = cikti_yollari(args.sadece)

    os.makedirs(EXT_DIR, exist_ok=True)

    tum, tum_inceleme, eksikler = [], [], []
    for k in KANUN_CIFTLERI:
        etiket = f"{k['eski']}-{k['yeni']}"
        if args.sadece and args.sadece != etiket:
            continue
        print(f"\n=== {k['ad']} ({etiket}) ===")
        eski_m = kanun_metni(k["eski"], k["eski_wipo"], k["eski_wipo_text"])
        yeni_m = kanun_metni(k["yeni"], None, k["yeni_wipo_text"], hf=True)
        if not eski_m or not yeni_m:
            eksik = k["eski"] if not eski_m else k["yeni"]
            print(f"[ATLANDI] {eksik} sayılı kanun metni alınamadı.\n{elle_indirme_notu(eksik)}")
            eksikler.append(eksik)
            continue
        eski, yeni = maddelere_bol(eski_m), maddelere_bol(yeni_m)
        print(f"Madde sayısı: eski {len(eski)}, yeni {len(yeni)}")
        if len(eski) < 20 or len(yeni) < 20:
            print("[ATLANDI] Maddeler ayrıştırılamadı (PDF metni okunamıyor olabilir).")
            continue
        ciftler, inceleme = hizala(eski, yeni, args.esik if args.esik is not None else k["esik"])
        df = kalite_filtresi(pd.DataFrame(ciftler), args.min_kazanc)
        inc = pd.DataFrame(inceleme)
        for d in (df, inc):
            if not d.empty:
                d["kanun_cifti"] = etiket
                d["source"] = [f"Kanun {etiket} (md. {a} -> {b})" for a, b in zip(d["eski_madde"], d["yeni_madde"])]
        print(f"Hizalanan: {len(ciftler)} | filtreden geçen: {len(df)} | inceleme: {len(inceleme)}")
        tum.append(df)
        tum_inceleme.append(inc)

    if not tum or all(d.empty for d in tum):
        raise SystemExit("Hiç çift üretilemedi. Yukarıdaki 'Elle eklemek için' adımlarını uygulayıp tekrar çalıştırın.")
    out = pd.concat(tum, ignore_index=True).drop_duplicates(subset=["original"])
    csv_yaz(out, out_csv, args.yenile)
    csv_yaz(pd.concat(tum_inceleme, ignore_index=True), review_csv, args.yenile)

    print("\n" + "=" * 60)
    print(f"[KAYDEDİLDİ] {out_csv}: {len(out)} çift")
    print(out.groupby("kanun_cifti").size().to_string())
    print(f"Eski terim sayısı ort. (eski -> yeni): {out['arkaik_kaynak'].mean():.2f} -> {out['arkaik_hedef'].mean():.2f}")
    print("\nRastgele 5 örnek:")
    for _, r in out.sample(min(5, len(out)), random_state=1).iterrows():
        print(f"  ESKİ: {r['original']}\n  YENİ: {r['simplified']}  (benzerlik {r['benzerlik']})\n")
    print(f"Eşiğin hemen altındakiler (elle bakmak için): {review_csv}")
    if eksikler:
        print(f"\nAtlanan kanunlar: {eksikler}. Elle ekleyip tekrar çalıştırırsanız veri büyür.")


if __name__ == "__main__":
    main()
