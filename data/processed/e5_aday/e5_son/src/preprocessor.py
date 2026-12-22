"""
Türkçe Hukuki Metin Ön İşleme Modülü (src/preprocessor.py)
===========================================================
Bu modül, Türk hukuku metinlerinin (kanunlar, mahkeme kararları, sözleşmeler vb.)
doğal dil işleme (NLP) ve metin sadeleştirme süreçleri için temizlenmesi,
cümlelere ayrılması, uzun cümlelerin bölünmesi ve yapılandırılması amacıyla
geliştirilmiş kapsamlı bir ön işleme kütüphanesidir.
"""

from __future__ import annotations

import io
import os
import re
import unicodedata
from pathlib import Path
from typing import BinaryIO, List, Optional, Tuple, Union


# Türkçe karakter dönüşüm tabloları ve sabitler
TURKISH_LOWER_MAP = {
    ord("İ"): "i",
    ord("I"): "ı",
}

TURKISH_UPPER_MAP = {
    ord("i"): "İ",
    ord("ı"): "I",
}

# Hukuki cümle bölme bağlaçları (öncelik sırasına göre)
PRIMARY_BREAK_CONJUNCTIONS = [
    "bununla birlikte",
    "bu nedenle",
    "bu sebeple",
    "binaenaleyh",
    "dolayısıyla",
    "nitekim",
    "halbuki",
    "oysaki",
    "oysa",
    "ancak",
    "fakat",
    "lakin",
    "ayrıca",
]

SECONDARY_BREAK_CONJUNCTIONS = [
    "ve/veya",
    "yahut",
    "veya",
    "ve",
]


def turkish_lower(text: str) -> str:
    """
    Türkçe karakter kurallarına uygun şekilde metni küçük harfe dönüştürür.
    ('İ' -> 'i', 'I' -> 'ı' dönüşümleri korunur)

    Args:
        text (str): Dönüştürülecek metin.

    Returns:
        str: Küçük harfe dönüştürülmüş metin.
    """
    if not isinstance(text, str):
        return ""
    return text.translate(TURKISH_LOWER_MAP).lower()


def turkish_upper(text: str) -> str:
    """
    Türkçe karakter kurallarına uygun şekilde metni büyük harfe dönüştürür.
    ('i' -> 'İ', 'ı' -> 'I' dönüşümleri korunur)

    Args:
        text (str): Dönüştürülecek metin.

    Returns:
        str: Büyük harfe dönüştürülmüş metin.
    """
    if not isinstance(text, str):
        return ""
    return text.translate(TURKISH_UPPER_MAP).upper()


# UTF-8 metnin yanlış kodlamayla okunmasından doğan bozulmalar
_KODLAMA_ONARIMI = {
    # UTF-8'in Windows-1252 / ISO-8859-1 olarak yanlış yorumlanması
    "Ã§": "ç", "Ã‡": "Ç",
    "ÄŸ": "ğ", "Äž": "Ğ",
    "Ä±": "ı", "Ä°": "İ",
    "Ã¶": "ö", "Ã–": "Ö",
    "Ã¼": "ü", "Ãœ": "Ü",
    "ÅŸ": "ş", "Åž": "Ş",
    # ISO-8859-9 / Windows-1254 bozuklukları
    "Ý": "İ", "ý": "ı",
    "Þ": "Ş", "þ": "ş",
    "Ð": "Ğ", "ð": "ğ",
}
_GORUNMEZ = re.compile("[\xad\u200b\u200c\u200d\ufeff\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TIPOGRAFI = str.maketrans({
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "′": "'", "‚": "'", "`": "'",
    "—": "-", "–": "-", "―": "-", "−": "-",
})


def onar(text: str) -> str:
    """Yalnız bozulmayı giderir: yanlış kodlama, görünmez karakterler, satır sonu biçimi.

    Kullanıcının yazımına (tırnak, tire, m², ½, büyük/küçük harf, paragraf) dokunmaz.
    """
    if not isinstance(text, str):
        raise TypeError(f"Girdi bir metin (str) olmalıdır, alınan tip: {type(text).__name__}")
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    for bozuk, dogru in _KODLAMA_ONARIMI.items():
        text = text.replace(bozuk, dogru)
    return _GORUNMEZ.sub("", text)


def _uyumluluk(text: str) -> str:
    """NFKC, ama üst/alt simge ve kesirler olduğu gibi kalır (m² -> m2 ve ½ -> 1⁄2 anlamı bozar)."""
    return "".join(c if c.isascii() or unicodedata.decomposition(c).startswith(("<super>", "<sub>", "<fraction>"))
                   else unicodedata.normalize("NFKC", c) for c in text)


def clean_text(text: str) -> str:
    """
    Metni modelin ve ölçütlerin kullandığı ortak biçime getirir: kodlama onarımı, düz tırnak/tire, tek boşluk,
    en fazla bir boş satır. Kullanıcıya gösterilen özgün metin için `onar` kullanın.

    Args:
        text (str): Temizlenecek ham hukuki metin.

    Returns:
        str: Temizlenmiş ve normalize edilmiş metin.
    """
    cleaned = onar(text)
    if not cleaned.strip():
        return ""
    cleaned = _uyumluluk(cleaned).translate(_TIPOGRAFI)
    cleaned = re.sub(r"[^\S\n]+", " ", cleaned)
    cleaned = re.sub(r" +(?=\n)", "", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def yazimi_koru(kaynak: str, cikti: str) -> str:
    """Çıktıdaki sözcüklere kaynaktaki yazımını geri verir (m2 -> m², Ayşe'nin -> Ayşe’nin, "Şirket" -> “Şirket”).

    Yalnız temizlenince aynı olan sözcük ve işaretler değişir; sözcük eklemez ya da silmez.
    """
    for sozcuk in dict.fromkeys(kaynak.split()):
        sozcuk = sozcuk.strip(".,;:!?()\"“”„«»")
        duz = unicodedata.normalize("NFKC", sozcuk).translate(_TIPOGRAFI)
        if duz != sozcuk and re.search(r"\w", duz):
            cikti = re.sub(rf"(?<!\w){re.escape(duz)}(?!\w)", lambda _, yeni=sozcuk: yeni, cikti)
    # Tırnak ve tek başına duran tireler: iki metinde de aynı sayıdaysa sırayla kaynaktaki biçimine döner
    for desen in ('["“”„«»]', r"(?<!\S)[-–—―−](?!\S)"):
        isaretler = re.findall(desen, kaynak)
        if len(re.findall(desen, cikti)) == len(isaretler):
            sira = iter(isaretler)
            cikti = re.sub(desen, lambda _: next(sira), cikti)
    return cikti


_NOKTA = "\uE000"  # Cümle bitirmeyen noktanın yer tutucusu; uzunluğu değiştirmez.
_HARF = "a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛ"
_BUYUK = "A-ZÇĞİÖŞÜÂÎÛ"
# Arkasından özel ad, sayı ya da madde gelen kısaltmalar: noktası hiçbir zaman cümle bitirmez.
_ON_KISALTMA = ("m", "md", "mad", "f", "b", "s", "c", "e", "k", "sf", "tmk", "tbk", "tck", "cmk", "hmk", "iik", "i̇ik",
                "av", "dr", "prof", "doç", "doc", "sn", "bkz", "bşk", "ltd", "şti", "tic", "san", "nak", "inş", "paz", "mah", "cad", "sok")
# Cümle sonunda da bulunabilenler: arkasından büyük harfli sözcük gelirse cümle biter ("Bu bir söz. Taraflar ...").
_SON_KISALTMA = ("vb", "vs", "vd", "söz", "kan", "say", "org", "no")
_NOKTA_KURALLARI = [re.compile(d, re.I if buyukluk else 0) for d, buyukluk in (
    (r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b", True),                      # 01.01.2024
    (r"\b[EK]\.\s*\d{4}/\d+\b", True),                            # E. 2021/1234
    (r"\b\d+\.\d+\b", True),                                      # 1.500
    (r"\bt\.\s?c\.|\ba\.\s?ş\.", True),
    (rf"(?<![{_HARF}])(?:{'|'.join(_ON_KISALTMA)})\.", True),
    (rf"\b(?:fikra|fıkra|bent|bendi|cilt|sayi|sayı|no|kan|söz)\.\s*\d", True),   # sayı. 5
    (rf"\b(?:kan|söz)\.\s*(?:m|md|mad)\b", True),
    # Madde/bent başı: metin ya da satır başında, ayraçtan veya cümle sonundan sonra "1. ", "b. ", "IV. "
    (rf"(?:(?<=^)|(?<=\n)|(?<=[;,:.!?]\s))(?:\d+|[{_HARF}]|[IVXLCDM]+)\.(?=\s)", False),
    # Sıra sayısı: "3. İş Mahkemesi", "II. Bölüm". Yıl ya da "madde 5." gibi bir atıf sayısı cümleyi bitirebilir.
    (r"(?<=\s)(?!(?:1[89]|20)\d\d\.)\d+\.(?=\s)", False),
    (rf"(?<=\s)(?:[{_HARF}]|[IVXLCDM]+)\.(?=\s)", False),
)]
_ATIF_SONU = re.compile(r"\b(?:madde(?:si|nin)?|m\uE000|md\uE000|mad\uE000|fıkra(?:sı)?|bent|bendi|sayfa|sayı|no)\s*$", re.I)
_CUMLE_SONU = re.compile(rf"(?<=[.!?…])\s+(?=[{_BUYUK}\"'“”‘„«(\d])|\n\s*\n\s*")


def _noktalari_maskele(text: str) -> str:
    """Cümle bitirmeyen noktaları aynı uzunlukta bir yer tutucuyla değiştirir."""
    for desen in _NOKTA_KURALLARI:
        def degistir(m):
            sira_sayisi = m[0][:-1].isdigit() and m.start() and text[m.start() - 1] != "\n"
            if sira_sayisi and _ATIF_SONU.search(text[max(0, m.start() - 12):m.start()]):
                return m[0]
            return m[0].replace(".", _NOKTA)
        text = desen.sub(degistir, text)
    for kisa in _SON_KISALTMA:
        text = re.sub(rf"(?<![{_HARF}])({kisa})\.(?!\s+[{_BUYUK}]|\s*$)", rf"\1{_NOKTA}", text,
                      flags=re.I if kisa != "no" else 0)
    return text


def cumle_araliklari(text: str) -> List[Tuple[int, int]]:
    """Cümlelerin `text` içindeki (başlangıç, bitiş) konumları. Metnin kendisi değişmez; aralıkların arasında
    yalnız boşluk ve satır sonu kalır."""
    maskeli = _noktalari_maskele(text)
    sinirlar, bas = [], 0
    for m in _CUMLE_SONU.finditer(maskeli):
        sinirlar.append((bas, m.start()))
        bas = m.end()
    sinirlar.append((bas, len(text)))
    sonuc = []
    for a, b in sinirlar:
        parca = text[a:b]
        if parca.strip():
            sonuc.append((a + len(parca) - len(parca.lstrip()), b - len(parca) + len(parca.rstrip())))
    return sonuc


def split_sentences(text: str) -> List[str]:
    """
    Türkçe ve hukuki kurallara duyarlı cümle bölücü. Kısaltma, atıf, tarih, sıra sayısı ve madde başındaki
    noktalar cümle sonu sayılmaz; kısaltmaların yazımı korunur.

    Args:
        text (str): Cümlelerine ayrılacak hukuki metin.

    Returns:
        List[str]: Ayrılmış ve temizlenmiş cümlelerin listesi.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    temiz = clean_text(text)
    return [temiz[a:b] for a, b in cumle_araliklari(temiz)] or [temiz]


def normalize_legal_text(text: str) -> str:
    """Metni ortak biçime getirir ve atıf boşluğunu düzeltir ('m.12' -> 'm. 12'). Paragraflar korunur.

    Args:
        text (str): Normalize edilecek ham hukuki metin.

    Returns:
        str: Normalize edilmiş metin.
    """
    if not isinstance(text, str) or not text.strip():
        return ""
    return re.sub(r"\b(m|md|mad|f|b)\.(\d+)", r"\1. \2", clean_text(text), flags=re.IGNORECASE)


class BelgeOkunamadi(ValueError):
    """Dosya açıldı ama içinden kullanılabilir metin çıkmadı. İleti doğrudan kullanıcıya gösterilir."""


def read_document(kaynak: Union[str, Path, BinaryIO], ad: Optional[str] = None) -> str:
    """
    TXT, DOCX veya PDF belgesinin metnini paragraf düzeniyle döndürür.

    Args:
        kaynak: Dosya yolu ya da açık ikili dosya nesnesi (ör. Streamlit UploadedFile).
        ad: Dosya nesnesinin adı; verilmezse nesnenin `name` alanı kullanılır. Biçim uzantıdan anlaşılır.

    Raises:
        FileNotFoundError: Dosya yolu yoksa.
        BelgeOkunamadi: Biçim desteklenmiyorsa, belge bozuk, şifreli ya da metinsizse.
        ImportError: DOCX veya PDF kitaplığı kurulu değilse.
    """
    if isinstance(kaynak, (str, os.PathLike)):
        yol = Path(kaynak)
        if not yol.is_file():
            raise FileNotFoundError(f"Belirtilen dosya bulunamadı: {kaynak}")
        veri, ad = yol.read_bytes(), ad or yol.name
    else:
        ad = ad or getattr(kaynak, "name", "")
        if hasattr(kaynak, "seek"):
            kaynak.seek(0)
        veri = kaynak.read()

    okuyucu = {".txt": _txt_oku, ".text": _txt_oku, ".docx": _docx_oku, ".pdf": _pdf_oku}.get(Path(ad).suffix.lower())
    if okuyucu is None:
        raise BelgeOkunamadi(f"Desteklenmeyen dosya biçimi: '{Path(ad).suffix or ad}'. TXT, DOCX ya da PDF yükleyin.")
    metin = re.sub(r"\n{3,}", "\n\n", re.sub(r"[^\S\n]+(?=\n)", "", onar(okuyucu(veri)))).strip()
    if not metin:
        raise BelgeOkunamadi("Belge boş; okunacak metin bulunamadı.")
    return metin


def _txt_oku(veri: bytes) -> str:
    """BOM varsa ona, yoksa UTF-8'e, o da olmazsa Windows Türkçesine göre çözer."""
    if veri.startswith((b"\xff\xfe", b"\xfe\xff")):
        return veri.decode("utf-16")
    if veri.count(0) > len(veri) // 5:  # BOM'suz UTF-16: Latin harflerin üst baytı sıfırdır
        return veri.decode("utf-16-le" if veri[1::2].count(0) >= veri[::2].count(0) else "utf-16-be")
    for kodlama in ("utf-8-sig", "cp1254"):
        try:
            return veri.decode(kodlama)
        except UnicodeDecodeError:
            continue
    return veri.decode("iso-8859-9")


def _docx_oku(veri: bytes) -> str:
    """Paragraf ve tabloları belgedeki sırayla okur."""
    try:
        import docx
        from docx.table import Table
    except ImportError as hata:
        raise ImportError("DOCX okumak için 'python-docx' gerekli: pip install python-docx") from hata
    try:
        belge = docx.Document(io.BytesIO(veri))
    except Exception as hata:
        raise BelgeOkunamadi(f"DOCX dosyası açılamadı, bozuk ya da şifreli olabilir ({type(hata).__name__}).") from hata
    parcalar = []
    for oge in belge.iter_inner_content():
        if isinstance(oge, Table):
            satirlar = []
            for satir in oge.rows:
                hucreler = []  # Birleştirilmiş hücre her sütunda yinelenir; bir kez al
                for hucre in satir.cells:
                    if not hucreler or hucre._tc is not hucreler[-1]._tc:
                        hucreler.append(hucre)
                satirlar.append(" | ".join(h.text.strip() for h in hucreler if h.text.strip()))
            parcalar.append("\n".join(s for s in satirlar if s))
        else:
            parcalar.append(oge.text.strip())
    return "\n\n".join(p for p in parcalar if p)


def _pdf_oku(veri: bytes) -> str:
    try:
        import pypdf
    except ImportError as hata:
        raise ImportError("PDF okumak için 'pypdf' gerekli: pip install pypdf") from hata
    try:
        okuyucu = pypdf.PdfReader(io.BytesIO(veri))
        if okuyucu.is_encrypted and not okuyucu.decrypt(""):
            raise BelgeOkunamadi("PDF parola korumalı. Parolasını kaldırıp yeniden yükleyin.")
        sayfalar = [sayfa.extract_text() or "" for sayfa in okuyucu.pages]
    except BelgeOkunamadi:
        raise
    except Exception as hata:
        raise BelgeOkunamadi(f"PDF dosyası okunamadı, bozuk olabilir ({type(hata).__name__}).") from hata
    if not any(s.strip() for s in sayfalar):
        raise BelgeOkunamadi("Bu PDF'te seçilebilir metin yok; taranmış bir belge olabilir. "
                             "Önce metin tanıma (OCR) uygulayın ya da metni yapıştırın.")
    return satirlari_birlestir("\n".join(s.strip("\n") for s in sayfalar))


_YENI_SATIR = re.compile(rf"^\s*(?:\(?\d+[.)]|\(?[{_HARF}]\)|[IVXLC]+\s*[.)-]|[-•*]\s|(?:EK\s+|GEÇİCİ\s+)?MADDE\b|Madde\s+\d+)")


def satirlari_birlestir(text: str) -> str:
    """PDF satır kaydırmasını geri alır: cümlesi bitmemiş satırı sonrakine bağlar; başlık, madde ve bentleri ayırır."""
    satirlar = onar(text).split("\n")
    sonuc: List[str] = []
    for satir in (s.strip() for s in satirlar):
        onceki = sonuc[-1] if sonuc else ""
        if not satir or not onceki or _YENI_SATIR.match(satir) or onceki.endswith((".", "!", "?", "…", ":", ";")):
            sonuc.append(satir)
        elif onceki.endswith("-") and satir[0].islower() and len(onceki) > 1 and onceki[-2].isalpha():
            sonuc[-1] = onceki[:-1] + satir
        elif satir[0].islower() or satir[0].isdigit() or not onceki.isupper():
            sonuc[-1] = onceki + " " + satir
        else:
            sonuc.append(satir)
    return "\n".join(sonuc)
