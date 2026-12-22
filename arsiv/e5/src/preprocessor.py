"""
Türkçe Hukuki Metin Ön İşleme Modülü (src/preprocessor.py)
===========================================================
Bu modül, Türk hukuku metinlerinin (kanunlar, mahkeme kararları, sözleşmeler vb.)
doğal dil işleme (NLP) ve metin sadeleştirme süreçleri için temizlenmesi,
cümlelere ayrılması, uzun cümlelerin bölünmesi ve yapılandırılması amacıyla
geliştirilmiş kapsamlı bir ön işleme kütüphanesidir.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


# Türkçe karakter dönüşüm tabloları ve sabitler
TURKISH_LOWER_MAP = {
    ord("İ"): "i",
    ord("I"): "ı",
}

TURKISH_UPPER_MAP = {
    ord("i"): "İ",
    ord("ı"): "I",
}

# Yaygın hukuki ve genel kısaltmalar listesi (küçük harfli eşleşme için)
LEGAL_ABBREVIATIONS = {
    "m.", "md.", "mad.", "f.", "b.", "vb.", "vs.", "vd.", "s.", "c.",
    "e.", "k.", "no.", "söz.", "kan.", "tmk.", "tbk.", "tck.", "cmk.",
    "hmk.", "iik.", "i̇ik.", "av.", "dr.", "prof.", "doç.", "doc.",
    "sf.", "sn.", "bkz.", "t.c.", "a.ş.", "ltd.", "org.", "say.", "bşk."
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


def clean_text(text: str) -> str:
    """
    Hukuki metinlerdeki fazla boşlukları kaldırır, unicode normalizasyonu yapar
    ve Türkçe hukuki belgelerde sıkça karşılaşılan karakter kodlama (mojibake)
    hatalarını düzeltir.

    Args:
        text (str): Temizlenecek ham hukuki metin.

    Returns:
        str: Temizlenmiş ve normalize edilmiş metin.
    """
    if not isinstance(text, str):
        raise TypeError(f"Girdi bir metin (str) olmalıdır, alınan tip: {type(text).__name__}")

    if not text.strip():
        return ""

    # 1. Unicode Ayrıştırma / Normalizasyon (NFKC)
    cleaned = unicodedata.normalize("NFKC", text)

    # 2. Türkçe Karakter Kodlama (Mojibake / Latin5 / ISO-8859-9 bozulmaları) Düzeltmeleri
    encoding_fixes = {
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
        # Tipografik tırnaklar ve özel işaretler
        "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
        "‘": "'", "’": "'", "′": "'", "‚": "'", "`": "'",
        "—": "-", "–": "-", "―": "-", "−": "-",
        "\xad": "",  # Yumuşak tire (soft hyphen)
        "\u200b": "",  # Sıfır genişlikli boşluk
        "\u200c": "",  # Sıfır genişlikli ayrıcı
        "\u200d": "",  # Sıfır genişlikli bağlayıcı
        "\ufeff": "",  # Byte order mark
        "\u00a0": " ",  # Kırılmaz boşluk (nbsp)
        "\u202f": " ",  # Dar kırılmaz boşluk
    }
    for bad_seq, good_char in encoding_fixes.items():
        if bad_seq in cleaned:
            cleaned = cleaned.replace(bad_seq, good_char)

    # 3. Kontrol karakterlerinin temizlenmesi (satır sonu ve tab hariç)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", cleaned)

    # 4. Satır içi ardışık boşlukların tek boşluğa indirilmesi
    cleaned = re.sub(r"[^\S\r\n]+", " ", cleaned)

    # 5. Satır sonlarındaki gereksiz boşlukların temizlenmesi
    cleaned = re.sub(r" +(?=\n)", "", cleaned)

    # 6. Üç veya daha fazla ardışık satır sonunun en fazla ikiye indirilmesi
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

    return cleaned.strip()


def split_sentences(text: str) -> List[str]:
    """
    Türkçe ve hukuki kurallara duyarlı cümle bölücü.
    Aşağıdaki özel yapıları tespit ederek yanlış cümle bölünmelerini engeller:
      - Hukuki kısaltmalar (m., md., f., b., vb., vs., vd., s., C., E., K., No., Söz., Kan., TMK., TBK., TCK., CMK., HMK., İİK.)
      - Madde ve fıkra atıfları (m.123/2, madde 5, md. 15)
      - Tarih formatları (01.01.2024, 15.03.2021)
      - Numaralı listeler (1., 2., a), b), I., II.)
      - Ondalıklı sayılar ve mahkeme esas/karar numaraları (E. 2021/123, K. 2022/456)

    Args:
        text (str): Cümlelerine ayrılacak hukuki metin.

    Returns:
        List[str]: Ayrılmış ve temizlenmiş cümlelerin listesi.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    clean_inp = clean_text(text)

    # Cümle içi noktaların geçici olarak maskelenmesi için kullanılacak özel yer tutucu
    DOT_MASK = "\uE000"
    SLASH_MASK = "\uE001"

    masked = clean_inp

    # 1. Tarih formatları: 01.01.2024, 1.1.2020 vb.
    def _mask_dates(match: re.Match) -> str:
        return match.group(0).replace(".", DOT_MASK)

    masked = re.sub(r"\b\d{1,2}\.\d{1,2}\.\d{2,4}\b", _mask_dates, masked)

    # 2. Mahkeme Esas ve Karar numaraları: E. 2021/1234, K. 2022/567, E.2020/1 vb.
    def _mask_court_cases(match: re.Match) -> str:
        return match.group(0).replace(".", DOT_MASK)

    masked = re.sub(r"\b[EeKk]\.\s*\d{4}/\d+\b", _mask_court_cases, masked)

    # 3. Ondalıklı sayılar: 3.14, %12.5, 1.500.000 TL
    def _mask_numbers(match: re.Match) -> str:
        return match.group(0).replace(".", DOT_MASK)

    masked = re.sub(r"\b\d+\.\d+\b", _mask_numbers, masked)

    # 4. Madde / Fıkra atıfları: m. 123/2, md. 15, m.12, f. 3, b. 1, madde 5 vb.
    def _mask_article_refs(match: re.Match) -> str:
        return match.group(0).replace(".", DOT_MASK)

    masked = re.sub(
        r"\b(?:m|md|mad|f|fikra|fıkra|b|bent|bendi|c|cilt|s|sayi|sayı|no|kan|söz)\.\s*(?:\d+|[a-zA-ZçğıöşüÇĞİÖŞÜ])",
        _mask_article_refs,
        masked,
        flags=re.IGNORECASE,
    )

    # 5. Bilinen hukuki ve genel kısaltmalar (TMK., TBK., TCK., CMK., HMK., İİK., vb., vs., vd.)
    # Noktadan sonra küçük harf veya rakam geliyorsa ya da parantez/virgül içindeyse kesinlikle kısaltmadır.
    for abbr in LEGAL_ABBREVIATIONS:
        abbr_core = abbr[:-1]  # Noktayı hariç tut
        pattern = rf"(?i)\b{re.escape(abbr_core)}\."
        masked = re.sub(pattern, f"{abbr_core}{DOT_MASK}", masked)

    # 6. Çok harfli diğer kısaltmalar (T.C., A.Ş., Ltd. vb.)
    masked = re.sub(r"(?i)\bt\.c\.", f"T{DOT_MASK}C{DOT_MASK}", masked)
    masked = re.sub(r"(?i)\ba\.ş\.", f"A{DOT_MASK}Ş{DOT_MASK}", masked)

    # 7. Numaralandırılmış liste başları ve alt bentler: "1. ", "2. ", "a) ", "b. ", "I. "
    # Hem satır başı hem de satır içi (ör. "; 1. Ateşli silahlar") durumlarını koru
    # Not: Romen rakamları yalnızca büyük harfle aranır; küçük harfli [ivxlcdm]+ deseni
    # "dil.", "ciddi.", "mil." gibi sıradan kelimelerle biten cümlelerin bölünmesini engelliyordu.
    def _mask_list_bullets(match: re.Match) -> str:
        return match.group(0).replace(".", DOT_MASK)

    masked = re.sub(
        r"(?:^|(?<=[\n;,\s]))(?:\d+|[a-zA-ZçğıöşüÇĞİÖŞÜ]|[IVXLCDM]+)\.\s+",
        _mask_list_bullets,
        masked,
    )

    # 8. Cümle bitiş işaretlerinden bölme: ., !, ?, üç nokta (...)
    # Noktalı virgül (;) sonrası büyük harf geliyorsa veya bağımsız fıkra ise böl
    sentence_split_regex = re.compile(
        r"(?<=[.!?…])\s+(?=[A-ZÇĞİÖŞÜ\"'“\(0-9])|(?:\n\s*\n+)"
    )

    raw_sentences = sentence_split_regex.split(masked)

    sentences: List[str] = []
    for s in raw_sentences:
        # Maskelenmiş noktaları geri aç
        restored = s.replace(DOT_MASK, ".").replace(SLASH_MASK, "/").strip()
        if restored:
            sentences.append(restored)

    return sentences if sentences else [clean_inp]


def strip_legal_headers(text: str) -> str:
    """Metnin başındaki mevzuat başlığı, madde ve fıkra numaralarını temizler.
    
    Örnek:
        'Türk Ceza Kanunu | MADDE 6 (1) Ceza kanunlarının...' -> 'Ceza kanunlarının...'
    """
    if not isinstance(text, str):
        return ""
    # 'Kanun Adı | MADDE X' veya 'MADDE X -' veya 'Ek Madde X'
    cleaned = re.sub(r"^[^|\n]+?\|\s*MADDE\s*\d+\s*(?:\([^)]+\))?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"^MADDE\s*\d+\s*(?:[-–:]|\([^)]+\))\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\(\d+\)\s*", "", cleaned)  # '(1) ' gibi fıkra başlarını temizle
    return cleaned.strip()


def syntactic_simplification(sentence: str, max_words_threshold: int = 35) -> str:
    """Aşırı uzun, çok eylemli hukuki cümleleri sentaktik olarak sadeleştirir.
    
    Noktalı virgüllerle ve bağlaçlarla uzatılmış fıkraları doğal kısa cümlelere dönüştürür.
    """
    words = sentence.split()
    if len(words) <= max_words_threshold:
        return sentence

    # Noktalı virgüller (;) genellikle bağımsız hüküm cümleleridir
    if ";" in sentence:
        parts = [p.strip() for p in sentence.split(";") if len(p.strip().split()) >= 4]
        if len(parts) >= 2:
            return ". ".join(p[0].upper() + p[1:] if len(p) > 1 else p for p in parts) + "."

    return sentence


def split_long_sentences(text: str, max_words: int = 40) -> List[str]:
    """
    Aşırı uzun hukuki cümleleri, anlam bütünlüğünü koruyacak şekilde doğal kırılma
    noktalarından (noktalı virgül, 'ancak', 'fakat', 'bununla birlikte', 'ayrıca',
    've', 'veya' vb. bağlaçlar) böler.

    Args:
        text (str): Bölünecek uzun cümle veya metin.
        max_words (int, optional): Bir cümlenin izin verilen azami kelime sayısı.
            Varsayılan değer: 40.

    Returns:
        List[str]: Sadeleştirilmiş ve daha kısa parçalara bölünmüş cümleler listesi.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    initial_sentences = split_sentences(text)
    final_sentences: List[str] = []

    for sentence in initial_sentences:
        words = sentence.split()
        if len(words) <= max_words:
            final_sentences.append(sentence)
            continue

        chunks = _break_single_long_sentence(sentence, max_words)
        final_sentences.extend(chunks)

    return final_sentences


def _break_single_long_sentence(sentence: str, max_words: int) -> List[str]:
    """
    Tek bir uzun cümleyi öncelikli bağlaçlar ve noktalama işaretlerini kullanarak
    daha kısa ve bağımsız parçalara böler.
    """
    # 1. Noktalı virgül (;) kontrolü
    if ";" in sentence:
        semicolon_parts = [p.strip() for p in sentence.split(";") if p.strip()]
        result: List[str] = []
        for part in semicolon_parts:
            if not part.endswith((".", "!", "?")):
                part = part + "."
            part = _capitalize_first(part)
            if len(part.split()) > max_words:
                result.extend(_break_by_conjunctions(part, max_words))
            else:
                result.append(part)
        return result

    # 2. Bağlaçlarla bölme
    return _break_by_conjunctions(sentence, max_words)


def _break_by_conjunctions(sentence: str, max_words: int) -> List[str]:
    """
    Cümleyi birincil ve ikincil hukuki bağlaçlar üzerinden böler.
    """
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]

    ending_punct = "."
    if sentence.endswith((".", "!", "?")):
        ending_punct = sentence[-1]
        raw_sentence = sentence[:-1].strip()
    else:
        raw_sentence = sentence.strip()

    # Öncelikli bağlaçları ara
    for conj in PRIMARY_BREAK_CONJUNCTIONS:
        pattern = rf"(?:,\s*)?\b({re.escape(conj)})\b"
        match = re.search(pattern, raw_sentence, flags=re.IGNORECASE)
        if match:
            start_idx = match.start()

            part1 = raw_sentence[:start_idx].strip()
            part2 = raw_sentence[start_idx:].strip()

            if part1.endswith(","):
                part1 = part1[:-1].strip()

            if len(part1.split()) >= 4 and len(part2.split()) >= 4:
                p1_formatted = _capitalize_first(part1) + "."
                p2_formatted = _capitalize_first(part2) + ending_punct

                res: List[str] = []
                if len(p1_formatted.split()) > max_words:
                    res.extend(_break_by_conjunctions(p1_formatted, max_words))
                else:
                    res.append(p1_formatted)

                if len(p2_formatted.split()) > max_words:
                    res.extend(_break_by_conjunctions(p2_formatted, max_words))
                else:
                    res.append(p2_formatted)
                return res

    # İkincil bağlaçlar (örneğin ', ve ' veya ', veya ')
    for conj in SECONDARY_BREAK_CONJUNCTIONS:
        pattern = rf",\s*({re.escape(conj)})\b"
        match = re.search(pattern, raw_sentence, flags=re.IGNORECASE)
        if match:
            start_idx = match.start()
            end_idx = match.end()

            part1 = raw_sentence[:start_idx].strip()
            part2 = raw_sentence[end_idx:].strip()

            if len(part1.split()) >= 4 and len(part2.split()) >= 4:
                p1_formatted = _capitalize_first(part1) + "."
                p2_formatted = f"Ayrıca {_lowercase_first(part2)}{ending_punct}"

                res: List[str] = []
                if len(p1_formatted.split()) > max_words:
                    res.extend(_break_by_conjunctions(p1_formatted, max_words))
                else:
                    res.append(p1_formatted)

                if len(p2_formatted.split()) > max_words:
                    res.extend(_break_by_conjunctions(p2_formatted, max_words))
                else:
                    res.append(p2_formatted)
                return res

    return [sentence]


def _capitalize_first(text: str) -> str:
    """Metnin ilk harfini Türkçe kurallarına göre büyütür."""
    if not text:
        return ""
    first_char = text[0]
    return turkish_upper(first_char) + text[1:]


def _lowercase_first(text: str) -> str:
    """Metnin ilk harfini Türkçe kurallarına göre küçültür."""
    if not text:
        return ""
    first_char = text[0]
    return turkish_lower(first_char) + text[1:]


def extract_articles(text: str) -> List[Dict[str, str]]:
    """
    Mevzuat veya hukuki belgelerdeki madde numaralarını, başlıklarını ve
    madde içeriklerini tespit ederek yapılandırılmış bir liste olarak çıkarır.

    Desteklenen madde formatları:
      - MADDE 1 – ...
      - Madde 2 - ...
      - Madde 3: ...
      - Madde 4. ...
      - Ek Madde 1 – ...
      - Geçici Madde 2 – ...
      - m. 1 – ...

    Args:
        text (str): Hukuki kanun, tüzük, yönetmelik veya sözleşme metni.

    Returns:
        List[Dict[str, str]]: Her bir madde için şu anahtarları içeren sözlük listesi:
            - 'article_no': Madde numarası (örn: "MADDE 1", "Ek Madde 2")
            - 'title': Madde başlığı (varsa parantez veya tire sonrası başlık)
            - 'content': Maddenin tam metin içeriği
            - 'raw_text': Maddenin başlığıyla birlikte ham metni
    """
    if not isinstance(text, str) or not text.strip():
        return []

    cleaned = clean_text(text)

    article_header_regex = re.compile(
        r"(?:^|\n)\s*"
        r"(?P<article_no>(?:Ek\s+|Geçici\s+)?(?:MADDE|Madde|m\.|md\.)\s*\d+[a-zA-ZçğıöşüÇĞİÖŞÜ]?)"
        r"(?:\s*[-–—:\.]\s*|\s+)"
        r"(?P<header_rest>[^\n\r]*)",
        flags=re.IGNORECASE,
    )

    matches = list(article_header_regex.finditer(cleaned))
    if not matches:
        return []

    articles: List[Dict[str, str]] = []

    for i, match in enumerate(matches):
        article_no = match.group("article_no").strip()
        header_rest = match.group("header_rest").strip()

        start_pos = match.start()
        end_pos = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned)

        raw_block = cleaned[start_pos:end_pos].strip()

        title = ""
        content = ""

        # Parantez içi başlık kontrolü: "(Amaç)"
        paren_title_match = re.match(r"^\((?P<title>[^\)]+)\)\s*(?P<content>[\s\S]*)$", header_rest)
        if paren_title_match:
            title = paren_title_match.group("title").strip()
            subsequent_text = cleaned[match.end():end_pos].strip()
            inline_content = paren_title_match.group("content").strip()
            content = f"{inline_content}\n{subsequent_text}".strip() if inline_content else subsequent_text
        else:
            dash_title_match = re.match(r"^(?P<title>[^–—\n]+?)\s*[-–—]\s*(?P<content>.*)$", header_rest)
            if dash_title_match and len(dash_title_match.group("title").split()) <= 6:
                title = dash_title_match.group("title").strip()
                subsequent_text = cleaned[match.end():end_pos].strip()
                inline_content = dash_title_match.group("content").strip()
                content = f"{inline_content}\n{subsequent_text}".strip() if inline_content else subsequent_text
            else:
                subsequent_text = cleaned[match.end():end_pos].strip()
                content = f"{header_rest}\n{subsequent_text}".strip() if header_rest else subsequent_text

        articles.append({
            "article_no": article_no,
            "title": title,
            "content": content,
            "raw_text": raw_block,
        })

    return articles


def normalize_legal_text(text: str) -> str:
    """
    Hukuki metin için tam ön işleme hattı (pipeline):
      1. Karakter temizleme ve unicode normalizasyonu
      2. Hukuki atıf biçimlerinin standartlaştırılması (örn: 'm.12' -> 'm. 12')
      3. Cümle tespiti ve düzenli biçimde birleştirilmesi

    Args:
        text (str): Normalize edilecek ham hukuki metin.

    Returns:
        str: Normalize edilmiş ve temizlenmiş nihai metin.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Temel temizlik
    cleaned = clean_text(text)

    # 2. Hukuki atıflarda boşluk standardizasyonu
    standardized = re.sub(
        r"\b(m|md|mad|f|b)\.(\d+)",
        r"\1. \2",
        cleaned,
        flags=re.IGNORECASE,
    )

    standardized = re.sub(
        r"\b(madde|mad\.)\s+(\d+)",
        r"Madde \2",
        standardized,
        flags=re.IGNORECASE,
    )

    # 3. Cümleleri ayır ve temiz biçimde birleştir
    sentences = split_sentences(standardized)
    normalized = " ".join(sentences)

    return normalized.strip()


def read_document(file_path: Union[str, Path]) -> str:
    """
    PDF, DOCX veya TXT biçimindeki hukuki belgeleri okur ve düz metin olarak döndürür.
    Farklı karakter kodlamalarını (UTF-8, UTF-8-SIG, CP1254, ISO-8859-9) otomatik dener.

    Args:
        file_path (Union[str, Path]): Okunacak belgenin tam dosya yolu.

    Raises:
        FileNotFoundError: Belirtilen dosya mevcut değilse.
        ValueError: Desteklenmeyen bir dosya uzantısı verilmişse.
        ImportError: PDF veya DOCX kütüphaneleri eksikse.
        RuntimeError: Belge okunurken beklenmeyen bir hata oluşursa.

    Returns:
        str: Belgeden okunan ve temizlenen düz metin.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Belirtilen dosya bulunamadı: {file_path}")

    suffix = path.suffix.lower()

    if suffix in [".txt", ".text"]:
        return _read_txt_file(path)
    elif suffix in [".docx"]:
        return _read_docx_file(path)
    elif suffix in [".pdf"]:
        return _read_pdf_file(path)
    else:
        raise ValueError(
            f"Desteklenmeyen dosya formatı: '{suffix}'. "
            f"Yalnızca .txt, .docx ve .pdf dosyaları desteklenmektedir."
        )


def _read_txt_file(path: Path) -> str:
    """Metin dosyasını Türkçe karakter kodlamalarını deneyerek okur."""
    encodings = ["utf-8", "utf-8-sig", "cp1254", "iso-8859-9", "latin1"]
    last_error: Optional[Exception] = None

    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                content = f.read()
            return clean_text(content)
        except (UnicodeDecodeError, UnicodeError) as err:
            last_error = err
            continue

    raise RuntimeError(
        f"'{path.name}' dosyası desteklenen kodlamalarla okunamadı. "
        f"Son hata: {last_error}"
    )


def _read_docx_file(path: Path) -> str:
    """DOCX dosyasını python-docx kütüphanesi kullanarak okur."""
    try:
        import docx
    except ImportError:
        raise ImportError(
            "DOCX dosyalarını okumak için 'python-docx' kütüphanesi gereklidir. "
            "Lütfen 'pip install python-docx' komutunu çalıştırınız."
        )

    try:
        doc = docx.Document(str(path))
        paragraphs: List[str] = []

        for p in doc.paragraphs:
            text = p.text.strip()
            if text:
                paragraphs.append(text)

        for table in doc.tables:
            for row in table.rows:
                row_texts = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_texts:
                    paragraphs.append(" | ".join(row_texts))

        full_text = "\n\n".join(paragraphs)
        return clean_text(full_text)
    except Exception as err:
        raise RuntimeError(f"DOCX dosyası okunurken hata oluştu: {err}")


def _read_pdf_file(path: Path) -> str:
    """PDF dosyasını pypdf, pdfplumber veya PyPDF2 kullanarak okur."""
    try:
        import pypdf
        reader = pypdf.PdfReader(str(path))
        pages_text: List[str] = []
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                pages_text.append(extracted)
        if pages_text:
            return clean_text("\n\n".join(pages_text))
    except ImportError:
        pass
    except Exception:
        pass

    try:
        import pdfplumber
        pages_text = []
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text()
                if extracted:
                    pages_text.append(extracted)
        if pages_text:
            return clean_text("\n\n".join(pages_text))
    except ImportError:
        pass
    except Exception:
        pass

    try:
        import PyPDF2
        reader = PyPDF2.PdfReader(str(path))
        pages_text = []
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                pages_text.append(extracted)
        if pages_text:
            return clean_text("\n\n".join(pages_text))
    except ImportError:
        pass
    except Exception:
        pass

    raise ImportError(
        "PDF dosyasını okumak için 'pypdf' veya 'pdfplumber' kütüphanesi kurulu olmalıdır. "
        "Lütfen 'pip install pypdf' veya 'pip install pdfplumber' komutunu çalıştırınız."
    )
