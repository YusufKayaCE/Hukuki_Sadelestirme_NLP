"""
Türkçe Metin Sadeleştirme Değerlendirme Metrikleri Modülü (src/metrics.py)
========================================================================
Bu modül, Türkçe hukuki metinlerin sadeleştirilme kalitesini ve okunabilirliğini
ölçmek için gerekli tüm nicel metrikleri (Ateşman Okunabilirlik İndeksi,
Türkçe hece sayımı, ROUGE-1/2/L, BLEU, BERTScore ve toplu değerlendirme) içerir.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Proje içi ön işleme fonksiyonlarının içe aktarılması
try:
    from .preprocessor import clean_text, split_sentences
except ImportError:
    try:
        from preprocessor import clean_text, split_sentences
    except ImportError:
        def clean_text(text: str) -> str:
            """Yedek basit metin temizleyici."""
            return " ".join(text.split())

        def split_sentences(text: str) -> List[str]:
            """Yedek basit cümle bölücü."""
            cleaned = clean_text(text)
            parts = re.split(r"(?<=[.!?])\s+", cleaned)
            return [p.strip() for p in parts if p.strip()]


# Türkçe ünlü harfler (büyük, küçük ve şapkalı ünlüler dahil)
TURKISH_VOWELS = set("aeıioöuüâîûAEIİOÖUÜÂÎÛ")

# Sayıların Türkçe okunuş hece dönüşüm tablosu
DIGIT_SYLLABLES = {
    "0": 2,  # sı-fır
    "1": 1,  # bir
    "2": 2,  # i-ki
    "3": 1,  # üç
    "4": 1,  # dört
    "5": 1,  # beş
    "6": 2,  # al-tı
    "7": 2,  # ye-di
    "8": 2,  # se-kiz
    "9": 2,  # do-kuz
}

TEENS_SYLLABLES = {
    "10": 1,  # on
    "20": 2,  # yir-mi
    "30": 2,  # o-tuz
    "40": 1,  # kırk
    "50": 2,  # el-li
    "60": 2,  # alt-mış
    "70": 2,  # yet-miş
    "80": 2,  # sek-sen
    "90": 2,  # dok-san
}


def _count_number_syllables(num_str: str) -> int:
    """
    Rakamlardan oluşan bir dizgenin Türkçe okunuşundaki hece sayısını hesaplar.
    Örnek: '2024' -> 'iki bin yirmi dört' -> 2 + 1 + 2 + 1 = 6 hece.
    """
    try:
        num = int(num_str)
    except ValueError:
        # Tamsayıya çevrilemiyorsa basamak basamak hecele
        return sum(DIGIT_SYLLABLES.get(d, 1) for d in num_str if d.isdigit())

    if num == 0:
        return 2  # sı-fır

    if num < 0:
        return 2 + _count_number_syllables(str(abs(num)))  # ek-si + ...

    # Trilyon ve üzeri (çoğunlukla dosya/IBAN gibi numaralar) rakam rakam okunur;
    # aksi halde milyar basamağı 999'u aşıp DIGIT_SYLLABLES'ta KeyError verir.
    if num >= 1_000_000_000_000:
        return sum(DIGIT_SYLLABLES[d] for d in num_str if d.isdigit())

    # 1 - 999 aralığındaki sayıların hecesini hesaplayan yardımcı fonksiyon
    def _three_digit_syllables(n: int) -> int:
        s = 0
        hundreds = n // 100
        remainder = n % 100

        if hundreds > 0:
            if hundreds == 1:
                s += 1  # yüz
            else:
                s += DIGIT_SYLLABLES[str(hundreds)] + 1  # örn: i-ki yüz (3)

        tens = (remainder // 10) * 10
        ones = remainder % 10

        if tens > 0:
            s += TEENS_SYLLABLES.get(str(tens), 2)
        if ones > 0:
            s += DIGIT_SYLLABLES[str(ones)]

        return s

    billions = num // 1_000_000_000
    millions = (num % 1_000_000_000) // 1_000_000
    thousands = (num % 1_000_000) // 1_000
    units = num % 1_000

    total_syllables = 0

    if billions > 0:
        total_syllables += _three_digit_syllables(billions) + 2  # mil-yar

    if millions > 0:
        total_syllables += _three_digit_syllables(millions) + 2  # mil-yon

    if thousands > 0:
        if thousands == 1:
            total_syllables += 1  # bin
        else:
            total_syllables += _three_digit_syllables(thousands) + 1  # ... bin

    if units > 0:
        total_syllables += _three_digit_syllables(units)

    return max(1, total_syllables)


def count_syllables_turkish(word: str) -> int:
    """
    Verilen Türkçe kelimenin hece sayısını hesaplar.

    Türkçe sesbiliminde (fonoloji) hece çekirdeği yalnızca bir ünlü harften oluşur.
    Dolayısıyla bir sözcükteki ünlü sayısı, kural olarak hece sayısına eşittir.
    Bu fonksiyon şu özel durumları hassasiyetle ele alır:
      - Alıntı/yabancı kelimelerdeki ardışık ünlüler (saat, şiir, kooperatif, kaos, fail):
        Türkçede çift ünlüler diftonk oluşturmaz, her biri ayrı hecedir (hiatus).
      - Rakamlar ve tarihler (örn: 2024 -> iki bin yirmi dört = 6 hece).
      - Ünsüzlerden oluşan kısaltmalar (örn: TCK -> te-ce-ke = 3 hece).
      - Noktalama işaretlerinden arındırma.

    Args:
        word (str): Hece sayısı hesaplanacak kelime.

    Returns:
        int: Kelimedeki hece sayısı.
    """
    if not isinstance(word, str):
        return 0

    # Noktalama işaretlerini ve kenar boşluklarını temizle
    clean_w = re.sub(r"^[^\w]+|[^\w]+$", "", word.strip(), flags=re.UNICODE)
    if not clean_w:
        return 0

    # Tamamen rakamlardan oluşuyorsa Türkçe okunuş hece sayısını hesapla
    if clean_w.isdigit():
        return _count_number_syllables(clean_w)

    # Kelimedeki ünlü harfleri say
    vowel_count = sum(1 for char in clean_w if char in TURKISH_VOWELS)

    # Hiç ünlü içermeyen ancak harf içeren kısaltmalar (TBMM, TCK, CMK, HMK vb.)
    # Türkçede harf kısaltmaları her harfin sonuna 'e' getirilerek okunur (te-ce-ke).
    if vowel_count == 0:
        letters_only = re.sub(r"[^a-zA-ZçğıöşüÇĞİÖŞÜ]", "", clean_w)
        if letters_only:
            return len(letters_only)
        return 1

    return vowel_count


def atesman_readability(text: str) -> Dict[str, Any]:
    """
    Türkçe metinler için Ender Ateşman (1997) Okunabilirlik İndeksini hesaplar.

    Formül (Ateşman, 1997):
      Ateşman Skoru = 198.825 - 40.175 * (toplam_hece / toplam_kelime) - 2.610 * (toplam_kelime / toplam_cumle)

    Okunabilirlik Düzeyi Skalası:
      - 90 - 100 : Çok kolay (4. sınıf ve altı)
      - 70 - 89  : Kolay (5. ve 6. sınıf)
      - 50 - 69  : Orta zorlukta (7. ve 8. sınıf)
      - 30 - 49  : Zor (Lise düzeyi)
      - 0 - 29   : Çok zor (Akademik / Hukuki metin düzeyi)

    Args:
        text (str): Okunabilirliği değerlendirilecek Türkçe metin.

    Returns:
        Dict[str, Any]: Aşağıdaki bilgileri içeren sözlük:
            - 'score': Ateşman okunabilirlik puanı (0-100 aralığında yuvarlanmış)
            - 'interpretation': Puanın sözel zorluk derecesi
            - 'total_syllables': Metindeki toplam hece sayısı
            - 'total_words': Metindeki toplam kelime sayısı
            - 'total_sentences': Metindeki toplam cümle sayısı
            - 'syllables_per_word': Kelime başına düşen ortalama hece sayısı
            - 'words_per_sentence': Cümle başına düşen ortalama kelime sayısı
    """
    if not isinstance(text, str) or not text.strip():
        return {
            "score": 0.0,
            "interpretation": "Değerlendirilemedi (Metin boş)",
            "total_syllables": 0,
            "total_words": 0,
            "total_sentences": 0,
            "syllables_per_word": 0.0,
            "words_per_sentence": 0.0,
        }

    sentences = split_sentences(text)
    total_sentences = len(sentences)

    # Kelimeleri ayrıştır (noktalama işaretlerinden bağımsız token'lar)
    words = re.findall(r"\b[\wçğıöşüÇĞİÖŞÜ0-9]+\b", text)
    total_words = len(words)

    if total_words == 0:
        return {
            "score": 0.0,
            "interpretation": "Değerlendirilemedi (Kelime bulunamadı)",
            "total_syllables": 0,
            "total_words": 0,
            "total_sentences": total_sentences,
            "syllables_per_word": 0.0,
            "words_per_sentence": 0.0,
        }

    if total_sentences == 0:
        total_sentences = 1

    total_syllables = sum(count_syllables_turkish(w) for w in words)

    syllables_per_word = total_syllables / total_words
    words_per_sentence = total_words / total_sentences

    score = 198.825 - (40.175 * syllables_per_word) - (2.610 * words_per_sentence)

    # Yorumlama skalası
    if score >= 90.0:
        interpretation = "Çok kolay"
    elif score >= 70.0:
        interpretation = "Kolay"
    elif score >= 50.0:
        interpretation = "Orta zorlukta"
    elif score >= 30.0:
        interpretation = "Zor"
    elif score >= 0.0:
        interpretation = "Çok zor"
    else:
        interpretation = "Son Derece Ağır (Ağır Hukuki Dil)"

    return {
        "score": round(score, 2),
        "interpretation": interpretation,
        "difficulty": interpretation,
        "total_syllables": total_syllables,
        "total_words": total_words,
        "total_sentences": total_sentences,
        "syllables_per_word": round(syllables_per_word, 2),
        "words_per_sentence": round(words_per_sentence, 2),
    }


def _tokenize(text: str) -> List[str]:
    """Metni küçük harfli kelime token'larına ayırır."""
    if not text:
        return []
    clean = text.replace("İ", "i").replace("I", "ı").lower()
    return re.findall(r"\b[\wçğıöşü0-9]+\b", clean)


def _get_ngrams(tokens: List[str], n: int) -> Counter[Tuple[str, ...]]:
    """Belirtilen boyutta n-gram sayımlarını döndürür."""
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _lcs_length(seq1: List[str], seq2: List[str]) -> int:
    """İki kelime dizisi arasındaki en uzun ortak alt dizi (LCS) uzunluğunu hesaplar."""
    m, n = len(seq1), len(seq2)
    if m == 0 or n == 0:
        return 0

    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if seq1[i - 1] == seq2[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp
    return dp[n]


def calculate_rouge(reference: str, hypothesis: str) -> Dict[str, Dict[str, float]]:
    """
    Referans ve sadeleştirilmiş (hipotez) metinler arasında ROUGE-1, ROUGE-2
    ve ROUGE-L metriklerini hesaplar.

    Harici kütüphane bağımlılığına gerek kalmaksızın standart ROUGE hesaplamasını
    eksiksiz olarak gerçekleştirir (varsa 'rouge_score' paketi ile de uyumludur).

    Args:
        reference (str): Özgün veya referans metin.
        hypothesis (str): Sadeleştirilmiş üretilen metin.

    Returns:
        Dict[str, Dict[str, float]]: 'rouge1', 'rouge2' ve 'rougeL' anahtarlarını
        ve her biri için 'precision', 'recall', 'fmeasure' değerlerini içeren sözlük.
    """
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)

    def _calc_rouge_n(n: int) -> Dict[str, float]:
        if not ref_tokens or not hyp_tokens:
            return {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}

        ref_ngrams = _get_ngrams(ref_tokens, n)
        hyp_ngrams = _get_ngrams(hyp_tokens, n)

        total_ref = sum(ref_ngrams.values())
        total_hyp = sum(hyp_ngrams.values())

        if total_ref == 0 or total_hyp == 0:
            return {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}

        overlap = sum((hyp_ngrams & ref_ngrams).values())

        precision = overlap / total_hyp
        recall = overlap / total_ref
        fmeasure = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "fmeasure": round(fmeasure, 4),
        }

    def _calc_rouge_l() -> Dict[str, float]:
        if not ref_tokens or not hyp_tokens:
            return {"precision": 0.0, "recall": 0.0, "fmeasure": 0.0}

        lcs = _lcs_length(ref_tokens, hyp_tokens)
        precision = lcs / len(hyp_tokens) if hyp_tokens else 0.0
        recall = lcs / len(ref_tokens) if ref_tokens else 0.0
        fmeasure = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        return {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "fmeasure": round(fmeasure, 4),
        }

    return {
        "rouge1": _calc_rouge_n(1),
        "rouge2": _calc_rouge_n(2),
        "rougeL": _calc_rouge_l(),
    }


def calculate_bleu(reference: str, hypothesis: str) -> Dict[str, Any]:
    """
    Referans ve sadeleştirilmiş metin için yumuşatılmış (smoothed) BLEU skorunu
    ve 1-4 gram hassasiyet (precision) değerlerini hesaplar.

    Kısa metinlerde sıfıra düşmeyi engelleyen Chen & Cherry yumuşatma yaklaşımı
    ve Papineni et al. (2002) brevity penalty algoritması uygulanır.

    Args:
        reference (str): Referans metin.
        hypothesis (str): Sadeleştirilmiş metin.

    Returns:
        Dict[str, Any]: Şu değerleri içeren sözlük:
            - 'bleu': 0.0 ile 1.0 arasında genel BLEU skoru
            - 'precisions': [p1, p2, p3, p4] tekil n-gram hassasiyetleri
            - 'brevity_penalty': Kısalık cezası katsayısı (BP)
            - 'length_ratio': Hipotez/referans uzunluk oranı
            - 'translation_length': Hipotez token sayısı
            - 'reference_length': Referans token sayısı
    """
    ref_tokens = _tokenize(reference)
    hyp_tokens = _tokenize(hypothesis)

    c = len(hyp_tokens)
    r = len(ref_tokens)

    if c == 0 or r == 0:
        return {
            "bleu": 0.0,
            "precisions": [0.0, 0.0, 0.0, 0.0],
            "brevity_penalty": 0.0,
            "length_ratio": 0.0,
            "translation_length": c,
            "reference_length": r,
        }

    # Brevity Penalty (Kısalık Cezası)
    length_ratio = c / r
    if c > r:
        bp = 1.0
    else:
        bp = math.exp(1.0 - (r / c))

    precisions: List[float] = []
    log_sum = 0.0
    weights = [0.25, 0.25, 0.25, 0.25]

    for n in range(1, 5):
        hyp_ngrams = _get_ngrams(hyp_tokens, n)
        ref_ngrams = _get_ngrams(ref_tokens, n)

        total_possible = max(0, c - n + 1)
        matches = sum((hyp_ngrams & ref_ngrams).values())

        # Chen & Cherry Smoothing (Method 1)
        if total_possible == 0:
            p_n = 0.0
        elif matches == 0:
            # Sıfır logaritmayı önlemek için küçük bir yumuşatma payı
            p_n = 0.1 / total_possible
        else:
            p_n = matches / total_possible

        precisions.append(round(p_n, 4))
        if p_n > 0:
            log_sum += weights[n - 1] * math.log(p_n)
        else:
            log_sum += weights[n - 1] * math.log(1e-9)

    bleu_score = bp * math.exp(log_sum)

    return {
        "bleu": round(bleu_score, 4),
        "precisions": precisions,
        "brevity_penalty": round(bp, 4),
        "length_ratio": round(length_ratio, 4),
        "translation_length": c,
        "reference_length": r,
    }


# ---------------------------------------------------------------------------
# SARI (Xu ve ark., 2016) - metin sadeleştirme için standart metrik
# ---------------------------------------------------------------------------
# ROUGE/BLEU yalnızca çıktının referansa ne kadar benzediğine bakar; girdiyi aynen
# kopyalayan bir model de yüksek puan alır. SARI ise kaynak (girdi), çıktı ve
# referans(lar)ı birlikte değerlendirir: doğru eklenen, doğru korunan ve doğru
# silinen n-gramları ödüllendirir. Kopyalama SARI'de düşük puan alır.


def _sari_ngram_scores(src: List[str], pred: List[str], refs: List[List[str]], n: int) -> Tuple[float, float, float]:
    """Tek bir n değeri için (ekleme F1, koruma F1, silme kesinliği) döndürür (EASSE uyumlu)."""
    num_refs = len(refs)
    s_c = _get_ngrams(src, n)
    p_c = _get_ngrams(pred, n)
    r_c: Counter = Counter()
    for r in refs:
        r_c.update(_get_ngrams(r, n))

    # Referans sayısına göre ölçeklenmiş sayımlar
    s_rep = Counter({k: v * num_refs for k, v in s_c.items()})
    p_rep = Counter({k: v * num_refs for k, v in p_c.items()})

    # KEEP
    keep_sys = s_rep & p_rep
    keep_good = keep_sys & r_c
    keep_all = s_rep & r_c
    keep_p_num = sum(keep_good[g] / keep_sys[g] for g in keep_good)
    keep_p = keep_p_num / len(keep_sys) if keep_sys else 0.0
    keep_r_num = sum(keep_good[g] / keep_all[g] for g in keep_good)
    keep_r = keep_r_num / len(keep_all) if keep_all else 0.0
    keep_f = 2 * keep_p * keep_r / (keep_p + keep_r) if (keep_p + keep_r) > 0 else 0.0

    # DELETION (yalnızca kesinlik kullanılır)
    del_sys = s_rep - p_rep
    del_good = del_sys - r_c
    del_p_num = sum(del_good[g] / del_sys[g] for g in del_good)
    del_p = del_p_num / len(del_sys) if del_sys else 0.0

    # ADDITION
    add_sys = set(p_c) - set(s_c)
    add_good = add_sys & set(r_c)
    add_all = set(r_c) - set(s_c)
    add_p = len(add_good) / len(add_sys) if add_sys else 0.0
    add_r = len(add_good) / len(add_all) if add_all else 0.0
    add_f = 2 * add_p * add_r / (add_p + add_r) if (add_p + add_r) > 0 else 0.0

    return add_f, keep_f, del_p


def calculate_sari(source: str, prediction: str, references: Union[str, Sequence[str]]) -> Dict[str, float]:
    """
    Cümle düzeyinde SARI skorunu (0-100) hesaplar.

    Args:
        source: Orijinal (sadeleştirilecek) metin.
        prediction: Modelin ürettiği sade metin.
        references: Bir veya daha fazla insan/altın referans sadeleştirmesi.

    Returns:
        {'sari', 'add', 'keep', 'delete'} (hepsi 0-100).
    """
    if isinstance(references, str):
        references = [references]
    refs = [_tokenize(r) for r in references if r]
    if not refs:
        raise ValueError("SARI için en az bir referans gereklidir.")
    src, pred = _tokenize(source), _tokenize(prediction)

    adds, keeps, dels = [], [], []
    for n in range(1, 5):
        a, k, d = _sari_ngram_scores(src, pred, refs, n)
        adds.append(a); keeps.append(k); dels.append(d)
    add, keep, dele = sum(adds) / 4, sum(keeps) / 4, sum(dels) / 4
    return {
        "sari": round((add + keep + dele) / 3 * 100, 2),
        "add": round(add * 100, 2),
        "keep": round(keep * 100, 2),
        "delete": round(dele * 100, 2),
    }


def corpus_sari(sources: Sequence[str], predictions: Sequence[str], references: Sequence[Union[str, Sequence[str]]]) -> Dict[str, float]:
    """Cümle düzeyi SARI skorlarının ortalamasını döndürür."""
    if not (len(sources) == len(predictions) == len(references)):
        raise ValueError("sources, predictions ve references aynı uzunlukta olmalıdır.")
    scores = [calculate_sari(s, p, r) for s, p, r in zip(sources, predictions, references)]
    if not scores:
        return {"sari": 0.0, "add": 0.0, "keep": 0.0, "delete": 0.0}
    return {k: round(sum(x[k] for x in scores) / len(scores), 2) for k in scores[0]}


_BERTSCORER_CACHE: Dict[str, Any] = {}


def calculate_bertscore(
    references: List[str],
    hypotheses: List[str],
    model_name: str = "dbmdz/bert-base-turkish-cased",
) -> Dict[str, Any]:
    """
    Türkçe BERT modeli kullanarak referans ve hipotez metinleri arasındaki
    semantik benzerliği ölçen BERTScore (Precision, Recall, F1) hesaplar.

    Args:
        references (List[str]): Referans metinler listesi.
        hypotheses (List[str]): Sadeleştirilmiş metinler listesi.
        model_name (str, optional): Kullanılacak önceden eğitilmiş model.
            Varsayılan: 'dbmdz/bert-base-turkish-cased'.

    Raises:
        ValueError: Liste uzunlukları eşleşmiyorsa.
        ImportError: 'bert-score' veya 'torch' kütüphanesi kurulu değilse.

    Returns:
        Dict[str, Any]: Precision, Recall ve F1 listelerini ve ortalamalarını içeren sözlük.
    """
    if len(references) != len(hypotheses):
        raise ValueError(
            f"Referans ve hipotez listelerinin boyutları eşit olmalıdır: "
            f"{len(references)} != {len(hypotheses)}"
        )

    if not references:
        return {
            "precision": [],
            "recall": [],
            "f1": [],
            "mean_precision": 0.0,
            "mean_recall": 0.0,
            "mean_f1": 0.0,
            "model_name": model_name,
        }

    try:
        from bert_score import BERTScorer

        # bert-score, kendi tablosunda olmayan modeller (dbmdz/bert-base-turkish-cased gibi)
        # için num_layers verilmezse KeyError fırlatır. BERT-base (12 katman) için 9. katman
        # bert-score yazarlarının önerdiği değerdir. Model her çağrıda yeniden yüklenmesin
        # diye önbelleğe alınır.
        scorer = _BERTSCORER_CACHE.get(model_name)
        if scorer is None:
            scorer = BERTScorer(model_type=model_name, num_layers=9, lang="tr")
            _BERTSCORER_CACHE[model_name] = scorer

        p_tensor, r_tensor, f1_tensor = scorer.score(cands=hypotheses, refs=references, verbose=False)

        precisions = [round(float(v), 4) for v in p_tensor]
        recalls = [round(float(v), 4) for v in r_tensor]
        f1s = [round(float(v), 4) for v in f1_tensor]

        return {
            "precision": precisions,
            "recall": recalls,
            "f1": f1s,
            "mean_precision": round(float(p_tensor.mean().item()), 4),
            "mean_recall": round(float(r_tensor.mean().item()), 4),
            "mean_f1": round(float(f1_tensor.mean().item()), 4),
            "model_name": model_name,
        }
    except ImportError:
        # bert-score yüklü değilse transformers üzerinden semantik kosinüs benzerliği dene
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModel.from_pretrained(model_name)
            model.eval()

            precisions: List[float] = []
            recalls: List[float] = []
            f1s: List[float] = []

            for ref, hyp in zip(references, hypotheses):
                inputs = tokenizer([hyp, ref], padding=True, truncation=True, return_tensors="pt")
                with torch.no_grad():
                    outputs = model(**inputs)
                    # Havuzlanmış ortalama embedding (mean pooling)
                    embeddings = outputs.last_hidden_state.mean(dim=1)
                    hyp_emb = embeddings[0]
                    ref_emb = embeddings[1]
                    sim = torch.cosine_similarity(hyp_emb.unsqueeze(0), ref_emb.unsqueeze(0)).item()
                    sim_val = max(0.0, min(1.0, float(sim)))

                precisions.append(round(sim_val, 4))
                recalls.append(round(sim_val, 4))
                f1s.append(round(sim_val, 4))

            mean_f1 = sum(f1s) / len(f1s) if f1s else 0.0
            return {
                "precision": precisions,
                "recall": recalls,
                "f1": f1s,
                "mean_precision": round(mean_f1, 4),
                "mean_recall": round(mean_f1, 4),
                "mean_f1": round(mean_f1, 4),
                "model_name": model_name,
            }
        except ImportError:
            raise ImportError(
                "BERTScore hesaplayabilmek için 'bert-score' veya ('transformers' ve 'torch') "
                "kütüphaneleri gereklidir. Lütfen 'pip install bert-score torch transformers' çalıştırınız."
            )


def readability_improvement(original: str, simplified: str) -> Dict[str, Any]:
    """
    Orijinal hukuki metin ile sadeleştirilmiş metin arasındaki Ateşman
    okunabilirlik artışını ve yüzde gelişimini hesaplar.

    Args:
        original (str): Orijinal ağır hukuki metin.
        simplified (str): Sadeleştirilmiş hedef metin.

    Returns:
        Dict[str, Any]: Gelişim farkı ve her iki metnin istatistiklerini içeren sözlük.
    """
    orig_stats = atesman_readability(original)
    simp_stats = atesman_readability(simplified)

    orig_score = orig_stats["score"]
    simp_score = simp_stats["score"]

    score_delta = round(simp_score - orig_score, 2)

    # Yüzdesel gelişim hesabı
    if orig_score != 0:
        pct_improvement = round((score_delta / abs(orig_score)) * 100.0, 2)
    else:
        pct_improvement = 0.0

    return {
        "original_score": orig_score,
        "original_interpretation": orig_stats["interpretation"],
        "simplified_score": simp_score,
        "simplified_interpretation": simp_stats["interpretation"],
        "score_delta": score_delta,
        "percentage_improvement": pct_improvement,
        "improved": score_delta > 0,
        "original_stats": orig_stats,
        "simplified_stats": simp_stats,
    }


def full_evaluation(
    original: str,
    simplified: str,
    reference: Optional[str] = None,
    compute_bertscore: bool = True,
) -> Dict[str, Any]:
    """
    Sadeleştirme çıktısını değerlendirir.

    - Referans (insan/altın sadeleştirme) VARSA: SARI (ana metrik), ROUGE, BLEU ve
      BERTScore referansa göre hesaplanır.
    - Referans YOKSA: ROUGE/BLEU kalite ölçüsü olarak anlamsızdır (girdiyi kopyalayan
      model en yüksek puanı alır). Bu durumda yalnızca okunabilirlik farkı, uzunluk
      oranı, kaynakla kelime örtüşmesi ("ne kadar kopyalandı") ve isteğe bağlı olarak
      anlam korunumu (kaynak ile çıktı arasında BERTScore) raporlanır.

    Args:
        original: Orijinal hukuki metin.
        simplified: Model çıktısı.
        reference: İsteğe bağlı insan referansı.
        compute_bertscore: False ise BERTScore atlanır (arayüzde hız için).
    """
    has_reference = bool(reference and reference.strip())
    target_reference = reference if has_reference else original

    readability_res = readability_improvement(original, simplified)
    rouge_res = calculate_rouge(reference=target_reference, hypothesis=simplified)
    bleu_res = calculate_bleu(reference=target_reference, hypothesis=simplified)
    sari_res = calculate_sari(original, simplified, [reference]) if has_reference else None

    bertscore_res: Optional[Dict[str, Any]] = None
    bertscore_error: Optional[str] = None
    if compute_bertscore:
        try:
            bertscore_res = calculate_bertscore(references=[target_reference], hypotheses=[simplified])
        except Exception as err:
            bertscore_error = str(err)

    orig_words = len(re.findall(r"\b[\wçğıöşüÇĞİÖŞÜ0-9]+\b", original))
    simp_words = len(re.findall(r"\b[\wçğıöşüÇĞİÖŞÜ0-9]+\b", simplified))
    compression_ratio = round(simp_words / orig_words, 4) if orig_words > 0 else 0.0
    length_reduction_pct = round((1.0 - compression_ratio) * 100.0, 2) if orig_words > 0 else 0.0

    # Kaynakla birebir kelime örtüşmesi: 1.0'a yakınsa model metni neredeyse aynen kopyalamıştır.
    src_tokens, out_tokens = set(_tokenize(original)), _tokenize(simplified)
    copy_ratio = round(sum(t in src_tokens for t in out_tokens) / len(out_tokens), 4) if out_tokens else 0.0

    return {
        "readability": readability_res,
        "rouge": rouge_res,
        "bleu": bleu_res,
        "sari": sari_res,
        "bertscore": bertscore_res,
        "bertscore_error": bertscore_error,
        "length_stats": {
            "original_word_count": orig_words,
            "simplified_word_count": simp_words,
            "compression_ratio": compression_ratio,
            "length_reduction_pct": length_reduction_pct,
            "copy_ratio": copy_ratio,
        },
        "has_reference": has_reference,
    }


def batch_evaluation(pairs: List[Dict[str, str]]) -> Any:
    """
    Birden fazla hukuki metin çiftini değerlendirir ve sonuçları bir pandas
    DataFrame tablosu olarak döndürür.

    Her girdi sözlüğü 'original', 'simplified' ve isteğe bağlı 'reference'
    anahtarlarını içermelidir.

    Args:
        pairs (List[Dict[str, str]]): Değerlendirilecek metin çiftleri listesi.

    Raises:
        ValueError: pairs boşsa veya beklenen anahtarları içermiyorsa.

    Returns:
        pd.DataFrame: Her satırında bir metin çiftinin ayrıntılı metriklerinin
        bulunduğu pandas veri çerçevesi.
    """
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("pairs parametresi en az bir metin çifti içeren bir liste olmalıdır.")

    try:
        import pandas as pd
    except ImportError:
        raise ImportError(
            "batch_evaluation fonksiyonu için 'pandas' kütüphanesi gereklidir. "
            "Lütfen 'pip install pandas' komutunu çalıştırınız."
        )

    rows: List[Dict[str, Any]] = []

    for idx, pair in enumerate(pairs, start=1):
        if not isinstance(pair, dict):
            continue

        original = pair.get("original", "")
        simplified = pair.get("simplified", "")
        reference = pair.get("reference")

        eval_res = full_evaluation(
            original=original,
            simplified=simplified,
            reference=reference,
            compute_bertscore=pair.get("compute_bertscore", True),
        )

        readability = eval_res["readability"]
        rouge = eval_res["rouge"]
        bleu = eval_res["bleu"]
        bertscore = eval_res.get("bertscore")
        length_stats = eval_res["length_stats"]

        row = {
            "id": idx,
            "original_atesman": readability["original_score"],
            "simplified_atesman": readability["simplified_score"],
            "atesman_delta": readability["score_delta"],
            "atesman_improvement_pct": readability["percentage_improvement"],
            "original_difficulty": readability["original_interpretation"],
            "simplified_difficulty": readability["simplified_interpretation"],
            "rouge1_f1": rouge["rouge1"]["fmeasure"],
            "rouge2_f1": rouge["rouge2"]["fmeasure"],
            "rougeL_f1": rouge["rougeL"]["fmeasure"],
            "bleu": bleu["bleu"],
            "sari": eval_res["sari"]["sari"] if eval_res.get("sari") else None,
            "copy_ratio": length_stats["copy_ratio"],
            "bertscore_f1": bertscore["mean_f1"] if bertscore else None,
            "original_word_count": length_stats["original_word_count"],
            "simplified_word_count": length_stats["simplified_word_count"],
            "compression_ratio": length_stats["compression_ratio"],
            "length_reduction_pct": length_stats["length_reduction_pct"],
            "has_human_reference": eval_res["has_reference"],
        }
        rows.append(row)

    return pd.DataFrame(rows)
