"""Hukuki Metin Sadeleştirme - Türkçe NLP Projesi"""

from __future__ import annotations

# Hukuki Terimler Sözlüğü ve Morfoloji Yardımcısı
from .dictionary_helper import (
    LegalDictionaryHelper,
    annotate_text,
    find_legal_terms,
    generate_glossary,
    get_dictionary_helper,
    turkish_lower,
)

# Ön İşleme Modülü (mevcutsa dışa aktar)
try:
    from .preprocessor import (
        clean_text,
        split_sentences,
        split_long_sentences,
        extract_articles,
        normalize_legal_text,
        read_document,
    )
except ImportError:
    pass

# Değerlendirme Metrikleri Modülü (mevcutsa dışa aktar)
try:
    from .metrics import (
        count_syllables_turkish,
        atesman_readability,
        calculate_rouge,
        calculate_bleu,
        calculate_bertscore,
        readability_improvement,
        full_evaluation,
        batch_evaluation,
    )
except ImportError:
    pass

__all__ = [
    # Hukuki Sözlük Yardımcısı
    "LegalDictionaryHelper",
    "find_legal_terms",
    "annotate_text",
    "generate_glossary",
    "get_dictionary_helper",
    "turkish_lower",
    # Ön İşleme
    "clean_text",
    "split_sentences",
    "split_long_sentences",
    "extract_articles",
    "normalize_legal_text",
    "read_document",
    # Metrikler
    "count_syllables_turkish",
    "atesman_readability",
    "calculate_rouge",
    "calculate_bleu",
    "calculate_bertscore",
    "readability_improvement",
    "full_evaluation",
    "batch_evaluation",
]
