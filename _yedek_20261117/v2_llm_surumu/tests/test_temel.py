"""Temel birim testleri: python -m pytest tests -q"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dictionary_helper import LegalDictionaryHelper  # noqa: E402
from src.metrics import atesman_readability, calculate_sari, full_evaluation  # noqa: E402
from src.preprocessor import split_sentences  # noqa: E402


@pytest.fixture(scope="module")
def helper():
    return LegalDictionaryHelper()


def test_cumle_bolme_kisaltma_ve_tarih_korunur():
    t = "Sanık hakkında TCK m. 25/1 uyarınca karar verildi. Mahkeme 01.01.2024 tarihinde toplandı."
    assert split_sentences(t) == [
        "Sanık hakkında TCK m. 25/1 uyarınca karar verildi.",
        "Mahkeme 01.01.2024 tarihinde toplandı.",
    ]


def test_atesman_sade_metin_daha_yuksek():
    zor = "Müstecir, akit müddetince tediyesini taahhüt eylediği kira bedelini muacceliyet kesbettiği tarihten itibaren ifa etmediği takdirde temerrüde düşer."
    kolay = "Kiracı kirayı zamanında ödemezse borcunu geciktirmiş olur."
    assert atesman_readability(kolay)["score"] > atesman_readability(zor)["score"]


def test_sari_kopyalamayi_cezalandirir():
    src = "Müstecir kira bedelini muaccel olduğu tarihte ifa etmekle yükümlüdür."
    ref = "Kiracı, kirayı ödeme zamanı geldiğinde ödemek zorundadır."
    kopya = calculate_sari(src, src, [ref])["sari"]
    iyi = calculate_sari(src, "Kiracı kirayı ödeme zamanı gelince ödemek zorundadır.", [ref])["sari"]
    assert iyi > kopya + 20


def test_full_evaluation_referanssiz_sari_yok():
    r = full_evaluation("Müstecir borcunu ifa etti.", "Kiracı borcunu ödedi.", compute_bertscore=False)
    assert r["sari"] is None and r["has_reference"] is False
    assert 0.0 <= r["length_stats"]["copy_ratio"] <= 1.0


def test_sozluk_ekleri_bozmaz(helper):
    t = "Mahkeme, kararında borçlunun temerrüde düştüğünü tespit etmiştir."
    out = helper.annotate_text(t, mode="replace")
    # Ek almış terimler silinmez; yaygın kelimeler (karar, borçlu) değiştirilmez
    assert "kararında" in out and "borçlunun" in out
    assert "yargı kararı" not in out


def test_sozluk_eski_terimleri_aciklar(helper):
    out = helper.replace_terms("Müstecir muaccel kira bedelini ödemedi.")
    assert "Müstecir [kiracı]" in out
    assert "muaccel [vadesi gelmiş]" in out


def test_hibrit_model_olmadan_calisir():
    from src.model import HybridSimplifier

    h = HybridSimplifier(model_name_or_path=None)
    r = h.simplify("Müstecir kira bedelini ifa etmedi. Mahkeme davayı kabul etti.")
    assert len(r["simplified_sentences"]) == 2
    assert "[kiracı]" in r["simplified_text"]
