"""Kontrol listeli hakem cevabının ayrıştırılması (ISTEM_SURUMU 3): python -m pytest tests -q"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from sade_ornekler import HAKEM_ISTEMI, hakem_karari  # noqa: E402


def test_tum_maddeler_yok_ise_gecer():
    cevap = "1. YOK\n2. YOK\n3. YOK\n4. YOK\n5. YOK\n6. YOK\nKARAR: EVET"
    assert hakem_karari(cevap) is True


def test_hata_bulunursa_reddeder():
    cevap = "1. VAR - izin verme yükümlülüğü işçiye geçmiş\n2. YOK\nKARAR: HAYIR"
    assert hakem_karari(cevap) is False


@pytest.mark.parametrize("cevap", ["", "1. YOK\n2. YOK", "KARAR: belki", "Cevap: EVET"])
def test_karar_satiri_yoksa_ya_da_belirsizse_reddeder(cevap):
    assert hakem_karari(cevap) is False


def test_buyuk_kucuk_harf_ve_noktalama_onemsiz():
    assert hakem_karari("...\nkarar: Evet.") is True
    assert hakem_karari("...\n**KARAR:** HAYIR") is False


def test_son_karar_satiri_gecerlidir():
    assert hakem_karari("KARAR: EVET\nDüzeltme: 3. madde VAR.\nKARAR: HAYIR") is False


def test_istem_yer_tutuculari_ve_uc_hata_turu():
    metin = HAKEM_ISTEMI.format(a="A cümlesi", b="B cümlesi")
    assert "A cümlesi" in metin and "B cümlesi" in metin and "KARAR:" in metin
    for anahtar in ("terim", "yükümlü", "kapsam"):
        assert anahtar in metin.lower()
