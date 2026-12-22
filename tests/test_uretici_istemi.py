"""Aşama 1 (spec S30/S31): çözümle-sonra-yaz üretici istemi ve çerçeve hakemi: python -m pytest tests -q"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from sade_ornekler import (CERCEVE_HAKEM_ISTEMI, CERCEVE_HAKEM_ISTEMI_V2, CERCEVE_HAKEM_ISTEMI_V3, ORNEKLER, ORNEK_COZUMLEMELERI, URETICI_ISTEMI,  # noqa: E402
                           hakem_karari, hakem_oyu, sade_ayikla, uretici_mesajlari)
from sade_filtreler import kucuk  # noqa: E402
from vllm_uret import dusunceyi_at, dusunceyi_ayir, harmony_ayir  # noqa: E402


def test_sade_satiri_ayiklanir():
    cevap = "ÇÖZÜMLEME: Özne: işveren | Hüküm: zorunluluk\nSADE: İşveren ücreti öder."
    assert sade_ayikla(cevap) == "İşveren ücreti öder."


def test_cok_satirli_sade_tek_paragraf_olur_ve_son_sade_gecerlidir():
    cevap = "SADE: taslak.\nÇÖZÜMLEME: düzeltme\n**SADE:** İşveren ücreti öder.\nİşçi çalışır."
    assert sade_ayikla(cevap) == "İşveren ücreti öder. İşçi çalışır."


@pytest.mark.parametrize("cevap", ["", "ÇÖZÜMLEME: yalnız çözümleme var", "İşveren ücreti öder."])
def test_sade_satiri_yoksa_bos_doner(cevap):
    assert sade_ayikla(cevap) == ""     # boş metin kontrol()'de biçim retti olur


def test_few_shot_mesajlari_cozumleme_ve_ornek_sade_metni_icerir():
    assert len(ORNEK_COZUMLEMELERI) == len(ORNEKLER) == 8
    m = uretici_mesajlari("Kiracı kirayı öder.")
    assert m[0]["role"] == "system" and m[0]["content"] == URETICI_ISTEMI
    asistan = [x["content"] for x in m if x["role"] == "assistant"]
    assert [sade_ayikla(a) for a in asistan] == [s for _, s in ORNEKLER]
    assert all(a.startswith("ÇÖZÜMLEME:") for a in asistan)
    assert m[-1] == {"role": "user", "content": "Kanun metni: Kiracı kirayı öder."}


def test_cerceve_hakemi_yer_tutuculari_ve_karar_satiri():
    metin = CERCEVE_HAKEM_ISTEMI.format(a="A cümlesi", b="B cümlesi")
    assert "A cümlesi" in metin and "B cümlesi" in metin and "KARAR:" in metin
    for alan in ("özne", "karşı taraf", "kip", "koşul", "istisna", "kapsam", "terim"):
        assert alan in kucuk(metin)
    assert hakem_karari("ÇERÇEVE A: ...\nFARKLAR: yok\nKARAR: EVET") is True


def test_dusunce_bolumu_atilir():
    assert dusunceyi_at("<think>uzun düşünce</think>\n\nKARAR: EVET") == "KARAR: EVET"
    assert dusunceyi_at("KARAR: HAYIR") == "KARAR: HAYIR"
    # Kapanmamış düşünce (token sınırında kesilmiş): karar yok sayılır
    assert dusunceyi_at("<think>yarım kalan") == ""


def test_dusunce_ayrilir_ve_saklanabilir():
    assert dusunceyi_ayir("<think>alan alan</think>\nKARAR: EVET") == ("KARAR: EVET", "alan alan")
    assert dusunceyi_ayir("KARAR: HAYIR") == ("KARAR: HAYIR", "")
    assert dusunceyi_ayir("<think>yarım kalan") == ("", "yarım kalan")


def test_hakem_oyu_esik_kadar_hayir_reddeder():
    evet, hayir, bos = "KARAR: EVET", "KARAR: HAYIR", ""
    assert hakem_oyu([evet, hayir, evet], en_az_hayir=2) is True
    assert hakem_oyu([hayir, hayir, evet], en_az_hayir=2) is False
    assert hakem_oyu([evet, hayir, evet], en_az_hayir=1) is False
    assert hakem_oyu([evet, bos, hayir], en_az_hayir=2) is False   # okunamayan cevap HAYIR sayılır


def test_cerceve_v2_sonuc_satiri_ister_ve_sade_karsiliklari_hata_saymaz():
    metin = CERCEVE_HAKEM_ISTEMI_V2.format(a="A cümlesi", b="B cümlesi")
    assert "A: A cümlesi" in metin and "B: B cümlesi" in metin
    assert "SONUÇ" in metin and "KARAR: EVET" in metin and "KARAR: HAYIR" in metin
    assert "tescil → kayıt" in metin and "fesih → iptal" in metin
    for alan in ("özne", "karşı taraf", "kip", "koşul", "istisna", "kapsam", "terim"):
        assert alan in kucuk(metin)


def test_cerceve_v3_rol_ve_oge_adimlari_ister():
    metin = CERCEVE_HAKEM_ISTEMI_V3.format(a="A cümlesi", b="B cümlesi")
    assert "A: A cümlesi" in metin and "B: B cümlesi" in metin
    for adim in ("ROLLER:", "ÖĞELER:", "EKLER:", "FARKLAR:", "SONUÇ:", "KARAR: EVET", "KARAR: HAYIR"):
        assert adim in metin
    assert "tescil → kayıt" in metin and "fesih → iptal" in metin


def test_cerceve_v3_gelistirme_a1_hatalarindan_ornek_icermez():
    # a1 ölçümü sızmasın: kaçan a1 hatalarının ifadeleri istemde geçmemeli
    metin = kucuk(CERCEVE_HAKEM_ISTEMI_V3)
    for ifade in ("bundan dolayı", "katıldığı", "kendisinden kaynaklanmayan", "icrası kapsamında",
                  "zorunlu olduğu takdirde", "yarar sağlanmasına", "kredi işlem", "denetime"):
        assert ifade not in metin


def test_harmony_cevap_final_kanalindan_dusunce_analysis_kanalindan():
    # gpt-oss, skip_special_tokens=False: üretim "<|start|>assistant" sonrasından başlar
    metin = ("<|channel|>analysis<|message|>A ile B'yi karşılaştır. KARAR: HAYIR olabilir mi?<|end|>"
             "<|start|>assistant<|channel|>final<|message|>FARKLAR: yok\nKARAR: EVET<|return|>")
    assert harmony_ayir(metin) == ("FARKLAR: yok\nKARAR: EVET", "A ile B'yi karşılaştır. KARAR: HAYIR olabilir mi?")


def test_harmony_final_yoksa_cevap_bos():
    # token sınırında kesilmiş: final kanalı yok -> okunamayan cevap (HAYIR sayılır)
    assert harmony_ayir("<|channel|>analysis<|message|>uzun düşünce") == ("", "uzun düşünce")


def test_harmony_isaretsiz_metin_dusunce_ayir_gibi_davranir():
    assert harmony_ayir("KARAR: HAYIR") == ("KARAR: HAYIR", "")
    assert harmony_ayir("<think>x</think>KARAR: EVET") == ("KARAR: EVET", "x")


def test_harmony_final_sonu_isaretsiz_ya_da_end_ile_biter():
    assert harmony_ayir("<|channel|>final<|message|>KARAR: EVET")[0] == "KARAR: EVET"
    assert harmony_ayir("<|channel|>final<|message|>KARAR: EVET<|end|>")[0] == "KARAR: EVET"
