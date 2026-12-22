"""Dış ajanla üretim yardımcısı: python -m pytest tests -q"""
import os
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from harici_uretim import KABUL_SUTUN, RED_SUTUN, MAX_DENEME, degerlendir, siradaki  # noqa: E402

KAYNAK = pd.DataFrame({
    "kaynak_id": [0, 1, 2, 3],
    "kanun": [6098, 6098, 5237, 4857],
    "madde": [1, 2, 3, 4],
    "original": [
        "Kiracı, kira bedelini ödemekle yükümlüdür.",
        "Satıcı, malı teslim etmekle yükümlüdür.",
        "Bir resmi belgeyi düzenlemek yetkisine sahip olan kamu görevlisine yalan beyanda bulunan kişi, üç aydan iki yıla kadar hapis veya adlî para cezası ile cezalandırılır.",
        "İşveren ücreti öder.",
    ],
})
BOS_K, BOS_R = pd.DataFrame(columns=KABUL_SUTUN), pd.DataFrame(columns=RED_SUTUN)


def test_sira_once_yeni_kaynaklari_sirayla_verir():
    s = siradaki(KAYNAK, BOS_K, BOS_R, adet=2)
    assert list(s["kaynak_id"]) == [0, 1] and list(s["deneme"]) == [1, 1]
    assert s["original"].iloc[0] == KAYNAK["original"].iloc[0]


def test_sira_once_tekrar_denenecek_retleri_ipucuyla_verir_kabul_edilenleri_atlar():
    kabul = pd.DataFrame([dict(kaynak_set="x", kaynak_id=0, kanun=6098, madde=1, original="", simplified="", deneme=1)])
    red = pd.DataFrame([dict(kaynak_id=2, deneme=1, neden="kopya", simplified="...")])
    s = siradaki(KAYNAK, kabul, red, adet=3)
    assert list(s["kaynak_id"]) == [2, 1, 3]
    assert s["deneme"].iloc[0] == 2 and "benziyor" in s["onceki_neden"].iloc[0]


def test_deneme_hakki_dolan_kaynak_bir_daha_verilmez():
    red = pd.DataFrame([dict(kaynak_id=1, deneme=d, neden="kopya", simplified="") for d in range(1, MAX_DENEME + 1)])
    s = siradaki(KAYNAK, BOS_K, red, adet=10)
    assert 1 not in set(s["kaynak_id"])


def test_degerlendir_iyi_sadeyi_kabul_eder_kopyayi_reddeder_bilinmeyeni_atlar():
    toplu = pd.DataFrame({"kaynak_id": [2, 0, 99], "simplified": [
        "Resmi belge hazırlamaya yetkili kamu görevlisine yalan söyleyen kişiye üç aydan iki yıla kadar hapis veya adli para cezası verilir.",
        "Kiracı, kira bedelini ödemekle yükümlüdür.",
        "Uydurma."]})
    yk, yr, atlanan = degerlendir(KAYNAK, BOS_K, BOS_R, toplu)
    assert list(yk["kaynak_id"]) == [2] and yk["original"].iloc[0] == KAYNAK["original"].iloc[2]
    assert list(yr["kaynak_id"]) == [0] and yr["deneme"].iloc[0] == 1
    assert atlanan == [99]


def test_cli_sira_ve_ekle_dosyalara_yazar(tmp_path):
    betik = os.path.join(ROOT, "scripts", "harici_uretim.py")
    cikti = subprocess.run([sys.executable, betik, "sira", "--adet", "2", "--klasor", str(tmp_path)],
                           capture_output=True, text=True, encoding="utf-8", check=True).stdout
    satirlar = [s for s in cikti.splitlines() if s and s[0].isdigit()]
    assert len(satirlar) == 2
    kid = int(satirlar[0].split(" | ")[0])
    toplu = tmp_path / "toplu.csv"
    pd.DataFrame({"kaynak_id": [kid], "simplified": ["Kısa."]}).to_csv(toplu, index=False)
    out = subprocess.run([sys.executable, betik, "ekle", str(toplu), "--klasor", str(tmp_path)],
                         capture_output=True, text=True, encoding="utf-8", check=True).stdout
    assert "1 red" in out
    assert (tmp_path / "sentetik_red.csv").exists()


def test_kisa_tek_hukumlu_kaynagi_bolen_sade_reddedilir():
    from harici_uretim import gereksiz_bolme
    kisa = "Suç savaş hali dışında işlendiği takdirde, bu nedenle kovuşturma yapılması Adalet Bakanının iznine bağlıdır."
    assert gereksiz_bolme(kisa, "Suç savaş durumu dışında işlenirse özel izin şarttır. Bu durumda kovuşturma Adalet Bakanının iznine bağlıdır.")
    assert not gereksiz_bolme(kisa, "Suç savaş durumu dışında işlenirse kovuşturma için Adalet Bakanının izni gerekir.")
    # kaynak ';' ile iki hüküm içeriyorsa bölmek serbest
    assert not gereksiz_bolme("Tutanak başkan tarafından imzalanır; aksi hâlde geçersizdir.",
                              "Başkan tutanağı imzalar. Aksi durumda tutanak geçersizdir.")
    # uzun kaynakta bölmek serbest
    uzun = KAYNAK["original"].iloc[2] + " " + "Bu hüküm ayrıca bütün kamu görevlileri bakımından da aynen uygulanır."
    assert not gereksiz_bolme(uzun, "Birinci cümle. İkinci cümle.")


def test_degerlendir_gereksiz_bolmeyi_bolme_nedeniyle_reddeder():
    toplu = pd.DataFrame({"kaynak_id": [3], "simplified": ["İşveren ödeme yapar. Bu ödeme ücrettir."]})
    _, yr, _ = degerlendir(KAYNAK, BOS_K, BOS_R, toplu)
    assert list(yr["neden"]) == ["bolme"]


def test_geri_al_kurala_aykiri_kabulu_red_olarak_siraya_dondurur():
    from harici_uretim import geri_al
    kabul = pd.DataFrame([
        dict(kaynak_set="x", kaynak_id=3, kanun=4857, madde=4, original="İşveren ücreti öder.",
             simplified="İşveren ödeme yapar. Bu ödeme ücrettir.", deneme=3),
        dict(kaynak_set="x", kaynak_id=0, kanun=6098, madde=1, original=KAYNAK["original"].iloc[0],
             simplified="Kiracı kirayı ödemek zorundadır.", deneme=1)])
    kalan, yeni_red, geri = geri_al(kabul)
    assert list(kalan["kaynak_id"]) == [0] and list(geri["kaynak_id"]) == [3]
    assert yeni_red["neden"].tolist() == ["bolme"] and yeni_red["deneme"].tolist() == [MAX_DENEME - 1]
    s = siradaki(KAYNAK, kalan, yeni_red, adet=1)
    assert s["kaynak_id"].iloc[0] == 3 and s["deneme"].iloc[0] == MAX_DENEME
