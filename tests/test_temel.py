"""Temel birim testleri: python -m pytest tests -q"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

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


def test_kanun_hizalama_eski_yeni():
    pytest.importorskip("sklearn")
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import kanun_paralel_veri_indir as k

    eski = ("Madde 1 - İki taraf karşılıklı ve birbirine uygun surette rızalarını beyan ettikleri takdirde, "
            "akit tamam olur. Rızanın beyanı sarih olabileceği gibi zımni dahi olabilir. "
            "Madde 2 - İki taraf akdin esaslı noktalarında uyuştukları takdirde, ikinci derecede kalan noktalar "
            "üzerinde ihtirazi kayıt dermeyan edilmemiş ise akit tamam olmuş addolunur.")
    yeni = ("Sözleşmenin kurulması 1. Genel olarak MADDE 1- (1) Sözleşme, tarafların iradelerini karşılıklı ve "
            "birbirine uygun olarak açıklamalarıyla kurulur. (2) İrade açıklaması, açık veya örtülü olabilir. "
            "2. Yan noktalar MADDE 2- (1) Taraflar sözleşmenin esaslı noktalarında uyuşmuşlarsa, ikinci derecedeki "
            "noktalar üzerinde durulmamış olsa bile, sözleşme kurulmuş sayılır.")
    e, y = k.maddelere_bol(eski), k.maddelere_bol(yeni)
    assert sorted(e) == [1, 2] and sorted(y) == [1, 2]
    assert y[1].endswith("olabilir.")  # sonraki maddenin kenar başlığı atıldı
    ciftler, _ = k.hizala(e, y, esik=0.30)
    eslesen = {(c["original"][:10], c["simplified"][:10]) for c in ciftler}
    assert ("İki taraf ", "Sözleşme, ") in eslesen
    assert ("Rızanın be", "İrade açık") in eslesen
    import pandas as pd
    f = k.kalite_filtresi(pd.DataFrame(ciftler), None)
    assert len(f) == len(ciftler) and (f["arkaik_hedef"] < f["arkaik_kaynak"]).all()


def test_cumle_cumle_sadelestirme_cumle_dusurmez():
    from src.model import LegalTextSimplifier

    m = LegalTextSimplifier.__new__(LegalTextSimplifier)
    m.simplify_batch = lambda xs, **k: [("" if "kasten" in x else x.upper()) for x in xs]
    out = m.simplify_sentencewise(["(1) Kusurlu fiille zarar veren, zararı gidermekle yükümlüdür. "
                                   "(2) Ahlaka aykırı fiille kasten zarar veren de yükümlüdür."])[0]
    assert out.startswith("(1) KUSURLU")
    assert "(2) Ahlaka aykırı fiille kasten zarar veren de yükümlüdür." in out  # boş çıktıda kaynak korunur


def test_hibrit_sayi_ya_da_olumsuzluk_degisen_ciktiyi_kullanmaz():
    from src.model import HybridSimplifier

    class Sahte:
        is_loaded = True

        def simplify_sentencewise(self, xs, **k):
            ceviri = {"Bu süre en az on gündür.": "Bu süre en az yedi gündür.",
                      "Kiracı bunu ödemekle yükümlü değildir.": "Kiracı bunu ödemek zorundadır.",
                      "Kiracı bedeli ifa etmekle yükümlüdür.": "Kiracı bedeli ödemek zorundadır."}
            return [ceviri.get(x, x) for x in xs]

    h = HybridSimplifier(simplifier=Sahte())
    r = h.simplify("Bu süre en az on gündür. Kiracı bunu ödemekle yükümlü değildir. Kiracı bedeli ifa etmekle yükümlüdür.")
    d = r["sentence_details"]
    assert [x["status"] for x in d] == ["korundu", "korundu", "sade"]
    assert d[0]["reason"] == "sayı değişti" and d[1]["reason"] == "olumsuzluk değişti"
    assert r["simplified_text"] == ("Bu süre en az on gündür. Kiracı bunu ödemekle yükümlü değildir. "
                                    "Kiracı bedeli ödemek zorundadır.")
    assert d[0]["model_output"] == "Bu süre en az yedi gündür."


def test_dusen_ifade_uyarisi():
    from src.model import dusen_ifadeler

    k = "Saldırıyı o anki koşullara göre saldırı ile orantılı biçimde defetmek zorunluluğu ile işlenen fiillere ceza verilmez."
    c = "Saldırıyı o anki koşullara göre defetmek zorunluluğuyla işlenen fiillere ceza verilmez."
    assert dusen_ifadeler(k, c) == ["saldırı ile orantılı biçimde"]
    assert dusen_ifadeler("Kiracı, aksi öngörülmemişse gideri öder.", "Kiracı, aksi yazmamışsa gideri öder.") == []
