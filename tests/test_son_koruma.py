import csv
from pathlib import Path

import pytest
from src.son_koruma import riskler
from src.model import HybridSimplifier


@pytest.mark.parametrize("a,b",[
    ("Vekilin salahiyetleri vardır.","Vekilin sorumlulukları vardır."),
    ("Haksız fiilden doğan zarar.","Haklı fiilden doğan zarar."),
    ("Hak sahibinin rızası aranır.","İş sahibinin rızası aranır."),
    ("Yeniden inceleme dâhil gerekli işlemleri yapar.","Yeniden inceleme için gerekli işlemleri yapar."),
    ("Sanık ve vekili gelebilir.","Anık ve vekili gelebilir."),
    ("İzin almak suretiyle işe başlar.","İzin almak için işe başlar."),
    ("İtiraz yapılmışsa işlem durur.","İtiraz yapılmış, işlem durur."),
    ("Mahkeme davalıyı ödemeye mahkûm eder.","Mahkeme durumu belirler."),
    ("Görevleri yavaşlatan kişiler.","Görevleri yavaşlayan kişiler."),
    ("Başkan olan müdür konuşur.","Başkanı olan müdür konuşur."),
])
def test_ret(a,b):
    assert riskler(a,b)


@pytest.mark.parametrize("a,b",[
    ("Yetkileri vardır.","Salahiyetleri vardır."),
    ("Sanık konuştu.","Sanığın ifadesi alındı."),
    ("Haksız fiil zararları.","Haksız fiilden doğan zararlar."),
    ("Hak sahibi.","Hak sahipleri."),
    ("İş birliği içinde çalışır.","Birlikte çalışır."),
    ("Karar lehine.","Karar yararınadır."),
    ("Başvuru yapılmışsa geçerlidir.","Başvuru yapılmış ise geçerlidir."),
    ("Verilmesi zorunludur.","Verilmesi şarttır."),
    ("Yasal temsilcinin izni.","Kanuni temsilcinin izni."),
])
def test_kabul(a,b):
    assert not riskler(a,b)


def test_uygulama():
    class Model:
        is_loaded=True
        def simplify_sentencewise(self,texts,**kwargs):
            return ["Başkanı olan müdür konuşur."]
    h=HybridSimplifier(simplifier=Model(),dictionary_helper=object())
    a="Başkan olan müdür konuşur."
    assert h.simplify(a,alternatif=False)["simplified_text"]==a
    assert h.simplify(a,alternatif=False,son_koruma=False)["simplified_text"]!=a


def test_referanslarda_bosa_ret_yok():
    D=Path(__file__).resolve().parents[1]/"data/processed/e5_aday/deney_v5"
    for ad,sinir in (("egitim",10),("dogrulama",1)):
        with (D/(ad+".csv")).open(encoding="utf-8-sig",newline="") as f:
            ret=[r["original"] for r in csv.DictReader(f) if riskler(r["original"],r["simplified"])]
        assert len(ret)<=sinir, ret
