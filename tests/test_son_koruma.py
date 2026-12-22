from collections import Counter
import pytest
from scripts.e5_inceleme_v8 import OUT,D,oku,kararlar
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


def test_kararlar():
    hedef=kararlar("kararlar.txt")
    ek=kararlar("ek.txt")
    rows=oku(OUT/"denetim_436.csv")
    assert len(rows)==436 and len(hedef)==56 and len(ek)==6
    assert Counter(v[0] for v in hedef.values())=={"anlam":21,"dil":10,"belirsiz":3,"yanlış alarm":22}
    assert {x["no"] for x in rows if x["once_kritik"]==x["once_nli"]=="1"}=={"292"}
    for r,t in zip(rows,oku(D/"alternatif_v7/denetim_436.csv"),strict=True):
        assert (r["no"],r["kaynak"],r["once"])==(t["no"],t["kaynak"],t["sonra"])
        sorun=r["sinif"] in ("anlam","dil","belirsiz")
        assert bool(riskler(r["kaynak"],r["once"]))==sorun
        assert (r["once"]!=r["uygulama"])==sorun
        assert not riskler(r["kaynak"],r["uygulama"])
        assert r["sonra_kritik"]=="0"
        assert (r["sonra_nli"]=="1")==(r["sinif"]=="yanlış alarm")
        if sorun:
            assert r["editor_onerisi"] and r["editor_onerisi"]!=r["kaynak"]
            assert not riskler(r["kaynak"],r["editor_onerisi"])


def test_egitim_ve_referans():
    for ad,beklenen in [("egitim",[]),("dogrulama",[297])]:
        rows=oku(D/"deney_v3"/(ad+".csv"))
        assert [i for i,r in enumerate(rows,1) if riskler(r["original"],r["simplified"])]==beklenen
