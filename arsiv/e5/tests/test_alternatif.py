import pytest
from src import alternatif as alt
from src.model import HybridSimplifier, _Uretim
from scripts.e5_alternatif import OUT, OLD, oku, sf

A = "Bu mukavele yazılı olmadıkça muteber olmaz."
B = "Bu sözleşme yazılı olmadıkça muteber olmaz."


def olumlu(a,b):
    return (.96,.93,.01,.02)


@pytest.mark.parametrize("p",[
    (.59,.99,0,0),(.99,.59,0,0),(.99,.99,.10,0),(.99,.99,0,.10),
    (float("nan"),1,0,0),(0,0,1,1)])
def test_anlam_esigi(p):
    assert not alt.sec(A,lambda a,b:p)


@pytest.mark.parametrize("a",['“Bu mukavele” geçerlidir.', 'Bu Mukavele geçerlidir.',
    'Bu mukaveleler geçerlidir.', 'Bu mukavele diğer mukavele ile aynıdır.',
    'Bir dahi geldi.', 'Kimseye verilemez.', 'Bu mukavele '+('a'*2000)])
def test_sinirlar(a):
    assert not list(alt.adaylar(a))


def test_siralama():
    assert len(list(alt.adaylar(A)))==3
    def puan(a,b):
        return olumlu(a,b) if b==B else (.65,.65,.01,.01)
    assert alt.sec(A,puan)[1]==B


def test_kural_once_gelir(monkeypatch):
    monkeypatch.setattr(alt,"adaylar",lambda a:[("İki yıl hapis cezası verilmez.",["hata"])])
    assert not alt.sec("Üç yıl hapis cezası verilir.",lambda *_:pytest.fail("NLI çağrıldı"))


def test_okuma():
    assert not alt.sec("Kişi mesul olur.",olumlu)


@pytest.mark.parametrize("a",[
    "Kaptan mürettebatı korumaya mecburdur.",
    "Kişi poliçeyi vermeye mecbur değildir.",
    "İki şirketin birleşmesi halinde işlem yapılır.",
    "Kişinin kimliğinin belli olmaması halinde bildirim yapılır.",
])
def test_tamlama_ve_fiil_istemi(a):
    assert not list(alt.adaylar(a))


class Model:
    is_loaded=True

    def simplify_sentencewise(self,texts,**kwargs):
        return [_Uretim(s,"Yanlış metin.","sayı değişti",True) for s in texts]


def test_uygulama(monkeypatch):
    h=HybridSimplifier(simplifier=Model(),dictionary_helper=object())
    monkeypatch.setattr(alt,"yerel_nli",lambda:olumlu)
    eski=h.simplify(A,alternatif=False)
    assert eski["simplified_text"]==A
    yeni=h.simplify(A)
    d=yeni["sentence_details"][0]
    assert d["alternatif"] and d["model_ret"]=="sayı değişti"
    assert yeni["simplified_text"]==d["output"]!=A
    assert d["model_output"]=="Yanlış metin."
    def hata():
        raise FileNotFoundError()
    monkeypatch.setattr(alt,"yerel_nli",hata)
    assert h.simplify(A)==eski


def test_birlesik(monkeypatch):
    monkeypatch.setattr(alt,"yerel_nli",lambda:lambda a,b: (0,0,1,1) if a!=A else olumlu(a,b))
    h=HybridSimplifier(simplifier=Model(),dictionary_helper=object())
    a=A+" Karar kesindir."
    assert h.simplify(a)["simplified_text"]==a


def test_esli_arsiv():
    x=oku(OUT/"denetim_436.csv")
    assert len(x)==436 and sum(int(r["eski_ayni"]) for r in x)==106
    assert sum(int(r["yeni_ayni"]) for r in x)<106
    for r,t in zip(x,oku(OLD/"denetim_436.csv"),strict=True):
        assert (r["no"],r["kaynak"],r["once"])==(t["no"],t["kaynak"],t["sonra"])
        assert r["yeni_kritik"]==t["yeni_kritik"] and r["yeni_nli"]==t["yeni_nli"]
        if r["sonra"]!=r["once"]:
            assert r["once"]==r["kaynak"] and r["secim"]
            assert min(float(r[k]) for k in ("ileri","geri"))>=.60
            assert max(float(r[k]) for k in ("celiski_ileri","celiski_geri"))<.10
            assert sf.atesman(r["sonra"])>=sf.atesman(r["once"])
