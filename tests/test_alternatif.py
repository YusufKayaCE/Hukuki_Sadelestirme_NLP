import pytest
from src import alternatif as alt
from src.model import HybridSimplifier, _Uretim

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


def sadelestir(metin, model=None, **kwargs):
    return HybridSimplifier(simplifier=model or Model(),dictionary_helper=object()).simplify(metin,nli=False,**kwargs)


def test_uygulama(monkeypatch):
    monkeypatch.setattr(alt,"yerel_nli",lambda:olumlu)
    eski=sadelestir(A,alternatif=False)
    assert eski["simplified_text"]==A
    yeni=sadelestir(A)
    d=yeni["sentence_details"][0]
    assert d["alternatif"] and d["model_ret"]=="sayı değişti"
    assert yeni["simplified_text"]==d["output"]!=A
    assert d["model_output"]=="Yanlış metin."
    def hata():
        raise FileNotFoundError()
    monkeypatch.setattr(alt,"yerel_nli",hata)
    assert sadelestir(A)==eski


@pytest.mark.parametrize("boyut", [1, 8])
@pytest.mark.parametrize("a", [A+" Karar kesindir.", "Karar kesindir. "+A])
def test_komsu_cumleyle_celisen_alternatif_kullanilmaz(monkeypatch, boyut, a):
    # Tek başına doğru görünen değişiklik, sonraki cümleyle birlikte ölçülünce reddedilir.
    monkeypatch.setattr(alt,"yerel_nli",lambda:lambda a,b: (0,0,1,1) if a!=A else olumlu(a,b))
    assert sadelestir(a, batch_size=boyut)["simplified_text"]==a


def test_paragrafli_ve_baska_cumlesi_sadelesmis_metinde_de_calisir(monkeypatch):
    class Karisik(Model):
        def simplify_sentencewise(self,texts,**kwargs):
            return [_Uretim(s,"Yanlış metin.","sayı değişti",True) if s==A else _Uretim("Karar nihaidir.","","",False)
                    for s in texts]
    monkeypatch.setattr(alt,"yerel_nli",lambda:olumlu)
    d=sadelestir("Karar kesindir.\n\n"+A,Karisik())
    assert [x["status"] for x in d["sentence_details"]]==["sade","sade"]
    assert d["simplified_text"].startswith("Karar nihaidir.\n\n") and not d["simplified_text"].endswith(A)


def test_yararsiz_esleme_yok():
    assert not list(alt.adaylar("Kiraya ilişkin hükümler uygulanır."))


def test_komsu_nli_gecersizse_kaynak_korunur(monkeypatch):
    monkeypatch.setattr(alt, "yerel_nli", lambda: lambda a,b: (float("nan"),1,0,0) if a != A else olumlu(a,b))
    kaynak = A + " Karar kesindir."
    assert sadelestir(kaynak, batch_size=1)["simplified_text"] == kaynak


def test_nli_calisma_hatasi_sessiz_gecilmez(monkeypatch):
    from src import model
    monkeypatch.setattr(model._nli, "durum", lambda: "")
    monkeypatch.setattr(model._nli, "yerel_nli", lambda: lambda a,b: 1/0)
    assert "tamamlanamadı" in model.nli_uyarisi(A,B)[0]
