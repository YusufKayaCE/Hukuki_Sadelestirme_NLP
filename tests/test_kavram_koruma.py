"""Kavram kaybı, güvenli karşılıklar ve sabit V5 karar izleri."""
import json
import pytest
from scripts.e5_kavram_denetle import OUT, OLD, D, HEDEF, oku, risk, satir, neden
from src.model import anlam_denetimi


@pytest.mark.parametrize("no",sorted(HEDEF))
def test_bes_ornek(no):
    r=oku(OLD/"karsilastirma_436.csv")[int(no)-1]
    a,b=r["kaynak"],r["uygulama"]
    assert r["no"]==no and r["uygulama_kritik"]==r["uygulama_nli_risk"]=="0"
    assert risk(a,b) and anlam_denetimi(a,b)
    assert satir(a,b,(1,1,0,0))["kritik"]
    assert not risk(a,r["referans"])


@pytest.mark.parametrize("a,b",[
    ("Sözlü ifade ve sözlü rapor","Sözlü ifade ve özlü rapor"),
    ("Gerekli görmesi üzerine","Gerekli görmesi için"),
    ("Gerekli görülmesi üzerine","Gerekli görülmesi amacıyla"),
    ("Geçici işçiler","Bir geçici işçiler"),
    ("Geçici işçiler gelir. Geçici işçiler gider.","İşçiler gelir. Geçici işçiler gider."),
    ("Yanılma hâli","Ayılma hâli"),
    ("10 ila 14 üncü maddeler","Bir ila 10 ila 14 üncü maddeler"),
    ("Deniz ve hava ulaşımı","Kara ve hava ulaşımı"),
])
def test_kayip(a,b):
    assert risk(a,b)


@pytest.mark.parametrize("a,b",[
    ("Sözlü bildirir.","Sözle bildirir."),
    ("Sözlük ve özlü rapor","Kısa rapor ve sözlük"),
    ("Gerekli görmesi üzerine","Gerekli görürse"),
    ("Geçici işçiler","Geçici olarak çalışan işçiler"),
    ("Yanılma nedeniyle","Yanılgı yüzünden"),
    ("Hava, deniz ve demiryolu ulaşımı","Deniz yolu, hava yolu ve demir yolu ulaşımı"),
    ("Bir ila üç yıl","1-3 yıl"),
    ("202 ilâ 205 inci madde","202-205 inci maddeler"),
])
def test_kavram_esdeger(a,b):
    assert not risk(a,b)


def test_arsiv_ve_birimler():
    iz=json.loads((OUT/"izler.json").read_text(encoding="utf8"))
    rows=oku(OUT/"denetim_436.csv")
    assert len(rows)==len(iz)==436
    hedef=HEDEF|{"130","228","244","297","391","415","427"}
    assert {r["no"] for r in rows if r["degisti"]=="1"}==hedef
    for r,x in zip(rows,oku(OLD/"karsilastirma_436.csv"),strict=True):
        no,a,b,y=r["no"],r["kaynak"],r["once"],r["sonra"]
        assert (no,a,b)==(x["no"],x["kaynak"],x["uygulama"])
        assert bool(risk(a,b))==(no in hedef)
        assert not risk(a,y) and not risk(a,x["referans"])
        assert y==" ".join(z["output"] for z in iz[no]["birimler"])
        if no in hedef:
            assert (a==y)==(no not in {"159","219"})
            assert any(t["tur"]=="tekrar" and t["neden"] and risk(t["girdi"],t["ham"])
                       for t in iz[no]["iz"])
        for t in iz[no]["iz"]:
            assert neden(t["girdi"],t["ham"],"bitiş belirteci yok" not in t["neden"])==t["neden"]


def test_egitim():
    train=oku(D/"deney_v3/egitim.csv")
    assert len(train)==2970
    assert not any(risk(x["original"],x["simplified"]) for x in train)
