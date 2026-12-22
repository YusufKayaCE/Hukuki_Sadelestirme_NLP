"""Sabit V5 tekrarının veri bütünlüğü, karar akışı ve karşılaştırması."""
import json
from collections import Counter
from hashlib import sha256
from scripts.e5_v5_tekrar import BASE, D, LOG, OUT, oku, neden
from scripts.e5_v5_olc import sec
from src.model import anlam_uyarilari


def veri(ad):
    return json.loads((OUT/(ad+".json")).read_text(encoding="utf8"))


def test_eslesme_ve_ayar():
    cfg=veri("ayar")
    dev=D/"deney_v3/dogrulama.csv"
    assert cfg["veri"]==LOG["paket"]["dogrulama.csv"]==sha256(dev.read_bytes()).hexdigest()
    assert cfg["sha"]==LOG["dosyalar"]["model.safetensors"]
    assert cfg["ilk"]==LOG["uretim"]
    assert cfg["tekrar"]==dict(cfg["ilk"],length_penalty=1.25,early_stopping=False)
    x=oku(OUT/"karsilastirma_436.csv")
    assert Counter(a["tur"] for a in x)==dict(val_modern=300,val_eski_yeni=136)
    for i,(a,b,c) in enumerate(zip(x,oku(dev),oku(BASE/"eslesmis_436.csv"),strict=True),1):
        assert a["no"]==c["no"]==str(i)
        assert a["arsiv"]==c["v5"]
        assert int(a["arsiv_eslesme"])==int(a["arsiv"]==a["ham"])
        assert int(a["arsiv_tam"])==int(a["arsiv"]==a["kaynak"])
        assert (a["kaynak"],a["referans"])==(b["original"],b["simplified"])


def test_yeniden_denetim():
    # Arşivdeki kararları sabitle, yeni sürümün tam metin farklarını ayrıca denetle.
    assert sha256((OUT/"uretim.json").read_bytes()).hexdigest()=="f6d5999dccb660844d10e54cbe0764721ffa3210a5f85f1e94322e1e6a8f0692"
    farklar={
        **dict.fromkeys(("130","160","391","415","427"),"terim kaybı — sözlü ifade biçimi"),
        **dict.fromkeys(("228","244","297"),"kapsam — geçici işçi niteliği kayboldu"),
        "223":"terim kaybı — yanılma",
        "291":"kapsam — ulaşım türleri değişti (deniz)",
    }
    ham,app=veri("uretim"),veri("uygulama")
    assert set(ham)==set(app)==set(map(str,range(1,437)))
    for r in oku(OUT/"karsilastirma_436.csv"):
        x,t,s=r["kaynak"],ham[r["no"]],app[r["no"]]
        assert t["ilk"]["metin"]==r["ham"]
        assert ("tekrar" in t)==bool(t["ilk"]["neden"])
        for b in t.values():
            assert 0<b["token"]<=255
            beklenen=b["neden"]
            uyari=b["uyari"]
            if not beklenen and r["no"] in farklar:
                beklenen=farklar.pop(r["no"])
                if r["no"]=="244":  # Kritik ret sonrası yazım uyarısı üretilmez.
                    uyari={"inceleme":["geçici işçinin rolü"]}
            assert neden(x,b["metin"],b["eos"])==beklenen
            assert anlam_uyarilari(x,b["metin"])==uyari
        assert sec(x,t)==(r["butun"],r["karar"])
        assert r["uygulama"]==s["metin"]==" ".join(z["output"] for z in s["birimler"])
        for z in s["birimler"]:
            if z["status"]=="korundu":
                assert z["reason"] and z["output"]==z["original"]
        if not int(r["bolundu"]):
            assert r["uygulama"]==r["butun"]
    assert not farklar


def test_ozet_ve_uyarilar():
    x=oku(OUT/"karsilastirma_436.csv")
    gr=oku(OUT/"gruplar.csv")
    assert len(oku(OUT/"oncelikli_30.csv"))==30
    for col in ("arsiv","arsiv_simdi","ham_once","ham","butun","uygulama"):
        m=[a for a in x if a["tur"]=="val_modern"]
        g=next(y for y in gr if y["grup"]=="modern" and y["kol"]==col)
        for k in ("nli_risk","kritik","sayi_sure","olumsuz","tam","risk"):
            assert sum(int(a[col+"_"+k]) for a in m)==int(g[k])
        assert int(g["tam"])==sum(a["kaynak"]==a["arsiv" if col=="arsiv_simdi" else "ham" if col=="ham_once" else col] for a in m)
        assert all(not a[col+"_nli_risk"] for a in x if a["tur"]=="val_eski_yeni")
    assert len(oku(OUT/"esli_farklar.csv"))==40
    assert (OUT/"KARSILASTIRMA.html").read_text(encoding="utf8").count("<details ")==436


def test_inceleme_ve_sozcuk_ozeti():
    from scripts.e5_v5_incele import kelime
    r=oku(OUT/"inceleme.csv")
    assert len({x["no"] for x in r if x["oncelik"]})==30
    app=veri("uygulama")
    assert {x["no"] for x in r if int(x["ikinci_kabul"])}=={
        no for no,x in app.items() if any(z["yeniden_uretildi"] and not z["reason"] for z in x["birimler"])}
    rows=oku(OUT/"karsilastirma_436.csv")
    for grup,s in veri("sozcukler").items():
        for ad,adet in s.items():
            assert adet["sozcuk_ayni"]==sum(kelime(x[ad])==kelime(x["kaynak"]) for x in rows if x["tur"]==grup)
