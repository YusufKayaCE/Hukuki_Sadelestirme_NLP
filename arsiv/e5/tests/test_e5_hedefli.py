import json
from zipfile import ZipFile
from hashlib import sha256
from scripts.e5_hedefli import (oku, BASE, OUT, GEN_DIR, PKEY, ONEK, anahtar, maddeler,
    ozet, satir, riskler, anlam_denetimi, anlam_uyarilari, korunan_ve_mevcut_indeksle)


def test_ayni_taban():
    for ad in ("dogrulama.csv","esikler.json"):
        assert (BASE/ad).read_bytes()==(OUT/ad).read_bytes()
    once=oku(BASE/"egitim.csv")
    sonra=oku(OUT/"egitim.csv")
    yeni=oku(OUT/"yeni.csv")
    assert len(once)==2970 and sonra==once+yeni and len(yeni)>0
    assert len({r["id"] for r in sonra})==len(sonra)
    assert [r["id"] for r in oku(OUT/"egitim_nli.csv")]==[r["id"] for r in sonra]


def test_kaynak_ve_ayrilanlar():
    havuz={r["id"]:r for r in oku(GEN_DIR/"inceleme.csv")}
    kabul={r["id"]:r for r in oku(OUT/"yeni.csv")}
    denetim=oku(OUT/"denetim.csv")
    assert len({r["id"] for r in denetim})==len(denetim)
    assert {r["id"] for r in denetim if r["karar"]=="kabul"}==set(kabul)
    for r in denetim:
        h=havuz[r["id"]]
        assert all(r[k]==h[k] for k in ("kanun","madde","original"))
        assert bool(r["neden"])==(r["id"] not in kabul)
        if r["id"] in kabul:
            t=kabul[r["id"]]
            assert t["prefix"]==ONEK and t["kume"]=="egitim"
            assert t["simplified"]==r["simplified"] and t["original"]==h["original"]


def test_guvenlik():
    cache=json.loads((OUT/"nli_cache.json").read_text())
    kayit={r["id"]:r for r in oku(OUT/"egitim_nli.csv")}
    for r in oku(OUT/"denetim.csv"):
        if r["karar"]!="kabul":
            continue
        a,b=r["original"],r["simplified"]
        p=[float(kayit[r["id"]][k]) for k in PKEY]
        assert p==cache[ozet(a+"\0"+b)]
        z=satir(a,b,p)
        assert not (z["kritik"] or z["nli_risk"] or riskler(a,b))
        assert not anlam_denetimi(a,b) and not anlam_uyarilari(a,b)
        assert float(r["atesman"])>0 and float(r["kopya"])<.85
        assert max(int(r[k]) for k in ("tok_a","tok_b"))<=256


def test_sizinti():
    soz,mad,*_=korunan_ve_mevcut_indeksle()
    koru=set(soz)
    madd=set(mad)
    for r in oku(BASE/"dogrulama.csv"):
        madd.update(maddeler(r))
    for ad in ("dogrulama.csv","egitim.csv"):
        for r in oku(BASE/ad):
            koru.update(anahtar(r[k]) for k in ("original","simplified"))
    for r in oku(BASE.parent/"inceleme_v8/denetim_436.csv"):
        koru.update(anahtar(r[k]) for k in ("kaynak","uygulama","once","editor_onerisi"))
    for r in oku(OUT/"yeni.csv"):
        assert not (maddeler(r)&madd)
        for k in ("original","simplified"):
            s=anahtar(r[k])
            assert s not in koru
            koru.add(s)


def test_paket():
    with ZipFile(OUT/"E5_deney.zip") as z:
        manifest=json.loads(z.read("manifest.json"))
        assert manifest==json.loads((OUT/"manifest.json").read_text())
        assert set(z.namelist())==set(manifest)|{"manifest.json"}
        for p,h in manifest.items():
            assert sha256(z.read(p)).hexdigest()==h
        for ad in ("egitim.csv","dogrulama.csv"):
            assert z.read("e5_veri/"+ad)==(OUT/ad).read_bytes()
        cells=json.loads(z.read("E5_deney.ipynb"))["cells"]
        assert "e5_deney_v7" in "".join(cells[3]["source"])
        assert f'({len(oku(OUT/"egitim.csv"))},300,136)' in "".join(cells[4]["source"])
