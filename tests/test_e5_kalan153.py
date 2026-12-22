"""E5 aşama 36: kalan 153 kaynağın kararları ve deney_v5 paketi."""
import json
from hashlib import sha256
from zipfile import ZipFile

from scripts.e5_hedefli import (GEN_DIR, ONEK, PKEY, anahtar, anlam_denetimi, anlam_uyarilari,
    korunan_ve_mevcut_indeksle, maddeler, oku, ozet, riskler, satir)
from scripts.e5_kalan153 import BASE, OUT, kararlari_oku


def test_taban_degismedi():
    for ad in ("dogrulama.csv", "esikler.json"):
        assert (BASE/ad).read_bytes() == (OUT/ad).read_bytes()
    once, sonra, yeni = oku(BASE/"egitim.csv"), oku(OUT/"egitim.csv"), oku(OUT/"yeni.csv")
    assert len(once) == 3034 and yeni and sonra == once+yeni
    assert len({r["id"] for r in sonra}) == len(sonra)
    assert [r["id"] for r in oku(OUT/"egitim_nli.csv")] == [r["id"] for r in sonra]


def test_153_kararin_tamami_kayitli():
    aday, once, karar = kararlari_oku()
    rows = oku(OUT/"inceleme_153.csv")
    kabul = {r["id"]: r for r in oku(OUT/"yeni.csv")}
    assert [r["id"] for r in rows] == list(aday)
    assert sum(r["grup"] == "önceki 62" for r in rows) == 62
    assert {r["id"] for r in rows if r["karar"] == "kabul"} == set(kabul)
    assert oku(OUT/"ayrilan.csv") == [r for r in rows if r["karar"] == "ayır"]
    for r in rows:
        i, h = aday[r["id"]]
        notu, hedef, _ = karar[r["id"]]
        assert int(r["indeks"]) == i and r["original"] == h["original"] and r["inceleme"] == notu
        if r["id"] in kabul:
            y = kabul[r["id"]]
            assert not r["neden"] and y["original"] == h["original"]
            assert y["simplified"] == r["simplified"] == hedef
            assert y["prefix"] == ONEK and y["kume"] == "egitim"
        else:
            assert r["neden"]


def test_kabul_kosullari():
    cache = json.loads((OUT/"nli_cache.json").read_text(encoding="utf8"))
    kayit = {r["id"]: r for r in oku(OUT/"egitim_nli.csv")}
    for r in oku(OUT/"denetim.csv"):
        if r["karar"] != "kabul":
            continue
        a, b = r["original"], r["simplified"]
        p = [float(kayit[r["id"]][k]) for k in PKEY]
        assert p == cache[ozet(a+"\0"+b)]
        z = satir(a, b, p)
        assert not (z["kritik"] or z["nli_risk"] or riskler(a, b))
        assert not anlam_denetimi(a, b) and not anlam_uyarilari(a, b)
        assert float(r["atesman"]) > 0 and float(r["kopya"]) < .85
        assert max(int(r[k]) for k in ("tok_a", "tok_b")) <= 256


def test_sizinti_yok():
    soz, mad, *_ = korunan_ve_mevcut_indeksle()
    koru, madd = set(soz), set(mad)
    for r in oku(BASE/"dogrulama.csv"):
        madd.update(maddeler(r))
    for ad in ("dogrulama.csv", "egitim.csv"):
        for r in oku(BASE/ad):
            koru.update(anahtar(r[k]) for k in ("original", "simplified"))
    for r in oku(BASE.parent/"inceleme_v8/denetim_436.csv"):
        koru.update(anahtar(r[k]) for k in ("kaynak", "uygulama", "once", "editor_onerisi"))
    for r in oku(OUT/"yeni.csv"):
        assert not maddeler(r) & madd
        for k in ("original", "simplified"):
            s = anahtar(r[k])
            assert s not in koru
            koru.add(s)


def test_paket():
    with ZipFile(OUT/"E5_deney.zip") as z:
        manifest = json.loads(z.read("manifest.json"))
        assert manifest == json.loads((OUT/"manifest.json").read_text(encoding="utf8"))
        assert set(z.namelist()) == set(manifest) | {"manifest.json"}
        for p, h in manifest.items():
            assert sha256(z.read(p)).hexdigest() == h
        for ad in ("egitim.csv", "dogrulama.csv"):
            assert z.read("e5_veri/"+ad) == (OUT/ad).read_bytes()
        cells = json.loads(z.read("E5_deney.ipynb"))["cells"]
        assert "e5_deney_v8" in "".join(cells[3]["source"])
        assert f'({len(oku(OUT/"egitim.csv"))},300,136)' in "".join(cells[4]["source"])
