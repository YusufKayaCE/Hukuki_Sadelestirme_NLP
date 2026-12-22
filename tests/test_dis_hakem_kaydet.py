"""Dış ajan çerçeve hakemi kaydı: python -m pytest tests -q"""
import json
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import dis_hakem_kaydet as d  # noqa: E402

A = "Kiracı, kira bedelini her ayın sonunda kiraya verene ödemekle yükümlüdür."
B = "Kiracı, kira bedelini her ayın sonunda kiraya verene ödemek zorundadır."


def _cevap(karar="EVET", a=A, b=B):
    farklar = "FARKLAR: yok" if karar == "EVET" else "FARKLAR: 1. Kip değişmiş. SONUÇ: A'da zorunlu, B'de serbest."
    return (f"ÇERÇEVE A: Özne kiracı | Karşı taraf kiraya veren | Kip yükümlülük | {a}\n"
            f"ÇERÇEVE B: Özne kiracı | Karşı taraf kiraya veren | Kip zorunluluk | {b}\n"
            f"{farklar}\nKARAR: {karar}")


def _farkli(n=0):
    """Geçiş 1 şablonundan sözcükçe uzak ama rubriğe uygun bir EVET cevabı."""
    return (f"ÇERÇEVE A ({n}): yükümlüdür diyor, taraf kiracıdır; ödenecek şey kira bedeli; alacaklı kiraya veren; "
            "zaman her ayın sonunda; koşul ya da istisna bulunmuyor; olumsuzluk yok; atıf yok.\n"
            "ÇERÇEVE B: kiracı zorundadır diye yazılmış; bedel aynı, alacaklı yine kiraya verene; zaman ayın sonunda; "
            "ek koşul, istisna, sayı değişikliği görülmüyor.\nFARKLAR: yok\nKARAR: EVET")


@pytest.fixture
def y(tmp_path, monkeypatch):
    p = d.yollar(tmp_path)
    p["harici"].parent.mkdir(parents=True)
    p["gelistirme"].parent.mkdir(parents=True)
    g = pd.DataFrame(dict(kaynak_set=["a1", "a1", "v2"], kaynak_id=[1, 2, 3], kanun=[6098] * 3, madde=[1, 2, 3],
                          original=[A] * 3, simplified=[B] * 3, hata=["hayır", "evet", "hayır"], uretici=["q", "q", ""],
                          gm_v2_hata=[0, 1, 0], gm_v2_hayir=[0, 0, 0]))
    g.to_csv(p["gelistirme"], index=False)
    g.assign(liste=True)[["kaynak_set", "kaynak_id", "uretici", "simplified", "liste"]].to_csv(p["liste"], index=False)
    pd.DataFrame(dict(kaynak_set=["x"] * 3, kaynak_id=[7, 8, 9], kanun=[5237] * 3, madde=[1, 2, 3],
                      original=[A] * 3, simplified=[B] * 3, deneme=[1] * 3)).to_csv(p["harici"], index=False)
    monkeypatch.setattr(d, "PARTI_BOYU", 2)
    return p


def _yaz(y, cevaplar, kod=None):
    kod = kod or json.loads(y["parti_json"].read_text(encoding="utf-8"))["kod"]
    y["cevap"].write_text(f"KOD: {kod}\n\n" + "\n\n".join(f"### ÇİFT {i}\n{c}" for i, c in cevaplar.items()),
                          encoding="utf-8")


def _ids(y):
    return json.loads(y["parti_json"].read_text(encoding="utf-8"))["ids"]


def _gec(y):
    return json.loads(y["parti_json"].read_text(encoding="utf-8"))["verildi"] + 600


def test_once_api_eksigi_sonra_a1_sonra_onay_bekler_sonra_harici(y):
    assert d.sonraki(y) == "verildi"
    assert _ids(y) == ["k0000", "k0001"]
    k = d.kuyruk(y).set_index("id")
    assert list(k.loc[_ids(y), "kaynak_id"]) == [2, 1]          # eksik (gm_v2_hata=1) önce; v2 kümesi yok
    metin = y["parti_md"].read_text(encoding="utf-8")
    assert d.ISTEM_BAS in metin and d.ISTEM_SON in metin and "hata" not in metin.split("### ÇİFT")[1]
    _yaz(y, {i: _cevap("HAYIR" if n else "EVET", a=A + f" {n}") for n, i in enumerate(_ids(y))})
    assert d.kaydet(y, simdi=_gec(y))
    assert d.sonraki(y) == "onay_bekliyor"
    d.onayla(y)
    assert d.sonraki(y) == "verildi" and _ids(y) == ["h00000", "h00001"]
    r = pd.read_csv(y["cikti"], keep_default_na=False)
    assert list(r["karar"]) == ["EVET", "HAYIR"] and "SONUÇ" in r["gerekce"].iloc[1]


def test_yarim_parti_aynen_yeniden_verilir(y):
    d.sonraki(y)
    ilk = _ids(y)
    assert d.sonraki(y) == "yarim" and _ids(y) == ilk


@pytest.mark.parametrize("bozuk, beklenen", [
    ("KARAR: EVET", "çok kısa"),
    (_cevap("HAYIR").replace("SONUÇ:", "Sonuçta"), "SONUÇ"),
    (_cevap("EVET").replace("FARKLAR: yok", "FARKLAR: x SONUÇ: y"), "SONUÇ"),
    (_cevap("EVET") + "\nAçıklama satırı", "son satır"),
    ("ÇERÇEVE A: özne yok | " + "x " * 120 + "\nÇERÇEVE B: aynı\nFARKLAR: yok\nKARAR: EVET", "sözcüklerini anmıyor"),
])
def test_rubrige_uymayan_cevap_kaydedilmez(y, bozuk, beklenen, capsys):
    d.sonraki(y)
    i1, i2 = _ids(y)
    _yaz(y, {i1: bozuk, i2: _cevap(a=A + " fark")})
    assert not d.kaydet(y, simdi=_gec(y))
    assert beklenen in capsys.readouterr().out and not y["cikti"].exists() and y["parti_json"].exists()


def test_hizli_kopya_ya_da_yanlis_kodlu_cevap_kaydedilmez(y, capsys):
    d.sonraki(y)
    i1, i2 = _ids(y)
    _yaz(y, {i1: _cevap(), i2: _cevap()})
    assert not d.kaydet(y)                                      # anında + birebir aynı
    out = capsys.readouterr().out
    assert "sn'de cevaplandı" in out and "birebir aynı" in out
    _yaz(y, {i1: _cevap(), i2: _cevap(a=A + " x")}, kod="deadbeef")
    assert not d.kaydet(y, simdi=_gec(y)) and "KOD" in capsys.readouterr().out


def test_rapor_calisir(y, capsys):
    d.sonraki(y)
    i1, i2 = _ids(y)
    _yaz(y, {i1: _cevap("HAYIR"), i2: _cevap(a=A + " x")})
    d.kaydet(y, simdi=_gec(y))
    d.rapor(y)
    assert "yakalama 1/1" in capsys.readouterr().out


def test_ikinci_gecis_ayri_dosya_kucuk_parti_ve_iki_gecis_raporu(y, tmp_path, monkeypatch, capsys):
    d.sonraki(y)
    i1, i2 = _ids(y)
    _yaz(y, {i1: _cevap("HAYIR"), i2: _cevap(a=A + " x")})
    assert d.kaydet(y, simdi=_gec(y))
    monkeypatch.setattr(d, "SONRAKI_BOYU", 1)
    y2 = d.yollar(tmp_path, 2)
    assert y2["cikti"].name == "harici_gemini_v2_gecis2.csv" and y2["onay"] != y["onay"]
    assert d.sonraki(y2) == "verildi" and len(_ids(y2)) == 1
    assert "data/processed/harici/dis_hakem_cevap_gecis2.md" in y2["parti_md"].read_text(encoding="utf-8")
    for n in range(2):
        _yaz(y2, {_ids(y2)[0]: _farkli(n)})
        assert d.kaydet(y2, simdi=_gec(y2))
        d.sonraki(y2)
    assert not y2["onay"].exists() and len(pd.read_csv(y2["cikti"])) == 2
    d.rapor(y2)
    out = capsys.readouterr().out
    assert "ikisi de EVET" in out and "Geçişler arası uyum: 1/2" in out


def test_yeni_hakem_gecisi_once_hic_oylanmamis_harici_ciftleri_alir(y, tmp_path):
    for g, ids in [(2, ["h00000"]), (3, ["h00000", "h00001"])]:
        pd.DataFrame(dict(kume="harici", id=ids)).to_csv(d.yollar(tmp_path, g)["cikti"], index=False)
    sira = [i for i in d.kuyruk(d.yollar(tmp_path, 4))["id"] if i.startswith("h")]
    assert sira == ["h00002", "h00001", "h00000"]               # 0 oy, 1 oy, 2 oy
    sira2 = [i for i in d.kuyruk(d.yollar(tmp_path, 2))["id"] if i.startswith("h")]
    assert sira2 == ["h00000", "h00001", "h00002"]               # geçiş 2'nin sırası değişmez


def test_gecis3_oysuzlari_sondan_alir_baskasinin_actigi_partiyi_atlar_oysuz_kalmayinca_durur(y, tmp_path, monkeypatch):
    pd.DataFrame(dict(kume="harici", id=["h00000"])).to_csv(d.yollar(tmp_path, 4)["cikti"], index=False)
    y3 = d.yollar(tmp_path, 3)
    pd.DataFrame(dict(kume="kalibrasyon", id=["k0000", "k0001"], parti="1")).to_csv(y3["cikti"], index=False)
    y3["onay"].write_text("onay", encoding="utf-8")
    sira = [i for i in d.kuyruk(y3)["id"] if i.startswith("h")]
    assert sira == ["h00002", "h00001", "h00000"]                # oysuzlar sondan başa, oylu en sonda
    monkeypatch.setattr(d, "SONRAKI_BOYU", 1)
    y4 = d.yollar(tmp_path, 4)
    y4["parti_json"].write_text(json.dumps(dict(no=1, kod="x", ids=["h00002"], verildi=0)), encoding="utf-8")
    assert d.sonraki(y3) == "verildi" and _ids(y3) == ["h00001"]  # GPT'nin açık partisi atlandı
    pd.DataFrame(dict(kume="harici", id=["h00000", "h00001"])).to_csv(y4["cikti"], index=False)
    assert d.sonraki(y3) == "bitti" and not y3["parti_json"].exists()   # h00001'i GPT kaydetti: parti bırakıldı


def test_yedek_gecis_oylari_digerlerinin_sirasinda_sayilmaz_kendisi_hepsini_sayar(y, tmp_path):
    y5 = d.yollar(tmp_path, 5)
    pd.DataFrame(dict(kume="harici", id=["h00000"])).to_csv(y5["cikti"], index=False)
    y5["parti_json"].write_text(json.dumps(dict(no=3, kod="x", ids=["h00002"], verildi=0)), encoding="utf-8")
    sira3 = [i for i in d.kuyruk(d.yollar(tmp_path, 3))["id"] if i.startswith("h")]
    assert sira3 == ["h00002", "h00001", "h00000"]               # G5 (yedek) oyları/partisi oy sayılmaz
    sira4 = [i for i in d.kuyruk(d.yollar(tmp_path, 4))["id"] if i.startswith("h")]
    assert sira4 == ["h00001", "h00002", "h00000"]               # GPT kayıtlı G5 oyunu sayar, açık partisini saymaz
    pd.DataFrame(dict(kume="harici", id=["h00000"])).to_csv(d.yollar(tmp_path, 4)["cikti"], index=False)
    y5["parti_json"].unlink()
    sira5 = [i for i in d.kuyruk(y5)["id"] if i.startswith("h")]
    assert sira5 == ["h00001", "h00002", "h00000"]               # yedek geçiş asıl geçişlerin oylarını sayar


def test_gpt_gecisi_oysuz_kalmayinca_durur_g5_oyladigini_yeniden_oylamaz(y, tmp_path, monkeypatch):
    monkeypatch.setattr(d, "SONRAKI_BOYU", 1)
    for g, i in [(5, "h00000"), (2, "h00001")]:
        pd.DataFrame(dict(kume="harici", id=[i])).reindex(columns=d.SUTUNLAR).fillna("") \
            .to_csv(d.yollar(tmp_path, g)["cikti"], index=False)
    y4 = d.yollar(tmp_path, 4)
    pd.DataFrame(dict(kume="kalibrasyon", id=["k0000", "k0001"], parti="1")).reindex(columns=d.SUTUNLAR).fillna("") \
        .to_csv(y4["cikti"], index=False)
    y4["onay"].write_text("onay", encoding="utf-8")
    assert d.sonraki(y4) == "verildi" and _ids(y4) == ["h00002"]
    _yaz(y4, {"h00002": _cevap()})
    assert d.kaydet(y4, simdi=_gec(y4))
    assert d.sonraki(y4) == "bitti" and not y4["parti_json"].exists()   # G5'li h00000, G2'li h00001 alınmaz


def test_baska_gecisin_kopyasi_kaydedilmez(y, tmp_path, monkeypatch, capsys):
    d.sonraki(y)
    i1, i2 = _ids(y)
    cev = {i1: _cevap("HAYIR"), i2: _cevap(a=A + " x")}
    _yaz(y, cev)
    assert d.kaydet(y, simdi=_gec(y))
    monkeypatch.setattr(d, "SONRAKI_BOYU", 2)
    y2 = d.yollar(tmp_path, 2)
    d.sonraki(y2)
    k = d.kuyruk(y2).set_index("id")
    k1 = d.kuyruk(y).set_index("id")
    eski = {k1.loc[i, "kaynak_id"]: c for i, c in cev.items()}
    _yaz(y2, {i: eski[k.loc[i, "kaynak_id"]] for i in _ids(y2)})
    assert not d.kaydet(y2, simdi=_gec(y2)) and "kopyası" in capsys.readouterr().out
    _yaz(y2, {i: _farkli(n) for n, i in enumerate(_ids(y2))})
    assert d.kaydet(y2, simdi=_gec(y2)), capsys.readouterr().out
