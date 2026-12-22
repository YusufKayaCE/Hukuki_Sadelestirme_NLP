"""app.py: eski sonuç, yarıda kalan işlem, model yükleme hatası, belge yükleme ve insan değerlendirmesi."""
import csv
import sys
from types import SimpleNamespace

import pytest
import streamlit as st
from streamlit.runtime.scriptrunner import StopException
from streamlit.testing.v1 import AppTest

import src.model as m
from test_belge_okuma import docx_bayt, yukle

A, B = "Kiracı bedeli öder.", "Alacaklı *borçluya* karşı <b>dava</b> açar."


class Sahte:
    """Gerçek HybridSimplifier akışı, sahte model."""
    is_loaded = True
    load_error = None
    cevir = staticmethod(lambda s: s.replace("öder", "verir"))

    def simplify_sentencewise(self, xs, **kwargs):
        return [self.cevir(x) for x in xs]


@pytest.fixture
def model(monkeypatch, tmp_path):
    st.cache_resource.clear()
    sahte = Sahte()

    def kur(self, model_name_or_path=None, dictionary_helper=None):
        self.simplifier = sahte if model_name_or_path else SimpleNamespace(is_loaded=False)
        self.dictionary_helper = dictionary_helper
    monkeypatch.setattr(m.HybridSimplifier, "__init__", kur)
    monkeypatch.setattr("pathlib.Path.is_dir", lambda self: True)  # model klasörü olmayan bilgisayarda da çalışsın
    monkeypatch.setenv("HUKUK_DEGERLENDIRME_DOSYASI", str(tmp_path / "kayit.csv"))
    yield sahte
    st.cache_resource.clear()


def ac():
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert not at.exception
    return at


def dugme(at, ad):
    return next(b for b in at.button if ad in b.label)


def sadelestir(at, metin):
    at.text_area(key="main_legal_text_area").set_value(metin)
    dugme(at, "Metni Sadeleştir").click().run()
    assert not at.exception
    return at


def html(at):
    return " ".join(x.proto.body for x in at.get("html"))


def uyarilar(at):
    return " ".join(w.value for w in at.warning)


def test_acilista_rozet_yok(model):
    assert "badge" not in html(ac())


def test_metin_degisince_eski_sonuc_belli_olur_hatada_silinir(model):
    at = sadelestir(ac(), A)
    assert "Kiracı bedeli verir." in html(at) and "önceki metne ait" not in uyarilar(at)
    at.text_area(key="main_legal_text_area").set_value("Başka metin.").run()
    assert "önceki metne ait" in uyarilar(at)

    def patla(s):
        raise RuntimeError("bellek yetmedi")
    model.cevir = patla
    sadelestir(at, "Başka metin.")
    assert "bellek yetmedi" in at.error[0].value and at.session_state["sonuc"] is None


def test_paragraf_ve_ozel_karakterler(model):
    cikti = html(sadelestir(ac(), A + "\n\n" + B))
    assert "Kiracı bedeli verir.\n\n" in cikti
    assert "*borçluya*" in cikti and "&lt;b&gt;dava&lt;/b&gt;" in cikti


def test_durdurunca_biten_cumleler_kalir(model):
    n = []

    def dur(s):
        n.append(s)
        if len(n) > 4:
            raise StopException()
        return s.replace("öder", "verir")
    model.cevir = dur
    at = sadelestir(ac(), " ".join([A] * 9))
    assert at.session_state["sonuc"]["simplified_text"] == " ".join(["Kiracı bedeli verir."] * 4)
    at.run()
    assert "9 cümlenin ilk 4 tanesi" in uyarilar(at)
    dugme(at, "Değerlendirmeyi Kaydet").click().run()
    assert "sonuna kadar" in at.error[0].value


def test_basarisiz_yukleme_onbellege_alinmaz(model):
    model.is_loaded, model.load_error = False, "dosya bozuk"
    at = sadelestir(ac(), A)
    assert "dosya bozuk" in uyarilar(at) and "Yalnız sözlük" in html(at)
    model.is_loaded = True
    sadelestir(at, A)
    assert "dosya bozuk" not in uyarilar(at) and "model-badge" in html(at)


def test_belge_yukleme(model, monkeypatch):
    dosya = yukle("belge.docx", docx_bayt())
    monkeypatch.setattr("streamlit.delta_generator.DeltaGenerator.file_uploader", lambda *a, **k: dosya)
    at = ac()
    assert at.text_area(key="main_legal_text_area").value.startswith("Birinci paragraf.\n\nTür | Bedel")
    dosya = yukle("bos.txt", b" ")
    dosya.file_id = "baska"
    at.run()
    assert any("bos.txt" in e.value and "boş" in e.value for e in at.error)


def test_degerlendirme_kaydi(model, tmp_path):
    uzun = A + " " + "x" * 200 + " bildirilir."
    at = sadelestir(ac(), uzun)
    dugme(at, "Değerlendirmeyi Kaydet").click().run()
    assert "iki puanı" in at.error[0].value and not (tmp_path / "kayit.csv").exists()
    # Puanlanan metin, sonradan kutuya yazılan değil sonucu üreten metindir.
    at.text_area(key="main_legal_text_area").set_value("Sonradan yazılan metin.")
    at.radio[0].set_value(2)
    at.radio[1].set_value(5)
    next(t for t in at.text_area if "Görüşünüz" in t.label).set_value("=1+1")
    dugme(at, "Değerlendirmeyi Kaydet").click().run()
    assert not at.exception
    with (tmp_path / "kayit.csv").open(encoding="utf-8-sig", newline="") as f:
        r, = csv.DictReader(f)
    assert r["kaynak"] == uzun and r["cikti"] == uzun.replace("öder", "verir")
    assert (r["anlasilirlik"], r["anlam_korunumu"], r["yorum"]) == ("2", "5", "'=1+1")
    assert r["model"].startswith("hukuki_model_e5_son")


def test_cekirdek_yuklenemezse_neden_gosterilir(monkeypatch):
    monkeypatch.setitem(sys.modules, "src.model", None)
    at = AppTest.from_file("app.py", default_timeout=60).run()
    assert "Uygulama başlatılamadı" in at.error[0].value and not at.button
