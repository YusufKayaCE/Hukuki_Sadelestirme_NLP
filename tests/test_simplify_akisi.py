"""HybridSimplifier akışı: paragraf ve yazım korunur, madde başlığı ayrılır, tek cümlenin hatası grubu düşürmez."""
import pytest

from src import model as m


class Model:
    is_loaded = True

    def __init__(self, cevir):
        self.cevir, self.gorulen = cevir, []

    def simplify_sentencewise(self, xs, **kwargs):
        self.gorulen += xs
        return [self.cevir(x) for x in xs]


def sadelestir(metin, cevir=lambda x: x.replace("öder", "verir"), **k):
    return m.HybridSimplifier(simplifier=Model(cevir)).simplify(metin, nli=False, alternatif=False, **k)


@pytest.mark.parametrize("metin", [
    "Birinci fıkra: kiracı öder.\n\nİkinci paragraf. Kiracı öder.",
    "Kiracı “30 m²” yer için bedel öder.",
    "Ayşe’nin payı ½ – kiracı öder.",
    "BAŞLIK\n\nKiracı öder.\r\nMalik alır.",
])
def test_paragraf_ve_yazim_aynen_kalir(metin):
    r = sadelestir(metin)
    assert r["simplified_text"] == metin.replace("\r\n", "\n").replace("öder", "verir")


def test_ilerleme_ve_durdurma():
    gorulen = []

    def ilerle(toplam, ara):
        gorulen.append((len(ara["sentence_details"]), toplam, ara["simplified_text"]))
        if len(gorulen) == 2:
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        sadelestir(" ".join(["Kiracı öder."] * 5), batch_size=2, ilerleme=ilerle)
    assert [x[:2] for x in gorulen] == [(2, 5), (4, 5)]
    assert gorulen[1][2] == " ".join(["Kiracı verir."] * 4)


class Sahte(m.LegalTextSimplifier):
    """Gerçek cümle/etiket akışı, sahte üretim."""

    def __init__(self, uret):
        self.uret, self.is_loaded, self.gorulen = uret, True, []

    def simplify_batch(self, texts, batch_size=8, *, _detay=False, **kwargs):
        self.gorulen += texts
        return [m._Uretim(self.uret(t), self.uret(t), "") for t in texts]


@pytest.mark.parametrize("baslik", ["MADDE 49- ", "MADDE 49 – (1) ", "Geçici Madde 2- ", "Madde 5/A - "])
def test_madde_basligi_modele_gitmez_ciktida_kalir(baslik):
    s = Sahte(lambda t: t.replace("öder", "verir"))
    r = m.HybridSimplifier(simplifier=s).simplify(baslik + "Kiracı bedeli öder.", nli=False, alternatif=False)
    assert s.gorulen == ["Kiracı bedeli öder."]
    assert r["simplified_text"] == baslik + "Kiracı bedeli verir."


@pytest.mark.parametrize("metin", ["Madde 49 uyarınca kiracı öder.", "Maddeye göre kiracı öder."])
def test_cumle_icindeki_madde_atfi_ayrilmaz(metin):
    s = Sahte(lambda t: t)
    m.HybridSimplifier(simplifier=s).simplify(metin, nli=False)
    assert s.gorulen == [metin]
