"""Kaynak başına birkaç aday üretilince ilk aday reddedilirse sıradaki geçen aday kullanılır."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from src import model as m  # noqa: E402

KAYNAK = "Kiracı, kira bedelini ödemekle yükümlüdür."


class Kodlayici:
    pad_token_id, eos_token_id = 0, 1

    def __init__(self):
        self.metinler = {}

    def __call__(self, xs, **kw):
        return {"input_ids": [[5 + i, 1] for i, _ in enumerate(xs)]}

    def pad(self, satirlar, **kw):
        class Paket(dict):
            def to(self, _):
                return self
        return Paket(input_ids=torch.tensor([r["input_ids"] for r in satirlar]))

    def decode(self, satir, **kw):
        return self.metinler[satir[1]]


def sadelestirici(*partiler):
    s = m.LegalTextSimplifier(None, device="cpu")
    s.tokenizer, s.is_loaded, s.cagri = Kodlayici(), True, []

    def generate(input_ids, **kw):
        s.cagri.append(kw)
        ids = []
        for metin, bitti in partiler[len(s.cagri) - 1]:
            no = 10 + len(s.tokenizer.metinler)
            s.tokenizer.metinler[no] = metin
            ids.append([0, no, int(bitti)])
        return torch.tensor(ids)
    s.model = SimpleNamespace(generate=generate)
    return s


@pytest.fixture
def nli(monkeypatch):
    """Karşılaştırma modelinin yerine metne göre sabit sonuç koyar ve çağrıları sayar."""
    puan, cagri = {}, []

    def olc(a, b):
        cagri.append(b)
        return puan.get(b, (.9, .9, .01, .01))
    monkeypatch.setattr(m._nli, "durum", lambda: "")
    monkeypatch.setattr(m._nli, "yerel_nli", lambda: olc)
    return SimpleNamespace(puan=puan, cagri=cagri)


def test_varsayilan_tek_aday(nli):
    s = sadelestirici([("Kiracı, kira bedelini ödemek zorundadır.", True)])
    assert s.simplify_batch([KAYNAK]) == ["Kiracı, kira bedelini ödemek zorundadır."]
    assert "num_return_sequences" not in s.cagri[0] and not nli.cagri


def test_reddedilen_ilk_aday_yerine_gecen_aday_secilir(nli):
    s = sadelestirici([("Kiracı, kira bedelini ödemek zorunda değildir.", True),
                       ("Kiracı, kira bedelini ödemek zorundadır.", True)])
    x, = s.simplify_batch([KAYNAK], num_beams=2, aday_sayisi=2, _detay=True)
    assert x.metin == "Kiracı, kira bedelini ödemek zorundadır." and not x.neden and not x.yeniden
    assert x.ilk == "Kiracı, kira bedelini ödemek zorunda değildir."
    assert s.cagri[0]["num_return_sequences"] == 2 and len(s.cagri) == 1


def test_adaylar_kendi_kaynagiyla_eslesir(nli):
    s = sadelestirici([("Bedeli öder.", True), ("Bedeli verir.", True), ("Karar verir.", True), ("Karar alır.", True)])
    a, b = s.simplify_batch(["Bedeli ifa eder.", "Karar ittihaz eder."], num_beams=2, aday_sayisi=2)
    assert a.startswith("Bedeli") and b.startswith("Karar")


def test_hicbiri_gecmezse_ikinci_uretim_ve_kaynak(nli):
    bozuk = [("Kiracı, kira bedelini ödemek zorunda değildir.", True), ("Kiracı bedeli", False)]
    s = sadelestirici(bozuk, bozuk)
    x, = s.simplify_batch([KAYNAK], num_beams=2, aday_sayisi=2, _detay=True)
    assert x.metin == KAYNAK and x.neden and x.yeniden and len(s.cagri) == 2


@pytest.mark.parametrize("puan", [(.9, .5, .01, .01), (.9, .9, .06, .01), None])
def test_anlami_dogrulanmayan_yedek_kullanilmaz(nli, monkeypatch, puan):
    iyi = "Kiracı, kira bedelini ödemek zorundadır."
    if puan is None:
        monkeypatch.setattr(m._nli, "durum", lambda: "yok")
    nli.puan[iyi] = puan
    parti = [("Kiracı, kira bedelini ödemek zorunda değildir.", True), (iyi, True)]
    x, = sadelestirici(parti, parti).simplify_batch([KAYNAK], num_beams=2, aday_sayisi=2, _detay=True)
    assert x.metin == KAYNAK and x.neden


def test_gecen_ilk_aday_degismez(nli):
    # İkinci aday daha okunaklı olsa bile modelin sırası korunur.
    s = sadelestirici([("Kiracı, kira bedelini ödemek zorundadır.", True), ("Kiracı kirayı ödemek zorundadır.", True)])
    assert s.simplify_batch([KAYNAK], num_beams=2, aday_sayisi=2) == ["Kiracı, kira bedelini ödemek zorundadır."]
    assert not nli.cagri


@pytest.mark.parametrize("ayar", [dict(num_beams=4, aday_sayisi=5), dict(num_beams=4, aday_sayisi=-1),
                                  dict(num_beams=4, num_return_sequences=2)])
def test_gecersiz_aday_sayisi(ayar):
    s = m.LegalTextSimplifier(None, device="cpu")
    with pytest.raises(ValueError):
        s._generation_kwargs(10, 256, ayar["num_beams"], ayar)
