"""E5 son eğitim paketi: dosyalar tam mı, eğitim hedefi doğru kuruluyor mu?"""
import json
import sys
from pathlib import Path

import pytest

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK / "scripts"))
import e5_son_paketle as pk  # noqa: E402


def test_paket_tam_ve_sizintisiz():
    assert pk.denetle() == []


def test_paketin_uzerine_yazilmaz():
    with pytest.raises(FileExistsError):
        pk.uret()


def test_defter_onceki_modellere_yazmaz():
    d = json.loads((pk.HEDEF / "E5_son.ipynb").read_text("utf8"))
    # Colab kaydettiğinde hücre kimliği ve çıktı ekler; yalnız içerik karşılaştırılır.
    icerik = lambda hucreler: [(c["cell_type"], "".join(c["source"])) for c in hucreler]
    assert icerik(d["cells"]) == icerik(pk.defter()["cells"])
    metin = "".join("".join(c["source"]) for c in d["cells"])
    assert "hukuki_model_e5_son" in metin
    assert "hukuki_model_e5_hizli" not in metin and "e5_deney_v13" not in metin


def test_cozucu_baslangici_ve_bitisi():
    eg = pytest.importorskip("e5_son_egit")
    g, h = eg.parti_yap([([5, 6, 7], [8, 9, 3]), ([5], [8, 3])], 2, 0)
    # VBART çözücüsü 2 ile başlar; etiket bir adım ileridedir ve EOS (3) ile biter.
    assert g["decoder_input_ids"].tolist()[0] == [2, 8, 9]
    assert h.tolist() == [[8, 9, 3], [8, 3, -100]]
    assert g["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]
