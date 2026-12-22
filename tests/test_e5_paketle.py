"""E5 eğitim paketi: güncel kurallar, sınırlı hedef değişiklikleri."""
import json
import subprocess
import sys

import pytest

from scripts import e5_paketle as p


def test_paket(tmp_path):
    hedef = tmp_path / "deney"
    anahtar = p.uret(hedef)
    yeni, eski = p.oku(hedef / "E5_deney.zip"), p.oku(p.TABAN / "E5_deney.zip")
    degisen = {ad for ad in yeni if yeni[ad] != eski.get(ad)}
    assert yeni.keys() == eski.keys() | {"e5_veri/metrics.py", "e5_veri/preprocessor.py"}
    assert degisen <= {*p.guncel_kurallar(), "e5_veri/egitim.csv", "e5_veri/dogrulama.csv", "E5_deney.ipynb", "BASLA.txt", "manifest.json"}
    assert not p.eskimis(hedef)
    defter = "".join("".join(c["source"]) for c in json.loads(yeni["E5_deney.ipynb"])["cells"])
    assert f"hukuki_model_e5_{anahtar}" in defter and p.ESKI_KLASOR not in defter
    # Tek okunabilirlik hesabı; model yalnız 300 modern çiftle seçilir, 136 eski-yeni kanun çifti ayrı raporlanır.
    assert "from sade_filtreler import atesman" in defter and "198.825" not in defter
    assert 'metric_for_best_model="secim_skoru"' in defter and "    for i in VAL_MODERN:\n" in defter
    assert "m.update(puan(rows,m['sari_modern'],limit))" in defter and '"sari_eski_yeni"' in defter
    with pytest.raises(FileExistsError):
        p.uret(hedef)
    # Colab'da dosyalar düz klasörde durur ve paket olarak yüklenmez.
    for ad in p.guncel_kurallar():
        (tmp_path / ad.split("/")[1]).write_bytes(yeni[ad])
    a, b = "Dava açılmayacaktır.", "Dava açılacaktır."
    kod = f"import e5_secim, uretim_koruma; r = e5_secim.satir({a!r}, {b!r}, (1,1,0,0)); assert r['kritik'] and r['olumsuz']; " \
          "import sade_filtreler as s; assert s.atesman('TCK ve CMK hükümleri uygulanır.') < 100"
    subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", kod], cwd=tmp_path, check=True)


def test_dis_defterin_degismesi_yakalanir(tmp_path):
    hedef = tmp_path / "deney"
    p.uret(hedef)
    (hedef / "E5_deney.ipynb").write_bytes(b"{}")
    assert p.eskimis(hedef) == ["E5_deney.ipynb"]


def test_egitim_ve_dogrulama_ayni_olamaz():
    d = p.oku(p.HEDEF / "E5_deney.zip")
    d["e5_veri/dogrulama.csv"] = d["e5_veri/egitim.csv"]
    with pytest.raises(ValueError, match="eğitim/doğrulama"):
        p.veri_denetle(d)


def test_manifest_disi_ekleme_yakalanir(tmp_path):
    z = tmp_path / "bozuk.zip"
    z.write_bytes((p.TABAN / "E5_deney.zip").read_bytes())
    with p.ZipFile(z, "a") as paket:
        paket.writestr("fazla.txt", b"ek")
    with pytest.raises(ValueError, match="manifest"):
        p.oku(z)
