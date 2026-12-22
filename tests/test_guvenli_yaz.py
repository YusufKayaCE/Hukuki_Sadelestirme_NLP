"""Çıktı dosyaları sessizce ezilmez."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from guvenli_yaz import csv_yaz  # noqa: E402
import kanun_paralel_veri_indir as kanun  # noqa: E402


@pytest.mark.parametrize("kodlama", ["utf-8", "utf-8-sig"])
def test_ayni_icerik_yazilmaz_farkli_icerik_durur(tmp_path, kodlama):
    yol, df = tmp_path / "v.csv", pd.DataFrame({"a": ["çöğüş, ı", "x\ny"]})
    df.to_csv(yol, index=False, encoding=kodlama)
    ilk = yol.read_bytes()
    assert csv_yaz(df, yol, encoding=kodlama) is False
    with pytest.raises(SystemExit, match="--yenile"):
        csv_yaz(df.head(1), yol, encoding=kodlama)
    assert yol.read_bytes() == ilk
    assert csv_yaz(df.head(1), yol, yenile=True, encoding=kodlama) is True
    yedek, = tmp_path.glob("v_yedek_*.csv")
    assert yedek.read_bytes() == ilk and len(pd.read_csv(yol)) == 1


def test_tek_kanun_ana_dosyaya_yazmaz():
    assert kanun.cikti_yollari(None) == (kanun.OUT_CSV, kanun.REVIEW_CSV)
    tek = kanun.cikti_yollari("818-6098")
    assert not set(tek) & {kanun.OUT_CSV, kanun.REVIEW_CSV} and "818-6098" in tek[0]
    with pytest.raises(SystemExit):
        kanun.cikti_yollari("1-2")
