"""Her Colab defterinin .py ve .ipynb kopyası aynı kodu içerir."""
import json
import re
from pathlib import Path

import pytest

DEFTERLER = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.py"))


def _duz(metin, tur):
    metin = re.sub(r"(?m)^# ?" if tur == "markdown" else r"(?m)^# ?(?=[!%])", "", metin)
    return tur, "\n".join(s.rstrip() for s in metin.strip().splitlines())


@pytest.mark.parametrize("py", DEFTERLER, ids=lambda p: p.stem)
def test_kopyalar_ayni(py):
    metin = py.read_text(encoding="utf-8")
    basliklar = re.findall(r"(?m)^# %%(.*)$", metin)
    govdeler = re.split(r"(?m)^# %%.*\n", metin)[1:]
    a = [_duz(g, "markdown" if "markdown" in b else "code") for b, g in zip(basliklar, govdeler)]
    hucreler = json.loads(py.with_suffix(".ipynb").read_text(encoding="utf-8"))["cells"]
    b = [_duz("".join(h["source"]), h["cell_type"]) if h["cell_type"] == "code" else
         ("markdown", "\n".join(s.rstrip() for s in "".join(h["source"]).strip().splitlines())) for h in hucreler]
    assert a == b


def test_defter_sayisi():
    assert len(DEFTERLER) >= 6
