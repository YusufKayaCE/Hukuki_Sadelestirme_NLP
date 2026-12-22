"""39 ve 40. aşamalardaki ölçümleri o zamanki kodla yeniden üretir."""
import hashlib
import importlib
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType

PAKET = Path(__file__).resolve().parents[1] / "data/processed/e5_aday/deney_v9/E5_deney.zip"
OZET = "d2cba294566b1365f70a93149d91850b34c7ee3a50257389510f6df319b2c3d8"


@lru_cache(maxsize=1)
def secim():
    # V8 ve V9 aynı kural sürümünü kullanıyor. Yalnız sabit arşivi, kendi
    # paket adıyla yükle. Güncel src modüllerini veya sys.path'i değiştirme.
    if hashlib.sha256(PAKET.read_bytes()).hexdigest() != OZET:
        raise ValueError("Tarihsel kural paketi değişmiş.")
    paket = ModuleType("_e5_sabit_v9")
    paket.__path__ = [str(PAKET / "e5_veri")]
    sys.modules[paket.__name__] = paket
    return importlib.import_module(paket.__name__ + ".e5_secim")
