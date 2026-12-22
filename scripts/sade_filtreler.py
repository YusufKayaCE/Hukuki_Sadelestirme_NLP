"""Metin filtreleri src/sade_filtreler.py dosyasına taşındı. Eski içe aktarma yollarını kullanan betikler için köprü."""
import importlib
import sys
from pathlib import Path

_KOK = Path(__file__).resolve().parent.parent
if not (_KOK / "src" / "sade_filtreler.py").is_file():
    raise ImportError("Bu dosya yalnız bir köprü. Drive'a src/sade_filtreler.py, src/metrics.py ve src/preprocessor.py "
                      "dosyalarını yükleyin.")
if str(_KOK) not in sys.path:
    sys.path.append(str(_KOK))
sys.modules[__name__] = importlib.import_module("src.sade_filtreler")
