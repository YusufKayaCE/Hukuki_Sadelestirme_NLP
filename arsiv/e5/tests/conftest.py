"""Arşiv testleri güncel kuralları değil, arşivdeki donmuş kodu sınar."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calistir  # noqa: E402

calistir.kur()
