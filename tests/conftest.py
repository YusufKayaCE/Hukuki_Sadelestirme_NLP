"""Ortak test ayarı."""
import os

# Karşılaştırma modeli her bilgisayarda yok ve yüklemesi yavaş. Onu sınayan testler kendisi açar.
os.environ.setdefault("HUKUK_NLI", "0")
