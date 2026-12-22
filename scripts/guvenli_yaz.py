"""Betiklerin ortak yazma kuralı: var olan bir çıktı sessizce ezilmez.

- Dosya yoksa yazılır.
- Dosya var ve içerik aynıysa dokunulmaz (yeniden çalıştırmak zararsızdır).
- Dosya var ve içerik farklıysa durulur. `--yenile` verilirse eskisi önce tarihli bir kopyaya alınır.
"""
import os
import shutil
from datetime import datetime

YARDIM = "Var olan çıktı farklıysa eskisini tarihli kopyaya alıp yenisini yaz (varsayılan: dur)"


def yedekle(yol) -> str:
    """Dosyanın yanına tarihli kopyasını koyar, kopyanın yolunu döndürür."""
    govde, uzanti = os.path.splitext(str(yol))
    damga = datetime.now().strftime("%Y%m%d_%H%M%S")
    hedef, n = f"{govde}_yedek_{damga}{uzanti}", 1
    while os.path.exists(hedef):
        n += 1
        hedef = f"{govde}_yedek_{damga}_{n}{uzanti}"
    shutil.copy2(yol, hedef)
    print(f"[YEDEK] {yol} -> {hedef}")
    return hedef


def yaz(yol, icerik: bytes, yenile: bool = False) -> bool:
    """İçeriği yazar; dosya zaten aynıysa False döndürür."""
    yol = str(yol)
    if os.path.exists(yol):
        with open(yol, "rb") as f:
            if f.read() == icerik:
                return False
        if not yenile:
            raise SystemExit(f"{yol} zaten var ve yeni sonuçtan farklı; üzerine yazılmadı. "
                             "Eskisini kopyalayıp yenilemek için --yenile kullanın.")
        yedekle(yol)
    os.makedirs(os.path.dirname(os.path.abspath(yol)), exist_ok=True)
    gecici = yol + ".tmp"
    with open(gecici, "wb") as f:
        f.write(icerik)
    os.replace(gecici, yol)
    return True


def csv_yaz(df, yol, yenile: bool = False, encoding: str = "utf-8", **secenek) -> bool:
    """`df.to_csv(yol, index=False)` ile aynı baytları `yaz` kurallarıyla yazar."""
    metin = df.to_csv(index=False, lineterminator=os.linesep, **secenek)
    return yaz(yol, metin.encode(encoding), yenile)
