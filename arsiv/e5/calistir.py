"""Bitmiş E5 aşamalarının betiklerini, o günkü kural koduyla birlikte çalıştırır.

Kullanım (proje kökünden):
  python -X utf8 arsiv/e5/calistir.py e5_devir --liste      arşivdeki bir betiği çalıştırır
  python -X utf8 -m pytest arsiv/e5/tests -q                arşiv testleri

`scripts/` ve `src/` klasörleri 2026-12-21 sürümünün aynısıdır ve değiştirilmez: kayıtlı kararlar, sayılar ve dosya
özetleri bu kodla üretildi. Güncel kurallar proje kökündeki `src/` klasöründedir.
Modüller kendilerini proje kökünde sanır, bu yüzden `data/` yolları değişmeden çalışır.
"""
import importlib.abc
import importlib.machinery
import importlib.util
import sys
from importlib.machinery import SourceFileLoader
from pathlib import Path

ARSIV = Path(__file__).resolve().parent
KOK = ARSIV.parents[1]


def yer(goreli):
    """Proje köküne göre verilen yolun bugünkü yeri. Betikler ve kurallar arşivde, veriler köktedir."""
    p = ARSIV / goreli
    return p if p.is_file() else KOK / goreli


class _Yukleyici(SourceFileLoader):
    def exec_module(self, module):
        module.__file__ = str(KOK / Path(self.path).relative_to(ARSIV))
        exec(compile(self.get_data(self.path), self.path, "exec"), module.__dict__)


class _Bulucu(importlib.abc.MetaPathFinder):
    def find_spec(self, ad, path=None, target=None):
        parca = ad.split(".")
        if parca[0] not in ("scripts", "src"):
            # Bazı betikler `scripts` klasörünü arama yoluna ekleyip modülü yalın adıyla çağırır.
            parca = ["scripts", ad] if (ARSIV / "scripts" / f"{ad}.py").is_file() else None
        if not parca:
            return None
        p = ARSIV.joinpath(*parca)
        if p.is_dir():
            bas = p / "__init__.py"
            if bas.is_file():
                return importlib.util.spec_from_file_location(ad, bas, loader=_Yukleyici(ad, str(bas)),
                                                              submodule_search_locations=[str(p)])
            spec = importlib.machinery.ModuleSpec(ad, None, is_package=True)
            spec.submodule_search_locations = [str(p)]
            return spec
        p = p.with_suffix(".py")
        return importlib.util.spec_from_file_location(ad, p, loader=_Yukleyici(ad, str(p))) if p.is_file() else None


def kur():
    if any(m == "src" or m.startswith("src.") for m in sys.modules):
        raise RuntimeError("Güncel src paketi zaten yüklü. Arşivi ayrı bir komutla çalıştırın.")
    sys.meta_path.insert(0, _Bulucu())
    if str(KOK) not in sys.path:
        sys.path.append(str(KOK))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    kur()
    betik = sys.argv.pop(1).removesuffix(".py")
    spec = importlib.util.find_spec(f"scripts.{betik}")
    if spec is None:
        sys.exit(f"Arşivde böyle bir betik yok: {betik}")
    sys.argv[0] = spec.origin
    ad = {"__name__": "__main__", "__file__": str(KOK / "scripts" / f"{betik}.py"), "__package__": "scripts",
          "__spec__": spec}
    exec(compile(Path(spec.origin).read_bytes(), spec.origin, "exec"), ad)
