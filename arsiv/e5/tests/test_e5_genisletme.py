from calistir import yer
import csv
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

from scripts.e5_genisletme_kaynak import korunan_ve_mevcut_indeksle, nfc_norm
from scripts.sade_filtreler import atesman, kopya_orani

ROOT = Path(__file__).resolve().parents[3]
GEN = ROOT / "data" / "processed" / "e5_aday" / "genisletme_v1"
V2_PATH = ROOT / "data" / "processed" / "e5_aday" / "modern_380" / "egitim_e5_aday_v2.csv"
TOKENIZER_PATH = ROOT / "hukuki_model_e3" / "tokenizer.json"

BEKLENEN_SUTUNLAR = [
    "id",
    "original",
    "simplified",
    "prefix",
    "kanun",
    "madde",
    "kume",
    "source",
    "kaynak_turu",
    "duzeltildi",
]
BEKLENEN_V2_SHA256 = "9d196892f52bc5f8e9f26cf3fcda586e11cf9fd29557ef6a9bfabc654d8519fd"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def test_v2_degismemis():
    assert _sha256(V2_PATH) == BEKLENEN_V2_SHA256
    cols, rows = _read_csv(V2_PATH)
    assert cols == BEKLENEN_SUTUNLAR
    assert len(rows) == 2307


def test_genisletme_v1_dosyalari_ve_manifest():
    zorunlu = [
        "kaynak_adaylari.csv",
        "reddedilen_kaynaklar.csv",
        "denemeler.jsonl",
        "denetim.csv",
        "kabul_yeni.csv",
        "inceleme.csv",
        "reddedilen.csv",
        "egitim_e5_aday_v3.csv",
        "dagilim_once_sonra.csv",
        "DEGISIKLIKLER.txt",
        "RAPOR.txt",
        "durum.json",
        "manifest.json",
    ]
    for ad in zorunlu:
        p = GEN / ad
        assert p.exists(), f"Eksik çıktı dosyası: {p}"
        assert p.stat().st_size > 0, f"Boş çıktı dosyası: {p}"

    manifest = json.loads((GEN / "manifest.json").read_text(encoding="utf-8"))
    dosyalar = manifest.get("sha256", {})
    assert len(dosyalar) >= 13
    for rel_path, beklenen_hash in dosyalar.items():
        p = yer(rel_path)
        assert p.exists(), f"manifest.json içinde eksik dosya: {rel_path}"
        assert _sha256(p) == beklenen_hash, f"SHA-256 uyuşmuyor: {rel_path}"


def test_sema_boyut_ve_tekil_id():
    k_cols, k_rows = _read_csv(GEN / "kabul_yeni.csv")
    v3_cols, v3_rows = _read_csv(GEN / "egitim_e5_aday_v3.csv")

    assert k_cols == BEKLENEN_SUTUNLAR
    assert v3_cols == BEKLENEN_SUTUNLAR
    assert 693 <= len(k_rows) <= 1193
    assert len(v3_rows) == 2307 + len(k_rows)

    v3_ids = [r["id"] for r in v3_rows]
    assert len(v3_ids) == len(set(v3_ids)), "v3 içinde tekrar eden id var"

    for r in k_rows:
        assert r["id"].startswith("E5N_")
        assert r["prefix"] == "sadeleştir: "
        assert r["original"].strip()
        assert r["simplified"].strip()
        assert r["original"].strip() != r["simplified"].strip()


def test_sizinti_yok():
    _, k_rows = _read_csv(GEN / "kabul_yeni.csv")
    yasakli_norm, *_ = korunan_ve_mevcut_indeksle()

    for r in k_rows:
        assert nfc_norm(r["original"]) not in yasakli_norm, f"Sızıntı: {r['id']}"


def test_kabul_kalite_ve_tokenizer():
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    _, k_rows = _read_csv(GEN / "kabul_yeni.csv")
    for r in k_rows:
        org = r["original"]
        smp = r["simplified"]
        assert len(tok.encode(f"sadeleştir: {org}").ids) <= 256
        assert len(tok.encode(smp).ids) <= 256
        assert atesman(smp) - atesman(org) > 0
        assert kopya_orani(org, smp) < 0.85
