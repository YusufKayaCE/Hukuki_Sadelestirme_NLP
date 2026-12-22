"""Drive pilotuna gömülen kayıt ve çevrimdışı yeniden yükleme işlevleri."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import re
import shutil
import tempfile
import uuid


def ozet(yol):
    with yol.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pilot_dosyalar(yer):
    return {p.name: ozet(p) for p in sorted(yer.iterdir())
            if p.is_file() and p.name != "kayit.json"}


def pilot_kontrol(yer, paket):
    kayit = json.loads((yer / "kayit.json").read_text(encoding="utf8"))
    if (kayit["model"] != yer.name or kayit["adim"] != 186
            or kayit["paket"] != paket or kayit["surum"] not in ("E5_pilot_v5", "E5_pilot_v6")):
        raise ValueError("Model, adım veya V6 veri paketi uyuşmuyor.")
    gerekli = {"config.json", "generation_config.json", "model.safetensors",
               "tokenizer.json", "tokenizer_config.json"}
    if not gerekli.issubset(kayit["dosyalar"]) or pilot_dosyalar(yer) != kayit["dosyalar"]:
        raise IOError("Model dosyaları eksik veya SHA-256 uyuşmuyor.")
    return kayit


def pilot_ac(yer, tokenizer):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(yer), local_files_only=True, use_fast=True)
    ornek = "sadeleştir: Örnek."
    if (not tok.is_fast or len(tok) != len(tokenizer)
            or tok(ornek).input_ids != tokenizer(ornek).input_ids
            or (tok.pad_token_id, tok.eos_token_id) != (0, 1)):
        raise ValueError("Kaydedilen tokenizer doğrulanamadı.")
    model, bilgi = AutoModelForSeq2SeqLM.from_pretrained(
        str(yer), local_files_only=True, use_safetensors=True, output_loading_info=True)
    for alan in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if bilgi.get(alan):
            raise ValueError(f"Model yükleme sorunu {alan} {bilgi[alan]}")
    return model


def pilot_yaz(klasor, veri, model, tokenizer, paket, adim, fit, gecmis, ayar, uretim):
    import torch
    if adim != 186:
        raise ValueError("Pilot eğitimi tamamlanmadı.")
    ad = datetime.now(timezone.utc).strftime("E5_model_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8]
    yer = Path(tempfile.mkdtemp(prefix="agirlik_", dir=veri))
    print("Önce Colab diskine yazılıyor", yer)
    model.config.use_cache = True
    model.save_pretrained(yer, safe_serialization=True, max_shard_size="5GB")
    tokenizer.save_pretrained(yer, legacy_format=False)
    kayit = dict(surum="E5_pilot_v6", model=ad, adim=adim, paket=paket,
                 dosyalar=pilot_dosyalar(yer), egitim=fit, gecmis=gecmis,
                 ayar=ayar, uretim=uretim, model_rev=getattr(model.config, "_commit_hash", None),
                 egitim_gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    raw = json.dumps(kayit, ensure_ascii=False, indent=2, allow_nan=False).encode("utf8")
    hedef = klasor / ad
    hedef.mkdir()
    print("Drive'a aktarılıyor", hedef)
    for dosya in kayit["dosyalar"]:
        with (yer / dosya).open("rb") as f, (hedef / dosya).open("xb") as g:
            shutil.copyfileobj(f, g, length=8 * 1024**2)
    if pilot_dosyalar(hedef) != kayit["dosyalar"]:
        raise IOError(f"Drive kopyası eksik. Yerel dosyalar {yer}")
    # Doğrulanan kopyayı CPU'da aç. İkinci model GPU belleğini tüketmesin.
    kontrol = pilot_ac(yer, tokenizer)
    ilk, son = model.state_dict(), kontrol.state_dict()
    if ilk.keys() != son.keys() or any(not torch.equal(ilk[k].cpu(), son[k]) for k in ilk):
        raise ValueError("Yeniden yüklenen model eğitim sonundaki ağırlıklarla uyuşmuyor.")
    # Başarı kaydı yalnız tüm dosyalar ve model doğrulandıktan sonra yazılır.
    with (hedef / "kayit.json").open("xb") as f:
        f.write(raw)
    if (hedef / "kayit.json").read_bytes() != raw:
        raise IOError("Drive kayıt bilgisi doğrulanamadı.")
    return hedef, kayit


def pilot_geri_al(klasor, ad, paket, tokenizer):
    if not re.fullmatch(r"E5_model_\d{8}_\d{6}_[0-9a-f]{8}", ad):
        raise ValueError("KAYITLI_MODEL için yalnızca E5_model_ ile başlayan klasör adını girin.")
    yer = klasor / ad
    kayit = pilot_kontrol(yer, paket)
    return yer, kayit, pilot_ac(yer, tokenizer)
