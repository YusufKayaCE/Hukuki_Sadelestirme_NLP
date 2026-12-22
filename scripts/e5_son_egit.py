"""E5 son eğitim: Türkçe temel model (VBART), süzülmüş kendi kendine eğitim ve ağırlık ortalaması.

Colab'da `E5_son.ipynb` çalıştırır; betik, `src/` ve `veri/` aynı klasördedir (scripts/e5_son_paketle.py hazırlar).
Aşamalar sırayla yürür, her biri biter bitmez diske yazılır. Yarıda kesilirse aynı komut kaldığı yerden sürer:

  1. tarama   Birkaç öğrenme hızı ayrı ayrı denenir. Her turda 300 doğrulama cümlesi üretilip ölçülür.
  2. ortalama En iyi denemenin en iyi turlarının ağırlıkları ortalanır.
  3. etiket   En iyi model etiketsiz kanun cümlelerine aday üretir. Kurallardan, uyarılardan ve iki yönlü
              anlam karşılaştırmasından geçen adaylar yeni eğitim örneği olur.
  4. ikinci   Aynı temel model, özgün veri ve yeni örneklerle baştan eğitilir, yine ortalanır.
  5. kayıt    Ölçümde en iyi olan yazılır. Doğrulamanın 8'er adayı da saklanır.

Seçim ölçütü önceki E5 ile aynıdır (`src/nli.py`, `puan` içindeki `ham`). Otomatik ölçüm hukukçu onayı değildir.
"""
import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

KOK = Path(__file__).resolve().parent
if not (KOK / "src").is_dir():   # Projede scripts/ altından çalıştırılırsa
    KOK = KOK.parent
sys.path.insert(0, str(KOK))

from src import metrics, nli as olcut, sade_filtreler as sf, uretim_koruma as koruma  # noqa: E402

MODEL = "vngrs/VBART-Large-Base"
SURUM = "893243ae85d31c269280eb6ef2805f516a221d2c"
ONEK = "sadeleştir: "
SINIR = dict(kritik=8, nli_risk=14, olumsuz=1)
UZUNLUK = 256
TOHUM = 42
TEMIZ = get_context("spawn")   # CUDA açıkken fork edilen işlem kilitlenebilir


def yaz(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def tohumla(n=TOHUM):
    random.seed(n)
    np.random.seed(n)
    torch.manual_seed(n)


def atomik_json(yol, veri):
    gecici = Path(str(yol) + ".yeni")
    gecici.write_text(json.dumps(veri, ensure_ascii=False, indent=1), encoding="utf8")
    gecici.replace(yol)


# --- Belirteçleme -----------------------------------------------------------

def kodla(tok, ciftler):
    """Girdi, belirteçleyicinin uygulamada verdiği biçimdedir. Hedefin sonuna EOS eklenir."""
    satirlar = []
    for kaynak, hedef in ciftler:
        x = tok(ONEK + kaynak).input_ids
        y = [t for t in tok(hedef).input_ids if t != tok.eos_token_id] + [tok.eos_token_id]
        if len(x) <= UZUNLUK and len(y) <= UZUNLUK:
            satirlar.append((x, y))
    if len(satirlar) != len(ciftler):
        yaz(f"uzunluk sınırı nedeniyle atlanan çift: {len(ciftler) - len(satirlar)}")
    return satirlar


def doldur(diziler, deger):
    boy = max(map(len, diziler))
    return torch.tensor([list(d) + [deger] * (boy - len(d)) for d in diziler])


def parti_yap(satirlar, baslangic, pad):
    x, y = zip(*satirlar)
    girdi, hedef = doldur(x, pad), doldur(y, -100)
    # MBart'ın hazır kaydırması başa EOS koyar. Üretim ise decoder_start_token_id ile başlar; elle kaydırılır.
    cozucu = torch.cat([torch.full((len(y), 1), baslangic), hedef[:, :-1]], 1).masked_fill_(
        torch.cat([torch.zeros(len(y), 1, dtype=torch.bool), hedef[:, :-1] == -100], 1), pad)
    maske = doldur([[1] * len(d) for d in x], 0)
    return dict(input_ids=girdi, attention_mask=maske, decoder_input_ids=cozucu), hedef


# --- Üretim ve ölçüm ----------------------------------------------------------

class Uretici:
    def __init__(self, model, tok, aygit):
        self.model, self.tok, self.aygit = model, tok, aygit

    @torch.inference_mode()
    def __call__(self, kaynaklar, isin=4, aday=1, parti=48, bildir=""):
        """Kaynak başına `aday` tane (metin, bitti mi, puan)."""
        self.model.eval()
        kod = [self.tok(ONEK + k).input_ids for k in kaynaklar]
        sira = sorted(range(len(kod)), key=lambda i: -len(kod[i]))
        sonuc, bas = [None] * len(kod), time.time()
        for n, i in enumerate(range(0, len(sira), parti)):
            js = sira[i:i + parti]
            ids = doldur([kod[j] for j in js], self.tok.pad_token_id).to(self.aygit)
            boy = min(UZUNLUK, int(ids.shape[1] * 1.8) + 24)
            with torch.autocast(self.aygit.type, torch.bfloat16, enabled=self.aygit.type == "cuda"):
                c = self.model.generate(
                    input_ids=ids, attention_mask=(ids != self.tok.pad_token_id).long(), num_beams=isin,
                    num_return_sequences=aday, max_length=boy, early_stopping=True, output_scores=True,
                    return_dict_in_generate=True, logits_processor=[koruma.KaynakTekrarSiniri(ids)])
            satir = c.sequences.tolist()
            puan = c.sequences_scores.tolist() if c.get("sequences_scores") is not None else [0.0] * len(satir)
            for q, j in enumerate(js):
                sonuc[j] = [(self.tok.decode(s, skip_special_tokens=True).strip(),
                             koruma.bitis(s, self.tok.eos_token_id, self.tok.pad_token_id)[1], float(p))
                            for s, p in zip(satir[q * aday:(q + 1) * aday], puan[q * aday:(q + 1) * aday])]
            if bildir and n % 20 == 0:
                yaz(f"{bildir}: {min(i + parti, len(sira))}/{len(sira)}, {time.time() - bas:.0f} sn")
        return sonuc


_NLI = None


def _nli_ac(klasor):
    global _NLI
    _NLI = olcut.NLI(klasor)


def _nli_olc(cift):
    return _NLI(*cift)


class Anlam:
    """İki yönlü karşılaştırmayı birkaç işlemde yürütür."""

    def __init__(self, klasor, is_sayisi):
        self.havuz = ProcessPoolExecutor(is_sayisi, TEMIZ, initializer=_nli_ac, initargs=(str(klasor),))
        self.bellek = {}

    def __call__(self, ciftler):
        yeni = [c for c in dict.fromkeys(ciftler) if c not in self.bellek]
        self.bellek.update(zip(yeni, self.havuz.map(_nli_olc, yeni, chunksize=16)))
        return [self.bellek[c] for c in ciftler]


def olc(uretilen, val, anlam):
    ks, hs = val.original.tolist(), val.simplified.tolist()
    ms = [u[0][0] for u in uretilen]
    satirlar, ayrinti = [], []
    for k, h, (m, bitti, _), n in zip(ks, hs, (u[0] for u in uretilen), anlam(list(zip(ks, ms)))):
        neden = {}
        r = olcut.satir(k, m, n, aciklama=neden, uretim_riskleri=koruma.riskler(k, m, bitti))
        satirlar.append(r)
        ayrinti.append(dict(original=k, simplified=h, tahmin=m, **r, **neden))
    sari = metrics.corpus_sari(ks, ms, hs)["sari"]
    p = olcut.puan(satirlar, sari, SINIR)
    p["kazanc"] = float(np.mean([sf.atesman(m) - sf.atesman(k) for k, m in zip(ks, ms)]))
    p["kopya"] = 100 * float(np.mean([sf.kopya_orani(k, m) for k, m in zip(ks, ms)]))
    return {k: round(float(v), 3) for k, v in p.items()}, pd.DataFrame(ayrinti)


def ozet(p):
    return (f"puan {p['ham']:.2f} | SARI {p['sari']:.2f} | kritik %{p['kritik']:.1f} | anlam riski %{p['nli_risk']:.1f} | "
            f"olumsuz %{p['olumsuz']:.1f} | okunurluk +{p['kazanc']:.1f} | kopya %{p['kopya']:.0f}")


# --- Eğitim -------------------------------------------------------------------

def model_ac(yol, surum, aygit):
    ek = {"revision": surum} if surum else {}
    m = AutoModelForSeq2SeqLM.from_pretrained(yol, **ek).float()
    # Uzunluk sınırında zorla EOS koymak, yarım kalan çıktıyı tamamlanmış gösterir.
    m.generation_config.forced_eos_token_id = None
    if getattr(m.config, "forced_eos_token_id", None) is not None:
        m.config.forced_eos_token_id = None
    return m.to(aygit)


def kaydet_agirlik(model, yol):
    gecici = Path(str(yol) + ".yeni")
    torch.save({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, gecici)
    gecici.replace(yol)


def kopyala(yedek, cikti, *adlar):
    """Bağlantı koparsa kaybolmaması gereken az sayıda dosyayı kalıcı klasöre yazar."""
    for ad in adlar if yedek else ():
        for f in sorted(cikti.glob(ad)):
            yeni = Path(yedek) / f.relative_to(cikti)
            yeni.parent.mkdir(parents=True, exist_ok=True)
            gecici = Path(str(yeni) + ".yeni")
            shutil.copyfile(f, gecici)
            gecici.replace(yeni)


def egit(ad, ciftler, hiz, a, ortam, klasor):
    """Bir deneme. Her turun sonucu diske yazılır. Biten deneme yeniden çalışmaz."""
    klasor = klasor / ad
    klasor.mkdir(parents=True, exist_ok=True)
    kayit = klasor / "sonuc.json"
    if kayit.exists():
        s = json.loads(kayit.read_text(encoding="utf8"))
        yaz(f"{ad} hazır, en iyi tur {s['en_iyi']}: {ozet(s['turlar'][str(s['en_iyi'])])}")
        return s
    tok, val, anlam, aygit = ortam["tok"], ortam["val"], ortam["anlam"], ortam["aygit"]
    tohumla()
    model = model_ac(a.model, a.surum, aygit)
    baslangic = model.generation_config.decoder_start_token_id or model.config.decoder_start_token_id
    veri = kodla(tok, ciftler)
    adim_tur = math.ceil(len(veri) / a.parti)
    toplam = adim_tur * a.tur
    # Yanlılık ve norm katmanlarına ağırlık küçültme uygulanmaz.
    ayri = [[], []]
    for p in model.parameters():
        ayri[p.ndim < 2].append(p)
    opt = torch.optim.AdamW([dict(params=ayri[0], weight_decay=.01), dict(params=ayri[1], weight_decay=0.)], lr=hiz,
                            betas=(.9, .98), eps=1e-6, fused=aygit.type == "cuda")
    isinma = max(1, int(.06 * toplam))
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / isinma, max(0., (toplam - s) / max(1, toplam - isinma))))
    yaz(f"{ad}: {len(veri)} örnek, hız {hiz}, {a.tur} tur, turda {adim_tur} adım")
    turlar, en_iyi, sabir = {}, None, 0
    for tur in range(1, a.tur + 1):
        model.train()
        rng = random.Random(TOHUM * 1000 + tur)
        sira = list(range(len(veri)))
        rng.shuffle(sira)
        # Benzer uzunlukları yan yana getirmek dolguyu azaltır; partilerin sırası yine karışıktır.
        blok = a.parti * 24
        sira = [j for i in range(0, len(sira), blok) for j in sorted(sira[i:i + blok], key=lambda q: len(veri[q][0]))]
        partiler = [sira[i:i + a.parti] for i in range(0, len(sira), a.parti)]
        rng.shuffle(partiler)
        kayip, bas = 0., time.time()
        for p in partiler:
            girdi, hedef = parti_yap([veri[j] for j in p], baslangic, tok.pad_token_id)
            girdi, hedef = {k: v.to(aygit) for k, v in girdi.items()}, hedef.to(aygit)
            with torch.autocast(aygit.type, torch.bfloat16, enabled=aygit.type == "cuda"):
                skor = model(**girdi, use_cache=False).logits
            l = torch.nn.functional.cross_entropy(skor.float().flatten(0, 1), hedef.flatten(), ignore_index=-100,
                                                  label_smoothing=a.yumusatma)
            if not torch.isfinite(l):
                raise RuntimeError(f"{ad}: kayıp sonlu değil")
            l.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
            plan.step()
            kayip += l.item()
        p, tablo = olc(Uretici(model, tok, aygit)(val.original.tolist(), parti=a.uretim_parti), val, anlam)
        turlar[tur] = dict(p, kayip=round(kayip / len(partiler), 4))
        tablo.to_csv(klasor / f"tur_{tur:02d}.csv", index=False, encoding="utf-8-sig")
        yaz(f"{ad} tur {tur}/{a.tur} ({time.time() - bas:.0f} sn) kayıp {turlar[tur]['kayip']} | {ozet(p)}")
        # Ortalama için yalnız en iyi üç turun ağırlığı tutulur.
        kaydet_agirlik(model, klasor / f"agirlik_{tur:02d}.pt")
        iyi = sorted(turlar, key=lambda t: -turlar[t]["ham"])
        for t in iyi[3:]:
            (klasor / f"agirlik_{t:02d}.pt").unlink(missing_ok=True)
        if iyi[0] == tur:
            en_iyi, sabir = tur, 0
        else:
            sabir += 1
            if sabir >= a.sabir:
                yaz(f"{ad}: {a.sabir} turdur artış yok, erken durdu")
                break
    del model, opt
    if aygit.type == "cuda":
        torch.cuda.empty_cache()
    s = dict(ad=ad, hiz=hiz, ornek=len(veri), en_iyi=en_iyi, turlar={str(k): v for k, v in turlar.items()})
    atomik_json(kayit, s)
    return s


def ortala(ad, dosyalar, a, ortam, klasor):
    """Verilen ağırlıkların ortalamasını ölçer ve yazar."""
    klasor.mkdir(parents=True, exist_ok=True)
    kayit, cikti = klasor / f"{ad}.json", klasor / f"{ad}.pt"
    if kayit.exists() and cikti.exists():
        return json.loads(kayit.read_text(encoding="utf8"))
    toplam = None
    for d in dosyalar:
        x = torch.load(d, map_location="cpu", weights_only=True)
        if toplam is None:
            toplam = {k: v.clone() for k, v in x.items()}
        else:
            for k, v in x.items():
                if v.is_floating_point():
                    toplam[k] += v
    toplam = {k: v / len(dosyalar) if v.is_floating_point() else v for k, v in toplam.items()}
    model = model_ac(a.model, a.surum, ortam["aygit"])
    model.load_state_dict(toplam)
    p, tablo = olc(Uretici(model, ortam["tok"], ortam["aygit"])(ortam["val"].original.tolist(), parti=a.uretim_parti),
                   ortam["val"], ortam["anlam"])
    kaydet_agirlik(model, cikti)
    tablo.to_csv(klasor / f"{ad}.csv", index=False, encoding="utf-8-sig")
    s = dict(ad=ad, puan=p, dosyalar=[str(d) for d in dosyalar])
    atomik_json(kayit, s)
    yaz(f"{ad}: {ozet(p)}")
    del model
    if ortam["aygit"].type == "cuda":
        torch.cuda.empty_cache()
    return s


def en_iyisi(ad, deneme, a, ortam, klasor):
    """Denemenin en iyi turu ile en iyi 2 ve 3 turunun ortalamasından en yüksek puanlıyı döndürür."""
    turlar = sorted(deneme["turlar"], key=lambda t: -deneme["turlar"][t]["ham"])[:3]
    dosya = [klasor / deneme["ad"] / f"agirlik_{int(t):02d}.pt" for t in turlar]
    adaylar = [(deneme["turlar"][turlar[0]], dosya[0], f"{deneme['ad']} tur {turlar[0]}")]
    for n in range(2, len(dosya) + 1):
        s = ortala(f"{ad}_ort{n}", dosya[:n], a, ortam, klasor)
        adaylar.append((s["puan"], klasor / f"{ad}_ort{n}.pt", f"{ad} ortalama {n}"))
    return max(adaylar, key=lambda x: x[0]["ham"])


# --- Kendi kendine eğitim -----------------------------------------------------

def _kural(x):
    """Adayların kural sonucu. Uyarısı olan aday eğitim örneği olamaz."""
    from src import model as uygulama, son_koruma
    kaynak, adaylar = x
    sonuc = []
    for metin, bitti, puan in adaylar:
        m = uygulama.yazimi_koru(kaynak, metin)
        if (m == kaynak or koruma.riskler(kaynak, m, bitti) or uygulama.anlam_denetimi(kaynak, m)
                or uygulama.anlam_uyarilari(kaynak, m) or uygulama.dusen_ifadeler(kaynak, m)
                or son_koruma.riskler(kaynak, m) or sf.kontrol(kaynak, m)):
            continue
        sonuc.append((m, puan))
    return kaynak, sonuc


def etiketle(agirlik, a, ortam, klasor):
    """Etiketsiz cümlelerden yalnız bütün denetimleri geçen çiftleri döndürür."""
    klasor.mkdir(parents=True, exist_ok=True)
    cikti = klasor / "yeni_ciftler.csv"
    if cikti.exists():
        return pd.read_csv(cikti, keep_default_na=False, dtype=str)
    havuz = pd.read_csv(KOK / "veri" / "havuz.csv", keep_default_na=False, dtype=str).head(a.havuz or None)
    ham = klasor / "adaylar.json"
    if not ham.exists():
        model = model_ac(a.model, a.surum, ortam["aygit"])
        model.load_state_dict(torch.load(agirlik, map_location="cpu", weights_only=True))
        u = Uretici(model, ortam["tok"], ortam["aygit"])(havuz.original.tolist(), isin=a.isin, aday=a.isin,
                                                        parti=max(1, a.uretim_parti // 2), bildir="etiketleme")
        atomik_json(ham, dict(zip(havuz.original, u)))
        del model
        if ortam["aygit"].type == "cuda":
            torch.cuda.empty_cache()
    adaylar = json.loads(ham.read_text(encoding="utf8"))
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) - 1) if a.islem > 1 else 1, TEMIZ) as ex:
        gecen = [x for x in ex.map(_kural, adaylar.items(), chunksize=32) if x[1]]
    yaz(f"kurallardan geçen kaynak: {len(gecen)}/{len(adaylar)}")
    # Karşılaştırma pahalı: her kaynakta en olası üç aday ölçülür.
    ciftler = [(k, m) for k, ms in gecen for m, _ in ms[:3]]
    puanlar = dict(zip(ciftler, ortam["anlam"](ciftler)))
    satirlar = []
    for k, ms in gecen:
        uygun = [(m, s) for m, s in ms[:3] if min(puanlar[k, m][:2]) >= a.anlam_alt and max(puanlar[k, m][2:]) <= .05]
        if uygun:
            # Olasılığı birbirine yakın adaylardan kaynağı daha az kopyalayan seçilir.
            ust = max(s for _, s in uygun)
            m, s = min((x for x in uygun if x[1] >= ust - .1), key=lambda x: sf.kopya_orani(k, x[0]))
            satirlar.append(dict(original=k, simplified=m, skor=round(s, 4)))
    df = pd.DataFrame(satirlar, columns=["original", "simplified", "skor"])
    df.to_csv(cikti, index=False, encoding="utf-8")
    yaz(f"yeni eğitim örneği: {len(df)}")
    return df.astype(str)


def modeli_yaz(agirlik, puan, ad, a, ortam, hedef, calisma):
    """Uygulamanın açabileceği klasör. Yarım kayıt asıl ada hiç geçmez."""
    gecici = Path(str(hedef) + "_yarim")
    shutil.rmtree(gecici, ignore_errors=True)
    model = model_ac(a.model, a.surum, ortam["aygit"])
    model.load_state_dict(torch.load(agirlik, map_location="cpu", weights_only=True))
    model.config.use_cache = True
    model.generation_config.update(num_beams=4, max_length=UZUNLUK, early_stopping=True)
    adaylar = Uretici(model, ortam["tok"], ortam["aygit"])(ortam["val"].original.tolist(), isin=a.isin, aday=a.isin,
                                                          parti=max(1, a.uretim_parti // 2))
    model.save_pretrained(gecici)
    ortam["tok"].save_pretrained(gecici)
    atomik_json(gecici / "dogrulama_adaylari.json", dict(zip(ortam["val"].original, adaylar)))
    atomik_json(gecici / "egitim_bilgisi.json", dict(
        deney="E5_son", temel_model=a.model, surum=a.surum, secilen=ad, puan=puan, ayarlar=vars(a), sinir=SINIR,
        esikleri_gecti=bool(puan["uygun"]), calisma=str(calisma)))
    gecici.rename(hedef)


def main(arg=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cikti", required=True, help="Ağırlıklar ve tablolar (Colab'da geçici disk; ~20 GB)")
    ap.add_argument("--yedek", help="Kalıcı klasör: tablolar, birinci aşamanın modeli ve yeni çiftler (~1,6 GB)")
    ap.add_argument("--hedef", required=True, help="Son modelin klasörü")
    ap.add_argument("--nli", required=True, help="Anlam karşılaştırma modelinin klasörü")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--surum", default=SURUM)
    ap.add_argument("--hizlar", type=float, nargs="+", default=[3e-5, 6e-5, 1e-4])
    ap.add_argument("--tur", type=int, default=12)
    ap.add_argument("--sabir", type=int, default=3)
    ap.add_argument("--parti", type=int, default=16)
    ap.add_argument("--uretim-parti", type=int, default=64)
    ap.add_argument("--yumusatma", type=float, default=.1)
    ap.add_argument("--isin", type=int, default=8)
    ap.add_argument("--havuz", type=int, default=0, help="Etiketlenecek cümle sayısı, 0 = hepsi")
    ap.add_argument("--anlam-alt", type=float, default=.6)
    ap.add_argument("--islem", type=int, default=max(1, (os.cpu_count() or 2) // 4))
    a = ap.parse_args(arg)
    cikti, hedef = Path(a.cikti), Path(a.hedef)
    if hedef.exists():
        yaz(f"Son model zaten var: {hedef}")
        return
    cikti.mkdir(parents=True, exist_ok=True)
    aygit = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if aygit.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        yaz("GPU", torch.cuda.get_device_name(0))
    oku = lambda ad: pd.read_csv(KOK / "veri" / ad, keep_default_na=False, dtype=str)
    eg, val = oku("egitim.csv"), oku("dogrulama.csv")
    if set(eg.original) & set(val.original):
        raise ValueError("Eğitim ile doğrulama çakışıyor")
    tok = AutoTokenizer.from_pretrained(a.model, **({"revision": a.surum} if a.surum else {}))
    ortam = dict(tok=tok, val=val, aygit=aygit, anlam=Anlam(a.nli, a.islem))
    ozgun = list(zip(eg.original, eg.simplified))

    if a.yedek and Path(a.yedek).is_dir() and not (cikti / "birinci.json").exists():
        for f in Path(a.yedek).rglob("*"):
            if f.is_file() and f.suffix != ".yeni":
                (cikti / f.relative_to(a.yedek)).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, cikti / f.relative_to(a.yedek))
    ilk = cikti / "birinci.json"   # Ağırlığından sonra yazılır; varsa ikisi de tamdır.
    if not ilk.exists():
        denemeler = [egit(f"tarama_{h:g}", ozgun, h, a, ortam, cikti) for h in a.hizlar]
        birinci = max(denemeler, key=lambda d: d["turlar"][str(d["en_iyi"])]["ham"])
        puan, dosya, ad = en_iyisi("birinci", birinci, a, ortam, cikti)
        shutil.copyfile(dosya, cikti / "birinci.pt")
        atomik_json(ilk, dict(puan=puan, ad=ad, hiz=birinci["hiz"]))
        kopyala(a.yedek, cikti, "tarama_*/*.json", "tarama_*/*.csv", "birinci.pt", "birinci.json")
    x = json.loads(ilk.read_text(encoding="utf8"))
    en, hiz = (x["puan"], cikti / "birinci.pt", x["ad"]), x["hiz"]
    yaz("Birinci aşama:", en[2], ozet(en[0]))

    yeni = etiketle(en[1], a, ortam, cikti / "etiket")
    kopyala(a.yedek, cikti, "etiket/yeni_ciftler.csv")
    if len(yeni) >= 200:
        # Yeni çiftler özgün verinin iki katını geçmesin; insan ve LLM denetimli veri baskın kalsın.
        yeni = yeni.sample(min(len(yeni), 2 * len(ozgun)), random_state=TOHUM)
        karma = ozgun * 2 + list(zip(yeni.original, yeni.simplified))
        ikinci = egit("ikinci", karma, hiz, a, ortam, cikti)
        aday = en_iyisi("ikinci", ikinci, a, ortam, cikti)
        yaz("İkinci aşama:", aday[2], ozet(aday[0]))
        kopyala(a.yedek, cikti, "ikinci/*.json", "ikinci/*.csv", "ikinci_*.json", "ikinci_*.csv")
        en = max(en, aday, key=lambda x: x[0]["ham"])
    modeli_yaz(en[1], en[0], en[2], a, ortam, hedef, cikti)
    yaz("SEÇİLEN:", en[2], ozet(en[0]))
    yaz("Eşikler:", "geçti" if en[0]["uygun"] else "geçmedi, model yine de kaydedildi")
    yaz("KAYDEDİLDİ:", hedef)


if __name__ == "__main__":
    main()
