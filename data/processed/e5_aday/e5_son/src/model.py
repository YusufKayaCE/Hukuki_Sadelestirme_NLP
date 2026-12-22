"""
Hukuki Metin Sadeleştirme - Model Çıkarım (Inference) ve Hibrit Sadeleştirme Modülü.

Bu modül, Türkçe hukuki metinleri sadeleştirmek amacıyla HuggingFace tabanlı
dizi-diziye (seq2seq) modelleri çalıştırır ve kural tabanlı cümle bölücüler ile
terim sözlüklerini birleştiren hibrit bir yaklaşım sunar.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import alternatif as _alternatif
from . import anlam_koruma as _koruma
from . import nli as _nli
from . import sade_filtreler as _filtreler
from . import son_koruma as _son_koruma
from . import uretim_koruma as _uretim
from .dictionary_helper import LegalDictionaryHelper
from .metrics import atesman_readability
from .preprocessor import clean_text, cumle_araliklari, onar, yazimi_koru

try:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore
    AutoModelForSeq2SeqLM = None  # type: ignore
    AutoTokenizer = None  # type: ignore
    TORCH_AVAILABLE = False

# Loglama yapılandırması
logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


_ETIKET = re.compile(r"^\s*(?:\(\s*(?:\d+|[a-zçğıöşü])\s*\)|[a-zçğıöşü]\)|\d+[.)])\s+(?=\S)", re.I)


# "MADDE 49- (1)", "Geçici Madde 2 –": model bu başlığı düşürdüğü için ayrılır, çıktıya aynen eklenir
_MADDE_BASI = re.compile(r"^\s*(?:(?:ek|geçici|mükerrer)\s+)?madde\s+\d+(?:/[a-zçğıöşü])?\s*[-:.]+\s*(?:\(\s*\d+\s*\)\s*)?(?=[^\W\d])",
                         re.I)
_BENT_BASI = re.compile(r"(?<=[.!?])\s+(?=\(?[a-zçğıöşü]\)\s+)")

# Arayüzün yüklediği tek model ve değerlendirme betiğinin ölçtüğü model (spec S21; proje kökündeki klasör). Yalnız deney sonucuna göre değiştirilir.
# 2026-12-13: E3, kullanıcı kararıyla kayıtlı sapma olarak (S20'nin eski_yeni temiz SARI >= 50 koşulunda 46,80 ile
# kaldı; diğer üç koşulu geçti). Ayrıntı: .scratch/modern-sadelestirme-deneyi/spec.md S38.
AKTIF_MODEL = "hukuki_model_e3"


def _hukum_araliklari(text: str) -> List[Tuple[int, int]]:
    """Birlikte sadeleştirilecek birimlerin `text` içindeki konumları.

    Tamamlanmış hükümden sonraki etiketi ayırır, bağımlı bentleri giriş cümlesiyle birlikte tutar.
    """
    parcalar = []
    for a, b in cumle_araliklari(text):
        # Genel bölücü küçük harfle başlayan bentten önceki noktayı atlayabilir.
        for m in _BENT_BASI.finditer(text[a:b]):
            parcalar.append((a if not parcalar or parcalar[-1][1] <= a else son, a + m.start()))
            son = a + m.end()
        parcalar.append((son if parcalar and parcalar[-1][1] > a else a, b))
    sonuc: List[Tuple[int, int]] = []
    for a, b in parcalar:
        onceki = text[sonuc[-1][0]:sonuc[-1][1]] if sonuc else ""
        if onceki and (onceki.endswith((",", ";", ":")) or
                       (_ETIKET.match(text[a:b]) and not onceki.endswith((".", "!", "?")))):
            sonuc[-1] = (sonuc[-1][0], b)
        else:
            sonuc.append((a, b))
    return sonuc


def _tek_satir(text: str) -> str:
    """Modelin gördüğü biçim: temizlenmiş, tek satır."""
    return re.sub(r"\s+", " ", clean_text(text))


def _hukumler(text):
    text = clean_text(text)
    return [_tek_satir(text[a:b]) for a, b in _hukum_araliklari(text)]


def anlam_denetimi(kaynak: str, cikti: str) -> str:
    """Model çıktısının kaynağa göre riskli değişikliğini adlandırır; boş string = sorun yok.

    Sayı, olumsuzluk, bent, süre, istisna ve taraf kurallarında ilk ret gerekçesini döndürür.
    """
    if not cikti:
        return ""
    if kaynak == cikti:
        return ""
    if _koruma.sayilar_degisti(kaynak, cikti):
        # Atıf veya tarih değişince yalnızca genel sayı uyarısı göstermeyelim.
        k, h = (_koruma.kucuk(s) for s in (kaynak, cikti))
        return next((x for x in _koruma._atif_riskleri(k,h)
                     if x.startswith(("sıra","sayı — tarih"))), "sayı değişti")
    # "Aksi belirtilmedikçe" silinirse genel olumsuzluk yerine özel koşul kaybını göster.
    risk = _koruma.yapisal_risk(kaynak, cikti)
    if risk:
        return risk
    if _koruma.olumsuzluk_degisti(kaynak, cikti):
        return "olumsuzluk değişti"
    kritik, _ = _koruma.ek_denetim(kaynak, cikti)
    if kritik:
        return kritik[0]
    kip = _filtreler.kip_kaybi(kaynak, cikti)
    if kip:
        return "kip — " + {"izin": "izin veya takdir kayboldu",
                          "izin_eklenmesi": "izin veya takdir eklendi",
                          "zorunluluk_olumsuzu": "zorunluluğun yönü değişti"}.get(kip[0], kip[0])
    return next(iter(_uretim.riskler(kaynak, cikti)), "")


def anlam_uyarilari(kaynak: str, cikti: str) -> Dict[str, List[str]]:
    """Gösterilecek metindeki olası kayıpları birlikte bildir. Eş anlamlılar yanlış alarm verebilir."""
    if not cikti or kaynak == cikti:
        return {}
    bulgular = {
        "kip": _filtreler.kip_kaybi(kaynak, cikti),
        "kapsam": _koruma.kapsam_kaybi(kaynak, cikti),
        "terim": _filtreler.terim_kaybi(kaynak, cikti),
        "taraf": _koruma.taraf_kontrolu(kaynak, cikti)[1],
        "inceleme": _koruma.ek_denetim(kaynak, cikti)[1],
    }
    return {tur: kayiplar for tur, kayiplar in bulgular.items() if kayiplar}


def nli_uyarisi(kaynak: str, cikti: str) -> List[str]:
    """Kuralların göremediği anlam farkı için ikinci görüş. Yalnız uyarır; model yoksa boş döner."""
    if _nli.durum():
        return []
    try:
        if _nli.riskli(_nli.yerel_nli()(kaynak, cikti)):
            return ["karşılaştırma modeli iki cümleyi farklı anlamda buldu"]
    except Exception as hata:
        logger.warning("Anlam karşılaştırması yapılamadı: %s", hata)
        return ["NLI karşılaştırması tamamlanamadı"]
    return []


def dusen_ifadeler(kaynak: str, cikti: str, en_az: int = 3) -> List[str]:
    """Çıktıda karşılığı olmadan silinmiş, en az `en_az` sözcüklük ardışık kaynak ifadeleri.

    Eşik insan testinde ayarlandı (2026-12-14): E3 tahminlerinin %4'ünde tetikleniyor ve yakaladıkları gerçek
    içerik kaybı ("veya ruhsal bakımdan engelli olan", düşen bir bent). Uyarı içindir, çıktıyı reddetmez.
    """
    import difflib

    a, b = re.findall(r"\w+", kaynak), re.findall(r"\w+", cikti)
    al, bl = [_koruma.kucuk(w) for w in a], [_koruma.kucuk(w) for w in b]
    return [
        " ".join(a[i1:i2])
        for op, i1, i2, _, _ in difflib.SequenceMatcher(a=al, b=bl, autojunk=False).get_opcodes()
        if op == "delete" and i2 - i1 >= en_az
    ]


# ---------------------------------------------------------------------------
# Sınıf: LegalTextSimplifier
# ---------------------------------------------------------------------------


@dataclass
class _Uretim:
    metin: str
    ham: str
    neden: str = ""
    yeniden: bool = False
    ilk_ham: Optional[str] = None

    @property
    def ilk(self):
        return self.ham if self.ilk_ham is None else self.ilk_ham


def _mt5_yukleme_ayari(yol):
    """Bazı mT5 kayıtlarında yapılandırma aksini söylese de iki matris ayrıdır."""
    import json
    from transformers import __version__
    from pathlib import Path
    # 5.x ayrı çıkış ağırlığını tanır. Elle kapatma kodlayıcı ve çözücü
    # girişlerinin paylaşılan matrise bağlanmasını da engelleyebilir.
    if not __version__.startswith("4."):
        return {}
    cfg = Path(yol)/"config.json"
    dosya = Path(yol)/"model.safetensors"
    if not cfg.is_file() or not dosya.is_file():
        return {}
    bilgi = json.loads(cfg.read_text(encoding="utf8"))
    if bilgi.get("model_type") != "mt5" or not bilgi.get("tie_word_embeddings"):
        return {}
    from safetensors import safe_open
    with safe_open(str(dosya), framework="pt", device="cpu") as f:
        if {"lm_head.weight","shared.weight"} <= set(f.keys()):
            if not torch.equal(f.get_slice("lm_head.weight")[:16],f.get_slice("shared.weight")[:16]):
                return {"tie_word_embeddings": False}
    return {}


def _nli_puani(kaynak: str, cikti: str):
    """İki yönlü karşılaştırma. Model yoksa ya da hata verirse None; seçim kurallarla sürer."""
    if _nli.durum():
        return None
    try:
        return _nli.yerel_nli()(kaynak, cikti)
    except Exception as hata:
        logger.warning("Aday karşılaştırması yapılamadı: %s", hata)
        return None


def aday_sec(kaynak: str, metinler: List[str]) -> int:
    """Denetimden geçmiş, olasılık sırasındaki adaylardan birinin sırasını döndürür.

    Önce en az uyarı alanlar kalır (anlam karşılaştırmasındaki risk iki uyarı sayılır). Kalanlarda anlam yakınlığı,
    okunabilirlik kazancı, kaynağı daha az kopyalama ve modelin kendi sırası birlikte tartılır. Katsayılar 2026-12-22'de
    E5'in 288 doğrulama cümlesinde seçildi; komşu değerlerde sonuç benzerdir.
    """
    if len(metinler) < 2:
        return 0
    uyari = [sum(map(len, anlam_uyarilari(kaynak, m).values())) + len(dusen_ifadeler(kaynak, m))
             + len(_son_koruma.riskler(kaynak, m)) for m in metinler]
    puanlar, toplam = {}, {}
    for i in sorted(range(len(metinler)), key=lambda i: (uyari[i], i)):
        # Uyarısı daha çok olan aday artık öne geçemezse pahalı karşılaştırmayı yapma.
        if toplam and uyari[i] > min(toplam.values()):
            break
        puanlar[i] = _nli_puani(kaynak, metinler[i])
        toplam[i] = uyari[i] + (2 if puanlar[i] and _nli.riskli(puanlar[i]) else 0)
    en_az = min(toplam.values())
    taban = _filtreler.atesman(kaynak)

    def puan(i):
        n = puanlar[i]
        return (1.5 * min(_filtreler.atesman(metinler[i]) - taban, 25) / 10
                - 3 * _filtreler.kopya_orani(kaynak, metinler[i])
                + (3 * (min(n[:2]) - max(n[2:])) if n else 0) - .15 * i)

    return max((i for i in toplam if toplam[i] == en_az), key=puan)


class LegalTextSimplifier:
    """
    HuggingFace dizi-diziye (seq2seq) modellerini kullanarak hukuki metinleri
    otomatik olarak sadeleştiren çıkarım sınıfı.
    """

    def __init__(
        self,
        model_name_or_path: Optional[str] = None,
        device: Optional[str] = None,
        task_prefix: str = "sadeleştir: ",
    ) -> None:
        """
        LegalTextSimplifier sınıfını başlatır ve modeli yükler.

        Args:
            model_name_or_path (Optional[str]): HuggingFace model adı veya yerel kontrol noktası dizini.
                                    None verilirse model yüklenmez (yalnızca sözlük modu).
            device (Optional[str]): Kullanılacak hesaplama aygıtı ('cuda', 'cpu' vb.).
                                    None verilirse otomatik algılanır.
            task_prefix (str): Modele girdi verilmeden önce başına eklenecek görev ön eki.
        """
        self.model_name_or_path: str = model_name_or_path
        self.task_prefix: str = task_prefix

        # Donanım aygıtı tespiti
        if not TORCH_AVAILABLE:
            self.device = "cpu"
            self.tokenizer = None
            self.model = None
            self.is_loaded = False
            self.load_error = "torch/transformers kurulu değil (pip install -r requirements.txt)"
            logger.warning("torch ve transformers kütüphaneleri bulunamadı. Derin öğrenme modeli devre dışı.")
            return

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None
        self.is_loaded = False
        self.load_error: Optional[str] = None

        # Sözlük modunda ağdan model indirmeye çalışma
        if not model_name_or_path:
            logger.info("Model yolu verilmedi; yalnızca sözlük tabanlı sadeleştirme kullanılacak.")
            return

        # Modeli ve belirteçleyiciyi yükleme
        self._load_model_and_tokenizer()

    def _load_model_and_tokenizer(self) -> None:
        """
        Modeli ve belirteçleyiciyi belirtilen yoldan güvenli bir şekilde yükler.
        Hem tam ince ayarlı (full fine-tuned) modelleri hem de PEFT/LoRA adaptörlerini destekler.
        Dosyalar henüz indirilmemişse veya ağ hatası oluşursa zarifçe hata yakalar.
        """
        try:
            import os
            logger.info("Model ve belirteçleyici yükleniyor: %s (Cihaz: %s)", self.model_name_or_path, self.device)

            # 1. Belirteçleyici (Tokenizer) Yükleme
            try:
                import json
                ayar = os.path.join(self.model_name_or_path, "tokenizer_config.json")
                ek = {}
                if os.path.isfile(ayar):
                    with open(ayar, encoding="utf8") as f:
                        if json.load(f).get("extra_special_tokens") == []:
                            ek["extra_special_tokens"] = {}
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path, **ek)
            except Exception as hata:
                # Başka bir belirteçleyiciye geçmek anlamsız çıktı üretir; açıkça dur.
                raise ValueError(f"belirteçleyici yüklenemedi ({hata})") from hata

            # 2. Model Yükleme (LoRA Adaptörü mü, Tam Model mi kontrolü)
            adapter_config_path = os.path.join(self.model_name_or_path, "adapter_config.json")
            if os.path.exists(adapter_config_path):
                import json
                try:
                    from peft import PeftModel
                except ImportError as hata:
                    raise ValueError("bu model bir LoRA adaptörü; 'peft' paketi gerekli (pip install peft)") from hata
                with open(adapter_config_path, "r", encoding="utf-8") as f:
                    base_model_name = json.load(f)["base_model_name_or_path"]

                logger.info("LoRA adaptörü tespit edildi. Temel model: %s", base_model_name)
                base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)
                self.model = PeftModel.from_pretrained(base_model, self.model_name_or_path)
            else:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name_or_path, **_mt5_yukleme_ayari(self.model_name_or_path))

            self.model.to(self.device)
            self.model.eval()
            # GPU bf16 destekliyorsa bellek ve hız için bf16 (mT5 fp16'da taşma yapar, fp16 kullanılmaz)
            if self.device.type == "cuda" and torch.cuda.is_bf16_supported():
                self.model.to(torch.bfloat16)
            elif self.device.type == "cpu":
                torch.set_num_threads(max(1, os.cpu_count() or 1))
                # İsteğe bağlı: HUKUK_CPU_INT8=1 ile Linear katmanları 8-bit nicemlenir (~2x hız, küçük kalite kaybı)
                if os.environ.get("HUKUK_CPU_INT8") == "1":
                    self.model = torch.quantization.quantize_dynamic(self.model, {torch.nn.Linear}, dtype=torch.qint8)
            self.is_loaded = True
            logger.info("Model başarıyla yüklendi ve değerlendirme moduna alındı.")
        except Exception as err:
            logger.warning(
                "Model '%s' Hugging Face veya yerel diskten yüklenemedi: %s. "
                "Model dosyaları henüz indirilmemiş veya yol geçersiz olabilir. "
                "İlgili çıkarım çağrılarında geri çekilme (fallback) mekanizması kullanılacaktır.",
                self.model_name_or_path,
                err,
            )
            self.tokenizer = None
            self.model = None
            self.is_loaded = False
            self.load_error = str(err)

    def _generation_kwargs(
        self,
        input_len: int,
        max_length: int,
        num_beams: int,
        extra: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Tam belirteç bütçesi partideki diğer cümlelerin boyuna bağlı değildir."""
        gen = dict(max_length=max_length, num_beams=num_beams, early_stopping=num_beams > 1)
        gen.update({k:v for k,v in extra.items() if k not in ("max_length","num_beams","aday_sayisi")})
        if "max_new_tokens" in gen:
            gen.pop("max_length")
        if gen.get("num_return_sequences",1) != 1:
            raise ValueError("Kaynak başına tek çıktı gerekli")
        aday = extra.get("aday_sayisi") or 1
        if not 1 <= aday <= max(1, num_beams):
            raise ValueError("Aday sayısı 1 ile ışın sayısı arasında olmalı")
        if aday > 1:
            gen["num_return_sequences"] = aday
        return gen

    def simplify(self, text: str, max_length: int = 256, num_beams: int = 4, **kwargs: Any) -> str:
        if not text or not text.strip():
            return ""
        return self.simplify_sentencewise([text], max_length=max_length, num_beams=num_beams, **kwargs)[0]

    def _adaylar(self, encoded, kaynaklar, args, pencere):
        """EOS ve metin denetimi yapılmadan bir aday ekrana gönderilmez."""
        processors = list(args.get("logits_processor") or [])
        processors.append(_uretim.KaynakTekrarSiniri(encoded["input_ids"], pencere))
        with torch.no_grad():
            ids = self.model.generate(input_ids=encoded["input_ids"],
                attention_mask=encoded.get("attention_mask"), **dict(args, logits_processor=processors))
        ids = getattr(ids, "sequences", ids)
        n = args.get("num_return_sequences") or 1
        if len(ids) != len(kaynaklar) * n:
            raise ValueError("Üretim sayısı kaynak sayısıyla uyuşmuyor")
        sonuc = []
        for kaynak, row in zip([k for k in kaynaklar for _ in range(n)], ids.tolist()):
            ham = self.tokenizer.decode(row, skip_special_tokens=True).strip()
            _, eos = _uretim.bitis(row, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            neden = " | ".join(_uretim.riskler(kaynak, ham, eos))
            if not neden:
                neden = anlam_denetimi(kaynak, yazimi_koru(kaynak, ham))
            ilk = ham
            ham = yazimi_koru(kaynak, ham)
            sonuc.append(_Uretim(kaynak if neden else _koruma.etiketleri_koru(kaynak, ham), ham, neden, ilk_ham=ilk))
        if n == 1:
            return sonuc
        return [self._adaydan_sec(k, sonuc[i*n:(i+1)*n]) for i, k in enumerate(kaynaklar)]

    @staticmethod
    def _adaydan_sec(kaynak, adaylar):
        """Hiçbiri denetimden geçmediyse modelin ilk adayı, ret gerekçesiyle birlikte döner."""
        gecen = {}
        for x in adaylar:
            if not x.neden:
                gecen.setdefault(x.metin, x)
        if not gecen:
            return adaylar[0]
        metinler = list(gecen)
        secilen = gecen[metinler[aday_sec(kaynak, metinler)]]
        secilen.ilk_ham = adaylar[0].ilk
        return secilen

    def simplify_batch(self, texts: List[str], batch_size: int = 8, *, _detay=False, **kwargs: Any):
        """Girdiyi kesmeden üret. Şüpheli adayları bir kez ayrı üretip denetle."""
        if batch_size < 1:
            raise ValueError("Parti boyutu pozitif olmalı")
        metinler = [(s or "").strip() for s in texts]
        result = [_Uretim(s, "") for s in metinler]
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            return result if _detay else metinler

        for i in range(0, len(texts), batch_size):
            indisler = [j for j in range(i,min(i+batch_size,len(texts))) if metinler[j]]
            if not indisler:
                continue
            try:
                # Önce dolgusuz kodla. Tek bir aşırı uzun metin tüm partiyi şişirmesin.
                enc = self.tokenizer([self.task_prefix+metinler[j] for j in indisler],
                                     padding=False, truncation=False)
                hazir = {}
                # Model en çok max_length parça üretebilir; daha uzun girdinin çıktısı her zaman yarım kalırdı.
                sinir = min(_uretim.GIRIS_SINIRI, kwargs.get("max_length") or _uretim.GIRIS_SINIRI)
                for j, row in zip(indisler, enc["input_ids"], strict=True):
                    if len(row) > sinir:
                        result[j] = _Uretim(metinler[j],"",f"cümle model için çok uzun ({len(row)} parça, sınır {sinir})")
                    else:
                        hazir[j] = {"input_ids":row,"attention_mask":[1]*len(row)}
                if not hazir:
                    continue

                def uret(js, tekrar=False):
                    paket = self.tokenizer.pad([hazir[j] for j in js], padding=True,
                                                return_tensors="pt").to(self.device)
                    args = self._generation_kwargs(paket["input_ids"].shape[1],
                        kwargs.get("max_length",256),kwargs.get("num_beams",4),kwargs)
                    if tekrar:
                        # Yeni arama da aynı üst sınıra uyar. Zorunlu asgari uzunluk yok.
                        args.update(early_stopping=False, length_penalty=1.25)
                    return self._adaylar(paket,[metinler[j] for j in js],args,
                                         _uretim.YENIDEN_PENCERE if tekrar else _uretim.PENCERE)

                js = list(hazir)
                for j, aday in zip(js, uret(js), strict=True):
                    result[j] = aday
                riskli = [j for j in js if result[j].neden]
                if riskli:
                    try:
                        for j, aday in zip(riskli, uret(riskli,True), strict=True):
                            result[j].yeniden = True
                            if not aday.neden and not anlam_denetimi(metinler[j],aday.metin) and not anlam_uyarilari(metinler[j],aday.metin):
                                aday.yeniden = True
                                aday.ilk_ham = result[j].ilk
                                result[j] = aday
                    except Exception as hata:
                        logger.warning("İkinci üretim yapılamadı, riskli kaynaklar korunuyor: %s", hata)
            except Exception as hata:
                logger.error("Üretim hatası: %s", hata)
                for j in indisler:
                    # Tek cümlenin hatası grubun kalanını düşürmesin.
                    result[j] = (self.simplify_batch([metinler[j]], batch_size=1, _detay=True, **kwargs)[0]
                                 if len(indisler) > 1 else _Uretim(metinler[j],"","üretim hatası"))
        return result if _detay else [x.metin for x in result]

    def simplify_sentencewise(self, texts: List[str], batch_size: int = 8, *, _detay=False, **kwargs: Any):
        """Fıkra ve bent ön eklerini sakla. Her bağımsız cümle için tek sonuç zorunlu."""
        parcalar = []
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue
            for c in _hukumler(text):
                m = _ETIKET.match(c) or _MADDE_BASI.match(c)
                # İlk bent de diğerleriyle birlikte doğrulanmalı.
                if m and len(_koruma._bent_isaretleri(_koruma.kucuk(c))) > 1:
                    m = None
                parcalar.append((i, m[0] if m else "", c[m.end():] if m else c))
        ciktilar = self.simplify_batch([c for _,_,c in parcalar],batch_size=batch_size,_detay=True,**kwargs)
        if len(ciktilar)!=len(parcalar):
            ciktilar = [_Uretim(c,"","modelin çıktı sayısı kaynakla uyuşmuyor") for _,_,c in parcalar]
        sonuc = [[] for _ in texts]
        for (i,onek,kaynak), aday in zip(parcalar,ciktilar):
            if not isinstance(aday, _Uretim):  # Eski metin döndüren alt sınıflar
                ham = (aday or "").strip()
                neden = " | ".join(_uretim.riskler(kaynak,ham))
                aday = _Uretim(kaynak if neden else ham,ham,neden)
            metin = onek + aday.metin
            neden = aday.neden
            if not neden and _koruma._bent_isaretleri(_koruma.kucuk(onek+kaynak)):
                neden = anlam_denetimi(onek+kaynak, metin)
                if neden:
                    metin = onek+kaynak
                else:
                    metin = _koruma.etiketleri_koru(onek+kaynak, metin)
            sonuc[i].append(_Uretim(metin,onek+aday.ham,neden,aday.yeniden, onek+aday.ilk if aday.ilk else ""))
        tumu = [_Uretim(" ".join(x.metin for x in satir), " ".join(x.ham for x in satir),
                       " | ".join(x.neden for x in satir if x.neden), any(x.yeniden for x in satir),
                       " ".join(x.ilk for x in satir).strip())
                for satir in sonuc]
        return tumu if _detay else [x.metin for x in tumu]


# ---------------------------------------------------------------------------
# Sınıf: HybridSimplifier
# ---------------------------------------------------------------------------


class HybridSimplifier:
    """
    Kural tabanlı cümle bölme, sözlük tabanlı terim değişimi ve
    seq2seq derin öğrenme modelini birleştiren tam donanımlı hibrit sadeleştirici.
    """

    def __init__(
        self,
        simplifier: Optional[LegalTextSimplifier] = None,
        dictionary_helper: Optional[Any] = None,
        model_name_or_path: Optional[str] = None,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        """
        HybridSimplifier sınıfını yapılandırır.
        
        Args:
            simplifier (Optional[LegalTextSimplifier]): Önceden yüklenmiş model örneği.
            dictionary_helper (Optional[Any]): Terim sözlüğü örneği.
            model_name_or_path (str): Model örneği verilmemişse yüklenecek model yolu.
            model_name (Optional[str]): model_name_or_path için alternatif takma ad.
            device (Optional[str]): Hesaplama aygıtı.
        """
        if model_name is not None:
            model_name_or_path = model_name

        if simplifier is not None:
            self.simplifier: LegalTextSimplifier = simplifier
        else:
            self.simplifier = LegalTextSimplifier(model_name_or_path=model_name_or_path, device=device)

        self.dictionary_helper: Any = dictionary_helper if dictionary_helper is not None else LegalDictionaryHelper()

    def simplify(self, text: str, *, batch_size: int = 8, alternatif: bool = True, son_koruma: bool = True,
                 nli: bool = True, ilerleme: Optional[Callable[[int, Dict[str, Any]], None]] = None,
                 **uretim: Any) -> Dict[str, Any]:
        """
        Metni birim birim sadeleştirir. Birimlerin arasındaki boşluk, satır sonu ve paragraflar aynen korunur;
        değişmeyen birim kullanıcının yazdığı biçimiyle geri verilir.

        Args:
            text (str): Sadeleştirilecek metin.
            batch_size (int): Birlikte üretilecek birim sayısı.
            alternatif, son_koruma, nli (bool): İlgili katmanı açar/kapatır.
            ilerleme: Her partiden sonra (toplam birim sayısı, o ana kadarki sonuç) ile çağrılır. Sonuç, dönüş değeriyle
                aynı biçimdedir; biten birim sayısı `sentence_details` uzunluğudur.
            **uretim (Any): Model üretim parametreleri (max_length, num_beams ...). aday_sayisi=N verilirse kaynak başına
                N aday üretilir, denetimden geçenlerin en iyisi seçilir (`aday_sec`).

        Returns:
            Dict[str, Any]:
                - 'simplified_text': Birleştirilmiş nihai sade metin (str)
                - 'found_terms': Metin boyunca bulunan benzersiz hukuki terimler (List[dict])
                - 'original_sentences', 'simplified_sentences': birimler (List[str])
                - 'separators': i. birimden önce gelen boşluk/satır sonu (List[str])
                - 'readability_before', 'readability_after': Ateşman puanı (float)
                - 'sentence_details': Birim başına {original, first_model_output, model_output, output, status, reason, dropped, warnings};
                  status: 'sade' | 'ayni' | 'korundu' (anlam denetimi çıktıyı reddetti) | 'sozluk';
                  warnings: sunulan çıktıda kip, kapsam, terim, taraf ve NLI bazında olası kayıplar;
                  dropped: çıktıda karşılığı olmadan silinen 3+ sözcüklük ifadeler (uyarı)
        """
        if batch_size < 1:
            raise ValueError("batch_size pozitif olmalıdır")
        ham = onar(text or "").strip()
        araliklar = _hukum_araliklari(ham)
        ozgun = [ham[a:b] for a, b in araliklar]
        ayrac = [ham[a:b] for a, b in zip([0] + [b for _, b in araliklar], [a for a, _ in araliklar])]

        terimler: Dict[str, Dict[str, Any]] = {}
        details: List[Dict[str, Any]] = []

        def sonuc() -> Dict[str, Any]:
            n = len(details)
            kaynak = ham[:araliklar[n-1][1]] if n else ""
            sade = "".join(a + d["output"] for a, d in zip(ayrac, details))
            return {
                "simplified_text": sade,
                "found_terms": list(terimler.values()),
                "original_sentences": ozgun[:n],
                "simplified_sentences": [d["output"] for d in details],
                "separators": ayrac[:n],
                "sentence_details": list(details),
                "readability_before": atesman_readability(kaynak)["score"] if kaynak else 0.0,
                "readability_after": atesman_readability(sade)["score"] if sade else 0.0,
            }

        for i in range(0, len(ozgun), batch_size):
            parti = ozgun[i:i+batch_size]
            for cumle in parti:
                for t in self._terimler(cumle):
                    terimler.setdefault(_koruma.kucuk(t["term"]), t)
            if self.simplifier.is_loaded:
                yeni = self._modelle([_tek_satir(c) for c in parti], batch_size, uretim)
                if son_koruma:
                    yeni = _son_koruma.denetle(yeni)
                if alternatif:
                    son = i + len(parti)
                    yeni = _alternatif.uygula(
                        yeni, onceki=_tek_satir(ozgun[i-1]) if i else "",
                        sonraki=_tek_satir(ozgun[son]) if son < len(ozgun) else "",
                    )
                for d in yeni if nli else ():
                    if d["status"] == "sade" and not d.get("alternatif"):
                        fark = nli_uyarisi(d["original"], d["output"])
                        if fark:
                            d["warnings"] = {**d["warnings"], "nli": fark}
                yeni = [self._ozgun_yazim(d, c) for d, c in zip(yeni, parti)]
            else:
                yeni = [self._sozlukle(c) for c in parti]
            details.extend(yeni)
            if ilerleme:
                ilerleme(len(ozgun), sonuc())
        return sonuc()

    def _terimler(self, cumle: str) -> List[Dict[str, Any]]:
        bul = getattr(self.dictionary_helper, "find_terms", None)
        return bul(cumle) if bul else []

    def _modelle(self, kaynaklar: List[str], batch_size: int, uretim: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Kaynak başına bir karar: sade, aynı ya da gerekçesiyle birlikte korunmuş."""
        ek = {"_detay": True} if isinstance(self.simplifier, LegalTextSimplifier) else {}
        ciktilar = self.simplifier.simplify_sentencewise(kaynaklar, batch_size=batch_size, **uretim, **ek)
        eksik = len(ciktilar) != len(kaynaklar)
        if eksik:
            ciktilar = [""] * len(kaynaklar)
        details = []
        for kaynak, x in zip(kaynaklar, ciktilar):
            x = x if isinstance(x, _Uretim) else _Uretim(x or "", x or "")
            neden = x.neden or (anlam_denetimi(kaynak, x.metin) if x.metin.strip() else "boş model çıktısı")
            if eksik:
                neden = "modelin çıktı sayısı kaynak cümle sayısıyla uyuşmuyor"
            # Anlamı değişmiş olabilecek çıktı kullanılmaz; kaynak cümle aynen bırakılır.
            durum = "korundu" if neden else "ayni" if x.metin.strip() == kaynak.strip() else "sade"
            son = kaynak if neden else x.metin
            details.append({"original": kaynak, "model_output": x.ham, "output": son, "status": durum, "reason": neden,
                            "first_model_output": x.ilk, "yeniden_uretildi": x.yeniden,
                            "warnings": anlam_uyarilari(kaynak, son) if durum == "sade" else {},
                            "dropped": dusen_ifadeler(kaynak, son) if durum == "sade" else []})
        return details

    @staticmethod
    def _ozgun_yazim(d: Dict[str, Any], ozgun: str) -> Dict[str, Any]:
        """Kaynağı ve kaynaktan gelen sözcükleri kullanıcının yazdığı biçime (tırnak, m², satır sonu) döndürür."""
        return dict(d, original=ozgun, output=ozgun if d["output"] == d["original"] else yazimi_koru(ozgun, d["output"]))

    def _sozlukle(self, cumle: str) -> Dict[str, Any]:
        """Model yokken: terim korunur, sade karşılığı [..] içinde eklenir."""
        degistir = getattr(self.dictionary_helper, "replace_terms", None)
        sonuc = degistir(cumle) if degistir else cumle
        return {"original": cumle, "model_output": "", "output": sonuc[0] if isinstance(sonuc, tuple) else str(sonuc),
                "status": "sozluk", "reason": "", "dropped": [], "warnings": {}}
