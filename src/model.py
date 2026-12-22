"""
Hukuki Metin Sadeleştirme - Model Çıkarım (Inference) ve Hibrit Sadeleştirme Modülü.

Bu modül, Türkçe hukuki metinleri sadeleştirmek amacıyla HuggingFace tabanlı
dizi-diziye (seq2seq) modelleri çalıştırır ve kural tabanlı cümle bölücüler ile
terim sözlüklerini birleştiren hibrit bir yaklaşım sunar.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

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

# ---------------------------------------------------------------------------
# Yedek (Fallback) Fonksiyonlar ve Sınıflar
# ---------------------------------------------------------------------------


def _default_split_sentences(text: str) -> List[str]:
    """
    Kural tabanlı temel cümle bölücü yedek fonksiyonu.
    
    Args:
        text (str): Cümlelerine ayrılacak metin.
        
    Returns:
        List[str]: Cümle listesi.
    """
    if not text or not text.strip():
        return []
    # Nokta, soru işareti veya ünlemden sonraki boşluklardan bölme
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def _default_atesman_readability(text: str) -> float:
    """
    Ateşman Türkçe Okunabilirlik Formülü yedek hesaplayıcısı.
    Formül: 198.825 - 40.175 * (hece / kelime) - 2.610 * (kelime / cümle)
    
    Args:
        text (str): Hesaplanacak metin.
        
    Returns:
        float: Okunabilirlik puanı (0-100 aralığında puan yükseldikçe metin kolaylaşır).
    """
    if not text or not text.strip():
        return 0.0

    words = re.findall(r"\b\w+\b", text, flags=re.UNICODE)
    if not words:
        return 0.0

    vowels = set("aeıioöuüAEIİOÖUÜ")
    total_syllables = sum(sum(1 for char in word if char in vowels) for word in words)
    sentences = _default_split_sentences(text)
    total_sentences = max(len(sentences), 1)

    avg_syllables_per_word = total_syllables / len(words)
    avg_words_per_sentence = len(words) / total_sentences

    score = 198.825 - (40.175 * avg_syllables_per_word) - (2.610 * avg_words_per_sentence)
    return round(score, 2)


class _DefaultDictionaryHelper:
    """
    Harici sözlük modülü henüz hazır olmadığında kullanılan yedek hukuk sözlüğü yardımcısı.
    """

    DEFAULT_TERMS: Dict[str, str] = {
        "mücbir sebep": "zorunlu neden / beklenmedik durum",
        "haksız fiil": "hukuka aykırı davranış",
        "ifa": "borcu yerine getirme",
        "temerrüt": "ödemede gecikme / direnme",
        "fesih": "sözleşmeyi sonlandırma",
        "müteselsil": "birlikte / zincirleme sorumlu",
        "derpiş": "öngörme / dikkate alma",
        "hüsnüniyet": "iyi niyet",
        "suiniyet": "kötü niyet",
        "ehliyet": "hak kullanma yetkisi",
        "iptal": "geçersiz kılma",
        "zilyetlik": "fiili hakimiyet / elde bulundurma",
        "muaccel": "ödeme zamanı gelmiş",
        "müeyyide": "yaptırım",
        "ihtar": "resmi uyarı",
    }

    def find_terms(self, text: str) -> List[Dict[str, str]]:
        """Metin içindeki hukuki terimleri tespit eder."""
        found: List[Dict[str, str]] = []
        text_lower = text.lower()
        for term, meaning in self.DEFAULT_TERMS.items():
            if term in text_lower:
                found.append({
                    "term": term,
                    "replacement": meaning,
                    "meaning": meaning,
                })
        return found

    def replace_terms(self, text: str) -> Tuple[str, List[Dict[str, str]]]:
        """Metindeki hukuki terimleri yalın karşılıklarıyla değiştirir."""
        found = self.find_terms(text)
        replaced = text
        for item in found:
            term = item["term"]
            rep = item["replacement"]
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            replaced = pattern.sub(rep, replaced)
        return replaced, found


# ---------------------------------------------------------------------------
# Kardeş Modüllerden İçe Aktarma (src/ yapısı)
# ---------------------------------------------------------------------------

try:
    from src.preprocessor import split_sentences
except ImportError:
    try:
        from preprocessor import split_sentences
    except ImportError:
        split_sentences = _default_split_sentences

try:
    from src.dictionary_helper import LegalDictionaryHelper
except ImportError:
    try:
        from dictionary_helper import LegalDictionaryHelper
    except ImportError:
        LegalDictionaryHelper = _DefaultDictionaryHelper

try:
    from src.metrics import atesman_readability
except ImportError:
    try:
        from metrics import atesman_readability
    except ImportError:
        atesman_readability = _default_atesman_readability

# Eğitimle ortak filtreler ve yalnızca uygulamanın kullandığı yapısal kontroller.
try:
    if __package__:
        from scripts import sade_filtreler as _filtreler
        from . import anlam_koruma as _koruma
        from . import uretim_koruma as _uretim
    else:
        import os as _os
        import sys as _sys

        _SCRIPTS = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "scripts")
        if _SCRIPTS not in _sys.path:
            _sys.path.append(_SCRIPTS)
        import sade_filtreler as _filtreler
        import anlam_koruma as _koruma
        import uretim_koruma as _uretim
except ImportError:
    logger.exception("Anlam denetimi modülleri yüklenemedi.")
    _filtreler = None


_ETIKET = re.compile(r"^\s*(?:\(\s*(?:\d+|[a-zçğıöşü])\s*\)|[a-zçğıöşü]\)|\d+[.)])\s+(?=\S)", re.I)


def _hukumler(text):
    """Tamamlanmış hükümden sonraki etiketi ayır, bağımlı bentleri birlikte tut."""
    sonuc = []
    for cumle in split_sentences(text) or [text.strip()]:
        # Genel bölücü küçük harfle başlayan bentten önceki noktayı atlayabilir.
        for parca in re.split(r"(?<=[.!?])\s+(?=\(?[a-zçğıöşü]\)\s+)", cumle):
            if sonuc and (sonuc[-1].endswith((",", ";", ":")) or
                          (_ETIKET.match(parca) and not sonuc[-1].endswith((".", "!", "?")))):
                sonuc[-1] += " " + parca
            else:
                sonuc.append(parca)
    return sonuc


def anlam_denetimi(kaynak: str, cikti: str) -> str:
    """Model çıktısının kaynağa göre riskli değişikliğini adlandırır; boş string = sorun yok.

    Sayı, olumsuzluk, bent, süre, istisna ve taraf kurallarında ilk ret gerekçesini döndürür.
    """
    if not cikti:
        return ""
    if _filtreler is None:
        return "anlam denetimi çalıştırılamadı"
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
    if _filtreler is None or not cikti or kaynak == cikti:
        return {}
    bulgular = {
        "kip": _filtreler.kip_kaybi(kaynak, cikti),
        "kapsam": _koruma.kapsam_kaybi(kaynak, cikti),
        "terim": _filtreler.terim_kaybi(kaynak, cikti),
        "taraf": _koruma.taraf_kontrolu(kaynak, cikti)[1],
        "inceleme": _koruma.ek_denetim(kaynak, cikti)[1],
    }
    return {tur: kayiplar for tur, kayiplar in bulgular.items() if kayiplar}


def dusen_ifadeler(kaynak: str, cikti: str, en_az: int = 3) -> List[str]:
    """Çıktıda karşılığı olmadan silinmiş, en az `en_az` sözcüklük ardışık kaynak ifadeleri.

    Eşik insan testinde ayarlandı (2026-12-14): E3 tahminlerinin %4'ünde tetikleniyor ve yakaladıkları gerçek
    içerik kaybı ("veya ruhsal bakımdan engelli olan", düşen bir bent). Uyarı içindir, çıktıyı reddetmez.
    """
    import difflib

    a, b = re.findall(r"\w+", kaynak), re.findall(r"\w+", cikti)
    al, bl = [w.lower() for w in a], [w.lower() for w in b]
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


class LegalTextSimplifier:
    """
    HuggingFace dizi-diziye (seq2seq) modellerini kullanarak hukuki metinleri
    otomatik olarak sadeleştiren çıkarım sınıfı.
    """

    def __init__(
        self,
        model_name_or_path: Optional[str] = "google/mt5-small",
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
            except Exception:
                # Eğer yerel dizinde tokenizer yoksa varsayılan mt5-base tokenizer'ı dene
                self.tokenizer = AutoTokenizer.from_pretrained("google/mt5-base")

            # 2. Model Yükleme (LoRA Adaptörü mü, Tam Model mi kontrolü)
            adapter_config_path = os.path.join(self.model_name_or_path, "adapter_config.json")
            if os.path.exists(adapter_config_path):
                import json
                try:
                    with open(adapter_config_path, "r", encoding="utf-8") as f:
                        ad_cfg = json.load(f)
                    base_model_name = ad_cfg.get("base_model_name_or_path", "google/mt5-base")
                except Exception:
                    base_model_name = "google/mt5-base"

                logger.info("LoRA adaptörü tespit edildi. Temel model: %s", base_model_name)
                base_model = AutoModelForSeq2SeqLM.from_pretrained(base_model_name)
                try:
                    from peft import PeftModel
                    self.model = PeftModel.from_pretrained(base_model, self.model_name_or_path)
                except ImportError:
                    logger.warning("peft paketi bulunamadı, temel model kullanılıyor.")
                    self.model = base_model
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
        except (OSError, EnvironmentError, ValueError, Exception) as err:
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
        temperature: float,
        extra: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Tam belirteç bütçesi partideki diğer cümlelerin boyuna bağlı değildir."""
        gen = dict(max_length=max_length, num_beams=num_beams, early_stopping=num_beams > 1)
        if num_beams == 1 and temperature > 0.0 and temperature != 1.0:
            gen.update(do_sample=True, temperature=temperature, top_p=0.95)
        gen.update({k:v for k,v in extra.items() if k not in ("max_length","num_beams","temperature")})
        if "max_new_tokens" in gen:
            gen.pop("max_length")
        if gen.get("num_return_sequences",1) != 1:
            raise ValueError("Kaynak başına tek çıktı gerekli")
        return gen

    def simplify(self, text: str, max_length: int = 256, num_beams: int = 4,
                 temperature: float = 0.7, **kwargs: Any) -> str:
        if not text or not text.strip():
            return ""
        return self.simplify_sentencewise([text], max_length=max_length, num_beams=num_beams,
                                          temperature=temperature, **kwargs)[0]

    def _adaylar(self, encoded, kaynaklar, args, pencere):
        """EOS ve metin denetimi yapılmadan bir aday ekrana gönderilmez."""
        processors = list(args.get("logits_processor") or [])
        processors.append(_uretim.KaynakTekrarSiniri(encoded["input_ids"], pencere))
        with torch.no_grad():
            ids = self.model.generate(input_ids=encoded["input_ids"],
                attention_mask=encoded.get("attention_mask"), **dict(args, logits_processor=processors))
        ids = getattr(ids, "sequences", ids)
        if len(ids) != len(kaynaklar):
            raise ValueError("Üretim sayısı kaynak sayısıyla uyuşmuyor")
        sonuc = []
        for kaynak, row in zip(kaynaklar, ids.tolist()):
            ham = self.tokenizer.decode(row, skip_special_tokens=True).strip()
            _, eos = _uretim.bitis(row, self.tokenizer.eos_token_id, self.tokenizer.pad_token_id)
            neden = " | ".join(_uretim.riskler(kaynak, ham, eos))
            if not neden:
                neden = anlam_denetimi(kaynak, ham)
            sonuc.append(_Uretim(kaynak if neden else _koruma.etiketleri_koru(kaynak, ham), ham, neden))
        return sonuc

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
                for j, row in zip(indisler, enc["input_ids"], strict=True):
                    if len(row) > _uretim.GIRIS_SINIRI:
                        result[j] = _Uretim(metinler[j],"","girdi sınırı aşıldı, kaynak kesilmedi")
                    else:
                        hazir[j] = {"input_ids":row,"attention_mask":[1]*len(row)}
                if not hazir:
                    continue

                def uret(js, tekrar=False):
                    paket = self.tokenizer.pad([hazir[j] for j in js], padding=True,
                                                return_tensors="pt").to(self.device)
                    args = self._generation_kwargs(paket["input_ids"].shape[1],
                        kwargs.get("max_length",256),kwargs.get("num_beams",4),
                        kwargs.get("temperature",0.7),kwargs)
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
                                result[j] = aday
                    except Exception as hata:
                        logger.warning("İkinci üretim yapılamadı, riskli kaynaklar korunuyor: %s", hata)
            except Exception as hata:
                logger.error("Üretim hatası: %s", hata)
                for j in indisler:
                    result[j] = _Uretim(metinler[j],"","üretim hatası")
        return result if _detay else [x.metin for x in result]

    def simplify_sentencewise(self, texts: List[str], batch_size: int = 8, *, _detay=False, **kwargs: Any):
        """Fıkra ve bent ön eklerini sakla. Her bağımsız cümle için tek sonuç zorunlu."""
        parcalar = []
        for i, text in enumerate(texts):
            if not text or not text.strip():
                continue
            for c in _hukumler(text):
                m = _ETIKET.match(c)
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
            sonuc[i].append(_Uretim(metin,onek+aday.ham,neden,aday.yeniden))
        tumu = [_Uretim(" ".join(x.metin for x in satir), " ".join(x.ham for x in satir),
                       " | ".join(x.neden for x in satir if x.neden), any(x.yeniden for x in satir))
                for satir in sonuc]
        return tumu if _detay else [x.metin for x in tumu]

    def simplify_with_dictionary(
        self,
        text: str,
        dictionary_helper: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Sözlük tabanlı terim değişimi ile derin öğrenme modeli çıkarımını birleştiren yaklaşım.
        Önce sözlükteki terimler sade karşılıklarıyla değiştirilir, ardından elde edilen
        ara metin model tarafından işlenir.
        
        Args:
            text (str): Sadeleştirilecek orijinal hukuki metin.
            dictionary_helper (Optional[Any]): Terim arama ve değiştirme yapacak sözlük nesnesi.
            **kwargs (Any): simplify metoduna iletilecek üretim parametreleri.
            
        Returns:
            Dict[str, Any]: 'simplified_text', 'found_terms', 'intermediate_text' ve 'original_text' içeren sözlük.
        """
        if not text or not text.strip():
            return {
                "simplified_text": "",
                "found_terms": [],
                "intermediate_text": "",
                "original_text": text,
            }

        helper = dictionary_helper
        if helper is None and LegalDictionaryHelper is not None:
            try:
                helper = LegalDictionaryHelper()
            except Exception as init_err:
                logger.warning("Sözlük yardımcısı başlatılamadı: %s", init_err)
                helper = None

        found_terms: List[Dict[str, Any]] = []
        intermediate_text: str = text.strip()

        # 1. Aşama: Sözlük üzerinden terimleri tespit et ve değiştir
        if helper is not None:
            if hasattr(helper, "replace_terms"):
                replace_result = helper.replace_terms(intermediate_text)
                if isinstance(replace_result, tuple) and len(replace_result) == 2:
                    intermediate_text, found_terms = replace_result
                elif isinstance(replace_result, dict):
                    intermediate_text = replace_result.get("text", intermediate_text)
                    found_terms = replace_result.get("terms", [])
                else:
                    intermediate_text = str(replace_result)
                    if hasattr(helper, "find_terms"):
                        found_terms = helper.find_terms(text)
            elif hasattr(helper, "find_terms"):
                found_terms = helper.find_terms(text)
                for item in found_terms:
                    term = item.get("term", "")
                    replacement = item.get("replacement", item.get("meaning", ""))
                    if term and replacement:
                        pattern = re.compile(re.escape(term), re.IGNORECASE)
                        intermediate_text = pattern.sub(replacement, intermediate_text)

        # 2. Aşama: Model çıkarımı
        # Model ham hukuki metinle eğitildi; sözlükle değiştirilmiş metni vermek eğitim/çıkarım
        # uyumsuzluğu yaratır. Model yüklüyse orijinal metin verilir, sözlük çıktısı yalnızca
        # model yokken sonuç olarak kullanılır.
        model_input = text.strip() if self.is_loaded else intermediate_text
        simplified_text = self.simplify(model_input, **kwargs)

        return {
            "simplified_text": simplified_text,
            "found_terms": found_terms,
            "intermediate_text": intermediate_text,
            "original_text": text,
        }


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
        model_name_or_path: Optional[str] = "google/mt5-small",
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

        if dictionary_helper is not None:
            self.dictionary_helper: Any = dictionary_helper
        elif LegalDictionaryHelper is not None:
            try:
                self.dictionary_helper = LegalDictionaryHelper()
            except Exception as init_err:
                logger.warning("Hibrit sadeleştirici için sözlük başlatılamadı: %s", init_err)
                self.dictionary_helper = _DefaultDictionaryHelper()
        else:
            self.dictionary_helper = _DefaultDictionaryHelper()

    def simplify(self, text: str, **kwargs: Any) -> Dict[str, Any]:
        """
        Uzun veya karmaşık hukuki metni cümle bazında analiz eder, terimleri günceller,
        model ile sadeleştirir ve okunabilirlik analizini sunar.
        
        Args:
            text (str): Sadeleştirilecek metin.
            **kwargs (Any): Model üretim parametreleri.
            
        Returns:
            Dict[str, Any]:
                - 'simplified_text': Birleştirilmiş nihai sade metin (str)
                - 'found_terms': Metin boyunca bulunan benzersiz hukuki terimler (List[dict])
                - 'original_sentences': Bölünen orijinal cümleler listesi (List[str])
                - 'simplified_sentences': Sadeleştirilmiş cümleler listesi (List[str])
                - 'readability_before': İşlem öncesi Ateşman okunabilirlik skoru (float)
                - 'readability_after': İşlem sonrası Ateşman okunabilirlik skoru (float)
                - 'sentence_details': Cümle başına {original, model_output, output, status, reason, dropped, warnings};
                  status: 'sade' | 'ayni' | 'korundu' (anlam denetimi çıktıyı reddetti) | 'sozluk';
                  warnings: sunulan çıktıda kip, kapsam, terim ve taraf bazında olası kayıplar;
                  dropped: çıktıda karşılığı olmadan silinen 3+ sözcüklük ifadeler (uyarı)
        """
        if not text or not text.strip():
            return {
                "simplified_text": "",
                "found_terms": [],
                "original_sentences": [],
                "simplified_sentences": [],
                "sentence_details": [],
                "readability_before": 0.0,
                "readability_after": 0.0,
            }

        clean_text = text.strip()

        # 1. Başlangıç okunabilirlik skoru
        try:
            raw_before = atesman_readability(clean_text) if atesman_readability else 0.0
            readability_before = float(raw_before.get("score", 0.0)) if isinstance(raw_before, dict) else float(raw_before)
        except Exception as read_err:
            logger.warning("Başlangıç okunabilirlik skoru hesaplanırken hata: %s", read_err)
            readability_before = 0.0

        # 2. Cümle bölme (Preprocessor modülü)
        try:
            sentences = _hukumler(clean_text)
        except Exception as split_err:
            logger.warning("Cümle bölme modülü hata verdi, yedek bölücü kullanılıyor: %s", split_err)
            sentences = _default_split_sentences(clean_text)

        if not sentences:
            sentences = [clean_text]

        # 3. Terimleri tespit et; cümleleri model ile TOPLU (batch) sadeleştir.
        #    Eskiden her cümle için generate() ayrı çağrılıyordu; toplu üretim CPU/GPU'da
        #    belirgin şekilde daha hızlıdır.
        original_sentences: List[str] = [s.strip() for s in sentences if s and s.strip()]
        all_found_terms: List[Dict[str, Any]] = []
        seen_terms: set = set()
        helper = self.dictionary_helper

        for s_clean in original_sentences:
            terms = helper.find_terms(s_clean) if helper is not None and hasattr(helper, "find_terms") else []
            for term_data in terms:
                term_name = term_data.get("term") if isinstance(term_data, dict) else str(term_data)
                if term_name and term_name.lower() not in seen_terms:
                    seen_terms.add(term_name.lower())
                    all_found_terms.append(term_data)

        alternatif = kwargs.pop("alternatif", True)
        son_koruma = kwargs.pop("son_koruma", True)
        details: List[Dict[str, Any]] = []
        if self.simplifier.is_loaded:
            gen_kwargs = {k: v for k, v in kwargs.items() if k != "batch_size"}
            if isinstance(self.simplifier, LegalTextSimplifier):
                gen_kwargs["_detay"] = True
            model_outputs = self.simplifier.simplify_sentencewise(
                original_sentences, batch_size=kwargs.get("batch_size", 8), **gen_kwargs
            )
            eksik = len(model_outputs) != len(original_sentences)
            if eksik:
                model_outputs = [""] * len(original_sentences)
            simplified_sentences = []
            for out, src in zip(model_outputs, original_sentences):
                kayit = out if isinstance(out,_Uretim) else _Uretim(out or "",out or "")
                out = kayit.metin
                neden = kayit.neden or (anlam_denetimi(src, out) if out.strip() else "boş model çıktısı")
                if eksik:
                    neden = "modelin çıktı sayısı kaynak cümle sayısıyla uyuşmuyor"
                if neden:
                    # Anlamı değişmiş olabilecek çıktı kullanılmaz; kaynak cümle aynen bırakılır.
                    durum, son = "korundu", src
                else:
                    durum, son = ("ayni" if out.strip() == src.strip() else "sade"), out
                simplified_sentences.append(son)
                details.append({"original": src, "model_output": kayit.ham, "output": son, "status": durum, "reason": neden,
                                "yeniden_uretildi": kayit.yeniden,
                                "warnings": anlam_uyarilari(src, son) if durum == "sade" else {},
                                "dropped": dusen_ifadeler(src, son) if durum == "sade" else []})
        else:
            # Model yoksa: sözlük açıklama modu (terim korunur, sade karşılığı [..] içinde eklenir)
            simplified_sentences = []
            for s_clean in original_sentences:
                if helper is not None and hasattr(helper, "replace_terms"):
                    res = helper.replace_terms(s_clean)
                    simplified_sentences.append(res[0] if isinstance(res, tuple) else str(res))
                else:
                    simplified_sentences.append(s_clean)
            details = [
                {"original": a, "model_output": "", "output": b, "status": "sozluk", "reason": "", "dropped": [],
                 "warnings": {}}
                for a, b in zip(original_sentences, simplified_sentences)
            ]

        if son_koruma and self.simplifier.is_loaded and __package__:
            from .son_koruma import denetle
            details = denetle(details)
            # Bölücü kesme işaretlerini normalleştirebilir. Tek birim geri
            # alındığında kullanıcının özgün yazımını da geri getir.
            if len(details) == 1 and details[0].get("son_koruma"):
                details[0].update(original=clean_text, output=clean_text)
                original_sentences = [clean_text]
            simplified_sentences = [d["output"] for d in details]
        if alternatif and self.simplifier.is_loaded and __package__:
            from .alternatif import uygula
            details = uygula(clean_text, details)
            simplified_sentences = [d["output"] for d in details]

        # Cümleleri birleştir
        simplified_full_text = " ".join(simplified_sentences).strip()

        # 4. Bitiş okunabilirlik skoru
        try:
            if atesman_readability and simplified_full_text:
                raw_after = atesman_readability(simplified_full_text)
                readability_after = float(raw_after.get("score", 0.0)) if isinstance(raw_after, dict) else float(raw_after)
            else:
                readability_after = 0.0
        except Exception as read_err:
            logger.warning("Bitiş okunabilirlik skoru hesaplanırken hata: %s", read_err)
            readability_after = 0.0

        return {
            "simplified_text": simplified_full_text,
            "found_terms": all_found_terms,
            "original_sentences": original_sentences,
            "simplified_sentences": simplified_sentences,
            "sentence_details": details,
            "readability_before": round(readability_before, 2),
            "readability_after": round(readability_after, 2),
        }


# ---------------------------------------------------------------------------
# Yardımcı Fonksiyon: load_model
# ---------------------------------------------------------------------------


def load_model(
    model_path: str = "google/mt5-small",
    device: Optional[str] = None,
) -> LegalTextSimplifier:
    """
    Hukuki metin sadeleştirme modelini hızlıca yüklemek için kolaylık sağlayan fonksiyon.
    
    Args:
        model_path (str): HuggingFace model adı ya da yerel model dizini.
        device (Optional[str]): Çalıştırılacak donanım birimi ('cuda', 'cpu' vb.).
        
    Returns:
        LegalTextSimplifier: Yüklenmiş model nesnesi.
    """
    return LegalTextSimplifier(model_name_or_path=model_path, device=device)
