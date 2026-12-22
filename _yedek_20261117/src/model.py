"""
Hukuki Metin Sadeleştirme - Model Çıkarım (Inference) ve Hibrit Sadeleştirme Modülü.

Bu modül, Türkçe hukuki metinleri sadeleştirmek amacıyla HuggingFace tabanlı
dizi-diziye (seq2seq) modelleri çalıştırır ve kural tabanlı cümle bölücüler ile
terim sözlüklerini birleştiren hibrit bir yaklaşım sunar.
"""

import logging
import re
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


# ---------------------------------------------------------------------------
# Sınıf: LegalTextSimplifier
# ---------------------------------------------------------------------------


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
            logger.warning("torch ve transformers kütüphaneleri bulunamadı. Derin öğrenme modeli devre dışı.")
            return

        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.model = None
        self.is_loaded = False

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
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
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
                self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name_or_path)

            self.model.to(self.device)
            self.model.eval()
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

    def simplify(
        self,
        text: str,
        max_length: int = 512,
        num_beams: int = 4,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> str:
        """
        Tek bir hukuki metni sadeleştirir.
        
        Args:
            text (str): Sadeleştirilecek orijinal hukuki metin.
            max_length (int): Üretilecek maksimum belirteç uzunluğu.
            num_beams (int): Işın araması (beam search) genişliği.
            temperature (float): Üretim çeşitliliği sıcaklık katsayısı.
            **kwargs (Any): transformers model.generate metoduna iletilebilecek ek parametreler.
            
        Returns:
            str: Sadeleştirilmiş metin.
        """
        if not text or not text.strip():
            return ""

        clean_input = text.strip()

        # Model yüklü değilse orijinal metni döndürerek akışı kesintiye uğratmaz
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            logger.warning("Model yüklenemediği için metin orijinal haliyle döndürülüyor: '%s'", clean_input[:50])
            return clean_input

        # Görev ön ekini ekle
        prefixed_input = f"{self.task_prefix}{clean_input}"

        try:
            inputs = self.tokenizer(
                prefixed_input,
                return_tensors="pt",
                max_length=max_length,
                truncation=True,
            ).to(self.device)

            generate_kwargs: Dict[str, Any] = {
                "max_length": max_length,
                "num_beams": num_beams,
                "early_stopping": True if num_beams > 1 else False,
                **kwargs,
            }

            # Işın araması yapılmıyorsa ve sıcaklık verilmişse örnekleme (sampling) uygula
            if num_beams == 1 and temperature > 0.0 and temperature != 1.0:
                generate_kwargs["do_sample"] = True
                generate_kwargs["temperature"] = temperature
                generate_kwargs.setdefault("top_p", 0.95)

            with torch.no_grad():
                generated_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs.get("attention_mask"),
                    **generate_kwargs,
                )

            simplified_text = self.tokenizer.decode(
                generated_ids[0],
                skip_special_tokens=True,
            ).strip()

            return simplified_text if simplified_text else clean_input

        except Exception as gen_err:
            logger.error("Üretim (generation) sırasında hata oluştu: %s", gen_err)
            return clean_input

    def simplify_batch(
        self,
        texts: List[str],
        batch_size: int = 8,
        **kwargs: Any,
    ) -> List[str]:
        """
        Birden çok metni toplu (batch) olarak verimli bir şekilde sadeleştirir.
        
        Args:
            texts (List[str]): Sadeleştirilecek metinler listesi.
            batch_size (int): Her adımda modele gönderilecek metin sayısı.
            **kwargs (Any): simplify metoduna iletilecek ek üretim parametreleri.
            
        Returns:
            List[str]: Sadeleştirilmiş metinler listesi.
        """
        if not texts:
            return []

        if not self.is_loaded or self.model is None or self.tokenizer is None:
            logger.warning("Model yüklü olmadığı için toplu metinler doğrudan orijinal haliyle döndürülüyor.")
            return [t.strip() for t in texts]

        results: List[str] = []
        max_length = kwargs.get("max_length", 512)
        num_beams = kwargs.get("num_beams", 4)
        temperature = kwargs.get("temperature", 0.7)

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            prefixed_batch = [
                f"{self.task_prefix}{t.strip()}" if t and t.strip() else ""
                for t in batch_texts
            ]

            # Boş girdileri filtreleyip indekslerini sakla
            valid_indices = [idx for idx, t in enumerate(prefixed_batch) if t]
            valid_inputs = [prefixed_batch[idx] for idx in valid_indices]

            if not valid_inputs:
                results.extend(["" for _ in batch_texts])
                continue

            try:
                encoded = self.tokenizer(
                    valid_inputs,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)

                gen_args: Dict[str, Any] = {
                    "max_length": max_length,
                    "num_beams": num_beams,
                    "early_stopping": True if num_beams > 1 else False,
                }
                if num_beams == 1 and temperature > 0.0 and temperature != 1.0:
                    gen_args["do_sample"] = True
                    gen_args["temperature"] = temperature
                    gen_args.setdefault("top_p", 0.95)

                for k, v in kwargs.items():
                    if k not in ["max_length", "num_beams", "temperature"]:
                        gen_args[k] = v

                with torch.no_grad():
                    output_tokens = self.model.generate(
                        input_ids=encoded["input_ids"],
                        attention_mask=encoded.get("attention_mask"),
                        **gen_args,
                    )

                decoded_batch = [
                    self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
                    for tokens in output_tokens
                ]

                # Boş girdilerle decoded sonuçları harmanla
                batch_results = ["" for _ in batch_texts]
                for original_pos, decoded_text in zip(valid_indices, decoded_batch):
                    batch_results[original_pos] = decoded_text

                results.extend(batch_results)

            except Exception as batch_err:
                logger.error("Toplu işlem (batch inference) hatası: %s", batch_err)
                results.extend([t.strip() for t in batch_texts])

        return results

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
        """
        if not text or not text.strip():
            return {
                "simplified_text": "",
                "found_terms": [],
                "original_sentences": [],
                "simplified_sentences": [],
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
            sentences = split_sentences(clean_text) if split_sentences else _default_split_sentences(clean_text)
        except Exception as split_err:
            logger.warning("Cümle bölme modülü hata verdi, yedek bölücü kullanılıyor: %s", split_err)
            sentences = _default_split_sentences(clean_text)

        if not sentences:
            sentences = [clean_text]

        original_sentences: List[str] = []
        simplified_sentences: List[str] = []
        all_found_terms: List[Dict[str, Any]] = []
        seen_terms: set = set()

        # 3. Her bir cümleyi sözlük ve model ile sadeleştir
        for sentence in sentences:
            s_clean = sentence.strip()
            if not s_clean:
                continue

            original_sentences.append(s_clean)

            # Sözlük ve model kombinasyonu
            step_result = self.simplifier.simplify_with_dictionary(
                s_clean,
                dictionary_helper=self.dictionary_helper,
                **kwargs,
            )

            simplified_s = step_result.get("simplified_text", s_clean)
            simplified_sentences.append(simplified_s)

            # Tespit edilen terimleri tekilleştirerek listeye ekle
            for term_data in step_result.get("found_terms", []):
                term_name = term_data.get("term") if isinstance(term_data, dict) else str(term_data)
                if term_name and term_name.lower() not in seen_terms:
                    seen_terms.add(term_name.lower())
                    all_found_terms.append(term_data)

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
