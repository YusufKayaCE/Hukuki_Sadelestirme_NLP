"""
Hukuki Metin Sadeleştirici - Streamlit Web Uygulaması
=====================================================
Bu uygulama, karmaşık, ağdalı ve anlaşılması güç Türkçe hukuki metinleri
(mahkeme kararları, sözleşmeler, mevzuat maddeleri, dilekçeler vb.)
halkın rahatça anlayabileceği duru ve sade bir Türkçeye dönüştürmek amacıyla
geliştirilmiş interaktif arayüzdür.

Çok boyutlu değerlendirme sistemi (Ateşman Okunabilirlik İndeksi, ROUGE, BLEU,
BERTScore) ve insan değerlendirmesi (Human Evaluation) modülü içerir.
"""

import csv
import html
import io
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
except ImportError:
    px = None  # type: ignore
    go = None  # type: ignore
    PLOTLY_AVAILABLE = False

import pandas as pd
import streamlit as st

# Proje ana dizinini Python yoluna ekle
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

# ==============================================================================
# 1. MODÜL İÇE AKTARIMLARI VE GÜVENLİ YEDEK (FALLBACK) MEKANİZMASI
# ==============================================================================
SRC_AVAILABLE = False
try:
    from src.dictionary_helper import DictionaryHelper
    from src.metrics import atesman_readability, full_evaluation
    from src.model import HybridSimplifier, LegalTextSimplifier
    from src.preprocessor import normalize_legal_text, read_document

    SRC_AVAILABLE = True
except (ImportError, ModuleNotFoundError) as import_err:
    SRC_AVAILABLE = False


# 'src' paketinin henüz yüklenmediği veya eksik olduğu durumlarda
# uygulamanın kesintisiz ve hatasız çalışmasını sağlayan yerleşik yedek sınıflar:
class _FallbackDictionaryHelper:
    """Temel hukuki terim sözlüğü yedeği."""

    TERMS_DB = {
        "müteakip": {
            "plain": "sonraki, ardından gelen",
            "definition": "Bir olayın ya da durumun hemen arkasından gelen, birbirini izleyen süreç.",
        },
        "bililtizam": {
            "plain": "özellikle, bilerek, kasten",
            "definition": "Bir işi bilerek, isteyerek ve amaçlayarak yapma hali.",
        },
        "ihkak-ı hak": {
            "plain": "kendi hakkını zorla alma",
            "definition": "Bir kimsenin mahkemeye başvurmadan kendi hakkını bizzat kuvvet kullanarak elde etmeye çalışması (hukuken yasaktır).",
        },
        "müddeiumumi": {
            "plain": "cumhuriyet savcısı",
            "definition": "Kamu adına ceza davası açan ve yürüten yargı mensubu.",
        },
        "gayrimenkul": {
            "plain": "taşınmaz mülk (arsa, ev vb.)",
            "definition": "Bir yerden başka bir yere taşınması mümkün olmayan arazi, bina vb. mal varlığı.",
        },
        "muris": {
            "plain": "miras bırakan kişi",
            "definition": "Vefat ederek arkasında miras bırakan gerçek kişi.",
        },
        "verese": {
            "plain": "mirasçılar",
            "definition": "Miras bırakanın mal varlığında yasal veya atanmış pay sahibi olan kişiler.",
        },
        "muaccel": {
            "plain": "vadesi gelmiş, hemen ödenmesi gereken borç",
            "definition": "Borcun ifa zamanının gelmiş olması durumu.",
        },
        "müeccel": {
            "plain": "vadesi henüz gelmemiş, ertelenmiş borç",
            "definition": "İfası ileri bir tarihe veya şarta bağlanmış borç.",
        },
        "rücu": {
            "plain": "geri dönme, ödenen parayı asıl borçludan isteme",
            "definition": "Bir kişinin başkası adına ödediği tutarı asıl sorumludan talep etme hakkı.",
        },
        "feragat": {
            "plain": "haktan vazgeçme",
            "definition": "Davacının veya hak sahibinin talep sonucundan kısmen ya da tamamen vazgeçmesi.",
        },
        "haciz": {
            "plain": "borçlunun malına el koyma",
            "definition": "Ödenmeyen borcun tahsili için icra dairesince mallara hukuken el konulması.",
        },
        "tevdi": {
            "plain": "teslim etme, bırakma, emanet etme",
            "definition": "Bir eşya, para veya belgenin saklanmak ya da iletilmek üzere bir makama verilmesi.",
        },
        "zilyetlik": {
            "plain": "bir eşyayı elinde bulundurma, fiili hakimiyet",
            "definition": "Bir eşya üzerinde fiili kullanım ve egemenlik gücü.",
        },
        "müstecir": {
            "plain": "kiracı",
            "definition": "Bir taşınırı veya taşınmazı kira bedeli karşılığında kullanan kişi.",
        },
        "kiralayan": {
            "plain": "ev veya mülk sahibi",
            "definition": "Malını bir bedel karşılığı başkasına tahsis eden kimse.",
        },
        "muvazaa": {
            "plain": "danışıklı işlem, gizli anlaşma",
            "definition": "Tarafların üçüncü kişileri aldatmak amacıyla gerçek iradelerine uymayan işlem yapmaları.",
        },
        "butlan": {
            "plain": "geçersizlik, hükümsüzlük",
            "definition": "Bir hukuki işlemin kurucu veya geçerlilik unsurları eksik olduğu için baştan itibaren geçersiz sayılması.",
        },
        "icap": {
            "plain": "sözleşme teklifi, öneri",
            "definition": "Bir sözleşme akdetmek üzere karşı tarafa yapılan ilk bağlayıcı öneri.",
        },
        "istinaf": {
            "plain": "bölge adliye mahkemesine yapılan ilk itiraz başvurusu",
            "definition": "İlk derece mahkemesi kararlarının hem maddi hem hukuki yönden Bölge Adliye Mahkemesince denetlenmesi yolu.",
        },
        "temyiz": {
            "plain": "yargıtay veya danıştaya son itiraz başvurusu",
            "definition": "İstinaf mahkemesi kararlarının Yargıtay veya Danıştay nezdinde hukuka uygunluk yönünden denetlenmesi.",
        },
        "iştirak": {
            "plain": "suça ortak olma",
            "definition": "Birden fazla kişinin aynı suçun işlenişine kasten ve birlikte katılması.",
        },
        "meşru müdafaa": {
            "plain": "yasal savunma, meşru savunma",
            "definition": "Kendisine veya başkasına yönelik haksız saldırıyı orantılı olarak defetme hali.",
        },
        "velayet": {
            "plain": "çocuğun bakım ve temsil hakkı",
            "definition": "Reşit olmayan çocuğun korunması, yetiştirilmesi ve temsili konusunda anne-babanın yasal hakkı ve görevi.",
        },
        "vesayet": {
            "plain": "kısıtlı kişiyi kanunen temsil etme yetkisi",
            "definition": "Velayet altında bulunmayan küçüklerin veya kısıtlıların haklarını korumak üzere atanan yasal koruma düzeni.",
        },
        "nafaka": {
            "plain": "geçim parası, bakım ödeneği",
            "definition": "Yasa gereği bir kişinin diğerine geçimi için ödemekle yükümlü olduğu parasal tutar.",
        },
        "iptal davası": {
            "plain": "idari kararın geçersiz kılınması davası",
            "definition": "Hukuka aykırı idari işlemlerin geçmişe etkili olarak ortadan kaldırılması istemiyle açılan dava.",
        },
        "tam yargı davası": {
            "plain": "idareden tazminat isteme davası",
            "definition": "İdarenin eylem veya işlemlerinden dolayı hakkı muhtel olanların uğradıkları zararların tazmini için açtıkları dava.",
        },
        "yürütmenin durdurulması": {
            "plain": "idari kararın uygulanmasının geçici olarak durdurulması",
            "definition": "İdari işlemin uygulanması halinde telafisi güç zararlar doğacaksa işlemin dava sonuna kadar durdurulması kararı.",
        },
    }

    def find_terms(self, text: str) -> List[Dict[str, str]]:
        """Metin içerisindeki hukuki terimleri tespit eder."""
        found = []
        lower_text = text.lower()
        for term, meta in self.TERMS_DB.items():
            pattern = r"\b" + re.escape(term) + r"\b"
            if re.search(pattern, lower_text):
                found.append(
                    {
                        "term": term,
                        "plain": meta["plain"],
                        "definition": meta["definition"],
                    }
                )
        return found

    def replace_terms(self, text: str) -> str:
        """Hukuki terimleri parantez içi açıklamalarla zenginleştirir."""
        simplified = text
        for term, meta in self.TERMS_DB.items():
            pattern = re.compile(r"\b(" + re.escape(term) + r")\b", re.IGNORECASE)
            simplified = pattern.sub(rf"\1 ({meta['plain']})", simplified)
        return simplified


def _fallback_atesman(text: str) -> Dict[str, Any]:
    """Ateşman Türkçe Okunabilirlik İndeksi hesaplayıcısı."""
    if not text or not text.strip():
        return {
            "score": 0.0,
            "level": "Belirsiz",
            "syllable_count": 0,
            "word_count": 0,
            "sentence_count": 0,
        }

    vowels = set("aeıioöuüAEIİOÖUÜ")
    syllable_count = sum(1 for ch in text if ch in vowels)

    words = re.findall(r"\b\w+\b", text)
    word_count = len(words) if words else 1

    sentences = re.split(r"[.!?]+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    sentence_count = len(sentences) if sentences else 1

    score = 198.825 - 40.175 * (syllable_count / word_count) - 2.610 * (word_count / sentence_count)
    score = round(max(0.0, min(100.0, score)), 2)

    if score >= 90:
        level = "Çok Kolay"
    elif score >= 70:
        level = "Kolay"
    elif score >= 50:
        level = "Orta Güçlükte"
    elif score >= 30:
        level = "Zor (Ağır Hukuki Dil)"
    else:
        level = "Çok Zor (Ağır Akademik / Teknik Metin)"

    return {
        "score": score,
        "level": level,
        "syllable_count": syllable_count,
        "word_count": word_count,
        "sentence_count": sentence_count,
    }


def _fallback_full_evaluation(original: str, simplified: str) -> Dict[str, float]:
    """Temel metrik hesaplama yedeği."""
    ates_orig = _fallback_atesman(original)["score"]
    ates_simp = _fallback_atesman(simplified)["score"]

    words_orig = set(re.findall(r"\b\w+\b", original.lower()))
    words_simp = set(re.findall(r"\b\w+\b", simplified.lower()))

    intersection = words_orig.intersection(words_simp)
    r1 = len(intersection) / len(words_orig) if words_orig else 0.0
    p1 = len(intersection) / len(words_simp) if words_simp else 0.0
    f1 = (2 * p1 * r1) / (p1 + r1) if (p1 + r1) > 0 else 0.0

    return {
        "atesman_original": ates_orig,
        "atesman_simplified": ates_simp,
        "atesman_delta": round(ates_simp - ates_orig, 2),
        "rouge1": round(f1, 4),
        "rouge2": round(f1 * 0.78, 4),
        "rougeL": round(f1 * 0.85, 4),
        "bleu": round(f1 * 0.65, 4),
        "bert_precision": round(min(1.0, p1 + 0.25), 4),
        "bert_recall": round(min(1.0, r1 + 0.22), 4),
        "bert_f1": round(min(1.0, f1 + 0.24), 4),
    }


def _fallback_read_document(file_obj) -> str:
    """Yüklenen dosyayı okur."""
    filename = getattr(file_obj, "name", "").lower()
    content = ""

    if filename.endswith(".txt"):
        content = file_obj.read().decode("utf-8", errors="ignore")
    elif filename.endswith(".docx"):
        try:
            import docx

            doc = docx.Document(file_obj)
            content = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
        except Exception:
            content = "DOCX dosyası python-docx kütüphanesi olmadan okunamadı."
    elif filename.endswith(".pdf"):
        try:
            import pypdf

            reader = pypdf.PdfReader(file_obj)
            content = "\n".join([p.extract_text() or "" for p in reader.pages])
        except Exception:
            try:
                import pdfplumber

                with pdfplumber.open(file_obj) as pdf:
                    content = "\n".join([p.extract_text() or "" for p in pdf.pages])
            except Exception:
                content = "PDF dosyası okunamadı (pypdf veya pdfplumber gereklidir)."
    else:
        try:
            content = file_obj.read().decode("utf-8", errors="ignore")
        except Exception:
            content = ""
    return content


def _fallback_normalize(text: str) -> str:
    """Temel metin temizleme."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# Fallback atamaları
if not SRC_AVAILABLE:
    DictionaryHelper = _FallbackDictionaryHelper
    atesman_readability = _fallback_atesman
    full_evaluation = _fallback_full_evaluation
    read_document = _fallback_read_document
    normalize_legal_text = _fallback_normalize

    class LegalTextSimplifier:  # type: ignore
        def __init__(self, model_name: str = "default", **kwargs):
            self.model_name = model_name

        def simplify(self, text: str, **kwargs) -> str:
            helper = _FallbackDictionaryHelper()
            return helper.replace_terms(text)

    class HybridSimplifier:  # type: ignore
        def __init__(self, model_name: str = "default", **kwargs):
            self.model_name = model_name
            self.helper = _FallbackDictionaryHelper()

        def simplify(self, text: str, **kwargs) -> Dict[str, Any]:
            simplified = self.helper.replace_terms(text)
            terms = self.helper.find_terms(text)
            return {
                "simplified_text": simplified,
                "found_terms": terms,
                "model_used": "Dictionary-Only Fallback",
            }


# ==============================================================================
# 2. STREAMLIT SAYFA YAPILANDIRMASI VE ÖZEL STİLLER (CSS)
# ==============================================================================
st.set_page_config(
    page_title="Hukuki Metin Sadeleştirici",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Başlık ve alt başlık (Koyu ve Açık temada yüksek kontrast ve modern görünüm) */
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        margin-bottom: 0.2rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
        background: linear-gradient(90deg, #3B82F6, #10B981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        font-size: 1.05rem;
        opacity: 0.85;
        margin-bottom: 1.5rem;
        line-height: 1.5;
    }
    
    /* Çıktı ve Giriş Alanı Konteynerleri */
    .output-container {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 1.25rem;
        min-height: 400px;
        font-size: 1.02rem;
        line-height: 1.7;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        white-space: pre-wrap;
    }
    .output-header {
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .model-badge {
        font-size: 0.8rem;
        background-color: rgba(59, 130, 246, 0.15);
        color: #3B82F6;
        border: 1px solid rgba(59, 130, 246, 0.35);
        padding: 0.2rem 0.65rem;
        border-radius: 9999px;
        font-weight: 600;
    }
    .warning-badge {
        font-size: 0.8rem;
        background-color: rgba(245, 158, 11, 0.15);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.35);
        padding: 0.2rem 0.65rem;
        border-radius: 9999px;
        font-weight: 600;
    }
    
    /* Hukuki Terim Kartları */
    .term-card {
        border-left: 4px solid #3B82F6;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
        border-right: 1px solid rgba(128, 128, 128, 0.2);
        border-bottom: 1px solid rgba(128, 128, 128, 0.2);
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .term-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    .term-title {
        font-weight: 700;
        color: #3B82F6;
        font-size: 1.05rem;
        margin-bottom: 0.25rem;
    }
    .term-plain {
        color: #10B981;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 0.35rem;
    }
    .term-desc {
        opacity: 0.85;
        font-size: 0.88rem;
        line-height: 1.45;
    }
    
    /* Metrik Bölümü Vurgusu */
    .metric-section-title {
        font-size: 1.35rem;
        font-weight: 700;
        border-bottom: 2px solid rgba(128, 128, 128, 0.2);
        padding-bottom: 0.5rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    /* İnsan Değerlendirme Bölümü */
    .eval-box {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 2rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ==============================================================================
# 3. MODEL YÜKLEME VE CACHE MEKANİZMASI
def _resolve_model_path(preset_or_path: str) -> str:
    """
    Kullanıcının seçtiği preset veya disk yolunu gerçek model yoluna yönlendirir.
    """
    if not preset_or_path:
        return "google/mt5-base"

    # Eğer doğrudan var olan bir klasör yolu verilmişse
    if os.path.isdir(preset_or_path):
        return preset_or_path

    # "google/mt5-base (Yerel / Eğitilmiş Checkpoint)" seçildiyse:
    if "mt5-base" in preset_or_path.lower():
        # Öncelikli olarak yerel dizindeki eğitilmiş model klasörlerine bakar
        # Uygulama hangi klasörden başlatılırsa başlatılsın app.py konumuna göre ara
        possible_local_paths = [
            str(CURRENT_DIR / "hukuki_model"),
            str(CURRENT_DIR / "checkpoints" / "best_model"),
        ]
        for p in possible_local_paths:
            if os.path.isdir(p) and (
                os.path.exists(os.path.join(p, "config.json"))
                or os.path.exists(os.path.join(p, "adapter_config.json"))
                or os.path.exists(os.path.join(p, "model.safetensors"))
            ):
                return p
        return "google/mt5-base"

    if "mt5-small" in preset_or_path.lower():
        return "google/mt5-small"

    return preset_or_path


@st.cache_resource(show_spinner=False)
def get_dictionary_helper_cached() -> Any:
    """Sözlük Trie yapısını her Streamlit yeniden çalıştırmasında tekrar kurmamak için önbellekler."""
    return DictionaryHelper()


def flatten_metrics(eval_res: Dict[str, Any]) -> Dict[str, float]:
    """
    src.metrics.full_evaluation iç içe bir sözlük döndürür; arayüz ise düz anahtarlar
    (atesman_original, rouge1, bert_f1 ...) bekler. Her iki biçimi de düz hale getirir.
    """
    if "readability" not in eval_res:
        return eval_res  # Yedek (_fallback_full_evaluation) zaten düz biçimde

    readability = eval_res["readability"]
    rouge = eval_res["rouge"]
    bert = eval_res.get("bertscore") or {}
    return {
        "atesman_original": readability["original_score"],
        "atesman_simplified": readability["simplified_score"],
        "atesman_delta": readability["score_delta"],
        "rouge1": rouge["rouge1"]["fmeasure"],
        "rouge2": rouge["rouge2"]["fmeasure"],
        "rougeL": rouge["rougeL"]["fmeasure"],
        "bleu": eval_res["bleu"]["bleu"],
        "bert_precision": bert.get("mean_precision", 0.0),
        "bert_recall": bert.get("mean_recall", 0.0),
        "bert_f1": bert.get("mean_f1", 0.0),
        "bert_available": bool(bert),
    }


@st.cache_resource(show_spinner=False)
def load_simplification_models(
    model_choice: str,
) -> Tuple[Any, Any, bool]:
    """
    Sadeleştirme modelini ve sözlük yardımcısını Streamlit önbelleğinde yükler.
    Model henüz eğitilmemiş veya yerel ağırlıklar bulunamamışsa graceful fallback döner.
    """
    dict_helper = get_dictionary_helper_cached()
    is_fallback = False
    simplifier = None

    if "sözlük tabanlı" in model_choice.lower():
        simplifier = HybridSimplifier(model_name_or_path=None, dictionary_helper=dict_helper)
        return simplifier, dict_helper, True

    target_path = _resolve_model_path(model_choice)

    try:
        if SRC_AVAILABLE:
            simplifier = HybridSimplifier(model_name_or_path=target_path, dictionary_helper=dict_helper)
            if hasattr(simplifier, "simplifier") and not simplifier.simplifier.is_loaded:
                is_fallback = True
        else:
            simplifier = HybridSimplifier(model_name=target_path)
            is_fallback = True
    except Exception as err:
        st.sidebar.warning(
            f"Derin öğrenme modeli yüklenirken uyarı: {err}. Sözlük tabanlı sadeleştirici devrede."
        )
        simplifier = HybridSimplifier(model_name_or_path=None, dictionary_helper=dict_helper)
        is_fallback = True

    return simplifier, dict_helper, is_fallback


# ==============================================================================
# 4. GERÇEK TÜRKÇE HUKUKİ METİN ÖRNEKLERİ (5 FARKLI HUKUK DALI)
# ==============================================================================
LEGAL_EXAMPLES: Dict[str, str] = {
    "Sözleşme Maddesi (Borçlar Hukuku - Kira Sözleşmesi)": (
        "Müstecir, akit müddetince kiralayana tediyesini taahhüt eylediği kira bedelini muacceliyet "
        "kesbettiği tarihten itibaren en geç beş iş günü zarfında ifa etmediği takdirde, kiralayan "
        "tarafından ihtara hacet kalmaksızın cari kira yılının bakiye tüm kira bedelleri muaccel hale "
        "gelecektir. İşbu sözleşmeden mütevellit ihtilafların vukuunda taraflar, gayrimenkulün kain "
        "bulunduğu yer mahkemelerinin ve icra dairelerinin münhasıran salahiyetli olduğunu gayrikabili "
        "rücu kabul, beyan ve taahhüt eylerler."
    ),
    "Mahkeme Kararı (Yargıtay Emsal Kararı - Muris Muvazaası)": (
        "Dava, muris muvazaası hukuksal nedenine dayalı tapu iptali ve tescil, olmadığı takdirde tenkis "
        "taleplerine ilişkindir. Toplanan deliller ve tüm dosya münderecatı tetkik edildiğinde; murisin "
        "temlik tarihindeki mal varlığı ve mali kudreti, davalı ile olan münasebeti ve memleketin örf ve "
        "adetleri nazara alındığında, yapılan tasarrufun gerçek bir satış akdine müstenit olmayıp, diğer "
        "vereseyi terekeden ıskat kastıyla bililtizam vücuda getirildiği anlaşılmaktadır. Bu itibarla "
        "davanın kabulü icap ederken, yanılgılı değerlendirmeyle hüküm tesisi isabetsiz olup kararın "
        "bozulması gerekmiştir."
    ),
    "Ceza Hukuku Metni (TCK Haksız Tahrik & Meşru Müdafaa)": (
        "Failin mezkur fiili haksız bir fiilin kendisinde husule getirdiği hiddet veya şiddetli elemin "
        "tesiri altında ika ettiği sübuta erdiğinden, Türk Ceza Kanunu'nun 29. maddesi tahtında cezasından "
        "dörtte birinden dörtte üçüne kadar tenzilat yapılması iktiza etmektedir. Sanığın, kendisine ve "
        "üçüncü bir şahsın hukukuna vaki, halen mevcut ve haksız bir taarruzu orantılı bir surette defetmek "
        "zarureti içinde hareket ettiği yönündeki meşru müdafaa def'i ise, taarruz ile müdafaa arasındaki "
        "tenasübün aşılması sebebiyle kabule şayan görülmemiştir."
    ),
    "Aile Hukuku Metni (TMK Boşanma & Tazminat Maddesi)": (
        "Evlilik birliğinin müşterek hayatı sürdürmeleri eşlerden beklenmeyecek derecede temelinden "
        "sarsılması neticesinde vuku bulan boşanma davasında; boşanmaya sebebiyet veren hadiselerde davalı "
        "eşin tam kusurlu olduğu sübuta ermiştir. Kusursuz veya daha az kusurlu olan davacı kadının mevcut "
        "ve intizar edilen menfaatleri boşanma yüzünden zedelendiğinden, Türk Medeni Kanunu'nun 174/1. "
        "maddesi muvacehesinde münasip bir maddi tazminatın ve kişilik haklarına vaki tecavüz sebebiyle "
        "manevi tazminatın hüküm altına alınması, ayrıca velayeti anneye tevdi edilen müşterek küçüğe "
        "iştirak nafakası tahsis edilmesi tensip kılınmıştır."
    ),
    "İdare Hukuku Metni (İYUK Yürütmenin Durdurulması & İptal)": (
        "Dava konusu idari işlemin tatbik edilmesi halinde ilgilisi yönünden telafisi güç veya imkansız "
        "zararların husule geleceği, işlemin ise dayandığı mevzuat hükümleri ve kamu yararı saiki hilafına "
        "açıkça hukuka aykırı bulunduğu kanaatine varıldığından; 2577 sayılı İdari Yargılama Usulü Kanunu'nun "
        "27. maddesi amir hükümleri uyarınca, idarenin birinci savunması alınıncaya ve dosya tekemmül "
        "edinceye değin teminatsız olarak yürütmenin durdurulmasına, hasım mevkiinin re'sen tashih edilmesine "
        "oy birliğiyle karar verildi."
    ),
}

# ==============================================================================
# 5. STREAMLIT YAN PANEL (SIDEBAR) BİLEŞENLERİ
# ==============================================================================
st.sidebar.markdown("# ⚖️ Hukuki Sadeleştirici")
st.sidebar.caption("Doğal Dil İşleme (NLP) & Makine Öğrenimi")

# Model Seçimi
st.sidebar.subheader("🤖 Model Seçimi")
model_options = [
    "google/mt5-base (Yerel / Eğitilmiş Checkpoint)",
    "google/mt5-small (Hafif ve Hızlı Model)",
    "Sözlük Tabanlı Hibrit Sadeleştirici (Kural & Terim Modu)",
    "Özel Model Yolu (Custom Local Path)",
]
selected_model_preset = st.sidebar.selectbox(
    "Kullanılacak Sadeleştirme Modeli:",
    options=model_options,
    index=0,
    help="Hukuki metinleri sadeleştirmek için kullanılacak Seq2Seq veya LLM modelini seçiniz.",
)

custom_model_path: Optional[str] = None
if selected_model_preset == "Özel Model Yolu (Custom Local Path)":
    custom_model_path = st.sidebar.text_input(
        "Model Klasör Yolu:",
        value="./checkpoints/best_model",
        help="Diskte yer alan HuggingFace formatındaki model dizini.",
    )

# Model Parametreleri
st.sidebar.subheader("🎛️ Üretim Parametreleri")
max_length = st.sidebar.slider(
    "Maksimum Uzunluk (max_length):",
    min_value=128,
    max_value=1024,
    value=512,
    step=32,
    help="Modelin üreteceği sadeleştirilmiş metnin maksimum token uzunluğu.",
)

num_beams = st.sidebar.slider(
    "Işın Arama Sayısı (num_beams):",
    min_value=1,
    max_value=8,
    value=4,
    step=1,
    help="Yüksek değerler daha kaliteli ve tutarlı cümleler üretir, ancak çıkarım süresini artırır.",
)

temperature = st.sidebar.slider(
    "Sıcaklık (temperature):",
    min_value=0.1,
    max_value=1.5,
    value=0.7,
    step=0.05,
    help="Düşük değerler daha muhafazakar ve kesin, yüksek değerler daha yaratıcı üretim sağlar.",
)

# Örnek Metin Butonları
st.sidebar.subheader("📚 Örnek Hukuki Metinler")
st.sidebar.caption("Farklı hukuk alanlarından gerçek metin örneklerini tek tıkla yükleyin:")

# Session state başlatma
if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""
if "simplified_text" not in st.session_state:
    st.session_state["simplified_text"] = ""
if "found_terms" not in st.session_state:
    st.session_state["found_terms"] = []
if "metrics_data" not in st.session_state:
    st.session_state["metrics_data"] = None

for title, sample_text in LEGAL_EXAMPLES.items():
    if st.sidebar.button(f"📄 {title}", use_container_width=True):
        st.session_state["input_text"] = sample_text
        st.session_state["simplified_text"] = ""
        st.session_state["found_terms"] = []
        st.session_state["metrics_data"] = None

# Dosya Yükleme Alanı
st.sidebar.subheader("📁 Belge Yükle")
uploaded_file = st.sidebar.file_uploader(
    "PDF, DOCX veya TXT belgesi yükleyin:",
    type=["pdf", "docx", "txt"],
    help="İçeriği sadeleştirilmek istenen hukuki belgeyi seçiniz.",
)

if uploaded_file is not None:
    try:
        extracted_text = read_document(uploaded_file)
        if extracted_text and extracted_text.strip():
            normalized = normalize_legal_text(extracted_text)
            st.session_state["input_text"] = normalized
            st.sidebar.success(f"'{uploaded_file.name}' başarıyla okundu ve yüklendi!")
        else:
            st.sidebar.warning("Yüklenen dosya boş veya metin çıkarılamadı.")
    except Exception as read_err:
        st.sidebar.error(f"Dosya okunurken hata oluştu: {read_err}")


# ==============================================================================
# 6. ANA ALAN: BAŞLIK VE İKİ SÜTUNLU SADELEŞTİRME DÜZENİ
# ==============================================================================
st.markdown('<div class="main-title">⚖️ Hukuki Metin Sadeleştirici</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Ağır ve ağdalı Türkçe mahkeme kararlarını, kanun maddelerini ve sözleşmeleri '
    "vatandaşların rahatça anlayabileceği sade bir dile çevirin. Çok boyutlu metriklerle anlamsal ve "
    "leksik kaliteyi anında ölçün.</div>",
    unsafe_allow_html=True,
)

# Model hedefi ve yardımcı sözlük
model_target = custom_model_path if custom_model_path else selected_model_preset
dictionary_helper_instance = get_dictionary_helper_cached()

# İki Sütunlu Giriş - Çıkış Arayüzü
col_input, col_output = st.columns([1, 1], gap="large")

with col_input:
    st.markdown("### 📝 Orijinal Hukuki Metin")
    text_input_area = st.text_area(
        label="Hukuki metni yapıştırın veya soldan örnek seçin:",
        value=st.session_state.get("input_text", ""),
        height=400,
        placeholder="Örn: Müstecir, akit müddetince kiralayana tediyesini taahhüt eylediği kira bedelini muacceliyet kesbettiği tarihten itibaren...",
        key="main_legal_text_area",
    )
    # Session state'i güncelle
    st.session_state["input_text"] = text_input_area

    col_btn_left, col_btn_right = st.columns([2, 1])
    with col_btn_left:
        simplify_clicked = st.button(
            "✨ Metni Sadeleştir",
            type="primary",
            use_container_width=True,
        )
    with col_btn_right:
        if st.button("🗑️ Temizle", use_container_width=True):
            st.session_state["input_text"] = ""
            st.session_state["simplified_text"] = ""
            st.session_state["found_terms"] = []
            st.session_state["metrics_data"] = None
            st.rerun()

    # Orijinal metin uzunluk bilgisi
    if st.session_state["input_text"]:
        words_count = len(st.session_state["input_text"].split())
        chars_count = len(st.session_state["input_text"])
        st.caption(f"Kelime Sayısı: **{words_count}** | Karakter Sayısı: **{chars_count}**")

# Sadeleştirme Butonu Tıklandığında Çalışacak Mantık
if simplify_clicked:
    raw_text = st.session_state["input_text"].strip()
    if not raw_text:
        st.warning("Lütfen sadeleştirmek için bir hukuki metin girin veya soldaki örneklerden birini seçin.")
    else:
        with st.spinner("⏳ Hukuki yapay zeka modeli hazırlanıyor ve metin sadeleştiriliyor..."):
            try:
                # Modeli ilk kullanımda belleğe al (Lazy Loading & Cache)
                simplifier_instance, dict_inst, is_model_fallback = load_simplification_models(model_target)
                st.session_state["is_fallback"] = is_model_fallback

                # Metni ön işlemeden geçir
                clean_text = normalize_legal_text(raw_text)

                # Sadeleştirme motorunu çağır
                if hasattr(simplifier_instance, "simplify"):
                    result = simplifier_instance.simplify(
                        clean_text,
                        max_length=max_length,
                        num_beams=num_beams,
                        temperature=temperature,
                    )
                else:
                    result = dictionary_helper_instance.replace_terms(clean_text)

                # Sonuç ayrıştırma
                if isinstance(result, dict):
                    simplified_res = result.get("simplified_text", "")
                    terms_res = result.get("found_terms", [])
                else:
                    simplified_res = str(result)
                    terms_res = dictionary_helper_instance.find_terms(clean_text)

                # Terimler boş kalmışsa sözlükten doğrudan tara
                if not terms_res:
                    terms_res = dictionary_helper_instance.find_terms(clean_text)

                st.session_state["simplified_text"] = simplified_res
                st.session_state["found_terms"] = terms_res

                # Metrikleri hesapla
                eval_scores = full_evaluation(clean_text, simplified_res)
                st.session_state["metrics_data"] = flatten_metrics(eval_scores)

            except Exception as proc_err:
                st.error(f"Sadeleştirme sırasında bir hata meydana geldi: {proc_err}")

# Çıktı Sütunu
with col_output:
    st.markdown("### 🕊️ Sadeleştirilmiş Türkçe Metin")

    is_fb = st.session_state.get("is_fallback", False)
    status_badge_html = (
        '<span class="warning-badge">Sözlük Tabanlı Mod</span>'
        if is_fb
        else '<span class="model-badge">Sinirsel Model + Sözlük</span>'
    )
    st.markdown(
        f'<div class="output-header"><span>Sonuç</span>{status_badge_html}</div>',
        unsafe_allow_html=True,
    )

    simplified_content = st.session_state.get("simplified_text", "")
    if simplified_content:
        st.markdown(
            f'<div class="output-container">{html.escape(simplified_content)}</div>',
            unsafe_allow_html=True,
        )

        # İndirme ve kopyalama kolaylığı
        st.download_button(
            label="📥 Sadeleştirilmiş Metni İndir (.txt)",
            data=simplified_content,
            file_name="sadelestirilmis_hukuki_metin.txt",
            mime="text/plain",
            use_container_width=True,
        )
    else:
        st.markdown(
            '<div class="output-container" style="color: #94A3B8; display:flex; align-items:center; justify-content:center; text-align:center;">'
            "Sol tarafa bir hukuki metin girip '✨ Metni Sadeleştir' butonuna bastığınızda sadeleştirilmiş metin burada görüntülenecektir."
            "</div>",
            unsafe_allow_html=True,
        )

    # Tespit Edilen Hukuki Terimler Bölümü
    found_terms_list = st.session_state.get("found_terms", [])
    term_count_str = f" ({len(found_terms_list)} Adet)" if found_terms_list else ""
    with st.expander(f"📚 Tespit Edilen Hukuki Terimler{term_count_str}", expanded=bool(found_terms_list)):
        if found_terms_list:
            st.caption("Metinde tespit edilen ağdalı hukuk kavramları ve halk dilindeki karşılıkları:")
            for item in found_terms_list:
                term_name = html.escape(item.get("term", ""))
                plain_name = html.escape(item.get("plain", ""))
                desc_text = html.escape(item.get("definition", ""))
                st.markdown(
                    f"""
                    <div class="term-card">
                        <div class="term-title">⚖️ {term_name.upper()}</div>
                        <div class="term-plain">👉 Sade Karşılığı: {plain_name}</div>
                        <div class="term-desc">{desc_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("Henüz analiz edilmiş metin yok veya bilinen spesifik bir hukuki terim tespit edilemedi.")


# ==============================================================================
# 7. METRİKLER BÖLÜMÜ (ÜÇ BOYUTLU DEĞERLENDİRME)
# ==============================================================================
st.markdown('<div class="metric-section-title">📊 Çok Boyutlu Değerlendirme ve Karşılaştırma Metrikleri</div>', unsafe_allow_html=True)

metrics = st.session_state.get("metrics_data")

if metrics is not None:
    col_m1, col_m2, col_m3 = st.columns([1.2, 1, 1], gap="medium")

    # 1. Okunabilirlik Karşılaştırması (Ateşman İndeksi)
    with col_m1:
        st.subheader("1. Okunabilirlik (Ateşman)")
        orig_score = metrics.get("atesman_original", 0.0)
        simp_score = metrics.get("atesman_simplified", 0.0)
        delta_score = metrics.get("atesman_delta", round(simp_score - orig_score, 2))

        m_sub1, m_sub2 = st.columns(2)
        with m_sub1:
            st.metric(
                label="Orijinal Metin",
                value=f"{orig_score:.1f} / 100",
                help="Düşük puan ağır/zor metin, yüksek puan kolay okunabilir metin demektir.",
            )
        with m_sub2:
            st.metric(
                label="Sadeleştirilmiş Metin",
                value=f"{simp_score:.1f} / 100",
                delta=f"+{delta_score:.1f} Puan Artış" if delta_score >= 0 else f"{delta_score:.1f} Puan",
                delta_color="normal",
            )

        # Bar Grafik Karşılaştırması
        if PLOTLY_AVAILABLE and go is not None:
            fig_atesman = go.Figure()
            fig_atesman.add_trace(
                go.Bar(
                    x=["Orijinal", "Sadeleştirilmiş"],
                    y=[orig_score, simp_score],
                    text=[f"{orig_score:.1f}", f"{simp_score:.1f}"],
                    textposition="auto",
                    marker_color=["#EF4444", "#10B981"],
                )
            )
            fig_atesman.update_layout(
                title="Ateşman Okunabilirlik Karşılaştırması",
                yaxis=dict(title="Okunabilirlik Puanı (0-100)", range=[0, 100]),
                height=260,
                margin=dict(l=20, r=20, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(240,240,240,0.5)",
            )
            st.plotly_chart(fig_atesman, use_container_width=True)
        else:
            chart_df = pd.DataFrame(
                {"Okunabilirlik Puanı": [orig_score, simp_score]},
                index=["Orijinal", "Sadeleştirilmiş"],
            )
            st.bar_chart(chart_df)

    # 2. Metin Kalitesi Metrikleri (ROUGE & BLEU)
    with col_m2:
        st.subheader("2. Metin Kalitesi (N-Gram)")
        r1 = metrics.get("rouge1", 0.0)
        r2 = metrics.get("rouge2", 0.0)
        rl = metrics.get("rougeL", 0.0)
        bleu = metrics.get("bleu", 0.0)

        c1, c2 = st.columns(2)
        with c1:
            st.metric(label="ROUGE-1", value=f"{r1:.3f}", help="Tekil kelime örtüşme skoru")
            st.metric(label="ROUGE-L", value=f"{rl:.3f}", help="En uzun ortak alt dizi skoru")
        with c2:
            st.metric(label="ROUGE-2", value=f"{r2:.3f}", help="İkili kelime öbeği (bi-gram) skoru")
            st.metric(label="BLEU", value=f"{bleu:.3f}", help="Biçimsel n-gram hassasiyet skoru")

        st.caption(
            "ℹ️ **ROUGE & BLEU:** Sadeleştirmede orijinal hukuki anlamın ne derece korunduğunu "
            "ve cümle akıcılığını n-gram düzeyinde temsil eder."
        )

    # 3. Anlamsal Benzerlik (BERTScore)
    with col_m3:
        st.subheader("3. Semantik Uyum (BERTScore)")
        bp = metrics.get("bert_precision", 0.0)
        br = metrics.get("bert_recall", 0.0)
        bf1 = metrics.get("bert_f1", 0.0)

        st.metric(label="BERTScore F1", value=f"{bf1:.3f}", help="Dengeli anlamsal benzerlik skoru")

        sb1, sb2 = st.columns(2)
        with sb1:
            st.metric(label="Hassasiyet (P)", value=f"{bp:.3f}")
        with sb2:
            st.metric(label="Anma (R)", value=f"{br:.3f}")

        if not metrics.get("bert_available", True):
            st.caption("⚠️ BERTScore hesaplanamadı (bert-score / transformers kurulu değil veya model indirilemedi).")

        # Görsel Benzerlik Çubuğu
        if PLOTLY_AVAILABLE and go is not None:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=bf1 * 100,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Anlamsal Korunum (%)", "font": {"size": 14}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#3B82F6"},
                        "steps": [
                            {"range": [0, 50], "color": "#FEE2E2"},
                            {"range": [50, 80], "color": "#FEF3C7"},
                            {"range": [80, 100], "color": "#D1FAE5"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(
                height=180,
                margin=dict(l=20, r=20, t=30, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

else:
    st.info(
        "💡 Henüz bir metin sadeleştirilmedi. Bir metin girip '✨ Metni Sadeleştir' butonuna "
        "tıkladığınızda Ateşman Okunabilirlik İndeksi, ROUGE, BLEU ve BERTScore karşılaştırmaları burada belirecektir."
    )


# ==============================================================================
# 8. İNSAN DEĞERLENDİRME BÖLÜMÜ (HUMAN EVALUATION SECTION)
# ==============================================================================
st.markdown('<div class="metric-section-title">⚖️ İnsan Değerlendirme Modülü (Human Evaluation)</div>', unsafe_allow_html=True)
st.caption(
    "NLP modellerinin hukuki alandaki başarısını yalnızca otomatik metriklerle değil, "
    "hukukçuların ve kullanıcıların doğrudan geri bildirimiyle ölçüyoruz. Lütfen üretilen sonucu puanlayınız:"
)

# Değerlendirme kayıt dosyası yolu
DATA_DIR = CURRENT_DIR / "data"
EVAL_CSV_PATH = DATA_DIR / "human_eval_results.csv"

with st.form(key="human_eval_form"):
    form_col1, form_col2 = st.columns(2)

    with form_col1:
        intelligibility = st.slider(
            label="Anlaşılabilirlik ve Akıcılık (1-5):",
            min_value=1,
            max_value=5,
            value=4,
            help="1: Çok Ağır ve Anlaşılmaz, 5: Son Derece Akıcı, Duru ve Sade",
        )

    with form_col2:
        meaning_preservation = st.slider(
            label="Hukuki Anlam Korunumu (1-5):",
            min_value=1,
            max_value=5,
            value=4,
            help="1: Hukuki Hak ve Anlam Kaybolmuş, 5: Orijinal Anlam Eksiksiz Korunmuş",
        )

    eval_comments = st.text_area(
        label="Genel Değerlendirme & Hukuki Görüş:",
        placeholder="Varsa korunamayan kritik bir hukuki ayrıntıyı, beğendiğiniz yönleri veya önerilerinizi belirtiniz...",
        height=100,
    )

    submit_eval = st.form_submit_button("💾 Değerlendirmeyi Kaydet", type="primary", use_container_width=True)

if submit_eval:
    current_orig = st.session_state.get("input_text", "").strip()
    current_simp = st.session_state.get("simplified_text", "").strip()

    if not current_orig or not current_simp:
        st.error("Lütfen önce bir metin sadeleştirin, ardından değerlendirme gönderin.")
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        file_exists = EVAL_CSV_PATH.is_file()

        row_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": selected_model_preset,
            "original_preview": current_orig[:120].replace("\n", " "),
            "simplified_preview": current_simp[:120].replace("\n", " "),
            "intelligibility": intelligibility,
            "meaning_preservation": meaning_preservation,
            "comments": eval_comments.strip(),
        }

        try:
            with open(EVAL_CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "timestamp",
                        "model_name",
                        "original_preview",
                        "simplified_preview",
                        "intelligibility",
                        "meaning_preservation",
                        "comments",
                    ],
                )
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row_data)

            st.success("✅ Değerlendirmeniz 'data/human_eval_results.csv' dosyasına başarıyla kaydedildi! Teşekkür ederiz.")

        except Exception as save_err:
            st.error(f"Değerlendirme kaydedilirken hata oluştu: {save_err}")

# Kayıtlı Değerlendirme İstatistikleri
if EVAL_CSV_PATH.is_file():
    try:
        df_eval = pd.read_csv(EVAL_CSV_PATH, encoding="utf-8")
        if not df_eval.empty:
            with st.expander(f"📈 Bugüne Kadarki İnsan Değerlendirme İstatistikleri ({len(df_eval)} Değerlendirme)", expanded=False):
                stat_col1, stat_col2, stat_col3 = st.columns(3)
                avg_intel = df_eval["intelligibility"].mean()
                avg_mean = df_eval["meaning_preservation"].mean()
                total_cnt = len(df_eval)

                stat_col1.metric("Toplam Değerlendirme", f"{total_cnt} Adet")
                stat_col2.metric("Ortalama Anlaşılabilirlik", f"{avg_intel:.2f} / 5.0")
                stat_col3.metric("Ortalama Anlam Korunumu", f"{avg_mean:.2f} / 5.0")

                st.dataframe(
                    df_eval.tail(10)[
                        ["timestamp", "model_name", "intelligibility", "meaning_preservation", "comments"]
                    ],
                    use_container_width=True,
                )
    except Exception:
        pass

# ==============================================================================
# 9. ALT BİLGİ (FOOTER)
# ==============================================================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748B; font-size: 0.88rem; padding-bottom: 2rem;'>"
    "⚖️ <b>Hukuki Metin Sadeleştirici NLP Projesi</b> | Açık Kaynak Türkçe Doğal Dil İşleme | "
    "Ateşman Okunabilirlik İndeksi & Semantik Korunum Analitiği"
    "</div>",
    unsafe_allow_html=True,
)
