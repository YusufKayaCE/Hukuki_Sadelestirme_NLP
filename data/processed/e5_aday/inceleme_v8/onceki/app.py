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
import difflib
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

# Arayüzün yüklediği tek model (spec S21; app.py ile aynı klasörde). Yalnız deney sonucuna göre değiştirilir.
# 2026-12-13: E3, kullanıcı kararıyla kayıtlı sapma olarak (S20'nin eski_yeni temiz SARI >= 50 koşulunda 46,80 ile
# kaldı; diğer üç koşulu geçti). Ayrıntı: .scratch/modern-sadelestirme-deneyi/spec.md S38.
AKTIF_MODEL = "hukuki_model_e3"
MODEL_EGITILMIS = f"Eğitilmiş model ({AKTIF_MODEL})"
MODEL_SOZLUK = "Yalnız sözlük (sözlük tabanlı, model yok)"
MODEL_OZEL = "Özel model klasörü"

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


def _fallback_full_evaluation(original: str, simplified: str, **_: Any) -> Dict[str, Any]:
    """src.metrics yüklenemediğinde yalnızca gerçekten hesaplanabilen değerleri döndürür.

    Not: Eski sürüm ROUGE-2/BLEU/BERTScore değerlerini sabit katsayılarla *uyduruyordu*
    (ör. f1 * 0.78). Bu değerler kaldırıldı; referans olmadan bu metrikler anlamsızdır.
    """
    ates_orig = _fallback_atesman(original)["score"]
    ates_simp = _fallback_atesman(simplified)["score"]
    orig_tokens = re.findall(r"\b\w+\b", original.lower())
    simp_tokens = re.findall(r"\b\w+\b", simplified.lower())
    src_set = set(orig_tokens)
    return {
        "atesman_original": ates_orig,
        "atesman_simplified": ates_simp,
        "atesman_delta": round(ates_simp - ates_orig, 2),
        "compression_ratio": round(len(simp_tokens) / len(orig_tokens), 4) if orig_tokens else 0.0,
        "copy_ratio": round(sum(t in src_set for t in simp_tokens) / len(simp_tokens), 4) if simp_tokens else 0.0,
        "bert_f1": None,
        "bert_available": False,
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
    
    /* Çıktıda sade karşılığı gösterilen eski terim (üzerine gelince açıklama) */
    .eski-terim {
        text-decoration: underline dotted #F59E0B;
        text-decoration-thickness: 2px;
        text-underline-offset: 3px;
        cursor: help;
    }
    /* Cümle karşılaştırması */
    .fark-tablo { width: 100%; border-collapse: collapse; font-size: 0.95rem; line-height: 1.6; }
    .fark-tablo td { vertical-align: top; padding: 0.55rem 0.6rem; border-bottom: 1px solid rgba(128,128,128,0.2); width: 50%; }
    .fark-tablo th { text-align: left; padding: 0.4rem 0.6rem; opacity: 0.75; font-weight: 600; }
    .silinen { background: rgba(239, 68, 68, 0.18); text-decoration: line-through; border-radius: 3px; }
    .eklenen { background: rgba(16, 185, 129, 0.22); border-radius: 3px; }
    .korundu-not { color: #F59E0B; font-size: 0.85rem; font-weight: 600; }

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

    # Eğitilmiş model seçildiyse: klasör taraması yok, yalnız AKTIF_MODEL (spec S21).
    # Klasör yoksa yol yine döner; yükleme başarısız olur ve arayüz sözlük moduna düşüp uyarır (sessizce başka
    # bir modele geçmez).
    if preset_or_path == MODEL_EGITILMIS:
        return str(CURRENT_DIR / AKTIF_MODEL)

    return preset_or_path


def eski_terim_vurgula(metin: str, helper: Any) -> str:
    """Metni HTML'e çevirir; sözlükte sade karşılığı olan (ağır/eski) terimlerin altını çizer, açıklamayı ipucu yapar."""
    if not metin:
        return ""
    bulunan = []
    if hasattr(helper, "find_legal_terms"):
        try:
            bulunan = [m for m in helper.find_legal_terms(metin) if m.get("replace", True)]
        except Exception:
            bulunan = []
    parcalar, konum = [], 0
    for m in sorted(bulunan, key=lambda x: x["start"]):
        if m["start"] < konum:
            continue
        ipucu = f"{m.get('plain', '')}: {m.get('definition', '')}".strip(": ")
        parcalar.append(html.escape(metin[konum:m["start"]]))
        parcalar.append(
            f'<span class="eski-terim" title="{html.escape(ipucu, quote=True)}">'
            f'{html.escape(metin[m["start"]:m["end"]])}</span>'
        )
        konum = m["end"]
    parcalar.append(html.escape(metin[konum:]))
    return "".join(parcalar)


def anlam_uyari_metni(uyarilar: dict) -> str:
    kipler = {
        "izin": "izin ifadesi kaybolmuş olabilir",
        "izin_eklenmesi": "izin ifadesi eklenmiş olabilir",
        "zorunluluk_olumsuzu": "zorunluluğun olumsuzluğu değişmiş olabilir",
    }
    mesajlar = [f"Kip — {kipler.get(k, k)}" for k in uyarilar.get("kip", [])]
    for tur, ad in (("kapsam", "Kapsam"), ("terim", "Hukuki terim")):
        if uyarilar.get(tur):
            ifadeler = ", ".join(f"“{i}”" for i in uyarilar[tur])
            mesajlar.append(f"{ad} — {ifadeler} karşılığını kontrol edin")
    if uyarilar.get("taraf"):
        adlar = ", ".join(uyarilar["taraf"])
        mesajlar.append(f"Taraf — {adlar} için kimin ne yaptığını kontrol edin")
    if uyarilar.get("inceleme"):
        mesajlar.append("Kaynakla karşılaştırın — " + ", ".join(uyarilar["inceleme"]))
    return " · ".join(mesajlar)


def sozcuk_farki_html(kaynak: str, cikti: str) -> Tuple[str, str]:
    """İki cümlenin sözcük düzeyinde farkı: kaynakta silinenler kırmızı, çıktıda eklenenler yeşil."""
    a, b = kaynak.split(), cikti.split()
    # Eşleştirme noktalama ve büyük/küçük harften bağımsız ("veren," = "veren"); gösterim özgün sözcüklerle.
    anahtar = lambda xs: [x.strip(".,;:!?()\"'“”").lower() for x in xs]  # noqa: E731
    sol, sag = [], []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=anahtar(a), b=anahtar(b), autojunk=False).get_opcodes():
        ka, cb = html.escape(" ".join(a[i1:i2])), html.escape(" ".join(b[j1:j2]))
        if op == "equal":
            sol.append(ka)
            sag.append(cb)
        else:
            if ka:
                sol.append(f'<span class="silinen">{ka}</span>')
            if cb:
                sag.append(f'<span class="eklenen">{cb}</span>')
    return " ".join(sol), " ".join(sag)


@st.cache_resource(show_spinner=False)
def get_dictionary_helper_cached() -> Any:
    """Sözlük Trie yapısını her Streamlit yeniden çalıştırmasında tekrar kurmamak için önbellekler."""
    return DictionaryHelper()


def flatten_metrics(eval_res: Dict[str, Any]) -> Dict[str, Any]:
    """src.metrics.full_evaluation çıktısını arayüzün kullandığı düz sözlüğe çevirir."""
    if "readability" not in eval_res:
        return eval_res  # Yedek (_fallback_full_evaluation) zaten düz biçimde

    readability = eval_res["readability"]
    bert = eval_res.get("bertscore") or {}
    length = eval_res.get("length_stats", {})
    return {
        "atesman_original": readability["original_score"],
        "atesman_simplified": readability["simplified_score"],
        "atesman_delta": readability["score_delta"],
        "compression_ratio": length.get("compression_ratio", 0.0),
        "copy_ratio": length.get("copy_ratio", 0.0),
        "bert_f1": bert.get("mean_f1") if bert else None,
        "bert_available": bool(bert),
        "bert_error": eval_res.get("bertscore_error"),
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
    # Model modern kanun dili (TBK, TMK, TCK, CMK, HMK, İş K. ...) cümleleriyle eğitildi; örnekler bu türden.
    "Haksız fiil (TBK m.49)": (
        "(1) Kusurlu ve hukuka aykırı bir fiille başkasına zarar veren, bu zararı gidermekle yükümlüdür. "
        "(2) Zarar verici fiili yasaklayan bir hukuk kuralı bulunmasa bile, ahlaka aykırı bir fiille başkasına "
        "kasten zarar veren de, bu zararı gidermekle yükümlüdür."
    ),
    "Kira bedelini ödememe (TBK m.315)": (
        "(1) Kiracı, kiralananın tesliminden sonra muaccel olan kira bedelini veya yan gideri ödeme borcunu ifa "
        "etmezse kiraya veren, kiracıya yazılı olarak bir süre verip, bu süre içinde de ifa etmemesi durumunda "
        "sözleşmeyi feshedeceğini bildirebilir. (2) Bu süre en az on gün, konut ve çatılı işyeri kiralarında ise "
        "en az otuz gündür."
    ),
    "Boşanma sebebi (TMK m.166)": (
        "Evlilik birliği, ortak hayatı sürdürmeleri kendilerinden beklenmeyecek derecede temelinden sarsılmış "
        "olursa, eşlerden her biri boşanma davası açabilir."
    ),
    "Meşru savunma (TCK m.25)": (
        "Gerek kendisine ve gerek başkasına ait bir hakka yönelik olan, gerçekleşen, gerçekleşmesi veya tekrarı "
        "muhakkak olan haksız bir saldırıyı o anki hal ve koşullara göre saldırı ile orantılı biçimde defetmek "
        "zorunluluğu ile işlenen fiillerden dolayı faile ceza verilmez."
    ),
    "Eski dil: kira sözleşmesi (model burada zayıf)": (
        "Müstecir, akit müddetince kiralayana tediyesini taahhüt eylediği kira bedelini muacceliyet "
        "kesbettiği tarihten itibaren en geç beş iş günü zarfında ifa etmediği takdirde, kiralayan "
        "tarafından ihtara hacet kalmaksızın cari kira yılının bakiye tüm kira bedelleri muaccel hale "
        "gelecektir."
    ),
}

# ==============================================================================
# 5. STREAMLIT YAN PANEL (SIDEBAR) BİLEŞENLERİ
# ==============================================================================
st.sidebar.markdown("# ⚖️ Hukuki Sadeleştirici")
st.sidebar.caption("Doğal Dil İşleme (NLP) & Makine Öğrenimi")

# Model Seçimi
st.sidebar.subheader("🤖 Model Seçimi")
model_options = [MODEL_EGITILMIS, MODEL_SOZLUK, MODEL_OZEL]
selected_model_preset = st.sidebar.selectbox(
    "Kullanılacak sadeleştirme modeli:",
    options=model_options,
    index=0,
    help="Eğitilmiş model cümleleri yeniden yazar. Sözlük modu yalnız eski terimlerin yanına sade karşılığını ekler.",
)

custom_model_path: Optional[str] = None
if selected_model_preset == MODEL_OZEL:
    custom_model_path = st.sidebar.text_input(
        "Model klasörü:",
        value=str(CURRENT_DIR / AKTIF_MODEL),
        help="Diskte HuggingFace biçiminde kayıtlı bir seq2seq model klasörü.",
    )

# Üretim ayarları sabit: modelin test edildiği ayarlar (ışın 4, modelin generation_config'i; spec S6).
# Sıcaklık ışın aramasında etkisizdi, uzunluk sınırı zaten girdiye göre ayarlanıyor; bu yüzden kaydırıcılar kaldırıldı.
max_length, num_beams, temperature = 256, 4, 1.0

compute_bert = st.sidebar.checkbox(
    "Anlam korunumunu ölç (BERTScore, yavaş)",
    value=False,
    help="Kaynak ile çıktı arasındaki anlamsal benzerliği ikinci bir BERT modeliyle hesaplar. "
    "CPU'da her istekte birkaç saniye ekler.",
)

# Örnek Metin Butonları
st.sidebar.subheader("📚 Örnek Hukuki Metinler")
st.sidebar.caption("Farklı hukuk alanlarından gerçek metin örneklerini tek tıkla yükleyin:")

# Session state başlatma
# Metin kutusunun içeriği yalnız kendi anahtarında tutulur ("main_legal_text_area"). Eskiden ayrı bir
# "input_text" değeri tutuluyordu; Streamlit anahtarlı bir kutuda value= parametresini yok saydığı için
# örnek düğmeleri ve Temizle kutuyu güncellemiyordu.
TEXT_KEY = "main_legal_text_area"
if TEXT_KEY not in st.session_state:
    st.session_state[TEXT_KEY] = ""
if "simplified_text" not in st.session_state:
    st.session_state["simplified_text"] = ""
if "found_terms" not in st.session_state:
    st.session_state["found_terms"] = []
if "metrics_data" not in st.session_state:
    st.session_state["metrics_data"] = None
if "sentence_details" not in st.session_state:
    st.session_state["sentence_details"] = []


def _metni_ayarla(metin: str) -> None:
    """Metin kutusunu doldurur ve önceki sonucu siler (düğme geri çağrısı: kutu çizilmeden önce çalışır)."""
    st.session_state[TEXT_KEY] = metin
    st.session_state["simplified_text"] = ""
    st.session_state["found_terms"] = []
    st.session_state["metrics_data"] = None
    st.session_state["sentence_details"] = []


for title, sample_text in LEGAL_EXAMPLES.items():
    st.sidebar.button(f"📄 {title}", width="stretch", on_click=_metni_ayarla, args=(sample_text,))

# Dosya Yükleme Alanı
st.sidebar.subheader("📁 Belge Yükle")
uploaded_file = st.sidebar.file_uploader(
    "PDF, DOCX veya TXT belgesi yükleyin:",
    type=["pdf", "docx", "txt"],
    help="İçeriği sadeleştirilmek istenen hukuki belgeyi seçiniz.",
)

# Dosya yalnız ilk yüklendiğinde okunur; yoksa her yeniden çalıştırmada kullanıcının düzenlemesinin üzerine yazılırdı.
if uploaded_file is not None and st.session_state.get("yuklenen_dosya") != uploaded_file.file_id:
    st.session_state["yuklenen_dosya"] = uploaded_file.file_id
    try:
        extracted_text = read_document(uploaded_file)
        if extracted_text and extracted_text.strip():
            _metni_ayarla(normalize_legal_text(extracted_text))
            st.sidebar.success(f"'{uploaded_file.name}' okundu ve metin kutusuna yüklendi.")
        else:
            st.sidebar.warning("Yüklenen dosya boş veya metin çıkarılamadı.")
    except Exception as read_err:
        st.sidebar.error(f"Dosya okunurken hata oluştu: {read_err}")


# ==============================================================================
# 6. ANA ALAN: BAŞLIK VE İKİ SÜTUNLU SADELEŞTİRME DÜZENİ
# ==============================================================================
st.markdown('<div class="main-title">⚖️ Hukuki Metin Sadeleştirici</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Kanun maddelerini ve hukuki metinleri herkesin anlayabileceği sade bir Türkçeye çevirin. '
    "Model günümüz kanun dili (TBK, TMK, TCK, CMK, HMK, İş Kanunu ...) üzerinde eğitildi; Osmanlıca sözcükleri "
    "yoğun eski metinlerde ve mahkeme kararlarında daha zayıftır. Sonuç hukuki danışmanlık yerine geçmez.</div>",
    unsafe_allow_html=True,
)

# Model hedefi ve yardımcı sözlük
model_target = custom_model_path if custom_model_path else selected_model_preset
dictionary_helper_instance = get_dictionary_helper_cached()

# İki Sütunlu Giriş - Çıkış Arayüzü
col_input, col_output = st.columns([1, 1], gap="large")

with col_input:
    st.markdown("### 📝 Orijinal Hukuki Metin")
    st.text_area(
        label="Hukuki metni yapıştırın veya soldan örnek seçin:",
        height=400,
        placeholder="Örn: Kiracı, kiralananın tesliminden sonra muaccel olan kira bedelini ödeme borcunu ifa etmezse...",
        key=TEXT_KEY,
    )

    col_btn_left, col_btn_right = st.columns([2, 1])
    with col_btn_left:
        simplify_clicked = st.button(
            "✨ Metni Sadeleştir",
            type="primary",
            width="stretch",
        )
    with col_btn_right:
        st.button("🗑️ Temizle", width="stretch", on_click=_metni_ayarla, args=("",))

    # Orijinal metin uzunluk bilgisi
    if st.session_state[TEXT_KEY]:
        words_count = len(st.session_state[TEXT_KEY].split())
        chars_count = len(st.session_state[TEXT_KEY])
        st.caption(f"Kelime Sayısı: **{words_count}** | Karakter Sayısı: **{chars_count}**")

# Sadeleştirme Butonu Tıklandığında Çalışacak Mantık
if simplify_clicked:
    raw_text = st.session_state[TEXT_KEY].strip()
    if not raw_text:
        st.warning("Lütfen sadeleştirmek için bir hukuki metin girin veya soldaki örneklerden birini seçin.")
    else:
        with st.spinner("⏳ Hukuki yapay zeka modeli hazırlanıyor ve metin sadeleştiriliyor..."):
            try:
                # Modeli ilk kullanımda belleğe al (Lazy Loading & Cache)
                simplifier_instance, dict_inst, is_model_fallback = load_simplification_models(model_target)
                st.session_state["is_fallback"] = is_model_fallback
                load_err = getattr(getattr(simplifier_instance, "simplifier", None), "load_error", None)
                if is_model_fallback and load_err and "sözlük tabanlı" not in model_target.lower():
                    st.warning(f"Model yüklenemedi, sözlük moduna geçildi. Hata: {load_err[:300]}")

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
                    st.session_state["sentence_details"] = result.get("sentence_details", [])
                else:
                    st.session_state["sentence_details"] = []
                    simplified_res = str(result)
                    terms_res = dictionary_helper_instance.find_terms(clean_text)

                # Terimler boş kalmışsa sözlükten doğrudan tara
                if not terms_res:
                    terms_res = dictionary_helper_instance.find_terms(clean_text)

                st.session_state["simplified_text"] = simplified_res
                st.session_state["found_terms"] = terms_res

                # Metrikleri hesapla
                eval_scores = full_evaluation(clean_text, simplified_res, compute_bertscore=compute_bert)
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
            f'<div class="output-container">{eski_terim_vurgula(simplified_content, dictionary_helper_instance)}</div>',
            unsafe_allow_html=True,
        )
        if not is_fb:
            st.caption("Altı noktalı çizili sözcükler hâlâ ağır hukuk terimi: üzerine gelince sade anlamı görünür.")
        ayrintilar = st.session_state.get("sentence_details", [])
        tekrarlar = [d for d in ayrintilar if d.get("yeniden_uretildi")]
        if tekrarlar:
            st.caption(f"{len(tekrarlar)} cümle için ikinci bir model üretimi denendi.")
        alternatifler = [d for d in ayrintilar if d.get("alternatif")]
        if alternatifler:
            st.caption(f"{len(alternatifler)} cümlede kaynak metinden üretilen alternatif seçildi.")
        korunan = [d for d in ayrintilar if d.get("status") == "korundu"]
        if korunan:
            nedenler = ", ".join(dict.fromkeys(d["reason"] for d in korunan))
            st.warning(
                f"{len(korunan)} cümle özgün haliyle bırakıldı ({nedenler}). "
                "Ayrıntıları aşağıdaki cümle karşılaştırmasında görebilirsiniz."
            )
        uyarilar = [
            f"- {no}. cümle · {anlam_uyari_metni(d['warnings'])}"
            for no, d in enumerate(ayrintilar, 1) if d.get("warnings")
        ]
        if uyarilar:
            st.warning(
                "Anlam değişmiş olabilir. Aşağıdaki cümleleri özgün metinle karşılaştırın. "
                "Bu uyarılar model önerisini değiştirmedi.\n\n" + "\n".join(uyarilar)
            )
        dusen = [i for d in ayrintilar for i in d.get("dropped", [])]
        if dusen:
            st.warning(
                "Model bazı ifadeleri karşılığını yazmadan çıkarmış olabilir; hukuki anlam eksik kalabilir: "
                + "; ".join(f"“{i}”" for i in dusen)
            )

        # İndirme ve kopyalama kolaylığı
        st.download_button(
            label="📥 Sadeleştirilmiş Metni İndir (.txt)",
            data=simplified_content,
            file_name="sadelestirilmis_hukuki_metin.txt",
            mime="text/plain",
            width="stretch",
        )
    else:
        st.markdown(
            '<div class="output-container" style="color: #94A3B8; display:flex; align-items:center; justify-content:center; text-align:center;">'
            "Sol tarafa bir hukuki metin girip '✨ Metni Sadeleştir' butonuna bastığınızda sadeleştirilmiş metin burada görüntülenecektir."
            "</div>",
            unsafe_allow_html=True,
        )

    # Cümle cümle karşılaştırma: okur her cümlede neyin değiştiğini görüp anlamı kendisi denetleyebilsin.
    ayrintilar = st.session_state.get("sentence_details", [])
    if simplified_content and ayrintilar and not is_fb:
        with st.expander("🔍 Cümle cümle karşılaştırma (değişen sözcükler işaretli)", expanded=False):
            st.caption(
                "Model hukuki anlamı bozabilir. Önemli bir metinde her cümleyi orijinaliyle karşılaştırın; "
                "kırmızı: çıkarılan, yeşil: eklenen sözcükler."
            )
            satirlar = []
            for no, d in enumerate(ayrintilar, 1):
                if d.get("status") == "korundu":
                    sol, sag_model = sozcuk_farki_html(d["original"], d.get("model_output", ""))
                    sag = (
                        f"{html.escape(d['output'])}<br><span class='korundu-not'>⚠️ Orijinal bırakıldı "
                        f"({html.escape(d.get('reason', ''))}). Modelin reddedilen önerisi:</span><br>{sag_model}"
                    )
                elif d.get("status") == "ayni":
                    sol, sag = html.escape(d["original"]), "<i>(değişiklik yok)</i>"
                else:
                    sol, sag = sozcuk_farki_html(d["original"], d["output"])
                    if d.get("alternatif"):
                        sag += "<br>Kaynak üzerinden değişiklikler • " + html.escape(", ".join(d["alternatif"]))
                    if d.get("warnings"):
                        mesaj = html.escape(anlam_uyari_metni(d["warnings"]))
                        sag += f"<br><span class='korundu-not'>⚠️ {mesaj}</span>"
                    if d.get("dropped"):
                        sag += "<br><span class='korundu-not'>⚠️ Çıkarılan ifade: " + html.escape(
                            "; ".join(d["dropped"])) + "</span>"
                satirlar.append(f"<tr><td><b>{no}.</b> {sol}</td><td>{sag}</td></tr>")
            st.markdown(
                "<table class='fark-tablo'><tr><th>Orijinal</th><th>Sade</th></tr>" + "".join(satirlar) + "</table>",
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
            st.plotly_chart(fig_atesman, width="stretch")
        else:
            chart_df = pd.DataFrame(
                {"Okunabilirlik Puanı": [orig_score, simp_score]},
                index=["Orijinal", "Sadeleştirilmiş"],
            )
            st.bar_chart(chart_df)

    # 2. Değişim miktarı (referans yokken ROUGE/BLEU anlamsızdır; girdiyi kopyalayan model
    #    en yüksek puanı alırdı. Bunun yerine çıktının ne kadar değiştiği gösterilir.)
    with col_m2:
        st.subheader("2. Değişim Miktarı")
        copy_ratio = metrics.get("copy_ratio", 0.0) or 0.0
        compression = metrics.get("compression_ratio", 0.0) or 0.0
        c1, c2 = st.columns(2)
        with c1:
            st.metric(
                label="Kopyalama Oranı",
                value=f"%{copy_ratio * 100:.0f}",
                help="Çıktıdaki kelimelerin yüzde kaçı orijinalde aynen geçiyor. %90 üzeri: model metni "
                "neredeyse hiç sadeleştirmemiş demektir.",
            )
        with c2:
            st.metric(
                label="Uzunluk Oranı",
                value=f"{compression:.2f}",
                help="Çıktı kelime sayısı / orijinal kelime sayısı. 1'den büyükse metin uzamıştır.",
            )
        if copy_ratio >= 0.9:
            st.caption("⚠️ Çıktı orijinale çok yakın; model metni büyük ölçüde kopyalamış olabilir.")
        st.caption(
            "ℹ️ Model kalitesi (SARI) yalnızca insan referansı olan test kümesinde ölçülür: "
            "`python scripts/modeli_degerlendir.py`"
        )

    # 3. Anlam korunumu (isteğe bağlı)
    with col_m3:
        st.subheader("3. Anlam Korunumu")
        bf1 = metrics.get("bert_f1")
        if bf1 is None:
            if metrics.get("bert_error"):
                st.caption(f"⚠️ BERTScore hesaplanamadı: {metrics['bert_error'][:200]}")
            else:
                st.caption("Kenar çubuğundaki 'Anlam korunumunu ölç' seçeneğini açarak hesaplayabilirsiniz.")
        else:
            st.metric(
                label="BERTScore F1 (kaynak ↔ çıktı)",
                value=f"{bf1:.3f}",
                help="Orijinal ile sade metin arasındaki anlamsal benzerlik. Çok düşükse anlam kaymış olabilir; "
                "1'e çok yakınsa metin pek değişmemiştir.",
            )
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
                fig_gauge.update_layout(height=180, margin=dict(l=20, r=20, t=30, b=20), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig_gauge, width="stretch")

else:
    st.info(
        "💡 Henüz bir metin sadeleştirilmedi. Bir metin girip '✨ Metni Sadeleştir' butonuna "
        "tıkladığınızda okunabilirlik, değişim miktarı ve (isteğe bağlı) anlam korunumu burada belirecektir."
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

    submit_eval = st.form_submit_button("💾 Değerlendirmeyi Kaydet", type="primary", width="stretch")

if submit_eval:
    current_orig = st.session_state.get(TEXT_KEY, "").strip()
    current_simp = st.session_state.get("simplified_text", "").strip()

    if not current_orig or not current_simp:
        st.error("Lütfen önce bir metin sadeleştirin, ardından değerlendirme gönderin.")
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        file_exists = EVAL_CSV_PATH.is_file()

        row_data = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_name": custom_model_path or selected_model_preset,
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
                    width="stretch",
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
