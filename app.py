"""
Hukuki Metin Sadeleştirici - Streamlit Web Uygulaması
=====================================================
Bu uygulama, karmaşık, ağdalı ve anlaşılması güç Türkçe hukuki metinleri
(mahkeme kararları, sözleşmeler, mevzuat maddeleri, dilekçeler vb.)
halkın rahatça anlayabileceği duru ve sade bir Türkçeye dönüştürmek amacıyla
geliştirilmiş interaktif arayüzdür.

Sonucun yanında Ateşman okunabilirlik puanı, cümle cümle karşılaştırma, anlam uyarıları ve
insan değerlendirmesi formu bulunur.
"""

import csv
import difflib
import hashlib
import html
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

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

MODEL_SOZLUK = "Yalnız sözlük (model yok)"
MODEL_OZEL = "Özel model klasörü"

# ==============================================================================
# 1. SAYFA YAPILANDIRMASI, MODÜLLER VE STİLLER
# ==============================================================================
st.set_page_config(
    page_title="Hukuki Metin Sadeleştirici",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Çekirdek modüller olmadan uygulama çalışmaz: anlam koruması olmayan yedek bir sürüme geçmek yerine nedeni göster.
try:
    from src import nli
    from src.dictionary_helper import DictionaryHelper
    from src.metrics import calculate_bertscore, full_evaluation
    from src.model import AKTIF_MODEL, HybridSimplifier
    from src.preprocessor import read_document, turkish_lower, turkish_upper
except Exception as import_err:
    st.error(
        f"Uygulama başlatılamadı: {import_err}\n\n"
        "Gerekli paketleri proje klasöründe `pip install -r requirements.txt` komutuyla kurun."
    )
    st.stop()

MODEL_EGITILMIS = f"Eğitilmiş model ({AKTIF_MODEL})"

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
# 2. YARDIMCILAR VE MODEL YÜKLEME
def eski_terim_vurgula(metin: str, helper: Any) -> str:
    """Metni HTML'e çevirir; sözlükte sade karşılığı olan (ağır/eski) terimlerin altını çizer, açıklamayı ipucu yapar."""
    if not metin:
        return ""
    bulunan = [m for m in helper.find_legal_terms(metin) if m.get("replace", True)]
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
    if uyarilar.get("nli"):
        mesajlar.append("Anlam karşılaştırması — " + ", ".join(uyarilar["nli"]))
    return " · ".join(mesajlar)


def sozcuk_farki_html(kaynak: str, cikti: str) -> Tuple[str, str]:
    """İki cümlenin sözcük düzeyinde farkı: kaynakta silinenler kırmızı, çıktıda eklenenler yeşil."""
    a, b = kaynak.split(), cikti.split()
    # Eşleştirme noktalama ve büyük/küçük harften bağımsız ("veren," = "veren"); gösterim özgün sözcüklerle.
    anahtar = lambda xs: [turkish_lower(x.strip(".,;:!?()\"'“”")) for x in xs]  # noqa: E731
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


def olcumler(kaynak: str, cikti: str) -> Dict[str, Any]:
    """Arayüzde gösterilen ölçütler. BERTScore yavaş olduğu için ayrıca hesaplanır."""
    r = full_evaluation(kaynak, cikti, compute_bertscore=False)
    return {
        "atesman_original": r["readability"]["original_score"],
        "atesman_simplified": r["readability"]["simplified_score"],
        "atesman_delta": r["readability"]["score_delta"],
        "compression_ratio": r["length_stats"]["compression_ratio"],
        "copy_ratio": r["length_stats"]["copy_ratio"],
    }


@st.cache_resource(show_spinner=False, max_entries=1)
def _modeli_yukle(klasor: str) -> Any:
    """Modeli belleğe alır. Hata fırlatır; Streamlit yalnız başarılı yüklemeyi önbelleğe koyar."""
    if not Path(klasor).is_dir():
        raise FileNotFoundError(f"Model klasörü bulunamadı: {klasor}")
    sadelestirici = HybridSimplifier(model_name_or_path=klasor, dictionary_helper=get_dictionary_helper_cached())
    if not sadelestirici.simplifier.is_loaded:
        raise RuntimeError(sadelestirici.simplifier.load_error or "model yüklenemedi")
    return sadelestirici


def sadelestirici_getir(secim: str, ozel_klasor: str = "") -> Tuple[Any, str, str]:
    """(sadeleştirici, sonucu üreten modelin adı ve sürümü, yükleme hatası). Hata varsa sözlük modu döner."""
    hata = ""
    if secim != MODEL_SOZLUK:
        klasor = ozel_klasor.strip() if secim == MODEL_OZEL else str(CURRENT_DIR / AKTIF_MODEL)
        try:
            model = _modeli_yukle(klasor)
            kayit = Path(klasor) / "egitim_bilgisi.json"
            surum = f" ({hashlib.sha256(kayit.read_bytes()).hexdigest()[:12]})" if kayit.is_file() else ""
            return model, Path(klasor).name + surum, ""
        except Exception as err:
            hata = str(err)
    return HybridSimplifier(model_name_or_path=None, dictionary_helper=get_dictionary_helper_cached()), "", hata


def sure_yazisi(saniye: float) -> str:
    return f"{saniye / 60:.0f} dakika" if saniye >= 90 else f"{max(1, saniye):.0f} saniye"


def excel_guvenli(deger: Any) -> Any:
    """Excel'in formül sanacağı metnin başına kesme işareti koyar."""
    return "'" + deger if isinstance(deger, str) and deger.startswith(("=", "+", "-", "@", "\t", "\r")) else deger


# ==============================================================================
# 3. ÖRNEK METİNLER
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
# 4. YAN PANEL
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

custom_model_path = ""
if selected_model_preset == MODEL_OZEL:
    custom_model_path = st.sidebar.text_input(
        "Model klasörü:",
        value=str(CURRENT_DIR / AKTIF_MODEL),
        help="Diskte HuggingFace biçiminde kayıtlı bir seq2seq model klasörü.",
    )

# Üretim ayarları sabit. İlk aday denetimden geçmezse özgün cümleye dönmeden önce ışındaki diğer 3 aday denenir.
MAX_LENGTH, NUM_BEAMS, ADAY_SAYISI = 256, 4, 4
# Küçük parti, ilerleme çubuğunun ve Durdur düğmesinin birkaç saniyede bir yanıt vermesi için.
PARTI = 4

compute_bert = st.sidebar.checkbox(
    "Metin benzerliğini ölç (BERTScore, yavaş)",
    value=False,
    help="Kaynak ile çıktı arasındaki anlamsal benzerliği ikinci bir BERT modeliyle hesaplar. Ekrandaki sonuç için "
    "hemen çalışır, birkaç saniye sürer. Model bu bilgisayarda yoksa ilk kullanımda internetten indirilir.",
)

# Örnek Metin Butonları
st.sidebar.subheader("📚 Örnek Hukuki Metinler")
st.sidebar.caption("Bir örneği metin kutusuna yükleyin:")

# Session state başlatma
# Metin kutusunun içeriği yalnız kendi anahtarında tutulur ("main_legal_text_area"). Eskiden ayrı bir
# "input_text" değeri tutuluyordu; Streamlit anahtarlı bir kutuda value= parametresini yok saydığı için
# örnek düğmeleri ve Temizle kutuyu güncellemiyordu.
TEXT_KEY = "main_legal_text_area"
if TEXT_KEY not in st.session_state:
    st.session_state[TEXT_KEY] = ""
# Son sadeleştirme tek kayıtta durur: hangi metne ait olduğu, onu üreten model ve ölçütler birlikte saklanır.
#   kaynak, model ("" = sözlük modu), tamam, metrics ve HybridSimplifier.simplify çıktısının alanları
if "sonuc" not in st.session_state:
    st.session_state["sonuc"] = None


def _metni_ayarla(metin: str) -> None:
    """Metin kutusunu doldurur ve önceki sonucu siler (düğme geri çağrısı: kutu çizilmeden önce çalışır)."""
    st.session_state[TEXT_KEY] = metin
    st.session_state["sonuc"] = None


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
        _metni_ayarla(read_document(uploaded_file))
        st.sidebar.success(f"'{uploaded_file.name}' okundu ve metin kutusuna yüklendi.")
    except Exception as read_err:
        st.sidebar.error(f"'{uploaded_file.name}' okunamadı. {read_err}")


# ==============================================================================
# 5. ANA ALAN
# ==============================================================================
st.markdown('<div class="main-title">⚖️ Hukuki Metin Sadeleştirici</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Kanun maddelerini ve hukuki metinleri herkesin anlayabileceği sade bir Türkçeye çevirin. '
    "Model günümüz kanun dili (TBK, TMK, TCK, CMK, HMK, İş Kanunu ...) üzerinde eğitildi; Osmanlıca sözcükleri "
    "yoğun eski metinlerde ve mahkeme kararlarında daha zayıftır. Sonuç hukuki danışmanlık yerine geçmez.</div>",
    unsafe_allow_html=True,
)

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

# Sadeleştirme. Uzun sürebilir: sonuç her partiden sonra kaydedilir, "Durdur" o ana kadarki cümleleri ekranda bırakır.
# (Düğme sayfayı yeniden çalıştırır; Streamlit süren işlemi sıradaki st çağrısında keser.)
if simplify_clicked:
    st.session_state["sonuc"] = None
    raw_text = st.session_state[TEXT_KEY].strip()
    if not raw_text:
        st.warning("Lütfen sadeleştirmek için bir hukuki metin girin veya soldaki örneklerden birini seçin.")
    else:
        with col_output:
            durum = st.empty()
            with durum.container():
                cubuk = st.progress(0.0, text="⏳ Model hazırlanıyor...")
                st.button("⏹️ Durdur", key="durdur", help="Süren cümleler bitince durur. Biten cümleler ekranda kalır.")
                onizleme = st.empty()
        try:
            sadelestirici, uretici, yukleme_hatasi = sadelestirici_getir(selected_model_preset, custom_model_path)
            if yukleme_hatasi:
                st.warning(f"Model yüklenemedi, sözlük moduna geçildi. Neden: {yukleme_hatasi[:300]}")
            cubuk.progress(0.0, text="⏳ Metin sadeleştiriliyor...")
            basla = time.monotonic()

            def ilerle(toplam: int, ara: Dict[str, Any]) -> None:
                biten = len(ara["sentence_details"])
                st.session_state["sonuc"] = {
                    **ara, "kaynak": raw_text, "model": uretici, "tamam": biten == toplam, "toplam": toplam,
                    "metrics": None, "yukleme_hatasi": yukleme_hatasi,
                }
                kalan = (time.monotonic() - basla) / biten * (toplam - biten)
                cubuk.progress(biten / toplam, text=f"⏳ {biten}/{toplam} cümle bitti"
                               + (f" • yaklaşık {sure_yazisi(kalan)} kaldı" if biten < toplam else ""))
                if biten < toplam:
                    onizleme.html(f'<div class="output-container">{html.escape(ara["simplified_text"])} …</div>')

            sadelestirici.simplify(raw_text, max_length=MAX_LENGTH, num_beams=NUM_BEAMS, aday_sayisi=ADAY_SAYISI,
                                  batch_size=PARTI, ilerleme=ilerle)
        except Exception as proc_err:
            st.error(f"Sadeleştirme tamamlanamadı: {proc_err}")
        durum.empty()

sonuc = st.session_state["sonuc"]
if sonuc and sonuc.get("metrics") is None and sonuc["simplified_text"]:
    biten_kaynak = "".join(a + d["original"] for a, d in zip(sonuc["separators"], sonuc["sentence_details"]))
    sonuc["metrics"] = olcumler(biten_kaynak, sonuc["simplified_text"])
if sonuc and compute_bert and sonuc["metrics"] and "bert_f1" not in sonuc["metrics"]:
    # Uzun metin BERT'in sınırını aşar; cümle cümle ölçülüp ortalaması alınır.
    with st.spinner("Anlam korunumu ölçülüyor..."):
        try:
            ayr = sonuc["sentence_details"]
            sonuc["metrics"]["bert_f1"] = calculate_bertscore([d["original"] for d in ayr], [d["output"] for d in ayr])["mean_f1"]
        except Exception as bert_err:
            sonuc["metrics"].update(bert_f1=None, bert_error=str(bert_err))
sozluk_modu = bool(sonuc) and not sonuc["model"]
simplified_content = sonuc["simplified_text"] if sonuc else ""

# Çıktı Sütunu
with col_output:
    st.markdown("### 🕊️ Sadeleştirilmiş Türkçe Metin")

    rozet = ""
    if simplified_content:
        rozet = (f'<span class="model-badge">{html.escape(sonuc["model"])}</span>' if not sozluk_modu
                 else '<span class="warning-badge">Yalnız sözlük, model kullanılmadı</span>')
    st.html(f'<div class="output-header"><span>Sonuç</span>{rozet}</div>')

    if simplified_content:
        if sonuc["kaynak"] != st.session_state[TEXT_KEY].strip():
            st.warning("Bu sonuç önceki metne ait. Kutudaki yeni metin için “Metni Sadeleştir” düğmesine basın.")
        if not sonuc["tamam"]:
            st.warning(f"İşlem yarıda kaldı: {sonuc['toplam']} cümlenin ilk {len(sonuc['sentence_details'])} tanesi sadeleştirildi.")
        # st.html: metin Markdown olarak yorumlanmaz; *, _ ve boş satırlar olduğu gibi görünür.
        st.html(f'<div class="output-container">{eski_terim_vurgula(simplified_content, dictionary_helper_instance)}</div>')
        if not sozluk_modu:
            st.caption("Altı noktalı çizili sözcükler hâlâ ağır hukuk terimi: üzerine gelince sade anlamı görünür.")
            st.caption(
                "Denetimler her anlam hatasını yakalayamaz. Uyarı çıkmaması metnin doğru olduğunu göstermez."
                + (f" ℹ️ {nli.durum()}" if nli.durum() else "")
            )
        ayrintilar = sonuc["sentence_details"]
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
            f"- Cümle {no} · {anlam_uyari_metni(d['warnings'])}"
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
    if simplified_content and not sozluk_modu:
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
            st.html("<table class='fark-tablo'><tr><th>Orijinal</th><th>Sade</th></tr>" + "".join(satirlar) + "</table>")

    # Tespit Edilen Hukuki Terimler Bölümü
    found_terms_list = sonuc["found_terms"] if sonuc else []
    term_count_str = f" ({len(found_terms_list)} Adet)" if found_terms_list else ""
    with st.expander(f"📚 Tespit Edilen Hukuki Terimler{term_count_str}", expanded=bool(found_terms_list)):
        if found_terms_list:
            st.caption("Metinde bulunan hukuk terimleri ve sade açıklamaları:")
            for item in found_terms_list:
                term_name = html.escape(turkish_upper(item.get("term", "")))
                plain_name = html.escape(item.get("plain", ""))
                desc_text = html.escape(item.get("definition", ""))
                st.html(
                    f"""
                    <div class="term-card">
                        <div class="term-title">⚖️ {term_name}</div>
                        <div class="term-plain">👉 Sade Karşılığı: {plain_name}</div>
                        <div class="term-desc">{desc_text}</div>
                    </div>
                    """
                )
        else:
            st.info("Henüz analiz edilmiş metin yok veya bilinen spesifik bir hukuki terim tespit edilemedi.")


# ==============================================================================
# 6. ÖLÇÜTLER
# ==============================================================================
st.markdown('<div class="metric-section-title">📊 Ölçütler</div>', unsafe_allow_html=True)

metrics = sonuc["metrics"] if sonuc else None

if metrics:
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
                delta=f"{delta_score:+.1f} puan" if abs(delta_score) >= 0.05 else "değişmedi",
                delta_color="normal" if abs(delta_score) >= 0.05 else "off",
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
            "ℹ️ Bu sayılar sadeliğin kalitesini ölçmez. Model kalitesi, insan referansı olan test kümesinde ölçülür: "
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
                st.caption("Kenar çubuğundaki “Anlam korunumunu ölç” seçeneğini açın; ekrandaki sonuç için hesaplanır.")
        else:
            st.metric(
                label="BERTScore F1 (kaynak ↔ çıktı)",
                value=f"{bf1:.3f}",
                help="Kaynak ile çıktı arasındaki benzerlik. Çok yüksek puan bile hukuki anlamın korunduğunu garanti etmez.",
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
# 7. İNSAN DEĞERLENDİRMESİ
# ==============================================================================
st.markdown('<div class="metric-section-title">⚖️ İnsan Değerlendirmesi</div>', unsafe_allow_html=True)
st.caption(
    "Otomatik ölçütler anlamın korunduğunu göstermez. Yukarıdaki sonucu özgün metinle karşılaştırıp puanlayın. "
    "Kayıt yalnız bu bilgisayarda tutulur; metnin tamamı, çıktı ve modelin sürümü birlikte yazılır."
)

EVAL_CSV_PATH = Path(os.environ.get("HUKUK_DEGERLENDIRME_DOSYASI") or CURRENT_DIR / "data" / "human_eval_results.csv")
EVAL_ALANLARI = ["zaman", "model", "kaynak", "cikti", "anlasilirlik", "anlam_korunumu", "yorum"]

with st.form(key="human_eval_form"):
    form_col1, form_col2 = st.columns(2)
    # Başlangıçta seçili puan yok: dokunmadan kaydeden kişi puan vermiş sayılmaz.
    with form_col1:
        intelligibility = st.radio(
            "Anlaşılabilirlik ve akıcılık", options=[1, 2, 3, 4, 5], index=None, horizontal=True,
            help="1: çok ağır ve anlaşılmaz, 5: akıcı ve sade",
        )
    with form_col2:
        meaning_preservation = st.radio(
            "Hukuki anlamın korunması", options=[1, 2, 3, 4, 5], index=None, horizontal=True,
            help="1: hukuki anlam kaybolmuş, 5: anlam eksiksiz korunmuş",
        )
    eval_comments = st.text_area(
        label="Görüşünüz (isteğe bağlı):",
        placeholder="Korunamayan bir hukuki ayrıntı, hata ya da öneri...",
        height=100,
    )
    submit_eval = st.form_submit_button("💾 Değerlendirmeyi Kaydet", type="primary", width="stretch")

if submit_eval:
    if not sonuc or not sonuc["tamam"]:
        st.error("Önce bir metni sonuna kadar sadeleştirin, ardından değerlendirin.")
    elif intelligibility is None or meaning_preservation is None:
        st.error("Kaydetmek için iki puanı da seçin.")
    else:
        satir = {
            "zaman": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model": sonuc["model"] or "yalnız sözlük",
            "kaynak": sonuc["kaynak"],
            "cikti": sonuc["simplified_text"],
            "anlasilirlik": intelligibility,
            "anlam_korunumu": meaning_preservation,
            "yorum": eval_comments.strip(),
        }
        try:
            EVAL_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
            yeni_dosya = not EVAL_CSV_PATH.is_file()
            with open(EVAL_CSV_PATH, mode="a", newline="", encoding="utf-8-sig" if yeni_dosya else "utf-8") as f:
                yazici = csv.DictWriter(f, fieldnames=EVAL_ALANLARI)
                if yeni_dosya:
                    yazici.writeheader()
                yazici.writerow({k: excel_guvenli(v) for k, v in satir.items()})
            st.success(f"✅ Değerlendirmeniz {EVAL_CSV_PATH.name} dosyasına kaydedildi. Teşekkür ederiz.")
        except OSError as save_err:
            st.error(f"Değerlendirme kaydedilemedi (dosya Excel'de açık olabilir): {save_err}")

if EVAL_CSV_PATH.is_file():
    try:
        df_eval = pd.read_csv(EVAL_CSV_PATH, encoding="utf-8-sig")
        with st.expander(f"📈 Kayıtlı değerlendirmeler ({len(df_eval)})", expanded=False):
            stat_col1, stat_col2 = st.columns(2)
            stat_col1.metric("Ortalama anlaşılabilirlik", f"{df_eval['anlasilirlik'].mean():.2f} / 5")
            stat_col2.metric("Ortalama anlam korunumu", f"{df_eval['anlam_korunumu'].mean():.2f} / 5")
            st.dataframe(df_eval.tail(10)[["zaman", "model", "anlasilirlik", "anlam_korunumu", "yorum"]], width="stretch")
    except Exception as oku_err:
        st.caption(f"⚠️ Kayıtlı değerlendirmeler okunamadı: {oku_err}")

# ==============================================================================
# 8. ALT BİLGİ
# ==============================================================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748B; font-size: 0.88rem; padding-bottom: 2rem;'>"
    "⚖️ <b>Hukuki Metin Sadeleştirici</b> • Sonuç bilgilendirme amaçlıdır, hukuki danışmanlık yerine geçmez."
    "</div>",
    unsafe_allow_html=True,
)
