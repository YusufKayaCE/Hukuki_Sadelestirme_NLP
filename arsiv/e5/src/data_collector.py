"""
Turkce Hukuki Metin Veri Toplama, Temizleme ve Zenginlestirme Modulu

Ozellikler:
- os.cpu_count() ile tum CPU cekirdeklerini multiprocessing ile kullanir.
- Her %5 ilerlemede otomatik yedekleme (BackupManager) alir.
- Gercek HuggingFace acik kaynak Turkce hukuk veri kumelerini (mevzuat, yargi, kanun) indirir.
- Cümle bolme, leksik sadelestirme ve Atesman okunabilirlik skorlarini paralel hesaplar.
- Windows CP1254 terminal uyumlu temiz loglama yapar.
"""

import os
import re
import sys
import json
import time
import glob
import logging
import urllib.request
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from multiprocessing import Pool, cpu_count

import pandas as pd

# Windows CP1254 konsol uyumlulugu
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s]: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("DataCollector")


class BackupManager:
    """Her %5 ilerlemede otomatik yedek alan yonetici sinifi."""

    def __init__(self, backup_dir: str, project_name: str = "hukuki_veri", keep_last: int = 3):
        self.backup_dir = backup_dir
        self.project_name = project_name
        # Her yedek tum veriyi icerdigi icin eskileri tutmak disk israfidir (onceki
        # calistirmalar 119 dosya / 134 MB biriktirdi); yalnizca son N yedek saklanir.
        self.keep_last = keep_last
        os.makedirs(self.backup_dir, exist_ok=True)

    def save_backup(self, data: List[Dict[str, Any]], progress_pct: float) -> str:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{self.project_name}_backup_{progress_pct:.1f}pct_{timestamp}.json"
        filepath = os.path.join(self.backup_dir, filename)

        temp_path = filepath + ".tmp"
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump({
                "progress_pct": progress_pct,
                "timestamp": timestamp,
                "count": len(data),
                "data": data
            }, f, ensure_ascii=False, indent=2)

        if os.path.exists(filepath):
            os.remove(filepath)
        os.rename(temp_path, filepath)
        self._prune_old_backups()

        logger.info(f"[YEDEK ALINDI - %{progress_pct:.1f}] {len(data)} adet kayit kaydedildi: {filename}")
        return filepath

    def _prune_old_backups(self) -> None:
        pattern = os.path.join(self.backup_dir, f"{self.project_name}_backup_*pct_*.json")
        backups = sorted(glob.glob(pattern), key=os.path.getmtime)
        for old in backups[:-self.keep_last]:
            try:
                os.remove(old)
            except OSError:
                pass

    def load_latest_backup(self) -> Tuple[List[Dict[str, Any]], float]:
        pattern = os.path.join(self.backup_dir, f"{self.project_name}_backup_*pct_*.json")
        backups = glob.glob(pattern)
        if not backups:
            return [], 0.0

        backups.sort(key=os.path.getmtime)
        latest_file = backups[-1]
        try:
            with open(latest_file, "r", encoding="utf-8") as f:
                content = json.load(f)
            data = content.get("data", [])
            progress = content.get("progress_pct", 0.0)
            logger.info(f"[YEDEK YUKLENDI] {os.path.basename(latest_file)} (%{progress:.1f}, {len(data)} kayit)")
            return data, progress
        except Exception as e:
            logger.error(f"[HATA] Yedek yuklenirken sorun olustu: {e}")
            return [], 0.0


class TextCleaner:
    """Hukuki metinleri suzen ve gurultuyu temizleyen sinif."""

    HUKUKI_TERIMLER = {
        "madde", "hüküm", "hukum", "karar", "tazminat", "dava", "fesih", "borç", "borc",
        "alacak", "taraflar", "mahkeme", "kanun", "muris", "muvazaa", "tahrik", "ihtilaf",
        "tedbir", "icra", "iflas", "istinaf", "temyiz", "itiraz", "vekalet",
        "hapis", "tahliye", "kira", "kefil", "rehin", "ipotek", "soruşturma", "sorusturma",
        "delil", "beyan", "tebliğ", "teblig", "şüpheli", "supheli", "sanık", "sanik",
        "müşteki", "musteki", "mağdur", "magdur", "ceza", "hak", "zarar", "sorumluluk"
    }

    @staticmethod
    def clean(text: str) -> str:
        text = re.sub(r'[\r\n\t]+', ' ', text)
        text = re.sub(r'\s{2,}', ' ', text)
        text = re.sub(r'https?://\S+', '', text)
        return text.strip()

    @staticmethod
    def is_legal(text: str, min_words: int = 6, max_words: int = 300) -> bool:
        words = text.split()
        if len(words) < min_words or len(words) > max_words:
            return False
        text_lower = text.lower()
        return any(term in text_lower for term in TextCleaner.HUKUKI_TERIMLER)


# Her isci surecinde sozluk Trie yapisi bir kez kurulur (eskiden her dokuman icin yeniden kuruluyordu)
_WORKER_DICT_HELPER = None


def _worker_process_single_record(item_dict: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Multiprocessing havuzunda calisan isci fonksiyonu.
    
    Her bir metni temizler, basliklardan arindirir, cumlelere boler,
    sentaktik ve leksik olarak sadelestirir ve Atesman skorlarini hesaplar.
    
    ONEMLI FILTRE: Sadelestirilemeyen veya degismeyen (original == simplified)
    cümleler egitim kalitesini bozmamak icin KESINLIKLE elenir.
    """
    raw_text = item_dict.get("raw_text", "")
    source = item_dict.get("source", "genel")
    category = item_dict.get("category", "genel")

    cleaned = TextCleaner.clean(raw_text)
    if not TextCleaner.is_legal(cleaned):
        return []

    # Proje kok dizinini garantiye al
    proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)

    # Gerekli modul importlari
    try:
        from src.preprocessor import split_sentences, strip_legal_headers, syntactic_simplification
        from src.dictionary_helper import LegalDictionaryHelper
        from src.metrics import atesman_readability
    except ImportError:
        from preprocessor import split_sentences, strip_legal_headers, syntactic_simplification
        from dictionary_helper import LegalDictionaryHelper
        from metrics import atesman_readability

    # Sozluk yardimcisini yukle
    global _WORKER_DICT_HELPER
    if _WORKER_DICT_HELPER is None:
        dict_file = os.path.join(proj_root, "data", "legal_dictionary.json")
        _WORKER_DICT_HELPER = LegalDictionaryHelper(dict_file)
    dict_helper = _WORKER_DICT_HELPER

    results = []
    # Kanun adlarını ve madde başlıklarını temizle
    body_text = strip_legal_headers(cleaned)
    sentences = split_sentences(body_text)

    for sent in sentences:
        sent = sent.strip()
        
        # Kesik, yarim kalmis liste sonlarini temizle (or: "f) Silah deyiminden; 1.")
        sent = re.sub(r"[;,]\s*\d+\.?\s*$", "", sent).strip()
        sent = re.sub(r"^[a-zçğıöşü]\)\s*", "", sent).strip()
        
        words = sent.split()
        if len(words) < 8 or len(words) > 120:
            continue

        if not TextCleaner.is_legal(sent):
            continue

        # 1. Sentaktik Sadelestirme (Uzun, karmasik cumleleri bölme)
        syntactic_ver = syntactic_simplification(sent, max_words_threshold=35)

        # 2. Leksik Sadelestirme (Agir hukuki terimleri halk diline cevirme)
        terms = dict_helper.find_legal_terms(syntactic_ver)
        simplified = dict_helper.annotate_text(syntactic_ver)

        # Temizlik ve bicimlendirme
        simplified = re.sub(r'\s{2,}', ' ', simplified).strip()

        # KRITIK KALITE KONTROLU:
        # Eger metin hic sadelesmemisse (orijinal ile birebir ayniysa), ELENIR!
        if sent.strip().lower() == simplified.strip().lower():
            continue

        # Okunabilirlik hesapla
        r_orig = atesman_readability(sent)
        r_simp = atesman_readability(simplified)

        orig_score = r_orig.get("score", 0.0)
        simp_score = r_simp.get("score", 0.0)
        gain = round(simp_score - orig_score, 2)

        results.append({
            "original": sent,
            "simplified": simplified,
            "terms_found": [t.get("term") for t in terms],
            "terms_count": len(terms),
            "readability_original": orig_score,
            "readability_simplified": simp_score,
            "readability_gain": gain,
            "difficulty_original": r_orig.get("interpretation", "Bilinmiyor"),
            "difficulty_simplified": r_simp.get("interpretation", "Bilinmiyor"),
            "source": source,
            "category": category,
            "word_count": len(words),
            # Hedef metin insan tarafindan yazilmadi, sozluk kurallariyla uretildi
            "pair_type": "kural_tabanli"
        })

    return results


class LegalDatasetDownloader:
    """HuggingFace ve acik depolardan gercek Turkce hukuk verilerini ceker."""

    HF_MEVZUAT_URL = "https://huggingface.co/datasets/boranyzgc/turkish-legal-mevzuat/resolve/main/mevzuat_chunked0v2_normalized.json"
    HF_CORPUS_URL = "https://huggingface.co/datasets/SultanGurbuz/turkish-legal-corpus-data/resolve/main/corpus_clean.jsonl"

    @staticmethod
    def fetch_mevzuat_dataset(limit: int = 1500) -> List[Dict[str, Any]]:
        """HuggingFace uzerinden kanun maddelerini indirir."""
        records = []
        logger.info(f"[INDIRME] HuggingFace Mevzuat Veri Seti indiriliyor: {LegalDatasetDownloader.HF_MEVZUAT_URL}")
        try:
            req = urllib.request.Request(
                LegalDatasetDownloader.HF_MEVZUAT_URL,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for i, item in enumerate(data):
                    if i >= limit:
                        break
                    text = item.get("text", "")
                    meta = item.get("metadata", {})
                    law_title = meta.get("law_name", "Kanun Maddesi") if isinstance(meta, dict) else "Kanun Maddesi"
                    records.append({
                        "source": f"HF-Mevzuat ({law_title})",
                        "category": "kanun_mevzuat",
                        "raw_text": text
                    })
            logger.info(f"[BASARILI] {len(records)} adet kanun maddesi indirildi.")
        except Exception as e:
            logger.warning(f"[UYARI] HuggingFace Mevzuat indirilemedi ({e}), yerel yedekler kullanilacak.")
        return records

    @staticmethod
    def fetch_corpus_dataset(limit: int = 1500) -> List[Dict[str, Any]]:
        """HuggingFace uzerinden temiz yargi ve mahkeme kararlari klliyatini indirir."""
        records = []
        logger.info(f"[INDIRME] HuggingFace Hukuk Corpus indiriliyor (limit={limit})...")
        try:
            req = urllib.request.Request(
                LegalDatasetDownloader.HF_CORPUS_URL,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                count = 0
                while count < limit:
                    line = resp.readline()
                    if not line:
                        break
                    try:
                        obj = json.loads(line.decode("utf-8"))
                        text = obj.get("text", "")
                        title = obj.get("title", "Yargi Karari")
                        src = obj.get("source", "mahkeme_karari")
                        records.append({
                            "source": f"HF-Corpus ({src})",
                            "category": "yargi_karari",
                            "raw_text": f"{title}\n{text}"
                        })
                        count += 1
                    except Exception:
                        continue
            logger.info(f"[BASARILI] {len(records)} adet yargi ve hukuk metni indirildi.")
        except Exception as e:
            logger.warning(f"[UYARI] HuggingFace Corpus indirilemedi ({e}).")
        return records

    @staticmethod
    def get_verified_canonical_pairs() -> List[Dict[str, Any]]:
        """Dogrulanmis ve uzman tarafindan sadelestirilmis Altin Standart kanun maddesi ciftleri."""
        from src.metrics import atesman_readability

        pairs = [
            ("Sözleşme, tarafların iradelerini karşılıklı ve birbirine uygun olarak açıklamalarıyla kurulur. İrade açıklaması, açık veya örtülü olabilir.",
             "Bir sözleşme, tarafların anlaşma niyetlerini birbirine açıkça veya dolaylı yoldan bildirmesiyle geçerli hale gelir.",
             "borclar", ["irade"]),

            ("Kanunun emredici hükümlerine, ahlaka, kamu düzenine, kişilik haklarına aykırı veya konusu imkânsız olan sözleşmeler kesin olarak hükümsüzdür.",
             "Yasalara, ahlaka, kamu düzenine, kişisel haklara aykırı olan veya yapılması imkânsız olan sözleşmeler tamamen geçersiz sayılır.",
             "borclar", ["hüküm", "kesinleşme"]),

            ("Kusurlu ve hukuka aykırı bir fiille başkasına zarar veren, bu zararı gidermekle yükümlüdür. Zarar verici fiili yasaklayan bir hukuk kuralı bulunmasa bile, ahlaka aykırı bir fiille başkasına kasten zarar veren de zararı gidermekle yükümlüdür.",
             "Kusuruyla hukuka aykırı bir davranış sergileyerek başkasına zarar veren kişi, bu zararı ödemek zorundadır. Doğrudan bir kural olmasa bile ahlaka aykırı davranıp kasten zarar veren kişi de bu zararı tazmin eder.",
             "borclar", ["tazmin"]),

            ("Zarar gören, zararını ve zarar verenin kusurunu ispat etmekle yükümlüdür. Uğranılan zararın miktarı tam olarak ispat edilemiyorsa hâkim, olayların olağan akışını ve zarar görenin aldığı önlemleri göz önünde tutarak, zararın miktarını hakkaniyete uygun olarak belirler.",
             "Zarara uğrayan kişi, hem uğradığı zararı hem de karşı tarafın kusurlu olduğunu kanıtlamak zorundadır. Zararın tam tutarı kanıtlanamıyorsa hâkim, durumun gidişatına göre adil bir tazminat miktarı belirler.",
             "borclar", ["hüküm"]),

            ("Borç hiç veya gereği gibi ifa edilmezse borçlu, kendisine hiçbir kusurun yüklenemeyeceğini ispat etmedikçe, alacaklının bundan doğan zararını gidermekle yükümlüdür.",
             "Borç zamanında veya gereği gibi ödenmezse borçlu, kusursuz olduğunu kanıtlayamadığı sürece alacaklının uğradığı tüm zararı ödemekle yükümlüdür.",
             "borclar", ["ifa", "borçlu", "alacaklı"]),

            ("Muaccel bir borcun borçlusu, alacaklının ihtarıyla temerrüde düşer. Borcun ifa edileceği gün, birlikte belirlenmiş veya sözleşmede saklı tutulan bir hakka dayanılarak taraflardan biri tarafından usulüne uygun bir bildirimle belirlenmişse, bu günün geçmesiyle borçlu temerrüde düşmüş olur.",
             "Ödeme vakti gelen bir borcun borçlusu, alacaklının resmi uyarısıyla gecikmeye düşer. Sözleşmede ödeme günü açıkça kararlaştırılmışsa, o gün geçtiğinde borçlu uyarıya gerek kalmadan kendiliğinden temerrüde düşmüş sayılır.",
             "borclar", ["temerrüt", "borçlu", "alacaklı", "ifa"]),

            ("Kira sözleşmesi, kiraya verenin bir şeyin kullanılmasını veya kullanmayla birlikte ondan yararlanılmasını kiracıya bırakmayı, kiracının da buna karşılık kararlaştırılan kira bedelini ödemeyi üstlendiği sözleşmedir.",
             "Kira sözleşmesi; ev sahibinin mülkün kullanımını kiracıya bırakmayı, kiracının da bunun karşılığında belirlenen kira ücretini ödemeyi kabul ettiği resmi anlaşmadır.",
             "borclar", ["akdi", "edim"]),

            ("Konut ve çatılı işyeri kiralarında kiracı, belirli süreli sözleşmelerin süresinin bitiminden en az on beş gün önce bildirimde bulunmadıkça, sözleşme aynı koşullarla bir yıl için uzatılmış sayılır. Kiraya veren, sözleşme süresinin bitimine dayanarak sözleşmeyi sona erdiremez.",
             "Ev ve dükkan kiralarında kiracı, kira süresi dolmadan en az 15 gün önce çıkacağını yazılı bildirmedikçe sözleşme otomatik olarak 1 yıl uzar. Ev sahibi, sadece kira süresi bitti diye kiracıyı evden çıkaramaz.",
             "borclar", ["fesih", "ihtilaf"]),

            ("Gerek kendisine ve gerek başkasına ait bir hakka yönelmiş, gerçekleşen, gerçekleşmesi veya tekrarı muhakkak olan haksız bir saldırıyı o anda hal ve koşullara göre saldırı ile orantılı biçimde defetmek zorunluluğu ile işlenen fiillerden dolayı faile ceza verilmez.",
             "Bir kişi, kendisine veya başkasına yönelik haksız bir saldırıyı durdurmak için durumun gerektirdiği ölçüde karşı koyarsa ceza almaz. Buna meşru müdafaa hakkı denir.",
             "ceza", ["meşru müdafaa", "beraat"]),

            ("Haksız bir fiilin meydana getirdiği hiddet veya şiddetli elemin etkisi altında suç işleyen kimseye, ağırlaştırılmış müebbet hapis cezası yerine onsekiz yıldan yirmidört yıla ve müebbet hapis cezası yerine oniki yıldan veya sekiz yıldan onbeş yıla kadar hapis cezası verilir.",
             "Haksız bir eylemin yarattığı büyük öfke veya şiddetli üzüntü sebebiyle suç işleyen failin cezası indirilir. Hukukta buna haksız tahrik indirimi denir.",
             "ceza", ["hapis", "tahrik"]),

            ("Taksirle bir insanın ölümüne neden olan kişi, iki yıldan altı yıla kadar hapis cezası ile cezalandırılır. Fiil, birden fazla insanın ölümüne ya da bir veya birden fazla kişinin ölümü ile birlikte bir veya birden fazla kişinin yaralanmasına neden olmuşsa, kişi iki yıldan onbeş yıla kadar hapis cezası ile cezalandırılır.",
             "Dikkatsizlik veya tedbirsizlik sonucu bir kişinin ölümüne sebep olan kimseye 2 yıldan 6 yıla kadar cezaevi cezası verilir. Birden fazla kişinin ölümü veya yaralanması durumunda ceza 15 yıla kadar artırılır.",
             "ceza", ["taksir", "hapis"]),

            ("Bir kimseye onur, şeref ve saygınlığını rencide edebilecek nitelikte somut bir fiil veya olgu isnat eden veya sövmek suretiyle bir kimsenin onur, şeref ve saygınlığına saldıran kişi, üç aydan iki yıla kadar hapis veya adlî para cezası ile cezalandırılır.",
             "Bir kimsenin onurunu zedeleyecek asılsız iddialarda bulunan veya küfrederek saygınlığına saldıran kişi, 3 aydan 2 yıla kadar hapis veya adli para cezasıyla cezalandırılır.",
             "ceza", ["adli para cezası", "hapis"]),

            ("Herkes, haklarını kullanırken ve borçlarını yerine getirirken dürüstlük kurallarına uymak zorundadır. Bir hakkın açıkça kötüye kullanılmasını hukuk düzeni korumaz.",
             "Her birey haklarını kullanırken ve sorumluluklarını yerine getirirken dürüst davranmalıdır. Bir hakkın kötü niyetle başkasına zarar vermek için kullanılmasına yasalar izin vermez.",
             "medeni", ["dürüstlük", "hak"]),

            ("Evlilik birliği, ortak hayatı sürdürmeleri kendilerinden beklenmeyecek derecede temelinden sarsılmış olursa, eşlerden her biri boşanma davası açabilir.",
             "Eşler arasındaki evlilik ilişkisi birlikte yaşamayı imkansız hale getirecek kadar ağır şekilde bozulursa, eşlerden biri boşanma davası açma hakkına sahiptir.",
             "medeni", ["boşanma", "dava"]),

            ("Belirsiz süreli iş sözleşmelerinin feshinden önce durumun diğer tarafa bildirilmesi gerekir. Bildirim şartına uymayan taraf, bildirim süresine ilişkin ücret tutarında tazminat ödemek zorundadır.",
             "Süresi belirsiz iş sözleşmelerini bitirmeden önce diğer tarafa önceden haber verilmelidir. Bu kurala uymayan işçi veya işveren, ihbar tazminatı tutarında para ödemek zorundadır.",
             "is", ["fesih", "tazminat"]),

            ("Ayıplı mal, tüketiciye teslimi anında, taraflarca kararlaştırılmış olan örnek ya da modele uygun olmaması veya objektif olarak sahip olması gereken özellikleri taşımaması nedeniyle sözleşmeye aykırı olan maldır.",
             "Kusurlu veya bozuk mal; teslim edildiği anda sözleşmede vaat edilen özelliklere uymayan, bozuk veya standart nitelikleri taşımayan üründür.",
             "tuketici", ["ayıplı mal"]),

            ("Tüketici, on dört gün içinde herhangi bir gerekçe göstermeksizin ve cezai şart ödemeksizin sözleşmeden cayma hakkına sahiptir.",
             "Tüketici, hiçbir gerekçe belirtmeden ve herhangi bir ceza veya masraf ödemeden 14 gün içerisinde sözleşmeden veya alışverişten vazgeçebilir.",
             "tuketici", ["cayma hakkı", "cezai şart"])
        ]

        verified_records = []
        for orig, simp, cat, terms in pairs:
            r1 = atesman_readability(orig)
            r2 = atesman_readability(simp)
            gain = round(r2["score"] - r1["score"], 2)
            verified_records.append({
                "original": orig,
                "simplified": simp,
                "terms_found": terms,
                "terms_count": len(terms),
                "readability_original": r1["score"],
                "readability_simplified": r2["score"],
                "readability_gain": gain,
                "difficulty_original": r1.get("interpretation", "Çok zor"),
                "difficulty_simplified": r2.get("interpretation", "Kolay"),
                "source": "Altin Standart (Dogrulanmis Kanun Cifti)",
                "category": cat,
                "word_count": len(orig.split()),
                "pair_type": "insan_yazimi"
            })
        return verified_records


def run_collection(
    output_dir: str = "data/raw",
    limit_per_source: int = 1500,
    backup_interval: float = 5.0,
    num_workers: Optional[int] = None
):
    """Ana veri toplama, paralel isleme ve %5 dilimlerde yedekleme boru hatti."""
    backup_dir = os.path.join(output_dir, "backups")
    backup_mgr = BackupManager(backup_dir)
    workers = num_workers or cpu_count()

    logger.info("=" * 70)
    logger.info(f"HUKUKI METIN VERI TOPLAYICI BASLATILDI")
    logger.info(f"Kullanilan CPU Cekirdek Sayisi: {workers} (Multiprocessing Aktif)")
    logger.info(f"Yedekleme Araligi: Her %{backup_interval:.1f} ilerlemede bir")
    logger.info("=" * 70)

    # 1. Adim: Tum kaynaklardan ham verileri topla
    raw_documents: List[Dict[str, Any]] = []

    # Hugging Face Mevzuat
    mevzuat_docs = LegalDatasetDownloader.fetch_mevzuat_dataset(limit=limit_per_source)
    raw_documents.extend(mevzuat_docs)

    # Hugging Face Hukuk Külliyatı
    corpus_docs = LegalDatasetDownloader.fetch_corpus_dataset(limit=limit_per_source)
    raw_documents.extend(corpus_docs)

    total_docs = len(raw_documents)
    logger.info(f"[HAM VERI] Toplam {total_docs} adet ham dokuman toplandi.")
    if total_docs == 0:
        logger.error("[HATA] Hic ham veri bulunamadi!")
        return

    # Dogrulanmis Altin Standart ciftleri baslangic olarak yukle
    verified_gold = LegalDatasetDownloader.get_verified_canonical_pairs()
    processed_pairs: List[Dict[str, Any]] = list(verified_gold)
    logger.info(f"[ALTIN STANDART] {len(verified_gold)} adet dogrulanmis kanun sadelestirme cifti eklendi.")

    # 2. Adim: Multiprocessing (Tum CPU Cekirdekleri ile Paralel Isleme)
    logger.info(f"[PARALEL ISLEME] {workers} CPU cekirdegi ile temizleme, cumle bolme ve sadelestirme baslatiliyor...")

    chunk_size = max(1, int(total_docs * (backup_interval / 100.0)))
    last_backup_pct = 0.0

    start_time = time.time()

    with Pool(processes=workers) as pool:
        for i, batch_results in enumerate(pool.imap_unordered(_worker_process_single_record, raw_documents, chunksize=10), 1):
            if batch_results:
                processed_pairs.extend(batch_results)

            current_pct = (i / total_docs) * 100.0

            # Her %5 dilimde otomatik yedekleme al
            if (current_pct - last_backup_pct >= backup_interval) or (i == total_docs):
                backup_mgr.save_backup(processed_pairs, current_pct)
                last_backup_pct = current_pct

    elapsed = round(time.time() - start_time, 2)
    logger.info(f"[PARALEL ISLEME TAMAMLANDI] Sure: {elapsed} saniye | Uretilen Nitelikli Cumle Cifti: {len(processed_pairs)}")

    # 3. Adim: Tekillestirme ve Kaydetme
    os.makedirs(output_dir, exist_ok=True)
    df = pd.DataFrame(processed_pairs)
    if not df.empty:
        df = df.drop_duplicates(subset=["original"])

    # JSON Olarak Kaydet
    final_json = os.path.join(output_dir, "hukuki_veri_tamami.json")
    with open(final_json, "w", encoding="utf-8") as f:
        json.dump(df.to_dict(orient="records"), f, ensure_ascii=False, indent=2)
    logger.info(f"[KAYDEDILDI] JSON Arsivi: {final_json} ({len(df)} kayit)")

    # CSV Egitim Kumesi Olarak Kaydet
    final_csv = os.path.join(output_dir, "training_pairs.csv")
    df.to_csv(final_csv, index=False, encoding="utf-8-sig")
    logger.info(f"[KAYDEDILDI] CSV Egitim Kumesi: {final_csv} ({len(df)} kayit)")

    # Istatistik Ozeti
    logger.info("=" * 70)
    logger.info("VERI SETI ISTATISTIKLERI:")
    logger.info(f"- Toplam Benzersiz Cumle: {len(df)}")
    if not df.empty:
        logger.info(f"- Ortalama Orijinal Atesman Skoru: {df['readability_original'].mean():.2f}")
        logger.info(f"- Ortalama Sadelestirilmis Atesman Skoru: {df['readability_simplified'].mean():.2f}")
        logger.info(f"- Ortalama Okunabilirlik Artisi (+Delta): {df['readability_gain'].mean():.2f}")
    logger.info("=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Turkce Hukuki Metin Veri Toplayici")
    parser.add_argument("--output", "-o", default="data/raw", help="Cikti dizini")
    parser.add_argument("--limit", "-l", type=int, default=1500, help="Kaynak basina veri limiti")
    parser.add_argument("--interval", "-i", type=float, default=5.0, help="Yedekleme araligi (yuzde)")
    parser.add_argument("--workers", "-w", type=int, default=None, help="CPU isci sayisi (varsayilan: hepsi)")

    args = parser.parse_args()
    run_collection(
        output_dir=args.output,
        limit_per_source=args.limit,
        backup_interval=args.interval,
        num_workers=args.workers
    )
