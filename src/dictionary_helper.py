"""Hukuki Metin Sadeleştirme - Hukuki Terimler Sözlüğü ve Morfolojik Eşleştirici Modülü.

Bu modül, hukuk terimlerini yükler, ön ek ağacı (Trie) yapısı kurarak metinlerdeki
hukuki terimleri hızlı bir biçimde tespit eder ve Türkçe çekim eklerini (hâl ekleri,
iyelik ekleri, çoğul ekleri, tamlayan ekleri vb.) çözümleyerek terimlerin kök halleriyle
eşleştirilmesini ve sadeleştirilmesini sağlar.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


def turkish_lower(text: str) -> str:
    """Türkçe harf kurallarına uygun olarak metni küçük harfe dönüştürür.
    
    Python standart lower() metodu büyük 'I' harfini İngilizce 'i' harfine
    çevirdiğinden, Türkçeye özgü 'I' -> 'ı' ve 'İ' -> 'i' dönüşümleri
    açık bir şekilde ele alınır.
    
    Args:
        text: Dönüştürülecek kaynak metin.
        
    Returns:
        Küçük harfe dönüştürülmüş metin.
    """
    if not text:
        return ""
    text = text.replace("İ", "i").replace("I", "ı")
    return text.lower()


def is_turkish_alnum(char: str) -> bool:
    """Karakterin Türkçe alfabe veya rakam olup olmadığını kontrol eder.
    
    Args:
        char: Denetlenecek tekil karakter.
        
    Returns:
        Karakter Türkçe harf veya rakam ise True, aksi halde False.
    """
    return char.isalnum() or char in "çÇğĞıIİöÖşŞüÜ"


# Türkçe isim çekim ekleri ve yaygın türetim ekleri için düzenli ifade deseni.
# Başında isteğe bağlı kesme işareti (' veya ’) bulunabilir.
# Sırasıyla: türetim eki (isteğe bağlı) + çoğul eki + iyelik eki + hâl eki + ek-fiil + aitlik eki
NOUN_SUFFIX_PATTERN = re.compile(
    r"^['’]?"
    r"(?:lık|lik|luk|lük|lığ|liğ|luğ|lüğ|lı|li|lu|lü|sız|siz|suz|süz)?"
    r"(?:lar|ler)?"
    r"(?:ım|im|um|üm|m|ın|in|un|ün|n|ı|i|u|ü|sı|si|su|sü|"
    r"ımız|imiz|umuz|ümüz|mız|miz|muz|müz|"
    r"ınız|iniz|unuz|ünüz|nız|niz|nuz|nüz|ları|leri)?"
    r"(?:a|e|ya|ye|na|ne|ı|i|u|ü|yı|yi|yu|yü|nı|ni|nu|nü|"
    r"da|de|ta|te|nda|nde|dan|den|tan|ten|ndan|nden|"
    r"ın|in|un|ün|nın|nin|nun|nün|la|le|yla|yle|ca|ce|ça|çe)?"
    r"(?:dır|dir|dur|dür|tır|tir|tur|tür|dı|di|du|dü|tı|ti|tu|tü|sa|se|mış|miş|muş|müş)?"
    r"(?:ki)?$",
    re.IGNORECASE,
)

# Ünlü ile başlayan ekleri tespit eden desen (ünsüz yumuşaması ve ünlü düşmesi için)
VOWEL_SUFFIX_PATTERN = re.compile(
    r"^['’]?[aeıioöuü]",
    re.IGNORECASE,
)

# Bileşik eylemler için eylem çekim ekleri deseni (örneğin 'deruhte etmek')
VERB_SUFFIX_PATTERN = re.compile(
    r"^['’]?"
    r"(?:mek|mekte|mektedir|ti|di|tü|dü|miş|müş|miştir|müştür|"
    r"en|erek|ecek|ecektir|mesi|mesine|meye|meyip|tikten|dikten)$",
    re.IGNORECASE,
)

# İsim terimini birleşik fiile çeviren yardımcı fiiller ('ifa etmek', 'tebliğ edilmek', 'icra olunmak').
# Böyle bir terim düz değiştirilirse "borcu ödeme etmezse" gibi bozuk cümleler oluşur.
AUX_VERB_FOLLOW_PATTERN = re.compile(
    r"^\s+(?:et|ed|eyle|kıl|olun)(?!ki|raf|ik|eb|in)\w*",
    re.IGNORECASE,
)


class TrieNode:
    """Trie (ön ek ağacı) düğüm sınıfı."""

    def __init__(self) -> None:
        """Trie düğümü başlatıcısı."""
        self.children: Dict[str, "TrieNode"] = {}
        # Bu düğümde sonlanan terim varyasyonlarının listesi
        self.term_entries: List[Dict[str, Any]] = []


class LegalTermTrie:
    """Hukuki terimlerin metin içerisinde hızlıca taranması için Trie yapısı."""

    def __init__(self) -> None:
        """Kök düğüm ile Trie yapısını başlatır."""
        self.root = TrieNode()

    def insert(self, phrase: str, term_data: Dict[str, Any], stem_type: str = "standard") -> None:
        """Trie içerisine bir terim kökünü veya varyasyonunu ekler.
        
        Args:
            phrase: Trie içerisine eklenecek ifade.
            term_data: Terime ait sözlük verileri (term, plain, definition, category).
            stem_type: Kökün türü ('standard', 'softened', 'contracted', 'verb').
        """
        node = self.root
        phrase_clean = turkish_lower(phrase.strip())
        for char in phrase_clean:
            if char not in node.children:
                node.children[char] = TrieNode()
            node = node.children[char]

        entry = {
            "term": term_data["term"],
            "plain": term_data["plain"],
            "definition": term_data["definition"],
            "category": term_data["category"],
            "replace": term_data.get("replace", True),
            "stem_type": stem_type,
            "stem_phrase": phrase_clean,
        }
        node.term_entries.append(entry)


class LegalDictionaryHelper:
    """Hukuki terimler sözlüğü yöneticisi ve metin analiz yardımcısı."""

    def __init__(self, dictionary_path: Optional[str | Path] = None) -> None:
        """Sözlük yardımcısını başlatır ve JSON dosyasından verileri yükler.
        
        Args:
            dictionary_path: legal_dictionary.json dosyasının yolu. Belirtilmezse
                varsayılan konumlardan otomatik olarak aranır.
                
        Raises:
            FileNotFoundError: Sözlük dosyası bulunamazsa fırlatılır.
            ValueError: Sözlük JSON formatı geçersiz ise fırlatılır.
        """
        self.dictionary_path = self._resolve_dictionary_path(dictionary_path)
        self.terms: List[Dict[str, Any]] = []
        self.terms_by_name: Dict[str, Dict[str, Any]] = {}
        self.trie = LegalTermTrie()
        self._load_and_build_index()

    def _resolve_dictionary_path(self, dictionary_path: Optional[str | Path]) -> Path:
        """Sözlük dosyasının geçerli mutlak yolunu bulur.
        
        Args:
            dictionary_path: İsteğe bağlı olarak verilen dosya yolu.
            
        Returns:
            Doğrulanmış Path nesnesi.
            
        Raises:
            FileNotFoundError: Dosya hiçbir varsayılan konumda bulunamazsa.
        """
        candidates: List[Path] = []
        if dictionary_path:
            candidates.append(Path(dictionary_path).resolve())

        # Mevcut dosyanın 1 üst dizinindeki data klasörü
        module_dir = Path(__file__).resolve().parent
        candidates.append(module_dir.parent / "data" / "legal_dictionary.json")

        # Çalışma dizini altındaki data klasörü
        candidates.append(Path.cwd() / "data" / "legal_dictionary.json")

        for candidate in candidates:
            if candidate.is_file():
                return candidate

        hata_mesaji = (
            f"Hukuki terimler sözlüğü bulunamadı. Denenen konumlar:\n"
            + "\n".join(str(c) for c in candidates)
        )
        raise FileNotFoundError(hata_mesaji)

    def _load_and_build_index(self) -> None:
        """Sözlük JSON dosyasını okur ve Trie arama ağacını oluşturur."""
        try:
            with open(self.dictionary_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError as err:
            raise ValueError(f"Sözlük JSON dosyası bozuk veya geçersiz: {err}") from err
        except OSError as err:
            raise FileNotFoundError(f"Sözlük dosyası okunamadı: {err}") from err

        if not isinstance(data, dict) or "terms" not in data or not isinstance(data["terms"], list):
            raise ValueError("Sözlük JSON formatı geçersiz. 'terms' anahtarı ve liste bekleniyor.")

        self.terms = data["terms"]

        # Bilinen ünlü düşmesi (iç ses düşmesi) gösteren hukuki terim kökleri
        unlu_dusmesi_haritasi = {
            "haciz": "hacz",
            "hüküm": "hükm",
            "keşif": "keşf",
            "vakit": "vakt",
            "akit": "akd",
            "ayıp": "ayb",
        }

        for item in self.terms:
            raw_term = item.get("term", "").strip()
            if not raw_term:
                continue

            term_lower = turkish_lower(raw_term)
            self.terms_by_name[term_lower] = item

            # 1. Standart terim hali
            self.trie.insert(term_lower, item, stem_type="standard")

            # 2. Kesme işareti varyasyonu (örn: fer'i -> feri veya defi -> def'i)
            if "'" in term_lower:
                alt_apostrophe = term_lower.replace("'", "")
                self.trie.insert(alt_apostrophe, item, stem_type="standard")
            elif term_lower == "defi":
                self.trie.insert("def'i", item, stem_type="standard")

            # 3. Bileşik eylem varyasyonu ('... etmek' kökü -> '... et' biçimi)
            if term_lower.endswith(" etmek"):
                verb_stem = term_lower[:-3]  # 'deruhte et'
                self.trie.insert(verb_stem, item, stem_type="verb")

            # 4. Ünlü düşmesi gösteren terimlerin kök varyasyonu
            for full_word, contracted in unlu_dusmesi_haritasi.items():
                if term_lower == full_word:
                    self.trie.insert(contracted, item, stem_type="contracted")
                elif term_lower.endswith(" " + full_word):
                    prefix = term_lower[: -(len(full_word))]
                    self.trie.insert(prefix + contracted, item, stem_type="contracted")

            # 5. Ünsüz yumuşaması varyasyonları (k -> ğ, p -> b, ç -> c, t -> d)
            words = term_lower.split()
            last_word = words[-1]
            softened_last = ""

            if last_word.endswith("k") and len(last_word) > 2:
                softened_last = last_word[:-1] + "ğ"
            elif last_word.endswith("p") and len(last_word) > 2:
                softened_last = last_word[:-1] + "b"
            elif last_word.endswith("ç") and len(last_word) > 2:
                softened_last = last_word[:-1] + "c"
            elif last_word in ("senet", "müddet", "taahhüt", "tespit", "temerrüt", "tediye"):
                softened_last = last_word[:-1] + "d"

            if softened_last:
                softened_phrase = " ".join(words[:-1] + [softened_last]) if len(words) > 1 else softened_last
                self.trie.insert(softened_phrase, item, stem_type="softened")

    def find_legal_terms(self, text: str) -> List[Dict[str, Any]]:
        """Verilen metindeki tüm hukuki terimleri, konumlarını ve anlamlarını tespit eder.
        
        Türkçe sondan eklemeli yapıyı (çekim ekleri) ve ses olaylarını dikkate alarak
        terimlerin ek almış hallerini de başarıyla yakalar.
        
        Args:
            text: İncelenecek hukuki metin.
            
        Returns:
            Tespit edilen terimlerin listesi. Her öğe şu anahtarları içerir:
            - term: Sözlükteki standart terim adı
            - plain: Sade Türkçe karşılığı
            - definition: Terimin açıklaması
            - category: Terimin kategorisi
            - matched_text: Metindeki orijinal ekli/eksiz ifade
            - start: Metin içerisindeki başlangıç karakter indeksi
            - end: Metin içerisindeki bitiş karakter indeksi
        """
        if not text or not text.strip():
            return []

        text_len = len(text)
        raw_matches: List[Dict[str, Any]] = []

        # 1. Kelime başlangıç noktalarını tespit et
        word_starts: List[int] = []
        for i in range(text_len):
            if is_turkish_alnum(text[i]):
                if i == 0 or not is_turkish_alnum(text[i - 1]):
                    word_starts.append(i)

        # 2. Her başlangıç noktasından itibaren Trie üzerinde arama yap
        for start_idx in word_starts:
            curr_node = self.trie.root
            idx = start_idx
            best_match_for_start: Optional[Dict[str, Any]] = None

            while idx < text_len:
                # Çoklu ardışık boşlukları atla (ilk boşluk eşleştikten sonra)
                if text[idx].isspace():
                    if idx > start_idx and text[idx - 1].isspace():
                        idx += 1
                        continue
                    char = " "
                else:
                    char = turkish_lower(text[idx])

                if char not in curr_node.children:
                    break

                curr_node = curr_node.children[char]

                # Düğümde kayıtlı terim var mı kontrol et
                if curr_node.term_entries:
                    rem_start = idx + 1
                    rem_end = rem_start

                    # Kelimenin devamındaki eki tespit et
                    while rem_end < text_len and (is_turkish_alnum(text[rem_end]) or text[rem_end] in "'’"):
                        rem_end += 1

                    remainder = turkish_lower(text[rem_start:rem_end])

                    # Ekin geçerliliğini denetle
                    for entry in curr_node.term_entries:
                        stem_type = entry["stem_type"]
                        is_valid_suffix = False

                        if remainder == "":
                            # Ek yoksa: standart veya eylem kökü doğrudan kabul edilir
                            if stem_type in ("standard", "verb"):
                                is_valid_suffix = True
                        else:
                            # Ek varsa: kök tipine göre uygun ek denetimi yapılır
                            if stem_type == "verb":
                                if VERB_SUFFIX_PATTERN.match(remainder):
                                    is_valid_suffix = True
                            elif stem_type in ("softened", "contracted"):
                                # Yumuşamış veya düşmüş kökler mutlaka ünlü ile başlayan çekim eki almalıdır
                                if VOWEL_SUFFIX_PATTERN.match(remainder) and NOUN_SUFFIX_PATTERN.match(remainder):
                                    is_valid_suffix = True
                            elif stem_type == "standard":
                                if NOUN_SUFFIX_PATTERN.match(remainder):
                                    is_valid_suffix = True

                        if is_valid_suffix:
                            match_info = {
                                "term": entry["term"],
                                "plain": entry["plain"],
                                "definition": entry["definition"],
                                "category": entry["category"],
                                "matched_text": text[start_idx:rem_end],
                                "suffix": text[rem_start:rem_end],
                                "replace": entry.get("replace", True),
                                "start": start_idx,
                                "end": rem_end,
                            }
                            # Aynı başlangıçtan daha uzun eşleşme varsa onu tercih et
                            if best_match_for_start is None or (match_info["end"] > best_match_for_start["end"]):
                                best_match_for_start = match_info

                idx += 1

            if best_match_for_start:
                raw_matches.append(best_match_for_start)

        # 3. Çakışan eşleşmeleri çözümle (En uzun ve en erken eşleşmeye öncelik ver)
        return self._resolve_overlaps(raw_matches)

    def _resolve_overlaps(self, matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Çakışan terim eşleşmelerini ayıklar; uzun ve kapsamlı eşleşmelere öncelik verir.
        
        Args:
            matches: Ham eşleşmeler listesi.
            
        Returns:
            Çakışmayan, sıralı eşleşmeler listesi.
        """
        if not matches:
            return []

        # Başlangıç indeksine göre küçükten büyüğe, uzunluğa göre büyükten küçüğe sırala
        sorted_matches = sorted(
            matches,
            key=lambda m: (m["start"], -(m["end"] - m["start"])),
        )

        resolved: List[Dict[str, Any]] = []
        for match in sorted_matches:
            if not resolved:
                resolved.append(match)
                continue

            last = resolved[-1]
            # Çakışma yoksa doğrudan ekle
            if match["start"] >= last["end"]:
                resolved.append(match)
            else:
                # Çakışma var: eğer yeni eşleşme daha uzunsa eskisini güncelle
                curr_len = match["end"] - match["start"]
                last_len = last["end"] - last["start"]
                if curr_len > last_len:
                    resolved[-1] = match

        return resolved

    def annotate_text(self, text: str, mode: str = "replace") -> str:
        """Metin içindeki hukuki terimleri tespit ederek sade karşılıklarıyla değiştirir.
        
        Args:
            text: Sadeleştirilecek orijinal hukuki metin.
            mode: Dönüştürme yöntemi:
                - 'replace': Hukuki terimi doğrudan sade karşılığıyla değiştirir (varsayılan).
                - 'bracket': Terimin hemen yanına köşeli parantez içinde sade halini ekler (örn: haciz [mala el koyma]).
                - 'bracket_selective': 'bracket' gibi, ancak günlük dilde bilinen terimleri (replace=false) atlar.
                - 'html': Arayüzlerde tooltip veya stil amaçlı <mark> HTML etiketi ile sarar.
                
        Returns:
            Sadeleştirilmiş veya ek açıklama eklenmiş metin.
        """
        if not text:
            return ""

        matches = self.find_legal_terms(text)
        if not matches:
            return text

        annotated = text
        # İndekslerin kaymaması için metin sonundan başına (sağdan sola) doğru değiştir
        for m in sorted(matches, key=lambda x: x["start"], reverse=True):
            start = m["start"]
            end = m["end"]
            plain = m["plain"]
            original = m["matched_text"]

            if mode == "bracket":
                replacement = f"{original} [{plain}]"
            elif mode == "bracket_selective":
                if not m.get("replace", True):
                    continue
                replacement = f"{original} [{plain.split(' / ')[0].strip()}]"
            elif mode == "html":
                definition = m["definition"].replace('"', '&quot;')
                replacement = (
                    f'<mark class="legal-term" data-term="{m["term"]}" '
                    f'title="{plain}: {definition}">{original} ({plain})</mark>'
                )
            elif not m.get("replace", True):
                # Günlük dilde zaten anlaşılan kelime (karar, hüküm, hapis, sanık, borçlu...):
                # değiştirilmez; açıklaması yalnızca terim listesinde gösterilir.
                continue
            elif m.get("suffix") or (
                AUX_VERB_FOLLOW_PATTERN.match(text[end:]) and not m["term"].endswith(" etmek")
            ):
                # Ek almış terim ("kararında", "borçlunun") veya birleşik fiilin isim kısmı:
                # düz değiştirme eki/fiili bozar ("borcu ödemekle yükümlü kişi temerrüde"),
                # bu yüzden terim korunur ve açıklama köşeli parantezle eklenir.
                replacement = f"{original} [{plain.split(' / ')[0].strip()}]"
            else:
                # Varsayılan: replace. "icra -> zorla tahsil etme / yerine getirme" gibi
                # alternatifli karşılıklarda cümle içine yalnızca ilk alternatif yazılır.
                replacement = plain.split(" / ")[0].strip()
                # Cümle başındaki büyük harf korunur ("Hüküm ..." -> "Mahkemenin ...")
                if original[:1].isupper() and replacement:
                    replacement = replacement[0].replace("i", "İ").upper() + replacement[1:]

            annotated = annotated[:start] + replacement + annotated[end:]

        return annotated

    def generate_glossary(self, text: str) -> List[Dict[str, Any]]:
        """Metinde geçen benzersiz hukuki terimleri ve açıklamalarını sözlük listesi olarak döner.
        
        Streamlit veya benzeri arayüzlerde kenar çubuğunda (sidebar) terim açıklamalarını
        görüntülemek için tasarlanmıştır.
        
        Args:
            text: İncelenecek metin.
            
        Returns:
            Her öğesi benzersiz bir hukuki terimi tanımlayan liste:
            [
                {
                    "term": "haciz",
                    "plain": "mala el koyma",
                    "definition": "...",
                    "category": "genel",
                    "count": 2,
                    "matched_forms": ["haciz", "hacizden"]
                },
                ...
            ]
        """
        if not text:
            return []

        matches = self.find_legal_terms(text)
        if not matches:
            return []

        glossary_map: Dict[str, Dict[str, Any]] = {}
        for m in matches:
            canonical_term = m["term"]
            if canonical_term not in glossary_map:
                glossary_map[canonical_term] = {
                    "term": m["term"],
                    "plain": m["plain"],
                    "definition": m["definition"],
                    "category": m["category"],
                    "count": 0,
                    "matched_forms": set(),
                }
            glossary_map[canonical_term]["count"] += 1
            glossary_map[canonical_term]["matched_forms"].add(m["matched_text"])

        # Küme (set) türünü sıralı listeye dönüştür ve sıklık sırasına göre diz
        result: List[Dict[str, Any]] = []
        for item in glossary_map.values():
            result.append({
                "term": item["term"],
                "plain": item["plain"],
                "definition": item["definition"],
                "category": item["category"],
                "count": item["count"],
                "matched_forms": sorted(list(item["matched_forms"])),
            })

        # Metinde en çok geçenden en aza, ardından terim adına göre alfabetik sırala
        result.sort(key=lambda x: (-x["count"], x["term"]))
        return result

    def get_term_info(self, term: str) -> Optional[Dict[str, Any]]:
        """Belirtilen hukuki terimin sözlük bilgilerini döndürür.
        
        Args:
            term: Sorgulanan terim adı.
            
        Returns:
            Terim bilgileri sözlüğü veya bulunamazsa None.
        """
        return self.terms_by_name.get(turkish_lower(term.strip()))

    def get_all_terms(self) -> List[Dict[str, Any]]:
        """Sözlükteki tüm hukuki terimlerin listesini döndürür.
        
        Returns:
            Tüm terim kayıtlarını içeren liste.
        """
        return list(self.terms)

    def get_terms_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Belirli bir kategoriye ait hukuki terimleri listeler.
        
        Args:
            category: Kategori adı (genel, sözleşme, ceza, idare, aile vb.).
            
        Returns:
            İlgili kategorideki terimlerin listesi.
        """
        cat_clean = turkish_lower(category.strip())
        return [t for t in self.terms if turkish_lower(t.get("category", "")) == cat_clean]


# Modül düzeyinde tekil (singleton) yardımcı nesne
_default_helper: Optional[LegalDictionaryHelper] = None


def get_dictionary_helper(dictionary_path: Optional[str | Path] = None) -> LegalDictionaryHelper:
    """Varsayılan LegalDictionaryHelper örneğini getirir veya yeniden yükler.
    
    Args:
        dictionary_path: İsteğe bağlı sözlük dosya yolu.
        
    Returns:
        LegalDictionaryHelper örneği.
    """
    global _default_helper
    if _default_helper is None or dictionary_path is not None:
        _default_helper = LegalDictionaryHelper(dictionary_path)
    return _default_helper


def find_legal_terms(text: str, dictionary_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Metin içerisindeki tüm hukuki terimleri tespit eder.
    
    Args:
        text: İncelenecek metin.
        dictionary_path: İsteğe bağlı sözlük dosya yolu.
        
    Returns:
        Bulunan terimlerin listesi.
    """
    helper = get_dictionary_helper(dictionary_path)
    return helper.find_legal_terms(text)


def annotate_text(text: str, mode: str = "replace", dictionary_path: Optional[str | Path] = None) -> str:
    """Metin içindeki hukuki terimleri sade karşılıklarıyla değiştirir.
    
    Args:
        text: Sadeleştirilecek metin.
        mode: Değiştirme biçimi ('replace', 'bracket', 'html').
        dictionary_path: İsteğe bağlı sözlük dosya yolu.
        
    Returns:
        Sadeleştirilmiş metin.
    """
    helper = get_dictionary_helper(dictionary_path)
    return helper.annotate_text(text, mode=mode)


def generate_glossary(text: str, dictionary_path: Optional[str | Path] = None) -> List[Dict[str, Any]]:
    """Metinde geçen benzersiz terimleri ve açıklamalarını sözlük listesi olarak döndürür.
    
    Args:
        text: İncelenecek metin.
        dictionary_path: İsteğe bağlı sözlük dosya yolu.
        
    Returns:
        Terim ve açıklama sözlüğü listesi.
    """
    helper = get_dictionary_helper(dictionary_path)
    return helper.generate_glossary(text)


# Geriye dönük uyumluluk alias'ları
def _replace_terms_bracket(self: LegalDictionaryHelper, text: str) -> str:
    """Arayüz ve hibrit sadeleştirici için güvenli mod: terimi korur, sade karşılığını
    köşeli parantezle ekler. Düz değiştirme Türkçe ekleri bozduğu için varsayılan değildir."""
    return self.annotate_text(text, mode="bracket_selective")


LegalDictionaryHelper.replace_terms = _replace_terms_bracket
LegalDictionaryHelper.find_terms = LegalDictionaryHelper.find_legal_terms
DictionaryHelper = LegalDictionaryHelper
