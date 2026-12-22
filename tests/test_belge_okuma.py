"""Belge okuma, özgün yazım ve cümle aralıkları (src/preprocessor.py)."""
import io

import pytest

from src.preprocessor import (BelgeOkunamadi, clean_text, cumle_araliklari, normalize_legal_text, read_document,
                              satirlari_birlestir, split_sentences, yazimi_koru)

METIN = "İşçi, ücretini alamazsa çalışmaktan kaçınabilir.\n\nŞüpheli “ğ” harfini yazdı."


def yukle(ad, veri):
    """Streamlit'in arayüze verdiği gerçek dosya nesnesi."""
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
    return UploadedFile(UploadedFileRec("kimlik", ad, "", veri), None)


def docx_bayt():
    docx = pytest.importorskip("docx")
    d = docx.Document()
    d.add_paragraph("Birinci paragraf.")
    t = d.add_table(1, 2)
    t.cell(0, 0).text, t.cell(0, 1).text = "Tür", "Bedel"
    d.add_paragraph("Tablodan sonraki paragraf.")
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def pdf_bayt(satirlar=(), parola=None):
    """Yazı tipi gömülmemiş küçük PDF; her öğe bir sayfa, sayfa içinde satırlar."""
    import pypdf
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    w = pypdf.PdfWriter()
    for sayfa in satirlar or [()]:
        p = w.add_blank_page(400, 400)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"), NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        p[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        s = DecodedStreamObject()
        s.set_data(b"BT /F1 12 Tf 20 350 Td 14 TL " + b" ".join(b"(" + x.encode() + b") Tj T*" for x in sayfa) + b" ET")
        p[NameObject("/Contents")] = w._add_object(s)
    if parola:
        w.encrypt(parola, algorithm="RC4-128")
    b = io.BytesIO()
    w.write(b)
    return b.getvalue()


@pytest.mark.parametrize("kodlama", ["utf-8", "utf-8-sig", "cp1254", "utf-16", "utf-16-le"])
def test_txt_kodlamalari(kodlama, tmp_path):
    metin = METIN if kodlama.startswith("utf") else METIN.replace("\n", "\r\n")
    assert read_document(yukle("belge.txt", metin.encode(kodlama))) == METIN
    (tmp_path / "b.txt").write_bytes(metin.encode(kodlama))
    assert read_document(tmp_path / "b.txt") == METIN


def test_yukleme_ikinci_kez_okunur():
    f = yukle("belge.txt", METIN.encode())
    f.read()
    assert read_document(f) == METIN


def test_docx_tablo_yerinde_kalir():
    assert read_document(yukle("b.DOCX", docx_bayt())) == "Birinci paragraf.\n\nTür | Bedel\n\nTablodan sonraki paragraf."


def test_pdf_satir_ve_sayfa_birlesir():
    veri = pdf_bayt([("MADDE 1", "Kira bedeli her ayin", "sonunda odenir. Taraflar"), ("anlasabilir.",)])
    metin = read_document(yukle("b.pdf", veri))
    assert "her ayin sonunda odenir. Taraflar anlasabilir." in metin


@pytest.mark.parametrize("ad, veri, ileti", [
    ("b.pdf", pdf_bayt(), "taranmış"),
    ("b.pdf", pdf_bayt([("a",)], "gizli"), "parola"),
    ("b.pdf", b"bozuk", "okunamadı"),
    ("b.docx", b"bozuk", "açılamadı"),
    ("b.txt", b"  \n ", "boş"),
    ("b.rtf", b"x", "Desteklenmeyen"),
])
def test_anlasilir_hata(ad, veri, ileti):
    with pytest.raises(BelgeOkunamadi, match=ileti):
        read_document(yukle(ad, veri))


def test_satir_birlestirme():
    assert satirlari_birlestir("Kira söz-\nleşmesi yapılır\nve imzalanır.\na) Birinci bent,\nb) ikinci bent.\n\nYENİ BÖLÜM\nMetin") == (
        "Kira sözleşmesi yapılır ve imzalanır.\na) Birinci bent,\nb) ikinci bent.\n\nYENİ BÖLÜM\nMetin")


def test_ozgun_yazim_korunur():
    s = "Av. Ali, TBK. m. 315 uyarınca 100 m² taşınmazın ½ payını istedi. Bu madde 5 gün sonra uygulanır."
    assert clean_text(s) == s
    assert normalize_legal_text(s + "\n\nm.12 uygulanır.") == s + "\n\nm. 12 uygulanır."
    assert split_sentences(s) == [s[:s.index(" Bu madde")], "Bu madde 5 gün sonra uygulanır."]
    assert yazimi_koru("100 m² ve ½ pay Ayşe’nindir.", "½ yerine 1⁄2 pay ile 100 m2 Ayşe'nin değil Ayşe'nindir.") == (
        "½ yerine ½ pay ile 100 m² Ayşe'nin değil Ayşe’nindir.")


@pytest.mark.parametrize("metin, birimler", [
    ("Karar tarihi 2020. Mahkeme davayı reddetti.", 2),
    ("Uygulanacak hüküm madde 5. Taraflar itiraz edebilir.", 2),
    ("Dayanak TBK m. 5. Taraflar itiraz edebilir.", 2),
    ("Bu bir söz. Taraflar anlaştı.", 2),
    ("Defter vb. Bunlar geri verilir.", 2),
    ("Defter vb. eşya geri verilir.", 1),
    ("Ankara 3. İş Mahkemesi T.C. adına karar verdi.", 1),
    ("X San. ve Tic. Ltd. Şti. davacıdır.", 1),
    ("Mahkeme E. 2020/15, K. 2021/7 sayılı kararı 15.03.2021 günü verdi.", 1),
    ("1. Kiracı öder.\n2. Kiraya veren teslim eder.", 2),
])
def test_cumle_sayisi(metin, birimler):
    aralik = cumle_araliklari(metin)
    assert len(aralik) == birimler
    # Aralıklar metni eksiksiz kaplar: arada yalnız boşluk kalır
    kalan = list(metin)
    for a, b in aralik:
        kalan[a:b] = " " * (b - a)
    assert not "".join(kalan).strip()
