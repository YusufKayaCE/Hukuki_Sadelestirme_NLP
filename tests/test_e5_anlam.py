"""Yapay karşıt çiftler gerçek doğrulama veya eğitim kümelerine eklenmez."""
from types import SimpleNamespace
import json
from zipfile import ZipFile

import pytest
from src.anlam_koruma import ek_denetim
from src.model import HybridSimplifier, anlam_denetimi, anlam_uyarilari
from scripts.e5_secim import satir
from scripts.e5_pilot import BASE
from scripts.e5_pilot_drive import OUT, YOL

NLI=(.99,.99,0.,0.)


@pytest.mark.parametrize("a,b,ipucu",[
    ("Sulh tarafları bağlar.", "Suç tarafları bağlar.", "sulh"),
    ("Sulh ceza hâkimine sunulur.", "Suh ceza hâkimine sunulur.", "sulh"),
    ("Taksirle zarara neden olan kişi cezalandırılır.", "Zarara neden olan kişi cezalandırılır.", "taksir"),
    ("Kasten zarar veren sorumludur.", "Taksirle zarar veren sorumludur.", "kast"),
    ("Bilinçli taksirle işlenmiştir.", "Taksirle işlenmiştir.", "bilinçli taksir"),
    ("Özel belgede sahtecilik söz konusudur.", "Belgede sahtecilik söz konusudur.", "özel belge"),
    ("Karar kesin hüküm oluşturur.", "Karar kural oluşturur.", "kesin hüküm"),
    ("Sahteliği ispat edilirse iptal edilir.", "Sahteliği anlaşılırsa iptal edilir.", "ispat"),
    ("Dava açılır.", "Duruşma açılır.", "dava"),
    ("İlk derece mahkemesi yetkilidir.", "İkinci derece mahkemesi yetkilidir.", "sıra"),
    ("İkinci madde ve üçüncü fıkra uygulanır.", "Üçüncü madde ve ikinci fıkra uygulanır.", "sıra"),
    ("Hâkim istem hâlinde süreyi uzatır.", "Hâkim istemiyle süre uzatılır.", "taraf"),
    ("Devlet tazminatı öder.", "İşveren tazminatı öder.", "taraf"),
    ("Çocuklar hariç katılım açıktır.", "Avukatlar hariç katılım açıktır.", "istisna"),
    ("Onay verilmesi şartıyla alınır.", "Alınır.", "koşul"),
    ("Onay verilmiş olsa dahi başvurur.", "Onay verilmişse başvurur.", "koşul"),
    ("Borcu ödedi ve tutanağı imzalamadı.", "Borcu ödemedi ve tutanağı imzaladı.", "olumsuzluk"),
    ("Kiracı gelmedi.", "Kiracı geldi.", "olumsuzluk"),
    ("İşveren derhâl bildirir.", "İşveren bildirir.", "süre"),
    ("İşveren bildirir.", "İşveren derhal bildirir.", "süre"),
    ("Adlî para cezası verilir.", "İdari para cezası verilir.", "para cezası"),
    ("Suç işleyen kişi bir yıl hapis cezası alır.", "Bir yıl hapis verilir.", "yaptırım"),
    ("Şikâyet üzerine soruşturma yapılır.", "Soruşturma yapılır.", "şikâyet"),
    ("Cezada indirim yapılır.", "Ceza artırılır.", "indirim"),
    ("Cezası artırılır.", "Ceza verilir.", "artırım"),
    ("Ağırlaştırılmış müebbet hapis verilir.", "Müebbet hapis verilir.", "müebbet"),
    ("Şerh verilmekle ileri sürülebilir.", "İleri sürülebilir.", "şerh"),
    ("Oran %15 olarak belirlenir.", "Oran 15 olarak belirlenir.", "yüzde"),
    ("Liste a) kimlik, b) adres.", "Liste a) adres, b) kimlik.", "bent"),
    ("Liste a) 5 başvuru, b) 8 belge.", "Liste a) 8 başvuru, b) 5 belge.", "bent"),
])
def test_kritik_kaynak_korunur(a,b,ipucu):
    aciklama={}
    r=satir(a,b,NLI,aciklama=aciklama)
    assert r["kritik"] and not r["nli_risk"]
    assert ipucu in aciklama["kritik_neden"]
    assert anlam_denetimi(a,b)


@pytest.mark.parametrize("a,b",[
    ("Sulhun kapsamı bellidir.", "Sulha hangi konuların girdiği bellidir."),
    ("Sulh zamanında yapılır.", "Barışta yapılır."),
    ("İlk derece mahkemesi yetkilidir.", "Birinci derece mahkemesi yetkilidir."),
    ("Avukatlar hariç herkes çıkar.", "Avukatlar dışında herkes çıkar."),
    ("Anlaşamazlarsa başvururlar.", "Anlaşamazsa başvurur."),
    ("İşçinin çalışmaması hâlinde ödenir.", "İşçinin çalışmaması durumunda ödenir."),
    ("Aksini ispat etmedikçe geçerlidir.", "Tersini kanıtlamadıkça geçerlidir."),
    ("Ödenmiş olsa dahi geçerlidir.", "Ödense bile geçerlidir."),
    ("Derhâl iade edilir.", "Hemen geri verilir."),
    ("Derhal iade edilir.", "Gecikmeden iade edilir."),
    ("Koşullar saklı kalmak kaydıyla kullanılır.", "Koşullar saklı kalarak kullanılır."),
    ("Hâkim istem hâlinde karar verir.", "Talep olursa hakim karar verir."),
    ("Hapis cezası ile cezalandırılır.", "Hapisle cezalandırılır."),
    ("Belge ilam niteliğindedir.", "Belge mahkeme kararı niteliğindedir."),
    ("Müşteri talebi üzerine yapılır.", "Müşteri isteğiyle yapılır."),
    ("Yasa da uygulanır.", "Kanun da uygulanır."),
    ("Sahibi hapis hakkını kullanır.", "Sahibi hapis hakkını kullanıyor."),
    ("Bedeli iki yıla kadar öder.", "Bedeli 2 yıla dek öder."),
    ("Oran yüzde on beştir.", "Oran yüzde on beştir."),
    ("Ceza artırılır.", "Ceza yükseltilir."),
    ("Cezada indirim yapılır.", "Ceza azaltılır."),
    ("Oran yüzde 15 olur.", "Oran %15 olur."),
    ("Ekler a) ad, b) adres.", "Ekler (a) isim, (b) adres."),
])
def test_esdeger_yazim_kritik_degildir(a,b):
    assert not anlam_denetimi(a,b)
    assert not satir(a,b,NLI)["kritik"]


def test_inceleme_puani_etkilemez():
    a,b="Yazılı bildirim yapılır.","Yazlı bildirim yapılır."
    aciklama={}
    r=satir(a,b,NLI,aciklama=aciklama)
    assert not r["kritik"] and not aciklama["kritik_neden"]
    assert aciklama["inceleme"] and anlam_uyarilari(a,b)["inceleme"]
    assert not anlam_denetimi(a,b)


def test_hesaplanan_alanlar():
    assert not satir("Sulh gerçekleşir.","Suç gerçekleşir.",NLI)["terim"]
    assert not satir("Derhâl bildirir.","Bildirir.",NLI)["sayi_sure"]
    assert not satir("Taraf gelmedi.","Taraf geldi.",NLI)["kip_kapsam"]
    assert satir("Taraf gelmedi.","Taraf geldi.",NLI)["olumsuz"]
    assert not satir("Oran %15 olur.","Oran 15 olur.",NLI)["sayi_sure"]
    assert not satir("Süre üç yıla kadar uzatılır.","Süre üç yıla uzatılır.",NLI)["sayi_sure"]
    assert ek_denetim("Sulh yapılır.","Sulh yapılır.")==([],[])


def test_uygulama_kritik_ve_inceleme():
    from streamlit.testing.v1 import AppTest
    model=SimpleNamespace(is_loaded=True,simplify_sentencewise=lambda *a,**kw:["Suç gerçekleşir.","Yazlı bildirim yapılır."])
    sonuc=HybridSimplifier(simplifier=model).simplify("Sulh gerçekleşir. Yazılı bildirim yapılır.")
    ilk,ikinci=sonuc["sentence_details"]
    assert ilk["status"]=="korundu" and ilk["output"]==ilk["original"]
    assert ikinci["status"]=="sade" and ikinci["warnings"]["inceleme"]
    at=AppTest.from_file("app.py",default_timeout=30)
    for k in ("simplified_text","sentence_details"):
        at.session_state[k]=sonuc[k]
    at.session_state["is_fallback"]=False
    at.run()
    assert not at.exception
    assert any("yazılı / yazlı" in w.value for w in at.warning)
    assert any("sulh" in w.value for w in at.warning)


@pytest.mark.parametrize("tahmin",[[""],["Fazla.","Çıktı."]])
def test_bos_veya_eslesmeyen_cikti(tahmin):
    model=SimpleNamespace(is_loaded=True,simplify_sentencewise=lambda *a,**kw:tahmin)
    sonuc=HybridSimplifier(simplifier=model).simplify("Karar kesindir.")
    assert sonuc["simplified_text"]=="Karar kesindir."
    assert sonuc["sentence_details"][0]["status"]=="korundu"


def test_defterler_ve_paketler():
    assert YOL.endswith("/e5_pilot_v6")
    for dizin,ad in ((OUT,"E5_pilot"),(BASE,"E5_deney")):
        cells=json.loads((dizin/(ad+".ipynb")).read_text(encoding="utf8"))["cells"]
        assert "aciklama=notlar" in "".join(cells[6]["source"])
        assert ("e5_deney_v6" if dizin==BASE else YOL) in "".join(cells[3]["source"])
    with ZipFile(OUT/"E5_pilot_veri.zip") as z:
        for filename in ("anlam_koruma.py","e5_secim.py"):
            kaynak=BASE.parents[3]/("src" if filename=="anlam_koruma.py" else "scripts")/filename
            assert z.read(filename)==kaynak.read_bytes()
