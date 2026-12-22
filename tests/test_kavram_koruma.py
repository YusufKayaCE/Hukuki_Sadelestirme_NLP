"""Kavram kaybı ve güvenli karşılıklar. Sabit V5 karar izleri: arsiv/e5/tests/test_kavram_koruma.py"""
import pytest
from src.anlam_koruma import kavram_riskleri, kucuk


def risk(a,b):
    return list(kavram_riskleri(kucuk(a),kucuk(b)))


@pytest.mark.parametrize("a,b",[
    ("Sözlü ifade ve sözlü rapor","Sözlü ifade ve özlü rapor"),
    ("Gerekli görmesi üzerine","Gerekli görmesi için"),
    ("Gerekli görülmesi üzerine","Gerekli görülmesi amacıyla"),
    ("Geçici işçiler","Bir geçici işçiler"),
    ("Geçici işçiler gelir. Geçici işçiler gider.","İşçiler gelir. Geçici işçiler gider."),
    ("Yanılma hâli","Ayılma hâli"),
    ("10 ila 14 üncü maddeler","Bir ila 10 ila 14 üncü maddeler"),
    ("Deniz ve hava ulaşımı","Kara ve hava ulaşımı"),
])
def test_kayip(a,b):
    assert risk(a,b)


@pytest.mark.parametrize("a,b",[
    ("Sözlü bildirir.","Sözle bildirir."),
    ("Sözlük ve özlü rapor","Kısa rapor ve sözlük"),
    ("Gerekli görmesi üzerine","Gerekli görürse"),
    ("Geçici işçiler","Geçici olarak çalışan işçiler"),
    ("Yanılma nedeniyle","Yanılgı yüzünden"),
    ("Hava, deniz ve demiryolu ulaşımı","Deniz yolu, hava yolu ve demir yolu ulaşımı"),
    ("Bir ila üç yıl","1-3 yıl"),
    ("202 ilâ 205 inci madde","202-205 inci maddeler"),
])
def test_kavram_esdeger(a,b):
    assert not risk(a,b)
