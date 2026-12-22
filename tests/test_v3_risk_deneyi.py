"""Tanı kuralları için kurmaca örnekler. V3 cümlelerini eğitimde kullanmaz."""
import pytest
from scripts.v3_risk_deneyi import uyarilar


@pytest.mark.parametrize("kaynak, riskli, uygun, etiket", [
    ("Şikâyet üzerine incelenir.", "İncelenir.", "Şikayet edilirse incelenir.", "şikâyet koşulu"),
    ("Üye dava açabilir.", "Üye başvurabilir.", "Üye dava edebilir.", "dava açma"),
    ("Yargılamanın iadesi istenir.", "Geri verme istenir.", "Yargılamanın iadesi talep edilir.", "yargılamanın iadesi"),
    ("Kişi maliktir.", "Kişi maldır.", "Kişi malın sahibidir.", "mülkiyet"),
    ("Tebliğden itibaren iki gün içinde öder.", "İki gün içinde öder.",
     "Tebliği izleyen iki gün içinde öder.", "süre başlangıcı"),
    ("Ödenti alınır.", "Ödeme istenir.", "Aidat alınır.", "ödenti"),
    ("Sebebi sona ererse biter.", "Sona ererse biter.", "Neden ortadan kalkarsa biter.", "sebebin sona ermesi"),
    ("Beyanda bulunan dinlenir.", "Söz veren dinlenir.", "Açıklama yapan dinlenir.", "beyan ve vaat"),
    ("Sözleşmenin ifası gerekir.", "Sözleşmenin imzalanması gerekir.",
     "Sözleşmenin yerine getirilmesi gerekir.", "sözleşmenin ifası"),
    ("Hüküm verildi.", "Kural verildi.", "Karar verildi.", "yargı hükmü"),
    ("Sürece katılır.", "Sürede katılır.", "Sürece dahil olur.", "süreç ve süre"),
])
def test_karsit_cift(kaynak, riskli, uygun, etiket):
    assert uyarilar(kaynak, riskli) == [etiket]
    assert not uyarilar(kaynak, uygun)
    assert not uyarilar(kaynak, kaynak)


def test_hukum_her_zaman_karar_anlamina_gelmez():
    assert not uyarilar("Kanun hükümleri uygulanır.", "Kanun kuralları uygulanır.")
