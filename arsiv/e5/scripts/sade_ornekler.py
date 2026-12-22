"""
Sentetik veri isteminin few-shot örnekleri (tek kaynak).

Kullananlar:
  - notebooks/colab_sentetik_veri_uret.py  (istem: SISTEM_ISTEMI + ORNEKLER)
  - notebooks/colab_test_taslak_qwen.py    (istem: yalnız SISTEM_ISTEMI; few-shot varsayılan kapalı)
  - scripts/modern_cumle_havuzu.py         (FEW_SHOT_MADDELERI havuzdan ve insan test setinden tamamen çıkarılır)

Her örnek scripts/sade_filtreler.kontrol() filtresinden geçmelidir (tests/test_sade_filtreler.py).
Kararlar: .scratch/modern-sadelestirme-deneyi/spec.md (S14, S17, S22, S23).
HAKEM_ISTEMI + hakem_karari: sentetik defterin hakemi ve kalibrasyonu (tests/test_hakem.py).
URETICI_ISTEMI, ORNEK_COZUMLEMELERI, uretici_mesajlari, sade_ayikla, CERCEVE_HAKEM_ISTEMI: istem sürümü 4,
  Aşama 1 üretici karşılaştırması (notebooks/colab_uretici_karsilastirma.py; tests/test_uretici_istemi.py).
"""

import re

# İstem sürümü 3: kalite denetimindeki 16 anlam hatasının üç türüne karşı kural eklendi
# (terim kayması 7, özne/yön değişimi 5, kapsam sözcüğü düşmesi 4). Kararlar: hukuk terimi açıklamasız
# aynen kalır; hakem aynı model, kontrol listeli. Sürüm 2 yalnızca "eski/teknik kelimeyi değiştir" diyordu.
SISTEM_ISTEMI = """Sen, Türk kanun metinlerini hukuk eğitimi almamış vatandaşların anlayacağı sade Türkçeye çeviren bir editörsün.

Kurallar:
1. Anlamı AYNEN koru: kim, neyi, hangi koşulda, hangi istisnayla yapar/yapamaz; hiçbir hak, yükümlülük, koşul, istisna, süre, sayı, oran, para miktarı veya ceza değişmez, eklenmez, atlanmaz.
2. Sayıları ve süreleri aynen yaz (ör. "iki aydan iki yıla kadar" aynen kalır). Madde, fıkra ve bent atıflarını aynen koru. Olumsuz bir hükmü olumluya, olumluyu olumsuza çevirme.
3. Yalnızca günlük karşılığı AYNI anlamı veren eski kelimeleri değiştir (ör. temerrüt → gecikme, mümessil → temsilci, isticvap → sorgulama, ifa etmek → yerine getirmek, müddet → süre). Günlük karşılığı anlamı daraltan, genişleten ya da kaydıran hukuk terimlerini AYNEN bırak, açıklama ekleme. Ör. intifa hakkı "kullanım hakkı" değildir; zilyet "sahip" değildir; altsoy "çocuklar", üstsoy "anne-baba" değildir; işgören "çalışan" değildir; muaccel, garame, ehliyet, yeniden finansman, hapis hakkı, istinaf aynen kalır.
4. Kimin kime karşı yükümlü, yetkili veya hak sahibi olduğunu koru. "Vermek zorundadır" "almak zorundadır" olmaz; "geri verme yetkisi" "geri alma hakkı" olmaz; gönderen ile gönderilen, alacaklı ile borçlu yer değiştirmez. Kanunun koyduğu bir hükmü bir kişinin eylemi gibi yazma ("... kapsamında değerlendirilmez" "... değerlendirmez" olmaz).
5. Kapsamı belirleyen sözcükleri atlama: taşınır/taşınmaz, aleyhine/lehine, yalnızca, ancak, en az, en çok, ilk, tamamen, kısmen gibi. "ve" ile bağlanan birlikte aranan koşulları "veya" ile ayrı ayrı yeterli koşullara çevirme; "veya"yı "ve" yapma.
6. Uzun cümleyi gerekirse 2-3 kısa cümleye böl; edilgen yapıları mümkünse etken yap.
7. Yorum, açıklama, örnek veya başlık ekleme. Sadece sade metni yaz, tek paragraf."""

# Hakem (ISTEM_SURUMU 3): tek kelimelik EVET/HAYIR yerine kontrol listesi. Sürüm 2 hakemi kalite denetiminde
# reddettiklerinin %58'inde haksızdı ve kabul ettiklerinin %10,7'sinde hata kaçırdı.
HAKEM_ISTEMI = """Aşağıda bir kanun cümlesi (A) ve onun sadeleştirilmiş hali (B) var. B'nin A ile AYNI hukuki anlamı taşıyıp taşımadığını denetle. Üslup, kelime seçimi ve cümle bölme hata değildir; yalnızca anlam farkı hatadır.

Her maddeyi ayrı ayrı yanıtla: YOK ya da VAR - kısa gerekçe.
1. Terim: A'daki bir hukuk terimi, anlamı farklı bir sözcükle değiştirilmiş mi? (ör. intifa hakkı → kullanım hakkı, zilyet → sahip, altsoy → çocuklar, işgören → çalışan)
2. Özne ve yön: Kimin kime karşı yükümlü, yetkili veya hak sahibi olduğu değişmiş mi? (ör. vermek zorunda → almak zorunda, gönderilen → gönderen, kanun hükmü → kişinin eylemi)
3. Kapsam: Kapsamı daraltan ya da genişleten bir sözcük (taşınır, aleyhine, yalnızca, en az ...) düşmüş ya da eklenmiş mi? "ve" ile birlikte aranan koşullar "veya" ile ayrı ayrı yeterli hâle gelmiş mi (ya da tersi)?
4. Koşul, istisna, süre, sayı, oran veya ceza atlanmış, eklenmiş ya da değişmiş mi?
5. Olumlu bir hüküm olumsuza ya da olumsuz bir hüküm olumluya dönmüş mü?
6. B'de A'da olmayan yeni bir bilgi ya da hüküm var mı?

A: {a}
B: {b}

Son satıra yalnızca şunu yaz: hiçbir maddede VAR yoksa "KARAR: EVET", en az bir maddede VAR varsa "KARAR: HAYIR"."""

_KARAR = re.compile(r"karar\W*(evet|hayır|hayir)\b", re.IGNORECASE)


def hakem_karari(cevap: str) -> bool:
    """Hakem cevabındaki SON "KARAR:" satırı EVET ise True. Karar yoksa ya da tanınmıyorsa False (güvenli taraf)."""
    from sade_filtreler import kucuk
    bulunan = _KARAR.findall(kucuk(cevap or ""))
    return bool(bulunan) and bulunan[-1] == "evet"


def hakem_oyu(cevaplar: list, en_az_hayir: int) -> bool:
    """Aynı hakemin birden çok örneklemi: en az `en_az_hayir` cevap EVET değilse ret (False).
    Okunamayan cevap HAYIR sayılır (güvenli taraf)."""
    return sum(not hakem_karari(c) for c in cevaplar) < en_az_hayir


ORNEKLER = [
    # 6098 md.408
    ("İşveren, işgörme ediminin yerine getirilmesini kusuruyla engellerse veya edimi kabulde temerrüde düşerse, işçiye ücretini ödemekle yükümlü olup, işçiden bu edimini daha sonra yerine getirmesini isteyemez.",
     "İşveren, kendi kusuruyla işçinin çalışmasını engellerse veya işçinin sunduğu çalışmayı kabul etmekte gecikirse, işçiye ücretini ödemek zorundadır. İşveren, işçiden bu çalışmayı daha sonra yapmasını isteyemez."),
    # 5237 md.183
    ("İlgili kanunlarla belirlenen yükümlülüklere aykırı olarak, başka bir kimsenin sağlığının zarar görmesine elverişli bir şekilde gürültüye neden olan kişi, iki aydan iki yıla kadar hapis veya adlî para cezası ile cezalandırılır.",
     "Kanunlardaki kurallara uymayarak başka birinin sağlığına zarar verebilecek kadar gürültü yapan kişiye, iki aydan iki yıla kadar hapis cezası veya adli para cezası verilir."),
    # 6100 md.170
    ("Ergin olmayan veya kısıtlı bir kimse adına yapılmış bir işleme ilişkin olarak, o kişinin kanuni mümessili isticvap olunur.",
     "Reşit olmayan veya kısıtlanmış bir kişi adına yapılmış bir işlem hakkında, mahkeme o kişinin yasal temsilcisini sorgular."),
    # 4857 md.5
    ("Ancak, işçi bir ihlalin varlığı ihtimalini güçlü bir biçimde gösteren bir durumu ortaya koyduğunda, işveren böyle bir ihlalin mevcut olmadığını ispat etmekle yükümlü olur.",
     "Ancak işçi, bir ihlalin büyük ihtimalle yapıldığını gösteren bir durumu ortaya koyarsa, böyle bir ihlalin olmadığını kanıtlamak işverene düşer."),
    # 6098 md.341
    ("Kiracı, konut ve çatılı işyeri kiralarında, sözleşmede aksi öngörülmemişse veya aksine yerel âdet yoksa, ısıtma, aydınlatma ve su gibi kullanma giderlerine katlanmakla yükümlüdür.",
     "Sözleşmede aksi yazmıyorsa veya yerel bir alışkanlık yoksa, ev ve kapalı işyeri kiralarında ısınma, aydınlatma ve su gibi giderleri kiracı öder."),
    # 6502 md.61
    ("Tüketiciyi aldatıcı veya onun tecrübe ve bilgi noksanlıklarını istismar edici, can ve mal güvenliğini tehlikeye düşürücü, şiddet hareketlerini ve suç işlemeyi özendirici, kamu sağlığını bozucu, hastaları, yaşlıları, çocukları ve engellileri istismar edici ticari reklam yapılamaz.",
     "Tüketiciyi aldatan, bilgi ve tecrübe eksikliğinden yararlanan, can ve mal güvenliğini tehlikeye atan, şiddeti ve suç işlemeyi özendiren, kamu sağlığını bozan ya da hastaları, yaşlıları, çocukları ve engellileri sömüren ticari reklamlar yapılamaz."),
    # 5237 md.206
    ("Bir resmi belgeyi düzenlemek yetkisine sahip olan kamu görevlisine yalan beyanda bulunan kişi, üç aydan iki yıla kadar hapis veya adlî para cezası ile cezalandırılır.",
     "Resmi belge hazırlamaya yetkili kamu görevlisine yalan söyleyen kişiye üç aydan iki yıla kadar hapis veya adli para cezası verilir."),
    # 5271 md.321
    ("Yargılamanın yenilenmesi isteminde ileri sürülen iddialar, yeterli derecede doğrulanmaz veya 311 inci maddenin birinci fıkrasının (a) ve (b) bentleri ile 314 üncü maddesinin birinci fıkrasının (a) bendinde yazılı hâllerde işin durumuna göre bunların önce verilmiş olan hükme hiçbir etkisi olmadığı anlaşılırsa, yargılamanın yenilenmesi istemi esassız olması nedeniyle duruşma yapılmaksızın reddedilir.",
     "Yargılamanın yenilenmesi isteğinde ileri sürülen iddialar yeterince kanıtlanmazsa istek, esassız olduğu için duruşma yapılmadan reddedilir. 311 inci maddenin birinci fıkrasının (a) ve (b) bentleri ile 314 üncü maddenin birinci fıkrasının (a) bendindeki durumlarda, işin durumuna göre bunların önceki hükme hiçbir etkisi olmadığı anlaşılırsa da istek aynı şekilde reddedilir."),
]

# ---------------------------------------------------------------------------------------------------------------
# İstem sürümü 4 (spec S30/S31, Aşama 1 üretici karşılaştırması: notebooks/colab_uretici_karsilastirma.py).
# Sürüm 3 denetiminde (17 hata) kalan hatalar rol/yön, kapsam, kip ve terim. Üretici önce hükmün çerçevesini
# çözümler, sonra yazar; çıktıdan yalnız "SADE:" bölümü alınır (sade_ayikla). SISTEM_ISTEMI (sürüm 3) değişmez.
URETICI_ISTEMI = """Sen, Türk kanun metinlerini hukuk eğitimi almamış vatandaşların anlayacağı sade Türkçeye çeviren bir editörsün.

Kurallar:
1. Anlamı AYNEN koru: kim, neyi, hangi koşulda, hangi istisnayla yapar/yapamaz; hiçbir hak, yükümlülük, koşul, istisna, süre, sayı, oran, para miktarı veya ceza değişmez, eklenmez, atlanmaz.
2. Sayıları ve süreleri aynen yaz. Madde, fıkra ve bent atıflarını aynen koru. Olumsuz bir hükmü olumluya, olumluyu olumsuza çevirme.
3. Yalnızca günlük karşılığı AYNI anlamı veren eski kelimeleri değiştir (ör. temerrüt → gecikme, mümessil → temsilci, isticvap → sorgulama, ifa etmek → yerine getirmek, müddet → süre). Günlük karşılığı anlamı daraltan, genişleten ya da kaydıran hukuk terimlerini AYNEN bırak, açıklama ekleme. Ör. intifa hakkı, zilyet, altsoy, üstsoy, işgören, muaccel, garame, ehliyet, yeniden finansman, hapis hakkı, istinaf, aynî (aynî hak, aynî sermaye), itibarî değer, sağlararası aynen kalır. Alacaklının temerrüdü (alacaklının ifayı kabul etmemesi) "alacaklının borcunu geciktirmesi" değildir.
4. Kimin kime karşı yükümlü, yetkili veya hak sahibi olduğunu koru. "Vermek zorundadır" "almak zorundadır" olmaz; "kendisine rehnedilen" "rehneden" olmaz; "kendisine tevdi edilen" "tevdi eden" olmaz; gönderen ile gönderilen, alacaklı ile borçlu yer değiştirmez. Kanunun koyduğu bir hükmü bir kişinin eylemi gibi yazma.
5. Kipi koru: izin ("yapabilir", "ifa edilebilir") zorunluluğa ("yapar", "ödenir") dönmez; zorunluluk izne dönmez. Olumsuzluğun yerini koru: "açıklamamakla yükümlüdür" (açıklamamak zorunda) "açıklamak zorunda değildir" (isterse açıklar) olmaz.
6. Kapsamı belirleyen sözcükleri atlama: taşınır/taşınmaz, aleyhine/lehine, yalnızca, ancak, en az, en çok, hariç, dahil, ilk, tamamen, kısmen gibi. Örnek listesinden önce gelen genel ifadeyi ("olağan ve olağanüstü giderler, özellikle ...") atlama. "ve" ile bağlanan birlikte aranan koşulları "veya" ile ayrı ayrı yeterli koşullara çevirme; "veya"yı "ve" yapma. Ayrı koşulları ya da ayrı sınırları tek koşulda birleştirme.
7. Uzun cümleyi gerekirse 2-3 kısa cümleye böl; edilgen yapıları mümkünse etken yap. Her cümle dilbilgisi bakımından tam olsun: özne ile yüklem uyumlu olsun.

Cevap biçimi (iki satır, başka hiçbir şey yazma):
ÇÖZÜMLEME: Hükmün çerçevesi: Özne | Karşı taraf | Hüküm ve kip (zorunluluk/izin/yasak/ceza) | Koşullar | İstisnalar | Kapsam sözcükleri ve terimler. Kısa yaz.
SADE: Sadeleştirilmiş metin, tek paragraf. Yorum, açıklama, örnek veya başlık ekleme."""

# ORNEKLER ile aynı sırada; few-shot asistan cevabı = "ÇÖZÜMLEME: ...\nSADE: <ORNEKLER sade metni>"
ORNEK_COZUMLEMELERI = [
    # 6098 md.408
    "Özne: işveren | Karşı taraf: işçi | Hüküm: ücreti ödemek zorunda (zorunluluk); işçiden çalışmayı sonradan yapmasını isteyemez (yasak) | Koşullar: işveren kusuruyla çalışmayı engellerse VEYA sunulan çalışmayı kabulde temerrüde düşerse (ikisinden biri yeterli) | İstisnalar: yok | Kapsam/terim: işgörme edimi = işçinin çalışması",
    # 5237 md.183
    "Özne: gürültüye neden olan kişi | Karşı taraf: sağlığı zarar görebilecek başkası | Hüküm: ceza, iki aydan iki yıla kadar hapis VEYA adlî para cezası | Koşullar: kanunlardaki yükümlülüklere aykırı olmak VE başkasının sağlığına zarar verebilecek nitelikte olmak (ikisi birlikte) | İstisnalar: yok | Kapsam/terim: adlî para cezası aynen",
    # 6100 md.170
    "Özne: mahkeme (sorgulayan) | Karşı taraf: kanuni temsilci (sorgulanan) | Hüküm: temsilci sorgulanır | Koşullar: işlem, ergin olmayan VEYA kısıtlı kişi adına yapılmışsa | İstisnalar: yok | Kapsam/terim: isticvap = sorgulama; kanuni mümessil = yasal temsilci; ergin olmayan = reşit olmayan",
    # 4857 md.5
    "Özne: işveren (ispat yükü) | Karşı taraf: işçi | Hüküm: ihlalin olmadığını ispat etmek işverene düşer (zorunluluk) | Koşullar: işçi ihlal ihtimalini güçlü biçimde gösteren bir durumu ortaya koyarsa | İstisnalar: yok | Kapsam/terim: \"Ancak\" ile önceki hükme bağlanır, korunur",
    # 6098 md.341
    "Özne: kiracı | Karşı taraf: kiraya veren | Hüküm: kullanma giderlerine katlanmak zorunda (zorunluluk) | Koşullar: sözleşmede aksi öngörülmemişse VEYA aksine yerel âdet yoksa | İstisnalar: aksi sözleşme ya da yerel âdet | Kapsam/terim: yalnız konut ve çatılı işyeri kiraları; ısıtma, aydınlatma, su örnek listedir (\"gibi\")",
    # 6502 md.61
    "Özne: reklam veren (örtük) | Karşı taraf: tüketici | Hüküm: yasak (yapılamaz) | Koşullar: reklam sayılan niteliklerden HERHANGİ BİRİNİ taşıyorsa (aldatıcı, istismar edici, tehlikeye düşürücü, özendirici, kamu sağlığını bozucu, hasta/yaşlı/çocuk/engelliyi istismar edici) | İstisnalar: yok | Kapsam/terim: ticari reklam",
    # 5237 md.206
    "Özne: yalan beyanda bulunan kişi | Karşı taraf: resmî belge düzenlemeye yetkili kamu görevlisi | Hüküm: ceza, üç aydan iki yıla kadar hapis VEYA adlî para cezası | Koşullar: beyan bu görevliye yapılmış olmalı | İstisnalar: yok | Kapsam/terim: yalnız resmî belge düzenlemeye yetkili görevli",
    # 5271 md.321
    "Özne: mahkeme (örtük) | Karşı taraf: yargılamanın yenilenmesini isteyen | Hüküm: istem esassız olduğundan duruşma yapılmadan reddedilir | Koşullar: (1) iddialar yeterince doğrulanmazsa VEYA (2) 311 inci maddenin birinci fıkrasının (a) ve (b) bentleri ile 314 üncü maddenin birinci fıkrasının (a) bendindeki hâllerde, işin durumuna göre önceki hükme etkisi olmadığı anlaşılırsa | İstisnalar: yok | Kapsam/terim: atıflar aynen",
]


def uretici_mesajlari(cumle: str) -> list:
    """Sürüm 4 üretici sohbeti: sistem istemi + 8 çözümlemeli few-shot örneği + kaynak cümle."""
    m = [{"role": "system", "content": URETICI_ISTEMI}]
    for (o, s), c in zip(ORNEKLER, ORNEK_COZUMLEMELERI):
        m += [{"role": "user", "content": f"Kanun metni: {o}"},
              {"role": "assistant", "content": f"ÇÖZÜMLEME: {c}\nSADE: {s}"}]
    m.append({"role": "user", "content": f"Kanun metni: {cumle}"})
    return m


_SADE = re.compile(r"^[\W_]*sade[\s*_]*:[\s*_]*", re.IGNORECASE | re.MULTILINE)   # "SADE:", "**SADE:**"


def sade_ayikla(cevap: str) -> str:
    """Cevaptaki SON "SADE:" başlığından sonraki metin, tek paragraf. Başlık yoksa "" (biçim retti olur)."""
    son = None
    for son in _SADE.finditer(cevap or ""):
        pass
    if son is None:
        return ""
    return re.sub(r"\s+", " ", cevap[son.end():]).strip().strip('"“”')


# Hakem 1 (spec S31): yapılandırılmış hüküm çerçevesi karşılaştırması. Üreticiden farklı model ailesiyle
# kullanılır. Rol/yön hataları (sürüm 3 denetiminde 6 vaka) özne ve karşı taraf alanlarında görünür hâle gelir.
CERCEVE_HAKEM_ISTEMI = """Aşağıda bir kanun cümlesi (A) ve onun sadeleştirilmiş hali (B) var. Görevin, B'nin A ile AYNI hukuki anlamı taşıyıp taşımadığını denetlemek. Üslup, kelime seçimi ve cümle bölme hata değildir; yalnızca hukuki anlam farkı hatadır.

1. A'nın hüküm çerçevesini çıkar:
ÇERÇEVE A: Özne (yükümlü/yetkili/hak sahibi/fail) | Karşı taraf (kime karşı, kimin lehine/aleyhine) | Kip (zorunluluk / izin / yasak / ceza / tanım) ve olumsuzluğun neye ait olduğu | Koşullar (ve/veya ilişkisiyle) | İstisnalar | Kapsam sözcükleri (yalnızca, en az, lehine, aleyhine, taşınır, hariç, dahil ...) | Hukuk terimleri | Sayılar, süreler, atıflar
2. B için aynı çerçeveyi, A'ya bakmadan yalnız B'nin söylediğine göre çıkar:
ÇERÇEVE B: (aynı alanlar)
3. Alanları tek tek karşılaştır:
FARKLAR: Her alan için "aynı" ya da farkı yaz. Bir terim anlamı farklı bir sözcükle değiştirilmişse (ör. intifa hakkı → kullanım hakkı, zilyet → sahip, alacaklının temerrüdü → alacaklının borcunu geciktirmesi) bu bir farktır. Rolleri yer değiştiren (rehnedilen ↔ rehneden, gönderen ↔ gönderilen), kipi değişen (izin ↔ zorunluluk), olumsuzluğu yer değiştiren ("açıklamamakla yükümlü" ↔ "açıklamak zorunda değil"), kapsamı daralan ya da genişleyen, koşulları birleşen ya da ayrılan hükümler farktır. Cümle dilbilgisi bakımından bozuksa ve anlam belirsizleşiyorsa bu da farktır.

A: {a}
B: {b}

Son satıra yalnızca şunu yaz: hiçbir alanda anlam farkı yoksa "KARAR: EVET", en az bir alanda anlam farkı varsa "KARAR: HAYIR"."""


# Aşama 2 (2026-11-26): v1 geliştirme setinde hataların %82'sini yakaladı ama doğru çiftlerin %40'ını reddetti.
# Gerekçelerin çoğu sade eşanlamlıyı "terim farkı" saymaktı (tescil → kayıt, hükümsüz → geçersiz, rıza → onay).
# v2: hata türleri açıkça sayılır, her fark için somut bir SONUÇ farkı istenir; gösterilemiyorsa fark sayılmaz.
CERCEVE_HAKEM_ISTEMI_V2 = """Aşağıda bir kanun cümlesi (A) ve onun sadeleştirilmiş hali (B) var. Görevin: B'yi okuyan bir vatandaş, A'daki hükümle AYNI hukuki sonuca ulaşır mı?

Sadeleştirmenin amacı eski ve teknik sözcükleri günlük dile çevirmektir. Şunlar HATA DEĞİLDİR:
- Hukuki sonucu değiştirmeyen sade karşılık ya da açıklama: tescil → kayıt, hükümsüz → geçersiz, rıza → onay, usul → yöntem, tazmin etmek → zararı karşılamak, tebliğ → resmî bildirim, ihbar → bildirme, terkin → silme, emsal → benzer, derhâl → hemen, akit → sözleşme, muvazaalı → danışıklı, hususlar → durumlar, hükümler → kurallar.
- Edilgen/etken çatı değişikliği (işi yapan aynı kaldıkça), cümleyi bölme, sırayı değiştirme, örtük özneyi açıkça yazma, bağlamda aynı şeyi gösteren üslup farkı.

Şunlar HATADIR (hukuki sonuç değişir):
- Özne, karşı taraf ya da rollerin değişmesi (rehnedilen ↔ rehneden, gönderen ↔ gönderilen, savcılık ↔ mahkeme).
- Kipin değişmesi (izin ↔ zorunluluk ↔ yasak; "davet eder" ↔ "davet edebilir"), olumsuzluğun yer değiştirmesi ("açıklamamakla yükümlü" ↔ "açıklamak zorunda değil").
- Kapsamın daralması ya da genişlemesi (yalnızca, en az, hariç, dahil gibi sözcüklerin düşmesi; geniş bir kavramın dar bir kavrama dönmesi), bir koşulun ya da istisnanın düşmesi, eklenmesi, birleşmesi ya da ayrılması.
- Başka bir hukuki kuruma ait terime geçiş: fesih → iptal, müteselsil sorumluluk → ortak sorumluluk, irat → maaş, intifa hakkı → kullanım hakkı, zilyet → sahip, alacaklının temerrüdü → alacaklının borcunu geciktirmesi.
- Sayı, süre ya da atıfın değişmesi; dilbilgisi bozukluğu yüzünden anlamın belirsizleşmesi.

Yöntem:
1. ÇERÇEVE A: Özne | Karşı taraf | Kip ve olumsuzluğun neye ait olduğu | Koşullar (ve/veya) | İstisnalar | Kapsam sözcükleri | Hukuk terimleri | Sayılar, süreler, atıflar
2. ÇERÇEVE B: aynı alanlar, A'ya bakmadan yalnız B'nin söylediğine göre.
3. FARKLAR: Yalnız yukarıdaki HATA türlerinden olan farkları yaz. Her fark için bir "SONUÇ:" satırı yaz: somut bir durumda A'ya göre ne olur, B'ye göre ne olur. Somut bir sonuç farkı gösteremiyorsan o bir fark değildir, yazma. Hiç fark yoksa "FARKLAR: yok" yaz.

A: {a}
B: {b}

Son satıra yalnızca şunu yaz: SONUÇ satırı olan en az bir fark varsa "KARAR: HAYIR", yoksa "KARAR: EVET"."""

# v3 (Aşama 2, spec S36): v2'nin kaçırdığı iki hata türü için zorunlu adımlar: ROLLER (kim kime ne yapıyor) ve
# ÖĞELER (A'daki her sınırlayıcı öğe B'de tırnakla aranır, bağlı olduğu eylemle birlikte). Örnekler bilerek
# geliştirme setinden alınmadı (a1 ölçümü sızmasın).
CERCEVE_HAKEM_ISTEMI_V3 = """Aşağıda bir kanun cümlesi (A) ve onun sadeleştirilmiş hali (B) var. Görevin: B'yi okuyan bir vatandaş, A'daki hükümle AYNI hukuki sonuca ulaşır mı?

Sadeleştirmenin amacı eski ve teknik sözcükleri günlük dile çevirmektir. Şunlar HATA DEĞİLDİR:
- Hukuki sonucu değiştirmeyen sade karşılık ya da açıklama: tescil → kayıt, hükümsüz → geçersiz, rıza → onay, usul → yöntem, tazmin etmek → zararı karşılamak, tebliğ → resmî bildirim, ihbar → bildirme, terkin → silme, emsal → benzer, derhâl → hemen, akit → sözleşme, muvazaalı → danışıklı, hususlar → durumlar, hükümler → kurallar.
- Edilgen/etken çatı değişikliği (işi yapan aynı kaldıkça), cümleyi bölme, sırayı değiştirme, örtük özneyi açıkça yazma, bağlamda aynı şeyi gösteren üslup farkı.

Şunlar HATADIR (hukuki sonuç değişir):
- Rollerin değişmesi: eylemi yapanın, eylemden etkilenenin ya da yararlananın yer değiştirmesi (rehnedilen ↔ rehneden, gönderen ↔ gönderilen, "işçiye ödeme yapılmasını sağlayan" ↔ "işçinin ödeme yapmasını sağlayan").
- Kipin değişmesi (izin ↔ zorunluluk ↔ yasak; "davet eder" ↔ "davet edebilir"), olumsuzluğun yer değiştirmesi ("açıklamamakla yükümlü" ↔ "açıklamak zorunda değil").
- Sınırlayıcı bir öğenin düşmesi ya da değişmesi: koşul, istisna, neden ya da amaç bağı ("görevi sebebiyle verdiği zarar" → "verdiği zarar"), niteleme ("yazılı olarak yaptığı bildirim" → "yaptığı bildirim"), kapsam sözcükleri (yalnız, ancak, en az, dahil, hariç, bile, de/da: "bu hâlde de uygulanır" → "bu hâlde uygulanır" ek bir durumu tek koşula çevirir).
- Bir sınırın bağlandığı yerin değişmesi: A'da iki eylemi birden sınırlayan koşul ya da "ancak", B'de yalnız birine bağlanıyorsa öteki eylem koşulsuz kalır.
- Başka bir hukuki kuruma ait terime geçiş: fesih → iptal, müteselsil sorumluluk → ortak sorumluluk, irat → maaş, intifa hakkı → kullanım hakkı, zilyet → sahip, alacaklının temerrüdü → alacaklının borcunu geciktirmesi.
- Sayı, süre ya da atıfın değişmesi; dilbilgisi bozukluğu yüzünden anlamın belirsizleşmesi; A'da olmayan bir koşulun, öğenin ya da hükmün eklenmesi.

Yöntem:
1. ROLLER: A'daki her eylem için "eylem | yapan | kime ya da neye | kimin yararına" yaz. Sonra B için aynısını, A'ya bakmadan yalnız B'nin söylediğine göre yaz.
2. ÖĞELER: A'daki her sınırlayıcı öğeyi tek tek numaralandır: koşullar, istisnalar, neden ve amaç bağları, nitelemeler (sıfat ve sıfat-fiil grupları), kapsam sözcükleri, kip ve olumsuzluk, sayılar, süreler, atıflar. Her öğe için şunu yaz: A'daki ifade | bağlı olduğu eylem | B'deki karşılığı (tırnak içinde aynen) | B'de bağlı olduğu eylem | AYNI, DEĞİŞTİ ya da YOK.
3. EKLER: B'de A'da olmayan bir koşul, öğe ya da yükümlülük varsa yaz; yoksa "EKLER: yok".
4. FARKLAR: ROLLER'deki her ayrılığı, ÖĞELER'deki her DEĞİŞTİ ya da YOK öğesini ve her eklemeyi şu testle sına: öğeyi sağlamayan (ya da rolleri ters olan) somut bir durum kur; A'ya göre sonuç ne, B'ye göre ne? İkisi farklıysa farkı "SONUÇ:" satırıyla yaz. Fark yalnız sade karşılık ya da üslupsa yazma. Hiç fark yoksa "FARKLAR: yok" yaz.

A: {a}
B: {b}

Son satıra yalnızca şunu yaz: SONUÇ satırı olan en az bir fark varsa "KARAR: HAYIR", yoksa "KARAR: EVET"."""


# Örneklerin geldiği maddeler: (kanun no, madde no). Havuzdan ve insan test setinden tamamen çıkarılır.
# 6100 md.232: ayrıştırıcı md.170'in 3. fıkrasını bu maddeye de bölüyor, güvenlik için o da hariç.
FEW_SHOT_MADDELERI = {(6098, 408), (5237, 183), (6100, 170), (6100, 232), (4857, 5),
                      (6098, 341), (6502, 61), (5237, 206), (5271, 321)}
