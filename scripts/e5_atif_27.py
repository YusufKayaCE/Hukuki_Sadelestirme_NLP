"""E5 için 27 kaydın editör kararlarını yeniden uygular. Yerel NLI gerektirir."""
import csv
from scripts.e5_inceleme_225 import (oku, sha, TOKEN, Tokenizer, ONEK, koruma, karsilastir,
    bicim_ve_kural_denetle, dagilim, atesman, kopya_orani)
from scripts.e5_ciftler import MODEL
from scripts.e5_secim import NLI
from src.anlam_koruma import _atif_riskleri, kucuk, ek_denetim, sinir_yazimi, _sureler
from scripts.sade_filtreler import olumsuz
from scripts.e5_142 import OUT as OLD

OUT = OLD.parent / "deney_v3"
LISTE = OLD.parent / "atif_koruma_v6/egitim_inceleme.csv"
KARAR = [
    ["M0004","Öğrenme tarihi açıklaştırılmış. Süre, fesih ve prim farkı seçenekleri aynı."],
    ["M0163","Temyiz başa alınmış. İstinaf maddelerinin temyizde kıyasen uygulanma yönü korunuyor."],
    ["M0356","Dilekçenin verilebileceği dört seçenek aynı. İkinci temyiz sözcüğü başvurucuyu niteliyor."],
    ["M0429","Kesinleşme tarihini belirsiz bir sonralık yerine açık başlangıç olarak yazdım.","Bu durumda yargılamanın yenilenmesi için bir yıl içinde başvuru yapılabilir. Süre, Avrupa İnsan Hakları Mahkemesi kararının kesinleştiği tarihten başlar."],
    ["M0517","Her iki koşulda da iki yılı aşma ve birlikte evlât edinememeyi ispat şartı korunmuş."],
    ["M0539","Kararın ulaşması bildirim yerine kullanılmış. Bir aylık sürenin başlangıcını ve karşı tarafa bilgi verme şartını açık tuttum.","Taraflardan her biri, hakem kararının kendisine bildirildiği günden başlayarak bir ay içinde karşı tarafa da bilgi vermek şartıyla, yargılamada öne sürülmesine rağmen karara bağlanmayan konularda tamamlayıcı hakem kararı verilmesini isteyebilir."],
    ["M0556","Bunun üstünden ifadesi zarar tarihine de bağlanabilir. İki haftayı bildirime bağladım.","Ancak sigortacı ya da sigorta ettiren kişi zararı alacaklıya bildirmiş ve bildirimden itibaren iki hafta geçmişse, sigortacı tazminatı sigortalıya ödeyerek alacaklıya karşı da sorumluluktan kurtulur."],
    ["M1076","Öğrenilen günden sonra ifadesinin başlangıcı kaydırma riskini giderdim. İtirazın iki konusunu korudum.","İhtiyati tedbir kararı uygulanınca çıkarı açıkça zedelenen üçüncü kişiler de tedbiri öğrendikleri tarihten başlayarak bir hafta içinde tedbirin şartlarına ve güvenceye itiraz edebilir."],
    ["M1331","Durdurma kararının taraflara bildirimini başlangıç olarak belirttim. Ödenmemenin sonucunu korudum.","Yargılamanın durdurulduğunun taraflara bildirildiği tarihten itibaren bir ay içinde avans ödenirse yargılama sürer. Aksi hâlde tahkim yargılaması biter."],
    ["M1488","Süreyi üçüncü ilandan başlattım. Alacakların ödenmesi ve güvence altına alınması seçeneklerini ayırdım.","İlanda alacaklılara şu bilgi verilir. Türkiye Ticaret Sicili Gazetesindeki üçüncü ilandan itibaren iki ay içinde alacaklarını bildirip bunların ödenmesini veya güvence altına alınmasını isteyebilirler."],
    ["M1507","İstisna ayrı cümleye alınmış. Kanun, madde ve fıkra sırası kendi içinde doğru. İlk derece ifadesi ayrı bir mahkeme niteliği."],
    ["M1825","Öğrenme tarihini ve tereke alacaklısı sıfatını açıkça korudum.","Mirasçılar ve tereke alacaklıları, tasfiye memurunun yaptığı ya da planladığı işlemleri öğrendikleri tarihten itibaren yedi gün içinde sulh mahkemesine yazılı olarak şikâyette bulunabilir."],
    ["M1921","Birden çoksa ile birden fazla ise aynı eşiği bildiriyor. Mahkemenin iki seçeneği korunmuş."],
    ["M2081","Öznesiz başlangıcı giderdim. Promosyon süresini her yayın aralığının üst sınırına bağladım.","Bu sınırlar, süreli yayının birden çok sayısını satın almayı gerektiren ve belli bir döneme yayılan promosyonlar için geçerlidir. Promosyon süresi günlük yayınlarda yetmiş beş günü, haftalık yayınlarda on sekiz haftayı, daha uzun aralıklı yayınlarda ise on iki ayı geçemez."],
    ["M1007","Dakikadan az olmamak üzere ifadesinin karşılığı en az. Aylık yükümlülük ve saat aralığı aynı."],
    ["M1008","Bir günlük sınırın her defasında uygulandığını açık ettim. Üç günlük süreyi ve savcının yazılı emir yetkisini korudum.","Toplu işlenen suçlarda delil toplamak güçse veya şüpheli sayısı fazlaysa Cumhuriyet savcısı gözaltı süresini uzatmak için yazılı emir verebilir. Süre, her defasında bir günü geçmemek üzere üç gün süreyle uzatılabilir."],
    ["M2003","Başvuru zamanı, bir defaya özgü olma, cevap süresinin bitiminde başlama ve iki haftalık üst sınır aynı."],
    ["M2457","Yayımından üç ay sonra ifadesinde olay ve zaman yönü korunmuş. İki bent ve son tarih aynı."],
    ["E5N_F7DEF3C8A814","İşyerinde geçen süreleri sadece çalışılan süreler gibi göstermemek için kaynak kapsamını geri getirdim.","İşçinin altı aylık kıdemi hesaplanırken aynı işverenin tek bir işyerinde ya da farklı işyerlerinde geçen süreler toplanır."],
    ["E5N_8B5633E159B5","1475 inci maddeye uygun bildirim ile sigortacının cevabı ayrı. Başlangıç olayı, beş gün ve dördüncü fıkra korunmuş."],
    ["E5N_3F3BEB95E898","Yazsa bile sözü kanundaki koşulu genelleştirebilir. Yargıtay atfını, görev alanını ve nihai karar şartını birlikte korudum.","İlk derece mahkemelerinin başka kanunlarda temyiz edilebileceği veya Yargıtaya başvurulabileceği belirtilen dava ve işlerdeki nihai kararlarına karşı, bu dava ve işler bölge adliye mahkemelerinin görevine giriyorsa bölge adliye mahkemelerine başvurulabilir."],
    ["E5N_34D069298CD0","Birden fazlaysa koşulu ikinci cümlede korunuyor. En az bir yetkiliye bildirim şartı aynı."],
    ["E5N_554F98BD8982","Sonraki yedi gün ifadesi yerine süreyi ret sebebinin öğrenilmesinden başlattım.","Ancak ret nedeninin öğrenildiği günden itibaren yedi gün içinde bu talebi yapmak gerekir."],
    ["E5N_F977ED093B1B","Başkan ve üyelerin kendileri listeden düşmüş. Kanunen aynı konumda olanları da korudum ve ilk derece sıfatını iki gruba bağladım.","Devlete karşı açılan tazminat davası, ilk derece ve bölge adliye mahkemesi hâkimlerinin fiil ve kararları için Yargıtayın ilgili hukuk dairesinde görülür. Yargıtay Başkan ve üyeleri ile kanunen onlarla aynı konumda olanların fiil ve kararları için ise Yargıtay Dördüncü Hukuk Dairesinde görülür. Davaya bakan daire ilk derece mahkemesi sıfatıyla hareket eder."],
    ["E5N_DD514D1EE52B","Kurallar yerine yükümlülükleri ve geçici muafiyetin yalnız bazı yükümlülüklere ilişkin olduğunu geri getirdim.","Hâkim, Cumhuriyet savcısının isteği üzerine adlî kontroldeki şüpheliye bir veya birden çok yeni yükümlülük koyabilir. Mevcut yükümlülükleri tamamen veya kısmen kaldırabilir, değiştirebilir ya da şüpheliyi bunlardan bazılarına uymaktan geçici olarak muaf tutabilir."],
    ["E5N_0D67B6D62196","Birkaç ifadesi sayı bakımından daraltıcı okunabilir. Taksit sayısını açık uçlu bıraktım.","Tüketici, vadesi henüz gelmeyen bir ya da birden çok taksiti ödeyebilir. Kredi borcunun tümünü de erken ödeyebilir."],
    ["E5N_065B97D50C00","Tek hakem ile çok hakem ayrımı, iki ayrı başlangıç tarihi ve aksine anlaşma olanağı korunmuş."],
]


def yaz(ad, rows):
    with (OUT / ad).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    assert sha(OLD/"egitim.csv")=="146c4e8f15edb8bd9a2388a00678d43c2df07827e89e3605c394212361dfadac"
    veri = oku(OLD/"egitim.csv")
    d = {x["id"]: x for x in veri}
    audit = {x["id"]:x for x in oku(OLD/"egitim_nli.csv")}
    eski = oku(LISTE)
    assert len(KARAR)==len(eski)==27 and [x[0] for x in KARAR]==[x["id"] for x in eski]
    OUT.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()
    model = NLI(MODEL)
    kararlar = []
    for (i,note,*new),r in zip(KARAR,eski):
        a,b=r["kaynak"],r["hedef"]
        assert (a,b)==(d[i]["original"],d[i]["simplified"])
        h = new[0] if new else b
        if new:
            d[i].update(simplified=h,duzeltildi="1")
            audit[i].update(zip(("ileri","geri","celiski_kh","celiski_hk"),model(a,h)))
        q=audit[i]
        p=dict(kaynak_hedef=q['ileri'],hedef_kaynak=q['geri'],celiski_kh=q['celiski_kh'],celiski_hk=q['celiski_hk'])
        e,u=bicim_ve_kural_denetle(a,h,p,len(tok.encode(ONEK+a).ids),len(tok.encode(h).ids))
        risk = list(_atif_riskleri(kucuk(a),kucuk(h)))
        ek = ek_denetim(a,h)[0]
        # Eski filtre "az olmamak üzere" kalıbını bağımsız olumsuzluk sayar.
        # Tam ölçü ve eşik eşleşmeden bu farkı eşdeğer kabul etme.
        norm = ""
        if e == ["olumsuzluk"] and not (risk or ek):
            x,y = sinir_yazimi(kucuk(a)),sinir_yazimi(kucuk(h))
            if ((x!=kucuk(a) or y!=kucuk(h)) and olumsuz(x)==olumsuz(y)
                    and _sureler(x) and _sureler(x)==_sureler(y)):
                norm = "Sınır eşdeğerliği doğrulandı. Eski olumsuzluk sayacı farklı."
                e.remove("olumsuzluk")
        kararlar.append(dict(id=i,kanun=d[i]["kanun"],madde=d[i]["madde"],kaynak=a,once=b,sonra=h,
            karar="düzeltildi" if new else "korundu",gerekce=note,onceki_uyari=r["neden"],
            atif=" | ".join(risk),egitim=" | ".join(e+u),ek=" | ".join(ek),esdegerlik=norm,
            okuma=round(atesman(h)-atesman(a),2),ortusme=round(kopya_orani(a,h),3),**p))
        if e or u or risk or ek:
            print(i, e+u, risk, ek, min(float(q["ileri"]),float(q["geri"])),round(kopya_orani(a,h),3))
    yaz("kararlar.csv",kararlar)
    print("Değişen",sum(bool(len(x)>2) for x in KARAR))
    if any(x["egitim"] or x["atif"] or x["ek"] for x in kararlar):
        raise ValueError("Denetim tamamlanmadan paketlenemez")
    dev=OLD/"dogrulama.csv"
    es=karsilastir(veri,oku(dev),koruma()[1])
    assert {(x['tur'],x['id'],x['diger']) for x in es}<={('yakın','M0989/original','M0138/original'),('yakın','M1658/original','M1118/original')},es
    assert all(min(float(x["ileri"]),float(x["geri"]))>=.25 and max(float(x["celiski_kh"]),float(x["celiski_hk"]))<.15 for x in audit.values())
    for ad in ["dogrulama.csv","esikler.json"]:
        (OUT/ad).write_bytes((OLD/ad).read_bytes())
    yaz("egitim.csv",veri)
    yaz("egitim_nli.csv",[audit[x["id"]] for x in veri])
    yaz("dagilim.csv",dagilim(veri))
    print("Eğitim",len(veri),sha(OUT/"egitim.csv"))


if __name__=="__main__":
    main()
