"""V5 tekrarının sayısal sonuçlarından ayrı, kaynakla karşılaştırılmış keşif notları."""
import csv,json,re
from collections import Counter
from pathlib import Path
from scripts.sade_filtreler import kucuk

OUT=Path(__file__).resolve().parents[1]/"data/processed/e5_aday/v5_tekrar_436"
NOTLAR={
139:("biçim","Bildirim ve karara yazma geri geldi. İlk bölümde virgül farkı var, ikinci bölüm korundu. 48 numarasının işlevi doğrulanmadı."),
159:("anlam riski","Tek parça ikinci aday aralığı koruyor. Bölme sonrası Bir ilâ 202 ilâ 205 yazıldı. Başta fazladan bir sayı var."),
160:("anlam riski","Sözlü yerine özlü. Gerekli görmesi üzerine koşulu amaç gibi ifade ediliyor."),
174:("büyük ölçüde korundu","Ağırlaştırma yasağı ve iki bent var. c özgün metin, d içinde seçeneklerin ayrımı virgül kaybıyla zorlaşmış."),
219:("anlam riski","İlk bölümde geçici işçiler yerine işçiler denerek kapsam genişliyor. f bendi kaynakta bırakılmış."),
223:("anlam riski","Sorumlu olmadığı geri geldi fakat Yanılma sözcüğü Ayılma olmuş. Önemli kavram kaybı."),
230:("dil","Üç ay korunuyor. Söz konusu yerine İş konusu hatası sürüyor."),
249:("büyük ölçüde korundu","Başkan, ç ve d birlikte kaldı. Eşit sayı, en az bir hukukçu ve kıdem koşulu okunuyor."),
291:("anlam riski","Taksirle neden olma düzelmiş ancak deniz yerine iş yazılmış."),
298:("dil","İsteme hakkı ve olumsuz koşul geri geldi. Hukukkî yazımı hatalı, koşul anlatımı pürüzlü."),
314:("dil","61 ve 223 korundu. Mahkeme ile edilgen hükmedilebilir yüklemi uyumsuz. NLI da uyarıyor."),
333:("inceleme","İki aşama ve istisnalar görünür. Cümle sınırı belirsiz. Kör inceleme önerilir."),
372:("dil","Nüsha yükümlülüğü ve dönme hakkı geri geldi. Bir paket tur düzenleyicileri ifadesinde sayı uyumsuzluğu var."),
54:("anlam riski","Senedin sözcüğü Sürenin olmuş. İkinci adayda ollamaz bozuk."),
65:("anlam riski","Avalin kimin için verildiğini belirtme şartı açık kalmamış."),
71:("inceleme","İkinci aday kapsamı büyük ölçüde koruyor fakat tarihî terimler sadeleşmemiş."),
140:("büyük ölçüde korundu","Uygulanmama sonucu ve yürürlük tarihi korunuyor."),
111:("anlam riski","Salahiyetleri yerine sorumlulukları. Yetki ve sorumluluk yer değiştirmiş."),
292:("anlam riski","Haksız fiil yerine haklı fiil yazıldı. Kural işaretliyor ama uygulama gösteriyor."),
325:("anlam riski","Hak sahibi iş sahibi olmuş ve lehine ilişkisi kaybolmuş."),
355:("anlam riski","Dâhil yerine için kullanımı kapsamı amaca dönüştürüyor."),
377:("biçim","Korunan metnin yalnız tırnak biçimi değişmiş. Buna rağmen NLI uyarısı var."),
427:("anlam riski","Sözlü ve özlü karıştırılmış. Kritik ve NLI uyarıları yok.")
}


def kelime(s):
    return re.findall(r"\w+",kucuk(s))


def main():
    with (OUT/"karsilastirma_436.csv").open(encoding="utf-8-sig",newline="") as f:
        data=list(csv.DictReader(f))
    app=json.loads((OUT/"uygulama.json").read_text(encoding="utf8"))
    inceleme=[]
    sayim={}
    for grup in ["val_modern","val_eski_yeni"]:
        rows=[r for r in data if r["tur"]==grup]
        sayim[grup]={}
        for ad in ("arsiv","ham","butun","uygulama"):
            fark=[r for r in rows if kelime(r[ad])!=kelime(r["kaynak"])]
            sayim[grup][ad]=dict(sozcuk_ayni=len(rows)-len(fark),sozcuk_farkli=len(fark),
                kritik_yok=sum(r[ad+"_kritik"]=="0" for r in fark),
                iki_uyari_yok=sum(r[ad+"_risk"]=="0" for r in fark) if grup=="val_modern" else None)
    for r in data:
        n=int(r["no"])
        if r["oncelik"] or n in NOTLAR:
            if n not in NOTLAR:
                assert r["kaynak"]==r["uygulama"]
            durum,note=NOTLAR.get(n,("kaynak korundu","Özgün hüküm döndü. Eski hata sunulmuyor, sadeleştirme sağlanmadı."))
            inceleme.append(dict(no=n,oncelik=r["oncelik"],karar=durum,gozlem=note,kaynak=r["kaynak"],
                ham=r["ham"],uygulama=r["uygulama"],kritik=r["uygulama_kritik"],nli=r["uygulama_nli_risk"],
                ikinci_kabul=sum(x["yeniden_uretildi"] and not x["reason"] for x in app[str(n)]["birimler"])))
    with (OUT/"inceleme.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(inceleme[0]))
        w.writeheader()
        w.writerows(inceleme)
    (OUT/"sozcukler.json").write_text(json.dumps(sayim,indent=2),encoding="utf8")
    print(sayim)
    print(Counter(x["karar"] for x in inceleme if x["oncelik"]))
    print([x["no"] for x in inceleme if x["ikinci_kabul"]])


if __name__=="__main__":
    main()
