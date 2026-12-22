"""V5 arşivi, yeni ham üretim, yeniden deneme ve uygulama çıktılarının eşli ölçümü."""
from collections import Counter
from statistics import mean
import csv, hashlib, json, sys
from zipfile import ZipFile

from scripts.e5_v5_tekrar import D, BASE, OUT, LOG, oku, kaydet
from scripts.e5_secim import satir, NLI, puan
from scripts.e5_ciftler import MODEL
from src.uretim_koruma import riskler
from src.anlam_koruma import etiketleri_koru
from data.processed.e5_aday.pilot_analiz.analiz import metrikler

NAMES=("ileri","geri","celiski_ileri","celiski_geri")


def yaz(ad,rows):
    with (OUT/ad).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)))
        w.writeheader()
        w.writerows(rows)


def onceki_kurallar():
    # Yalnız kayıtlı V5 paketinin sabit dosyalarını yalın modül olarak yükle.
    p=D/"pilot_drive_v5/E5_pilot_veri.zip"
    with ZipFile(p) as z:
        assert {ad:hashlib.sha256(z.read(ad)).hexdigest() for ad in z.namelist()}==LOG["paket"]
    sys.path.insert(0,str(p))
    try:
        import e5_secim as once
        import uretim_koruma as u
        for mod in [once,u,once.ak,once.sf]:
            assert mod.__file__.startswith(str(p))
        return once.satir,u.riskler
    finally:
        sys.path.pop(0)


def sec(a,t):
    bir=t["ilk"]
    if not bir["neden"]:
        return etiketleri_koru(a,bir["metin"]),"ilk"
    iki=t["tekrar"]
    if not iki["neden"] and not iki["uyari"]:
        return etiketleri_koru(a,iki["metin"]),"ikinci"
    return a,"kaynak"


def hesapla(fn,r,y,eos,nli,kurallar):
    a,b=r["kaynak"],r["referans"]
    skor,kontrol=kurallar
    risk=kontrol(a,y,eos)
    veri=dict(sari=fn["sari"](a,y,b),atesman=fn["atesman"](y)-fn["atesman"](a),
              ortak=100*fn["copy_ratio"](a,y),tam=int(y==a),yari=int(len(y.split())<len(a.split())/2),
              uretim=int(bool(risk)),**{k:int(any(x.startswith(k) for x in risk))
              for k in ("tekrar","kesik","eksik","bent")})
    detay={}
    # Eski-yeni kontrol kümesinde NLI çalıştırılmaz ve seçim puanı hesaplanmaz.
    m=skor(a,y,nli if nli else (1,1,0,0),aciklama=detay,uretim_riskleri=risk)
    if not nli:
        del m["anlam"],m["nli_risk"]
    return dict(**veri,**m,**detay),m


def main():
    eski=oku(BASE/"eslesmis_436.csv")
    u=json.loads((OUT/"uretim.json").read_text(encoding="utf8"))
    app=json.loads((OUT/"uygulama.json").read_text(encoding="utf8"))
    assert len(u)==len(eski)==len(app)==436
    once=onceki_kurallar()
    simdi=(satir,riskler)
    fn=metrikler()
    cache={(r["kaynak"],r["v5"]):tuple(float(t[x]) for x in NAMES)
           for t in oku(BASE/"nli.csv") for r in [eski[int(t["no"])-1]]}
    assert len(cache)==300
    nli=NLI(MODEL)
    detay=[]
    gruplar=[]
    oncelik={r["no"]:r for r in oku(D/"pilot_inceleme_30/inceleme_30.csv")}
    puanlar={}
    metrik=[]
    for r in eski:
        i,a=r["no"],r["kaynak"]
        t=u[i]
        d=app[i]
        b=t["ilk"]
        yeni=b["metin"]
        tum,karar=sec(a,t)
        ek=any(x["ek"] for x in d["iz"])
        if not ek:
            assert tum==d["metin"],i
        row=dict(no=i,tur=r["tur"],kanun=r["kanun"],madde=r["madde"],kelime=r["kelime"],
                 oncelik=oncelik.get(i,{}).get("tur",""),kaynak=a,referans=r["referans"],
                 arsiv=r["v5"],ham=yeni,arsiv_eslesme=int(yeni==r["v5"]),token=b["token"],eos=int(b["eos"]),
                 ilk_ret=b["neden"],ikinci=t.get("tekrar",{}).get("metin",""),
                 ikinci_ret=t.get("tekrar",{}).get("neden",""),karar=karar,butun=tum,
                 bolundu=int(ek),birim=len(d["birimler"]),uygulama=d["metin"],
                 geri=sum(z["status"]=="korundu" for z in d["birimler"]),
                 yeniden=sum(z["yeniden_uretildi"] for z in d["birimler"]),
                 uyari=" | ".join(str(z["warnings"]) for z in d["birimler"] if z["warnings"]))
        for ad,metin,eos,kurallar in [
            ("arsiv",r["v5"],bool(int(r["v5_eos"])),once),
            ("arsiv_simdi",r["v5"],bool(int(r["v5_eos"])),simdi),
            ("ham_once",yeni,b["eos"],once),("ham",yeni,b["eos"],simdi),
            ("butun",tum,None,simdi),("uygulama",d["metin"],None,simdi)]:
            p=None
            if r["tur"]=="val_modern":
                if (a,metin) not in cache:
                    cache[a,metin]=nli(a,metin)
                p=cache[a,metin]
                if ad in ("ham","butun","uygulama"):
                    row.update({ad+"_"+k:v for k,v in zip(NAMES,p)})
            z,m=hesapla(fn,r,metin,eos,p,kurallar)
            if ad=="arsiv":
                assert abs(z["sari"]-float(r["v5_sari"]))<1e-6
                if p:
                    assert all(int(r["v5_"+k])==m[k] for k in ["kritik","olumsuz","sayi_sure","nli_risk"]),i
            if p:
                z["risk"]=int(bool(z["kritik"] or z["nli_risk"]))
                puanlar.setdefault(ad,[]).append(m)
            row.update({ad+"_"+k:v for k,v in z.items()})
            metrik.append(dict(no=i,kol=ad,tur=r["tur"],kelime=int(r["kelime"]),**z))
        detay.append(row)
    yaz("karsilastirma_436.csv",detay)
    secilen=[dict(**x,bulgu=oncelik[x["no"]]["bulgu"],kabul=oncelik[x["no"]]["kabul_testi"])
             for x in detay if x["no"] in oncelik]
    assert len(secilen)==30
    yaz("oncelikli_30.csv",secilen)
    yaz("olcumler.csv",metrik)
    ozet={}
    limit=json.loads((D/"deney_v3/esikler.json").read_text())
    for ad,ms in puanlar.items():
        for grup,filtre in [("hepsi",lambda x:True),("modern",lambda x:x["tur"]=="val_modern"),
                    ("eski_yeni",lambda x:x["tur"]=="val_eski_yeni"),
                    ("uzun_modern",lambda x:x["tur"]=="val_modern" and x["kelime"]>=40),
                    ("degisen_modern",lambda x:x["tur"]=="val_modern" and not x["tam"])]:
            secim=[x for x in metrik if x["kol"]==ad and filtre(x)]
            sat=dict(kol=ad,grup=grup,n=len(secim))
            for k in ("sari","atesman","ortak","tam","yari","uretim","tekrar","kesik","eksik","bent","kritik",
                      "sayi_sure","olumsuz","nli_risk","risk"):
                vals=[x[k] for x in secim if k in x]
                if len(vals)==len(secim):
                    sat[k]=round(mean(vals),4) if k in ("sari","atesman","ortak") else sum(vals)
            if grup=="modern":
                assert len(ms)==len(secim)==300
                ozet[ad]=puan(ms,mean(x["sari"] for x in secim),limit)
            gruplar.append(sat)
    yaz("gruplar.csv",gruplar)
    kaydet(OUT/"puanlar.json",ozet)
    print("Yeni NLI",len(nli.cache))
    for grup in ["val_modern","val_eski_yeni"]:
        s=[x for x in detay if x["tur"]==grup]
        print(grup,Counter(x["karar"] for x in s),{k:sum(x[k] for x in s) for k in
            ("arsiv_eslesme","eos","bolundu","geri","yeniden","uygulama_tam","uygulama_kritik")})


if __name__=="__main__":
    main()
