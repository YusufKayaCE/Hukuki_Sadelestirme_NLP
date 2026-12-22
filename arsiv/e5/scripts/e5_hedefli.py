"""V3 verisini değiştirmeden hedefli E5 deney paketi üretir."""
import csv, json, shutil, hashlib
from scripts.e5_incele import maddeler
from tokenizers import Tokenizer
from scripts.e5_genisletme_kaynak import (GEN_DIR, anahtar, ngrams_3, yakin_kopya_bul,
    korunan_ve_mevcut_indeksle, ONEK, TOKEN)
from scripts.e5_genisletme_dogrula import bicim_ve_kural_denetle
from scripts.e5_ornek200 import oku
from scripts.e5_secim import NLI, satir
from scripts.e5_ciftler import MODEL
from scripts.sade_filtreler import atesman,kopya_orani
from src.son_koruma import riskler
from src.model import anlam_denetimi,anlam_uyarilari
from scripts.e5_deney_paket import main as paket

BASE=GEN_DIR.parent/"deney_v3"
OUT=BASE.parent/"deney_v4"
PKEY=("ileri","geri","celiski_kh","celiski_hk")


def yaz(ad,rows,out=OUT):
    with (out/ad).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ozet(s):
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    sec={}
    for f in sorted(OUT.glob("tur*.txt")):
        for line in f.read_text(encoding="utf8").splitlines():
            no,grup,b=line.split("|")
            sec[no]=(grup,b,f.stem)
    olustur(BASE,OUT,sec,2970,"hedefli_v4_llm")


def olustur(base,out,sec,beklenen,etiket):
    eski=oku(base/"egitim.csv")
    dev=oku(base/"dogrulama.csv")
    havuz=oku(GEN_DIR/"inceleme.csv")
    kaynak={x["id"]:(i,x) for i,x in enumerate(havuz)}
    assert len(eski)==beklenen and len(dev)==436 and len(kaynak)==217
    model=NLI(MODEL)
    t=Tokenizer.from_file(str(TOKEN))
    t.no_padding()
    t.no_truncation()
    cache=out/"nli_cache.json"
    puan=json.loads(cache.read_text(encoding="utf8")) if cache.exists() else {}
    kelime,madde,karantina,_,_,_,_=korunan_ve_mevcut_indeksle()
    sabit=set(kelime)|set(karantina)
    for r in eski+dev:
        sabit.update(anahtar(r[k]) for k in ("original","simplified"))
    for r in dev:
        for key in maddeler(r):
            madde[key].add("dev")
    for r in oku(base.parent/"inceleme_v8/denetim_436.csv"):
        if r["sinif"]:
            sabit.update(anahtar(r[k]) for k in ("kaynak","once","uygulama","editor_onerisi") if r[k])
    refs=[("sabit",s,ngrams_3(s),s) for s in sorted(sabit) if s]
    denetim=[]
    yeni=[]
    skor=oku(base/"egitim_nli.csv")
    assert [r["id"] for r in skor]==[r["id"] for r in eski]
    for no,(grup,b,tur) in sec.items():
        i,r=kaynak[no]
        a=r["original"]
        h=ozet(a+"\0"+b)
        if h not in puan:
            puan[h]=model(a,b)
            cache.write_text(json.dumps(puan,indent=1),encoding="utf8")
        p=puan[h]
        u,v=[len(t.encode(s).ids) for s in (ONEK+a,b)]
        e,w=bicim_ve_kural_denetle(a,b,dict(zip(("kaynak_hedef","hedef_kaynak","celiski_kh","celiski_hk"),p)),u,v)
        hata=e+w+riskler(a,b)
        if anlam_denetimi(a,b):hata.append(anlam_denetimi(a,b))
        if anlam_uyarilari(a,b):hata.append(str(anlam_uyarilari(a,b)))
        z=satir(a,b,p)
        if z["kritik"] or z["nli_risk"]:hata.append("E5")
        if (r["kanun"],r["madde"]) in madde:hata.append("korunan madde")
        for s in (a,b):
            if anahtar(s) in sabit or yakin_kopya_bul(s,ngrams_3(s),anahtar(s),refs):
                hata.append("çakışma")
        d=dict(id=no,indeks=i,tur=tur,hedef=grup,kanun=r["kanun"],madde=r["madde"],
               karar="ayır" if hata else "kabul",neden=" | ".join(dict.fromkeys(hata)),
               tok_a=u,tok_b=v,atesman=round(atesman(b)-atesman(a),3),kopya=round(kopya_orani(a,b),5),
               **dict(zip(PKEY,p)),original=a,simplified=b)
        denetim.append(d)
        print(i,d["neden"] or "OK",flush=True)
        if hata:continue
        yeni.append(dict(id=no,original=a,simplified=b,prefix=ONEK,kanun=r["kanun"],madde=r["madde"],
                         kume="egitim",source=etiket,kaynak_turu="sentetik_modern",duzeltildi=1))
        skor.append(dict(id=no,**dict(zip(PKEY,p))))
        for s in (a,b):
            sabit.add(anahtar(s))
            refs.append((no,s,ngrams_3(s),anahtar(s)))
    yaz("denetim.csv",denetim,out)
    assert yeni and len(set(r["id"] for r in eski+yeni))==len(eski+yeni)
    yaz("yeni.csv",yeni,out)
    yaz("egitim.csv",eski+yeni,out)
    yaz("egitim_nli.csv",skor,out)
    for ad in ("dogrulama.csv","esikler.json"):
        shutil.copyfile(base/ad,out/ad)
    paket(out)
    print("Toplam",len(eski)+len(yeni))


if __name__=="__main__":
    main()
