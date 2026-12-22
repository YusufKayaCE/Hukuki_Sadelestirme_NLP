"""V7 ile son koruma karşılaştırması. İnceleme notları seçimde kullanılmaz."""
import json
import csv
from collections import Counter
from scripts.e5_alternatif import D, Arsiv, HybridSimplifier, oku, kaydet, yerel_nli, satir, riskler
from src.son_koruma import riskler as son
OUT=D/"inceleme_v8"


def kararlar(ad):
    sonuc={}
    for s in (OUT/ad).read_text(encoding="utf8").splitlines():
        no,tur,neden,*ek=s.split("|")
        assert no not in sonuc and len(ek)==int(tur!="yanlış alarm")
        sonuc[no]=(tur,neden,ek)
    return sonuc


def yaz(ad,rows):
    with (OUT/ad).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    iz=json.loads((D/"kavram_v6/izler.json").read_text(encoding="utf8"))
    rows=oku(D/"alternatif_v7/denetim_436.csv")
    hedef=kararlar("kararlar.txt")
    ek=kararlar("ek.txt")
    assert len(rows)==len(iz)==436
    assert set(hedef)=={r["no"] for r in rows if "1" in (r["yeni_nli"],r["yeni_kritik"])}
    yorum={**hedef,**ek}
    m=Arsiv()
    h=HybridSimplifier(simplifier=m,dictionary_helper=object())
    tum=[]
    detay={}
    for r in rows:
        no,a,b=r["no"],r["kaynak"],r["sonra"]
        m.birimler=iz[no]["birimler"]
        assert h.simplify(a,son_koruma=False)["simplified_text"]==b
        u=h.simplify(a)
        y=u["simplified_text"]
        detay[no]=u["sentence_details"]
        assert not son(a,y),no
        k,n=r["yeni_kritik"],r["yeni_nli"]
        p=[""]*4
        if b!=y:
            p=yerel_nli()(a,y)
            z=satir(a,y,p,uretim_riskleri=riskler(a,y))
            k=z["kritik"]
            n=z["nli_risk"] if r["tur"]=="val_modern" else ""
            print(no,"kaynak" if a==y else [d.get("alternatif") for d in detay[no]],k,n,flush=True)
        tur,neden,deg=yorum.get(no,("","",[]))
        oneri=""
        if deg:
            eski,yeni=deg[0].split(">")
            assert a.count(eski)==1,(no,eski)
            oneri=a.replace(eski,yeni)
        tum.append(dict(no=no,grup=r["tur"],sinif=tur,gerekce=neden,kaynak=a,once=b,
            uygulama=y,editor_onerisi=oneri,bulgu=" | ".join(son(a,b)),once_kritik=r["yeni_kritik"],
            sonra_kritik=k,once_nli=r["yeni_nli"],sonra_nli=n,degisti=int(b!=y),
            once_ayni=int(a==b),sonra_ayni=int(a==y),ileri=p[0],geri=p[1],
            celiski_ileri=p[2],celiski_geri=p[3]))
    yaz("denetim_436.csv",tum)
    yaz("inceleme_56.csv",[x for x in tum if x["no"] in hedef])
    yaz("ek_6.csv",[x for x in tum if x["no"] in ek])
    kaydet(OUT/"izler.json",detay)
    print(Counter(x["sinif"] for x in tum if x["no"] in hedef))
    print(Counter(x["sinif"] for x in tum if x["once_nli"]=="1"))


if __name__=="__main__":
    main()
