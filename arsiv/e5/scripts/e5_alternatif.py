"""Aynı V5 kararlarını alternatif seçimi açık ve kapalı olarak karşılaştır."""
import csv
import json
from scripts.e5_v5_tekrar import D, oku, kaydet
from scripts.e5_secim import satir, sf
from src.alternatif import yerel_nli, adaylar
from src.uretim_koruma import riskler
from src.model import HybridSimplifier, _Uretim

OLD=D/"kavram_v6"
OUT=D/"alternatif_v7"


class Arsiv:
    is_loaded=True

    def simplify_sentencewise(self, texts, **kwargs):
        assert texts==[x["original"] for x in self.birimler]
        return [_Uretim(x["output"],x["model_output"],x["reason"],x["yeniden_uretildi"])
                for x in self.birimler]


def main():
    OUT.mkdir(exist_ok=True)
    iz=json.loads((OLD/"izler.json").read_text(encoding="utf8"))
    rows=oku(OLD/"denetim_436.csv")
    assert len(rows)==len(iz)==436
    m=Arsiv()
    h=HybridSimplifier(simplifier=m,dictionary_helper=object())
    sonuc=[]
    detay={}
    for r in rows:
        no,a,b=r["no"],r["kaynak"],r["sonra"]
        m.birimler=iz[no]["birimler"]
        assert h.simplify(a,alternatif=False,son_koruma=False)["simplified_text"]==b
        yeni=h.simplify(a,son_koruma=False)
        y=yeni["simplified_text"]
        detay[no]=yeni["sentence_details"]
        secilen=[v for x in detay[no] for v in x.get("alternatif",[])]
        assert (b!=y)==bool(secilen)
        nli=r["yeni_nli"]
        kritik=r["yeni_kritik"]
        p=[""]*4
        if y!=b:
            assert a==b
            p=yerel_nli()(a,y)
            z=satir(a,y,p,uretim_riskleri=riskler(a,y))
            assert not z["kritik"] and not z["nli_risk"]
            kritik=str(z["kritik"])
            if r["tur"]=="val_modern":
                nli=str(z["nli_risk"])
            print(no,secilen,round(min(p[:2]),3),flush=True)
        sonuc.append(dict(no=no,tur=r["tur"],kaynak=a,once=b,sonra=y,
            durum="korundu" if any(x["status"]=="korundu" for x in m.birimler) else "ayni" if a==b else "sade",
            aday_sayisi=sum(len(list(adaylar(x["original"]))) for x in m.birimler) if a==b else 0,
            secim=" | ".join(secilen),eski_ayni=int(a==b),yeni_ayni=int(a==y),
            eski_kritik=r["yeni_kritik"],yeni_kritik=kritik,eski_nli=r["yeni_nli"],yeni_nli=nli,
            ileri=p[0],geri=p[1],celiski_ileri=p[2],celiski_geri=p[3],
            atesman_fark=round(sf.atesman(y)-sf.atesman(b),3)))
    kaydet(OUT/"izler.json",detay)
    for ad in ("denetim_436","degisen"):
        with (OUT/(ad+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(sonuc[0]))
            w.writeheader()
            w.writerows(x for x in sonuc if ad=="denetim_436" or x["secim"])


if __name__=="__main__":
    main()
