"""Arşivlenmiş adayları güncel kurallardan geçir. Eksik ikinci adayları V5 ile üret."""
from pathlib import Path
import csv
import json
import tempfile
from zipfile import ZipFile

from scripts.e5_v5_tekrar import OUT as OLD, D, LOG, oku, kaydet, pilot_ac, pilot_kontrol, neden
from src.anlam_koruma import kavram_riskleri, kucuk, etiketleri_koru
from src.model import LegalTextSimplifier, HybridSimplifier, _Uretim
from src.uretim_koruma import PENCERE, riskler
from scripts.e5_secim import satir, NLI
from scripts.e5_ciftler import MODEL

OUT=D/"kavram_v6"
HEDEF={"159","160","219","223","291"}


def risk(a,b):
    return " | ".join(kavram_riskleri(*(" ".join(kucuk(s).split()) for s in (a,b))))


class Tekrar(LegalTextSimplifier):
    def _adaylar(self,encoded,kaynaklar,args,pencere):
        tur="ilk" if pencere==PENCERE else "tekrar"
        eksik=[i for i,x in enumerate(kaynaklar) if (tur,x) not in self.aday]
        if eksik:
            assert tur=="tekrar"
            if self.model is True:
                yer=Path("G:/Drive'ım/hukuki_sadelestirme/e5_pilot_v5")/LOG["model"]
                assert pilot_kontrol(yer,LOG["paket"])==LOG
                self.model=pilot_ac(yer,self.tokenizer).eval()
            paket={k:v[eksik] for k,v in encoded.items()}
            adaylar=super()._adaylar(paket,[kaynaklar[i] for i in eksik],args,pencere)
            for i,t in zip(eksik,adaylar,strict=True):
                a=kaynaklar[i]
                self.aday[tur,a]=dict(ham=t.ham,neden=t.neden)
                self.yeni.append(dict(no=self.no,girdi=a,ham=t.ham,neden=t.neden))
                kaydet(OUT/"ek_uretim.json",self.yeni)
                print("Yeni aday",self.no,t.neden,flush=True)
        sonuc=[]
        for a in kaynaklar:
            x=self.aday[tur,a]
            b=x["ham"]
            eos="bitiş belirteci yok" not in x["neden"]
            ret=neden(a,b,eos)
            sonuc.append(_Uretim(a if ret else etiketleri_koru(a,b),b,ret))
            self.iz.append(dict(tur=tur,girdi=a,ham=b,neden=ret))
        return sonuc


def yaz(ad,rows):
    with (OUT/ad).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(5)
    OUT.mkdir(exist_ok=True)
    rows=oku(OLD/"karsilastirma_436.csv")
    app=json.loads((OLD/"uygulama.json").read_text(encoding="utf8"))
    dev=oku(D/"deney_v3/dogrulama.csv")
    assert len(rows)==len(dev)==len(app)==436
    m=Tekrar.__new__(Tekrar)
    m.device="cpu"
    m.is_loaded=True
    m.model=True  # Arşivde bulunmayan bir aday istenirse gerçek model yüklenir.
    with ZipFile(D/"pilot_drive_v5/E5_pilot_veri.zip") as z,tempfile.TemporaryDirectory() as tmp:
        for name in ("tokenizer_config.json","tokenizer.json"):
            (Path(tmp)/name).write_bytes(z.read(name))
        m.tokenizer=AutoTokenizer.from_pretrained(tmp,local_files_only=True,extra_special_tokens={})
    h=HybridSimplifier(simplifier=m,dictionary_helper=object())
    path=OUT/"ek_uretim.json"
    m.yeni=json.loads(path.read_text(encoding="utf8")) if path.exists() else []
    nli=NLI(MODEL)
    tum=[]
    izler={}
    for r,t in zip(rows,dev,strict=True):
        no,a,b=r["no"],r["kaynak"],r["uygulama"]
        assert a==t["original"] and b==app[no]["metin"]
        m.no=no
        m.iz=[]
        m.task_prefix=t["prefix"]
        m.aday={(x["tur"],x["girdi"]):x for x in app[no]["iz"]}
        for x in m.yeni:
            if x["no"]==no:
                m.aday["tekrar",x["girdi"]]=x
        with torch.inference_mode():
            result=h.simplify(a,batch_size=4,do_sample=False,alternatif=False,son_koruma=False,**LOG["uretim"])
        ilk=[x for x in m.iz if x["tur"]=="ilk"]
        assert len(ilk)==len(result["sentence_details"]) and sum(bool(x["neden"]) for x in ilk)==len(m.iz)-len(ilk)
        assert all(x["reason"]!="üretim hatası" for x in result["sentence_details"])
        y=result["simplified_text"]
        izler[no]=dict(iz=m.iz,birimler=result["sentence_details"])
        p=None
        if r["tur"]=="val_modern":
            p=tuple(float(r["uygulama_"+k]) for k in ("ileri","geri","celiski_ileri","celiski_geri")) if b==y else nli(a,y)
        z=satir(a,y,p or (1,1,0,0),uretim_riskleri=riskler(a,y))
        tum.append(dict(no=no,tur=r["tur"],kaynak=a,once=b,sonra=y,once_risk=risk(a,b),
                        sonra_risk=risk(a,y),referans_risk=risk(a,r["referans"]),
                        eski_kritik=r["uygulama_kritik"],yeni_kritik=z["kritik"],
                        eski_nli=r["uygulama_nli_risk"],yeni_nli=z["nli_risk"] if p else "",
                        kaynak_ayni=int(a==y),degisti=int(b!=y)))
    kaydet(OUT/"izler.json",izler)
    yaz("denetim_436.csv",tum)
    yaz("degisen.csv",[x for x in tum if x["degisti"]])
    train=oku(D/"deney_v3/egitim.csv")
    uyari=[(x["id"],v) for x in train if (v:=risk(x["original"],x["simplified"]))]
    print("Eğitim",len(train),uyari,"Referans",[(x["no"],x["referans_risk"]) for x in tum if x["referans_risk"]])
    print("Değişen",[x["no"] for x in tum if x["degisti"]])
    assert all(x["once_risk"] and x["degisti"] and not x["sonra_risk"] for x in tum if x["no"] in HEDEF)


if __name__=="__main__":
    main()
