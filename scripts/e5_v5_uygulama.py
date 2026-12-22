"""Aynı V5 ile gerçek uygulama akışı. İlk ve ikinci üretimler birebir girdide yeniden kullanılır."""
from pathlib import Path
from zipfile import ZipFile
import json, tempfile
from scripts.e5_v5_tekrar import OUT, BASE, D, LOG, oku, kaydet, pilot_ac, pilot_kontrol, neden
from src.model import LegalTextSimplifier, HybridSimplifier, _Uretim
from src.anlam_koruma import etiketleri_koru
from src.uretim_koruma import PENCERE


class Izle(LegalTextSimplifier):
    def _adaylar(self, encoded, kaynaklar, args, pencere):
        tur = "ilk" if pencere==PENCERE else "tekrar"
        if kaynaklar==[self.kaynak]:
            r=self.uretim[tur]
            a,b=self.kaynak,r["metin"]
            assert neden(a,b,r["eos"])==r["neden"]
            sonuc=[_Uretim(a if r["neden"] else etiketleri_koru(a,b),b,r["neden"])]
        else:
            sonuc=super()._adaylar(encoded,kaynaklar,args,pencere)
        for a,x in zip(kaynaklar,sonuc,strict=True):
            self.iz.append(dict(tur=tur,girdi=a,ham=x.ham,neden=x.neden,ek=int(a!=self.kaynak)))
        return sonuc


def main():
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(5)
    veri=oku(D/"deney_v3/dogrulama.csv")
    ham=json.loads((OUT/"uretim.json").read_text(encoding="utf8"))
    assert len(ham)==len(veri)==436 and all(bool(x["ilk"]["neden"])==("tekrar" in x) for x in ham.values())
    yer=Path("G:/Drive'ım/hukuki_sadelestirme/e5_pilot_v5")/LOG["model"]
    assert pilot_kontrol(yer,LOG["paket"])==LOG
    m=Izle.__new__(Izle)
    with ZipFile(D/"pilot_drive_v5/E5_pilot_veri.zip") as z,tempfile.TemporaryDirectory() as t:
        for ad in ["tokenizer_config.json","tokenizer.json"]:
            (Path(t)/ad).write_bytes(z.read(ad))
        m.tokenizer=AutoTokenizer.from_pretrained(t,local_files_only=True,extra_special_tokens={})
    m.device="cpu"
    m.model=pilot_ac(yer,m.tokenizer).eval()
    m.is_loaded=True
    h=HybridSimplifier(simplifier=m,dictionary_helper=object())
    p=OUT/"uygulama.json"
    rows=json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
    for j,r in enumerate(veri,1):
        i=str(j)
        if i in rows:
            continue
        m.kaynak=r["original"]
        m.task_prefix=r["prefix"]
        m.uretim=ham[i]
        m.iz=[]
        with torch.inference_mode():
            y=h.simplify(m.kaynak,batch_size=4,do_sample=False,alternatif=False,son_koruma=False,**LOG["uretim"])
        parca=y["sentence_details"]
        assert all(x["reason"]!="üretim hatası" for x in parca)
        assert len([x for x in m.iz if x["tur"]=="ilk"])==len(parca)
        assert sum(x["tur"]=="tekrar" for x in m.iz)==sum(bool(x["neden"]) for x in m.iz if x["tur"]=="ilk")
        rows[i]=dict(metin=y["simplified_text"],birimler=parca,iz=m.iz)
        if j%20==0 or any(x["ek"] for x in m.iz) or j==len(veri):
            kaydet(p,rows)
            print(j,len(parca),flush=True)


if __name__=="__main__":
    main()
