"""V5 sabit ağırlıkla tekrar üretim. Sadece yerel sonuç klasörüne yazar."""
import csv, hashlib, json, sys, tempfile, time
from pathlib import Path
from zipfile import ZipFile
from scripts.e5_pilot_agirlik import pilot_ac, pilot_kontrol
from src.uretim_koruma import KaynakTekrarSiniri, bitis, riskler, PENCERE, YENIDEN_PENCERE
from src.model import anlam_denetimi, anlam_uyarilari

D = Path(__file__).resolve().parents[1]/"data/processed/e5_aday"
BASE = D/"pilot_analiz_v5"
OUT = D/"v5_tekrar_436"
LOG = json.loads((BASE/"kayit.json").read_text(encoding="utf8"))


def oku(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def kaydet(p,obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1),encoding="utf8")
    tmp.replace(p)


def neden(a,b,eos):
    return " | ".join(riskler(a,b,eos)) or anlam_denetimi(a,b)


def main():
    import torch,transformers
    from transformers import AutoTokenizer
    torch.set_num_threads(5)
    OUT.mkdir(exist_ok=True)
    yer=Path("G:/Drive'ım/hukuki_sadelestirme/e5_pilot_v5")/LOG["model"]
    dev=D/"deney_v3/dogrulama.csv"
    with ZipFile(D/"pilot_drive_v5/E5_pilot_veri.zip") as z:
        paket={ad:hashlib.sha256(z.read(ad)).hexdigest() for ad in z.namelist()}
        assert dev.read_bytes()==z.read("dogrulama.csv")
        with tempfile.TemporaryDirectory() as t:
            for name in ["tokenizer_config.json","tokenizer.json"]:
                (Path(t)/name).write_bytes(z.read(name))
            tok=AutoTokenizer.from_pretrained(t,local_files_only=True,extra_special_tokens={})
    assert pilot_kontrol(yer,paket)==LOG
    veri=oku(dev)
    eski=oku(BASE/"eslesmis_436.csv")
    assert len(veri)==len(eski)==436
    assert all(r["original"]==s["kaynak"] and r["simplified"]==s["referans"] and int(s["no"])==i
               for i,(r,s) in enumerate(zip(veri,eski),1))
    devname="cuda" if torch.cuda.is_available() else "cpu"
    model=pilot_ac(yer,tok).to(devname).eval()
    ayar=dict(torch=str(torch.__version__),transformers=transformers.__version__,cihaz=devname,
              sha=LOG["dosyalar"]["model.safetensors"],veri=paket["dogrulama.csv"],ilk=LOG["uretim"],
              tekrar=dict(LOG["uretim"],early_stopping=False,length_penalty=1.25),pencere=[PENCERE,YENIDEN_PENCERE])
    mp=OUT/"ayar.json"
    if mp.exists():
        assert json.loads(mp.read_text(encoding="utf8"))==ayar
    else:
        kaydet(mp,ayar)
    print(ayar,flush=True)
    inputs=[x["prefix"]+x["original"] for x in veri]
    lens=[len(t) for t in tok(inputs,truncation=False).input_ids]
    assert max(lens)<=256
    p=OUT/"uretim.json"
    data=json.loads(p.read_text(encoding="utf8")) if p.exists() else {}
    for tur in ["ilk","tekrar"]:
        js=[j for j in range(len(veri)) if tur not in data.get(str(j+1),{}) and
            (tur=="ilk" or data[str(j+1)]["ilk"]["neden"])]
        js.sort(key=lambda i:lens[i])
        for off in range(0,len(js),4):
            batch=js[off:off+4]
            t=time.monotonic()
            x=tok([inputs[j] for j in batch],padding=True,return_tensors="pt").to(devname)
            proc=KaynakTekrarSiniri(x.input_ids,PENCERE if tur=="ilk" else YENIDEN_PENCERE)
            with torch.inference_mode():
                ids=model.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,
                    logits_processor=[proc],do_sample=False,**ayar[tur]).cpu()
            dt=round(time.monotonic()-t,3)
            for j,row in zip(batch,ids,strict=True):
                a=veri[j]["original"]
                b=tok.decode(row,skip_special_tokens=True).strip()
                n,e=bitis(row)
                data.setdefault(str(j+1),{})[tur]=dict(metin=b,token=n,eos=bool(e),
                    neden=neden(a,b,e),uyari=anlam_uyarilari(a,b),sn=dt/len(batch))
            kaydet(p,data)
            print(tur,off+len(batch),len(js),dt,flush=True)


if __name__=="__main__":
    main()
