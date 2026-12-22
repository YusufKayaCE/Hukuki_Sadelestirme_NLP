"""Drive'daki V5 klasörü salt okunur. python -X utf8 -B -m scripts.e5_pilot_agirlik_analiz <klasör>"""
import csv
import json
import math
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import torch
from safetensors import safe_open
from transformers import AutoTokenizer
from scripts.e5_pilot_agirlik import ozet, pilot_ac, pilot_kontrol
from scripts.e5_pilot_karsilastir import D, oku, sha
from src.uretim_koruma import KaynakTekrarSiniri, bitis, riskler

OUT=D/'pilot_analiz_v5'


def yaz(ad,rows):
    with (OUT/ad).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def agirliklar(yer):
    tensorler=[]
    with safe_open(yer/'model.safetensors',framework='pt',device='cpu') as ar:
        for ad in sorted(ar.keys()):
            t=ar.get_tensor(ad)
            n=t.numel()
            s=q=sifir=bozuk=0
            ust=0
            for parca in t.flatten().split(2**21):
                p=parca.float()
                s+=p.sum(dtype=torch.float64).item()
                q+=p.square().sum(dtype=torch.float64).item()
                ust=max(ust,p.abs().max().item())
                sifir+=(p==0).sum().item()
                bozuk+=(~torch.isfinite(p)).sum().item()
            tensorler.append(dict(ad=ad,boyut='x'.join(map(str,t.shape)),tur=str(t.dtype),
                adet=n,sifir=sifir,sonlu_olmayan=bozuk,ortalama=s/n,rms=math.sqrt(q/n),mutlak_en_buyuk=ust))
    yaz('tensorler.csv',tensorler)
    assert not any(x['sonlu_olmayan'] for x in tensorler)
    return tensorler


def main(kaynak):
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    raw=(kaynak/'kayit.json').read_bytes()
    log=json.loads(raw)
    assert kaynak.name==log['model']
    with ZipFile(D/'pilot_drive_v5/E5_pilot_veri.zip') as z:
        paket={ad:sha(z.read(ad)) for ad in z.namelist()}
        assert paket==log['paket']
        veri=oku(z.read('dogrulama.csv'))
        tok_data={ad:z.read(ad) for ad in ('tokenizer.json','tokenizer_config.json')}
    with tempfile.TemporaryDirectory(prefix='e5_olcum_') as d:
        baz=Path(d)
        yer=baz/kaynak.name
        yer.mkdir()
        for ad,b in tok_data.items():
            (baz/ad).write_bytes(b)
        dosyalar={'config.json','generation_config.json','model.safetensors','tokenizer.json',
                  'tokenizer_config.json','special_tokens_map.json','added_tokens.json'}
        assert set(log['dosyalar'])<=dosyalar
        for ad in log['dosyalar']:
            print('Okunuyor',ad,flush=True)
            shutil.copyfile(kaynak/ad,yer/ad)
        (yer/'kayit.json').write_bytes(raw)
        assert log==pilot_kontrol(yer,paket)
        (OUT/'kayit.json').write_bytes(raw)
        print('SHA-256 eşleşti',flush=True)
        tok=AutoTokenizer.from_pretrained(baz,local_files_only=True,extra_special_tokens={})
        ts=agirliklar(yer)
        model=pilot_ac(yer,tok).eval()
        n=sum(p.numel() for p in model.parameters())
        assert n==sum(x['adet'] for x in ts)
        bilgi=dict(klasor=kaynak.name,sha256=ozet(yer/'model.safetensors'),
            bayt=(yer/'model.safetensors').stat().st_size,parametre=n,tensor=len(ts),
            turler=dict(Counter(x['tur'] for x in ts)),sifir=sum(x['sifir'] for x in ts),
            tumu_sifir=[x['ad'] for x in ts if x['sifir']==x['adet']],
            sonlu_olmayan=sum(x['sonlu_olmayan'] for x in ts),
            rms=math.sqrt(sum(x['rms']**2*x['adet'] for x in ts)/n),
            mutlak_en_buyuk=max(x['mutlak_en_buyuk'] for x in ts),
            kodlayici=len(model.encoder.block),cozucu=len(model.decoder.block),
            ortak_giris=all(m.embed_tokens.weight.data_ptr()==model.shared.weight.data_ptr() for m in (model.encoder,model.decoder)),
            cikis_bagli=model.lm_head.weight.data_ptr()==model.shared.weight.data_ptr(),
            ayar_bagli=model.config.tie_word_embeddings,tokenizer=len(tok),sozluk=model.config.vocab_size)
        assert bilgi['ortak_giris'] and bilgi['cikis_bagli']==bilgi['ayar_bagli']
        assert bilgi['tokenizer']==250100 and bilgi['sozluk']==250112
        (OUT/'agirlik_ozet.json').write_text(json.dumps(bilgi,ensure_ascii=False,indent=2),encoding='utf8')
        print(bilgi,flush=True)
        rows=[]
        with torch.inference_mode():
            for no in (348,187,249,326,148,428):
                r=veri[no-1]
                x=tok(r['prefix']+r['original'],return_tensors='pt')
                for koruma in (True,False):
                    t=time.monotonic()
                    ids=model.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,
                        logits_processor=[KaynakTekrarSiniri(x.input_ids)] if koruma else [],
                        do_sample=False,**log['uretim'])[0]
                    sayi,eos=bitis(ids)
                    sonuc=tok.decode(ids,skip_special_tokens=True).strip()
                    rows.append(dict(no=no,koruma=int(koruma),token=sayi,eos=int(eos),
                        saniye=round(time.monotonic()-t,2),kaynak=r['original'],cikti=sonuc,
                        risk=' | '.join(riskler(r['original'],sonuc,eos))))
                    print(no,koruma,sayi,eos,rows[-1]['saniye'],flush=True)
                    yaz('cpu_uretim.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]))
