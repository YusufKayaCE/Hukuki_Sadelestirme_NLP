"""Çevrimdışı E3 üretim karşılaştırması. Ağırlıklar ve kaynaklar değişmez."""
from pathlib import Path
import csv, json, time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.uretim_koruma import KaynakTekrarSiniri

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'data/processed/e5_aday'
OUT = BASE/'uretim_v1'
MODEL = ROOT/'hukuki_model_e3'


def main():
    torch.set_num_threads(4)
    with (BASE/'pilot_analiz/esleme.csv').open(encoding='utf-8-sig') as f:
        data = {int(r['no']):r['original'] for r in csv.DictReader(f)}
    OUT.mkdir(exist_ok=True)
    cfg=json.loads((MODEL/'tokenizer_config.json').read_text(encoding='utf8'))
    extra={'extra_special_tokens':{}} if cfg.get('extra_special_tokens')==[] else {}
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True,**extra)
    from src.model import _mt5_yukleme_ayari
    model=AutoModelForSeq2SeqLM.from_pretrained(MODEL,local_files_only=True,**_mt5_yukleme_ayari(MODEL)).eval()
    assert model.lm_head.weight.data_ptr()!=model.shared.weight.data_ptr()
    for layer in (model.encoder,model.decoder):
        assert torch.equal(layer.embed_tokens.weight[:16],model.shared.weight[:16])
    probe=tok("sadeleştir: Kiracı bedelini ifa etmekle yükümlüdür.",return_tensors='pt')
    y=model.generate(input_ids=probe.input_ids,attention_mask=probe.attention_mask,num_beams=4,max_length=40)
    assert 'kiracı' in tok.decode(y[0],skip_special_tokens=True).lower(), "E3 yüklemesini kontrol edin"
    with (OUT/'e3_uretim.csv').open('w',encoding='utf-8-sig',newline='') as f, torch.inference_mode():
        w=csv.DictWriter(f,fieldnames=['no','ayar','token','eos','saniye','kaynak','cikti'])
        w.writeheader()
        for no in (369,428,224,141,187):
            src=data[no]
            x=tok(['sadeleştir: '+src],return_tensors='pt',truncation=False)
            for name,n in [('serbest',0),('kaynak8',0),('sabit4',4),('sabit6',6)]:
                start=time.monotonic()
                kontrol=[KaynakTekrarSiniri(x.input_ids,8)] if name=='kaynak8' else []
                y=model.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,
                    num_beams=4,max_length=256,no_repeat_ngram_size=n,logits_processor=kontrol,
                    early_stopping=True,do_sample=False)[0]
                row=dict(no=no,ayar=name,token=len(y),eos=int(1 in y),saniye=round(time.monotonic()-start,2),
                         kaynak=src,cikti=tok.decode(y,skip_special_tokens=True).strip())
                w.writerow(row)
                f.flush()
                print(no,name,len(y),row['saniye'],flush=True)

if __name__=='__main__':
    main()
