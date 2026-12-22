"""Yerel dosya, veri ve rapor denetimi. Model eğitmez."""
from scripts.e5_pilot import OUT,BASE
from scripts.e5_pilot_drive import OUT as DRIVE
from scripts.e5_ciftler import MODEL
from pathlib import Path
from collections import Counter
from types import SimpleNamespace as Obj
import json,sys,io,tempfile,zipfile,hashlib,re,math,time,os
import numpy as np
import pandas as pd

def sinama_trainer(ns, ids):
    """Gerçek Trainer veri akışında üretim ve kaybın yerine ucuz test değerleri ver."""
    import torch
    from transformers import (DataCollatorForSeq2Seq, MT5Config, MT5ForConditionalGeneration,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments)
    ds=ns['val_ds']
    kaynak={tuple(x):i for i,x in enumerate(ds['input_ids'])}
    class Kopya(MT5ForConditionalGeneration):
        def generate(self, input_ids, attention_mask, **kw):
            assert kw["logits_processor"][-1].n==ns["PENCERE"]
            ix=[kaynak[tuple(x[m.bool()].tolist())] for x,m in zip(input_ids,attention_mask)]
            return torch.tensor(ids[ix],dtype=torch.long)

        def forward(self, input_ids, attention_mask, labels, **kw):
            return {"loss":torch.tensor(0.0)}

    model=Kopya(MT5Config(vocab_size=16,d_model=8,d_ff=16,num_heads=1,num_layers=1,decoder_start_token_id=0))
    model.generation_config.max_length=256
    args=Seq2SeqTrainingArguments(output_dir=str(ns['veri']/'tmp'),use_cpu=True,
        predict_with_generate=True,per_device_eval_batch_size=4,include_for_metrics=['inputs'],
        group_by_length=False,report_to='none',disable_tqdm=True)
    tok=ns['tokenizer']
    return ns["korumali_trainer"](Seq2SeqTrainer)(model=model,args=args,processing_class=tok,
        data_collator=DataCollatorForSeq2Seq(tok,model=model,label_pad_token_id=-100))

def drive_dene(ns):
    """Küçük mT5 ve geçici yerel klasörle Drive hücrelerini çalıştır."""
    c=[''.join(x['source']) for x in json.loads((DRIVE/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells']]
    ns=ns.copy()
    klasor=ns["veri"]/"drive"
    klasor.mkdir()
    ns.update(klasor=klasor, KAYITLI_MODEL="", model_yeri=None)
    ns["torch"].cuda.device_count=lambda:1
    exec(c[3][c[3].index('"""Drive pilotuna'):], ns)
    exec(c[8],ns)
    ad=ns["model_yeri"].name
    exec(c[9].replace("Path('/content/E5_pilot_sonuc.zip')","veri/'drive_test.zip'"),ns)
    exec(c[10],ns)
    assert not ns["rapor"]["kayittan_dogrulama"]
    assert ns["rapor"]["model_klasoru"]==ad
    # Yeni oturumda eğitim ve temel model indirmesi yapılmamalı.
    for k in ("trainer","model","fit","model_yeri","model_kaydi","pilot_bitti"):
        ns.pop(k)
    ns.update(KAYITLI_MODEL=ad)
    exec(c[7],ns)
    assert ns["trainer"].state.global_step==186 and ns["pilot_bitti"]
    exec(c[8],ns)
    assert [p.name for p in klasor.iterdir() if p.is_dir()]==[ad]
    assert ns["model_kaydi"]["gecmis"]==[dict(step=186)]
    print("Drive kayıt, rapor ve eğitim atlama denemesi başarılı")


def main():
    c=[''.join(x['source']) for x in json.loads((OUT/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells']]
    with tempfile.TemporaryDirectory() as d:
        veri=Path(d)
        ns=dict(globals(),veri=veri)
        exec(c[3][c[3].index('beklenen ='):c[3].index('veri=Path')],ns)
        ns['ac']((OUT/'E5_pilot_veri.zip').read_bytes(),veri)
        sys.path.insert(0,d)
        exec(c[3][c[3].index('from sade_filtreler'):c[3].index('USE_BF16=')],dict_ns:=dict(ns,PARTI=4))
        ns=dict_ns
        for i in [4,5,6]:
            exec(c[i].replace('nli = NLI()','nli = NLI(MODEL)'),ns)
        ids=ns['tokenizer'](ns['VAL_SRC'],padding=True,return_tensors='np')['input_ids']
        i=ns['VAL_MODERN'][0]
        assert len(ns['nli'](ns['VAL_SRC'][i],ns['VAL_REF'][i]))==4
        # Kopya tabanıyla dosya yazımını doğrula. Geçici dosyaları teslim etme.
        fake=Obj(__name__='yerel',__version__='test',cuda=Obj(get_device_name=lambda i:'test',max_memory_allocated=lambda:0))
        trainer=sinama_trainer(ns,ids)
        trainer.state.global_step=186
        trainer.state.log_history=[dict(step=186)]
        ns.update(pilot_bitti=True,trainer=trainer,
            torch=fake,accelerate=fake,transformers=fake,datasets=fake,onnxruntime=fake,
            USE_BF16=False,fit=Obj(metrics={}),model=trainer.model)
        drive_dene(ns)
        exec(c[8].replace("Path('/content/E5_pilot_sonuc.zip')","veri/'test.zip'"),ns)
        with zipfile.ZipFile(ns['hedef']) as z:
            tablo=pd.read_csv(io.BytesIO(z.read('dogrulama_ciktilari.csv')))
            assert len(tablo)==tablo.ornek_id.nunique()==436
            assert tablo.ornek_id.tolist()==[hashlib.sha256(x.encode()).hexdigest() for x in ns['VAL_SRC']]
            assert [json.loads(x) for x in tablo.etiket_ids]==list(ns['val_ds']['labels'])
            assert tablo.tahmin_no.tolist()==list(range(1,437))
            assert tablo.pilot.tolist()==[x.strip() for x in ns['tokenizer'].batch_decode(ids,skip_special_tokens=True)]
            metrik=json.loads(z.read("pilot_rapor.json"))["metrik"]
            assert metrik["uygun"]==metrik["sira_duzeltilen"]==0
            assert len(z.namelist())==3
        full=json.loads((BASE/'E5_deney.ipynb').read_text(encoding='utf8'))['cells']
        assert ''.join(full[6]['source']) in c[6]
        exec(''.join(full[7]['source']).split('# Hücre 7:')[0],ns)
        ns['CONFIG']['OUTPUT_DIR']=str(veri)
        trainer.compute_metrics=ns['tam_olcum']
        perm=np.random.default_rng(42).permutation(436)
        sonuc=trainer.evaluate(ns['val_ds'].select(perm))
        assert sonuc['eval_sira_duzeltilen']==int(np.sum(perm!=np.arange(436)))
        for k,v in metrik.items():
            if k!='sira_duzeltilen':
                assert sonuc['eval_'+k]==v,k
        tam=pd.read_csv(veri/'dogrulama/adim_000186.csv')
        assert tam.tahmin_no.tolist()==(np.argsort(perm)+1).tolist()
        pd.testing.assert_frame_equal(tablo.drop(columns='tahmin_no'),
            tam.rename(columns={'tahmin':'pilot'}).drop(columns='tahmin_no'))
        # Aynı ölçüm yolunda kontrollü terim kaybı ve yazım şüphesi.
        ornek=ns['VAL_SRC'].copy()
        for i,once,sonra in [(431,"Sulh","Suç"),(310,"Yazılı","Yazlı")]:
            assert ornek[i].startswith(once)
            ornek[i]=ornek[i].replace(once,sonra,1)
        ornek[186]="İşyerinde çalışan işçilerin talepleri dikkate alınır."
        ornek[223]="Dava açılabilir ve bedel iade edilir. Dava açılabilir ve bedel iade edilir."
        test_ids=ns['tokenizer'](ornek,padding=True,return_tensors='np')['input_ids']
        test_ids[140,test_ids[140]==ns["tokenizer"].eos_token_id]=0
        trainer=sinama_trainer(ns,test_ids)
        trainer.state.global_step=186
        ns.update(trainer=trainer,model=trainer.model)
        exec(c[8].replace("Path('/content/E5_pilot_sonuc.zip')","veri/'ornek.zip'"),ns)
        with zipfile.ZipFile(ns['hedef']) as z:
            deneme=pd.read_csv(io.BytesIO(z.read('dogrulama_ciktilari.csv')))
        assert "sulh" in deneme.loc[431,"kritik_neden"] and deneme.loc[431,"kritik"]==1
        assert "yazılı / yazlı" in deneme.loc[310,"inceleme"] and deneme.loc[310,"kritik"]==0
        assert deneme.loc[140,"eos"]==0 and deneme.loc[140,"uretim_kesik"]==1
        assert deneme.loc[186,"uretim_eksik"]==deneme.loc[223,"uretim_tekrar"]==1
        assert all(deneme.loc[i,"kritik"]==1 for i in (140,186,223))
        assert deneme.loc[186,"pilot"]==ornek[186]
        trainer.compute_metrics=ns['tam_olcum']
        trainer.evaluate(ns['val_ds'].select(perm))
        yeniden=pd.read_csv(veri/'dogrulama/adim_000186.csv')
        pd.testing.assert_frame_equal(deneme.drop(columns='tahmin_no'),
            yeniden.rename(columns={'tahmin':'pilot'}).drop(columns='tahmin_no'))
        print('Kuru deneme başarılı')
if __name__=='__main__':main()
