"""python -X utf8 -B -m scripts.e5_pilot"""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from hashlib import sha256
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data/processed/e5_aday/deney_v3'
OUT=BASE.parent/'pilot'
GIRIS="""# E5 • Tek turluk Colab pilotu
GPU seçin. Hücreleri sırayla çalıştırın. 3. hücrede bilgisayarınızdan **E5_pilot_veri.zip** dosyasını seçin. Drive erişimi gerekmez. Eğitim ve doğrulama verileri geçici Colab makinesine yüklenir.

**7. hücre** google/mt5-base ile tek tur eğitim yapar. **8. hücre** 436 doğrulama çıktısını üretir ve değerlendirir. **9. hücre** sonuç ZIP dosyasını indirir. Test verisi yoktur. Ağırlıklar yalnız oturum belleğindedir. Pilot durduğunda tam eğitim başlamaz.

Yeni deneme için yeni bir çalışma zamanı kullanın. Bellek yetmezse 3. hücrede PARTI değerini 2 yapın. Sonuçları indirmeden oturumu kapatmayın."""
KUR="""# 2 • Bağımlılıkları kur
%pip install -q "transformers==4.57.3" "datasets>=3,<4" "accelerate>=1.1,<2" sentencepiece onnxruntime
print("Kurulum hücresi bitti. Yeniden başlatma istenirse oturumu yeniden başlatıp 3. hücreye geçin.")"""
YUKLE="""# 3 • E5_pilot_veri.zip dosyasını seçin
import os, sys, re, random, hashlib, json, math, io, time, tempfile, zipfile
from pathlib import Path
from collections import Counter
from google.colab import files
os.environ["USE_TF"]="0"
import torch, transformers, datasets, accelerate, onnxruntime
import numpy as np
import pandas as pd
PARTI = 4
assert PARTI in (1,2,4)
if not torch.cuda.is_available(): raise RuntimeError("GPU seçip yeniden bağlanın.")
if transformers.__version__ != '4.57.3':
    raise RuntimeError("Kurulumu kontrol edin ve oturumu yeniden başlatın.")
beklenen = __DOSYALAR__
def ac(raw,veri):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sorted(z.namelist())!=sorted(beklenen):
            raise ValueError("E5_pilot_veri.zip dosyasını seçin.")
        blobs={name:z.read(name) for name in beklenen}
    for name,b in blobs.items():
        if hashlib.sha256(b).hexdigest()!=beklenen[name]:
            raise ValueError("Dosya özeti farklı: "+name)
    for name,b in blobs.items(): (veri/name).write_bytes(b)
veri=Path(tempfile.mkdtemp(prefix="e5_pilot_"))
yukleme=files.upload()
if len(yukleme)!=1: raise ValueError("Sadece E5_pilot_veri.zip dosyasını seçin.")
ac(next(iter(yukleme.values())),veri)
sys.path.insert(0,str(veri))
for mod in ("sade_filtreler","anlam_koruma","uretim_koruma","e5_secim"): sys.modules.pop(mod,None)
from sade_filtreler import sayilar,olumsuz
CONFIG=dict(MODEL_NAME='google/mt5-base',TASK_PREFIX='sadeleştir: ',MAX_INPUT_LENGTH=256,
    MAX_TARGET_LENGTH=256,BATCH_SIZE=PARTI,GRAD_ACCUM=16//PARTI,NUM_EPOCHS=1,
    LEARNING_RATE=3e-4,WEIGHT_DECAY=.01,DROPOUT=.1,WARMUP_ORANI=.05,SAYI_KORUMA_ESIGI=.98,SEED=42)
URETIM_AYARLARI=dict(num_beams=4,max_length=256,early_stopping=True,no_repeat_ngram_size=0,
    encoder_no_repeat_ngram_size=0,repetition_penalty=1.0,length_penalty=1.0)
USE_BF16=torch.cuda.is_bf16_supported()
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
print("Paket doğrulandı",torch.cuda.get_device_name(0),"BF16",USE_BF16)
"""
TRAIN="""# 7 • Yalnız pilotu başlatır. İlk çalıştırmada temel model indirilir.
from transformers import (AutoModelForSeq2SeqLM,DataCollatorForSeq2Seq,Seq2SeqTrainingArguments,Seq2SeqTrainer,TrainerCallback)
if globals().get("pilot_basladi",False):
    raise RuntimeError("Tekrar eğitim için yeni oturum açın.")
assert len(train_ds)==2970 and len(val_ds)==436 and CONFIG['NUM_EPOCHS']==1
assert CONFIG['BATCH_SIZE']*CONFIG['GRAD_ACCUM']==16
assert torch.cuda.device_count()==1, "Tek GPU seçin."
model=AutoModelForSeq2SeqLM.from_pretrained(CONFIG['MODEL_NAME'],dropout_rate=.1)
model.config.use_cache=False
model.generation_config.update(**URETIM_AYARLARI)
class Kontrol(TrainerCallback):
    def on_log(self,args,state,control,logs=None,**kw):
        for k in ('loss','grad_norm'):
            if k in (logs or {}) and not math.isfinite(logs[k]):
                raise FloatingPointError(f"{k} sonlu değil, adım {state.global_step}")
args=Seq2SeqTrainingArguments(output_dir=str(veri/'gecici'),per_device_train_batch_size=PARTI,
    gradient_accumulation_steps=16//PARTI,per_device_eval_batch_size=min(2,PARTI),
    learning_rate=CONFIG['LEARNING_RATE'],weight_decay=.01,optim='adafactor',
    lr_scheduler_type='linear',warmup_steps=9,num_train_epochs=1,max_steps=-1,
    bf16=USE_BF16,fp16=False,gradient_checkpointing=True,
    gradient_checkpointing_kwargs={'use_reentrant':False},eval_strategy='no',save_strategy='no',
    predict_with_generate=True,generation_max_length=256,generation_num_beams=4,
    group_by_length=False,include_for_metrics=["inputs"],
    logging_steps=10,logging_first_step=True,logging_nan_inf_filter=False,
    report_to='none',seed=42)
trainer=korumali_trainer(Seq2SeqTrainer)(model=model,args=args,train_dataset=train_ds,processing_class=tokenizer,
    data_collator=DataCollatorForSeq2Seq(tokenizer,model=model,label_pad_token_id=-100),
    callbacks=[Kontrol()])
pilot_basladi=True
pilot_bitti=False
torch.cuda.reset_peak_memory_stats()
print("Pilot başladı • 1 tur • 186 güncelleme")
fit=trainer.train()
assert trainer.state.global_step==186 and math.isfinite(fit.training_loss)
pilot_bitti=True
print("PİLOT EĞİTİMİ BİTTİ",fit.metrics)
"""
EVAL="""# 8 • Doğrulama ve rapor. Eğitim tekrarlanmaz.
assert pilot_bitti and trainer.state.global_step==186
model.gradient_checkpointing_disable()
model.config.use_cache=True
model.eval()
basla=time.monotonic()
pilot_rapor={}
def pilot_olcum(eval_preds):
    metrik,tablo=degerlendir(eval_preds,"pilot")
    pilot_rapor.update(metrik=metrik,tablo=tablo)
    return dict(metrik)
trainer.compute_metrics=pilot_olcum
sonuc=trainer.predict(val_ds,metric_key_prefix='pilot',**URETIM_AYARLARI)
if not pilot_rapor:
    raise RuntimeError("Kimlik doğrulaması yapılmadı. Rapor oluşturulamaz.")
metrik,tablo=pilot_rapor["metrik"],pilot_rapor["tablo"]
tablo["adim"]=trainer.state.global_step
assert math.isfinite(sonuc.metrics['pilot_loss'])
rapor=dict(deney='E5 pilot',adim=trainer.state.global_step,egitim=fit.metrics,
    dogrulama_kaybi=sonuc.metrics['pilot_loss'],metrik=metrik,ayar=CONFIG,uretim=URETIM_AYARLARI,
    gpu=torch.cuda.get_device_name(0),bf16=USE_BF16,bellek_gib=round(torch.cuda.max_memory_allocated()/2**30,2),
    dogrulama_saniye=round(time.monotonic()-basla,2),dosyalar=beklenen,model_rev=getattr(model.config,'_commit_hash',None),
    surumler={m.__name__:m.__version__ for m in (torch,transformers,datasets,accelerate,onnxruntime)},
    agirlik=AGIRLIK,limit=limit,nli_rev=REV,tekrar_penceresi=PENCERE)
hedef=Path('/content/E5_pilot_sonuc.zip')
with zipfile.ZipFile(hedef,'w',compression=zipfile.ZIP_DEFLATED) as z:
    z.writestr('pilot_rapor.json',json.dumps(rapor,ensure_ascii=False,indent=2,allow_nan=False))
    z.writestr('dogrulama_ciktilari.csv',tablo.to_csv(index=False).encode('utf-8-sig'))
    z.writestr('egitim_gecmisi.csv',pd.DataFrame(trainer.state.log_history).to_csv(index=False).encode('utf-8-sig'))
with zipfile.ZipFile(hedef) as z: assert z.testzip() is None
print("RAPOR HAZIR",hedef)
print(json.dumps(metrik,ensure_ascii=False,indent=2))
print("uygun=0 olsa da raporu indirin. Bu değer model seçim eşiklerini gösterir.")
"""
def build():
    OUT.mkdir(exist_ok=True)
    with ZipFile(BASE/'E5_deney.zip') as z:
        manifest=json.loads(z.read('manifest.json'))
        for name,digest in manifest.items():
            assert sha256(z.read(name)).hexdigest()==digest
        nb=json.loads(z.read('E5_deney.ipynb'))
        c=[''.join(x['source']) for x in nb['cells']]
        hashes={k.split('/')[1]:v for k,v in manifest.items() if k.startswith('e5_veri/')}
        assert hashes['egitim.csv']=='c52d21fda9de5c4ef02c2305e285bb3a9298829654d2cbfec34e3dbee545e515'
        with ZipFile(OUT/'E5_pilot_veri.zip','w') as dst:
            for name in hashes:
                dst.writestr(ZipInfo(name),z.read('e5_veri/'+name),compress_type=ZIP_DEFLATED)
    c[0]=GIRIS
    c[1]='# 1 • GPU kontrolü\n!nvidia-smi --query-gpu=name,memory.total --format=csv'
    c[2]=KUR
    c[3]=YUKLE.replace('__DOSYALAR__',repr(hashes))
    c[4]+='\nprint("2970 eğitim • 300 modern • 136 eski-yeni")'
    assert '**tok_ek' in c[5] and 'sira.esle' in c[6], "Önce tam eğitim paketini yenileyin"
    c[6]+='\nprint("PİLOT HAZIR • 7. hücre eğitimi başlatır.")'
    c[7]=TRAIN
    c[8]=EVAL
    c.append('# 9 • Sonuçları indir\nfiles.download(str(hedef))')
    nb['cells'].append(dict(cell_type='code',outputs=[],metadata={},execution_count=None))
    for i,code in enumerate(c):
        if i:compile('\n'.join(l for l in code.splitlines() if not l.startswith(('!','%'))),str(i),'exec')
        nb['cells'][i]['source']=code.splitlines(True)
    (OUT/'E5_pilot.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False),encoding='utf8')
if __name__=='__main__':build()
