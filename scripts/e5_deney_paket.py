"""python -X utf8 -B -m scripts.e5_deney_paket"""
import json,hashlib,sys,math
from zipfile import ZipFile,ZIP_DEFLATED,ZipInfo
from scripts.e5_ornek200 import ROOT,BASE,OUT,oku,yaz
from scripts.e5_secim import satir,puan,AGIRLIK,REV
from scripts.e5_ciftler import hesapla

def sha(b):return hashlib.sha256(b).hexdigest()

TOKENIZER = """tok_ayar = json.loads((veri / "tokenizer_config.json").read_text(encoding="utf8"))
tok_ek = {"extra_special_tokens": {}} if tok_ayar.get("extra_special_tokens") == [] else {}
tokenizer = AutoTokenizer.from_pretrained(str(veri), use_fast=True, local_files_only=True, **tok_ek)"""

EXTRA="""
from e5_secim import NLI, satir, puan, AGIRLIK, REV
from uretim_koruma import bitis, riskler, korumali_trainer, PENCERE
limit = __LIMIT__
nli = NLI()
eski_metrik = compute_metrics
dogrulama_sha = hashlib.sha256((veri/"dogrulama.csv").read_bytes()).hexdigest()
# Bağımsız olarak CSV sırasından oluştur. Tahmin yükleyicisinin sırasını varsayma.
beklenen_val = preprocess(val_df[ds_cols].to_dict("list"))
sira = DogrulamaSirasi(VAL_SRC, beklenen_val["input_ids"], beklenen_val["labels"])
print("Doğrulama kimlikleri hazır", len(sira.kimlikler))

def degerlendir(eval_preds, sutun):
    if val_df.original.tolist()!=VAL_SRC or val_df.simplified.tolist()!=VAL_REF:
        raise ValueError("Doğrulama tablosu değişti. Verileri yeniden yükleyin.")
    pred, yer = sira.esle(eval_preds)
    m=eski_metrik((pred, None))
    m['eski_secim_skoru']=m.pop('secim_skoru')
    out=[s.strip() for s in tokenizer.batch_decode(np.where(pred<0,tokenizer.pad_token_id,pred),skip_special_tokens=True)]
    tablo=sira.tablo(val_df,yer,dogrulama_sha)
    tablo[sutun]=out
    bitisler=[bitis(d,tokenizer.eos_token_id,tokenizer.pad_token_id) for d in pred]
    tablo["uretim_token"]=[n for n,_ in bitisler]
    tablo["eos"]=[int(eos) for _,eos in bitisler]
    uyarilar=[riskler(a,b,eos) for a,b,(_,eos) in zip(VAL_SRC,out,bitisler)]
    tablo["uretim_riski"]=[" | ".join(liste) for liste in uyarilar]
    for tur in ("tekrar","kesik","eksik","bent"):
        tablo["uretim_"+tur]=[int(any(x.startswith(tur) for x in liste)) for liste in uyarilar]
        m["uretim_"+tur+"_modern"]=int(tablo.iloc[VAL_MODERN]["uretim_"+tur].sum())
    m["eos_yok_modern"]=int((tablo.iloc[VAL_MODERN]["eos"]==0).sum())
    tablo["sari"]=[sari(a,b,r) for a,b,r in zip(VAL_SRC,out,VAL_REF)]
    rows=[]
    for i in VAL_MODERN:
        a,b=VAL_SRC[i],out[i]
        notlar={}
        row=satir(a,b,nli(a,b),aciklama=notlar,uretim_riskleri=uyarilar[i])
        rows.append(row)
        for k,v in notlar.items():
            tablo.loc[i,k]=v
        for k,v in row.items():
            tablo.loc[i,k]=v
    m.update(puan(rows,m['sari_modern'],limit))
    m["sira_duzeltilen"]=int(np.count_nonzero(yer!=np.arange(len(yer))))
    return m,tablo

def compute_metrics(eval_preds):
    return degerlendir(eval_preds,"tahmin")[0]
"""

KAYDET = """
def tam_olcum(eval_preds):
    m,tablo=degerlendir(eval_preds,"tahmin")
    adim=trainer.state.global_step
    tablo["adim"]=adim
    klasor=Path(CONFIG["OUTPUT_DIR"])/"dogrulama"
    klasor.mkdir(parents=True,exist_ok=True)
    tablo.to_csv(klasor/f"adim_{adim:06d}.csv",index=False,encoding="utf-8-sig")
    return m
"""
def kalibre(c):
    import numpy as np,re
    from collections import Counter
    ns=dict(np=np,re=re,Counter=Counter)
    exec(c[6].split('VAL_SRC, VAL_REF =')[0],ns)
    v=[x for x in oku(BASE/'dogrulama.csv') if x['kaynak_turu']=='val_modern']
    assert len(v)==300
    tablolar={}
    for name,key in [('val','simplified'),('kopya','original')]:
        f=OUT/(name+'_nli.csv')
        if not f.exists():
            hesapla([(str(i),x['original'],x[key]) for i,x in enumerate(v)],f)
        data=oku(f)
        assert [r['id'] for r in data]==list(map(str,range(300)))
        rows=[]
        for x,r in zip(v,data):
            a,b=x['original'],x[key]
            nli=[float(r[k]) for k in ['kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk']]
            rows.append(dict(sari_ornek=ns['sari'](a,b,x['simplified']),**satir(a,b,nli)))
        tablolar[name]=rows
    limits={k:math.ceil(sum(r[k] for r in tablolar['val'])/3+1) for k in ['kritik','nli_risk','olumsuz']}
    met=[]
    for name,rows in tablolar.items():
        met.append(dict(tip=name,**puan(rows,sum(r['sari_ornek'] for r in rows)/len(rows),limits)))
    assert met[0]['uygun'] and not met[1]['uygun']
    yaz('kalibrasyon.csv',met)
    print(limits,met)
    return limits

def main(out=OUT):
    with ZipFile(BASE/'E5_hazirlik.zip') as z:
        files={n:z.read(n) for n in z.namelist() if n.startswith('e5_veri/')}
        nb=json.loads(z.read('E5_egitim.ipynb'))
    c=[''.join(x['source']) for x in nb['cells']]
    assert files['e5_veri/dogrulama.csv']==(out/'dogrulama.csv').read_bytes()
    assert files['e5_veri/sade_filtreler.py']==(ROOT/'scripts/sade_filtreler.py').read_bytes()
    files['e5_veri/egitim.csv']=(out/'egitim.csv').read_bytes()
    for p in [ROOT/'src/anlam_koruma.py',ROOT/'scripts/e5_secim.py',ROOT/'src/uretim_koruma.py']:
        files['e5_veri/'+p.name]=p.read_bytes()
    hashes={k.split('/')[1]:sha(b) for k,b in files.items()}
    n=len(oku(out/'egitim.csv'))
    limits=kalibre(c) if out==OUT else json.loads((out/'esikler.json').read_text(encoding='utf8'))
    kontrol=(ROOT/'scripts/e5_dogrulama.py').read_text(encoding='utf8')
    key=sha(json.dumps([hashes,limits,AGIRLIK,REV,kontrol,EXTRA,KAYDET,TOKENIZER],sort_keys=True).encode())[:12]
    c[0]=f"""# E5 • Deney adayı {key}
E5_deney.zip içindeki e5_veri klasörünü Drive'da MyDrive/hukuki_sadelestirme/e5_deney altına kopyalayın. GPU kullanın. İlk altı hücre hazırlık içindir. İlk çalıştırmada NLI dosyaları sabit sürümden indirilir ve özetleri doğrulanır. Metinler çıkarım için dış servise gönderilmez.
7. hücre eğitim başlatır ve aynı paketin son tamamlanmış Drive kontrol noktasından devam eder. Eğitim bitince 8. hücre yalnız uygun bir modeli ayrı dizine yazar. E3 değişmez. Yeterli Drive alanı ayırın.
{n} eğitim, 300 modern seçim ve 136 eski-yeni izleme örneği. Eski seçim puanı da saklanır. Yeni puan deneyseldir. Otomatik kontroller hukukçu onayı sağlamaz."""
    c[0]+="\nHer ölçümde gerçek girdi ve hedef kimlikleri denetlenir. Satır bazlı sonuçlar kontrol noktası dizinindeki dogrulama klasörüne yazılır. Modern çıktılarda kritik_neden ve inceleme ayrıdır. İnceleme notları puanı düşürmez."
    c[2]='# Hücre 2 • Bağımlılıklar\n%pip install -q "transformers==4.57.3" "datasets>=3,<4" "accelerate>=1.1,<2" sentencepiece onnxruntime'
    a=c[3].replace('D / "e5_veri"','D / "e5_deney" / "e5_veri"')
    a=a[:a.index('beklenen =')]+f'beklenen = {hashes!r}\n'+a[a.index('for ad, ozet'):]
    c[3]=(a.replace('"/content/checkpoints_e5"',f'str(D/"e5_deney"/"ckpt_{key}")')
          .replace('D/"hukuki_model_e5"',f'D/"hukuki_model_e5_{key}"')
          .replace('sys.modules.pop("sade_filtreler",None)','for mod in ("sade_filtreler","anlam_koruma","uretim_koruma","e5_secim"): sys.modules.pop(mod,None)')
          .replace('BATCH_SIZE=8','BATCH_SIZE=4').replace('GRAD_ACCUM=2','GRAD_ACCUM=4'))
    c[4]=c[4].replace('2973,300',f'{n},300')
    c[3]+='\nos.environ["USE_TF"]="0"\nimport transformers\nif transformers.__version__ != "4.57.3" or torch.cuda.device_count()!=1:\n    raise RuntimeError("Transformers 4.57.3 ve tek GPU gerekli. Kurulumdan sonra oturumu yeniden başlatın.")'
    if out != OUT:
        # Önceki Drive defterleri kendi dosya özetlerine bağlı.
        klasor={"deney_v4":"e5_deney_v7","deney_v5":"e5_deney_v8"}.get(out.name,"e5_deney_v6")
        c[0]=c[0].replace("hukuki_sadelestirme/e5_deney ", f"hukuki_sadelestirme/{klasor} ")
        c[3]=c[3].replace('"e5_deney"', f'"{klasor}"')
    c[0]+="\nKaynakta yinelenen kalıplara izin veren üretim kontrolü kullanılır. Değerlendirme ilk üretimi puanlar. Eksik çıktılar kaynakla değiştirilmez."
    c[5]=c[5].replace('tokenizer = AutoTokenizer.from_pretrained(str(veri), use_fast=True, local_files_only=True)', TOKENIZER)
    assert '**tok_ek' in c[5]
    c[6]+='\n'+kontrol+'\n'+EXTRA.replace('__LIMIT__',repr(limits))
    c[7]=(c[7].replace('per_device_eval_batch_size=16','per_device_eval_batch_size=4')
          .replace('trainer = Seq2SeqTrainer(**trainer_kw)','trainer = korumali_trainer(Seq2SeqTrainer)(**trainer_kw)')
          .replace('group_by_length=True','group_by_length=False, include_for_metrics=["inputs"]')
          .replace('compute_metrics=compute_metrics','compute_metrics=tam_olcum')
          .replace('steps_per_epoch // 2','round(steps_per_epoch / 2)')
          .replace('print("Bu transformers sürümünde olmadığı için atlanan ayarlar:", atlanan)','raise RuntimeError(atlanan)')
          .replace('trainer.train()',"""from transformers import TrainerCallback
class Tamam(TrainerCallback):
    def on_save(self,args,state,control,**kwargs):
        p=Path(args.output_dir)/f"checkpoint-{state.global_step}"
        if all((p/f).exists() for f in ('trainer_state.json','optimizer.pt','scheduler.pt','rng_state.pth')) and list(p.glob('*.safetensors')):
            (p/'tamam.txt').write_text(str(state.global_step))

trainer.add_callback(Tamam())
ck=Path(CONFIG['OUTPUT_DIR'])
adaylar=sorted(ck.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
if adaylar and not (adaylar[-1]/'tamam.txt').exists():
    raise RuntimeError('Son kontrol noktası eksik. Eksik klasörü ayırıp son tam kopyayı doğrulayın.')
trainer.train(resume_from_checkpoint=str(adaylar[-1]) if adaylar else None)
egitim_bitti=True"""))
    assert 'compute_metrics=tam_olcum' in c[7] and 'include_for_metrics' in c[7] and 'korumali_trainer(' in c[7]
    c[7]='egitim_bitti=False\n'+KAYDET+c[7]
    c[8]=('if not egitim_bitti or trainer.state.best_metric is None or trainer.state.best_metric<0:\n'
          '    raise RuntimeError("Tamamlanmış ve eşikleri geçen eğitim bulunamadı")\n'
          'if Path(CONFIG["FINAL_DIR"]).exists(): raise FileExistsError(CONFIG["FINAL_DIR"])\n'+
          c[8].replace('"dosya_sha256": beklenen','"dosya_sha256": beklenen,"agirlik":AGIRLIK,"limit":limit,"nli_rev":REV,"tekrar_penceresi":PENCERE'))
    for i,t in enumerate(c):
        if i:compile('\n'.join(l for l in t.splitlines() if not l.startswith(('!','%'))),str(i),'exec')
        nb['cells'][i]['source']=t.splitlines(True)
    files['E5_deney.ipynb']=json.dumps(nb,ensure_ascii=False,indent=1).encode()
    files['BASLA.txt']=c[0].encode('utf-8-sig')
    files['manifest.json']=json.dumps({k:sha(v) for k,v in files.items()},indent=2).encode()
    with ZipFile(out/'E5_deney.zip','w') as z:
        for k,b in files.items():
            z.writestr(ZipInfo(k),b,compress_type=ZIP_DEFLATED)
            if '/' not in k:(out/k).write_bytes(b)
if __name__=='__main__':main()
