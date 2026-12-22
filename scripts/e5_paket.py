"""E5 için yalnız eğitim ve doğrulama içeren taşınabilir Colab paketi."""
import json
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED
from scripts.e5_incele import ROOT, TOKEN, sha

GIRIS = """# E5 • Modern hukuk dilini sadeleştirme
GPU çalışma zamanı seçin. E5_hazirlik.zip içindeki e5_veri klasörünü MyDrive/hukuki_sadelestirme altına aynen kopyalayın. Bu defteri Colab'da açın. İlk altı hücre hazırlık ve denetim yapar. Eğitim yalnız 7. hücrede başlar. Son hücre en iyi modeli Drive'a kaydeder.

2.991 eğitim çifti, 300 modern doğrulama, 136 eski-yeni izleme çifti kullanılır. Test verisi yüklenmez. Ana seçim ölçütü önceki deneydeki sayı ve olumsuzluk cezalı modern SARI puanıdır. E3 aktif kalır. Geçici kontrol noktaları Colab diski sıfırlanırsa kaybolur."""

AYAR = '''from pathlib import Path
DENEY = "E5"
D = Path("/content/drive/MyDrive/hukuki_sadelestirme")
veri = D / "e5_veri"
beklenen = __HASH__
for ad, ozet in beklenen.items():
    if hashlib.sha256((veri/ad).read_bytes()).hexdigest() != ozet:
        raise ValueError(f"Beklenmeyen dosya {ad}")
if not torch.cuda.is_available():
    raise RuntimeError("GPU çalışma zamanı seçin")
CONFIG = dict(MODEL_NAME="google/mt5-base", TASK_PREFIX="sadeleştir: ",
              MAX_INPUT_LENGTH=256, MAX_TARGET_LENGTH=256, BATCH_SIZE=8,
              GRAD_ACCUM=2, LEARNING_RATE=3e-4, NUM_EPOCHS=8, WARMUP_ORANI=.05,
              WEIGHT_DECAY=.01, DROPOUT=.1, EARLY_STOP_PATIENCE=3,
              EARLY_STOP_ESIGI=.5, SAYI_KORUMA_ESIGI=.98, SEED=42,
              OUTPUT_DIR="/content/checkpoints_e5", FINAL_DIR=str(D/"hukuki_model_e5"))
if Path(CONFIG["FINAL_DIR"]).exists():
    raise FileExistsError(CONFIG["FINAL_DIR"])
sys.path.insert(0,str(veri))
sys.modules.pop("sade_filtreler",None)
from sade_filtreler import sayilar, olumsuz
'''

VERI = '''# Hücre 4 • Ayrılmış kümeler
train_df = pd.read_csv(veri/"egitim.csv", keep_default_na=False, dtype=str)
val_df = pd.read_csv(veri/"dogrulama.csv", keep_default_na=False, dtype=str)
VAL_MODERN = np.flatnonzero(val_df.kaynak_turu.eq("val_modern").to_numpy())
VAL_EY = np.flatnonzero(val_df.kaynak_turu.eq("val_eski_yeni").to_numpy())
assert (len(train_df),len(VAL_MODERN),len(VAL_EY)) == (2991,300,136)
assert train_df.id.is_unique and train_df.kume.eq("egitim").all()
assert set(train_df.original).isdisjoint(val_df.original)
for df in (train_df,val_df):
    assert df.prefix.eq(CONFIG["TASK_PREFIX"]).all()
    assert df.original.str.strip().ne("").all() and df.simplified.str.strip().ne("").all()
print(train_df.kanun.value_counts(),val_df.kaynak_turu.value_counts())
'''

def paket(out, adet=2991):
    dosya = {ad:out/ad for ad in ('egitim.csv','dogrulama.csv')}
    dosya['sade_filtreler.py']=ROOT/'scripts/sade_filtreler.py'
    for ad in ('tokenizer_config.json','tokenizer.json'):
        dosya[ad]=TOKEN.parent/ad
    hashes={ad:sha(f) for ad,f in dosya.items()}
    kaynak=ROOT/'notebooks/colab_egitim_sade_v2.ipynb'
    nb=json.loads(kaynak.read_text(encoding='utf8'))
    c=[''.join(x['source']) for x in nb['cells'][:9]]
    c[0]=GIRIS.replace('2.991 eğitim',f'{adet:,} eğitim'.replace(',','.'))
    c[2]='# Hücre 2 • Bağımlılıklar\n%pip install -q "transformers>=4.46,<5" "datasets>=2.20,<4" "accelerate>=0.33,<2" sentencepiece'
    a=c[3]
    c[3]=(a[:a.index('DENEY =')]+AYAR.replace('__HASH__',repr(hashes))+
          a[a.index('URETIM_AYARLARI ='):a.index('D = CONFIG[')]+a[a.index('random.seed'):])
    c[4]=VERI.replace('(2991,300,136)',f'({adet},300,136)')
    t=c[5]
    c[5]=(t[:t.index('# Tokenizer')]+
          'tokenizer = AutoTokenizer.from_pretrained(str(veri), use_fast=True, local_files_only=True)\n'+
          'assert tokenizer.is_fast and tokenizer("sadeleştir: Örnek.").input_ids == [98940,144830,267,41429,2098,260,1]\n'+
          t[t.index('assert len(tokenizer)'):t.index('print("Tokenizer')]+
          t[t.index('def preprocess'):t.index('lens = np')].replace('truncation=True','truncation=False')+
          'for ds in (train_ds,val_ds):\n    for col in ("input_ids","labels"):\n        lengths = [len(x) for x in ds[col]]\n        print(col, max(lengths))\n        assert max(lengths)<=256\n')
    c[6]+='''
temel_metrikler = compute_metrics
alanlar = val_df.iloc[VAL_MODERN].groupby("kanun").indices
assert len(alanlar)==8
uzunlar = [j for j,i in enumerate(VAL_MODERN) if len(VAL_SRC[i].split())>=40]
print("Modern doğrulama", {k:len(g) for k,g in alanlar.items()}, "40+", len(uzunlar))

def compute_metrics(eval_preds):
    sonuc = temel_metrikler(eval_preds)
    p = eval_preds[0]
    if isinstance(p,tuple):
        p = p[0]
    metin = tokenizer.batch_decode(np.where(p<0,tokenizer.pad_token_id,p),skip_special_tokens=True)
    sari_dizi = np.array([sari(VAL_SRC[i],metin[i].strip(),VAL_REF[i]) for i in VAL_MODERN])
    puan = {k:float(sari_dizi[g].mean()) for k,g in alanlar.items()}
    sonuc.update({"sari_kanun_"+k:round(a,2) for k,a in puan.items()})
    sonuc["sari_makro"] = round(float(np.mean(list(puan.values()))),2)
    sonuc["sari_uzun"] = round(float(sari_dizi[uzunlar].mean()),2)
    return sonuc
'''
    c[7]=c[7].split('# Colab bağlantısı')[0]+'trainer.train()\n'
    c[8]=c[8].replace('"sentetik_sha256": sha256(f"{D}/{CONFIG[\'SENTETIK_DOSYA\']}"), "test_insan_sha256": insan_sha','"dosya_sha256": beklenen')
    assert all(k not in ''.join(c) for k in ('insan_sha','E0_DIR','SENTETIK_DOSYA','E4','test_gercek.csv'))
    cells=[]
    for i,s in enumerate(c):
        cell=dict(cell_type='markdown' if not i else 'code',metadata={},source=s.splitlines(True))
        if i:
            compile('\n'.join(x for x in s.splitlines() if not x.startswith(('!','%'))),str(i),'exec')
            cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    yeni=dict(nbformat=4,nbformat_minor=2,metadata={'accelerator':'GPU','kernelspec':{'name':'python3','display_name':'Python 3'}},cells=cells)
    ip=out/'E5_egitim.ipynb'
    ip.write_text(json.dumps(yeni,ensure_ascii=False,indent=1),encoding='utf8')
    (out/'BASLA.txt').write_text(c[0]+'\n',encoding='utf-8-sig')
    dosyalar={'e5_veri/'+ad:p for ad,p in dosya.items()}
    for ad in (ip.name,'BASLA.txt','RAPOR.txt','dagilim.csv'):
        dosyalar[ad]=out/ad
    manifest={ad:sha(p) for ad,p in dosyalar.items()}
    m=out/'manifest.json'
    m.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    with ZipFile(out/'E5_hazirlik.zip','w') as z:
        for ad,p in {**dosyalar,m.name:m}.items():
            z.writestr(ZipInfo(ad),p.read_bytes(),compress_type=ZIP_DEFLATED)
