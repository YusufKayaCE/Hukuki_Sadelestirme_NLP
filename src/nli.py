"""İki yönlü anlam karşılaştırması (NLI) ve modern doğrulama ölçütleri. Tek başına hukuki onay vermez.

E5 paketleri bu dosyayı Colab'a `e5_secim.py` adıyla kopyalar; bu yüzden paket dışında da içe aktarılabilir.
"""
import hashlib
import os
from functools import lru_cache
from pathlib import Path
import numpy as np
if __package__:
    from . import sade_filtreler as sf
    from . import anlam_koruma as ak
else:
    import sade_filtreler as sf
    import anlam_koruma as ak

REV='8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c'
ORTAM_KLASOR='HUKUK_NLI_KLASORU'  # Model klasörü. HUKUK_NLI=0 karşılaştırmayı kapatır.
AGIRLIK=dict(anlam=30,sari=25,kip_kapsam=15,terim=10,sayi_sure=10,okuma=10)

class NLI:
    def __init__(self,yer=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        def al(name,sha):
            if yer is None:
                from huggingface_hub import hf_hub_download
                path=Path(hf_hub_download('MoritzLaurer/mDeBERTa-v3-base-mnli-xnli',name,revision=REV))
            else:
                path=Path(yer)/Path(name).name
            with path.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==sha
            return str(path)
        self.t=Tokenizer.from_file(al('tokenizer.json','3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810'))
        self.t.no_padding()
        self.t.no_truncation()
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4
        self.s=ort.InferenceSession(al('onnx/model_quantized.onnx','27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e'),opt,providers=['CPUExecutionProvider'])
        self.cache={}

    def __call__(self,a,b):
        if not b.strip():return (0,0,1,1)
        if a.strip()==b.strip():return (1,1,0,0)
        if (a,b) not in self.cache:
            enc=self.t.encode_batch([(a,b),(b,a)])
            if max(len(x.ids) for x in enc)>512:return (0,0,1,1)
            ids=np.array([x.ids for x in enc],dtype=np.int64)
            data=dict(input_ids=ids,attention_mask=np.ones_like(ids),token_type_ids=np.array([x.type_ids for x in enc],dtype=np.int64))
            y=self.s.run(None,{x.name:data[x.name] for x in self.s.get_inputs()})[0].astype(float)
            p=np.exp(y-y.max(axis=1,keepdims=True))
            p/=p.sum(axis=1,keepdims=True)
            self.cache[a,b]=tuple(round(float(v),6) for v in (*p[:,0],*p[:,2]))
        return self.cache[a,b]


def klasor():
    """Yerel NLI modelinin yeri. Buraya hiçbir zaman kendiliğinden indirme yapılmaz."""
    return Path(os.environ.get(ORTAM_KLASOR) or Path.home()/'.cache'/'hukuk_e5_nli'/REV)


def durum():
    """Karşılaştırma kullanılabiliyorsa '', kullanılamıyorsa kullanıcıya gösterilecek neden."""
    if os.environ.get('HUKUK_NLI')=='0':
        return 'Anlam karşılaştırması HUKUK_NLI=0 ayarıyla kapatılmış.'
    eksik=[ad for ad in ('tokenizer.json','model_quantized.onnx') if not (klasor()/ad).is_file()]
    if eksik:
        return f'Anlam karşılaştırma modeli bulunamadı ({klasor()}). Kurulum: README, "Anlam karşılaştırma modeli".'
    try:
        import onnxruntime, tokenizers  # noqa: F401
    except ImportError as hata:
        return f'Anlam karşılaştırması için eksik paket: {hata.name}.'
    return ''


@lru_cache(maxsize=1)
def yerel_nli():
    """Yerel modeli bir kez yükler. İndirme yok; bellek için en çok 128 çift saklanır."""
    sorun=durum()
    if sorun:
        raise FileNotFoundError(sorun)
    model=NLI(klasor())
    def olc(a,b):
        if len(model.cache)>=128:
            model.cache.clear()
        return model(a,b)
    return olc


def riskli(nli):
    """İki metin birbirini desteklemiyor ya da çelişiyor olabilir."""
    i,j,c,d=nli
    return min(i,j)<.25 or max(c,d)>=.15


def satir(a,b,nli,*,aciklama=None,uretim_riskleri=()):
    if a.strip()==b.strip() and b.strip():nli=(1,1,0,0)
    i,j,c,d=nli
    if not all(0<=v<=1 for v in nli):raise ValueError('NLI')
    k,h=sf.kucuk(a),sf.kucuk(b)
    ek,incele=ak.ek_denetim(a,b)
    sure=ak._sureler(k)!=ak._sureler(h) or any(x.startswith("süre") for x in ek)
    sayi=ak.sayilar_degisti(a,b) or ak._ondaliklar(k)!=ak._ondaliklar(h) or any(x.startswith(("sıra","sayı")) for x in ek)
    ol=ak.olumsuzluk_degisti(a,b) or any(x.startswith("olumsuzluk") for x in ek)
    kipler=sf.kip_kaybi(a,b)+ak.kapsam_kaybi(a,b)
    yapi=ak.yapisal_risk(a,b)
    terimler=sf.terim_kaybi(a,b)
    kip=bool(kipler or yapi or ol or any(not x.startswith(("terim","süre","sıra","sayı")) for x in ek))
    term=bool(terimler or any(x.startswith("terim") for x in ek))
    if aciklama is not None:
        incele.extend("taraf — "+ad for ad in ak.taraf_kontrolu(a,b)[1])
        nedenler=kipler+terimler+ek+list(uretim_riskleri)+[yapi, "olumsuzluk" if ol else "", "sayı" if sayi else "",
                                    "süre" if sure else "", "boş çıktı" if not b.strip() else ""]
        aciklama.update(kritik_neden=" | ".join(filter(None,nedenler)),inceleme=" | ".join(incele))
    risk=riskli(nli)
    return dict(anlam=min(i,j)*(1-max(c,d)),kip_kapsam=int(not kip),terim=int(not term),
        sayi_sure=int(not (sure or sayi)),okuma=max(0,min(1,(sf.atesman(b)-sf.atesman(a))/12)),
        nli_risk=int(risk),kritik=int(bool(uretim_riskleri) or kip or term or sure or sayi or not b.strip()),
        bos=int(not b.strip()),ayni=int(k.split()==h.split()),olumsuz=int(ol))

def puan(rows,sari,limit):
    if not rows or not 0<=sari<=100:raise ValueError('Eksik değerlendirme')
    r={k:100*sum(x[k] for x in rows)/len(rows) for k in rows[0] if k!='sari_ornek'}
    r['sari']=sari
    ham=sum(r[k]*w/100 for k,w in AGIRLIK.items())
    ihlal=(r['bos']>0 or r['sayi_sure']<98 or r['kritik']>limit['kritik'] or
            r['nli_risk']>limit['nli_risk'] or r['ayni']>=50 or r['olumsuz']>limit['olumsuz'])
    return {**{k:round(v,4) for k,v in r.items()},'uygun':int(not ihlal),'ham':round(ham,4),
            'secim_skoru':round(ham-(101 if ihlal else 0),4)}
