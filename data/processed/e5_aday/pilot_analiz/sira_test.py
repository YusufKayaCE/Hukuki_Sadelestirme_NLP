"""Transformers 4.57.3 ile pilotun sırasını yeniden üretir. GPU gerekmez."""
from .sira_kontrol import D,a,b,lens,rows,top,n,torch,tok
from .sira_guvencesi import hizala
from .colab_kontrol import pilot_sirasini_dogrula
from types import SimpleNamespace
from .yeniden_nli import mapping
from transformers.trainer_pt_utils import LengthGroupedSampler
import transformers,numpy as np,json
from scripts.e5_incele import oku

def main():
    assert transformers.__version__=='4.57.3'
    torch.manual_seed(42)
    torch.empty((),dtype=torch.int64).random_()
    torch.randperm(2970)
    torch.empty((),dtype=torch.int64).random_()
    s=list(LengthGroupedSampler(2,lengths=lens))
    assert s==mapping()[0]==top.tolist()
    labels=[t.ids for t in tok.encode_batch([r['simplified'] for r in rows])]
    # Orijinal Colab etiketleri arşivde yok. Örnekleyiciyle üretilen sıra üzerinde regresyon sınaması.
    padded=[labels[i]+[-100]*(180-len(labels[i]))+[0]*76 for i in s]
    pilot_sirasini_dogrula(SimpleNamespace(label_ids=padded),{"labels":labels})
    try:pilot_sirasini_dogrula(SimpleNamespace(label_ids=labels),{"labels":labels})
    except ValueError:pass
    else:raise AssertionError('Farklı bir oturum sırası kabul edildi')
    fixed,idx=hizala(b,padded,labels)
    assert fixed.tolist()==[r['pilot'] for r in oku(D/'esleme.csv')]
    assert sum(idx==np.arange(n))==4
    assert hizala(fixed,labels,labels)[0].tolist()==fixed.tolist()
    for bad in (None,padded[:-1],padded[1:]+padded[-1:],[[999]]+padded[1:]):
        try:hizala(b,bad,labels)
        except ValueError:continue
        raise AssertionError('Bozuk dizilim kabul edildi')
    result=dict(transformers=transformers.__version__,torch=str(torch.__version__),uyum=n,
        degisen=int(sum(idx!=np.arange(n))),tekil_etiket=len(set(map(tuple,labels))),bozuk_girdi_reddi=4)
    print(result)
    (D/'sira_test.json').write_text(json.dumps(result,indent=2),encoding='utf8')
if __name__=='__main__':main()
