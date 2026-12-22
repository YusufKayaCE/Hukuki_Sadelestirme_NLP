"""Yerel E3 ile ilk üretim, yeniden deneme ve kaynak korumayı uçtan uca sına."""
import torch
import transformers
from scripts.e5_uretim_denetle import OUT, oku, yaz
from src.model import LegalTextSimplifier, HybridSimplifier
from src.uretim_koruma import PENCERE, riskler

def main():
    eski=[x for x in oku(OUT/'e3_uretim.csv') if x['ayar']=='serbest']
    assert len(eski)==5
    model=LegalTextSimplifier('hukuki_model_e3',device='cpu')
    assert model.is_loaded,model.load_error
    torch.set_num_threads(4)
    assert model.model.shared.weight.data_ptr()!=model.model.lm_head.weight.data_ptr()
    assert all(torch.equal(x.embed_tokens.weight[:16],model.model.shared.weight[:16])
               for x in (model.model.encoder,model.model.decoder))
    hybrid=HybridSimplifier(simplifier=model)
    asil=model._adaylar
    iz=[]
    def kaydet(*args):
        sonuc=asil(*args)
        iz.extend(sonuc)
        return sonuc
    model._adaylar=kaydet
    rows=[]
    for x in eski:
        iz.clear()
        sonuc=hybrid.simplify(x['kaynak'])
        d=sonuc['sentence_details']
        assert len(d)==1 and iz
        r=d[0]
        assert not riskler(x['kaynak'],r['output'])
        rows.append(dict(no=x['no'],surum=transformers.__version__,pencere=PENCERE,
                         durum=r['status'],yeniden=int(r['yeniden_uretildi']),neden=r['reason'],
                         kaynak=x['kaynak'],ilk=iz[0].ham,ilk_risk=iz[0].neden,
                         ikinci=iz[1].ham if len(iz)>1 else '',son=r['output']))
        print(x['no'],r['status'],len(iz),flush=True)
    yaz(OUT/'e3_uygulama.csv',rows)

if __name__=='__main__':
    main()
