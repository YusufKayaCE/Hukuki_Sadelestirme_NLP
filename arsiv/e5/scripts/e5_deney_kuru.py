"""Yerel çevrimdışı deney. Eğitim veya model indirme yapmaz."""
import json,re,tempfile,sys,os
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
from types import SimpleNamespace
from scripts.e5_ornek200 import OUT,oku
from scripts.e5_ciftler import MODEL
from scripts.sade_filtreler import sayilar,olumsuz

def main(out=OUT):
    with tempfile.TemporaryDirectory() as tmp,ZipFile(out/'E5_deney.zip') as z:
        for ad in z.namelist():
            if ad.startswith('e5_veri/'):z.extract(ad,tmp)
        cells=json.loads(z.read('E5_deney.ipynb'))['cells']
        veri=Path(tmp)/'e5_veri'
        sys.path.insert(0,str(veri))
        import e5_secim
        nli=e5_secim.NLI(MODEL)
        ns=dict(globals(),veri=veri,CONFIG=dict(TASK_PREFIX='sadeleştir: ',MAX_INPUT_LENGTH=256,MAX_TARGET_LENGTH=256,SAYI_KORUMA_ESIGI=.98),yerel=nli)
        for i in [4,5,6]:
            exec(''.join(cells[i]['source']).replace('nli = NLI()','nli = yerel'),ns)
        assert len(ns['train_ds'])==len(oku(out/'egitim.csv')) and len(ns['val_ds'])==436
        for j in [0,85,210]:
            i=ns['VAL_MODERN'][j]
            s=nli(ns['VAL_SRC'][i],ns['VAL_REF'][i])
            assert np.allclose(s,list(map(float,list(oku(OUT/'val_nli.csv')[j].values())[2:])),atol=.0001)
        ids=ns['tokenizer'](ns['VAL_SRC'],padding=True,return_tensors='np')['input_ids']
        if 'sira' in ns:
            ds=ns['val_ds']
            m=ns['compute_metrics'](SimpleNamespace(predictions=ids,inputs=ds['input_ids'],label_ids=ds['labels']))
            assert m['sira_duzeltilen']==0
        else:
            m=ns['compute_metrics']((ids,None))  # Arşivlenmiş v1
        assert not m['uygun'] and m['secim_skoru']<0
        print(m)
        (out/'kuru_deneme.json').write_text(json.dumps(m,indent=2),encoding='utf8')
if __name__=='__main__':main()
