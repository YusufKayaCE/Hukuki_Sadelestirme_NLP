"""Eğitim çalıştırmadan Colab veri ve metrik hücrelerini yerel olarak doğrula."""
import json
import tempfile
from zipfile import ZipFile
from pathlib import Path
import re
from collections import Counter
import numpy as np
import pandas as pd
from scripts.e5_son_kontrol import OUT
from scripts.sade_filtreler import sayilar, olumsuz


def main(out=None, adet=2991):
    with tempfile.TemporaryDirectory() as tmp, ZipFile((out or OUT)/'E5_hazirlik.zip') as z:
        for ad in ('tokenizer_config.json','tokenizer.json','egitim.csv','dogrulama.csv'):
            z.extract('e5_veri/'+ad,tmp)
        cells=json.loads(z.read('E5_egitim.ipynb'))['cells']
        ns=dict(globals(),veri=Path(tmp)/'e5_veri',CONFIG=dict(TASK_PREFIX='sadeleştir: ',
            MAX_INPUT_LENGTH=256,MAX_TARGET_LENGTH=256,SAYI_KORUMA_ESIGI=.98))
        for j in (4,5,6):
            exec(''.join(cells[j]['source']),ns)
        assert len(ns['train_ds'])==adet and len(ns['val_ds'])==436
        ids=ns['tokenizer'](ns['VAL_SRC'],padding=True,return_tensors='np')['input_ids']
        print(ns['compute_metrics']((ids,None)))


if __name__=='__main__':
    main()
