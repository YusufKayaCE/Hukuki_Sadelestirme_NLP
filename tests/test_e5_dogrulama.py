"""Üç etkin defterde kimlik, sıralama ve uyumluluk denetimleri."""
from types import SimpleNamespace
from zipfile import ZipFile
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from scripts.e5_dogrulama import DogrulamaSirasi
from scripts.e5_pilot import BASE, OUT
from scripts.e5_pilot_drive import OUT as DRIVE


def hucreler(path):
    return ["".join(c["source"]) for c in json.loads(path.read_text(encoding="utf8"))["cells"]]


def test_ortak_hucreler():
    tam=hucreler(BASE/"E5_deney.ipynb")
    pilot,drive=[hucreler(d/"E5_pilot.ipynb") for d in (OUT,DRIVE)]
    with ZipFile(BASE/"E5_deney.zip") as z:
        assert z.read("E5_deney.ipynb")== (BASE/"E5_deney.ipynb").read_bytes()
    assert tam[5]==pilot[5]==drive[5] and "**tok_ek" in tam[5]
    assert pilot[6]==drive[6] and pilot[6].startswith(tam[6])
    assert "ckpt_7751f96fc9df" not in tam[3]
    assert "compute_metrics=tam_olcum" in tam[7]
    assert "degerlendir(eval_preds" in tam[7] and "adim_" in tam[7]
    for c in (tam,pilot,drive):
        assert "transformers==4.57.3" in c[2]
        assert 'include_for_metrics=["inputs"]' in c[7] and "group_by_length=False" in c[7]
        assert "group_by_length=True" not in c[7]
        assert "sira.esle(eval_preds)" in c[6]
        if c is not tam:
            olcum = c[9] if c is drive else c[8]
            assert "trainer.compute_metrics=pilot_olcum" in olcum
            assert "sonuc.predictions" not in olcum
        for i,cell in enumerate(c[1:],1):
            compile("\n".join(x for x in cell.splitlines() if not x.startswith(("%","!"))),str(i),"exec")


def test_gercek_dogrulama_436():
    from tokenizers import Tokenizer
    with ZipFile(OUT/"E5_pilot_veri.zip") as z:
        tok=Tokenizer.from_str(z.read("tokenizer.json").decode())
    tok.no_padding()
    tok.no_truncation()
    df=pd.read_csv(BASE/"dogrulama.csv",keep_default_na=False,dtype=str)
    src=df.original.tolist()
    inputs=[r.ids for r in tok.encode_batch((df.prefix+df.original).tolist())]
    labels=[r.ids for r in tok.encode_batch(df.simplified.tolist())]
    s=DogrulamaSirasi(src,inputs,labels)
    assert len(set(s.kimlikler))==436
    perm=np.random.default_rng(42).permutation(436)
    test=SimpleNamespace(inputs=[inputs[i]+[0,-100] for i in perm],
                         label_ids=[labels[i]+[-100,0] for i in perm],
                         predictions=(perm[:,None],))
    pred,yer=s.esle(test)
    assert pred[:,0].tolist()==list(range(436))
    assert yer.tolist()==np.argsort(perm).tolist()
    tablo=s.tablo(df,yer,"v")
    assert tablo.ornek_id.tolist()==[hashlib.sha256(x.encode()).hexdigest() for x in src]
    assert all(json.loads(t)==labels[i] for i,t in enumerate(tablo.etiket_ids))
    assert all(perm[j-1]==i for i,j in enumerate(tablo.tahmin_no))
    test.label_ids=labels
    with pytest.raises(ValueError,match="uyuşmuyor"):
        s.esle(test)


def test_ayni_hedef_farkli_kaynak():
    a=DogrulamaSirasi(["a","b"],[[3,1],[4,1]],[[5,1],[5,1]])
    b=DogrulamaSirasi(["b","a"],[[4,1],[3,1]],[[5,1],[5,1]])
    assert a.kimlikler==b.kimlikler[::-1]
    pred,yer=a.esle(SimpleNamespace(inputs=[[4,1],[3,1]],label_ids=[[5,1],[5,1]],predictions=[[8],[7]]))
    assert pred.tolist()==[[7],[8]] and yer.tolist()==[1,0]


@pytest.mark.parametrize("key,value",[
    ("inputs",None),("label_ids",None),("predictions",None),("predictions",[[1]]),
    ("inputs",[[3,1],[3,1]]),("inputs",[[3,1],[9,1]]),("inputs",[[3,1],[4,-100,1]]),
    ("label_ids",[[6,1],[5,1]]),("label_ids",[[5,1],[6]]),("label_ids",[[5,1],[]]),
])
def test_bozuk_eslesme_durur(key,value):
    s=DogrulamaSirasi(["a","b"],[[3,1],[4,1]],[[5,1],[6,1]])
    x=SimpleNamespace(inputs=[[3,1],[4,1]],label_ids=[[5,1],[6,1]],predictions=[[7],[8]])
    setattr(x,key,value)
    with pytest.raises(ValueError):
        s.esle(x)


def test_kimlik_cakismasi():
    with pytest.raises(ValueError):
        DogrulamaSirasi(["a","a"],[[3,1],[4,1]],[[5,1],[6,1]])
    with pytest.raises(ValueError):
        DogrulamaSirasi(["a","b"],[[3,1],[3,1]],[[5,1],[6,1]])
