import hashlib
import json
from collections import Counter
from zipfile import ZipFile
from scripts.e5_son_kontrol import (
    OUT, V5, HASH, sha, oku, koruma, karsilastir, anahtar,
)


def test_e5_profil():
    v,p = oku(V5),oku(OUT/'profil.csv')
    assert sha(V5)==HASH
    assert len(v)==len(p)==2992
    assert [x['id'] for x in v]==[x['id'] for x in p]
    assert len({(x['kanun'],x['madde']) for x in p})==1840
    assert len({anahtar(x[k]) for x in v for k in ('original','simplified')})==5984
    assert max(max(int(x['girdi']),int(x['cikti'])) for x in p)<=256
    assert {x['id'] for x in p if x['uyari']}=={x['id'] for x in oku(OUT/'inceleme.csv')}


def test_e5_ayrim():
    train,dev=oku(OUT/'egitim.csv'),oku(OUT/'dogrulama.csv')
    val,test=koruma()
    assert train==[x for x in oku(V5) if x['id']!='M0181']
    assert len(train)==2991
    assert dev==[{k:x.get(k,'') for k in dev[0]} for i,x in enumerate(val) if i!=4]
    assert Counter(x['kaynak_turu'] for x in dev)=={'val_modern':300,'val_eski_yeni':136}
    assert len({x['kanun'] for x in dev if x['kaynak_turu']=='val_modern'})==8
    assert {(x['id'],x['diger']) for x in karsilastir(train,dev,test)}=={
        ('M0989/original','M0138/original'), ('M1658/original','M1118/original')}


def test_e5_paket():
    with ZipFile(OUT/'E5_hazirlik.zip') as z:
        m=json.loads(z.read('manifest.json'))
        assert set(z.namelist())==set(m)|{'manifest.json'}
        assert not any('test' in s for s in m)
        for n,h in m.items():
            assert hashlib.sha256(z.read(n)).hexdigest()==h
        for ad in ('egitim.csv','dogrulama.csv'):
            assert (OUT/ad).read_bytes()==z.read('e5_veri/'+ad)
        c=[''.join(x['source']) for x in json.loads(z.read('E5_egitim.ipynb'))['cells']]
        assert 'trainer.train()' in c[7] and 'trainer.train()' not in ''.join(c[:7])
        assert 'sari_makro' in c[6] and 'sari_uzun' in c[6]
        for ad,h in m.items():
            if ad.startswith('e5_veri/'):
                assert h in c[3]
