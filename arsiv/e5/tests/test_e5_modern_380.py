from calistir import yer
import json
from scripts.e5_modern_380 import (BASE, NEW, OUT, ROOT, D, anahtar, cakisma, havuz,
                                    korunan, oku, sha, kimlik)


def test_380_izlenebilir():
    kaynak = {x['id']: x for x in oku(D/'inceleme.csv') if x['durum']=='modern_inceleme'}
    log = oku(OUT/'karar_380.csv')
    assert len(kaynak)==len(log)==len({x['id'] for x in log})==380
    puan = {s['id'] for f in OUT.glob('nli*.csv') for s in oku(f)}
    notlar = (OUT/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    for x in log:
        z = kaynak[x['id']]
        assert z['original']==x['kaynak'] and z['son_hedef']==x['once']
        assert x['gerekce'] and x['id']+' | '+x['karar']+' | ' in notlar
        assert bool(x['engel']) == (x['karar']=='ayrıldı')
        assert (x['degisti']=='1') == (x['son']!=x['once'])
        if x['degisti']=='1':
            assert kimlik(x['id'],x['kaynak'],x['son']) in puan
    assert oku(OUT/'ayrilan.csv') == [x for x in log if x['engel']]


def test_380_egitim():
    ana, ek, yeni = oku(BASE), oku(OUT/'eklenen.csv'), oku(NEW)
    assert yeni==ana+ek and len(ana)==2010
    log={x['id']:x for x in oku(OUT/'karar_380.csv') if not x['engel']}
    assert len(log)==len(ek) and set(log)=={x['id'] for x in ek}
    assert len({anahtar(x[k]) for x in yeni for k in ('original','simplified')})==2*len(yeni)
    koru, rows = korunan(),havuz()
    for x in ek:
        z=log[x['id']]
        assert x['original']==z['kaynak'] and x['simplified']==z['son']
        assert x['kume']=='egitim' and x['id'].startswith('M')
        assert float(z['atesman_fark'])>0 and max(int(z['girdi']),int(z['cikti']))<=256
        assert not cakisma(koru,rows[x['id']],x['simplified'])
    assert not {'M0149','M0294','M2530','M1862'} & log.keys()


def test_380_ozet():
    for p,digest in json.loads((OUT/'manifest.json').read_text(encoding='utf8')).items():
        assert sha(yer(p))==digest
