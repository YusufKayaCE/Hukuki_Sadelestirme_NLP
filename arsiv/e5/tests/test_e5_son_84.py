import json
from zipfile import ZipFile
from scripts.e5_son_84 import YEDI, OUT, V7, V8, grup, oku, sha


def test_84_kararlar():
    yeni=oku(OUT/'duzeltilen.csv')
    ayrilan=oku(OUT/'ayrilan.csv')
    d={x['id']:x for x in yeni+ayrilan}
    assert len(d)==len(yeni)+len(ayrilan)==84
    assert set(d)=={x['id'] for x in grup()}
    for r in yeni:
        assert not r['uyari'] and r['oneri']!=r['once']
        assert min(float(r[k]) for k in ('kaynak_hedef','hedef_kaynak'))>=.25
        assert max(float(r[k]) for k in ('celiski_kh','celiski_hk'))<.15
    assert all(x['uyari'] for x in ayrilan)
    beklenen=[]
    for x in oku(V7):
        r=d.get(x['id'])
        if not r:
            beklenen.append(x)
        elif not r['uyari']:
            beklenen.append(dict(x,simplified=r['oneri'],duzeltildi='1'))
    assert oku(V8)==beklenen
    assert oku(OUT/'egitim.csv')==[x for x in beklenen if x['id']!='M0181']


def test_84_paket():
    assert sha(YEDI/'dogrulama.csv')==sha(OUT/'dogrulama.csv')
    log=(OUT/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    for x in oku(OUT/'denemeler.csv'):
        assert all(x[k] in log for k in ('id','kaynak','once','oneri','uyari','gerekce'))
    with ZipFile(OUT/'E5_hazirlik.zip') as z:
        assert z.testzip() is None
        assert z.read('e5_veri/egitim.csv')==(OUT/'egitim.csv').read_bytes()
        assert json.loads(z.read('manifest.json'))['e5_veri/egitim.csv']==sha(OUT/'egitim.csv')
        assert f"({len(oku(OUT/'egitim.csv'))},300,136)" in z.read('E5_egitim.ipynb').decode()


def test_84_tum_egitim_nli():
    audit=oku(OUT/'egitim_nli.csv')
    train=oku(OUT/'egitim.csv')
    assert [x['id'] for x in audit]==[x['id'] for x in train]
    assert len(set(x['id'] for x in train))==len(train)==2973
    for x in audit:
        assert min(float(x['ileri']),float(x['geri']))>=.25
        assert max(float(x['celiski_kh']),float(x['celiski_hk']))<.15
    assert len(oku(OUT/'dogrulama.csv'))==436
    assert len(oku(OUT/'denemeler.csv'))==158
