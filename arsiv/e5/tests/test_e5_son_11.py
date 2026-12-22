import json
from zipfile import ZipFile
from scripts.e5_son_11 import OLD, OUT, V6, V7, oku, sha


def test_11_kararlar():
    yeni=oku(OUT/'duzeltilen.csv')
    ayrilan=oku(OUT/'ayrilan.csv')
    d={x['id']:x for x in yeni+ayrilan}
    assert len(d)==len(yeni)+len(ayrilan)==11
    assert set(d)=={x['id'] for x in oku(OLD/'nli_kalan_11.csv')}
    for r in yeni:
        assert not r['uyari'] and r['oneri']!=r['once']
        assert min(float(r[k]) for k in ('kaynak_hedef','hedef_kaynak'))>=.25
        assert max(float(r[k]) for k in ('celiski_kh','celiski_hk'))<.15
    assert all(x['uyari'] for x in ayrilan)
    beklenen=[]
    for x in oku(V6):
        r=d.get(x['id'])
        if not r:
            beklenen.append(x)
        elif not r['uyari']:
            beklenen.append(dict(x,simplified=r['oneri'],duzeltildi='1'))
    assert oku(V7)==beklenen
    assert oku(OUT/'egitim.csv')==[x for x in beklenen if x['id']!='M0181']


def test_11_paket():
    assert sha(OLD/'dogrulama.csv')==sha(OUT/'dogrulama.csv')
    log=(OUT/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    for x in oku(OUT/'denemeler.csv'):
        assert all(x[k] in log for k in ('id','kaynak','once','oneri','uyari','gerekce'))
    with ZipFile(OUT/'E5_hazirlik.zip') as z:
        assert z.testzip() is None
        assert z.read('e5_veri/egitim.csv')==(OUT/'egitim.csv').read_bytes()
        assert json.loads(z.read('manifest.json'))['e5_veri/egitim.csv']==sha(OUT/'egitim.csv')
        assert f"({len(oku(OUT/'egitim.csv'))},300,136)" in z.read('E5_egitim.ipynb').decode()
