from collections import Counter
from zipfile import ZipFile
import hashlib,json
from scripts.e5_142 import OLD,OUT,BASE,oku,olc

def test_142_karar():
    karar=oku(OUT/'kararlar.csv')
    s={x['id']:x for x in karar}
    assert len(s)==len(karar)==142
    assert Counter(x['karar'] for x in karar)=={'düzeltildi':70,'korundu':12,'çıkarıldı':1,
        'düzeltilip eklendi':57,'dışarıda kaldı':2}
    for r in oku(OLD/'izleme.csv')+oku(OLD/'ayrilan.csv'):
        x=s[r['id']]
        assert (r['kaynak'],r['hedef'])==(x['kaynak'],x['once'])
    log=(OUT/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    d={}
    for r in olc():
        assert all(r[k] in log for k in ('id','kaynak','once','oneri','gerekce','uyari'))
        d[r['id']]=r
    for i,x in s.items():
        assert d[i]['oneri']==x['oneri']
        assert d[i]['uyari']==x['uyari']
        assert bool(x['uyari'])== (not x['oneri'])
    assert {x['id'] for x in oku(OUT/'ayrilan.csv')}=={'M1628','M1870','E5N_C8F8C5240FAB'}

def test_142_veri():
    old={x['id']:x for x in oku(OLD/'egitim.csv')}
    old.pop('E5N_C8F8C5240FAB')
    v={x['id']:x for x in oku(BASE/'egitim.csv')}
    for x in oku(OUT/'duzeltilen.csv'):
        i=x['id']
        assert x['oneri']!=x['once'] and not x['uyari']
        old[i]=dict(v[i],simplified=x['oneri'],duzeltildi='1')
    yeni=oku(OUT/'egitim.csv')
    assert len(yeni)==len(old)==2970
    assert yeni==[old[i] for i in v if i in old]
    audit=oku(OUT/'egitim_nli.csv')
    assert [x['id'] for x in yeni]==[x['id'] for x in audit]
    assert all(min(float(x['ileri']),float(x['geri']))>=.25 and
        max(float(x['celiski_kh']),float(x['celiski_hk']))<.15 for x in audit)
    assert (OUT/'dogrulama.csv').read_bytes()==(OLD/'dogrulama.csv').read_bytes()

def test_142_paket():
    with ZipFile(OUT/'E5_deney.zip') as z:
        assert z.testzip() is None
        for path,h in json.loads(z.read('manifest.json')).items():
            assert hashlib.sha256(z.read(path)).hexdigest()==h
        assert {n for n in z.namelist() if n.endswith('.csv')}=={'e5_veri/egitim.csv','e5_veri/dogrulama.csv'}
        for name in ['egitim.csv','dogrulama.csv']:
            assert z.read('e5_veri/'+name)==(OUT/name).read_bytes()
        assert '2970,300,136' in z.read('E5_deney.ipynb').decode()
