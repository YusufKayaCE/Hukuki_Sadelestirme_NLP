import hashlib
import json
from zipfile import ZipFile
from scripts.e5_inceleme_225 import (
    V5, V6, OUT, ESKI, oku, veri, sha, kimlik, uygula, karsilastir, koruma,
)
from scripts.sade_filtreler import sayilar, terim_kaybi, kip_kaybi, kapsam_kaybi, atesman


def test_225_karar_ve_girdiler():
    g=veri()
    r=oku(OUT/'denetim_225.csv')
    assert len(r)==len(g)==225
    for x,y in zip(g,r):
        assert (x['id'],x['original'],x['simplified'],x['hedef']) == (
            y['id'],y['kaynak'],y['once'],y['sonra'])
        assert y['gerekce'] and (y['once']!=y['sonra'])==(y['karar']=='düzeltildi')
    assert oku(V6)==uygula(oku(V5),r)
    d=oku(OUT/'duzeltilen.csv')
    assert len(d)==59
    assert d==[x for x in r if x['once']!=x['sonra']]
    assert len(oku(V6))==2992


def test_yama_terim_ve_boyut():
    for r in oku(OUT/'duzeltilen.csv'):
        a,b=r['kaynak'],r['sonra']
        assert sayilar(a)==sayilar(b)
        assert not any(f(a,b) for f in (kip_kaybi,terim_kaybi,kapsam_kaybi))
        assert atesman(b)>atesman(a)
        assert max(int(r['girdi']),int(r['cikti']))<=256
    t={x['sira']:x['sonra'] for x in oku(OUT/'duzeltilen.csv')}
    assert 'işveren' not in t['32']
    assert 'hemen son verir' in t['43']
    assert 'hâkim tarafından belirlenen duruşmada' in t['125']
    assert 'gibi finansal şirketler' in t['163']
    assert 'her uzatma bir günü geçemez' in t['84'].lower()


def test_225_puan_ve_defter():
    p={x['id']:x for f in OUT.glob('nli_*.csv') for x in oku(f)}
    txt=(OUT/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    assert sha(V6) in txt and sha(OUT/'egitim.csv') in txt
    for r in oku(OUT/'denetim_225.csv'):
        for k in ('id','kaynak','once','ilk_tur','ikinci','sonra','gerekce','son_kural','son_uyari'):
            assert r[k] in txt
        o=p[kimlik(r['id'],r['kaynak'],r['sonra'])]
        for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk'):
            assert r[k]==o[k] and 0<=float(r[k])<=1


def test_225_paket_ve_sizinti():
    t=oku(OUT/'egitim.csv')
    assert t==[x for x in oku(V6) if x['id']!='M0181']
    assert len(t)==2991
    assert sha(ESKI/'dogrulama.csv')==sha(OUT/'dogrulama.csv')
    assert all(x['tur']=='yakın' and x['diger'].endswith('/original')
               for x in karsilastir(t,oku(OUT/'dogrulama.csv'),koruma()[1]))
    with ZipFile(OUT/'E5_hazirlik.zip') as z:
        m=json.loads(z.read('manifest.json'))
        assert set(z.namelist())==set(m)|{'manifest.json'}
        for ad,h in m.items():
            assert hashlib.sha256(z.read(ad)).hexdigest()==h
        assert z.read('e5_veri/egitim.csv')==(OUT/'egitim.csv').read_bytes()
        assert sha(OUT/'egitim.csv') in z.read('E5_egitim.ipynb').decode()
