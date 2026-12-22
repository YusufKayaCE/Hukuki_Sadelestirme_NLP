from collections import Counter
from scripts.e5_denge import DIR, NEW, TUR, oku, planla, profiller


def test_egitim_verisi_ayni():
    eski=oku(NEW)
    yeni=oku(DIR/'egitim_agirlikli.csv')
    assert len(eski)==len(yeni)==2307
    assert eski==[{k:v for k,v in x.items() if k!='agirlik'} for x in yeni]
    assert sum(float(x['agirlik']) for x in yeni)==len(eski)


def test_plan_tekrarlanabilir():
    veri, p=profiller()
    plan=planla(p)
    assert planla(p)==plan
    kayit=oku(DIR/'tur_plani.csv')
    assert len(kayit)==TUR*len(veri)
    for i,s in enumerate(plan,1):
        assert len(s)==2307 and all(a!=b for a,b in zip(s,s[1:]))
        assert s==[x['id'] for x in kayit if int(x['tur'])==i]
    say=Counter(x['id'] for x in kayit)
    assert say=={x['id']:x['gosterim'] for x in p}
    assert all(4<=x['gosterim']<=(8 if x['artis_yok'] else 12) for x in p)
    assert all(not x['uyari'] or x['agirlik']<=1 for x in p)
    assert len({(x['kanun'],x['madde']) for x in p})==1495


def test_denge():
    p=oku(DIR/'profil.csv')
    for grup in (lambda x:x['kanun']=='4857', lambda x:x['kanun']=='6502',
                 lambda x:int(x['kaynak_kelime'])>=40, lambda x:x['bolme']=='1'):
        g=[x for x in p if grup(x)]
        assert sum(float(x['agirlik']) for x in g)>len(g)
    assert {x['id'] for x in oku(DIR/'yuksek_ortusme.csv')}=={
        x['id'] for x in p if float(x['kopya'])>=.85}
