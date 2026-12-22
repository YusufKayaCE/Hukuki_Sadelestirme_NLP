from scripts.e5_doksaniki import (
    V3, V4, V5, OUT, oku, veri, sha, anahtar, korunan, cakisma,
)


def test_doksaniki_ayrim():
    g = veri()
    d = oku(OUT/'denetim_92.csv')
    assert [x['id'] for x in g] == [x['id'] for x in d]
    assert oku(OUT/'ayrilan.csv') == [x for x in d if x['risk']]
    assert all((x['karar']=='eklendi') == (not x['risk']) for x in d)
    orig = {x['id']:x for x in oku(V3)[2307:]}
    yeni = [dict(orig[x['id']], simplified=x['hedef'], duzeltildi='1')
            for x in d if not x['risk']]
    assert yeni == oku(OUT/'eklenen.csv')
    assert oku(V5) == oku(V4) + yeni
    assert not {x['id'] for x in oku(V5)} & {x['id'] for x in d if x['risk']}


def test_doksaniki_olcum():
    g = veri()
    p = {x['id']:x for x in oku(OUT/'son_nli.csv')}
    assert len(p) == len(g) == 92
    for x,r in zip(g,oku(OUT/'denetim_92.csv')):
        assert r['hedef'] == x['hedef']
        for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk'):
            assert p[x['anahtar']][k] == r[k]
        if not r['risk']:
            assert float(r['atesman_fark']) > 0 and float(r['kopya']) < .85
            assert min(float(r[k]) for k in ('kaynak_hedef','hedef_kaynak')) >= .25
            assert max(float(r[k]) for k in ('celiski_kh','celiski_hk')) < .15


def test_doksaniki_koruma():
    koruma = korunan()
    once = {anahtar(x[k]) for x in oku(V4) for k in ('original','simplified')}
    for x in oku(OUT/'eklenen.csv'):
        assert not cakisma(koruma,x,x['simplified'])
        for k in ('original','simplified'):
            s = anahtar(x[k])
            assert s and s not in once
            once.add(s)


def test_doksaniki_notlar():
    txt = (OUT/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    assert sha(V5) in txt and sha(V4) in txt
    for r in oku(OUT/'denetim_92.csv'):
        for k in ('id','kaynak','ilk','onceki_oneri','ilk_tur','ikinci','hedef','gerekce','karar','risk'):
            assert r[k] in txt


def test_terim_ve_kapsam():
    d = {x['sira']:x['hedef'] for x in oku(OUT/'denetim_92.csv')}
    for n, terimler in {
        '598': ['def’i', 'kesilmişse', 'yeniden'],
        '481': ['mağdurun şikâyeti üzerine', 'üç aydan bir yıla kadar'],
        '704': ['süresinde oy ve görüş', 'bilirkişilik bölge kuruluna'],
        '642': ['on yıldan az olmamak üzere', 've bin günden yirmi bin güne kadar'],
        '57': ['eğitim saatleri dışında','günde iki saat ve haftada on saat'],
    }.items():
        assert all(t in d[n] for t in terimler)
