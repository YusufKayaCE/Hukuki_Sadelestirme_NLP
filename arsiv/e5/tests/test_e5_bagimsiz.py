from scripts.e5_bagimsiz import (
    NEW, O, V4, anahtar, cakisma, ek_risk, kimlik, korunan, oku, sha, veri,
)


def test_kaynak_ve_sira():
    eski, ek, yama = veri()
    assert sha(NEW) == '9d196892f52bc5f8e9f26cf3fcda586e11cf9fd29557ef6a9bfabc654d8519fd'
    assert oku(V4)[:2307] == eski
    rapor = oku(O/'denetim_705.csv')
    assert len(rapor) == 705
    for n, (r, x) in enumerate(zip(rapor, ek), 1):
        assert (int(r['sira']), r['id'], r['kaynak'], r['once']) == (
            n, x['id'], x['original'], x['simplified'])
        assert (r['gerekce'], r['sonra']) == yama.get(x['id'], ('', x['simplified']))


def test_ayrim_ve_hedefler():
    eski, ek, yama = veri()
    rapor = oku(O/'denetim_705.csv')
    assert oku(O/'ayrilan.csv') == [r for r in rapor if r['son_risk']]
    assert oku(O/'duzeltilen.csv') == [r for r in rapor if r['gerekce']]
    beklenen = eski.copy()
    for x, r in zip(ek, rapor):
        if r['son_risk']:
            assert r['karar'] == 'ayrıldı'
        elif x['id'] in yama:
            assert r['karar'] == 'düzeltildi'
            beklenen.append(dict(x, simplified=yama[x['id']][1], duzeltildi='1'))
        else:
            assert r['karar'] == 'korundu'
            beklenen.append(x)
    assert oku(V4) == beklenen


def test_sizinti_ve_tekrar():
    eski, _, _ = veri()
    gorulen = {anahtar(x[k]) for x in eski for k in ('original', 'simplified')}
    k = korunan()
    for x in oku(V4)[2307:]:
        assert not cakisma(k, x, x['simplified'])
        for alan in ('original', 'simplified'):
            a = anahtar(x[alan])
            assert a and a not in gorulen
            gorulen.add(a)


def test_olcum_ve_notlar():
    puan = {x['id']: x for f in [O/'ilk_nli.csv', *O.glob('puan*.csv')] for x in oku(f)}
    notlar = (O/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    assert sha(V4) in notlar
    for r in oku(O/'denetim_705.csv'):
        assert r['id'] in notlar and r['once'] in notlar and r['sonra'] in notlar
        assert r['gerekce'] in notlar and r['son_risk'] in notlar
        for ad, alan in [('ilk', 'once'), ('son', 'sonra')]:
            p = puan[kimlik(r['id'], r['kaynak'], r[alan])]
            for k in ('kaynak_hedef', 'hedef_kaynak', 'celiski_kh', 'celiski_hk'):
                assert p[k] == r[ad+'_'+k] and 0 <= float(p[k]) <= 1


def test_ek_risk():
    assert ek_risk('Şikâyet veya taksir', 'Şikâyet ve taksir')
    assert ek_risk('Bilirkişi raporu', 'Uzman raporu')
    assert not ek_risk('İbraz eder.', 'Sunar.')
    assert not ek_risk('A veya B', 'A ya da B')
