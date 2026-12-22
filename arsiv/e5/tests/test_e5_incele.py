"""E5 veri incelemesi. Testler ağ veya model çalıştırması gerektirmez."""
from calistir import yer
import json
from collections import Counter

import pytest

from scripts.e5_incele import (D, P, ROOT, YAMA, SON, ONEK, anahtar, cakisma, denetle,
                               duzelt, havuz, kimlik, korunan, maddeler, oku, sha)


@pytest.fixture(scope='module')
def veri():
    return (havuz(), {x['id']: x for x in oku(D/'satir_denetimi.csv')},
            oku(D/'egitim_e5_aday.csv'), oku(D/'inceleme.csv'))


def test_tum_kaynaklar_izlenebilir(veri):
    rows, rapor, aday, ayri = veri
    assert len(rapor) == len(rows) == 3870
    assert sum(x['e3'] for x in rows.values()) == 3006
    assert len(oku(D/'satir_denetimi.csv')) == len(rapor)
    assert Counter(x['id'] for x in aday + ayri) == Counter(rows.keys())
    iz = []
    for i, x in rows.items():
        z = rapor[i]
        assert z['original'] == x['original'] and z['onceki_hedef'] == x['simplified']
        assert z['yerler'].split(' | ') == x['yerler']
        iz.extend(x['yerler'])
        assert z['ilk_kaynak_hedef'] and z['ilk_hedef_kaynak']
        assert z['son_kaynak_hedef'] and z['son_hedef_kaynak']
    beklenen = [f'{dosya}#{n}' for dosya in ('sentetik_modern_sade.csv',
                'egitim_gercek.csv', 'egitim_gercek_v2.csv')
                for n, x in enumerate(oku(P/dosya), 2) if x.get('kume', 'egitim') == 'egitim']
    assert len(iz) == len(beklenen) == 4619
    assert set(iz) == set(beklenen)


def test_egitim_izolasyonu(veri):
    rows, rapor, aday, ayri = veri
    koruma = korunan()
    gorulen = set()
    assert aday and ayri
    assert all(z['durum'] != 'aday' and z == rapor[z['id']] for z in ayri)
    for x in aday:
        i = x['id']
        z = rapor[i]
        assert i.startswith('M') and x['kume'] == 'egitim' and x['prefix'] == ONEK
        assert x['original'] == rows[i]['original']
        assert x['simplified'] == z['son_hedef']
        assert not cakisma(koruma, rows[i], x['simplified'])
        assert z['durum'] == 'aday' and not (z['son_uyari'] or z['cakisma'] or z['tekrar'])
        assert max(int(z['kaynak_token']), int(z['hedef_token'])) <= 256
        assert float(z['okunabilirlik_farki']) > 0
        for s in [x['original'], x['simplified']]:
            assert anahtar(s) not in gorulen
            gorulen.add(anahtar(s))


def test_yama_ve_defter_bire_bir(veri):
    _, rapor, _, _ = veri
    yama = json.loads(YAMA.read_text(encoding='utf-8'))
    notlar = (D/'DEGISIKLIKLER.txt').read_text(encoding='utf-8-sig')
    olcum = {x['id'] for x in oku(SON)}
    assert len(yama) == len(olcum) == len(oku(SON))
    for i, z in rapor.items():
        eski, yeni = z['onceki_hedef'], z['son_hedef']
        assert (i in yama) == (z['duzeltildi'] == '1') == (eski != yeni)
        if i in yama:
            neden, degisim = yama[i]
            assert neden and neden == z['gerekce']
            assert duzelt(eski, degisim) == yeni
            assert kimlik(i, z['original'], yeni) in olcum
            assert f"Gerekçe   {neden}\nKaynak    {z['original']}\nÖnce      {eski}\nSonra     {yeni}" in notlar


def test_kritik_anlamlar(veri):
    _, r, _, _ = veri
    for i, soz in [('M1659', 'aldığı tarihten itibaren sekiz gün'),
                   ('M1585', 'kayıtlarının dayandığı belgelerde'),
                   ('M0514', 'tefhim veya tebliğ'), ('M0219', 'temerrüde'),
                   ('K0008', 'sulh mahkemesi'), ('K0024', 'kırk sekiz saat'),
                   ('K0085', 'uygulanır'), ('K0640', 'hazır bulunabilir')]:
        assert soz in r[i]['son_hedef']
    assert all(r[i]['durum'] != 'aday' for i in ['M0149','M0294','M2530','M0482'])
    assert 'savcılık' not in r['M0255']['son_hedef']


def test_hatalı_yama_engellenir():
    for s in ['Yok.', 'Bir bir bir.']:
        with pytest.raises(ValueError):
            duzelt(s, [['bir', 'iki']])


def test_iki_yonlu_risk():
    puan = dict(kaynak_hedef='0.17', hedef_kaynak='0.98', celiski_kh='0.01', celiski_hk='0.01')
    a, b = 'Tanık dinlenir.', 'Tanık yarın dinlenir.'
    assert 'NLI ekleme riski' in denetle(a, b, puan)
    puan.update(kaynak_hedef='0.95', hedef_kaynak='0.12')
    assert 'NLI kayıp riski' in denetle(b, a, puan)


def test_madde_ve_metin():
    assert maddeler({'source': 'Kanun 818-6098 (md. 9 -> 10)'}) == {('818','9'), ('6098','10')}
    assert anahtar('İŞÇİ,   hakkı.') == anahtar('işçi hakkı')
    assert cakisma(({anahtar('İşçi hakkı'): {'deneme'}}, {}),
                    {'original':'Başka', 'simplified':'Önce'}, 'İŞÇİ HAKKI.')


def test_manifest():
    meta = json.loads((D/'manifest.json').read_text(encoding='utf-8'))
    for ad, digest in meta['sha256'].items():
        assert sha(yer(ad)) == digest
