import json
from zipfile import ZipFile
from scripts.e5_ornek200 import OUT,BASE,oku,ornek
from scripts.e5_secim import satir,puan,AGIRLIK
from scripts.e5_deney_paket import sha

def test_ornek_ve_ayirma():
    g=oku(OUT/'inceleme_200.csv')
    assert [x['id'] for x in g]==[x['id'] for x in ornek()]
    assert len({x['id'] for x in g})==200
    assert len(oku(OUT/'tabaka.csv'))==24
    assert min(int(x['ornek']) for x in oku(OUT/'tabaka.csv'))>0
    park={x['id'] for x in oku(OUT/'ayrilan.csv')}
    assert len(park)==59 and {x['id'] for x in g if x['etiket'] in 'RT'}<=park
    assert oku(OUT/'egitim.csv')==[x for x in oku(BASE/'egitim.csv') if x['id'] not in park]
    assert len(oku(OUT/'egitim.csv'))==2914
    assert (OUT/'dogrulama.csv').read_bytes()==(BASE/'dogrulama.csv').read_bytes()

def test_yapilar():
    d=oku(OUT/'e3_kapsam.csv')
    assert len(d)==len({x['no'] for x in d})==20
    assert all(int(x['once'])>=int(x['sonra'])>=int(x['madde']) for x in d)
    assert sum(int(x['adet']) for x in oku(OUT/'dagilim.csv')[1:])==2914

def test_kritik_kontroller():
    a='İşçi iki gün içinde başvurabilir.'
    n=(.99,.98,0,0)
    for b in ['İşçi üç gün içinde başvurabilir.','İşçi iki ay içinde başvurabilir.',
              'İşçi iki gün içinde başvurur.','İşveren iki gün içinde başvurabilir.','']:
        r=satir(a,b,n)
        assert r['kritik'] and puan([r],100,dict(kritik=8,nli_risk=14,olumsuz=1))['secim_skoru']<0
    assert satir(a,a,(0,0,1,1))['nli_risk']==0
    assert satir(a,'Farklı bir metin.',(.24,.9,0,0))['nli_risk']
    assert satir(a,'Farklı bir metin.',(.99,.99,.15,0))['nli_risk']
    assert sum(AGIRLIK.values())==100

def test_secim_ve_paket():
    ref,copy=oku(OUT/'kalibrasyon.csv')
    assert ref['uygun']=='1' and copy['uygun']=='0'
    assert float(ref['ham'])>float(copy['ham'])
    with ZipFile(OUT/'E5_deney.zip') as z:
        assert z.testzip() is None
        files=json.loads(z.read('manifest.json'))
        assert set(files)==set(z.namelist())-{'manifest.json'}
        for k,v in files.items():assert sha(z.read(k))==v
        assert {k for k in files if k.endswith('.csv')}=={'e5_veri/egitim.csv','e5_veri/dogrulama.csv'}
        for name in ('egitim.csv','dogrulama.csv'):
            assert z.read('e5_veri/'+name)==(OUT/name).read_bytes()
        cells=[''.join(x['source']) for x in json.loads(z.read('E5_deney.ipynb'))['cells']]
        assert 'trainer.train(' not in ''.join(cells[:7])
        assert 'resume_from_checkpoint' in cells[7] and 'best_metric<0' in cells[8]
        assert '2914,300,136' in cells[4] and 'eski_secim_skoru' in cells[6]
