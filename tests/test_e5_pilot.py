from scripts.e5_pilot import OUT,BASE
from zipfile import ZipFile
import json,ast,hashlib

def test_pilot_zip():
    with ZipFile(OUT/'E5_pilot_veri.zip') as z,ZipFile(BASE/'E5_deney.zip') as full:
        assert z.testzip() is None
        assert {k for k in z.namelist() if k.endswith('.csv')}=={'egitim.csv','dogrulama.csv'}
        assert len(z.namelist())==8 and "uretim_koruma.py" in z.namelist()
        for k in z.namelist():
            assert z.read(k)==full.read('e5_veri/'+k)
        assert z.read('egitim.csv')==(BASE/'egitim.csv').read_bytes()
        hashes={k:hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()}
        s=''.join(json.loads((OUT/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells'][3]['source'])
        assert ast.literal_eval(s.split('beklenen = ')[1].splitlines()[0])==hashes

def test_pilot_sinir():
    c=[''.join(x['source']) for x in json.loads((OUT/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells']]
    assert len(c)==10
    for i,s in enumerate(c[1:],1):
        compile('\n'.join(l for l in s.splitlines() if not l.startswith(('!','%'))),str(i),'exec')
    assert [i for i,x in enumerate(c) if 'trainer.train(' in x]==[7]
    assert 'num_train_epochs=1,' in c[7] and "save_strategy='no'" in c[7]
    assert 'trainer.predict(val_ds' in c[8] and 'files.download' in c[9]
    assert not any(k in ''.join(c) for k in ['drive.mount','save_model','resume_from_checkpoint','hukuki_model_e3'])
