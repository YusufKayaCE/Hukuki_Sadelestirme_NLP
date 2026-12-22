import hashlib, io, json, zipfile
import pytest
from calistir import yer
from scripts.e5_pilot_drive import PILOT, OUT, KAYDET, YOL, AGIRLIK, MODEL_KAYDET
from scripts.e5_pilot_agirlik import pilot_kontrol, pilot_yaz, pilot_geri_al

def test_drive_okuma(tmp_path):
    c=[''.join(x['source']) for x in json.loads((OUT/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells']]
    assert YOL in c[3] and 'drive.mount' in c[3] and 'files.upload' not in ''.join(c)
    assert yer("scripts/"+AGIRLIK.name).read_text(encoding="utf8") in c[3]
    assert 'KAYITLI_MODEL = ""' in c[3]
    assert len(c)==11 and c[8]==MODEL_KAYDET and KAYDET in c[9]
    assert 'trainer.predict(val_ds' in c[9] and 'pilot_kontrol' in c[10]
    assert 'files.download' not in ''.join(c)
    egitim=''.join(json.loads((PILOT/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells'][7]['source'])
    assert egitim[egitim.index("model.config.use_cache"):egitim.index("pilot_basladi=True")] in c[7]
    assert ''.join(c).count('trainer.train(')==1 and 'if not KAYITLI_MODEL:' in c[7]
    ns=dict(globals())
    exec(c[3][c[3].index('beklenen ='):c[3].index('veri=Path')],ns)
    ns['ac']((OUT/'E5_pilot_veri.zip').read_bytes(),tmp_path)
    assert len(list(tmp_path.iterdir()))==8 and (tmp_path/"uretim_koruma.py").is_file()

def test_drive_kayit(tmp_path,monkeypatch):
    import datetime
    class SabitSaat(datetime.datetime):
        @classmethod
        def now(cls,tz=None):
            return cls(2026,12,20,20,0,0,tzinfo=tz)
    monkeypatch.setattr(datetime,"datetime",SabitSaat)
    ns=dict(klasor=tmp_path,hedef=tmp_path/'test.zip')
    for i in range(2):
        ns['hedef'].write_bytes(bytes([i]))
        exec(KAYDET,ns)
    assert sorted(p.read_bytes() for p in tmp_path.glob('E5_pilot_sonuc_*.zip'))==[bytes([0]),bytes([1])]
    assert ns['sonuc_dosya'].name.endswith('_1.zip')

def test_pilot_tokenizer_457(tmp_path):
    cell=lambda folder: ''.join(json.loads((folder/'E5_pilot.ipynb').read_text(encoding='utf8'))['cells'][5]['source'])
    assert cell(PILOT)==cell(OUT)
    with zipfile.ZipFile(OUT/'E5_pilot_veri.zip') as z:
        for name in ('tokenizer_config.json','tokenizer.json'):
            z.extract(name,tmp_path)
    cfg=tmp_path/'tokenizer_config.json'
    old=cfg.read_bytes()
    assert json.loads(old)['extra_special_tokens']==[]
    ns=dict(json=json,veri=tmp_path)
    code=cell(OUT)
    from transformers import AutoTokenizer
    ns['AutoTokenizer']=AutoTokenizer
    exec(code[code.index('tok_ayar ='):code.index('def preprocess')],ns)
    assert ns['tok_ek']=={'extra_special_tokens':{}}
    assert cfg.read_bytes()==old
    cfg.write_text(json.dumps({'extra_special_tokens':{'image_token':'<image>'}}))
    exec(code[code.index('tok_ayar ='):code.index('tokenizer = AutoTokenizer')],ns)
    assert ns['tok_ek']=={}


def test_model_yaz_ve_geri_al(tmp_path):
    import torch
    from transformers import MT5Config, MT5ForConditionalGeneration, AutoTokenizer
    with zipfile.ZipFile(OUT/"E5_pilot_veri.zip") as z:
        for ad in ("tokenizer.json", "tokenizer_config.json"):
            z.extract(ad, tmp_path)
    tok=AutoTokenizer.from_pretrained(str(tmp_path), local_files_only=True, extra_special_tokens={})
    model=MT5ForConditionalGeneration(MT5Config(
        vocab_size=250112,d_model=8,d_ff=16,d_kv=4,num_heads=1,num_layers=1,
        decoder_start_token_id=0,tie_word_embeddings=False))
    model.generation_config.update(num_beams=4,max_length=256,early_stopping=True)
    paket={"egitim.csv":"yerel"}
    yer,kayit=pilot_yaz(tmp_path,tmp_path,model,tok,paket,186,{"loss":1.0},[{"step":186}],{}, {})
    yol,geri,yuklu=pilot_geri_al(tmp_path,yer.name,paket,tok)
    assert yer==yol and kayit==geri and geri["gecmis"]==[{"step":186}]
    assert yuklu.generation_config.num_beams==4
    assert all(torch.equal(x,yuklu.state_dict()[k]) for k,x in model.state_dict().items())
    with pytest.raises(ValueError):
        pilot_kontrol(yer,{"egitim.csv":"baska"})
    with (yer/"model.safetensors").open("ab") as f:
        f.write(b"x")
    with pytest.raises(IOError):
        pilot_geri_al(tmp_path,yer.name,paket,tok)


def test_yarim_egitimi_ve_gecersiz_yolu_reddet(tmp_path):
    with pytest.raises(ValueError):
        pilot_yaz(tmp_path,tmp_path,None,None,{},185,{},[],{}, {})
    with pytest.raises(ValueError):
        pilot_geri_al(tmp_path,"../eski",{},None)
    assert not list(tmp_path.iterdir())
