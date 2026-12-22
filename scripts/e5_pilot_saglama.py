"""V5 için salt okunur Drive denetimi. Argüman olarak Drive V5 dizinini verin."""
import json
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from transformers import AutoTokenizer
from scripts.e5_pilot_agirlik import pilot_kontrol
from scripts.e5_pilot_karsilastir import oku, D, sha

OUT=D/'pilot_analiz_v5'


def main(root):
    log=json.loads((OUT/'kayit.json').read_text(encoding='utf8'))
    yer=root/log['model']
    assert log==pilot_kontrol(yer,log['paket'])
    bilgi=json.loads((OUT/'agirlik_ozet.json').read_text(encoding='utf8'))
    assert bilgi['sha256']==log['dosyalar']['model.safetensors']
    durum={}
    with tempfile.TemporaryDirectory() as d, ZipFile(D/'pilot_drive_v5/E5_pilot_veri.zip') as z:
        for k in ('tokenizer.json','tokenizer_config.json'):
            (Path(d)/k).write_bytes(z.read(k))
        once=AutoTokenizer.from_pretrained(d, local_files_only=True, use_fast=True,extra_special_tokens={})
        sonra=AutoTokenizer.from_pretrained(str(yer),local_files_only=True,use_fast=True)
        assert once.get_vocab()==sonra.get_vocab()
        for ad in ('egitim.csv','dogrulama.csv'):
            data=oku(z.read(ad))
            for tip in ('original','simplified'):
                xs=[r['prefix']+r[tip] if tip=='original' else r[tip] for r in data]
                a=once(xs,truncation=False,padding=False).input_ids
                b=sonra(xs,truncation=False,padding=False).input_ids
                durum[ad+'_'+tip]=dict(n=len(xs),fark=sum(x!=y for x,y in zip(a,b,strict=True)),en_uzun=max(map(len,a)))
    durum['vocab']=len(sonra)
    durum['sha256']=bilgi['sha256']
    nb=json.loads((root/'E5_pilot_v5_agirlikli.ipynb').read_text(encoding='utf8'))
    local=json.loads((D/'pilot_drive_v5/E5_pilot.ipynb').read_text(encoding='utf8'))
    durum['degisen_hucre']=[i for i,(a,b) in enumerate(zip(nb['cells'],local['cells'],strict=True))
                            if ''.join(a['source']).strip()!=''.join(b['source']).strip()]
    msg=json.dumps(nb['cells'][-1]['outputs'],ensure_ascii=False)
    assert 'PİLOT TAMAMLANDI' in msg and log['model'] in msg
    durum['sonuc']=[p.name for p in root.glob('E5_pilot_sonuc_*.zip') if p.name in msg]
    assert len(durum['sonuc'])==1
    durum['sonuc_sha256']=sha((root/durum['sonuc'][0]).read_bytes())
    (OUT/'saglama.json').write_text(json.dumps(durum,ensure_ascii=False,indent=2),encoding='utf8')
    print(durum)

if __name__=='__main__':
    main(Path(sys.argv[1]))
