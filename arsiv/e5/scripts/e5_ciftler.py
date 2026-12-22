"""E3 çiftlerinin kimlikleri ve bağımsız, çift yönlü yerel NLI ölçümü.

python -X utf8 scripts/e5_ciftler.py
Yalnız ölçümü yeniden üretmek için onnxruntime, tokenizers ve belgelenen
model dosyaları gerekir. Veriler yerel kalır. Model uzaktan kod çalıştırmaz.
"""
from pathlib import Path
import csv
import hashlib
import json
import re

if __package__:
    from .sade_filtreler import sayilar, olumsuz
else:
    from sade_filtreler import sayilar, olumsuz

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'data/processed'
D = P / 'e5_aday'
REV = '8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c'
MODEL = Path.home() / '.cache' / 'hukuk_e5_nli' / REV
NLI = D / 'nli.csv'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def oku(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def ciftler():
    manifest = json.loads((P / 'surumler/v1_e1_e2_e3/MANIFEST.json').read_text(encoding='utf-8'))
    kayit = json.loads((ROOT / 'hukuki_model_e3/egitim_bilgisi.json').read_text(encoding='utf-8'))
    for dosya in ('sentetik_modern_sade.csv', 'egitim_gercek.csv', 'test_modern_insan.csv', 'test_gercek.csv'):
        if sha(P / dosya) != manifest['dosyalar'][dosya]['sha256']:
            raise ValueError(f'E3 girdi dosyası değişmiş: {dosya}')
    test = {r['original'].strip() for f in ('test_modern_insan.csv', 'test_gercek.csv') for r in oku(P / f)}
    rows = {}
    for grup, dosya in [('M', 'sentetik_modern_sade.csv'), ('K', 'egitim_gercek.csv')]:
        for i, r in enumerate(oku(P / dosya), 2):
            a, b = r['original'].strip(), r['simplified'].strip()
            if not a or not b or a in test:
                continue
            if grup == 'M':
                if r['kume'] != 'egitim':
                    continue
                kanun, madde = r['kanun'], r['madde']
            else:
                if sayilar(a) != sayilar(b) or olumsuz(a) != olumsuz(b):
                    continue
                kanun, madde = re.search(r'-(\d+) .*-> (\d+)', r['source']).groups()
            idx = f'{grup}{i:04}'
            rows[idx] = dict(id=idx, dosya=dosya, kayit=i, original=a, simplified=b,
                             source=r['source'], kanun=kanun, madde=madde, kaynak_turu=r['kaynak_turu'])
    for k, tur in [('M','sentetik_modern'), ('K','eski_yeni_sadelestir')]:
        if sum(i.startswith(k) for i in rows) != kayit['egitim'][tur]:
            raise ValueError(f'E3 sayısı farklı: {tur}')
    return rows


def havuz():
    """E3 ve ek eski-yeni eğitim dosyalarını tekilleştir, kökenlerini kaybetme."""
    rows = ciftler()
    lookup = {(x['original'], x['simplified']): i for i, x in rows.items()}
    for x in rows.values():
        x['yerler'] = [f"{x['dosya']}#{x['kayit']}"]
        x['e3'] = True
    if sha(P / 'egitim_gercek_v2.csv') != '3d5e6c9c55591bee3366fdaf53c952dc3e271d1e247cf52d6e312c488f6558cc':
        raise ValueError('V2 eğitim dosyası değişmiş')
    for grup, dosya in [('V', 'egitim_gercek_v2.csv'), ('K', 'egitim_gercek.csv')]:
        for n, x in enumerate(oku(P / dosya), 2):
            key = x['original'].strip(), x['simplified'].strip()
            yer = f'{dosya}#{n}'
            if key in lookup:
                row = rows[lookup[key]]
                if row['source'] != x['source']:
                    raise ValueError(f'Çelişen köken {yer}')
                if yer not in row['yerler']:
                    row['yerler'].append(yer)
                continue
            kanun, madde = re.search(r'-(\d+) .*-> (\d+)', x['source']).groups()
            idx = f'{grup}{n:04}'
            lookup[key] = idx
            rows[idx] = dict(x, id=idx, dosya=dosya, kayit=n, kanun=kanun,
                             madde=madde, yerler=[yer], e3=False,
                             original=key[0], simplified=key[1])
    return rows


def hesapla(pairs, yol):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    for name, digest in [('model_quantized.onnx', '27c39e884c14b03cf46cfc5485971b6db70ff330220d93dfe729c63fde43af0e'),
                         ('tokenizer.json', '3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810')]:
        if sha(MODEL / name) != digest:
            raise ValueError(f'Beklenmeyen NLI dosyası: {name}')
    tokenizer = Tokenizer.from_file(str(MODEL / 'tokenizer.json'))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 6
    opt.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(MODEL / 'model_quantized.onnx'), opt, providers=['CPUExecutionProvider'])
    inputs = [s.name for s in sess.get_inputs()]
    print(inputs, flush=True)
    yol.parent.mkdir(exist_ok=True, parents=True)
    with yol.open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'token', 'kaynak_hedef', 'hedef_kaynak', 'celiski_kh', 'celiski_hk'])
        for i, (idx, a, b) in enumerate(pairs, 1):
            enc = tokenizer.encode_batch([(a, b), (b, a)])
            n = len(enc[0].ids)
            if n > 512:
                w.writerow([idx, n, '', '', '', ''])
                continue
            data = {'input_ids': np.array([x.ids for x in enc], dtype=np.int64),
                    'attention_mask': np.ones((2, n), dtype=np.int64),
                    'token_type_ids': np.array([x.type_ids for x in enc], dtype=np.int64)}
            y = sess.run(None, {k:data[k] for k in inputs})[0].astype(float)
            p = np.exp(y-y.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            w.writerow([idx, n, *[f'{v:.6f}' for v in (*p[:,0], *p[:,2])]])
            if i % 100 == 0:
                print(i, flush=True)
                f.flush()


if __name__ == '__main__':
    import sys
    ek = '--ek' in sys.argv
    hesapla([(i, x['original'], x['simplified']) for i, x in havuz().items()
             if x['e3'] != ek], D / 'nli_ek.csv' if ek else NLI)
