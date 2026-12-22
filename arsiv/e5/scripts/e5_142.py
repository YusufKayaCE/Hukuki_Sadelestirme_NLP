"""python -X utf8 -B -m scripts.e5_142"""
import json,sys,ast
from collections import Counter
from scripts.e5_ornek200 import OUT as OLD,BASE,oku,ROOT
from scripts.e5_inceleme_225 import (yaz,kimlik,hesapla,sha,bicim_ve_kural_denetle,dagilim,
    karsilastir,koruma,Tokenizer,TOKEN,ONEK,atesman,kopya_orani)
OUT=OLD.parent/'deney_v2'

def olc():
    tok=Tokenizer.from_file(str(TOKEN))
    tok.no_padding()
    tok.no_truncation()
    xs=oku(OLD/'izleme.csv')+oku(OLD/'ayrilan.csv')
    assert len(xs)==len({x['id'] for x in xs})==142
    records=[]
    for f in sorted(OUT.glob('tur_*.json'),key=lambda path:int(path.stem.split('_')[1])):
        pairs=[]
        for i,(idx,note,b) in json.loads(f.read_text(encoding='utf8')).items():
            x=xs[int(i)-1]
            assert idx==x['id']
            a=x['kaynak']
            if b and b!=x['hedef']:pairs.append((kimlik(idx,a,b),a,b))
            records.append(dict(no=int(i),id=idx,grup='izleme' if int(i)<=83 else 'ayrılan',
                tur=f.stem,kaynak=a,once=x['hedef'],oneri=b,gerekce=note))
        p=OUT/(f.stem.replace('tur','nli')+'.csv')
        if pairs and not p.exists():hesapla(pairs,p)
    scores={r['id']:r for f in OUT.glob('nli_*.csv') for r in oku(f)}
    prev={x['id']:x for x in oku(BASE/'egitim_nli.csv')}
    for r in records:
        i,a,b=r['id'],r['kaynak'],r['oneri']
        if not b:
            r['uyari']='Editör kararı'
            continue
        if b==r['once']:
            q=prev[i]
            p=dict(kaynak_hedef=q['ileri'],hedef_kaynak=q['geri'],celiski_kh=q['celiski_kh'],celiski_hk=q['celiski_hk'])
        else:p=scores[kimlik(i,a,b)]
        e,u=bicim_ve_kural_denetle(a,b,p,len(tok.encode(ONEK+a).ids),len(tok.encode(b).ids))
        r.update(uyari=' | '.join(e+u),okuma=round(atesman(b)-atesman(a),2),ortusme=round(kopya_orani(a,b),3),
            **{k:p[k] for k in ('kaynak_hedef','hedef_kaynak','celiski_kh','celiski_hk')})
    return records

def uret(t):
    from scripts.e5_deney_paket import main as paket
    v8=oku(BASE/'egitim.csv')
    assert sha(BASE/'egitim.csv')=='4aae4db2447498c437b05c9261bc802ba187c3740c0c824d87ff107d63eaddad'
    eski=oku(OLD/'egitim.csv')
    once_dis={x['id'] for x in oku(OLD/'ayrilan.csv')}
    assert len(eski)==2914 and [x for x in v8 if x['id'] not in once_dis]==eski
    son={x['id']:x.copy() for x in t}
    assert len(son)==142 and set(son)=={r['id'] for r in oku(OLD/'izleme.csv')}|once_dis
    veri=[]
    p={x['id']:x for x in oku(BASE/'egitim_nli.csv')}
    for x in v8:
        i=x['id']
        if i in son:
            r=son[i]
            assert (r['kaynak'],r['once'])==(x['original'],x['simplified'])
            r['kanun']=x['kanun']
            r['madde']=x['madde']
            if r['uyari']:
                r['karar']='dışarıda kaldı' if i in once_dis else 'çıkarıldı'
                continue
            if r['once']==r['oneri']:
                assert i not in once_dis
                r['karar']='korundu'
            else:
                x=dict(x,simplified=r['oneri'],duzeltildi='1')
                r['karar']='düzeltilip eklendi' if i in once_dis else 'düzeltildi'
                p[i]=dict(id=i,ileri=r['kaynak_hedef'],geri=r['hedef_kaynak'],celiski_kh=r['celiski_kh'],celiski_hk=r['celiski_hk'])
        veri.append(x)
    assert len(veri)==len({x['id'] for x in veri}) and not any(x['id']=='M0181' for x in veri)
    rows=sorted(son.values(),key=lambda x:x['no'])
    audit=[p[x['id']] for x in veri]
    assert all(min(float(x['ileri']),float(x['geri']))>=.25 and max(float(x['celiski_kh']),float(x['celiski_hk']))<.15 for x in audit)
    dev=OLD/'dogrulama.csv'
    assert sha(dev)==sha(BASE/'dogrulama.csv')
    es=karsilastir(veri,oku(dev),koruma()[1])
    assert {(x['tur'],x['id'],x['diger']) for x in es}<={
        ('yakın','M0989/original','M0138/original'),('yakın','M1658/original','M1118/original')},es
    (OUT/'dogrulama.csv').write_bytes(dev.read_bytes())
    yaz(OUT/'egitim.csv',veri)
    yaz(OUT/'egitim_nli.csv',audit)
    yaz(OUT/'dagilim.csv',dagilim(veri))
    for f,g in [('kararlar',rows),('denemeler',t),('ayrilan',[r for r in rows if r['uyari']]),
                ('duzeltilen',[r for r in rows if not r['uyari'] and r['oneri']!=r['once']]),
                ('eklenen',[r for r in rows if r['karar']=='düzeltilip eklendi'])]:
        fields=dict.fromkeys(dict.fromkeys(k for x in g for k in x),'')
        yaz(OUT/(f+'.csv'),[{**fields,**x} for x in g])
    say=Counter(r['karar'] for r in rows)
    lines=['E5 | 83 izleme ve 59 ayrılmış çift',*(f'{k} — {v}' for k,v in say.items()),
           f'Eğitim 2914 → {len(veri)}. Doğrulama 436, değişmedi.',
           f'Yeni metin ölçümü {sum(bool(r["oneri"]) and r["oneri"]!=r["once"] for r in t)}. Değişmeyenler için kayıtlı NLI kullanıldı.',
           'Kabul için son öneride tüm proje kontrolleri uyarısız olmalı. Otomatik ret tek başına hukuki hata kanıtı değildir.',
           'Hukukçu doğrulaması yapılmadı. Eğitim başlatılmadı. Test verisi pakete alınmadı.',
           f'Önceki eğitim SHA-256 {sha(OLD/"egitim.csv")}',f'Yeni eğitim SHA-256 {sha(OUT/"egitim.csv")}']
    print(lines[:8])
    (OUT/'RAPOR.txt').write_text(chr(10).join(lines),encoding='utf-8-sig')
    for r in rows:
        lines.extend(['',f"{r['no']} | {r['id']} | {r['kanun']} md. {r['madde']} | {r['grup']} | {r['karar']}",
            'Kaynak — '+r['kaynak'],'Eski hedef — '+r['once'],'Gerekçe — '+r['gerekce']])
        for z in t:
            if z['id']==r['id'] and z['oneri']:
                lines.extend([z['tur']+' — '+z['oneri'],'Uyarı — '+(z['uyari'] or 'yok'),
                    f"NLI {z['kaynak_hedef']} / {z['hedef_kaynak']}, çelişki {z['celiski_kh']} / {z['celiski_hk']}, Ateşman farkı {z['okuma']}, örtüşme {z['ortusme']}"])
        lines.append('Eğitim hedefi — '+('yok, '+r['uyari'] if r['uyari'] else r['oneri']))
    (OUT/'DEGISIKLIKLER.txt').write_text(chr(10).join(lines),encoding='utf-8-sig')
    cell=json.loads((OLD/'E5_deney.ipynb').read_text(encoding='utf8'))['cells'][6]
    limits=ast.literal_eval(next(x for x in cell['source'] if x.startswith('limit = ')).split('=',1)[1].strip())
    (OUT/'esikler.json').write_text(json.dumps(limits),encoding='utf8')
    paket(OUT)

if __name__=='__main__':
    t=olc()
    d={x['no']:x for x in t}
    print(len(d),[(n,x['uyari']) for n,x in d.items() if x['uyari']])
    if '--uret' in sys.argv:uret(t)
