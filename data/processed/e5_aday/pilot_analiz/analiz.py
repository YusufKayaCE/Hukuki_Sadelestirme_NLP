"""python -X utf8 -B -m data.processed.e5_aday.pilot_analiz.analiz"""
from .yeniden_nli import mapping
from .sira_kontrol import D,a,b,rows,sim,n
from scripts.e5_incele import yaz,oku
from scripts.e5_secim import satir,puan
from scripts import sade_filtreler as sf
from src import anlam_koruma as ak
import numpy as np,json,re
from collections import Counter
from statistics import mean,median

def metrikler():
    c=json.loads((D.parent/'pilot_drive/E5_pilot.ipynb').read_text(encoding='utf8'))['cells'][6]
    ns=dict(np=np,Counter=Counter,re=re,sayilar=sf.sayilar,olumsuz=sf.olumsuz)
    exec(''.join(c['source']).split('VAL_SRC, VAL_REF =')[0],ns)
    return ns

def main():
    sir,rap=mapping()
    data=oku(D/'esleme.csv')
    assert len(data)==436 and all(int(r['no'])==i+1 and r['original']==a[i] and r['pilot']==b[sir.index(i)] for i,r in enumerate(data))
    fn=metrikler()
    sari,at,copy=[fn[k] for k in ('sari','atesman','copy_ratio')]
    details=[]
    for r in data:
        x,y,z=r['original'],r['pilot'],r['simplified']
        i=int(r['no'])-1
        k,h=map(sf.kucuk,[x,y])
        dx,dy,dz=[len(t.split()) for t in (x,y,z)]
        def sentences(t):return len(re.findall(r'[.?!]+(?=\s|$)',t))
        multi=sentences(x)>1
        rr=dict(r,kelime=dx,cikti_kelime=dy,ref_kelime=dz,boy='40+' if dx>=40 else '20-39' if dx>=20 else '1-19',
            coklu=int(multi),yaridan_kisa=int(dy<dx*.5),boldu=int(sentences(y)>sentences(x)),ref_boldu=int(sentences(z)>sentences(x)),
            sari=sari(x,y,z),eski_sari=sari(x,b[i],z),kopya_sari=sari(x,x,z),
            ortak=100*copy(x,y),ref_ortak=100*copy(x,z),okunur=at(y)-at(x),ref_okunur=at(z)-at(x),
            aynen=int(k.split()==h.split()),sayi_var=int(bool(sf.sayilar(x))),sayi_fark=int(sf.sayilar(x)!=sf.sayilar(y)),
            sure_var=int(bool(ak._sureler(k))),sure_fark=int(ak._sureler(k)!=ak._sureler(h)),
            ol_fark=sf.olumsuz(y)-sf.olumsuz(x),kip=','.join(sf.kip_kaybi(x,y)),
            kapsam=','.join(sf.kapsam_kaybi(x,y)),terim_uyari=','.join(sf.terim_kaybi(x,y)),
            terim_var=int(bool(sf.terim_kaybi(x,''))),yapi=ak.yapisal_risk(x,y),bent_fark=int(ak._bentler(k)!=ak._bentler(h)))
        if r['kaynak_turu']=='val_modern':
            rr.update(satir(x,y,[float(r[c]) for c in ('ileri','geri','celiski_ileri','celiski_geri')]))
            assert abs(float(rows[i]['sari'])-rr['eski_sari'])<1e-6
        details.append(rr)
    g=[r for r in details if r['kaynak_turu']=='val_modern']
    ey=[r for r in details if r['kaynak_turu']=='val_eski_yeni']
    assert len(g)==300 and len(ey)==136
    saved=dict.fromkeys([k for r in details for k in r],'')
    yaz(D/'satirlar.csv',[{**saved,**r} for r in details])
    keys=['anlam','kip_kapsam','terim','sayi_sure','okuma','nli_risk','kritik','bos','ayni','olumsuz']
    m=puan([{k:r[k] for k in keys} for r in g],round(mean(r['sari'] for r in g),2),rap['limit'])
    m.update(sari_modern=m['sari'],sari_eski_yeni=round(mean(r['sari'] for r in ey),2),
        sayi_koruma=round(100*mean(1-r['sayi_fark'] for r in g),1),
        olumsuz_degisen=sum(r['ol_fark']!=0 for r in g),olumsuz_eklenen=sum(r['ol_fark']>0 for r in g),
        atesman_kazanc_modern=round(mean(r['okunur'] for r in g),1),kopyalama_modern=round(mean(r['ortak'] for r in g),1))
    m['eski_secim_skoru']=round(mean(r['sari'] for r in g)-(5 if m['sayi_koruma']<98 else 0)-m['olumsuz_degisen'],2)
    m['sari_uzun']=round(mean(r['sari'] for r in g if r['kelime']>=40),2)
    groups=[('Modern',g),('Eski-yeni',ey)]
    for col in ['kanun','boy','coklu','aynen','nli_risk','kritik']:
        for v in sorted({r[col] for r in g}):
            group=[r for r in g if r[col]==v]
            groups.append((f'{col} {v}',group))
            if col=='kanun':m['sari_kanun_'+v]=round(mean(r['sari'] for r in group),2)
    m['sari_makro']=round(mean(mean(r['sari'] for r in group) for name,group in groups if name.startswith('kanun')),2)
    yaz(D/'metrikler.csv',[dict(metrik=k,gecersiz=rap['metrik'][k],yeniden=v) for k,v in m.items()])
    def agg(name,group):
        def avg(k):return round(mean(r[k] for r in group),2)
        def num(k):return sum(bool(r[k]) for r in group)
        modern=name!='Eski-yeni'
        return dict(grup=name,n=len(group),sari=avg('sari'),kopya_sari=avg('kopya_sari'),
            aynen=num('aynen'),ortak=avg('ortak'),ref_ortak=avg('ref_ortak'),okunur=avg('okunur'),ref_okunur=avg('ref_okunur'),
            yaridan_kisa=num('yaridan_kisa'),boldu=num('boldu'),ref_boldu=num('ref_boldu'),
            nli=num('nli_risk') if modern else '',kritik=num('kritik') if modern else '',
            sayi=num('sayi_fark'),sure=num('sure_fark'),olumsuz=num('ol_fark'),terim=num('terim_uyari'),
            kip=num('kip'),kapsam=num('kapsam'),yapi=num('yapi'),bent=num('bent_fark'))
    ozet=[agg(name,group) for name,group in groups]
    yaz(D/'gruplar.csv',ozet)
    risk=[r for r in g if r['kritik'] or r['nli_risk'] or r['yaridan_kisa']]
    yaz(D/'inceleme.csv',sorted(risk,key=lambda r:(-r['yaridan_kisa'],-r['kritik'],r['anlam'])))
    print(m,ozet[0],len(risk))
    print('sayi sure terim:',[(k,sum(r[k] for r in g)) for k in ['sayi_var','sure_var','terim_var']])
    print('sayi varsa fark, süre varsa fark, yüksek örtüşme, tam, SARI altında, hem NLI hem kritik, çoklu uzun, kısa yarı',sum(r['sayi_var']*r['sayi_fark'] for r in g),sum(r['sure_var']*r['sure_fark'] for r in g),sum(r['ortak']>=85 for r in g),sum(r['original']==r['pilot'] for r in g),sum(r['sari']<r['kopya_sari'] for r in g),sum(r['nli_risk']*r['kritik'] for r in g),sum(r['coklu'] for r in g if r['kelime']>=40),sum(r['yaridan_kisa'] for r in g if r['coklu']))
    print('eşleşme en düşük marj',min(float(r['benzerlik'])-float(r['ikinci']) for r in details))
    print('yapı',Counter(r['yapi'] for r in g))
if __name__=='__main__':main()
