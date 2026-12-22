"""python -X utf8 -B -m scripts.e5_denetim"""
import json,re
from collections import Counter
from statistics import median
from scripts.e5_ornek200 import oku,yaz,BASE,OUT,ROOT,boy,ornek
from scripts.e5_inceleme_225 import dagilim,sonlar
from scripts.sade_filtreler import kucuk,atesman,kopya_orani,olumsuz,sayilar,terim_kaybi,kip_kaybi,kapsam_kaybi
from src.anlam_koruma import _sureler,_bentler,_taraflar

# Yalnız yapısal benzerlik. Her parantezdeki tüm desenler aranır.
IZ={
3:['süre[cç]'],28:['yetki','olmad|değil|yoksa'],31:[r'\bifa\b|ifada','borç|borc'],
33:['paylı mülkiyet'],36:['izleyen|itibaren|başlayarak','gün içinde'],
56:['tespit','dava'],57:['muayene','hekim|tabip'],69:['yargılamanın iade'],
73:[r'^[^:;]+,[^:;]+,[^:;]+,[^:;]+','veya|yahut'],77:['kıyasen','uygulan'],
80:['beyan.*beyan'],92:['tehlike','biçimde|şekilde|suretiyle|nitelikte'],
102:['mahkeme','hük[mü]'],112:['ödenti|aidat','zorunda|yükümlü'],
120:['şik[aâ]yet.+(?:üzer|bağlı)|şik[aâ]yet üzerine'],138:['sebeb|neden','sona er|ortadan kalk'],
139:['sözleşme',r'\bifa(?!de)'],148:['hüküm veril|hüküm kur'],159:['mülkiyet','kazan'],
182:['onay','tarafından|ince|ınca|unca|ünce']}
def es(x,p):
    s=kucuk(x['original'])
    return all(re.search(r,s) for r in p)

def etiket(x):
    a,b=x['original'],x['simplified']
    k=kucuk(a)
    def bul(p): return bool(re.search(p,k))
    f=dict(kip=bul('bilir|zorunda|yükümlü|mecbur|gerekir|zorunlu'),
        olumsuz=bool(olumsuz(a)),istisna=bul('hariç|dışında|saklı|aksine|olmadıkça|ancak'),
        kosul=bul(r'\b(?!kısa\b|kimse\b|yasa\b|ise\b)\w{2,}(?:sa|se)\b|\bise\b|h[aâ]linde|takdirde|koşul|şart'),sayi=bool(sayilar(a)),
        sure=bool(_sureler(k)),terim=bool(terim_kaybi(a,'')),uzun=len(a.split())>=40,
        taraf=len(_taraflar(k))>=2,liste=bool(_bentler(k)) or k.count(',')>=3,
        atif=bul('madde|fıkra|bend|bent'))
    # Yüksek zorluk, aynı anda en az dört ayrı işaret.
    return dict(f,zorluk=sum(f.values()),bolme=sonlar(b)>sonlar(a),
        ortusme=round(kopya_orani(a,b),4),kazanc=round(atesman(b)-atesman(a),3),
        yeni_sozcuk=len(set(kucuk(b).split())-set(kucuk(a).split())))

def main():
    train=oku(BASE/'egitim.csv')
    val=[x for x in oku(BASE/'dogrulama.csv') if x['kaynak_turu']=='val_modern']
    g=ornek()
    notes=(OUT/'okuma.txt').read_text(encoding='utf8').splitlines()
    assert len(notes)==len(g)==200
    form=oku(OUT/'kor_200.csv')
    review=[]
    for i,(x,n,r) in enumerate(zip(g,notes,form),1):
        assert (str(i),x['original'],x['simplified'])==(r['no'],r['kaynak'],r['hedef'])
        review.append(dict(no=i,id=x['id'],kanun=x['kanun'],boy=boy(x),etiket=n[0],notlar=n[2:],kaynak=r['kaynak'],hedef=r['hedef']))
    yaz('inceleme_200.csv',review)
    # Veriyi değiştirmeden ayrı ve temkinli bir deney seçeneği.
    park=[r for r in review if r['etiket'] in 'RT' or r['no'] in {29,85,155,159,191}]
    yaz('ayrilan.csv',park)
    dis={r['id'] for r in park}
    kalan=[x for x in train if x['id'] not in dis]
    yaz('egitim.csv',kalan)
    (OUT/'dogrulama.csv').write_bytes((BASE/'dogrulama.csv').read_bytes())
    yaz('dagilim.csv',dagilim(kalan))
    yaz('once.csv',dagilim(train))
    print(Counter(x['etiket'] for x in review),len(kalan))
    print(dagilim(kalan)[0],dagilim(train)[0])
    path=ROOT/'data/processed/degerlendirme_v3/inceleme/E3_20_vaka.jsonl'
    cases=[json.loads(s) for s in path.read_text(encoding='utf-8-sig').splitlines()]
    assert set(IZ)=={x['no'] for x in cases}
    assert not {x['kaynak'] for x in cases}&{x[k] for x in train+val for k in ('original','simplified')}
    rows=[]
    for x in cases:
        p=IZ[x['no']]
        h=[r for r in kalan if es(r,p)]
        rows.append(dict(no=x['no'],sinif=x['sinif'],risk=x['baslik'],desen=' & '.join(p),
            once=sum(es(r,p) for r in train),sonra=len(h),madde=len({(r['kanun'],r['madde']) for r in h}),
            modern_val=sum(es(r,p) for r in val),ornek_id=' '.join(r['id'] for r in h[:4])))
    yaz('e3_kapsam.csv',rows)
    detay=[]
    for name,group in [('v8',train),('aday',kalan),('val',val)]:
        for i,x in enumerate(group):
            detay.append(dict(kume=name,id=x.get('id',str(i)),kanun=x['kanun'],boy=boy(x),**etiket(x)))
    yaz('yapilar.csv',detay)
    ozet=[]
    for name in ['v8','aday','val']:
        d=[r for r in detay if r['kume']==name]
        for col in ['kip','olumsuz','istisna','kosul','sayi','sure','terim','uzun','taraf','liste','atif','bolme','zorluk','ortusme','kazanc','yeni_sozcuk']:
            n=sum({'zorluk':r[col]>=4,'ortusme':r[col]>=.85,'kazanc':r[col]<=0,'yeni_sozcuk':r[col]>=10}.get(col,r[col]) for r in d)
            ozet.append(dict(kume=name,ozellik=col,adet=n,yuzde=round(n*100/len(d),2)))
    yaz('ozet.csv',ozet)
    kat=[]
    for k in sorted({(r['kanun'],boy(r)) for r in train}):
        def adet(g):return sum((x['kanun'],boy(x))==k for x in g)
        kat.append(dict(kanun=k[0],boy=k[1],once=adet(train),ornek=adet(g),aday=adet(kalan),val=adet(val),
            risk=sum(x['etiket']=='R' and (x['kanun'],x['boy'])==k for x in review)))
    yaz('tabaka.csv',kat)
    for name,group in [('v8',train),('aday',kalan),('val',val)]:
        print(name,Counter(boy(x) for x in group),Counter(x['source'] for x in group).most_common(4),
              '50+',sum(len(x['original'].split())>=50 for x in group),'aynı',sum(x['original']==x['simplified'] for x in group))
if __name__=='__main__':main()
