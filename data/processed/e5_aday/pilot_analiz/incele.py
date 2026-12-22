from .analiz import D,oku,yaz,Counter,ak,sf,re,mean
from .sira_kontrol import tok
from .fark import fark
def main():
    g=oku(D/'satirlar.csv')[136:]
    notes={}
    for line in (D/'okuma.txt').read_text(encoding='utf8').splitlines():
        i,q,w=line.split(' ',2)
        assert i not in notes
        notes[i]=(q,w)
    cases=[]
    for r in g:
        i=r['no']
        flag=r['kritik']=='1' or r['nli_risk']=='1'
        if flag:assert i in notes,i
        if i in notes:
            q,w=notes[i]
            cases.append(dict(no=i,kanun=r['kanun'],madde=r['madde'],nli=r['nli_risk'],kritik=r['kritik'],
                grup='uyarılı' if flag else 'ek örnek',odak=q,notlar=w,kaynak=r['original'],pilot=r['pilot'],referans=r['simplified'],fark=fark(r['original'],r['pilot'])))
    assert len(notes)==len(cases)
    yaz(D/'vaka_notlari.csv',cases)
    print(Counter((r['grup'],r['odak']) for r in cases))
    for name,items in [('egitim',oku(D.parent/'deney_v2/egitim.csv')),('val',g)]:
        for boy,group in [('tümü',items),('uzun',[r for r in items if len(r['original'].split())>=40])]:
            print(name,boy,len(group))
            for col in ('original','simplified','pilot'):
                if col not in items[0]:continue
                txt=[x[col] for x in group]
                print(col,'birden fazla cümle',sum(len(re.findall(r'[.?!]+(?=\s|$)',s))>1 for s in txt),'bent',sum(bool(ak._bentler(sf.kucuk(s))) for s in txt),'kelime',round(mean(len(s.split()) for s in txt),2))
    for tag,fn in [('bent',lambda r:ak._bentler(sf.kucuk(r['original']))),('uzun tek',lambda r:r['boy']=='40+' and not ak._bentler(sf.kucuk(r['original'])) and r['coklu']=='0'),('çok uzun',lambda r:int(r['kelime'])>=50),('virgül',lambda r:re.findall(r'\w+',sf.kucuk(r['original']))==re.findall(r'\w+',sf.kucuk(r['pilot']))),('aykırı',lambda r:len(tok.encode(r['pilot']).ids)>=255)]:
        h=[r for r in g if fn(r)]
        print(tag,len(h),sum(int(r['kritik']) for r in h),sum(int(r['nli_risk']) for r in h),[r['no'] for r in h][:12])
    print('NLI',sum(float(r['ileri'])<.25 for r in g),sum(float(r['geri'])<.25 for r in g),sum(max(float(r['celiski_ileri']),float(r['celiski_geri']))>=.15 for r in g))
    print('bağlaç',[(r['no'],r['yapi']) for r in g if int(r['ol_fark'])>0])
    print('uzun çok',[(r['no'],r['boy']) for r in g if r['coklu']=='1'])
    print('kritik sayılan', [(r['no'],r['kritik'],r['nli_risk']) for r in g if r['no'] in ['370','291','432','197','182','241','380','213','348','384','421','251','260']])
    for key in ['okunur','ortak']:
        for subgroup in [g,[r for r in g if r['kritik']=='0' and r['nli_risk']=='0'],[r for r in g if r['kritik']=='1']]:
            print(key,len(subgroup),mean(float(r[key]) for r in subgroup),sum(float(r[key])<=0 for r in subgroup))
if __name__=='__main__':main()
