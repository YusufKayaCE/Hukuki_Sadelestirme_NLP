"""Örneklem dışındaki benzer terim kaymalarını inceleme için sırala."""
import re
from statistics import median
from scripts.e5_ornek200 import oku,yaz,OUT,BASE
from scripts.sade_filtreler import kucuk

KONTROL=[
 ('tasarruf işlemi','tasarruf işlem','tasarruf'),
 ('hizmet sözleşmesi','hizmet sözleş','hizmet sözleş'),
 ('cebrî icra','cebr[iî] icra','cebr[iî] icra'),
 ('maddi çıkar','madd[iî] çıkar','madd[iî] çıkar'),
 ('ihtar','ihtar','ihtar'),
 ('kazandırma','kazandırma','kazandırma'),
 ('yargılamanın iadesi','yargılamanın iade','yargılamanın iade'),
 ('tutuklama kararı','tutuklama kararı','karar'),
 ('simsar','simsar','simsar'),
 ('konut',r'\bkonut',r'\bkonut'),
 ('hukuki işlem','hukuk[iî] işlem','hukuk[iî] işlem'),
 ('görevlendirme','görevlendir','görevlendir'),
 ('cebir',r'\bcebir|\bcebr[ie]\b',r'\bcebir|\bcebr[ie]\b'),
 ('isnat',r'\bisna[td]',r'\bisna[td]'),
 ('yerel âdet',r'yerel [aâ]det',r'yerel [aâ]det'),
 ('elverişlilik','elverişli','elverişli'),
 ('itiraz edilemez','itiraz edilemez','itiraz edilemez')]
def main():
    rev=oku(OUT/'inceleme_200.csv')
    eski={x['id'] for x in rev}
    p={x['id']:min(float(x['ileri']),float(x['geri'])) for x in oku(BASE/'egitim_nli.csv')}
    for k in ['+','T','R','D']:
        print(k,median(p[x['id']] for x in rev if x['etiket']==k))
    q=[]
    for x in oku(OUT/'egitim.csv'):
        if x['id'] in eski:continue
        a,b=x['original'],x['simplified']
        w=[t for t,k,h in KONTROL if re.search(k,kucuk(a)) and not re.search(h,kucuk(b))]
        if w:q.append(dict(id=x['id'],odak=', '.join(w),kaynak=a,hedef=b))
    yaz('izleme.csv',q)
    print(len(q))
if __name__=='__main__':main()
