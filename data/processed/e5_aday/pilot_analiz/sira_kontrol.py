import csv,io,zipfile,torch,json
from pathlib import Path
from tokenizers import Tokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
D=Path(__file__).parent
with zipfile.ZipFile(next(D.glob('E5_pilot_sonuc*.zip'))) as z:
 rows=list(csv.DictReader(io.StringIO(z.read('dogrulama_ciktilari.csv').decode('utf-8-sig'))))
with zipfile.ZipFile(D.parent/'pilot_drive/E5_pilot_veri.zip') as z:
 tok=Tokenizer.from_str(z.read('tokenizer.json').decode())
tok.no_padding()
tok.no_truncation()
a=[x['original'] for x in rows]
b=[x['pilot'] for x in rows]
n=len(a)
lens=[len(t.ids) for t in tok.encode_batch(['sadeleştir: '+s for s in a])]
m=TfidfVectorizer(analyzer='char',ngram_range=(3,5)).fit_transform(a+b)
sim=(m[n:]@m[:n].T).toarray()
top=sim.argmax(1)
def order(offset):
 g=torch.Generator().manual_seed(42)
 torch.rand(offset,generator=g)
 perm=torch.randperm(n,generator=g).tolist()
 blocks=[sorted(perm[j:j+100],key=lambda i:-lens[i]) for j in range(0,n,100)]
 k=max(range(len(blocks)),key=lambda i:lens[blocks[i][0]])
 blocks[0][0],blocks[k][0]=blocks[k][0],blocks[0][0]
 return sum(blocks,[])
if __name__=='__main__':
 print('Top1 unique,mean,min,correct',len(set(top)),sim.max(1).mean(),sim.max(1).min(),(top==np.arange(n)).sum())
 print('inversions',[(j,top[j],lens[top[j]],lens[top[j-1]]) for j in range(1,n) if lens[top[j]]>lens[top[j-1]]][:25])
 print('seed42',sorted(((int(sum(top==order(i))),i) for i in range(6100)),reverse=True)[:5])
 for j in np.argsort(sim.max(1))[:6]:print(j,top[j],round(sim[j,top[j]],3),a[top[j]],'->',b[j])
