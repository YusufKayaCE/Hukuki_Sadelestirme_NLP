from pathlib import Path
import csv,difflib
D=Path(__file__).parent
def fark(a,b):
    x,y=a.split(),b.split()
    return ' | '.join(' '.join(x[max(0,i-1):i])+' ['+' '.join(x[i:j])+']→['+' '.join(y[k:l])+'] '+' '.join(x[j:j+1]) for op,i,j,k,l in difflib.SequenceMatcher(None,x,y,autojunk=False).get_opcodes() if op!='equal')
if __name__=='__main__':
    import sys
    with (D/'satirlar.csv').open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            if r['kaynak_turu']=='val_modern' and (r['kritik']=='1' or r['nli_risk']=='1')==('diger' not in sys.argv):
                print(r['no'],('K' if r['kritik']=='1' else '-')+('N' if r['nli_risk']=='1' else '-'),fark(r['original'],r['pilot']))
