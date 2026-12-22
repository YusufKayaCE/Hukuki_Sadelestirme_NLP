"""Önceki 64 kabulü dışarıda bırakarak kalan kaynakları değerlendir."""
from scripts.e5_hedefli import OUT as BASE, GEN_DIR, oku, yaz, olustur

OUT=BASE.parent/"deney_v5"


def kararlari_oku():
    havuz=oku(GEN_DIR/"inceleme.csv")
    once={r["id"]:r for r in oku(BASE/"denetim.csv")}
    aday={r["id"]:(i,r) for i,r in enumerate(havuz) if once.get(r["id"],{}).get("karar")!="kabul"}
    assert len(aday)==153 and len(aday.keys()&once.keys())==62
    karar={}
    for p in sorted(OUT.glob("tur*.txt")):
        gorulen=set()
        for s in p.read_text(encoding="utf8").splitlines():
            no,notu,hedef=s.split("|")
            assert no in aday and no not in gorulen and notu.strip() and hedef.strip()
            gorulen.add(no)
            karar[no]=(notu,hedef,p.stem)
    assert aday.keys()==karar.keys(),aday.keys()-karar.keys()
    return aday,once,karar


def main():
    aday,once,karar=kararlari_oku()
    sec={k:karar[k] for k in aday if karar[k][1]!="-"}
    olustur(BASE,OUT,sec,3034,"kalan_v5_llm")
    sonuc={x["id"]:x for x in oku(OUT/"denetim.csv")}
    rows=[]
    for no,(i,r) in aday.items():
        notu,b,tur=karar[no]
        z=sonuc.get(no,{})
        rows.append(dict(id=no,indeks=i,kanun=r["kanun"],madde=r["madde"],
            grup="önceki 62" if no in once else "ek 91",onceki_uyari=once.get(no,{}).get("neden",""),
            tur=tur,inceleme=notu,karar=z.get("karar","ayır"),neden=z.get("neden",notu),
            original=r["original"],simplified=z.get("simplified","")))
    yaz("inceleme_153.csv",rows,OUT)
    yaz("ayrilan.csv",[x for x in rows if x["karar"]=="ayır"],OUT)


if __name__=="__main__":
    main()
