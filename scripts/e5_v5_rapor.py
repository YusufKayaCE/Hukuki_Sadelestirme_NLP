"""HTML ayrıntı görünümü ve madde bazlı eşli karşılaştırma."""
import json
from collections import Counter
from html import escape
from statistics import mean
import numpy as np
from scripts.e5_v5_tekrar import OUT, oku, kaydet
from scripts.e5_v5_olc import yaz


def guven(modern):
    # Aynı kanun maddesindeki satırların birlikte yeniden örneklenmesi.
    madde=[(x["kanun"],x["madde"]) for x in modern]
    sira={a:i for i,a in enumerate(sorted(set(madde)))}
    ix=[sira[a] for a in madde]
    n=len(sira)
    agirlik=np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=10000)
    adet=agirlik@np.bincount(ix)
    sonuc=[]
    for ilk,son in [("arsiv","ham_once"),("ham_once","ham"),("ham","butun"),("butun","uygulama"),("ham","uygulama")]:
        for k in ("sari","atesman","tam","kritik","nli_risk","risk","olumsuz","sayi_sure"):
            fark=np.array([float(x[son+"_"+k])-float(x[ilk+"_"+k]) for x in modern])
            etki=agirlik@np.bincount(ix,weights=fark)/adet
            if k not in ("sari","atesman"):
                etki*=100
                fark*=100
            alt,ust=np.quantile(etki,[.025,.975])
            sonuc.append(dict(ilk=ilk,son=son,olcut=k,madde=n,artan=int((fark>0).sum()),
                          azalan=int((fark<0).sum()),fark=round(fark.mean(),3),
                          alt95=round(alt,3),ust95=round(ust,3)))
    yaz("esli_farklar.csv",sonuc)


def ozet(rows):
    c=Counter()
    for r in rows:
        c["adet"]+=1
        c["aynı_ham"]+=int(r["arsiv_eslesme"])
        c["eos"]+=int(r["eos"])
        c["tek_"+r["karar"]]+=1
        c["ek_girdi"]+=int(r["bolundu"])
        c["bölme_farkı"]+=r["uygulama"]!=r["butun"]
        c["birim"]+=int(r["birim"])
        c["yeniden_birim"]+=int(r["yeniden"])
        c["yeniden_kayıt"]+=int(r["yeniden"])>0
        c["geri_birim"]+=int(r["geri"])
        c["geri_kayıt"]+=int(r["geri"])>0
        c["kısmi_koruma"]+=0<int(r["geri"])<int(r["birim"])
        c["geri_tümü"]+=int(r["geri"])==int(r["birim"])
        c["kopya"]+=r["uygulama"]==r["kaynak"]
        c["uyarı"]+=bool(r["uyari"])
        c["ilk_kopya"]+=r["ham"]==r["kaynak"]
        c["çıktı_değişti"]+=r["ham"]!=r["uygulama"]
        c["ikinci_farklı"]+=r["karar"]=="ikinci" and r["butun"]!=r["kaynak"]
        c["uyarı_geçti"]+=r["ham_kritik"]=="1" and r["uygulama_kritik"]=="0"
        c["yeni_uyarı"]+=r["ham_kritik"]=="0" and r["uygulama_kritik"]=="1"
        c["uyarı_geçti_farklı"]+=r["ham_kritik"]=="1" and r["uygulama_kritik"]=="0" and r["uygulama"]!=r["kaynak"]
        c["kritik_farklı"]+=r["uygulama_kritik"]=="1" and r["uygulama"]!=r["kaynak"]
        c["uzun_farklı"]+=int(r["kelime"])>=40 and r["uygulama"]!=r["kaynak"]
        if r["tur"]=="val_modern":
            c["değişen_uyarısız"]+=r["uygulama_risk"]=="0" and r["uygulama"]!=r["kaynak"]
            c["ham_değişen_uyarısız"]+=r["ham_risk"]=="0" and r["ham"]!=r["kaynak"]
    return dict(c)


def sayfa(rows):
    modern=[r for r in rows if r["tur"]=="val_modern"]
    g=oku(OUT/"gruplar.csv")
    govde=["""<!DOCTYPE html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V5 karşılaştırma</title>
<style>body{max-width:1080px;margin:auto;padding:25px;font:16px/1.55 system-ui;color:#142b40;background:#f6f7fa}
h1{line-height:1.15}table{border-collapse:collapse;width:100%;background:white}td,th{padding:9px;text-align:right;border-bottom:1px solid #ccc}td:first-child,th:first-child{text-align:left}
nav{position:sticky;top:0;padding:12px 0;background:#f6f7fa}button,input{font:inherit;padding:5px 9px;margin:3px;border-radius:6px;border:1px solid #879bb2}
button{cursor:pointer;background:white}button.on{background:#163c54;color:white}
details{background:white;margin:7px 0;border-radius:8px;padding:12px 18px}
summary{cursor:pointer;font-weight:600}section{padding:8px;border-left:3px solid #bacada;margin-top:10px}
section:last-child{background:#e7f6f0;border-color:#158667}small{display:block;color:#974320}p{margin:4px 0 12px}</style>
<h1>V5 yeniden üretim ve koruma sonuçları</h1>
<p>Tablo 300 modern doğrulama örneğini kapsar. Aşağıda 136 eski ve yeni metin çifti de incelenebilir.
NLI yalnız modern kümede ölçüldü. Uyarılar hukuki hata kararı değildir. Kaynağa dönüş, sadeleştirme başarısı sayılmamalıdır.</p>
<div style="overflow:auto"><table><tr><th>Aşama</th><th>SARI</th><th>Ateşman farkı</th><th>Kritik</th><th>NLI</th><th>Birebir aynı</th></tr>"""]
    for ad,baslik in [("arsiv","V5 arşivi"),("ham_once","CPU ve eski kurallar"),("ham","CPU ve güncel kurallar"),
                      ("butun","Tek parça ve yeniden deneme"),("uygulama","Uygulama")]:
        x=next(k for k in g if k["grup"]=="modern" and k["kol"]==ad)
        govde.append("<tr><td>"+baslik+"</td>"+"".join("<td>"+x[k]+"</td>" for k in ("sari","atesman","kritik","nli_risk","tam"))+"</tr>")
    govde.append("</table></div><nav>")
    for ad,baslik in [("hepsi","Tümü"),("oncelik","Öncelikli 30"),("yeni","Yeniden denendi"),
                      ("donus","Kaynak korundu"),("risk","Kalan kritik"),("nli","NLI uyarısı"),("uzun","40+ sözcük"),("fark","Çıktı değişti")]:
        govde.append(f'<button value="{ad}">{baslik}</button>')
    govde.append('<input type="search" placeholder="Numara veya metin" aria-label="Arama"><strong></strong></nav>')
    for r in rows:
        tag=["hepsi"]
        for k,t in [("oncelik",r["oncelik"]),("yeni",int(r["yeniden"])),("donus",int(r["geri"])),
                    ("risk",int(r["uygulama_kritik"])),("nli",r.get("uygulama_nli_risk")=="1"),
                    ("uzun",int(r["kelime"])>=40),("fark",r["ham"]!=r["uygulama"])]:
            if t:tag.append(k)
        ad=(r["kanun"]+" md. "+r["madde"]) if r["kanun"] else "Eski ve yeni"
        durum="Birebir aynı" if r["uygulama"]==r["kaynak"] else "Değişti"
        govde.append(f'<details class="{" ".join(tag)}"><summary>#{r["no"]} · {escape(ad)} · {r["kelime"]} sözcük · {durum} · {r["geri"]}/{r["birim"]} birim korundu</summary>')
        for ad,k,uyari in [("Kaynak","kaynak",""),("Referans","referans",""),("Önceki V5","arsiv","arsiv_kritik_neden"),
                           ("Yeni ham çıktı","ham","ilk_ret"),("Tek parça ikinci deneme","ikinci","ikinci_ret"),
                           ("Uygulama çıktısı","uygulama","uygulama_kritik_neden")]:
            if r[k]:
                notlar=r.get(uyari,"")
                if k=="uygulama":
                    notlar+=" "+r["uyari"]+(" · NLI uyarısı" if "nli" in tag else "")
                govde.append(f'<section><b>{ad}</b><p>{escape(r[k])}</p><small>{escape(notlar)}</small></section>')
        govde.append("</details>")
    govde.append("""<script>
const q=document.querySelector('input'),buttons=[...document.querySelectorAll('button')],rows=[...document.querySelectorAll('details')];
let f='hepsi';
function run(){let n=0,s=q.value.toLocaleLowerCase('tr').trim();
for(const el of rows){el.hidden=!(el.classList.contains(f)&&el.textContent.toLocaleLowerCase('tr').includes(s));if(!el.hidden)n++}
document.querySelector('strong').textContent=n+' kayıt';for(const b of buttons)b.classList.toggle('on',b.value===f)}
for(const b of buttons)b.onclick=()=>{f=b.value;run()};q.oninput=run;run()</script></html>""")
    (OUT/"KARSILASTIRMA.html").write_text("\n".join(govde),encoding="utf8")


def main():
    rows=oku(OUT/"karsilastirma_436.csv")
    modern=[x for x in rows if x["tur"]=="val_modern"]
    assert len(rows)==436 and len(modern)==300
    guven(modern)
    sayfa(rows)
    kaydet(OUT/"akis.json",{k:ozet(g) for k,g in [
        ("tümü",rows),("modern",modern),("eski",rows[:136]),("uzun",[x for x in modern if int(x["kelime"])>=40]),
        ("öncelikli",[x for x in rows if x["oncelik"]])]})


if __name__=="__main__":
    main()
