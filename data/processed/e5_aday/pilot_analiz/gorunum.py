"""Mevcut CSV'lerden çevrimdışı okunabilen vaka görünümü oluşturur."""
import csv, json
from pathlib import Path

D = Path(__file__).parent

def read(name):
    with (D/name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def main():
    notes = {r["no"]: r for r in read("vaka_notlari.csv")}
    rows = read("satirlar.csv")
    assert len(rows)==436 and len(notes)==126
    for r in rows:
        info = notes.get(r["no"], {})
        for k in ("odak","notlar","fark"):
            r[k] = info.get(k,"")
    assert sum(bool(r["notlar"]) for r in rows)==126
    data = json.dumps(rows, ensure_ascii=False, separators=(",",":")).replace("<", r"\u003c")
    html = """<!doctype html>
<html lang="tr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>E5 pilotu · Vaka incelemesi</title>
<style>
*{box-sizing:border-box}body{background:#f5f5f0;color:#162e34;font:16px/1.55 system-ui;margin:0}
main{max-width:1240px;margin:auto;padding:24px}h1,h2,p{margin:0 0 .55em}h1{font-size:clamp(24px,4vw,38px)}
small,strong,label{font-weight:650}small{color:#05675d;letter-spacing:.06em}
aside,article{border:1px solid #d4dfda;background:white;padding:18px;margin:14px 0;border-radius:12px}
section,nav,header{display:flex;gap:12px;flex-wrap:wrap;align-items:center}section{align-items:stretch}
section>div{flex:1 1 240px;min-width:0;overflow-wrap:anywhere;padding:10px}section>div:nth-child(2){background:#f0f7f6;border-radius:8px}
nav{justify-content:space-between}label{flex:1 1 175px;font-size:14px}
input,select,button{padding:9px;background:white;border:1px solid #94aca8;border-radius:6px;font:inherit;color:inherit}
input,select{display:block;width:100%;margin-top:5px}button,summary{cursor:pointer}button:disabled{opacity:.4}
h2{font-size:18px}mark{background:#ffe8d5;color:#843e16;padding:2px 8px;border-radius:4px}summary{color:#106061}
details,p{overflow-wrap:anywhere}article>p{margin-top:10px}details{margin-top:8px}
@media(max-width:640px){main{padding:12px}section>div{flex-basis:100%}}
</style>
<main><small>20 ARALIK 2026 &nbsp; / &nbsp; E5 PİLOTU</small>
<h1>Kaynak, çıktı ve referans karşılaştırması</h1>
<p>436 tahminin sırası arşivden yeniden kuruldu. Özgün Colab etiketleri arşivde yok. Uyarılar hukuki hata sayısı olarak okunmamalı.</p>
<p>Modern 300 örnekte <b>92 NLI</b> ve <b>39 kritik</b> uyarı var. İkisi 31 örnekte kesişiyor. 136 eski-yeni kayıtta bu iki ölçüt hesaplanmadı.</p>
<aside><header>
<label>Örnek grubu<select id="group">
<option value="flag">Uyarılı 100</option><option value="extra">Uyarısız, notlu 26</option>
<option value="crit">Kritik 39</option><option value="nli">NLI 92</option><option value="modern">Modern 300</option>
<option value="old">Eski-yeni 136</option><option value="all">Tümü 436</option></select></label>
<label>Kaynak uzunluğu<select id="len"><option value="">Tümü</option><option>1-19</option><option>20-39</option><option>40+</option></select></label>
<label>Kanun<select id="law"><option value="">Tümü</option></select></label>
<label>Metinde ara<input id="query" type="search" placeholder="Örn. taksirle"></label>
<label>Kaynak no<input id="jump" type="number" min="1" max="436" placeholder="Tümünde bul"></label></header></aside>
<nav><strong id="count"></strong><div><button id="prev">Önceki</button> <button id="next">Sonraki</button></div></nav>
<div id="cards"></div><a href="RAPOR.txt">Ayrıntılı karar raporu</a></main>
<script id="data" type="application/json">__DATA__</script>
<script>
const el=id=>document.getElementById(id),rows=JSON.parse(el('data').textContent);
let page=0;
for(const law of [...new Set(rows.map(r=>r.kanun))].sort()) if(law)el('law').add(new Option(law,law));
const tr=s=>s.toLocaleLowerCase('tr-TR'), num=s=>Number(s).toLocaleString('tr-TR',{maximumFractionDigits:2});
function add(parent,tag,msg){const item=document.createElement(tag);item.textContent=msg;parent.append(item);return item}
function render(){
const q=tr(el('query').value.trim()),law=el('law').value,len=el('len').value,idx=el('jump').value;
const result=rows.filter(r=>{
 if(idx)return r.no===idx;
 const crit=r.kritik==='1',nli=r.nli_risk==='1',modern=r.kaynak_turu==='val_modern';
 return ({all:true,flag:crit||nli,crit,nli,extra:!crit&&!nli&&r.notlar,modern,old:!modern})[el('group').value]
 &&(!law||law===r.kanun)&&(!len||len===r.boy)&&(!q||tr([r.original,r.pilot,r.simplified,r.notlar,r.odak].join(' ')).includes(q))});
const start=page*10,end=Math.min(start+10,result.length),cards=el('cards');cards.replaceChildren();
el('count').textContent=result.length?(start+1)+'–'+end+' / '+result.length+' kayıt':'Eşleşen kayıt yok';
el('prev').disabled=!page;el('next').disabled=end>=result.length;
for(const r of result.slice(start,end)){
 const a=add(cards,'article','');
 add(a,'h2','#'+r.no+' · Kanun '+r.kanun+' / Madde '+r.madde+' · Arşivdeki çıktı '+r.cikti_no);
 const flags=[r.kritik==='1'?'Kritik':'',r.nli_risk==='1'?'NLI':''].filter(Boolean);
 add(a,flags.length?'mark':'strong',flags.join(' + ')||(r.kaynak_turu==='val_modern'?'İki uyarı da yok':'Eski-yeni · NLI ve kritik ölçülmedi'));
 add(a,'span','　SARI '+num(r.sari)+' · Sözcük örtüşmesi %'+num(r.ortak)+' · Ateşman farkı '+num(r.okunur));
 const box=add(a,'section','');
 for(const [title,k,w] of [['Kaynak','original','kelime'],['Pilot','pilot','cikti_kelime'],['Referans','simplified','ref_kelime']]){
 const d=add(box,'div','');add(d,'small',title+' · '+r[w]+' sözcük');add(d,'div',r[k])}
 if(r.notlar){add(a,'p',r.odak+' — '+r.notlar);const det=add(a,'details','');add(det,'summary','Değişen sözcükler');add(det,'p',r.fark)}
}}
for(const k of ['group','len','law','query','jump'])el(k).oninput=()=>{page=0;if(k!=='jump')el('jump').value='';render()};
el('prev').onclick=()=>{page--;render()};el('next').onclick=()=>{page++;render()};render();
</script></html>"""
    (D/"VAKALAR.html").write_text(html.replace("__DATA__",data), encoding="utf-8")

if __name__=="__main__":
    main()
