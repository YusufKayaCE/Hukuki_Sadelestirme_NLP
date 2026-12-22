"""Çevrimdışı karşılaştırmayı tek bir HTML dosyası olarak hazırlayın."""
from html import escape
from scripts.e5_pilot_karsilastir import oku
from scripts.e5_pilot_agirlik_analiz import OUT

HEAD = """<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E5 • Üç pilotun karşılaştırması</title>
<style>
*{box-sizing:border-box}body{background:#f3f5f7;color:#183245;font:16px/1.55 system-ui;margin:0}
main,header{max-width:1120px;margin:auto;padding:22px}h1{font:700 clamp(26px,4vw,38px) Georgia,serif;margin:0}
h2{font-size:20px}small{color:#456476}b{color:#185761}table{width:100%;border-collapse:collapse}
td,th{text-align:right;border-bottom:1px solid #d3dfe2;padding:7px}td:first-child,th:first-child{text-align:left}
nav{display:flex;flex-wrap:wrap;gap:8px;position:sticky;top:0;background:#f3f5f7;padding:12px 0;align-items:center}
input,select{font:inherit;padding:7px;color:inherit;border:1px solid #9bb1b5;border-radius:5px;max-width:100%}
details{background:white;margin:10px 0;border-radius:7px;border:1px solid #d3dfe2}
summary{padding:14px;cursor:pointer}summary:hover{background:#edf3f5}
article{padding:10px 18px;border-top:1px solid #edf1f3;overflow-wrap:anywhere}article p{margin:3px 0}
em{font-size:14px;color:#973b22;font-style:normal}article:last-of-type{background:#f0fbf7}
@media(max-width:650px){nav{position:static}main,header{padding:10px}td,th{font-size:13px}}
</style>
<header><small>HUKUKİ DİL SADELEŞTİRME &nbsp; / &nbsp; E5 DOĞRULAMA</small>
<h1>Üç pilotta aynı hükümler</h1>
<p>300 modern örnekte yerel denetimler. SARI ve Ateşman kazancında yüksek değer, uyarılarda düşük sayı tercih edilir.
V2 tahmin sırası yeniden kuruldu. V2 ve V3 için bitiş belirteci bilinmiyor.
Uyarıların hukuki anlam kaybı olup olmadığına karar vermek için metinleri açın.</p>
<div style="overflow:auto"><table><tr><th>Ölçüt</th><th>V2</th><th>V3</th><th>V5</th></tr>"""
NAV = """</table></div></header><main><nav>
<select id="seç" aria-label="Filtre">
<option value="tumu">Tüm örnekler</option>
<option value="notlu">İnceleme notu olanlar</option>
<option value="fark">V3 ile V5 farklı</option>
<option value="kritik">V5 kritik</option>
<option value="nli">V5 NLI</option>
<option value="tekrar">V5 tekrar</option>
<option value="eksik">V5 eksik bölüm</option>
<option value="kesik">V5 kesinti</option>
<option value="bent">V5 bent</option>
<option value="uzun">En az 40 kelime</option>
<option value="yeni">V5’te yeni uyarı</option>
<option value="kalkan">V5’te uyarı kalktı</option>
<option value="farknli">Yerel NLI ile Colab farklı</option>
<option value="tarih">Eski ve yeni dil</option></select>
<input id="ara" placeholder="Sözcük veya #148" aria-label="Örnek ara">
<output id="say"></output></nav>
<small>Satırı açarak kaynağı, referansı ve üç çıktıyı görün. Son iki uyarı değişimi V3’e göre hesaplanır. Tarihî grupta kritik ve NLI değerlendirilmez.</small>"""
END = """<script>
const s=document.getElementById('seç'),q=document.getElementById('ara'),d=[...document.querySelectorAll('details')];
const lower=x=>x.toLocaleLowerCase('tr');const texts=d.map(e=>lower(e.textContent));
function run(){let n=0;const t=lower(q.value.trim());d.forEach((e,i)=>{
const match=/^#[0-9]+$/.test(t)?i+1===Number(t.slice(1)):texts[i].includes(t);
e.hidden=!e.classList.contains(s.value)||!match;if(!e.hidden)n++});
document.getElementById('say').textContent=n+' / '+d.length+' örnek'}
s.onchange=q.oninput=run;run();
</script></main></html>"""

def fmt(x):
    return f'{float(x):.2f}'.replace('.',',')

def main():
    data=oku((OUT/'eslesmis_436.csv').read_bytes())
    notes={}
    for line in (OUT/'vaka_notlari.txt').read_text(encoding='utf8').splitlines():
        no,tip,notum=line.split(" | ",2)
        assert no not in notes
        notes[no]=tip+' · '+notum
    assert {r['no'] for r in data if r['tur']=='val_modern' and r['fark_v3']=='1'}<=notes.keys()
    groups=oku((OUT/'gruplar.csv').read_bytes())
    parts=[HEAD]
    for k,baslik in [('sari','SARI'),('atesman','Ateşman kazancı'),('kritik','Kritik'),('nli_risk','NLI'),
                     ('herhangi','Kritik veya NLI'),('tekrar','Tekrar'),('kesik','Kesik'),('eksik','Eksik bölüm'),('bent','Bent')]:
        values=[fmt(r[k]) if k in ('sari','atesman') else r[k] for r in groups if r['grup']=='modern']
        parts.append('<tr><td>'+baslik+'</td>'+''.join('<td>'+x+'</td>' for x in values)+'</tr>')
    parts.append(NAV)
    for r in data:
        flags=['tumu']
        if r['no'] in notes: flags.append('notlu')
        modern=r['tur']=='val_modern'
        if not modern: flags.append('tarih')
        if int(r['kelime'])>=40: flags.append('uzun')
        if r['fark_v3']=='1': flags.append('fark')
        for k in ('tekrar','kesik','eksik','bent','kritik','nli_risk'):
            if r['v5_'+k]=='1': flags.append(k.split('_')[0])
        if modern and r['v5_herhangi']!=r['v3_herhangi']:
            flags.append('yeni' if r['v5_herhangi']=='1' else 'kalkan')
        if modern and r['v5_colab_nli']!=r['v5_nli_risk']: flags.append('farknli')
        konu=(r['kanun']+' / md. '+r['madde']) if modern else 'Eski ve yeni dil'
        parts.append('<details class="'+' '.join(flags)+'"><summary><b>#'+r['no']+' · '+escape(konu)+'</b> · '+
            r['kelime']+' kelime · '+escape(r['kaynak'][:78])+'… <em>'+(' · '.join(flags[1:]))+'</em></summary>')
        if r['no'] in notes:
            parts.append('<article><b>İnceleme notu</b><p>'+escape(notes[r['no']])+'</p></article>')
        for k in ('kaynak','referans','v2','v3','v5'):
            parts.append('<article><b>'+(k.upper() if k.startswith('v') else k.capitalize())+'</b>')
            if k.startswith('v'):
                parts.append(' &nbsp; <small>SARI '+fmt(r[k+'_sari'])+'</small>')
            parts.append('<p>'+escape(r[k])+'</p>')
            if modern and k.startswith('v'):
                msg=[r[k+'_kritik_neden'],r[k+'_inceleme'],'NLI' if r[k+'_nli_risk']=='1' else '']
                parts.append('<em>'+escape(' · '.join(filter(None,msg)))+'</em>')
            parts.append('</article>')
        parts.append('</details>')
    (OUT/'KARSILASTIRMA.html').write_text(''.join(parts)+END,encoding='utf8')

if __name__=='__main__':
    main()
