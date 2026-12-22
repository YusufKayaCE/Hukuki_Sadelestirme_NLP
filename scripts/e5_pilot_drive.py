"""python -X utf8 -B -m scripts.e5_pilot_drive"""
from scripts.e5_pilot import OUT as PILOT
import ast
import json
import hashlib
from pathlib import Path
from textwrap import indent
from zipfile import ZipFile

OUT = PILOT.parent / 'pilot_drive_v6'
YOL = '/content/drive/MyDrive/hukuki_sadelestirme/e5_pilot_v6'
AGIRLIK = Path(__file__).with_name("e5_pilot_agirlik.py")
EGITIM = '''model_yeri = None
if KAYITLI_MODEL:
    model_yeri, model_kaydi, model = pilot_geri_al(klasor, KAYITLI_MODEL, beklenen, tokenizer)
    if model_kaydi["uretim"] != URETIM_AYARLARI:
        raise ValueError("Üretim ayarları değişmiş.")
    CONFIG = model_kaydi["ayar"]
    print("Kayıtlı model yüklendi. Eğitim atlanacak.", model_yeri)
else:
    model=AutoModelForSeq2SeqLM.from_pretrained(CONFIG['MODEL_NAME'],dropout_rate=.1)'''
DEVAM = '''else:
    from types import SimpleNamespace
    trainer.state.global_step = model_kaydi["adim"]
    trainer.state.log_history = list(model_kaydi["gecmis"])
    fit = SimpleNamespace(metrics=model_kaydi["egitim"])
    pilot_bitti = True
    print("YALNIZ DOĞRULAMA • Kayıtlı model kullanılıyor.")
'''
MODEL_KAYDET = '''# 8 • Eğitimden hemen sonra ağırlıkları kaydet ve yeniden yüklemeyi doğrula
assert pilot_bitti and trainer.state.global_step == 186
model.gradient_checkpointing_disable()
model.eval()
if model_yeri is None:
    model_yeri, model_kaydi = pilot_yaz(
        klasor, veri, model, tokenizer, beklenen, trainer.state.global_step,
        fit.metrics, trainer.state.log_history, CONFIG, URETIM_AYARLARI)
else:
    assert pilot_kontrol(model_yeri, beklenen) == model_kaydi
print("MODEL DRIVE'A KAYDEDİLDİ VE DOĞRULANDI", model_yeri.name)
print("Bu klasör adını saklayın. Oturum kapanırsa 3. hücrede KAYITLI_MODEL alanına yazabilirsiniz.")
'''
KAYDET = '''
from datetime import datetime, timezone
ad = datetime.now(timezone.utc).strftime("E5_pilot_sonuc_%Y%m%d_%H%M%S_%f")
for sira_no in range(100):
    ek = f"_{sira_no}" if sira_no else ""
    sonuc_dosya = klasor / f"{ad}{ek}.zip"
    try:
        dosya = sonuc_dosya.open("xb")
    except FileExistsError:
        continue
    with dosya as f:
        f.write(hedef.read_bytes())
    break
else:
    raise FileExistsError("Yeni sonuç dosyası adı ayrılamadı.")
if sonuc_dosya.read_bytes() != hedef.read_bytes():
    raise IOError("Drive sonuç dosyası doğrulanamadı. /content/E5_pilot_sonuc.zip dosyasını indirin.")
print("DRIVE KAYDI TAMAM", sonuc_dosya)
'''

def main():
    OUT.mkdir(exist_ok=True)
    nb=json.loads((PILOT/'E5_pilot.ipynb').read_text(encoding='utf8'))
    c=[''.join(cell['source']) for cell in nb['cells']]
    c[0]="""# E5 pilotu V6 • Ağırlıkları Drive'a kaydet
Yeni bir GPU oturumunda 1 ve 2'yi çalıştırın. Kurulum isterse oturumu yeniden başlatın.
3. hücrede yeni eğitim için KAYITLI_MODEL boş kalsın. Doğru Google hesabına Drive izni verin.
Drive'ım/hukuki_sadelestirme/e5_pilot_v6 klasöründe veri ZIP'i hazır olmalı. Yaklaşık 3 GB boş alan ayırın.

4–6 veri ve ölçüm denetimleridir. 7 tek tur eğitim yapar. 8 model ve tokenizer'ı tarihli bir klasöre yazar, dosyaları ve ağırlıkları doğrular. 9 ham 436 tahmini puanlar ve sonuç ZIP'ini kaydeder. 10 iki kaydı birlikte kontrol eder.
**PİLOT TAMAMLANDI** yazana kadar oturumu açık tutun. Tam eğitim başlamaz.

8 başarısız olursa aynı oturumda kayıt sorununu giderip 8'i yeniden çalıştırın.
Model kaydından sonra oturum kapanırsa yeni GPU oturumunda 1–2'den sonra 3'te KAYITLI_MODEL değerine E5_model_ ile başlayan klasör adını girin ve 3–10'u çalıştırın. Eğitim atlanır. Yarım eğitimden devam etmek için ara kayıt tutulmaz."""
    c[3]=c[3].replace('E5_pilot_veri.zip dosyasını seçin','Drive bağlantısı ve veri doğrulaması').replace('from google.colab import files','from google.colab import drive')
    c[3]=c[3][:c[3].index('yukleme=')]+f'''drive.mount("/content/drive")
klasor=Path("{YOL}")
paket=klasor/"E5_pilot_veri.zip"
if not paket.is_file():
    raise FileNotFoundError(f"Drive hesabını ve eşitlemeyi kontrol edin. Beklenen dosya {{paket}}")
ac(paket.read_bytes(),veri)
'''+c[3][c[3].index('sys.path.insert'):]
    c[3]=c[3].replace("PARTI = 4", 'KAYITLI_MODEL = ""  # Yeni pilot için boş bırakın.\nPARTI = 4')
    c[3]+='\n'+AGIRLIK.read_text(encoding="utf8")
    c[3]+='\nif not os.access(klasor, os.W_OK): raise PermissionError("Drive klasörü yazılabilir olmalı.")\n'
    once,egitim=c[7].split("pilot_basladi=True\n")
    c[7]=once.replace("model=AutoModelForSeq2SeqLM.from_pretrained(CONFIG['MODEL_NAME'],dropout_rate=.1)",EGITIM)
    c[7]+="pilot_basladi=True\nif not KAYITLI_MODEL:\n"+indent(egitim,"    ")+DEVAM
    c[8]=c[8].replace("# 8 •", "# 9 •").replace("assert pilot_bitti", "assert model_yeri is not None and pilot_bitti")
    c[8]=c[8].replace("model_rev=getattr(model.config,'_commit_hash',None)", 'model_rev=model_kaydi["model_rev"]')
    c[8]=c[8].replace("hedef=Path(",'''rapor.update(model_klasoru=model_yeri.name, model_sha256=model_kaydi["dosyalar"]["model.safetensors"],
             kayittan_dogrulama=bool(KAYITLI_MODEL), egitim_gpu=model_kaydi["egitim_gpu"])
hedef=Path(''')+KAYDET
    c[9]='''# 10 • Drive modelini ve raporu birlikte doğrula
assert sonuc_dosya.read_bytes() == hedef.read_bytes()
assert pilot_kontrol(model_yeri, beklenen) == model_kaydi
with zipfile.ZipFile(sonuc_dosya) as z:
    assert z.testzip() is None
    sonuc_bilgi = json.loads(z.read("pilot_rapor.json"))
    assert sonuc_bilgi["model_klasoru"] == model_yeri.name
    assert sonuc_bilgi["model_sha256"] == model_kaydi["dosyalar"]["model.safetensors"]
    assert len(pd.read_csv(z.open("dogrulama_ciktilari.csv"))) == 436
print("PİLOT TAMAMLANDI", model_yeri.name, sonuc_dosya.name, sep="\\n")
'''
    c.insert(8,MODEL_KAYDET)
    nb['cells'].append(dict(cell_type='code',outputs=[],metadata={},execution_count=None))
    for i,code in enumerate(c):
        if i:
            compile('\n'.join(line for line in code.splitlines() if not line.startswith(('!','%'))),str(i),'exec')
        nb['cells'][i]['source']=code.splitlines(True)
    assert 'files.upload' not in ''.join(c) and c[7].count('trainer.train(')==1
    beklenen=ast.literal_eval(c[3].split('beklenen = ')[1].splitlines()[0])
    zip_path=PILOT/'E5_pilot_veri.zip'
    with ZipFile(zip_path) as z:
        assert z.testzip() is None
        assert {k:hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()}==beklenen
    (OUT/zip_path.name).write_bytes(zip_path.read_bytes())
    (OUT/'E5_pilot.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding='utf8')

if __name__=='__main__':
    main()
