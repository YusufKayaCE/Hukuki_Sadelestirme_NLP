"""Üretim ve hüküm bütünlüğü, ağ ve model indirmesi olmadan."""
import csv
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from src.nli import satir
from src.model import HybridSimplifier, LegalTextSimplifier, anlam_denetimi
from src.uretim_koruma import KaynakTekrarSiniri, bitis, riskler

E5 = Path(__file__).resolve().parents[1]/"data/processed/e5_aday"


def test_isinlar_ve_kaynaktaki_tekrar():
    # İlk kaynak kalıbı iki kez içeriyor, ikincide tek kullanım var.
    kontrol=KaynakTekrarSiniri(torch.tensor([[2,3,4,2,3,4,1],[2,3,4,5,6,7,1]]),3)
    satir=[0,2,3,4,2,3]
    ids=torch.tensor([satir,[0,2,3,5,2,3],satir,[0,2,3,5,2,3]])
    scores=kontrol(ids,torch.zeros((4,8)))
    assert scores[0,4]==0 and scores[2,4].isneginf()
    assert scores[1,5].isneginf() and scores[3,5].isneginf()
    assert not scores[:,1].isneginf().any()
    ucuncu=torch.tensor([satir+[4,2,3]]*4)
    assert kontrol(ucuncu,torch.zeros((4,8)))[:,4].isneginf().all()


@pytest.mark.parametrize("tokens,beklenen",[
    ([0,12,13,1,0,0,-100],(3,True)),
    ([0,12,13,0,0,-100],(2,False)),
    ([12,13,1],(3,True)),([0,1],(1,True)),([0,0],(0,False)),
])
def test_bitis(tokens,beklenen):
    assert bitis(tokens)==beklenen


@pytest.mark.parametrize("hedef",[
    "Mahkeme karar verir ve", "Mahkeme karar", "Başvuru (reddedilir.", "Mahkeme karar verir ve.",
    "Mahkeme karar verir...", "Mahkeme karar verir,", "Mahkeme karar verir;",
])
def test_kesik(hedef):
    assert any(x.startswith("kesik") for x in riskler("Mahkeme karar verir.",hedef,True))


def test_izinli_tekrar_ve_sade_bolme():
    a="Birinci fıkranın (a) bendi uygulanır. Birinci fıkranın (a) bendi ayrıca açıklanır."
    assert not riskler(a,a.replace("ayrıca","ayrıntılı olarak"))
    assert not riskler("Alıcı bedeli öder ve satıcı ürünü teslim eder.",
                       "Alıcı bedeli öder. Satıcı ürünü teslim eder.")
    assert not riskler("İşveren işçiye ödeme yapar.", "İşveren işçiye öder.")
    assert riskler("Hak sahibi başvurur.", "Hak sahibi başvurur. Hak sahibi başvurur.")[0].startswith("tekrar")
    assert riskler("Karar verilir.", "Karar verilir karar verilir.")[0].startswith("tekrar")
    assert riskler("Tam süreliden kısmi süreliye geçer.", "Kısmi süreliden kısmi süreliye geçer.")[0].startswith("tekrar")


def test_sonda_ve_ortada_kayip():
    for a,b in [
        ("Mahkeme başvuru için gerekli tüm belgeleri inceler ve sonucunu taraflara yazılı olarak bildirir.",
         "Mahkeme başvuru için gerekli tüm belgeleri inceler."),
        ("Yönetim başvuru için gerekli belgeleri inceler ve çalışanların haklarına ilişkin raporu hazırlar ve kararı açıklar.",
         "Yönetim başvuru için gerekli belgeleri inceler ve kararı açıklar."),
        ("Koşullar a) imza, b) kimlik belgesi, c) dilekçedir.", "Koşullar a) imza, c) dilekçedir."),
    ]:
        assert riskler(a,b)
        assert anlam_denetimi(a,b)
        info={}
        sonuc=satir(a,b,(1,1,0,0),aciklama=info,uretim_riskleri=riskler(a,b))
        assert sonuc["kritik"] and info["kritik_neden"]


class Kodlayici:
    eos_token_id=1
    pad_token_id=0

    def __init__(self):
        self.rows={}

    def __call__(self,texts,**kwargs):
        assert kwargs["truncation"] is False
        return {"input_ids":[[2]*len(t.split())+[1] for t in texts]}

    def pad(self,rows,**kwargs):
        width=max(len(r["input_ids"]) for r in rows)
        return BatchEncoding({k:torch.tensor([r[k]+[0]*(width-len(r[k])) for r in rows])
                              for k in ("input_ids","attention_mask")})

    def decode(self,row,**kwargs):
        return self.rows[row[1]]


def test_ilk_adayda_ceza_tersine_donerse_yeniden_dene():
    m = sahte([("Kişiye ceza verilir.", True)], [("Kişiye ceza verilmez.", True)])
    assert m.simplify_batch(["Kişi cezalandırılmaz."]) == ["Kişiye ceza verilmez."]
    assert len(m.calls) == 2


def sahte(*partiler):
    m=LegalTextSimplifier.__new__(LegalTextSimplifier)
    m.is_loaded=True
    m.device="cpu"
    m.task_prefix="sadeleştir: "
    m.tokenizer=Kodlayici()
    m.calls=[]
    def generate(input_ids, **kw):
        j=len(m.calls)
        m.calls.append((input_ids.shape,kw))
        ids=[]
        for text,eos in partiler[j]:
            key=10+len(m.tokenizer.rows)
            m.tokenizer.rows[key]=text
            ids.append([0,key,int(eos)])
        return torch.tensor(ids)
    m.model=SimpleNamespace(generate=generate)
    return m


def test_yalniz_riskli_ikinci_kez_uretilir():
    m=sahte([("Bedeli öder.",True),("Karar verilir.",False)],[("Mahkeme karar verir.",True)])
    sonuc=m.simplify_batch(["Bedeli ifa eder.","Mahkeme karara varır."])
    assert sonuc==["Bedeli öder.","Mahkeme karar verir."]
    assert [s[0] for s,_ in m.calls]==[2,1]
    assert [k["logits_processor"][-1].n for _,k in m.calls]==[10,8]
    assert all(k["max_length"]==256 for _,k in m.calls)


def test_ikinci_uretim_anlam_kaybinda_kaynak_korunur():
    src="Kiracı bedeli on gün içinde öder."
    m=sahte([("Kiracı ve",False)],[("Kiracı bedeli iki gün içinde öder.",True)])
    d=HybridSimplifier(simplifier=m).simplify(src)["sentence_details"][0]
    assert d["output"]==src and d["status"]=="korundu"
    assert d["yeniden_uretildi"] and "kesik" in d["reason"]
    assert d["model_output"]=="Kiracı ve"


def test_tek_asiri_uzun_girdi_partide_kesilmez():
    uzun="hüküm "*550+"Son istisna saklıdır."
    m=sahte([("Karar verir.",True)])
    assert m.simplify_batch([uzun,"","Karara varır."])==[uzun,"","Karar verir."]
    assert m.calls[0][0][0]==1 and m.calls[0][0][1]<10
    assert m.simplify(uzun)==uzun


def test_alt_bentler_ve_fikralar_kaybolmaz():
    m=sahte([("Bedeli öder.",True),("Karar ve",False)],[("",False)])
    assert m.simplify("(1) Bedeli ifa eder. (2) Karar kesindir.")=="(1) Bedeli öder. (2) Karar kesindir."
    m=sahte([("Tek çıktı.",True)])
    assert m.simplify_sentencewise(["İlk cümle. İkinci cümle."])==["İlk cümle. İkinci cümle."]


def test_hukuki_terim_tekrari_pilot_ve_referans():
    with (E5/"pilot_analiz/esleme.csv").open(encoding="utf-8-sig") as f:
        rows={int(r["no"]):r for r in csv.DictReader(f)}
    for tur,ids in [("tekrar",[213,224,369,428,430]),("eksik",[139,141,171,187,219,351,372]),
                    ("kesik",[213,369,430])]:
        for i in ids:
            r=rows[i]
            assert any(x.startswith(tur) for x in riskler(r["original"],r["pilot"])),i
    for i in [141,149,171,187,213,224,258,346,369,428,429]:
        assert not riskler(rows[i]["original"],rows[i]["simplified"]),i


def test_bir_cumlenin_hatasi_grubu_dusurmez():
    m = sahte()

    def generate(input_ids, **kw):
        m.calls.append(input_ids.shape)
        if input_ids.shape[0] > 1 or input_ids.shape[1] == 5:  # toplu üretim ve 4 sözcüklü cümle hata verir
            raise RuntimeError("bellek yetmedi")
        key = 10 + len(m.tokenizer.rows)
        m.tokenizer.rows[key] = "Bedeli öder."
        return torch.tensor([[0, key, 1]])
    m.model = SimpleNamespace(generate=generate)
    iyi, hatali = "Bedeli ifa eder.", "Dört sözcüklü cümle budur."
    m.task_prefix = ""
    a, b, c = m.simplify_batch([iyi, hatali, iyi], _detay=True)
    assert a.metin == c.metin == "Bedeli öder." and not a.neden
    assert b.metin == hatali and b.neden == "üretim hatası"


def test_model_sinirini_asan_cumle_nedeniyle_bildirilir():
    uzun = "hüküm " * 300 + "saklıdır."
    m = sahte()
    d, = HybridSimplifier(simplifier=m).simplify(uzun, max_length=256)["sentence_details"]
    assert d["status"] == "korundu" and "çok uzun" in d["reason"] and "256" in d["reason"] and not m.calls


def test_ham_olcum_ilk_uretimi_korur():
    from scripts.modeli_degerlendir import uret
    m = sahte([("Kişiye ceza verilir.", True)], [("Kişiye ceza verilmez.", True)])
    r = uret(HybridSimplifier(simplifier=m), ["Kişi cezalandırılmaz."]).iloc[0]
    assert r.ham == "Kişiye ceza verilir." and r.korumali == "Kişiye ceza verilmez."
