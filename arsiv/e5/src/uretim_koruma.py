"""mT5 üretiminde kaynakta olmayan döngüler ve hüküm kaybı için ortak kontroller."""
from collections import Counter
import re
if __package__:
    from . import anlam_koruma as ak
else:
    import anlam_koruma as ak

PENCERE = 10
YENIDEN_PENCERE = 8
GIRIS_SINIRI = 512


def _pencereler(dizi, n):
    return (tuple(dizi[i:i+n]) for i in range(len(dizi)-n+1))


class KaynakTekrarSiniri:
    """Bir token dizisi kaynakta iki kez gerekiyorsa ikincisini engelleme."""

    def __init__(self, girdiler, n=PENCERE):
        if n < 2:
            raise ValueError("Pencere en az iki token olmalı")
        self.n = n
        self.kaynak = [Counter(_pencereler([t for t in x if t not in (0,1,-100)], n))
                       for x in girdiler.tolist()]

    def __call__(self, input_ids, scores):
        if input_ids.shape[1] < self.n:
            return scores
        isik, kalan = divmod(len(input_ids), len(self.kaynak))
        if kalan or not isik:
            raise ValueError("Üretim partisi ile kaynak eşleşmiyor")
        # Beam sırası adım başına değişir. Önceki ışının sayacını taşımayın.
        for i, row in enumerate(input_ids.tolist()):
            onek = tuple(row[-(self.n-1):])
            sayac = Counter(row[j+self.n-1] for j in range(len(row)-self.n+1)
                            if tuple(row[j:j+self.n-1]) == onek)
            kaynak = self.kaynak[i//isik]
            for token, adet in sayac.items():
                if token not in (0,1) and adet >= max(1, kaynak[onek+(token,)]):
                    scores[i, token] = -float("inf")
        return scores


def korumali_trainer(temel):
    """Her doğrulama partisinde yalnız girdi kimliklerinden tekrar sınırı oluştur."""
    class KorumaliTrainer(temel):
        def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None, **kwargs):
            if self.args.predict_with_generate and not prediction_loss_only:
                kwargs = {**(getattr(self, "_gen_kwargs", None) or {}), **kwargs}
                kwargs["logits_processor"] = [*(kwargs.get("logits_processor") or []),
                                               KaynakTekrarSiniri(inputs["input_ids"])]
            return super().prediction_step(model, inputs, prediction_loss_only,
                                           ignore_keys=ignore_keys, **kwargs)
    return KorumaliTrainer


def bitis(ids, eos=1, pad=0):
    """Doldurulmuş uzunluk yerine ilk EOS konumunu kullan. mT5 başlangıcı PAD."""
    row = list(map(int, ids))
    if row and row[0] == pad:
        row = row[1:]
    if eos in row:
        return row.index(eos)+1, True
    while row and row[-1] in (pad,-100):
        row.pop()
    return len(row), False


def _tekrar(k, h):
    # Kaynakta da geçen yasal kalıplara izin ver. Tekrar eden kısa sözcükleri
    # yalnız bitişik döngülerde say. Uzun dizilerde aynı söz öbeğinin çekimi değişebilir.
    for n in (1,2,3,4,5,6):
        if len(h) < n*2:
            break
        sayac = Counter(_pencereler(k,n))
        kac = 3 if n == 1 else 2
        for i in range(len(h)-n*kac+1):
            parca = h[i:i+n]
            if n == 2 and max(map(len,parca)) < 5:
                continue
            if h[i:i+n*kac] == parca*kac and sayac[tuple(parca)] < kac:
                return True
    for n, boy in ((7,None),(8,5)):
        a,b = ([w[:boy] for w in satir] for satir in (k,h))
        izin = Counter(_pencereler(a,n))
        if any(v > max(1,izin[p]) for p,v in Counter(_pencereler(b,n)).items()):
            return True
    return False


_BAGLAC = re.compile(r"\b(?:ve|veya|yahut|ile|ancak|fakat|çünkü|gibi|için|ya da|olmak üzere|karar verilen)$")
_AYNI_YON = re.compile(r"\b(\w+) (\w{4,}?)(?:den|dan|ten|tan) \1 \2y?[ae]\b")
_SOZCUK = re.compile(r"\w+")
_SON = re.compile(r"""[.!?]["'”’)\]]*$""")
_DUR = {"veya","ile","için","bir","olarak","gibi","olan","her","daha","ancak","sonra","önce"}


def _kapsam(k, a, b):
    if len(a) >= 8 and len(b) < .5*len(a):
        return True
    if len(a) < 12:
        return False
    # Kısaltılmış kökler kesin eşanlam kanıtı değildir. Yalnız metnin kalanı
    # büyük ölçüde kopyalandığında uzun, karşılıksız bölümleri risk say.
    def kokler(words):
        return [w[:4] for w in words if len(w)>=4 and w not in _DUR]
    x, y = kokler(a), kokler(b)
    sx, sy = set(x), set(y)
    if not y or sum(t in sx for t in y) < .90*len(y):
        return False
    if len(b) < .9*len(a):
        for bolum in re.split(r"[;!?]|\.(?=\s)|\s+(?:ve|veya|yahut|ayrıca)\s+",k):
            parca = kokler(_SOZCUK.findall(bolum))
            if len(parca)>=3 and not sy.intersection(parca):
                return True
        bosluk = 0
        for t in x:
            bosluk = 0 if t in sy else bosluk+1
            if bosluk >= 5 or (bosluk >= 4 and len(b) <= .8*len(a)):
                return True
    return False


def riskler(kaynak, cikti, eos=None):
    """Arşivde üretim kimlikleri yoksa EOS bilinmiyor. Bunu başarı sayma."""
    k,h = (ak.kucuk(s.strip()) for s in (kaynak,cikti))
    a,b = _SOZCUK.findall(k), _SOZCUK.findall(h)
    neden = []
    if eos is False:
        neden.append("kesik — bitiş belirteci yok")
    if not b:
        return neden+["boş çıktı"]
    if k == h:
        return neden
    # Örn. "tam süreliden kısmî süreliye" yerine "kısmî süreliden kısmî süreliye".
    if _tekrar(a,b) or (_AYNI_YON.search(h) and not _AYNI_YON.search(k)):
        neden.append("tekrar — kaynakta olmayan ifade döngüsü")
    if (h.endswith((",",":",";","…","...")) or _BAGLAC.search(h.rstrip(".!?"))
            or (_SON.search(k) and not _SON.search(h))
            or (k.count("(")==k.count(")") and h.count("(")!=h.count(")"))):
        neden.append("kesik — tamamlanmamış cümle")
    if ak._bentler(k)!=ak._bentler(h):
        neden.append("bent — işaret veya içerik kaybı")
    elif risk := ak._bent_riski(k,h):
        neden.append("bent — " + risk.removeprefix("bent — "))
    if risk := ak._bolum_kaybi(k,h):
        neden.append("eksik — " + risk.removeprefix("hüküm — "))
    if _kapsam(k,a,b):
        neden.append("eksik — hükmün bir bölümü atlanmış olabilir")
    return neden
