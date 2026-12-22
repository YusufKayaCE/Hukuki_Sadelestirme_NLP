"""Colab için önerilen kontrol. Bu veri setinde her hedefin token dizisi benzersizdir."""
import numpy as np

def hizala(tahmin, etiket, beklenen, pad=0):
    """Her çıktıyı birlikte üretilen etiketle eşleştir. Sadece sondaki dolguyu sil."""
    def anahtar(ids):
        row=list(map(int,ids))
        while row and row[-1] in (pad,-100):
            row.pop()
        if not row or -100 in row:
            raise ValueError('Boş veya eksik hedef')
        return tuple(row)
    if etiket is None or len(tahmin)!=len(etiket) or len(tahmin)!=len(beklenen):
        raise ValueError('Doğrulama satırı sayısı uyuşmuyor')
    dizi=[anahtar(r) for r in beklenen]
    sira={anahtar(r):j for j,r in enumerate(etiket)}
    if len(sira)!=len(dizi) or set(sira)!=set(dizi):
        raise ValueError('Yinelenen veya yabancı hedef. Kalıcı örnek kimliği gerekli.')
    yer=np.array([sira[k] for k in dizi],dtype=int)
    return np.asarray(tahmin)[yer],yer
