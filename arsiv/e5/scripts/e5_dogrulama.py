"""E5 defterlerine doğrudan gömülür. Girdi ve etiketler Trainer ile birlikte toplanır."""
import hashlib
import json
import numpy as np


def dizi_anahtari(ids):
    # DataCollator, generate ve partiler arası birleştirme farklı dolgu kullanır.
    row = list(map(int, ids))
    while row and row[-1] in (0, -100):
        row.pop()
    if not row or row[-1] != 1 or any(x <= 0 for x in row):
        raise ValueError("Geçersiz veya kesik doğrulama dizisi")
    return tuple(row)


class DogrulamaSirasi:
    def __init__(self, kaynaklar, girdiler, etiketler):
        self.kimlikler = [hashlib.sha256(x.encode("utf8")).hexdigest() for x in kaynaklar]
        self.konum = {dizi_anahtari(x): i for i, x in enumerate(girdiler)}
        self.hedef = [dizi_anahtari(x) for x in etiketler]
        n = len(kaynaklar)
        if not n or any(len(a) != n for a in (set(self.kimlikler), girdiler, self.konum, self.hedef)):
            raise ValueError("Kaynak kimliği eksik veya yineleniyor")

    def esle(self, deger):
        pred = deger.predictions
        if isinstance(pred, tuple):
            pred = pred[0]
        inputs = getattr(deger, "inputs", None)
        labels = deger.label_ids
        n = len(self.kimlikler)
        if any(x is None or len(x) != n for x in (inputs, labels, pred)):
            raise ValueError("Tahmin, girdi veya etiket sayısı uyuşmuyor")
        yer = np.full(n, -1, dtype=int)
        for j, (x, y) in enumerate(zip(inputs, labels)):
            i = self.konum.get(dizi_anahtari(x))
            if i is None or yer[i] != -1:
                raise ValueError(f"Yabancı veya yinelenen girdi, tahmin {j+1}")
            if dizi_anahtari(y) != self.hedef[i]:
                raise ValueError(f"Kaynak ve hedef uyuşmuyor, örnek {self.kimlikler[i]}")
            yer[i] = j
        if (yer < 0).any():
            raise ValueError("Eksik doğrulama örneği")
        return np.asarray(pred)[yer], yer

    def tablo(self, veri, yer, surum):
        df = veri[["kaynak_turu", "kanun", "madde", "original", "simplified"]].copy()
        df.insert(0, "ornek_id", self.kimlikler)
        df["tahmin_no"] = yer + 1
        df["etiket_ids"] = [json.dumps(ids, separators=(",", ":")) for ids in self.hedef]
        df["dogrulama_sha256"] = surum
        return df
