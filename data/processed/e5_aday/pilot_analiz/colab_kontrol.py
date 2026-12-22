# İsteğe bağlı. Yalnız 20.12.2026 pilotu hâlâ bellekteyse yeni bir hücreye yapıştırın.
# Eğitim veya yeni tahmin yapmaz. Oturumdaki değişkenleri değiştirmez, dosya yazmaz.
def pilot_sirasini_dogrula(sonuc, val_ds):
    from hashlib import sha256

    def anahtar(ids):
        t = list(map(int, ids))
        while t and t[-1] in (-100, 0):
            t.pop()
        if not t or -100 in t:
            raise ValueError("Eksik etiket")
        return tuple(t)

    if sonuc.label_ids is None or len(val_ds["labels"]) != 436 or len(sonuc.label_ids) != 436:
        raise ValueError("İlk pilotun 436 etiketi gerekli")
    sira = {anahtar(r): i for i, r in enumerate(val_ds["labels"], 1)}
    no = [sira[anahtar(r)] for r in sonuc.label_ids]
    if len(set(no)) != 436:
        raise ValueError("Eşleşme tekil değil")
    ozet = sha256(",".join(map(str, no)).encode("ascii")).hexdigest()
    if ozet != "83140c670c810bc19244e238cfede0e146b0baf7b3e807ee8ac9e4bb516b55a2":
        raise ValueError("Sıra arşiv analizinden farklı. İlk predict çağrısının sonucunu kontrol edin.")
    print("436/436 etiket sırası arşiv analiziyle uyumlu. Yeri farklı olanlar", 
          sum(i != j for i, j in enumerate(no, 1)))

if __name__ == "__main__":
    pilot_sirasini_dogrula(sonuc, val_ds)
