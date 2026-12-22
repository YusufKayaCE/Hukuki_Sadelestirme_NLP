# Colab defterleri

Güncel eğitim defteri burada değildir: E5 paketi `python -X utf8 scripts/e5_paketle.py` ile üretilir ve defter paketin
içindedir (`data/processed/e5_aday/deney_v10/E5_deney.ipynb`). Son E5'in defteri `data/processed/e5_aday/e5_son/E5_son.ipynb`.

| Defter | Ne için | Durum |
|---|---|---|
| `colab_sentetik_veri_uret` | Qwen ile sade cümle üretimi | Bitti (3. tur verisi) |
| `colab_test_taslak_qwen` | İnsan testi v1 taslağı | Bitti |
| `colab_uretici_karsilastirma` | Üretici model seçimi | Bitti |
| `colab_hakem_ayar`, `colab_gemini_hakem` | Hakem ayarı ve ölçümü | Bitti |
| `colab_egitim_sade_v2` | E1-E4 eğitimi | Bitti; E3 bununla eğitildi |

- `colab_egitim_sade_v2` tarihsel kayıt olarak değiştirilmeden durur (arşivdeki E5 paketleme testleri onu okur). İçinde
  `DENEY = "E4"` seçili kalmıştır. Yazdırdığı `eski_yeni temiz SARI >= 50` koşulu 2026-12-13'te uygulanmadı; ayrıntı
  `spec.md` S38'de.
- `.py` ve `.ipynb` kopyaları aynı kalmalıdır: `tests/test_defterler.py`.
- Drive'a yüklenen filtre dosyaları: `src/sade_filtreler.py`, `src/metrics.py`, `src/preprocessor.py`
  (`scripts/sade_filtreler.py` yalnız köprüdür, tek başına çalışmaz).
- Daha eski defterler `arsiv/defterler/` içindedir.
