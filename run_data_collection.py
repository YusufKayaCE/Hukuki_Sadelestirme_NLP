"""
Hukuki Metin Veri Toplama Başlatıcı (Runner Script)

Bu script, veri toplama modülünü (src/data_collector.py) yapılandırılmış
parametrelerle çalıştırır.

Kullanım:
    python run_data_collection.py
    python run_data_collection.py --limit 2000 --interval 5.0
    python run_data_collection.py --workers 8
"""

import os
import sys
import argparse
import time

# Proje ana dizinini path'e ekle
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Windows UTF-8 desteği
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.data_collector import run_collection


def main():
    parser = argparse.ArgumentParser(
        description="Hukuki Metin Veri Toplama ve Zenginleştirme Aracı",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="data/raw",
        help="Verilerin ve yedeklerin kaydedileceği hedef klasör"
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        default=2000,
        help="Her bir açık kaynaktan (Mevzuat, Yargıtay Corpus) çekilecek maksimum doküman sayısı"
    )
    parser.add_argument(
        "--interval", "-i",
        type=float,
        default=5.0,
        help="Otomatik yedek alma sıklığı (yüzde cinsinden, örn: 5.0 = her %%5'te bir)"
    )
    parser.add_argument(
        "--workers", "-w",
        type=int,
        default=None,
        help="Kullanılacak CPU çekirdek sayısı (None = Bilgisayarın tüm çekirdekleri)"
    )

    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("⚖️  HUKUKİ DİL SADELEŞTİRME - VERİ TOPLAMA SİSTEMİ")
    print("=" * 70)
    print(f"📁 Çıktı Klasörü        : {args.output}")
    print(f"📥 Kaynak Başına Limit  : {args.limit} doküman")
    print(f"💾 Yedekleme Aralığı    : Her %{args.interval:.1f} ilerlemede bir")
    print(f"⚡ CPU Çekirdek Kullanımı: {'TÜM ÇEKİRDEKLER' if args.workers is None else f'{args.workers} Çekirdek'}")
    print("=" * 70 + "\n")

    start_time = time.time()
    try:
        run_collection(
            output_dir=args.output,
            limit_per_source=args.limit,
            backup_interval=args.interval,
            num_workers=args.workers
        )
        total_time = round(time.time() - start_time, 2)
        print(f"\n✅ İşlem başarıyla tamamlandı! (Toplam Süre: {total_time} saniye)")
        print(f"📂 Oluşturulan Dosyalar:")
        print(f"   1. {os.path.join(args.output, 'training_pairs.csv')} (Model eğitimi için CSV çiftleri)")
        print(f"   2. {os.path.join(args.output, 'hukuki_veri_tamami.json')} (Tüm arşiv JSON formatında)")
        print(f"   3. {os.path.join(args.output, 'backups')} (Her %{args.interval:.1f} dilimde alınan zaman damgalı yedekler)")
    except KeyboardInterrupt:
        print("\n⚠️ İşlem kullanıcı tarafından durduruldu. Alınan yedekler backups/ klasöründe korunmaktadır.")
    except Exception as e:
        print(f"\n❌ Beklenmeyen bir hata oluştu: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
