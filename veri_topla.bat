@echo off
chcp 65001 > nul
echo ======================================================================
echo Hukuki Metin Veri Toplama ve Zenginlestirme Baslatiliyor...
echo ======================================================================
python run_data_collection.py --limit 2500 --interval 5.0
pause
