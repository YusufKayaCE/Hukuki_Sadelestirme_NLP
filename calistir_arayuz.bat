@echo off
chcp 65001 > nul
echo ======================================================================
echo Hukuki Metin Sadelestirici - Web Arayuzu Baslatiliyor...
echo ======================================================================
echo.
echo Tarayiciniz otomatik olarak acilacaktir (http://localhost:8501)
echo Uygulamayi durdurmak icin bu pencereyi kapatabilir veya Ctrl+C yapabilirsiniz.
echo.
python -m streamlit run app.py
pause
