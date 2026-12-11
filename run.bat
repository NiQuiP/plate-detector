@echo off
setlocal
set "PYTHONUTF8=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Python proyek belum disiapkan. Ikuti bagian Instalasi di README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 %*
if errorlevel 1 (
    pause
    exit /b 1
)
