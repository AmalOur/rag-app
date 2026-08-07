@echo off
cd /d "%~dp0"

if not exist ".venv" (
  echo Creating virtual environment...
  python -m venv .venv
)
call .venv\Scripts\activate.bat

echo Installing dependencies (first run downloads a lot)...
python -m pip install --upgrade pip >nul
pip install -r requirements.txt

echo.
echo Starting Vault at http://localhost:8000  (Ctrl+C to stop)
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
