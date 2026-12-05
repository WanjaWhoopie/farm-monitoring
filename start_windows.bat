@echo off
setlocal
cd /d "%~dp0backend"
set PORT=%1
if "%PORT%"=="" set PORT=8000
if not exist .venv\Scripts\python.exe (
  py -3 -m venv .venv
  if errorlevel 1 (echo Python 3.10+ is required. & pause & exit /b 1)
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (echo Dependency install failed. & pause & exit /b 1)
echo PigSense: http://127.0.0.1:%PORT%
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port %PORT%
pause
