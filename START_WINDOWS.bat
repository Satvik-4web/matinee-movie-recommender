@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Install Python 3.10 or newer, with the Python launcher, then run this again.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe py -3 -m venv .venv
if errorlevel 1 goto failed
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Open http://127.0.0.1:8502 in your browser. Press Ctrl+C here to stop.
.venv\Scripts\python.exe web_app.py
pause
exit /b
:failed
echo Setup failed. Check the error above and your internet connection.
pause
exit /b 1
