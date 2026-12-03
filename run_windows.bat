@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Virtual environment not found. Run build_windows.bat first.
  pause
  exit /b 1
)
call .venv\Scripts\activate.bat
python app.py
