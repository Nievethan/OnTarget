@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run SETUP_DEMO.bat first.
 pause
 exit /b 1
)
.venv\Scripts\python.exe app.py
pause
