@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 goto fail
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Setup complete. Run START_DEMO.bat.
pause
exit /b 0
:fail
echo Setup failed. Use Python 3.11 or 3.12 and check the error above.
pause
exit /b 1
