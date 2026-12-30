@echo off
cd /d "%~dp0"
call "%~dp0_ensure_env.bat"
if errorlevel 1 exit /b 1
"%~dp0venv\Scripts\python.exe" run.py --execution-provider cuda %*
if errorlevel 1 pause
