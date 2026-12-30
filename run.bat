@echo off
cd /d "%~dp0"
"%~dp0venv\Scripts\python.exe" run.py
if errorlevel 1 pause
