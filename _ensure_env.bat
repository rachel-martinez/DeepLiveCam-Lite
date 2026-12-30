@echo off
setlocal EnableExtensions
cd /d "%~dp0"
set "VPY=%~dp0venv\Scripts\python.exe"
set "CHECK=import sys, importlib.metadata as m, cv2, PySide6, onnxruntime; sys.exit(0 if sys.version_info[:2] >= (3, 10) and m.packages_distributions().get('onnxruntime') == ['onnxruntime-gpu'] else 1)"

if not exist "%VPY%" (
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
    exit /b 0
)
"%VPY%" -c "%CHECK%" >nul 2>nul
if errorlevel 1 (
    call "%~dp0setup.bat"
    if errorlevel 1 exit /b 1
)
exit /b 0
