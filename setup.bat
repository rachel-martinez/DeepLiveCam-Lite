@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "VPY=%~dp0venv\Scripts\python.exe"
set "CHECK=import sys, importlib.metadata as m, cv2, PySide6, onnxruntime; sys.exit(0 if sys.version_info[:2] >= (3, 10) and m.packages_distributions().get('onnxruntime') == ['onnxruntime-gpu'] else 1)"

rem --- 1) Existing venv: ready / repair / rebuild ---------------------
if exist "%VPY%" (
    "%VPY%" -c "%CHECK%" >nul 2>nul
    if not errorlevel 1 (
        echo [Setup] Environment is ready.
        exit /b 0
    )
    "%VPY%" -c "import sys; sys.exit(0 if sys.version_info[:2] >= (3, 10) else 1)" >nul 2>nul
    if not errorlevel 1 (
        echo [Setup] Installing missing dependencies into the existing venv...
        call :install_deps
        "%VPY%" -c "%CHECK%" >nul 2>nul
        if not errorlevel 1 (
            echo [Setup] Environment is ready.
            exit /b 0
        )
    )
    echo [Setup] Rebuilding the virtual environment...
    rmdir /s /q "%~dp0venv"
)

rem --- 2) Pick a supported Python (3.10 - 3.14 first) -----------------
set "PY_CMD="
for %%V in (3.14 3.13 3.12 3.11 3.10 3.15) do (
    if not defined PY_CMD (
        py -%%V -c "import sys" >nul 2>nul && set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    python -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 15) else 1)" >nul 2>nul && set "PY_CMD=python"
)
if not defined PY_CMD (
    echo.
    echo [Setup] Python 3.10+ was not found on this computer.
    echo         Install Python 3.14 from https://www.python.org/downloads/
    echo         and tick "Add python.exe to PATH", then run setup.bat again.
    echo.
    pause
    exit /b 1
)

echo [Setup] Creating virtual environment with %PY_CMD% ...
%PY_CMD% -m venv "%~dp0venv"
if errorlevel 1 (
    echo [Setup] Could not create the virtual environment.
    pause
    exit /b 1
)

call :install_deps
if errorlevel 1 (
    echo [Setup] Dependency installation failed. Check the internet connection and run setup.bat again.
    pause
    exit /b 1
)

"%VPY%" -c "%CHECK%" >nul 2>nul
if errorlevel 1 (
    echo [Setup] Dependencies were installed but failed to import.
    pause
    exit /b 1
)

echo [Setup] Done. You can now start the app with run.bat
exit /b 0

:install_deps
echo [Setup] Installing dependencies - this can take several minutes and about 6 GB of disk space ...
"%VPY%" -m pip install --upgrade pip
"%VPY%" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 exit /b 1
rem insightface pulls the CPU-only onnxruntime build, which overwrites the
rem files of onnxruntime-gpu. Put the GPU build back last so CUDA works.
echo [Setup] Activating the GPU build of onnxruntime ...
"%VPY%" -m pip uninstall -y onnxruntime >nul 2>nul
"%VPY%" -m pip install --force-reinstall --no-deps onnxruntime-gpu==1.26.0
exit /b %errorlevel%
