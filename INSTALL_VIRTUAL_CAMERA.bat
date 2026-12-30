@echo off
cd /d "%~dp0tools\UnityCapture-master\Install"
echo Registering Unity Capture virtual camera...
call "%~dp0tools\UnityCapture-master\Install\Install.bat"
echo.
echo If UAC appeared, press "Yes".
echo After this, choose "Unity Video Capture" as your camera in Discord.
pause
