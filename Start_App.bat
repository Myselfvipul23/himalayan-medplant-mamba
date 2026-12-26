
@echo off
title Himalayan Medplant AI

cd /d "C:\Users\vipul\Desktop\files\himalayan-medplant-mamba\himalayan-medplant-mamba"

echo ==========================================
echo       HIMALAYAN MEDPLANT AI
echo ==========================================
echo.

echo Checking Python environment...

if not exist ".venv312\Scripts\python.exe" (
    echo ERROR: Python not found!
    echo Current folder: %CD%
    pause
    exit /b 1
)

echo Python environment found!
echo Starting AI server...
echo.

start "" powershell -NoProfile -Command "$u='http://127.0.0.1:8000'; for($i=0;$i -lt 120;$i++){try{$r=Invoke-WebRequest $u -TimeoutSec 2; if($r.StatusCode -eq 200){Start-Process $u; exit}}catch{}; Start-Sleep 1}; Write-Host 'Server startup timeout'"

".venv312\Scripts\python.exe" app/server.py --ckpt runs/convnext_tiny/best.pt

echo.
echo Himalayan Medplant AI stopped.
pause
