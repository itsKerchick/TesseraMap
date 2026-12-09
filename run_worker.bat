@echo off
chcp 65001 >nul
title TesseraMap - GPU ML Worker
echo ========================================================
echo   TesseraMap GPU ML Worker
echo   Connecting to Gateway via WebSocket tunnel...
echo ========================================================

REM Gateway WebSocket URL:
REM Local gateway:  ws://127.0.0.1:7861/ws/worker
REM Remote gateway: wss://your-domain.com/ws/worker
set "GATEWAY_URL=ws://127.0.0.1:7861/ws/worker"
set "WORKER_SECRET=change-me-secret"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)
"%PYTHON%" worker.py --gateway "%GATEWAY_URL%" --token "%WORKER_SECRET%"
pause
