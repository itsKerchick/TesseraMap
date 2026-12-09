@echo off
chcp 65001 >nul
title TesseraMap - Gateway Server
echo Starting TesseraMap Gateway on http://0.0.0.0:7861 ...
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)
"%PYTHON%" gateway_server.py
pause
