@echo off
chcp 65001 >nul
title TesseraMap Server
echo Starting TesseraMap Standalone Server on http://127.0.0.1:7861 ...
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=.venv\Scripts\python.exe"
) else (
    set "PYTHON=python"
)
"%PYTHON%" server.py
pause
