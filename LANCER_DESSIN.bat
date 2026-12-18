@echo off
cd /d "%~dp0"
set PY=C:\Users\Moham\AppData\Local\Programs\Python\Python312\python.exe
if not exist "%PY%" set PY=py
"%PY%" run_drawing.py > log_dessin.txt 2>&1
if errorlevel 1 notepad log_dessin.txt
