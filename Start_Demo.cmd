@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONEXE=python"
if exist ".venv\Scripts\python.exe" set "PYTHONEXE=.venv\Scripts\python.exe"
if exist ".venv_gpu\Scripts\python.exe" set "PYTHONEXE=.venv_gpu\Scripts\python.exe"
"%PYTHONEXE%" code/demo.py
if errorlevel 1 (
    echo Please install the packages with python -m pip install -r code\requirements.txt
    pause
)
