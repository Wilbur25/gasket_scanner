@echo off
setlocal enableextensions enabledelayedexpansion
cd /d "%~dp0"

set VENV=.venv
set PYEXE=%VENV%\Scripts\python.exe

REM Create venv if missing
if not exist "%PYEXE%" (
  echo [1/3] Creating virtual environment...
  where python >nul 2>&1
  if errorlevel 1 (
    where py >nul 2>&1
    if errorlevel 1 (
      echo Python not found. Install Python 3.11+ from https://www.python.org and re-run.
      pause
      exit /b 1
    )
    py -m venv "%VENV%"
  ) else (
    python -m venv "%VENV%"
  )
)

echo [2/3] Installing/Updating dependencies...
"%PYEXE%" -m pip install --upgrade pip
"%PYEXE%" -m pip install -r requirements.txt
if errorlevel 1 (
  echo Pip hiccup detected. Trying OpenCV headless fallback...
  "%PYEXE%" -m pip install opencv-python-headless
)

echo [3/3] Launching app...
"%PYEXE%" -m streamlit run app.py
echo.
echo If the window closes instantly, run this .bat from a Command Prompt to see errors.
pause
