@echo off
setlocal

REM ===== Go to script folder =====
cd /d %~dp0

set "APP=app_simple.py"

if not exist "%APP%" (
  echo [ERROR] "%APP%" not found in %cd%
  echo Make sure app_simple.py is in this folder.
  pause
  exit /b 1
)

REM ===== Ensure virtual env exists =====
if not exist ".venv\Scripts\python.exe" (
  echo [INFO] Creating virtual environment...
  where py >nul 2>&1
  if %errorlevel%==0 (
    py -3 -m venv .venv
  ) else (
    python -m venv .venv
  )
)

if not exist ".venv\Scripts\python.exe" (
  echo [ERROR] Could not create .venv. Install Python 3 and add it to PATH.
  pause
  exit /b 1
)

REM ===== Activate venv =====
call .venv\Scripts\activate

REM ===== Install deps =====
echo [INFO] Upgrading pip...
python -m pip install --upgrade pip

if exist "requirements.txt" (
  echo [INFO] Installing from requirements.txt...
  pip install -r requirements.txt
) else (
  echo [INFO] Installing standard dependencies...
  pip install streamlit opencv-python numpy pillow ezdxf shapely
)

REM ===== Run Simple UI =====
echo.
echo [INFO] Launching Simple UI: %APP%
streamlit run "%APP%"
echo.
pause
