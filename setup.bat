@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if %errorlevel%==0 (set PY=py -3) else (set PY=python)
if not exist .venv (
  echo Creating virtual environment in .venv ...
  %PY% -m venv .venv || goto :fail
)
call .venv\Scripts\activate.bat || goto :fail
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || goto :fail
echo.
echo Setup done. Start Deepline with run.bat
pause
exit /b 0
:fail
echo Setup failed. Python 3.11+ must be installed and on PATH.
pause
exit /b 1
