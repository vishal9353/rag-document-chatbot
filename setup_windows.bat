@echo off
REM One-time setup for Windows (Command Prompt). Double-click or run: setup_windows.bat
setlocal
cd /d "%~dp0"

set PYCMD=
py -3.12 --version >nul 2>nul && set PYCMD=py -3.12
if "%PYCMD%"=="" (
    echo Python 3.12 not found - using the default "python" instead.
    set PYCMD=python
)

echo Creating virtual environment with %PYCMD% ...
%PYCMD% -m venv .venv || goto :fail
call .venv\Scripts\activate.bat || goto :fail
python --version

echo Installing CPU-only PyTorch ...
python -m pip install --upgrade pip || goto :fail
pip install torch --index-url https://download.pytorch.org/whl/cpu || goto :fail

echo Installing project requirements ...
pip install -r requirements.txt || goto :fail

echo Downloading the embedding model (one time, needs internet) ...
python -m scripts.download_models || goto :fail

echo Running checks ...
python -m scripts.verify_setup --deep
pytest -q

echo.
echo Setup finished. Start the app with:  run_app.bat
exit /b 0

:fail
echo.
echo Setup failed - read the error above. See README.md "Troubleshooting".
exit /b 1
