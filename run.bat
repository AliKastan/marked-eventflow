@echo off
title Marked EventFlow
color 0A

echo ================================================
echo          MARKED EVENTFLOW - RUNNER
echo ================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python first.
    pause
    exit
)

:: Go to the script's directory
cd /d "%~dp0"

echo [1/4] Installing requirements...
pip install -r requirements.txt -q
echo Done.
echo.

echo [2/4] Generating data...
python data/download.py
echo Done.
echo.

echo [3/4] Running tests...
python -m pytest tests/ -v
echo.

echo [4/4] Training + Evaluation (this will take a while)...
echo Tip: To do a quick test, open configs/stackoverflow.yaml and set max_epochs to 5
echo.
pause

python main.py --config configs/stackoverflow.yaml --mode both

echo.
echo ================================================
echo                   FINISHED
echo Results saved to evaluation/results.json
echo ================================================
pause
