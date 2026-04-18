@echo off
title Marked EventFlow - Full Study
color 0A

echo ================================================
echo    MARKED EVENTFLOW - FULL STUDY RUNNER
echo ================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Please install Python first.
    pause
    exit
)

cd /d "%~dp0"

echo [1/5] Installing requirements...
pip install -r requirements.txt -q || goto :err
echo Done.
echo.

echo [2/5] Downloading datasets (StackOverflow, Retweet, MIMIC-II)...
python data/download.py --all || goto :err
echo Done.
echo.

echo [3/5] Running unit tests...
python -m pytest tests/ -v
echo.

echo [4/5] Ablation study on StackOverflow (4 variants)...
python evaluation/ablation_study.py || goto :err
echo.

echo [5/5] Multi-dataset evaluation (3 datasets)...
python evaluation/multi_dataset_eval.py || goto :err
echo.

echo ================================================
echo                   FINISHED
echo ================================================
echo Result files:
echo   evaluation\ablation_results.json
echo   evaluation\ablation_results.txt
echo   evaluation\multi_dataset_results.json
echo   evaluation\multi_dataset_results.txt
echo   evaluation\ablation_full.json / ablation_no_hawkes.json / ablation_no_mark.json / ablation_independent.json
echo   evaluation\md_stackoverflow.json / md_mimic_ii.json / md_retweet.json
echo ================================================
pause
exit /b 0

:err
echo.
echo [ERROR] A step failed. See output above.
pause
exit /b 1
