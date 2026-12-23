@echo off
rem Live helper: waits for the game, shows hints, keeps frames and advice in runs\record. Closes with the game.
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=%~dp0..\..\.venv\Scripts\python.exe
"%PY%" scripts\assist.py --wait --record --interval 0.3 %*
if errorlevel 1 pause
