@echo off
rem Helper for the three-player card game (dou dizhu): Ctrl+F9 starts and stops the clicking. The game runs as administrator, so this must too.
rem   start-ddz.cmd            advice, and it plays while Ctrl+F9 is on
rem   start-ddz.cmd --train    plays match after match in the training mode
chcp 65001 >nul
cd /d "%~dp0"
net session >nul 2>&1
if errorlevel 1 (
  sudo --new-window cmd /c "%~f0" %*
  exit /b
)
set PYTHONUTF8=1
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=%~dp0..\..\.venv\Scripts\python.exe
set ARGS=%*
if "%ARGS%"=="" set ARGS=--auto
"%PY%" scripts\ddz.py %ARGS%
if errorlevel 1 pause
