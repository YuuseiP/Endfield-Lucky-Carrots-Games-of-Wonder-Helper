@echo off
rem Live helper that can also play: Ctrl+F9 starts and stops the clicking. The game runs as administrator, so this must too.
chcp 65001 >nul
cd /d "%~dp0"
net session >nul 2>&1
if errorlevel 1 (
  sudo --new-window cmd /c "%~f0" %*
  exit /b
)
call "%~dp0start-live.cmd" --auto --interval 0.1 %*
