@echo off
rem Plays match after match against people by itself; Ctrl+F9 stops and starts it. The game runs as administrator, so this must too.
chcp 65001 >nul
cd /d "%~dp0"
net session >nul 2>&1
if errorlevel 1 (
  sudo --new-window cmd /c "%~f0" %*
  exit /b
)
call "%~dp0start-live.cmd" --match --interval 0.1 %*
