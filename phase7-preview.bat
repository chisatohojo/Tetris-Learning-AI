@echo off
setlocal
cd /d "%~dp0"
if not exist "artifacts\phase7\index.html" (
  echo Missing local video. See docs\phase7-production.md.
  pause
  exit /b 1
)
start "" "%~dp0artifacts\phase7\index.html"
