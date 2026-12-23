@echo off
setlocal
cd /d "%~dp0"
if not exist "artifacts\phase85\index.html" (
  echo Local masters missing. See docs\phase85-production.md.
  pause
  exit /b 1
)
start "" "%~dp0artifacts\phase85\index.html"
