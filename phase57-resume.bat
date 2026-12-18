@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing virtual environment. No training started.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m falling_blocks.phase57_resume
if errorlevel 1 (
    echo No new training was started. Review the message above.
    pause
    exit /b 1
)
timeout /t 8 >nul
