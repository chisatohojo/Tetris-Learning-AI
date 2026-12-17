@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
    echo Python virtual environment was not found.
    pause
    exit /b 1
)
start "Phase 3 Monitor" ".venv\Scripts\pythonw.exe" -m falling_blocks.evolution_monitor %*
