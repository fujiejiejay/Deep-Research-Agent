@echo off
setlocal
cd /d "%~dp0"

where conda >nul 2>&1
if errorlevel 1 (
    echo Conda not found. Please run this from an Anaconda Prompt or add conda to PATH.
    pause
    exit /b 1
)
call conda activate datapilot
if errorlevel 1 (
    pause
    exit /b 1
)

"%CONDA_PREFIX%\python.exe" -m deep_research.storage_runtime --start
if errorlevel 1 (
    echo Database check failed. Please fix the error above.
    pause
    exit /b 1
)

"%CONDA_PREFIX%\python.exe" -m deep_research.worker --check
if errorlevel 1 (
    echo Worker configuration check failed. Please fix the error above.
    pause
    exit /b 1
)

start "Deep Research Ingestion" /min "%CONDA_PREFIX%\python.exe" -m deep_research.worker --lane ingestion
start "Deep Research Interactive" cmd /k ""%CONDA_PREFIX%\python.exe" -m deep_research.worker --lane interactive"
start "Deep Research Worker" cmd /k ""%CONDA_PREFIX%\python.exe" -m deep_research.worker --lane research"
"%CONDA_PREFIX%\python.exe" -m uvicorn deep_research.api.app:app --host 127.0.0.1 --port 8000
pause
