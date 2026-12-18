@echo off
setlocal

REM ============================================================================
REM Remove RTX 5090 Boot Auto-Start Watchdog Scheduled Task
REM ============================================================================

set "TASK_NAME=RobotVisionV3_5090_Watchdog"

echo [Autostart] Stopping and deleting Scheduled Task "%TASK_NAME%"...
schtasks /End /TN "%TASK_NAME%" >nul 2>&1
schtasks /Delete /TN "%TASK_NAME%" /F
if errorlevel 1 (
    echo [WARN] Task "%TASK_NAME%" may not exist or requires Administrator privileges.
    exit /b 1
)

echo [OK] Scheduled Task "%TASK_NAME%" removed.
exit /b 0
