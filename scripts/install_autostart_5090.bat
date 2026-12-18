@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Register RTX 5090 Boot Auto-Start Watchdog (Windows Task Scheduler)
REM
REM Manages both:
REM   1. Qwen4-35B-A3B OpenAI server (0.0.0.0:8888)
REM   2. Robot Vision V3 Full-GPU HTTP/WebSocket Gateway (0.0.0.0:8780)
REM With crash/health-failure auto-restart and 10 MB x 5 rotating logs in:
REM   C:\robot_vision_v3\runtime_state\logs\
REM
REM Usage (run as Administrator):
REM   scripts\install_autostart_5090.bat             -> ONSTART as SYSTEM (boot auto-start)
REM   scripts\install_autostart_5090.bat --onlogon   -> ONLOGON as current user
REM ============================================================================

set "REPO_DIR=%~dp0.."
for %%I in ("%REPO_DIR%") do set "REPO_DIR=%%~fI"
set "TASK_NAME=RobotVisionV3_5090_Watchdog"
set "RUNNER=%REPO_DIR%\scripts\run_watchdog_5090.bat"

if not exist "%RUNNER%" (
    echo [ERROR] Missing launcher: %RUNNER%
    exit /b 1
)

set "TRIGGER=ONSTART"
if /I "%~1"=="--onlogon" set "TRIGGER=ONLOGON"

echo [Autostart] Installing Scheduled Task "%TASK_NAME%" Trigger=%TRIGGER%
echo [Autostart] Runner=%RUNNER%

if /I "%TRIGGER%"=="ONLOGON" goto install_onlogon

schtasks /Create /F /TN "%TASK_NAME%" /SC ONSTART /RU SYSTEM /RL HIGHEST /TR "cmd.exe /c \"%RUNNER%\""
if errorlevel 1 goto fail
goto tune_limits

:install_onlogon
schtasks /Create /F /TN "%TASK_NAME%" /SC ONLOGON /RL HIGHEST /TR "cmd.exe /c \"%RUNNER%\""
if errorlevel 1 goto fail

:tune_limits
REM Remove default 72-hour Windows Task Scheduler execution limit so watchdog runs 24/7
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $t = Get-ScheduledTask -TaskName '%TASK_NAME%'; $s = $t.Settings; $s.ExecutionTimeLimit = 'PT0S'; $s.RestartCount = 3; $s.RestartInterval = 'PT1M'; Set-ScheduledTask -TaskName '%TASK_NAME%' -Settings $s | Out-Null; Write-Host '[Autostart] Unlimited execution time + 3x OS restart configured.' } catch { Write-Host '[Autostart] Warning: could not patch task XML settings:' $_.Exception.Message }"

echo.
echo [OK] Scheduled Task "%TASK_NAME%" installed.
echo   Query : schtasks /Query /TN "%TASK_NAME%" /V /FO LIST
echo   Start : schtasks /Run /TN "%TASK_NAME%"
echo   Remove: scripts\uninstall_autostart_5090.bat
exit /b 0

:fail
echo [ERROR] Failed to register Scheduled Task. Run this script as Administrator.
exit /b 1
