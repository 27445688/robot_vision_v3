@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM Register RTX 5090 Auto-Start Watchdog (Windows Task Scheduler)
REM
REM Manages both:
REM   1. Qwen4-35B-A3B OpenAI server (0.0.0.0:8888)
REM   2. Robot Vision V3 Full-GPU HTTP/WebSocket Gateway (0.0.0.0:8780)
REM With crash/health-failure auto-restart and 10 MB x 5 rotating logs in:
REM   C:\robot_vision_v3\runtime_state\logs\
REM
REM IMPORTANT (WDDM GeForce RTX 5090):
REM   Consumer/GeForce RTX 5090 runs in WDDM driver mode, where Windows Session 0
REM   (NT AUTHORITY\SYSTEM) cannot access CUDA/TensorRT GPUs. Therefore the default
REM   is ONLOGON (interactive user session, full GPU access). For unattended cold-boot
REM   on WDDM GPUs, enable Windows AutoAdminLogon (e.g. Sysinternals Autologon).
REM   Use --system-onstart ONLY on TCC/Datacenter GPUs (e.g. L40S/A100/H100).
REM
REM Usage (run as Administrator):
REM   scripts\install_autostart_5090.bat                   -> ONLOGON (default, WDDM RTX 5090)
REM   scripts\install_autostart_5090.bat --system-onstart  -> ONSTART as SYSTEM (TCC GPUs only)
REM ============================================================================

set "REPO_DIR=%~dp0.."
for %%I in ("%REPO_DIR%") do set "REPO_DIR=%%~fI"
set "TASK_NAME=RobotVisionV3_5090_Watchdog"
set "RUNNER=%REPO_DIR%\scripts\run_watchdog_5090.bat"

if not exist "%RUNNER%" (
    echo [ERROR] Missing launcher: %RUNNER%
    exit /b 1
)

set "TRIGGER=ONLOGON"
if /I "%~1"=="--system-onstart" set "TRIGGER=ONSTART"

echo [Autostart] Installing Scheduled Task "%TASK_NAME%" Trigger=%TRIGGER%
echo [Autostart] Runner=%RUNNER%

if /I "%TRIGGER%"=="ONSTART" goto install_system_onstart

schtasks /Create /F /TN "%TASK_NAME%" /SC ONLOGON /RL HIGHEST /TR "cmd.exe /c \"%RUNNER%\""
if errorlevel 1 goto fail
goto tune_limits

:install_system_onstart
echo [WARN] --system-onstart runs in Session 0; GeForce WDDM GPUs are hidden from CUDA in Session 0!
schtasks /Create /F /TN "%TASK_NAME%" /SC ONSTART /RU SYSTEM /RL HIGHEST /TR "cmd.exe /c \"%RUNNER%\""
if errorlevel 1 goto fail

:tune_limits
REM Remove default 72-hour Windows Task Scheduler execution limit & prevent duplicate runs
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { $t = Get-ScheduledTask -TaskName '%TASK_NAME%'; $s = $t.Settings; $s.ExecutionTimeLimit = 'PT0S'; $s.RestartCount = 3; $s.RestartInterval = 'PT1M'; $s.MultipleInstances = 'IgnoreNew'; $s.DisallowStartIfOnBatteries = $false; $s.StopIfGoingOnBatteries = $false; Set-ScheduledTask -TaskName '%TASK_NAME%' -Settings $s | Out-Null; Write-Host '[Autostart] Unlimited execution time + IgnoreNew + 3x OS restart configured.' } catch { Write-Host '[Autostart] Warning: could not patch task XML settings:' $_.Exception.Message }"

echo.
echo [OK] Scheduled Task "%TASK_NAME%" installed (Trigger=%TRIGGER%).
echo   Query : schtasks /Query /TN "%TASK_NAME%" /V /FO LIST
echo   Start : schtasks /Run /TN "%TASK_NAME%"
echo   Remove: scripts\uninstall_autostart_5090.bat
exit /b 0

:fail
echo [ERROR] Failed to register Scheduled Task. Run this script as Administrator.
exit /b 1
