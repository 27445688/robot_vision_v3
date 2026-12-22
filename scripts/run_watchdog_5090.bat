@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM RTX 5090 32GB - Watchdog Supervisor Launcher (Qwen4 8888 + Vision V3 8780)
REM
REM Optional local secrets/overrides (gitignored):
REM   Create runtime_state\env.5090.bat containing e.g.:
REM     set "VISION_V3_API_TOKEN=your-secret-token"
REM     set "QWEN4_MODE=mode_a"
REM     set "SERVER_CONFIG=config\server.5090_full_gpu.json"
REM ============================================================================

set "REPO_DIR=%~dp0.."
for %%I in ("%REPO_DIR%") do set "REPO_DIR=%%~fI"
pushd "%REPO_DIR%"

if exist "runtime_state\env.5090.bat" (
    call "runtime_state\env.5090.bat"
)

set "PYTHON_EXE=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

if "%SERVER_CONFIG%"=="" set "SERVER_CONFIG=config\server.5090_mono_rgb.json"
if "%CALIBRATION_CONFIG%"=="" set "CALIBRATION_CONFIG=config\calibration.json"
if "%ROBOTS_CONFIG%"=="" set "ROBOTS_CONFIG=config\robots.example.json"
if "%QWEN4_MODE%"=="" set "QWEN4_MODE=mode_a"
if "%LOG_DIR%"=="" set "LOG_DIR=runtime_state\logs"

"%PYTHON_EXE%" "%REPO_DIR%\scripts\watchdog_5090.py" ^
    --server-config "%SERVER_CONFIG%" ^
    --calibration "%CALIBRATION_CONFIG%" ^
    --robots "%ROBOTS_CONFIG%" ^
    --qwen4-mode "%QWEN4_MODE%" ^
    --log-dir "%LOG_DIR%" ^
    %*
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
