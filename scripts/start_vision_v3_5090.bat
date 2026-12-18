@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM RTX 5090 32GB - Robot Vision V3 Full-GPU Cloud Gateway One-Click Launcher
REM
REM Prerequisites:
REM   1. 6 TensorRT 11.5 FP16 engines in <repo>\models\*_fp16.engine
REM      (build via: .venv\Scripts\python.exe scripts\build_trt_engines.py)
REM   2. Shared Qwen4-35B-A3B server running on http://127.0.0.1:8888/v1
REM      (or pass --with-qwen4 to launch scripts\start_qwen4_5090.bat first)
REM
REM Usage:
REM   scripts\start_vision_v3_5090.bat                  -> start Vision V3 Gateway (port 8780)
REM   scripts\start_vision_v3_5090.bat --with-qwen4     -> ensure Qwen4 on 8888 then start Gateway
REM
REM Optional env overrides:
REM   set SERVER_CONFIG=config\server.5090_full_gpu.json
REM   set CALIBRATION_CONFIG=config\calibration.json
REM   set ROBOTS_CONFIG=config\robots.example.json
REM ============================================================================

set "REPO_DIR=%~dp0.."
pushd "%REPO_DIR%"

set "PYTHON_EXE=%REPO_DIR%\.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" set "PYTHON_EXE=python"

if "%SERVER_CONFIG%"=="" set "SERVER_CONFIG=config\server.5090_full_gpu.json"
if "%CALIBRATION_CONFIG%"=="" set "CALIBRATION_CONFIG=config\calibration.json"
if "%ROBOTS_CONFIG%"=="" set "ROBOTS_CONFIG=config\robots.example.json"

set "LAUNCH_QWEN4=0"
if /I "%~1"=="--with-qwen4" set "LAUNCH_QWEN4=1"

REM 1. Verify all 6 project-local FP16 TensorRT engines exist
set "MISSING_ENG=0"
for %%E in (
    rf_detr_small_fp16.engine
    rtmw_l_133_fp16.engine
    scrfd_10g_fp16.engine
    arcface_w600k_r50_fp16.engine
    osnet_ain_x1_0_fp16.engine
    fast_foundation_stereo_480x256_fp16.engine
) do (
    if not exist "models\%%E" (
        echo [MISS] Missing TensorRT engine: models\%%E
        set "MISSING_ENG=1"
    )
)
if "!MISSING_ENG!"=="1" (
    echo [ERROR] Build missing engines first: %PYTHON_EXE% scripts\build_trt_engines.py
    popd
    exit /b 1
)

REM 2. Check live Qwen4 slow-layer endpoint (bypassing Windows proxy for loopback)
"%PYTHON_EXE%" -c "import urllib.request, sys; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); sys.exit(0 if op.open('http://127.0.0.1:8888/health', timeout=3).status==200 else 1)" >nul 2>&1
if not errorlevel 1 goto qwen4_ready

if "!LAUNCH_QWEN4!"=="1" goto start_qwen4
echo [WARN] Qwen4 slow-layer not reachable at http://127.0.0.1:8888/health.
echo        Start it with scripts\start_qwen4_5090.bat or re-run with --with-qwen4.
goto after_qwen4

:start_qwen4
echo [VisionV3-5090] Starting Qwen4-35B-A3B on 0.0.0.0:8888 in background window...
start "Qwen4-35B-A3B-5090" cmd /c "%REPO_DIR%\scripts\start_qwen4_5090.bat" mode_a
echo [VisionV3-5090] Waiting for Qwen4 /health to become ready, up to 180s...
"%PYTHON_EXE%" -c "import time, urllib.request, sys; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); t0=time.time(); exec('while time.time()-t0<180:\n try:\n  if op.open(\"http://127.0.0.1:8888/health\", timeout=3).status==200: sys.exit(0)\n except Exception: pass\n time.sleep(2)\nsys.exit(1)')"
if errorlevel 1 (
    echo [ERROR] Timed out waiting for Qwen4 on http://127.0.0.1:8888/health
    popd
    exit /b 1
)

:qwen4_ready
echo [VisionV3-5090] Qwen4 slow-layer READY at http://127.0.0.1:8888/v1

:after_qwen4
REM 3. Strict config preflight check
"%PYTHON_EXE%" -m vision_v3 check-config --server "%SERVER_CONFIG%" --calibration "%CALIBRATION_CONFIG%" --robots "%ROBOTS_CONFIG%"
if errorlevel 1 (
    echo [ERROR] Config validation failed.
    popd
    exit /b 1
)

echo [VisionV3-5090] Launching FastAPI HTTP + WebSocket Gateway on /ws/v3/robot/{robot_id}...
"%PYTHON_EXE%" -m vision_v3 serve --server "%SERVER_CONFIG%" --calibration "%CALIBRATION_CONFIG%" --robots "%ROBOTS_CONFIG%"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
