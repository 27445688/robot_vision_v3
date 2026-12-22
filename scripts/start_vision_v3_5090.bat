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

if "%SERVER_CONFIG%"=="" set "SERVER_CONFIG=config\server.5090_mono_rgb.json"
if "%CALIBRATION_CONFIG%"=="" set "CALIBRATION_CONFIG=config\calibration.json"
if "%ROBOTS_CONFIG%"=="" set "ROBOTS_CONFIG=config\robots.example.json"

set "LAUNCH_QWEN4=0"
if /I "%~1"=="--with-qwen4" set "LAUNCH_QWEN4=1"

REM 1. Verify required TensorRT engines referenced by SERVER_CONFIG exist
"%PYTHON_EXE%" -c "import json, pathlib, sys; cfg=json.load(open(sys.argv[1], encoding='utf-8')); gp=cfg.get('gpu_pool',{}); req=[]; [req.extend([gp['det_pose']['detector_model'], gp['det_pose']['pose_model']]) if gp.get('det_pose',{}).get('backend')=='tensorrt' else None]; [req.extend([gp['face_reid']['face_detector_model'], gp['face_reid']['face_recog_model'], gp['face_reid']['reid_model']]) if gp.get('face_reid',{}).get('backend')=='tensorrt' else None]; [req.append(gp['stereo_depth']['model']) if gp.get('stereo_depth',{}).get('backend')=='tensorrt' else None]; miss=[m for m in req if not pathlib.Path(m).exists()]; [print('[MISS] Missing TensorRT engine:', m) for m in miss]; sys.exit(1 if miss else 0)" "%SERVER_CONFIG%"
if errorlevel 1 (
    echo [ERROR] Build missing engines first: %PYTHON_EXE% scripts\build_trt_engines.py
    popd
    exit /b 1
)

REM 2. Check live Qwen4 slow-layer endpoint (derived from SERVER_CONFIG or QWEN4_HEALTH_URL, bypassing proxy)
if "%QWEN4_HEALTH_URL%"=="" (
    for /f "usebackq delims=" %%U in (`"%PYTHON_EXE%" -c "import json, urllib.parse; cfg=json.load(open(r'%SERVER_CONFIG%', encoding='utf-8')); base=cfg.get('semantic_vlm',{}).get('base_url','http://127.0.0.1:8888/v1'); u=urllib.parse.urlparse(base); print(f'{u.scheme or \"http\"}://{u.netloc or \"127.0.0.1:8888\"}/health')" 2^>nul`) do set "QWEN4_HEALTH_URL=%%U"
)
if "%QWEN4_HEALTH_URL%"=="" set "QWEN4_HEALTH_URL=http://127.0.0.1:8888/health"

"%PYTHON_EXE%" -c "import urllib.request, sys; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); sys.exit(0 if op.open(sys.argv[1], timeout=3).status==200 else 1)" "%QWEN4_HEALTH_URL%" >nul 2>&1
if not errorlevel 1 goto qwen4_ready

if "!LAUNCH_QWEN4!"=="1" goto start_qwen4
echo [WARN] Qwen4 slow-layer not reachable at %QWEN4_HEALTH_URL%.
echo        Start it with scripts\start_qwen4_5090.bat or re-run with --with-qwen4.
goto after_qwen4

:start_qwen4
echo [VisionV3-5090] Starting Qwen4-35B-A3B in background window...
start "Qwen4-35B-A3B-5090" cmd /c "%REPO_DIR%\scripts\start_qwen4_5090.bat" mode_a
echo [VisionV3-5090] Waiting for %QWEN4_HEALTH_URL% to become ready, up to 180s...
"%PYTHON_EXE%" -c "import time, urllib.request, sys; url=sys.argv[1]; op=urllib.request.build_opener(urllib.request.ProxyHandler({})); t0=time.time(); exec('while time.time()-t0<180:\n try:\n  if op.open(url, timeout=3).status==200: sys.exit(0)\n except Exception: pass\n time.sleep(2)\nsys.exit(1)')" "%QWEN4_HEALTH_URL%"
if errorlevel 1 (
    echo [ERROR] Timed out waiting for Qwen4 on %QWEN4_HEALTH_URL%
    popd
    exit /b 1
)

:qwen4_ready
echo [VisionV3-5090] Qwen4 slow-layer READY at %QWEN4_HEALTH_URL%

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
