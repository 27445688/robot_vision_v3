@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM RTX 5090 32GB - Native Multi-Project OpenAI Streaming Qwen4-35B-A3B Server
REM Runtime: C:\llama.cpp\llama-server.exe (CUDA 13.5 / Blackwell SM120)
REM Models:  C:\models\Qwen4-35B-A3B-GGUF (UD-IQ4_XS + engram-Q8_0 in RAM)
REM
REM Usage:
REM   start_qwen4_5090.bat           -> Mode A (Dedicated VLM, 16 slots, max QPS)
REM   start_qwen4_5090.bat mode_a    -> Mode A (Dedicated VLM, 16 slots)
REM   start_qwen4_5090.bat mode_b    -> Mode B (Co-located w/ Fast Layer, >=6GB VRAM free)
REM
REM Multi-project env overrides:
REM   set HOST=0.0.0.0               (default 0.0.0.0 for multi-project LAN/WAN access)
REM   set PORT=8888                  (OpenAI endpoint: http://%HOST%:%PORT%/v1)
REM   set API_KEY=sk-xxx             (optional bearer auth; empty = no auth)
REM   set REASONING_MODE=auto        (auto = per-request enable_thinking; off = force off)
REM ============================================================================

set "MODE=%~1"
if "%MODE%"=="" set "MODE=mode_a"

if "%LLAMA_SERVER%"=="" set "LLAMA_SERVER=C:\llama.cpp\llama-server.exe"
if "%MODEL_DIR%"=="" set "MODEL_DIR=C:\models\Qwen4-35B-A3B-GGUF"
if "%MAIN_GGUF%"=="" set "MAIN_GGUF=%MODEL_DIR%\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
if "%PLE_GGUF%"=="" set "PLE_GGUF=%MODEL_DIR%\engram\Qwen4-35B-A3B-engram-Q8_0.gguf_file"
if "%MMPROJ_GGUF%"=="" set "MMPROJ_GGUF=%MODEL_DIR%\mmproj-BF16.gguf"

if "%HOST%"=="" set "HOST=0.0.0.0"
if "%PORT%"=="" set "PORT=8888"
if "%MODEL_ALIAS%"=="" set "MODEL_ALIAS=Qwen4-35B-A3B"
if "%REASONING_MODE%"=="" set "REASONING_MODE=auto"
if "%KV_TYPE%"=="" set "KV_TYPE=q8_0"
if "%LOAD_MODE%"=="" set "LOAD_MODE=none"
if "%LAZY_MODE%"=="" set "LAZY_MODE=off"
if "%SPEC_TYPE%"=="" set "SPEC_TYPE=none"
if "%SPEC_DRAFT_MAX%"=="" set "SPEC_DRAFT_MAX=2"
if "%LLAMA_DEVICE%"=="" set "LLAMA_DEVICE=CUDA0"

if /I "%MODE%"=="mode_b" (
    REM Mode B: Co-located with Fast Layer TensorRT pool (reserves >= 6 GB VRAM)
    if "%PARALLEL_SLOTS%"=="" set "PARALLEL_SLOTS=8"
    if "%CTX_SIZE%"=="" set "CTX_SIZE=16384"
    if "%PER_SLOT_CTX%"=="" set "PER_SLOT_CTX=4096"
    if "%BATCH_SIZE%"=="" set "BATCH_SIZE=2048"
    if "%UBATCH_SIZE%"=="" set "UBATCH_SIZE=512"
) else (
    REM Mode A: Dedicated RTX 5090 32GB for VLM (high multi-robot concurrency)
    if "%PARALLEL_SLOTS%"=="" set "PARALLEL_SLOTS=16"
    if "%CTX_SIZE%"=="" set "CTX_SIZE=32768"
    if "%PER_SLOT_CTX%"=="" set "PER_SLOT_CTX=4096"
    if "%BATCH_SIZE%"=="" set "BATCH_SIZE=4096"
    if "%UBATCH_SIZE%"=="" set "UBATCH_SIZE=1024"
)

set "EXTRA_ARGS="
if not "%LLAMA_DEVICE%"=="" if /I not "%LLAMA_DEVICE%"=="auto" set "EXTRA_ARGS=!EXTRA_ARGS! --device %LLAMA_DEVICE%"
if not "!API_KEY!"=="" set "EXTRA_ARGS=!EXTRA_ARGS! --api-key "!API_KEY!""
if /I "%REASONING_MODE%"=="off" (
    set "EXTRA_ARGS=%EXTRA_ARGS% --reasoning off --reasoning-budget 0"
) else (
    set "EXTRA_ARGS=%EXTRA_ARGS% --reasoning auto"
)
if not "%SPEC_TYPE%"=="" if /I not "%SPEC_TYPE%"=="none" (
    set "EXTRA_ARGS=%EXTRA_ARGS% --spec-type %SPEC_TYPE% --spec-draft-n-max %SPEC_DRAFT_MAX%"
)
if not "%IMAGE_MAX_TOKENS%"=="" set "EXTRA_ARGS=%EXTRA_ARGS% --image-max-tokens %IMAGE_MAX_TOKENS%"

echo [Qwen4-5090] Mode=%MODE% Endpoint=http://%HOST%:%PORT%/v1 Model=%MODEL_ALIAS%
echo [Qwen4-5090] Slots=%PARALLEL_SLOTS% UnifiedCtx=%CTX_SIZE% PerSlotMax=%PER_SLOT_CTX% KV=%KV_TYPE% Lazy=%LAZY_MODE% Spec=%SPEC_TYPE% Reasoning=%REASONING_MODE%

"%LLAMA_SERVER%" ^
  -m "%MAIN_GGUF%" ^
  --ple "%PLE_GGUF%" ^
  --mmproj "%MMPROJ_GGUF%" ^
  --alias "%MODEL_ALIAS%" ^
  --host "%HOST%" ^
  --port "%PORT%" ^
  -ngl 999 ^
  -ot per_layer_token_embd=CPU ^
  --load-mode %LOAD_MODE% ^
  --lazy-mode %LAZY_MODE% ^
  -t 8 ^
  -fa on ^
  --jinja ^
  --no-reasoning-preserve ^
  --kv-unified ^
  --kv-unified-per-slot %PER_SLOT_CTX% ^
  -c %CTX_SIZE% ^
  -np %PARALLEL_SLOTS% ^
  --cont-batching ^
  -sps 0.1 ^
  -b %BATCH_SIZE% ^
  -ub %UBATCH_SIZE% ^
  -ctk %KV_TYPE% ^
  -ctv %KV_TYPE% ^
  --metrics ^
  %EXTRA_ARGS%
