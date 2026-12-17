@echo off
setlocal enabledelayedexpansion

REM ============================================================================
REM RTX 5090 32GB - Native Multi-Project OpenAI Streaming Qwen3.5-9B (Q8_0) Server
REM High-QPS / Low-Latency Comparison & Production Baseline (~11 GB VRAM total)
REM Runtime: C:\llama.cpp\llama-server.exe (CUDA 13.5 / Blackwell SM120)
REM Models:  C:\models\Qwen3.5-9B-GGUF (Q8_0 + mmproj-BF16, 100% GPU resident)
REM ============================================================================

set "MODE=%~1"
if "%MODE%"=="" set "MODE=mode_a"

if "%LLAMA_SERVER%"=="" set "LLAMA_SERVER=C:\llama.cpp\llama-server.exe"
if "%MODEL_DIR%"=="" set "MODEL_DIR=C:\models\Qwen3.5-9B-GGUF"
if "%MAIN_GGUF%"=="" set "MAIN_GGUF=%MODEL_DIR%\Qwen3.5-9B-Q8_0.gguf"
if "%MMPROJ_GGUF%"=="" set "MMPROJ_GGUF=%MODEL_DIR%\mmproj-BF16.gguf"

if "%HOST%"=="" set "HOST=127.0.0.1"
if "%PORT%"=="" set "PORT=30000"
if "%MODEL_ALIAS%"=="" set "MODEL_ALIAS=Qwen3.5-9B"
if "%REASONING_MODE%"=="" set "REASONING_MODE=auto"
if "%KV_TYPE%"=="" set "KV_TYPE=q8_0"

if /I "%MODE%"=="mode_b" (
    if "%PARALLEL_SLOTS%"=="" set "PARALLEL_SLOTS=8"
    if "%CTX_SIZE%"=="" set "CTX_SIZE=16384"
    if "%PER_SLOT_CTX%"=="" set "PER_SLOT_CTX=4096"
    if "%BATCH_SIZE%"=="" set "BATCH_SIZE=4096"
    if "%UBATCH_SIZE%"=="" set "UBATCH_SIZE=1024"
) else (
    if "%PARALLEL_SLOTS%"=="" set "PARALLEL_SLOTS=16"
    if "%CTX_SIZE%"=="" set "CTX_SIZE=32768"
    if "%PER_SLOT_CTX%"=="" set "PER_SLOT_CTX=4096"
    if "%BATCH_SIZE%"=="" set "BATCH_SIZE=4096"
    if "%UBATCH_SIZE%"=="" set "UBATCH_SIZE=1024"
)

set "EXTRA_ARGS="
if not "!API_KEY!"=="" set "EXTRA_ARGS=!EXTRA_ARGS! --api-key "!API_KEY!""
if /I "%REASONING_MODE%"=="off" (
    set "EXTRA_ARGS=%EXTRA_ARGS% --reasoning off --reasoning-budget 0"
) else (
    set "EXTRA_ARGS=%EXTRA_ARGS% --reasoning auto"
)
if not "%IMAGE_MAX_TOKENS%"=="" set "EXTRA_ARGS=%EXTRA_ARGS% --image-max-tokens %IMAGE_MAX_TOKENS%"

echo [Qwen3.5-9B-5090] Mode=%MODE% Endpoint=http://%HOST%:%PORT%/v1 Model=%MODEL_ALIAS%
echo [Qwen3.5-9B-5090] Slots=%PARALLEL_SLOTS% UnifiedCtx=%CTX_SIZE% PerSlotMax=%PER_SLOT_CTX% KV=%KV_TYPE% Reasoning=%REASONING_MODE%

"%LLAMA_SERVER%" ^
  -m "%MAIN_GGUF%" ^
  --mmproj "%MMPROJ_GGUF%" ^
  --alias "%MODEL_ALIAS%" ^
  --host "%HOST%" ^
  --port "%PORT%" ^
  -ngl 999 ^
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
