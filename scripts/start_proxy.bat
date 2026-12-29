@echo off
setlocal
REM Start HorizonKV-GGUF OpenAI-compatible proxy
REM Expects your GGUF backend (llama-server.exe / RustingStrata) on http://127.0.0.1:8080

set "BACKEND_URL=http://127.0.0.1:8080"
set "PROXY_PORT=8090"
set "SESSIONS_DIR=%~dp0..\hkv_sessions"

if not exist "%SESSIONS_DIR%" mkdir "%SESSIONS_DIR%"

echo [HorizonKV-GGUF] Backend:   %BACKEND_URL%
echo [HorizonKV-GGUF] Proxy:     http://127.0.0.1:%PROXY_PORT%/v1
echo [HorizonKV-GGUF] Telemetry: http://127.0.0.1:%PROXY_PORT%/hkv/stats
python -m hkv_gguf.proxy --backend "%BACKEND_URL%" --port %PROXY_PORT% --sessions "%SESSIONS_DIR%"
pause
