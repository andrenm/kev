@echo off
REM ============================================================
REM  Kev ON-DEMAND: proxy :8008 + MCP :8009
REM  O modelo d1-2B NAO fica na VRAM parado: o proxy sobe o
REM  backend GPU sob demanda e derruba apos 10min ocioso.
REM  Primeira chamada de uma rajada paga ~25-40s de cold start;
REM  as demais rodam em velocidade plena de GPU (~0,2s).
REM  Substitui kev-mcp-d1.bat quando VRAM importa mais que a
REM  latencia da primeira verificacao. Idempotente.
REM ============================================================
setlocal
cd /d "%~dp0"
set "D1_DIR=%~dp0..\d1"

REM --- limpeza: d1_serve standalone antigo na :8008 (ocupa a porta do proxy) ---
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /c:":8008 " ^| findstr LISTENING') do powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter 'ProcessId=%%P'; if ($p -and $p.CommandLine -match 'd1_serve' -and $p.CommandLine -notmatch 'ondemand') { Stop-Process -Id %%P -Force }" >nul 2>&1

REM --- proxy on-demand na :8008 ---
netstat -ano | findstr /c:":8008 " | findstr LISTENING >nul 2>&1
if errorlevel 1 (
    echo [1/2] kev-ondemand proxy -^> http://127.0.0.1:8008 ^(backend sobe sob demanda^)
    start "KevOnDemand-8008" /d "%D1_DIR%" cmd /c ""%D1_DIR%\.venv\Scripts\python.exe" "%D1_DIR%\kev_ondemand.py""
    "%SystemRoot%\System32\timeout.exe" /t 3 /nobreak >nul
) else (
    echo [1/2] :8008 ja ocupada - reutilizando ^(proxy ou serve existente^)
)

REM --- MCP shim :8009 (inalterado — fala com :8008 como sempre) ---
netstat -ano | findstr /c:":8009 " | findstr LISTENING >nul 2>&1
if errorlevel 1 (
    echo [2/2] kev.mcp_server -^> http://127.0.0.1:8009/mcp ^(upstream :8008^)
    start "KEV-MCP :8009" cmd /k "cd /d "%~dp0" && set KEV_BASE_URL=http://127.0.0.1:8008&& set KEV_MODEL=kev-latest&& "%~dp0.venv\Scripts\python.exe" -m kev.mcp_server --port 8009"
) else (
    echo [2/2] MCP :8009 ja no ar - reutilizando
)

echo.
echo Kev ON-DEMAND no ar. VRAM so e usada durante verificacoes.
echo Para parar: feche as janelas KevOnDemand-8008 e KevMCP-8009.
