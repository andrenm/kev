@echo off
REM ============================================================
REM  Sobe o endpoint MCP do Kev (8009) + o d1_serve (8008) com
REM  LiquidAI/d1-2B — o d1 e um substituto drop-in do kev.serve:
REM  mesma porta (:8008) e anuncia os mesmos nomes (kev-latest,
REM  jev-latest), entao o MCP :8009 usa os defaults, sem
REM  repontamento. Para voltar ao Kev: kev-mcp.bat (4B) ou
REM  kev-mcp-9b.bat (9B) — eles derrubam este serve e sobem o seu.
REM
REM  Cada processo abre numa janela propria (feche para parar).
REM  d1_serve vive em ..\d1\ com .venv proprio (transformers +
REM  trust_remote_code); kev-mcp nao e afetado.
REM ============================================================
setlocal
cd /d "%~dp0"
set "D1_MODEL=LiquidAI/d1-2B"
set "D1_DIR=%~dp0..\d1"

REM --- 0) limpeza: d1_serve orfao na :8010 ----------------------
REM A :8010 foi o porto experimental do d1; o desenho atual e :8008.
REM Um d1_serve antigo no ar so gasta VRAM — encerra se for nosso.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /c:":8010 " ^| findstr LISTENING') do powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter 'ProcessId=%%P'; if ($p -and $p.CommandLine -match 'd1_serve') { Stop-Process -Id %%P -Force }" >nul 2>&1

REM --- 1) d1_serve :8008 (d1-2B, GPU) --------------------------
REM Sem KEV_FUSED/KEV_CUDA_GRAPHS: essas flags sao do kev.serve;
REM o d1_serve tem patch proprio de atencao (SDPA fallback) para
REM o torch Windows sem flash attention.
netstat -ano | findstr /c:":8008 " | findstr LISTENING >nul 2>&1
if errorlevel 1 goto :check_loading

REM Porta ocupada: confere qual run esta servindo antes de mexer.
set "MODELS_JSON="
for /f "delims=" %%R in ('curl -s -m 5 http://127.0.0.1:8008/v1/models 2^>nul') do set "MODELS_JSON=%%R"
if not defined MODELS_JSON (
    echo [1/2] :8008 ocupada, mas /v1/models nao respondeu ^(modelo ainda carregando?^).
    echo        Aguarde ou feche a janela do serve e rode este bat de novo.
    goto :mcp
)
echo %MODELS_JSON% | findstr /c:"d1-2b" >nul 2>&1
if not errorlevel 1 (
    echo [1/2] d1_serve ja esta no ar com %D1_MODEL% em :8008 - pulando
    goto :mcp
)
echo [1/2] :8008 ocupada por outro run - encerrando para trocar para %D1_MODEL%
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /c:":8008 " ^| findstr LISTENING') do taskkill /PID %%P /F >nul 2>&1
"%SystemRoot%\System32\timeout.exe" /t 3 /nobreak >nul
goto :start_serve

REM Porta livre mas processo de serve vivo = modelo ainda carregando (a porta
REM so abre no fim do load). O netstat acima nao enxerga essa janela e um
REM segundo start duplicaria a carga na GPU — checa o processo.
:check_loading
powershell -NoProfile -Command "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match 'kev\.serve|d1_serve' }) { exit 1 } else { exit 0 }" >nul 2>&1
if not errorlevel 1 goto :start_serve
echo [1/2] um serve ja esta rodando ^(porta ainda nao abriu - modelo carregando?^) - pulando start
echo        Se estiver travado, mate o processo e rode este bat de novo.
goto :mcp

:start_serve
echo [1/2] d1_serve -^> http://127.0.0.1:8008 ^(model=%D1_MODEL%^)
start "D1 :8008" cmd /k "cd /d "%D1_DIR%" && .venv\Scripts\python.exe d1_serve.py --model %D1_MODEL% --port 8008"

:mcp
REM --- 2) kev.mcp_server :8009 --------------------------------
REM Invariante: o MCP fala SEMPRE com :8008 (defaults). Se a :8009
REM estiver no ar com outro upstream, mata e sobe com os defaults.
set "HEALTH="
for /f "delims=" %%R in ('curl -s -m 5 http://127.0.0.1:8009/healthz 2^>nul') do set "HEALTH=%%R"
if defined HEALTH (
    echo %HEALTH% | findstr /c:"kev_base_url" | findstr /c:"127.0.0.1:8008" >nul 2>&1
    if not errorlevel 1 (
        echo [2/2] kev.mcp_server :8009 ja esta no ar com upstream :8008 - pulando
        goto :fim
    )
    echo [2/2] :8009 no ar mas apontando para outro upstream - reiniciando para :8008
    for /f "tokens=5" %%P in ('netstat -ano ^| findstr /c:":8009 " ^| findstr LISTENING') do taskkill /PID %%P /F >nul 2>&1
    "%SystemRoot%\System32\timeout.exe" /t 2 /nobreak >nul
    goto :start_mcp
)
netstat -ano | findstr /c:":8009 " | findstr LISTENING >nul 2>&1
if not errorlevel 1 (
    echo [2/2] :8009 ocupada, mas /healthz nao respondeu - pulando start
    goto :fim
)
:start_mcp
echo [2/2] kev.mcp_server -^> http://127.0.0.1:8009/mcp ^(upstream :8008, model kev-latest^)
start "KEV-MCP :8009" cmd /k "cd /d "%~dp0" && set KEV_BASE_URL=http://127.0.0.1:8008&& set KEV_MODEL=kev-latest&& set KEV_AUTOSTART_D1=1&& "%~dp0.venv\Scripts\python.exe" -m kev.mcp_server --port 8009"

:fim
echo.
echo Health checks:
echo   curl http://127.0.0.1:8008/healthz
echo   curl http://127.0.0.1:8008/v1/models
echo   curl http://127.0.0.1:8009/healthz
echo.
echo :8008 agora serve d1-2B; :8009/mcp responde com ele sem config extra.
echo Para voltar ao Kev: feche "D1 :8008" e corra kev-mcp.bat ou kev-mcp-9b.bat.
pause
