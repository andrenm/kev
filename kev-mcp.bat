@echo off
REM ============================================================
REM  Sobe o endpoint MCP do Kev (8009) + o kev.serve (8008) do
REM  qual ele depende. Cada processo abre numa janela propria
REM  (feche para parar). O MCP e um cliente fino sobre o serve:
REM  quem detem a GPU e o processo da 8008.
REM
REM  Para trocar de modelo: kev-mcp-9b.bat (Kev-9B) ou
REM  kev-mcp-d1.bat (d1-2B via d1_serve). Os tres bats mantem o
REM  mesmo invariante: UM serve na :8008 e UM MCP na :8009
REM  sempre apontando para :8008 com os defaults.
REM ============================================================
setlocal
cd /d "%~dp0"
set "KEV_RUN=jaredpalmer/kev-4b"

REM --- 0) limpeza: d1_serve orfao na :8010 ----------------------
REM A :8010 foi o porto experimental do d1; o desenho atual e :8008.
REM Um d1_serve antigo no ar so gasta VRAM — encerra se for nosso.
for /f "tokens=5" %%P in ('netstat -ano ^| findstr /c:":8010 " ^| findstr LISTENING') do powershell -NoProfile -Command "$p = Get-CimInstance Win32_Process -Filter 'ProcessId=%%P'; if ($p -and $p.CommandLine -match 'd1_serve') { Stop-Process -Id %%P -Force }" >nul 2>&1

REM --- 1) kev.serve :8008 (Kev-4B, GPU) -----------------------
REM KEV_FUSED=0: kernels fused foram ~300x mais lentos no Windows.
REM KEV_CUDA_GRAPHS=0: captura de CUDA graph crashava o processo
REM no Windows (Triton pointer error em ('states', 1, 448)); eager
REM e mais lento mas estavel.
REM Os sets ficam aqui fora: o processo filho do start herda o
REM ambiente. (Dentro do cmd /k, "set X=0 &&" gravava "0 " com
REM espaco no fim e os flags nunca eram reconhecidos.)
REM Par do kev-mcp-9b.bat e kev-mcp-d1.bat: se a 8008 esta ocupada
REM por outro run, este bat derruba e sobe o dele.
set KEV_FUSED=0
set KEV_CUDA_GRAPHS=0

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
echo %MODELS_JSON% | findstr /c:"kev-4b" >nul 2>&1
if not errorlevel 1 (
    echo [1/2] kev.serve ja esta no ar com %KEV_RUN% em :8008 - pulando
    goto :mcp
)
echo [1/2] :8008 ocupada por outro run - encerrando para trocar para %KEV_RUN%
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
echo [1/2] kev.serve -^> http://127.0.0.1:8008 ^(run=%KEV_RUN%^)
start "KEV :8008" cmd /k "cd /d "%~dp0" && .venv\Scripts\python.exe -m kev.serve --run %KEV_RUN% --port 8008"

:mcp
REM --- 2) kev.mcp_server :8009 --------------------------------
REM Invariante: o MCP fala SEMPRE com :8008 (defaults). Se a :8009
REM estiver no ar com outro upstream (ex.: repontada para um
REM d1_serve :8010 por um bat antigo), mata e sobe com os defaults —
REM sem isso ela responde pelo modelo errado em silencio.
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
start "KEV-MCP :8009" cmd /k "cd /d "%~dp0" && set KEV_BASE_URL=http://127.0.0.1:8008&& set KEV_MODEL=kev-latest&& "%~dp0.venv\Scripts\python.exe" -m kev.mcp_server --port 8009"

:fim
echo.
echo Health check:
echo   curl http://127.0.0.1:8009/healthz
echo   curl http://127.0.0.1:8008/v1/models
pause
