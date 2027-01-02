"""MCP server exposing kev.serve's decision endpoint to local LLM clients (Cascade, Cursor, Claude, scripts) as a
verifier: text context and claims go in, calibrated probabilities come out.

Run it once as a shared endpoint that any MCP client on the machine can connect to:
    uv run --extra serve --extra mcp python -m kev.mcp_server --port 8009     # serves http://127.0.0.1:8009/mcp
stdio (one client spawns the process itself): python -m kev.mcp_server --transport stdio

The MCP process owns no GPU: it is a thin HTTP client over a running kev.serve (KEV_BASE_URL, default
http://127.0.0.1:8008, kev.serve's own default), which keeps the batching and the state-prefix cache. KEV_API_KEY is sent as the Bearer key
kev.serve expects (KEV_API_KEY there); KEV_MCP_TOKEN, when set, makes the MCP endpoint itself require Bearer auth
(use it with --host 0.0.0.0). KEV_TIMEOUT_S caps each upstream call. Docs: docs/mcp.md.
"""
import argparse, asyncio, hmac, json, os, subprocess, urllib.parse
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse

BASE_URL = os.environ.get("KEV_BASE_URL", "http://127.0.0.1:8008").rstrip("/")
MODEL = os.environ.get("KEV_MODEL", "kev-latest")
API_KEY = os.environ.get("KEV_API_KEY")              # Bearer key for kev.serve (its own KEV_API_KEY); unset = open
MCP_TOKEN = os.environ.get("KEV_MCP_TOKEN")          # when set, the MCP endpoint itself requires Bearer auth
TIMEOUT = float(os.environ.get("KEV_TIMEOUT_S", "120"))
# ModelDeck-managed autostart: when the loopback upstream is completely absent, ask the local
# ModelDeck control plane to mount this profile id. ModelDeck owns the spawn, mutexes, cooldowns
# and visibility; the MCP never materializes an arbitrary command from this setting.
MODELDECK_AUTOSTART_PROFILE = os.environ.get("KEV_MODELDECK_AUTOSTART_PROFILE", "").strip()
MODELDECK_CONTROL_FILE = os.environ.get("KEV_MODELDECK_CONTROL_FILE")
MAX_QUESTIONS = 64                                 # one request should stay inside a single kev.serve batch (MAX_BATCH)
# Enforcement switch for harnesses that hard-require Kev validation (e.g. Devin lifecycle hooks). The file is the
# single source of truth — read live on every GET /verifier, so toggling needs no restart and survives them.
SWITCH_FILE = os.environ.get("KEV_VERIFIER_FILE",
                             os.path.join(os.path.expanduser("~"), ".kev", "verifier_enabled"))

mcp = MCPServer(
    "kev",
    instructions=("Local Kev decision model: prefill-only, answers typed questions about a text state with "
                  "calibrated probabilities (no text generation). Use it as a verifier: pass the relevant context "
                  "(code, diff, evidence) and check claims with kev_verify, pick between hypotheses with "
                  "kev_choose, rate with kev_score, or send raw System One questions with kev_ask. Treat the "
                  "probabilities as advisory evidence, not ground truth; use confidence to route."),
)

# Every kev tool is a pure read: they only forward text to the local decision model and return probabilities.
READ_ONLY = ToolAnnotations(read_only_hint=True)

_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    """One shared async client; created lazily so importing the module (tests, stdio spawn) opens no connection."""
    global _client
    if _client is None:
        headers = {"authorization": f"Bearer {API_KEY}"} if API_KEY else {}
        _client = httpx.AsyncClient(base_url=BASE_URL, timeout=TIMEOUT, headers=headers)
    return _client


async def _call(method: str, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
    """One upstream request -> {"ok", "data"} or {"ok": False, "error"} with an actionable message."""
    try:
        kwargs = {"json": body}
        if timeout is not None:
            kwargs["timeout"] = timeout
        r = await client().request(method, path, **kwargs)
    except httpx.HTTPError as e:
        return {"ok": False, "error": f"kev server not reachable at {BASE_URL} ({e.__class__.__name__}); start it with "
                                      "`uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8008`"}
    if r.status_code != 200:
        detail = r.json().get("detail", r.text[:300]) if r.headers.get("content-type", "").startswith("application/json") else r.text[:300]
        return {"ok": False, "error": f"kev server returned {r.status_code}: {detail}"}
    return {"ok": True, "data": r.json()}


def _loopback_upstream_matches_proxy() -> bool:
    """Autostart is only safe when the upstream is loopback on the canonical verifier port."""
    try:
        parsed = urllib.parse.urlparse(BASE_URL)
        host = (parsed.hostname or "").lower()
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return False
    expected = int(os.environ.get("KEV_PROXY_PORT", "8008"))
    return host in ("127.0.0.1", "localhost", "::1") and port == expected


def _serve_cmdline_implies_loading(cmdline: str) -> bool:
    """Avoid duplicating GPU load when a direct serve is already loading with
    its port still closed. The proxy's internal backend on :8011 does not count."""
    c = cmdline.lower()
    if "kev_ondemand" in c or "kev.serve" in c:
        return True
    if "d1_serve" not in c:
        return False
    expected = os.environ.get("KEV_PROXY_PORT", "8008")
    if "--port=" in c:
        port = c.split("--port=", 1)[1].split()[0]
        return port == expected
    tokens = c.split()
    if "--port" in tokens:
        try:
            return tokens[tokens.index("--port") + 1] == expected
        except IndexError:
            return True
    return True  # d1_serve without --port uses the canonical default


def _scan_serve_command_lines() -> list[str] | None:
    """Local python command lines without new dependencies. None = inconclusive scan."""
    if os.name == "nt":
        command = (
            "Get-CimInstance Win32_Process -Filter \"Name LIKE 'python%'\" | "
            "Where-Object { $_.CommandLine } | Select-Object -ExpandProperty CommandLine"
        )
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", command],
                               capture_output=True, text=True, timeout=4)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout.splitlines() if r.returncode == 0 else None
    proc = Path("/proc")
    if proc.exists():
        lines = []
        for cmdline in proc.glob("[0-9]*/cmdline"):
            try:
                raw = cmdline.read_bytes().replace(b"\0", b" ").decode(errors="replace")
            except OSError:
                continue
            if "python" in raw.lower():
                lines.append(raw)
        return lines
    return []


def _serve_processes_starting() -> bool:
    lines = _scan_serve_command_lines()
    if lines is None:
        return True  # inconclusive scan: do not risk a second GPU load
    return any(_serve_cmdline_implies_loading(line) for line in lines)


def _ondemand_backend(data: Any) -> str | None:
    if isinstance(data, dict) and isinstance(data.get("ondemand"), dict):
        backend = data["ondemand"].get("backend")
        return backend if isinstance(backend, str) else None
    return None


def _mount_pending(backend: str, autostarted: bool, profile: str | None = None,
                   subject: str | None = None) -> dict:
    if profile is not None and subject is None:
        subject = f"ModelDeck is mounting {profile}"
    if subject is None:
        subject = "a verifier backend is starting"
    error = (f"kev verifier is not mounted yet; {subject}. "
             "This verification was not run; retry in about 10 seconds.")
    model = profile or "kev-latest"
    result = {
        "ok": False,
        "error": error,
        "mount_pending": True,
        "backend": backend,
        "model": model,
        "retry_after_s": 10,
        "autostarted": autostarted,
    }
    if profile is not None:
        result["profile"] = profile
    return result


def _default_modeldeck_control_file() -> Path:
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA")
        base = Path(root) if root else Path.home() / "AppData" / "Local"
        return base / "ModelDeck" / "router-control.json"
    return Path.home() / ".local" / "share" / "ModelDeck" / "router-control.json"


def _load_modeldeck_control() -> dict:
    path = Path(MODELDECK_CONTROL_FILE) if MODELDECK_CONTROL_FILE else _default_modeldeck_control_file()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ValueError(f"control file not found at {path}; start ModelDeck first") from e
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"control file at {path} is unreadable or invalid") from e
    if not isinstance(data, dict):
        raise ValueError(f"control file at {path} is not a JSON object")
    port, token = data.get("port"), data.get("token")
    if not isinstance(port, int) or not 1 <= port <= 65535 or not isinstance(token, str) or not token:
        raise ValueError(f"control file at {path} lacks a valid port/token")
    return {"port": port, "token": token}


async def _post_control_json(url: str, body: dict, token: str):
    async with httpx.AsyncClient(timeout=5) as control_client:
        return await control_client.post(url, json=body, headers={"x-modeldeck-router-token": token})


def _response_payload(response) -> dict:
    try:
        payload = response.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


async def _request_modeldeck_mount(profile: str) -> dict:
    try:
        control = await asyncio.to_thread(_load_modeldeck_control)
    except ValueError as e:
        return {"ok": False, "error": f"kev server is not reachable and ModelDeck autostart is unavailable: {e}"}

    url = f"http://127.0.0.1:{control['port']}/router/v1/mount"
    try:
        response = await _post_control_json(url, {"profileId": profile}, control["token"])
    except httpx.HTTPError as e:
        return {"ok": False, "error": ("kev server is not reachable and the ModelDeck control plane did not respond "
                                      f"({e.__class__.__name__}); start ModelDeck or disable MCP autostart")}

    payload = _response_payload(response)
    reason = payload.get("reason") or payload.get("error") or getattr(response, "text", "")[:200]
    if response.status_code != 200:
        detail = f": {reason}" if reason else ""
        return {"ok": False, "error": f"ModelDeck rejected the autostart mount of {profile}{detail}"}

    decision = payload.get("decision")
    if decision in ("loading", "ready", "cooldown"):
        return {"ok": True, "decision": decision, "state": payload.get("state"), "reason": reason}
    detail = f" ({decision}: {reason})" if reason else (f" ({decision})" if decision else "")
    return {"ok": False, "error": f"ModelDeck could not mount {profile}{detail}"}


def _is_decision_model_entry(entry) -> bool:
    """llama.cpp decision servers (serve-child GGUF backends) answer /v1/models in
    OpenAI list shape; the decision capability shows up as the "decisions" output
    modality under each entry's architecture."""
    if not isinstance(entry, dict):
        return False
    arch = entry.get("architecture")
    if not isinstance(arch, dict):
        return False
    modalities = arch.get("output_modalities")
    return isinstance(modalities, list) and any(
        isinstance(m, str) and m.lower() == "decisions" for m in modalities
    )


def _looks_like_kev_models(data) -> bool:
    if not isinstance(data, dict):
        return False
    if isinstance(data.get("ondemand"), dict):
        return True
    models = data.get("models")
    if isinstance(models, list) and any(
        isinstance(model, dict) and ("run" in model or "base" in model)
        for model in models
    ):
        return True
    for key in ("models", "data"):
        entries = data.get(key)
        if isinstance(entries, list) and any(_is_decision_model_entry(e) for e in entries):
            return True
    return False


async def _wake_cold_backend():
    # Deliberately short timeout: old proxies without /ondemand/wake block in
    # the cold start, but the request still reaches them — the MCP cannot hang with them.
    await _call("POST", "/ondemand/wake", {}, timeout=3)


async def _autostart_pending() -> dict | None:
    """None = proceed with normal inference; dict = immediate pending response."""
    modeldeck_profile = MODELDECK_AUTOSTART_PROFILE
    if not modeldeck_profile or not _loopback_upstream_matches_proxy():
        return None
    probe = await _call("GET", "/v1/models", timeout=2)
    if probe["ok"]:
        if not _looks_like_kev_models(probe["data"]):
            return {"ok": False, "error": ("the loopback upstream responded but does not look like a kev verifier; "
                                          "refusing to mount over it")}
        backend = _ondemand_backend(probe["data"])
        if backend not in ("cold", "starting", "failed"):
            return None
        if backend in ("cold", "failed"):
            await _wake_cold_backend()
            backend = "starting"
        return _mount_pending(backend, autostarted=False, subject="a verifier backend is starting")
    if "not reachable" not in probe.get("error", ""):
        return None
    if await asyncio.to_thread(_serve_processes_starting):
        return _mount_pending("starting", autostarted=False, subject="a verifier process is starting")
    mount = await _request_modeldeck_mount(modeldeck_profile)
    if not mount["ok"]:
        return mount
    pending = _mount_pending("starting", autostarted=True, profile=modeldeck_profile)
    pending["modeldeck_decision"] = mount.get("decision")
    if mount.get("reason"):
        pending["modeldeck_reason"] = mount["reason"]
    return pending


async def _systemone(state: Any, questions: dict[str, Any]) -> dict:
    pending = await _autostart_pending()
    if pending is not None:
        return pending
    return await _call("POST", "/v1/systemone", {"state": state, "model": MODEL, "questions": questions})


DEFAULT_VERIFY_CRITERIA = {"true": "The evidence in the context directly supports the statement",
                           "false": "The context lacks evidence for the statement or contradicts it"}


@mcp.tool(annotations=READ_ONLY)
async def kev_verify(context: Any, claims: list[str], threshold: float = 0.5,
                     criteria: dict[str, Any] | None = None) -> dict:
    """Verify statements against a context (file contents, diff, plan, evidence) with the local Kev model: each claim
    becomes one yes/no question, all answered in a single shared-context pass. Returns p(true) per claim and a
    pass/fail verdict at `threshold`. Prefer batching several claims in one call — the context is encoded once.
    Every question carries true/false criteria sharpening the verdict boundary (default: direct supporting evidence
    vs missing/contradicting evidence — a claim the context does not support scores LOW, so always supply the
    evidence); pass `criteria` {"true": ..., "false": ...} to specialize for the claim type. Write claims and
    context in English when possible: the model is English-trained and other languages degrade calibration.
    Returns {"ok": false, "error": ...} when the kev server is down or claims is empty/over 64."""
    if not claims: return {"ok": False, "error": "claims must be a non-empty list of statements"}
    if len(claims) > MAX_QUESTIONS: return {"ok": False, "error": f"at most {MAX_QUESTIONS} claims per call"}
    if not 0.0 <= threshold <= 1.0: return {"ok": False, "error": "threshold must be between 0 and 1"}
    crit = criteria if criteria is not None else DEFAULT_VERIFY_CRITERIA
    questions = {f"c{i}": {"type": "noul",
                           "instructions": f"Given the context, is the following statement true?\n\nStatement: {claim}",
                           "criteria": crit}
                 for i, claim in enumerate(claims)}
    r = await _systemone(context, questions)
    if not r["ok"]: return r
    answers = r["data"]["answers"]
    results = [{"claim": claim, "p_true": answers[f"c{i}"]["noul"],
                "verdict": "true" if answers[f"c{i}"]["noul"] >= threshold else "false"}
               for i, claim in enumerate(claims)]
    return {"ok": True, "model": r["data"]["model"], "served_model": r["data"].get("served_model"),
            "threshold": threshold, "all_passed": all(x["verdict"] == "true" for x in results), "claims": results,
            "latency_ms": r["data"].get("latency_ms")}


@mcp.tool(annotations=READ_ONLY)
async def kev_choose(context: Any, instructions: Any, options: dict[str, Any]) -> dict:
    """Pick one option from `options` (name -> description, or name -> null) that best fits `context` under
    `instructions`, e.g. 'which hypothesis explains this evidence?'. Returns the argmax choice, a confidence in
    [0,1] (0 = guessing, 1 = certain) and the full probability distribution. At most 255 options."""
    if not options: return {"ok": False, "error": "options must be a non-empty name -> description mapping"}
    r = await _systemone(context, {"q": {"type": "choice", "instructions": instructions, "criteria": options}})
    if not r["ok"]: return r
    a = r["data"]["answers"]["q"]
    return {"ok": True, "model": r["data"]["model"], "served_model": r["data"].get("served_model"),
            "choice": a["choice"], "confidence": a["confidence"],
            "probabilities": a["probabilities"], "latency_ms": r["data"].get("latency_ms")}


@mcp.tool(annotations=READ_ONLY)
async def kev_score(context: Any, instructions: Any, levels: list[Any]) -> dict:
    """Rate `context` on an ordered scale of `levels` (e.g. ['wrong', 'partly right', 'correct']) under
    `instructions`. Returns the expected level index as `score`, a confidence in [0,1], the level legend and the
    probability per level. 1..255 levels."""
    if not levels: return {"ok": False, "error": "levels must be a non-empty ordered list of level descriptions"}
    r = await _systemone(context, {"q": {"type": "score", "instructions": instructions, "criteria": levels}})
    if not r["ok"]: return r
    a = r["data"]["answers"]["q"]
    return {"ok": True, "model": r["data"]["model"], "served_model": r["data"].get("served_model"),
            "score": a["score"], "confidence": a["confidence"],
            "probabilities": a["probabilities"], "legend": a["legend"], "latency_ms": r["data"].get("latency_ms")}


@mcp.tool(annotations=READ_ONLY)
async def kev_ask(state: Any, questions: dict[str, Any]) -> dict:
    """Raw passthrough to POST /v1/systemone: `questions` maps question ids to typed questions —
    {"type": "noul"|"choice"|"score", "instructions": ..., "criteria": ...} (criteria: null/desc map for noul and
    choice, ordered level list for score). Returns the server's full typed `answers` plus usage and latency."""
    if not questions: return {"ok": False, "error": "questions must be a non-empty mapping of id -> typed question"}
    if len(questions) > MAX_QUESTIONS: return {"ok": False, "error": f"at most {MAX_QUESTIONS} questions per call"}
    r = await _systemone(state, questions)
    if not r["ok"]: return r
    return {"ok": True, **r["data"]}


@mcp.tool(annotations=READ_ONLY)
async def kev_status() -> dict:
    """Report which Kev checkpoint the local server is running (run, base model, device, backend, temperature) plus
    prefix-cache and batching stats. Use it as a health check before relying on the verifier."""
    r = await _call("GET", "/v1/models")
    if not r["ok"]: return r
    return {"ok": True, "kev_base_url": BASE_URL, **r["data"]}


def verifier_enabled() -> bool:
    """True unless SWITCH_FILE exists and reads '0'/'off'/'false'/'disabled'. Missing file = enabled."""
    try:
        with open(SWITCH_FILE, encoding="utf-8") as f:
            return f.read().strip().lower() not in ("0", "off", "false", "disabled")
    except OSError:
        return True


@mcp.custom_route("/healthz", methods=["GET"], include_in_schema=False)
async def healthz(request: Request):
    """Liveness for monitoring and autostart scripts; reports the configured upstream, not its reachability."""
    return JSONResponse({"ok": True, "kev_base_url": BASE_URL,
                         "modeldeck_autostart_profile": MODELDECK_AUTOSTART_PROFILE or None})


@mcp.custom_route("/verifier", methods=["GET"], include_in_schema=False)
async def verifier_state(request: Request):
    """The enforcement switch, open like /healthz (it only reveals a boolean): harnesses GET this to decide
    whether Kev validation is currently required; when False they should suspend enforcement, not block."""
    return JSONResponse({"ok": True, "enabled": verifier_enabled(), "switch_file": SWITCH_FILE})


@mcp.custom_route("/verifier", methods=["POST"], include_in_schema=False)
async def verifier_set(request: Request):
    """Toggle the switch: POST {"enabled": bool} persists to SWITCH_FILE ('1'/'0'); the file is also editable
    by hand — GET reflects either path. Under KEV_MCP_TOKEN this route requires Bearer auth (GET does not)."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"detail": 'expected JSON body {"enabled": bool}'}, 400)
    enabled = bool(body.get("enabled", True))
    directory = os.path.dirname(SWITCH_FILE)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(SWITCH_FILE, "w", encoding="utf-8") as f:
        f.write("1" if enabled else "0")
    return JSONResponse({"ok": True, "enabled": enabled, "switch_file": SWITCH_FILE})


class BearerAuth:
    """ASGI middleware: when KEV_MCP_TOKEN is set, require `Authorization: Bearer <token>` on every request except
    /healthz and GET /verifier (kept open for probes; POST /verifier writes state and stays authenticated).
    Loopback deployments normally leave it unset."""
    def __init__(self, app, token: str):
        self.app, self.expected = app, f"Bearer {token}"

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] != "/healthz" \
                and not (scope["path"] == "/verifier" and scope.get("method") == "GET"):
            auth = next((v.decode("latin-1") for k, v in scope["headers"] if k.lower() == b"authorization"), "")
            if not hmac.compare_digest(auth, self.expected):
                resp = JSONResponse({"detail": "missing or invalid bearer token"}, 401, {"www-authenticate": "Bearer"})
                return await resp(scope, receive, send)
        return await self.app(scope, receive, send)


def main():
    ap = argparse.ArgumentParser(prog="kev.mcp_server")
    ap.add_argument("--transport", choices=["streamable-http", "http", "sse", "stdio"], default="streamable-http",
                    help="streamable-http (a.k.a. http, the default) shares one endpoint across every local client; stdio is spawned per client")
    ap.add_argument("--host", default="127.0.0.1", help="interface to bind; 0.0.0.0 exposes the endpoint on the LAN (set KEV_MCP_TOKEN then)")
    ap.add_argument("--port", type=int, default=8009)
    ap.add_argument("--stateless-http", action="store_true",
                    help="stateless Streamable HTTP (MCP spec 2026-07-28): no sessions, server/discover and "
                         "per-request _meta protocol version; leave off while clients speak 2025-11-25")
    a = ap.parse_args()
    if a.transport == "stdio":
        mcp.run("stdio")
        return
    app = mcp.streamable_http_app(host=a.host, stateless_http=a.stateless_http) if a.transport in ("streamable-http", "http") else mcp.sse_app(host=a.host)
    if MCP_TOKEN: app = BearerAuth(app, MCP_TOKEN)
    path = "/mcp" if a.transport in ("streamable-http", "http") else "/sse"
    print(f"serving kev MCP ({a.transport}{', stateless' if a.stateless_http else ''}) at http://{a.host}:{a.port}{path} -> kev.serve at {BASE_URL} ({MODEL})"
          + (" [bearer auth on]" if MCP_TOKEN else ""))
    import uvicorn
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
