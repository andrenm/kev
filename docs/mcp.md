# Kev over MCP

`kev.mcp_server` exposes a running Kev server to MCP-capable LLM clients — Cascade/Windsurf, Cursor, Claude
Desktop, VS Code Copilot, scripts — as a **verifier**. The client passes a context (code, a diff, a plan, evidence)
and asks yes/no, multiple-choice or rating questions; Kev answers with calibrated probabilities. No text
generation: it is a cheap second opinion, not a chat model.

The MCP process owns no GPU. It is a thin HTTP client over `kev.serve`, which keeps the model, the batching and
the state-prefix cache:

```
any MCP client  ->  http://127.0.0.1:8009/mcp  ->  kev.mcp_server  ->  http://127.0.0.1:8008/v1/systemone  ->  Kev-4B
```

## Install And Run

```bash
uv sync --extra serve --extra mcp

# 1. the model server (one process, owns the GPU)
uv run --extra serve python -m kev.serve --run jaredpalmer/kev-4b --port 8008

# 2. the MCP endpoint (a second process, CPU only)
uv run --extra serve --extra mcp python -m kev.mcp_server --port 8009
```

`GET http://127.0.0.1:8009/healthz` answers `{"ok": true}` once the endpoint is up. The MCP endpoint defaults to
upstream `http://127.0.0.1:8008` — the same default as `kev.serve` — override with `KEV_BASE_URL` (e.g. a Modal
endpoint or another port).

`GET /verifier` exposes the **enforcement switch**: `{"ok": true, "enabled": bool}` for harnesses that hard-require
Kev validation (e.g. Devin lifecycle hooks) — when `enabled` is false they should suspend enforcement rather than
block. `POST /verifier` with `{"enabled": bool}` persists the switch to `KEV_VERIFIER_FILE` (default
`~/.kev/verifier_enabled`), which is also editable by hand: write `0`/`off`/`false`/`disabled` to disable, anything
else (or deleting the file) to enable. GET is open like `/healthz`; POST stays behind `KEV_MCP_TOKEN` when set.

`python -m kev.mcp_server --transport stdio` runs the same tools over stdio for clients that must spawn the server
themselves; `--transport sse` serves the legacy SSE transport. `--host 0.0.0.0` exposes the endpoint on the LAN —
set `KEV_MCP_TOKEN` then, which requires `Authorization: Bearer <token>` on every request except `/healthz`.
`--stateless-http` switches the streamable-HTTP transport to the MCP 2026-07-28 stateless spec (no sessions,
`server/discover`, per-request `_meta` protocol version) while still answering legacy `initialize` clients —
leave it off until a client actually speaks the new spec.

Environment: `KEV_BASE_URL` (upstream, default `http://127.0.0.1:8008`), `KEV_API_KEY` (Bearer for `kev.serve`,
matching its own `KEV_API_KEY`), `KEV_MODEL` (default `kev-latest`), `KEV_TIMEOUT_S` (default 120),
`KEV_MCP_TOKEN` (auth on the MCP endpoint itself), `KEV_VERIFIER_FILE` (enforcement-switch file, default
`~/.kev/verifier_enabled`), `KEV_MODELDECK_AUTOSTART_PROFILE` (opt-in ModelDeck profile id: when the loopback
upstream is completely absent, inference tools ask the local ModelDeck control plane to mount that profile instead of
spawning anything themselves), and `KEV_MODELDECK_CONTROL_FILE` (optional override for ModelDeck's
`router-control.json`; the default is `%LOCALAPPDATA%\ModelDeck\router-control.json` on Windows and
`~/.local/share/ModelDeck/router-control.json` elsewhere). The legacy `KEV_AUTOSTART_D1`/`KEV_AUTOSTART_D1_CMD`/
`KEV_AUTOSTART_D1_CWD` direct-spawn path was removed: those variables now have no effect, and the MCP never starts
or kills a verifier process itself.

With autostart enabled, verification calls fail fast with a structured `mount_pending` response while the verifier is
cold or loading instead of blocking for the whole model load or returning an opaque connection error. The response
says the verification was not run and suggests retrying in about 10 seconds; once the backend is hot the same tool
call executes normally. ModelDeck-mediated autostart sends only a known profile id to `/router/v1/mount` — never a
command line — so the spawned process remains owned, visible and rate-limited by ModelDeck. If the control plane is
unavailable or rejects the mount, the MCP returns that error explicitly rather than falling back to an unmanaged
spawn. Autostart only applies to a loopback upstream on the canonical verifier port, and it refuses to mount a second
copy when a `kev.serve`/`d1_serve`/`kev_ondemand` python process already appears to be starting. If a verifier is
already serving on the upstream, the MCP uses it rather than replacing it with the configured autostart target.

Note: `uv sync` prunes packages outside the lockfile, so it removes the manually-installed
`flash-linear-attention`/`triton-windows` that the fused Qwen3.5 kernels need on CUDA. After a sync, reinstall
them once: `uv pip install "flash-linear-attention==0.5.2" "triton-windows"`. The serving default still works
without them, just slower (unfused path).

`GET /healthz` reports the configured upstream plus `modeldeck_autostart_profile` (`null` when autostart is off), so
operations can verify which target a running MCP process actually materialized at startup.

## Register It In A Client

Point the client at `http://127.0.0.1:8009/mcp`:

- **Windsurf / Cascade** — `~/.codeium/windsurf/mcp_config.json` (Settings → Cascade → MCP servers → View raw
  config), under `mcpServers`:

  ```json
  "kev": { "serverUrl": "http://127.0.0.1:8009/mcp" }
  ```

- **Cursor** — `.cursor/mcp.json`: `{ "mcpServers": { "kev": { "url": "http://127.0.0.1:8009/mcp" } } }`.
- **VS Code Copilot** — `.vscode/mcp.json`:
  `{ "servers": { "kev": { "type": "http", "url": "http://127.0.0.1:8009/mcp" } } }`.
- **Claude Desktop and other stdio-only clients** — bridge with
  `npx mcp-remote http://127.0.0.1:8009/mcp` (set as the command in the client's stdio config), or register
  `python -m kev.mcp_server --transport stdio` with the venv's interpreter directly.

Restart or refresh MCP servers in the client after saving. One `kev.mcp_server` process serves all clients at
once.

## Tools

- **`kev_verify(context, claims, threshold=0.5)`** — one `noul` question per claim in a single shared-context
  pass. Returns `p_true` and a `true`/`false` verdict per claim plus `all_passed`. Batch claims in one call: the
  context is encoded once. `{"ok": false, "error": ...}` when the upstream is down or the input is invalid.
- **`kev_choose(context, instructions, options)`** — one `choice` question; `options` maps option names to
  optional descriptions. Returns `choice`, `confidence` and `probabilities`.
- **`kev_score(context, instructions, levels)`** — one `score` question over ordered `levels`. Returns `score`
  (expected level index), `confidence`, `probabilities`, `legend`.
- **`kev_ask(state, questions)`** — raw passthrough to `POST /v1/systemone` for mixed question sets.
- **`kev_status()`** — `GET /v1/models`: live checkpoint, device, backend, temperature, prefix-cache and batch
  stats. Doubles as a health check.

## Using Kev As A Verifier

The intended pattern for a coding agent:

1. Before claiming something is true — a fix works, a file contains X, an assumption holds — call `kev_verify`
   with the relevant snippet/diff as `context` and the statements as `claims`.
2. Read `p_true` against your `threshold`. Low probabilities mean the claim does not survive contact with the
   context; revisit it.
3. For "which of these explanations is right" questions, `kev_choose` returns the distribution over hypotheses —
   use `confidence` (0 = guessing) to decide whether the answer is worth trusting.

Kev's probabilities are calibrated but advisory: a 4B/9B verifier catches sloppy assertions, it is not ground
truth. `KEV_DATE_FACTS=1` on the serving side helps when claims depend on date arithmetic.

## Autostart On Windows

Keep both processes running across logins with two Task Scheduler entries (`schtasks`), e.g.:

```powershell
schtasks /create /tn "kev-serve" /sc onlogon /rl highest /tr "cmd /c cd /d C:\Users\André\source\repos\LLMs\JEV\kev && .venv\Scripts\python.exe -m kev.serve --run jaredpalmer/kev-4b --port 8008"
schtasks /create /tn "kev-mcp" /sc onlogon /tr "cmd /c cd /d C:\Users\André\source\repos\LLMs\JEV\kev && .venv\Scripts\python.exe -m kev.mcp_server --port 8009"
```

The first `kev.serve` start after a boot pays the model-load time; `/healthz` on the MCP side answers regardless
(tools report the upstream as unreachable until it finishes loading).
