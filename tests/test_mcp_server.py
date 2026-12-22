"""kev.mcp_server: the MCP tools must translate claims into System One questions and report probabilities.

Unit tests run without a kev.serve or a GPU (the HTTP layer is stubbed). The live round-trip test needs a running
kev.serve and is marked `server` like tests/test_api.py:
    KEV_BASE_URL=http://127.0.0.1:8009 uv run --extra serve --extra mcp pytest tests/test_mcp_server.py -m server
"""
import asyncio, json, os, socket, subprocess, sys, time

import httpx, pytest

pytest.importorskip("mcp")
from kev import mcp_server
from kev.mcp_server import BearerAuth

run = asyncio.run


def fake_systemone(answers, latency_ms=1.0):
    """A _systemone stub answering each c{i} with the given noul probabilities (or a full answers dict)."""
    async def f(state, questions):
        if isinstance(answers, dict):
            return {"ok": True, "data": {"model": "kev-latest", "answers": answers,
                                         "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": latency_ms}}
        return {"ok": True, "data": {"model": "kev-latest",
                                     "answers": {f"c{i}": {"type": "noul", "noul": p} for i, p in enumerate(answers)},
                                     "usage": {"input_tokens": 1, "output_tokens": 1}, "latency_ms": latency_ms}}
    return f


def test_verify_maps_claims_to_noul_questions(monkeypatch):
    seen = {}
    async def f(state, questions): seen.update(state=state, questions=questions); return await fake_systemone([0.9, 0.1])(state, questions)
    monkeypatch.setattr(mcp_server, "_systemone", f)
    r = run(mcp_server.kev_verify("the sky is blue", ["sky is blue", "sky is green"], threshold=0.5))
    assert r["ok"] and r["all_passed"] is False and r["threshold"] == 0.5
    assert [x["verdict"] for x in r["claims"]] == ["true", "false"]
    assert r["claims"][0]["p_true"] == 0.9 and r["claims"][1]["p_true"] == 0.1
    qs = seen["questions"]
    assert set(qs) == {"c0", "c1"} and all(q["type"] == "noul" for q in qs.values())
    assert "sky is blue" in qs["c0"]["instructions"] and "sky is green" in qs["c1"]["instructions"]
    assert seen["state"] == "the sky is blue"


def test_verify_questions_carry_default_criteria(monkeypatch):
    seen = {}
    async def f(state, questions): seen.update(questions=questions); return await fake_systemone([0.9])(state, questions)
    monkeypatch.setattr(mcp_server, "_systemone", f)
    r = run(mcp_server.kev_verify("ctx", ["claim one"]))
    assert r["ok"]
    crit = seen["questions"]["c0"]["criteria"]
    assert crit == mcp_server.DEFAULT_VERIFY_CRITERIA
    assert "true" in crit and "false" in crit and "evidence" in crit["false"].lower()


def test_verify_custom_criteria_override(monkeypatch):
    seen = {}
    async def f(state, questions): seen.update(questions=questions); return await fake_systemone([0.9])(state, questions)
    monkeypatch.setattr(mcp_server, "_systemone", f)
    custom = {"true": "the artifact fulfills the goal", "false": "the artifact is missing or off-topic"}
    r = run(mcp_server.kev_verify("ctx", ["claim one"], criteria=custom))
    assert r["ok"]
    assert seen["questions"]["c0"]["criteria"] == custom


def test_verify_threshold_boundary_and_all_passed(monkeypatch):
    monkeypatch.setattr(mcp_server, "_systemone", fake_systemone([0.7, 0.7]))
    r = run(mcp_server.kev_verify("ctx", ["a", "b"], threshold=0.7))
    assert r["all_passed"] and all(x["verdict"] == "true" for x in r["claims"])   # p == threshold passes
    r = run(mcp_server.kev_verify("ctx", ["a", "b"], threshold=0.71))
    assert not r["all_passed"] and all(x["verdict"] == "false" for x in r["claims"])


def test_verify_input_validation(monkeypatch):
    monkeypatch.setattr(mcp_server, "_systemone", fake_systemone([]))
    assert run(mcp_server.kev_verify("ctx", []))["ok"] is False
    assert run(mcp_server.kev_verify("ctx", ["x"] * 65))["ok"] is False
    assert run(mcp_server.kev_verify("ctx", ["x"], threshold=1.5))["ok"] is False


def test_upstream_error_propagates(monkeypatch):
    async def f(state, questions): return {"ok": False, "error": "kev server not reachable"}
    monkeypatch.setattr(mcp_server, "_systemone", f)
    for call in (mcp_server.kev_verify("c", ["x"]), mcp_server.kev_choose("c", "i", {"a": None}),
                 mcp_server.kev_score("c", "i", ["lo", "hi"]), mcp_server.kev_ask("c", {"q": {"type": "noul"}})):
        r = run(call)
        assert r["ok"] is False and "not reachable" in r["error"]


def test_choose_score_ask_shapes(monkeypatch):
    answers = {"q": {"type": "choice", "choice": "b", "confidence": 0.8, "probabilities": {"a": 0.2, "b": 0.8}}}
    monkeypatch.setattr(mcp_server, "_systemone", fake_systemone(answers))
    r = run(mcp_server.kev_choose("ctx", "which?", {"a": None, "b": None}))
    assert r["ok"] and r["choice"] == "b" and r["confidence"] == 0.8 and r["probabilities"] == {"a": 0.2, "b": 0.8}
    assert run(mcp_server.kev_choose("ctx", "which?", {}))["ok"] is False

    answers = {"q": {"type": "score", "score": 1.5, "confidence": 0.5, "legend": {"0": "lo", "1": "hi"}, "probabilities": {"0": 0.5, "1": 0.5}}}
    monkeypatch.setattr(mcp_server, "_systemone", fake_systemone(answers))
    r = run(mcp_server.kev_score("ctx", "how much?", ["lo", "hi"]))
    assert r["ok"] and r["score"] == 1.5 and r["legend"] == {"0": "lo", "1": "hi"}
    assert run(mcp_server.kev_score("ctx", "how much?", []))["ok"] is False

    answers = {"my_q": {"type": "noul", "noul": 0.3}}
    monkeypatch.setattr(mcp_server, "_systemone", fake_systemone(answers))
    r = run(mcp_server.kev_ask("ctx", {"my_q": {"type": "noul", "instructions": "i"}}))
    assert r["ok"] and r["answers"]["my_q"]["noul"] == 0.3 and "usage" in r
    assert run(mcp_server.kev_ask("ctx", {}))["ok"] is False


def test_systemone_cold_ondemand_returns_mount_pending_and_wakes(monkeypatch):
    calls = []
    async def fake_call(method, path, body=None, timeout=None):
        calls.append((method, path))
        if path == "/v1/models":
            return {"ok": True, "data": {"models": [], "ondemand": {"backend": "cold"}}}
        if path == "/ondemand/wake":
            return {"ok": True, "data": {"ondemand": {"backend": "starting"}}}
        return {"ok": True, "data": {"answers": {}}}
    monkeypatch.setattr(mcp_server, "AUTOSTART_D1", True)
    monkeypatch.setattr(mcp_server, "_call", fake_call)

    r = run(mcp_server._systemone("ctx", {"q": {"type": "noul"}}))

    assert r["ok"] is False and r["mount_pending"] is True and r["backend"] == "starting"
    assert "not mounted yet" in r["error"] and "retry in about 10 seconds" in r["error"]
    assert ("POST", "/ondemand/wake") in calls
    assert ("POST", "/v1/systemone") not in calls


def test_systemone_starting_ondemand_returns_pending_without_second_wake(monkeypatch):
    calls = []
    async def fake_call(method, path, body=None, timeout=None):
        calls.append((method, path))
        if path == "/v1/models":
            return {"ok": True, "data": {"ondemand": {"backend": "starting"}}}
        return {"ok": True, "data": {"answers": {}}}
    monkeypatch.setattr(mcp_server, "AUTOSTART_D1", True)
    monkeypatch.setattr(mcp_server, "_call", fake_call)

    r = run(mcp_server._systemone("ctx", {"q": {"type": "noul"}}))

    assert r["mount_pending"] is True and r["backend"] == "starting"
    assert ("POST", "/ondemand/wake") not in calls
    assert ("POST", "/v1/systemone") not in calls


def test_systemone_unreachable_autostarts_proxy_then_reports_pending(monkeypatch):
    calls = []
    async def fake_call(method, path, body=None, timeout=None):
        calls.append((method, path))
        if path == "/v1/models":
            return {"ok": False, "error": "kev server not reachable at http://127.0.0.1:8008 (ConnectError)"}
        if path == "/healthz":
            return {"ok": True, "data": {"ok": True}}
        if path == "/ondemand/wake":
            return {"ok": True, "data": {"ok": True}}
        return {"ok": True, "data": {"answers": {}}}
    spec = {"cmd": ["python", "kev_ondemand.py"], "cwd": "d1", "log": None}
    spawned = []
    monkeypatch.setattr(mcp_server, "AUTOSTART_D1", True)
    monkeypatch.setattr(mcp_server, "_call", fake_call)
    monkeypatch.setattr(mcp_server, "_serve_processes_starting", lambda: False)
    monkeypatch.setattr(mcp_server, "autostart_spec", lambda: spec)
    monkeypatch.setattr(mcp_server, "_spawn_autostart", lambda s: spawned.append(s) or None)

    r = run(mcp_server._systemone("ctx", {"q": {"type": "noul"}}))

    assert spawned == [spec]
    assert r["mount_pending"] is True and r["autostarted"] is True
    assert ("POST", "/ondemand/wake") in calls
    assert ("POST", "/v1/systemone") not in calls


def test_systemone_unreachable_without_optin_preserves_plain_upstream_error(monkeypatch):
    async def fake_call(method, path, body=None, timeout=None):
        return {"ok": False, "error": "kev server not reachable at http://127.0.0.1:8008 (ConnectError)"}
    monkeypatch.setattr(mcp_server, "AUTOSTART_D1", False)
    monkeypatch.setattr(mcp_server, "_call", fake_call)

    r = run(mcp_server._systemone("ctx", {"q": {"type": "noul"}}))

    assert r["ok"] is False and "mount_pending" not in r and "not reachable" in r["error"]


def test_serve_cmdline_detection_distinguishes_direct_load_from_proxy_backend(monkeypatch):
    monkeypatch.setenv("KEV_PROXY_PORT", "8008")
    assert mcp_server._serve_cmdline_implies_loading(r"python d1_serve.py --model x --port 8008")
    assert mcp_server._serve_cmdline_implies_loading(r"python -m kev.serve --run x --port 8008")
    assert mcp_server._serve_cmdline_implies_loading(r"python kev_ondemand.py")
    assert not mcp_server._serve_cmdline_implies_loading(r"python d1_serve.py --port 8011")
    assert not mcp_server._serve_cmdline_implies_loading(r"python -m kev.mcp_server --port 8009")


def test_call_unreachable_and_error_status(monkeypatch):
    async def boom(*a, **k): raise httpx.ConnectError("refused")
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(transport=httpx.MockTransport(boom), base_url="http://x"))
    r = run(mcp_server.kev_status())
    assert r["ok"] is False and "not reachable" in r["error"] and "kev.serve" in r["error"]

    async def five_hundred(request): return httpx.Response(500, json={"detail": "boom"})
    monkeypatch.setattr(mcp_server, "_client", httpx.AsyncClient(transport=httpx.MockTransport(five_hundred), base_url="http://x"))
    r = run(mcp_server.kev_status())
    assert r["ok"] is False and "500" in r["error"]
    mcp_server._client = None   # restore lazy creation for the live test


def test_bearer_auth_middleware():
    ok = run(check_auth("Bearer secret")) and run(check_auth("", path="/healthz"))
    denied = run(check_auth("Bearer wrong")) and run(check_auth(""))
    assert ok and not denied


async def check_auth(header, path="/mcp", method="POST"):
    sent = []
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []}); await send({"type": "http.response.body", "body": b""})
    async def send(msg): sent.append(msg)
    headers = [(b"authorization", header.encode())] if header else []
    await BearerAuth(app, "secret")({"type": "http", "path": path, "method": method, "headers": headers}, None, send)
    return sent[0]["status"] == 200


def test_verifier_switch_file_semantics(tmp_path, monkeypatch):
    flag = tmp_path / "verifier_enabled"
    monkeypatch.setattr(mcp_server, "SWITCH_FILE", str(flag))
    assert mcp_server.verifier_enabled() is True                    # missing file = enabled
    flag.write_text("0")
    assert mcp_server.verifier_enabled() is False
    for word in ("off", "false", "disabled"):
        flag.write_text(word)
        assert mcp_server.verifier_enabled() is False, word
    flag.write_text("1")
    assert mcp_server.verifier_enabled() is True
    flag.write_text("garbage not a flag")                           # unreadable content fails safe = enabled
    assert mcp_server.verifier_enabled() is True


def test_verifier_get_open_post_authed():
    # GET /verifier is a probe like /healthz: allowed without a token even when auth is on.
    assert run(check_auth("", path="/verifier", method="GET"))
    # POST /verifier mutates state: must stay behind the bearer when KEV_MCP_TOKEN is set.
    assert not run(check_auth("", path="/verifier", method="POST"))
    assert run(check_auth("Bearer secret", path="/verifier", method="POST"))


@pytest.mark.server
def test_http_roundtrip():
    """Spawn the MCP server on a free port against KEV_BASE_URL's kev.serve and run a real MCP session."""
    from mcp.client.session import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {**os.environ, "KEV_BASE_URL": os.environ.get("KEV_BASE_URL", mcp_server.BASE_URL)}
    proc = subprocess.Popen([sys.executable, "-m", "kev.mcp_server", "--port", str(port)], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 30
        while time.time() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=2).status_code == 200: break
            except httpx.HTTPError: time.sleep(0.3)
        else: pytest.fail(f"mcp server did not come up: {proc.stdout.read().decode() if proc.poll() is not None else 'still starting'}")

        async def go():
            async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    tools = {t.name for t in (await session.list_tools()).tools}
                    assert {"kev_verify", "kev_choose", "kev_score", "kev_ask", "kev_status"} <= tools
                    r = await session.call_tool("kev_verify", {"context": "The README says the sky is blue.",
                                                               "claims": ["the sky is blue", "the sky is green"]})
                    return json.loads(r.content[0].text)
        r = run(go())
        assert r["ok"] and len(r["claims"]) == 2
        assert r["claims"][0]["p_true"] > r["claims"][1]["p_true"]   # Kev should rank the true claim higher
        assert all(0 <= x["p_true"] <= 1 for x in r["claims"])
    finally:
        proc.terminate(); proc.wait(timeout=10)
