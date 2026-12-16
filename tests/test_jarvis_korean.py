"""Korean Friday: instant commands, yes/no, and the brain's own self-check."""

import subprocess
import sys

from openjarvis.server import ultron_brain as b


def test_korean_instant_time_and_date():
    assert b._instant("t", "프라이데이, 지금 몇 시야?").startswith("지금은")
    assert b._instant("t", "오늘 며칠이야").startswith("오늘은")


def test_korean_long_requests_go_to_model():
    assert b._instant("t", "유튜브에서 아이유 노래 틀어줘") is None


def test_korean_confirmations():
    assert b._YES.match("네") and b._YES.match("응 보내줘")
    assert b._NO.match("아니요") and not b._YES.match("네 근데 제목 바꿔")


def test_openrouter_selected_by_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setenv("JARVIS_MODEL", "x/y")
    url, headers, extra = b._cloud()
    assert url.startswith("https://openrouter.ai") and extra["model"] == "x/y"
    assert headers["Authorization"] == "Bearer k"
    monkeypatch.delenv("OPENROUTER_API_KEY")
    assert b._cloud()[2]["model"] == b.CLOUD_MODEL


def test_brain_self_check():
    r = subprocess.run(
        [sys.executable, "-m", "openjarvis.server.ultron_brain"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr


def test_live_endpoints(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(b.ultron_router)
    c = TestClient(app, base_url="http://127.0.0.1")
    monkeypatch.setattr(b, "_tools", lambda: b.TOOLS)  # the PC-control modules are Windows-only
    setup = c.get("/v1/ultron/live/setup").json()
    assert setup["system"] and any(t["function"]["name"] for t in setup["tools"])
    assert c.post("/v1/ultron/live/quick", json={"text": "지금 몇 시야"}).json()["say"].startswith("지금은")
    assert c.post("/v1/ultron/live/quick", json={"text": "양자역학 설명해 줘"}).json()["say"] is None
    monkeypatch.setattr(b, "_run_tool", lambda conv, name, args, said="": f"{name} ran")
    assert c.post("/v1/ultron/live/tool", json={"name": "lock_pc"}).json() == {"result": "lock_pc ran", "say": None}
