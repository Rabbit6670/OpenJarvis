"""Korean Jarvis: instant commands, yes/no, and the brain's own self-check."""

import subprocess
import sys

from openjarvis.server import ultron_brain as b


def test_korean_instant_time_and_date():
    assert b._instant("t", "자비스, 지금 몇 시야?").startswith("지금은")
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
