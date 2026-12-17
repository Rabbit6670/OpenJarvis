"""Gemini Live flow with a fake session: audio in, streamed audio out, a tool round."""

import collections
import sys
import types as pytypes

import numpy as np
import pytest

pytest.importorskip("google.genai")
from google.genai import types  # noqa: E402

from openjarvis import jarvis_live  # noqa: E402


class FakeMouth:
    def __init__(self):
        self.said = collections.deque(maxlen=8)
        self.spoken = []
        self.last_spoke = 0.0
        self.live = None

    def say(self, text):
        self.spoken.append(text)


class FakePlayer:
    def __init__(self, mouth):
        self.chunks = []

    def add(self, pcm):
        self.chunks.append(pcm)

    def flush(self):
        self.chunks.clear()

    speaking = False


def msg(**kw):
    base = dict(data=None, server_content=None, tool_call=None, session_resumption_update=None, go_away=None)
    base.update(kw)
    return pytypes.SimpleNamespace(**base)


class FakeSession:
    def __init__(self):
        self.sent = []
        self.tool_responses = []
        self.turns = [
            [msg(tool_call=types.LiveServerToolCall(function_calls=[types.FunctionCall(id="1", name="lock_pc", args={})]))],
            [
                msg(data=b"\x01\x00" * 10),
                msg(server_content=types.LiveServerContent(output_transcription=types.Transcription(text="잠갔습니다."))),
                msg(server_content=types.LiveServerContent(turn_complete=True)),
            ],
        ]

    async def send_realtime_input(self, **kw):
        self.sent.append(next(iter(kw)))

    async def send_client_content(self, turns, turn_complete):
        self.sent.append("text")
        self.turns.append([msg(data=b"\x02\x00"), msg(server_content=types.LiveServerContent(turn_complete=True))])

    async def send_tool_response(self, function_responses):
        self.tool_responses.extend(function_responses)

    async def receive(self):
        import asyncio

        while not self.turns:
            await asyncio.sleep(0.01)
        for m in self.turns.pop(0):
            yield m


class FakeConnect:
    def __init__(self, session):
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *a):
        return None


def test_live_round_trip(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(jarvis_live, "Player", FakePlayer)
    session = FakeSession()
    fake_client = pytypes.SimpleNamespace(
        aio=pytypes.SimpleNamespace(live=pytypes.SimpleNamespace(connect=lambda model, config: FakeConnect(session)))
    )
    monkeypatch.setattr(sys.modules["google.genai"], "Client", lambda api_key: fake_client)

    def fake_get(url, timeout):
        return pytypes.SimpleNamespace(json=lambda: {"system": "guard", "tools": [
            {"type": "function", "function": {"name": "lock_pc", "description": "Lock", "parameters": {"type": "object", "properties": {}}}}
        ]})

    calls = []

    def fake_post(url, json, timeout):
        calls.append(json)
        return pytypes.SimpleNamespace(json=lambda: {"result": "locked", "say": None})

    monkeypatch.setattr(jarvis_live.httpx, "get", fake_get)
    monkeypatch.setattr(jarvis_live.httpx, "post", fake_post)

    mouth = FakeMouth()
    brain = jarvis_live.LiveBrain(mouth, lambda: "http://x", "system")
    assert brain.ask(np.zeros(16000 * 2, np.float32), "컴퓨터 잠가 줘")
    assert session.sent[0] == "activity_start" and session.sent[-1] == "activity_end"
    assert session.sent.count("audio") == 2
    assert calls == [{"name": "lock_pc", "args": {}, "said": "컴퓨터 잠가 줘"}]
    assert session.tool_responses[0].response == {"result": "locked"}
    assert brain.player.chunks and mouth.said[-1][1] == "잠갔습니다."
    assert brain.say("볼륨을 30으로 맞췄어요.")
    assert session.sent[-1] == "text"


def test_expired_resumption_handle_is_dropped(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(jarvis_live, "Player", FakePlayer)
    session = FakeSession()
    session.turns = [[msg(data=b"\x01\x00"), msg(server_content=types.LiveServerContent(turn_complete=True))]]
    handles = []

    def connect(model, config):
        handles.append(config.session_resumption.handle)
        if config.session_resumption.handle:  # what Gemini does after a long idle
            raise RuntimeError("1008 BidiGenerateContent session not found or expired")
        return FakeConnect(session)

    fake_client = pytypes.SimpleNamespace(aio=pytypes.SimpleNamespace(live=pytypes.SimpleNamespace(connect=connect)))
    monkeypatch.setattr(sys.modules["google.genai"], "Client", lambda api_key: fake_client)
    monkeypatch.setattr(
        jarvis_live.httpx, "get", lambda url, timeout: pytypes.SimpleNamespace(json=lambda: {"system": "s", "tools": []})
    )
    brain = jarvis_live.LiveBrain(FakeMouth(), lambda: "http://x", "system")
    brain.handle = "old"
    assert brain.ask(np.zeros(16000, np.float32), "안녕")
    assert handles == ["old", None]


def test_warm_then_ask_opens_one_connection(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(jarvis_live, "Player", FakePlayer)
    session = FakeSession()
    session.turns = []  # the answer arrives only after the request is sent, as with Gemini
    reply = [msg(data=b"\x01\x00"), msg(server_content=types.LiveServerContent(turn_complete=True))]

    async def send_realtime_input(**kw):
        if "activity_end" in kw:
            session.turns.append(reply)

    session.send_realtime_input = send_realtime_input
    opened = []

    def connect(model, config):
        opened.append(1)
        return FakeConnect(session)

    fake_client = pytypes.SimpleNamespace(aio=pytypes.SimpleNamespace(live=pytypes.SimpleNamespace(connect=connect)))
    monkeypatch.setattr(sys.modules["google.genai"], "Client", lambda api_key: fake_client)
    monkeypatch.setattr(
        jarvis_live.httpx, "get", lambda url, timeout: pytypes.SimpleNamespace(json=lambda: {"system": "s", "tools": []})
    )
    brain = jarvis_live.LiveBrain(FakeMouth(), lambda: "http://x", "system")
    brain.warm()
    assert brain.ask(np.zeros(16000, np.float32), "안녕")
    assert opened == [1]


def test_google_search_replaces_local_web_search(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(jarvis_live, "Player", FakePlayer)
    monkeypatch.setattr(sys.modules["google.genai"], "Client", lambda api_key: None)
    tools = [{"type": "function", "function": {"name": n, "description": "", "parameters": None}}
             for n in ("web_search", "lock_pc")]
    monkeypatch.setattr(
        jarvis_live.httpx, "get", lambda url, timeout: pytypes.SimpleNamespace(json=lambda: {"system": "s", "tools": tools})
    )
    brain = jarvis_live.LiveBrain(FakeMouth(), lambda: "http://x", "system")
    assert not brain.google_search  # off unless GEMINI_GOOGLE_SEARCH=1
    brain.google_search = True
    cfg = brain._config()
    assert [d.name for d in cfg.tools[0].function_declarations] == ["lock_pc"]
    assert cfg.tools[1].google_search is not None
    brain.google_search = False
    assert len(brain._config().tools) == 1
