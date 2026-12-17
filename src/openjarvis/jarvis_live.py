"""Gemini Live brain for the Friday desktop app: one realtime session that hears the
request as audio and answers in its own voice, streamed as it is generated.

The front stays local: wake word, voice ID, our own end-of-speech detection and a fast
local transcript (for stop words, echo, confirmations and instant commands). Only the
request audio goes to Gemini, sent as one turn (manual activity detection), so the
speakers' echo can never interrupt the reply. Tools run on this PC through the Friday
server, the same ones the step-by-step brain uses.

On by default when GEMINI_API_KEY is set; JARVIS_BRAIN=classic switches back to the
step-by-step brain (Whisper -> OpenRouter -> Edge voice), which is also the fallback
whenever Live fails. GEMINI_LIVE_MODEL and GEMINI_VOICE (default Aoede) pick the model
and voice.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Callable

import httpx
import numpy as np

log = logging.getLogger("ultron.live")

OUT_SR = 24000  # Gemini Live speaks 16-bit mono PCM at 24 kHz
CHUNK_BYTES = 32000  # 1 s of 16 kHz PCM16 per message


def enabled() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip()) and (
        os.environ.get("JARVIS_BRAIN", "live").strip().lower() != "classic"
    )


def pcm16(audio: np.ndarray) -> bytes:
    """float32 [-1, 1] -> little-endian 16-bit PCM bytes."""
    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


class Player:
    """Plays streamed 24 kHz PCM16 as it arrives; flush() cuts it off at once."""

    def __init__(self, mouth) -> None:
        import sounddevice as sd

        self.mouth = mouth
        self.lock = threading.Lock()
        self.buf = bytearray()
        self.stream = sd.RawOutputStream(
            samplerate=OUT_SR, channels=1, dtype="int16", callback=self._fill
        )
        self.stream.start()

    def _fill(self, outdata, frames, _time, _status) -> None:
        n = frames * 2
        with self.lock:
            chunk = bytes(self.buf[:n])
            del self.buf[:n]
        if chunk:
            self.mouth.last_spoke = time.time()  # keeps the follow-up window and echo guard right
        outdata[: len(chunk)] = chunk
        outdata[len(chunk) :] = b"\x00" * (n - len(chunk))

    def add(self, pcm: bytes) -> None:
        with self.lock:
            self.buf.extend(pcm)

    def flush(self) -> None:
        with self.lock:
            self.buf.clear()

    @property
    def speaking(self) -> bool:
        with self.lock:
            return bool(self.buf)


class LiveBrain:
    def __init__(self, mouth, api: Callable[[], str], system: str) -> None:
        from google import genai

        self.mouth = mouth
        self.api = api
        self.system = system
        self.model = os.environ.get("GEMINI_LIVE_MODEL", "gemini-3.8-live").strip()
        self.voice = os.environ.get("GEMINI_VOICE", "Aoede").strip()
        self.client = genai.Client(api_key=os.environ["GEMINI_API_KEY"].strip())
        self.player = Player(mouth)
        mouth.live = self.player
        self.session = None
        self._cm = None
        self.handle: str | None = None  # session resumption across reconnects
        self.done: asyncio.Event | None = None
        self.text = ""
        self.said = ""
        self._lock: asyncio.Lock | None = None
        # Off by default: the free Gemini tier has no Google Search quota on Live (1011 on connect)
        self.google_search = os.environ.get("GEMINI_GOOGLE_SEARCH", "0").strip() == "1"
        self.t_sent = 0.0  # when the last request went out, for the first-audio log
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="jarvis-live").start()

    # -- public, called from the ears thread --------------------------------------

    def warm(self) -> None:
        """Open the connection now (Gemini drops idle ones), without waiting for it."""
        asyncio.run_coroutine_threadsafe(self._warm(), self.loop)

    async def _warm(self) -> None:
        try:
            await self._ensure()
        except Exception as exc:
            log.warning("Live warm-up failed: %s", exc)
            await self._close()
            self.handle = None

    def ask(self, audio: np.ndarray, said: str) -> bool:
        """Send one spoken request; returns when Gemini has finished answering.
        False if Live failed (the caller then uses the step-by-step brain)."""
        try:
            return asyncio.run_coroutine_threadsafe(self._ask(audio, said), self.loop).result(150)
        except Exception:
            log.warning("Live request failed", exc_info=True)
            return False

    def say(self, text: str) -> bool:
        """Speak a line in the Live voice (so Friday has one voice), e.g. an instant
        command's result. False if Live failed; the caller then uses the local voice."""
        try:
            return asyncio.run_coroutine_threadsafe(self._say(text), self.loop).result(60)
        except Exception:
            log.warning("Live say failed", exc_info=True)
            return False

    # -- session ------------------------------------------------------------------

    def _config(self):
        from google.genai import types

        setup = httpx.get(f"{self.api()}/v1/ultron/live/setup", timeout=15).json()
        decls = [
            types.FunctionDeclaration(
                name=t["function"]["name"],
                description=t["function"].get("description", ""),
                parameters_json_schema=t["function"].get("parameters")
                or {"type": "object", "properties": {}},
            )
            for t in setup["tools"]
            # Gemini's own Google Search answers in-model, no round trip to this PC
            if not (self.google_search and t["function"]["name"] == "web_search")
        ]
        tools = [types.Tool(function_declarations=decls)]
        if self.google_search:
            tools.append(types.Tool(google_search=types.GoogleSearch()))
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=(
                f"{self.system} {setup['system']} "
                f"Current local time at connect: {datetime.now():%Y-%m-%d %A %H:%M}."
            ),
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice)
                )
            ),
            tools=tools,
            output_audio_transcription=types.AudioTranscriptionConfig(),
            # We detect the end of speech ourselves and send the request as one turn.
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)
            ),
            context_window_compression=types.ContextWindowCompressionConfig(
                sliding_window=types.SlidingWindow()
            ),
            session_resumption=types.SessionResumptionConfig(handle=self.handle),
        )

    async def _ensure(self) -> None:
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:  # a warm-up and a request must not open two connections
            await self._connect()

    async def _connect(self) -> None:
        if self.session is not None:
            return
        config = await asyncio.to_thread(self._config)
        self._cm = self.client.aio.live.connect(model=self.model, config=config)
        self.session = await self._cm.__aenter__()
        log.info("Gemini Live connected (%s, voice %s)", self.model, self.voice)
        asyncio.create_task(self._receive(self.session))

    async def _close(self, session=None) -> None:
        if session is not None and session is not self.session:
            return
        cm, self._cm, self.session = self._cm, None, None
        if self.done is not None:
            self.done.set()
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception:
                pass

    async def _ask(self, audio: np.ndarray, said: str) -> bool:
        from google.genai import types

        pcm = pcm16(audio)

        async def send(s) -> None:
            await s.send_realtime_input(activity_start=types.ActivityStart())
            for i in range(0, len(pcm), CHUNK_BYTES):
                await s.send_realtime_input(
                    audio=types.Blob(data=pcm[i : i + CHUNK_BYTES], mime_type="audio/pcm;rate=16000")
                )
            await s.send_realtime_input(activity_end=types.ActivityEnd())

        return await self._turn(send, said)

    async def _say(self, text: str) -> bool:
        async def send(s) -> None:
            await s.send_client_content(
                turns={
                    "role": "user",
                    "parts": [{"text": f"(시스템 안내, 대답하지 말고 이 내용만 주인님께 짧게 말해 줘) {text}"}],
                },
                turn_complete=True,
            )

        return await self._turn(send, "")

    async def _turn(self, send, said: str) -> bool:
        for attempt in (1, 2):  # a stale connection gets one fresh retry
            try:
                await self._ensure()
                s = self.session
                self.done, self.text, self.said = asyncio.Event(), "", said
                await send(s)
                self.t_sent = time.monotonic()
                await asyncio.wait_for(self.done.wait(), 120)
                if self.session is s:
                    return True
                # The connection dropped mid-answer: retry only if nothing was said yet.
                if self.text.strip() or self.player.speaking:
                    return True
            except Exception as exc:
                log.warning("Live attempt %d failed: %s", attempt, exc)
                await self._close()
                self.handle = None  # an expired resumption handle fails every reconnect; start fresh
                if self.google_search and any(w in str(exc).lower() for w in ("search", "quota")):
                    self.google_search = False  # this model refuses the search tool: use ours
                    log.warning("Gemini Google Search refused; using the local web_search tool")
        return False

    async def _receive(self, session) -> None:
        try:
            while session is self.session:
                async for r in session.receive():  # one turn per pass
                    if r.data:
                        if self.t_sent:
                            log.info("Live first audio %.2fs after the request", time.monotonic() - self.t_sent)
                            self.t_sent = 0.0
                        self.player.add(r.data)
                    sc = r.server_content
                    if sc is not None:
                        if sc.output_transcription and sc.output_transcription.text:
                            self.text += sc.output_transcription.text
                        if sc.interrupted:
                            self.player.flush()
                        if sc.turn_complete:
                            if self.text.strip():
                                self.mouth.said.append((time.time(), self.text.strip()))
                                log.info("Live said: %s", self.text.strip()[:200])
                            if self.done is not None:
                                self.done.set()
                    if r.tool_call is not None:
                        await self._tools(session, r.tool_call)
                    upd = r.session_resumption_update
                    if upd is not None and upd.resumable and upd.new_handle:
                        self.handle = upd.new_handle
                    if r.go_away is not None:  # the server is about to close: reconnect next time
                        log.info("Live go-away; will reconnect")
                        await self._close(session)
                        return
        except Exception as exc:
            log.warning("Live connection ended: %s", exc)
        await self._close(session)

    async def _tools(self, session, tool_call) -> None:
        from google.genai import types

        out = []
        for fc in tool_call.function_calls or []:
            body: dict[str, Any] = {"name": fc.name, "args": dict(fc.args or {}), "said": self.said}
            t0 = time.monotonic()
            try:
                r = await asyncio.to_thread(
                    httpx.post, f"{self.api()}/v1/ultron/live/tool", json=body, timeout=120
                )
                d = r.json()
            except Exception as exc:
                d = {"result": f"Tool failed: {exc}"}
            if d.get("say"):  # private local answer: spoken here, never sent to Gemini
                self.mouth.say(d["say"])
            log.info("Live tool %s took %.2fs", fc.name, time.monotonic() - t0)
            out.append(
                types.FunctionResponse(id=fc.id, name=fc.name, response={"result": d.get("result", "")})
            )
        if out:
            await session.send_tool_response(function_responses=out)


if __name__ == "__main__":  # self-check, no network or audio
    a = np.array([0.0, 0.5, -1.0, 2.0], np.float32)
    assert np.frombuffer(pcm16(a), "<i2").tolist() == [0, 16383, -32767, 32767]
    os.environ.pop("GEMINI_API_KEY", None)
    assert not enabled()
    os.environ["GEMINI_API_KEY"] = "k"
    assert enabled()
    os.environ["JARVIS_BRAIN"] = "classic"
    assert not enabled()
    print("live checks ok")
