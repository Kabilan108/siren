import asyncio
import json
import wave
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from fastapi import UploadFile
from starlette.types import Message

from siren import models
from siren.scheduling import (
    InferenceGate,
    PreviewPreemptedError,
    PreviewSupersededError,
    Priority,
)
from siren.schemas import TranscriptionResult, TranscriptionSegment
from siren.server import app

TOKEN = "dev_token"
PARAKEET = "nvidia/parakeet-tdt-0.6b-v2"
COHERE = "CohereLabs/cohere-transcribe-2.0"
WHISPER = "distil-small.en"
PREVIEW_URL = "/v1/audio/transcriptions/preview"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


async def until(condition: Callable[[], bool]) -> None:
    for _ in range(2000):
        if condition():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("condition never became true")


def write_wav(path: Path, seconds: float) -> str:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(b"\x00\x00" * int(16000 * seconds))
    return str(path)


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as test_client:
        yield test_client


class Harness:
    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.seconds = 2.0
        self.saved: list[Path] = []
        self.backend = MagicMock()
        self.backend.transcribe = AsyncMock(
            return_value=TranscriptionResult(
                text="hello",
                language="en",
                duration=2.0,
                segments=[TranscriptionSegment(id=0, start=0.0, end=2.0, text="hello")],
            )
        )
        self.ensure_loaded = AsyncMock(return_value=self.backend)
        self.save_upload = AsyncMock(side_effect=self._save)

    async def _save(self, upload: UploadFile, *, request_id: str) -> str:
        path = self.tmp_path / f"upload-{len(self.saved)}.wav"
        self.saved.append(path)
        return write_wav(path, self.seconds)

    def load(self, model_name: str = PARAKEET) -> None:
        models.current_backend = self.backend
        models.current_model_name = model_name

    def leftover_uploads(self) -> list[Path]:
        return [path for path in self.saved if path.exists()]

    async def preview(self, client: httpx.AsyncClient, **data: str) -> httpx.Response:
        return await client.post(
            PREVIEW_URL,
            headers=AUTH,
            files={"file": ("clip.wav", b"data", "audio/wav")},
            data=data,
        )

    async def final(self, client: httpx.AsyncClient, **data: str) -> httpx.Response:
        return await client.post(
            "/v1/audio/transcriptions",
            headers=AUTH,
            files={"file": ("clip.wav", b"data", "audio/wav")},
            data=data,
        )


@pytest.fixture
def harness(tmp_path: Path) -> Iterator[Harness]:
    h = Harness(tmp_path)
    h.load()

    async def passthrough(path: str, *, request_id: str) -> str:
        return path

    with patch("siren.models.ensure_model_loaded", h.ensure_loaded), patch(
        "siren.api.transcriptions.save_upload_file", h.save_upload
    ), patch("siren.api.transcriptions.ensure_16k_wav", passthrough):
        yield h


# InferenceGate


@pytest.mark.asyncio
async def test_gate_context_manager_acquires_at_final_priority() -> None:
    gate = InferenceGate()
    async with gate:
        assert gate.locked()
    assert not gate.locked()


@pytest.mark.asyncio
async def test_gate_release_when_free_raises() -> None:
    with pytest.raises(RuntimeError):
        InferenceGate().release()


@pytest.mark.asyncio
async def test_gate_wakes_final_waiters_before_preview_waiters() -> None:
    gate = InferenceGate()
    order: list[str] = []
    await gate.acquire()

    async def run(name: str, priority: Priority) -> None:
        async with gate.slot(priority, session_id=name):
            order.append(name)

    first_final = asyncio.create_task(run("final-1", Priority.FINAL))
    await until(lambda: gate.queued() == 1)
    preview = asyncio.create_task(run("preview", Priority.PREVIEW))
    await until(lambda: gate.queued() == 2)
    second_final = asyncio.create_task(run("final-2", Priority.FINAL))
    await until(lambda: preview.done())
    with pytest.raises(PreviewPreemptedError):
        preview.result()

    late_preview = asyncio.create_task(run("late-preview", Priority.PREVIEW))
    await until(lambda: gate.queued() == 3)
    gate.release()
    await asyncio.gather(first_final, second_final, late_preview)
    assert order == ["final-1", "final-2", "late-preview"]
    assert not gate.locked()


@pytest.mark.asyncio
async def test_gate_final_preempts_every_queued_preview() -> None:
    gate = InferenceGate()
    await gate.acquire()
    previews = [
        asyncio.create_task(gate.acquire(Priority.PREVIEW, session_id=name))
        for name in ("a", "b", None)
    ]
    await until(lambda: gate.queued(Priority.PREVIEW) == 3)
    final = asyncio.create_task(gate.acquire(Priority.FINAL))
    await until(lambda: all(task.done() for task in previews))
    for task in previews:
        with pytest.raises(PreviewPreemptedError):
            task.result()
    assert gate.queued() == 1
    gate.release()
    assert await final is True
    gate.release()
    assert not gate.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["dictation-1", None])
async def test_gate_newer_preview_supersedes_queued_one_for_the_same_session(
    session_id: str | None,
) -> None:
    gate = InferenceGate()
    await gate.acquire()
    older = asyncio.create_task(gate.acquire(Priority.PREVIEW, session_id=session_id))
    other = asyncio.create_task(gate.acquire(Priority.PREVIEW, session_id="other"))
    await until(lambda: gate.queued() == 2)
    newer = asyncio.create_task(gate.acquire(Priority.PREVIEW, session_id=session_id))
    await until(lambda: older.done())
    with pytest.raises(PreviewSupersededError):
        older.result()
    assert gate.queued() == 2

    gate.release()
    assert await other is True
    gate.release()
    assert await newer is True
    gate.release()
    assert not gate.locked()


@pytest.mark.asyncio
async def test_gate_cancelled_waiter_leaves_the_queue() -> None:
    gate = InferenceGate()
    await gate.acquire()
    waiter = asyncio.create_task(gate.acquire(Priority.PREVIEW))
    await until(lambda: gate.queued() == 1)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert gate.queued() == 0
    gate.release()
    assert not gate.locked()


@pytest.mark.asyncio
async def test_gate_waiter_cancelled_after_handoff_releases_the_slot() -> None:
    gate = InferenceGate()
    await gate.acquire()
    waiter = asyncio.create_task(gate.acquire(Priority.FINAL))
    await until(lambda: gate.queued() == 1)
    gate.release()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert not gate.locked()


@pytest.mark.asyncio
async def test_gate_abandoned_waiter_leaves_the_queue() -> None:
    gate = InferenceGate()
    await gate.acquire()
    abandon: asyncio.Future[object] = asyncio.get_running_loop().create_future()
    waiter = asyncio.create_task(gate.acquire(Priority.PREVIEW, abandon=abandon))
    await until(lambda: gate.queued() == 1)
    abandon.set_result(None)
    assert await waiter is False
    assert gate.queued() == 0
    gate.release()
    assert not gate.locked()


# POST /v1/audio/transcriptions/preview


@pytest.mark.asyncio
async def test_preview_transcribes_on_the_loaded_model(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    response = await harness.preview(client, seq="4", session_id="s", language="en")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body.pop("latency_ms"), int)
    assert body == {"text": "hello", "seq": 4, "model": PARAKEET, "gated": False}
    call = harness.backend.transcribe.call_args
    assert call.args == (str(harness.saved[0]),)
    assert call.kwargs["language"] == "en"
    assert call.kwargs["word_timestamps"] is False
    assert call.kwargs["vocabulary"] is None
    harness.ensure_loaded.assert_not_awaited()
    assert harness.leftover_uploads() == []
    assert not models.inference_gate.locked()


@pytest.mark.asyncio
async def test_preview_requires_auth(client: httpx.AsyncClient, harness: Harness) -> None:
    response = await client.post(
        PREVIEW_URL, files={"file": ("clip.wav", b"data", "audio/wav")}
    )
    assert response.status_code == 401
    harness.save_upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_passes_normalized_vocabulary_to_the_backend(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    response = await harness.preview(client, vocabulary='[" tmux ", "Sietch", "TMUX"]')
    assert response.status_code == 200
    assert harness.backend.transcribe.call_args.kwargs["vocabulary"] == ["tmux", "Sietch"]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["tmux", '{"a": 1}', '[""]'])
async def test_preview_rejects_invalid_vocabulary_before_upload(
    client: httpx.AsyncClient, harness: Harness, raw: str,
) -> None:
    response = await harness.preview(client, vocabulary=raw)
    assert response.status_code == 400
    assert response.json()["detail"].startswith("Invalid vocabulary: vocabulary")
    harness.save_upload.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "loaded,requested",
    [
        (None, PARAKEET),
        (None, None),
        (PARAKEET, WHISPER),
    ],
    ids=["nothing-loaded", "nothing-loaded-no-model", "different-model"],
)
async def test_preview_never_loads_or_switches_models(
    client: httpx.AsyncClient,
    harness: Harness,
    loaded: str | None,
    requested: str | None,
) -> None:
    if loaded is None:
        models.current_backend = None
        models.current_model_name = None if requested is None else requested
    else:
        harness.load(loaded)
    form = {} if requested is None else {"model": requested}
    response = await harness.preview(client, **form)
    assert response.status_code == 409
    assert response.json() == {"detail": "model_not_loaded", "code": "model_not_loaded"}
    harness.ensure_loaded.assert_not_awaited()
    harness.save_upload.assert_not_awaited()
    harness.backend.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_rejects_a_model_that_failed_to_load(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    models.model_load_error = RuntimeError("boom")
    response = await harness.preview(client, model=PARAKEET)
    assert response.status_code == 409
    assert response.json()["code"] == "model_not_loaded"
    harness.ensure_loaded.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_rejects_unknown_models(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    response = await harness.preview(client, model="nope")
    assert response.status_code == 404
    harness.save_upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_rejects_audio_over_twenty_seconds(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    harness.seconds = 20.5
    response = await harness.preview(client)
    assert response.status_code == 400
    assert response.json() == {"detail": "Preview audio exceeds maximum duration of 20 seconds."}
    harness.backend.transcribe.assert_not_awaited()
    assert harness.leftover_uploads() == []


@pytest.mark.asyncio
async def test_preview_accepts_exactly_twenty_seconds(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    harness.seconds = 20.0
    assert (await harness.preview(client)).status_code == 200


@pytest.mark.asyncio
async def test_preview_speech_gate_answers_without_waiting_for_the_gpu(
    client: httpx.AsyncClient, harness: Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIREN_PARAKEET_SPEECH_GATE", "true")
    speech = MagicMock(return_value=False)
    await models.inference_gate.acquire()
    try:
        with patch("siren.api.transcriptions.file_has_speech", speech):
            response = await asyncio.wait_for(harness.preview(client, seq="7"), timeout=5)
    finally:
        models.inference_gate.release()
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body.pop("latency_ms"), int)
    assert body == {"text": "", "seq": 7, "model": PARAKEET, "gated": True}
    speech.assert_called_once()
    harness.backend.transcribe.assert_not_awaited()
    assert harness.leftover_uploads() == []


@pytest.mark.asyncio
async def test_preview_speech_gate_passes_speech_through(
    client: httpx.AsyncClient, harness: Harness, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIREN_PARAKEET_SPEECH_GATE", "true")
    with patch("siren.api.transcriptions.file_has_speech", MagicMock(return_value=True)):
        response = await harness.preview(client)
    assert response.json()["text"] == "hello"
    assert response.json()["gated"] is False


@pytest.mark.asyncio
async def test_final_request_preempts_a_queued_preview(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    await models.inference_gate.acquire()
    preview = asyncio.create_task(harness.preview(client, session_id="s", seq="1"))
    await until(lambda: models.inference_gate.queued(Priority.PREVIEW) == 1)
    with patch("siren.models.get_transcription_backend", AsyncMock(return_value=harness.backend)):
        final = asyncio.create_task(harness.final(client, model=PARAKEET))
        response = await preview
        assert response.status_code == 409
        assert response.json() == {"detail": "preempted", "code": "preempted"}
        await until(lambda: models.inference_gate.queued(Priority.FINAL) == 1)
        models.inference_gate.release()
        assert (await final).json() == {"text": "hello"}
    harness.backend.transcribe.assert_awaited_once()
    assert harness.leftover_uploads() == []
    assert not models.inference_gate.locked()


@pytest.mark.asyncio
async def test_newer_preview_supersedes_a_queued_one(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    await models.inference_gate.acquire()
    older = asyncio.create_task(harness.preview(client, session_id="s", seq="1"))
    await until(lambda: models.inference_gate.queued(Priority.PREVIEW) == 1)
    newer = asyncio.create_task(harness.preview(client, session_id="s", seq="2"))
    response = await older
    assert response.status_code == 409
    assert response.json() == {"detail": "superseded", "code": "superseded"}
    await until(lambda: models.inference_gate.queued(Priority.PREVIEW) == 1)
    models.inference_gate.release()
    response = await newer
    assert response.status_code == 200
    assert response.json()["seq"] == 2
    harness.backend.transcribe.assert_awaited_once()
    assert harness.leftover_uploads() == []
    assert not models.inference_gate.locked()


@pytest.mark.asyncio
async def test_preview_rejects_a_model_switched_while_queued(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    await models.inference_gate.acquire()
    preview = asyncio.create_task(harness.preview(client))
    await until(lambda: models.inference_gate.queued(Priority.PREVIEW) == 1)
    harness.load(WHISPER)
    models.inference_gate.release()
    response = await preview
    assert response.status_code == 409
    assert response.json()["code"] == "model_not_loaded"
    harness.backend.transcribe.assert_not_awaited()
    assert not models.inference_gate.locked()


class RawRequest:
    """Drive the ASGI app directly so the test controls when the client leaves."""

    def __init__(self, **data: str) -> None:
        request = httpx.Request(
            "POST",
            f"http://testserver{PREVIEW_URL}",
            headers=AUTH,
            files={"file": ("clip.wav", b"data", "audio/wav")},
            data=data,
        )
        self.body = request.read()
        self.headers = [
            (name.lower().encode(), value.encode()) for name, value in request.headers.items()
        ]
        self.gone = asyncio.Event()
        self.sent: list[Message] = []
        self._body_sent = False

    async def receive(self) -> Message:
        if not self._body_sent:
            self._body_sent = True
            return {"type": "http.request", "body": self.body, "more_body": False}
        await self.gone.wait()
        return {"type": "http.disconnect"}

    async def send(self, message: Message) -> None:
        self.sent.append(message)

    async def run(self) -> None:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": PREVIEW_URL,
            "raw_path": PREVIEW_URL.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": self.headers,
            "server": ("testserver", 80),
            "client": ("127.0.0.1", 1234),
        }
        await app(scope, self.receive, self.send)

    def status(self) -> object:
        return next(m["status"] for m in self.sent if m["type"] == "http.response.start")


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True])
async def test_preview_disconnected_while_queued_skips_inference(
    harness: Harness, chunked: bool,
) -> None:
    await models.inference_gate.acquire()
    raw = RawRequest(session_id="s")
    if chunked:
        raw.headers = [
            (name, value) for name, value in raw.headers if name != b"content-length"
        ]
    request = asyncio.create_task(raw.run())
    await until(lambda: models.inference_gate.queued(Priority.PREVIEW) == 1)
    raw.gone.set()
    await until(lambda: models.inference_gate.queued() == 0)
    models.inference_gate.release()
    await asyncio.wait_for(request, timeout=5)
    assert raw.status() == 499
    harness.backend.transcribe.assert_not_awaited()
    assert harness.leftover_uploads() == []
    assert not models.inference_gate.locked()


@pytest.mark.asyncio
async def test_preview_still_running_when_nobody_disconnects(harness: Harness) -> None:
    raw = RawRequest(seq="3")
    request = asyncio.create_task(raw.run())
    await until(lambda: any(m["type"] == "http.response.body" for m in raw.sent))
    raw.gone.set()
    await asyncio.wait_for(request, timeout=5)
    assert raw.status() == 200
    body = next(m["body"] for m in raw.sent if m["type"] == "http.response.body")
    assert isinstance(body, bytes)
    assert json.loads(body)["seq"] == 3
    harness.backend.transcribe.assert_awaited_once()


@pytest.mark.asyncio
async def test_preview_backend_failure_returns_500_and_cleans_up(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    harness.backend.transcribe.side_effect = RuntimeError("cuda")
    response = await harness.preview(client)
    assert response.status_code == 500
    assert harness.leftover_uploads() == []
    assert not models.inference_gate.locked()


@pytest.mark.asyncio
async def test_gate_final_arriving_after_preview_grant_preempts_before_preview_runs() -> None:
    gate = InferenceGate()
    await gate.acquire(Priority.FINAL)
    preview = asyncio.create_task(gate.acquire(Priority.PREVIEW, session_id="s"))
    await until(lambda: gate.queued(Priority.PREVIEW) == 1)

    # Release hands the slot to preview; before preview resumes, a final arrives.
    gate.release()
    final = asyncio.create_task(gate.acquire(Priority.FINAL))

    with pytest.raises(PreviewPreemptedError):
        await asyncio.wait_for(preview, timeout=1)
    assert await asyncio.wait_for(final, timeout=1) is True
    gate.release()
    assert not gate.locked()


@pytest.mark.asyncio
async def test_gate_abandon_ready_at_grant_releases_slot() -> None:
    gate = InferenceGate()
    await gate.acquire(Priority.FINAL)
    abandon: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    preview = asyncio.create_task(
        gate.acquire(Priority.PREVIEW, session_id="s", abandon=abandon)
    )
    await until(lambda: gate.queued(Priority.PREVIEW) == 1)

    gate.release()
    abandon.set_result(None)

    assert await asyncio.wait_for(preview, timeout=1) is False
    assert not gate.locked()


@pytest.mark.asyncio
@pytest.mark.parametrize("chunked", [False, True])
async def test_preview_disconnected_during_preprocessing_skips_idle_gate_inference(
    harness: Harness, chunked: bool,
) -> None:
    harness.load(WHISPER)
    raw = RawRequest(session_id="s")
    if chunked:
        raw.headers = [
            (name, value) for name, value in raw.headers if name != b"content-length"
        ]

    async def immediate_convert(path: str, *, request_id: str) -> str:
        raw.gone.set()
        return path

    with patch("siren.api.transcriptions.ensure_16k_wav", immediate_convert):
        await asyncio.wait_for(raw.run(), timeout=5)

    assert raw.status() == 499
    harness.backend.transcribe.assert_not_awaited()
    assert harness.leftover_uploads() == []
    assert not models.inference_gate.locked()


@pytest.mark.asyncio
async def test_preview_rejects_header_spoofed_wav_exceeding_pcm_size(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    async def save_spoofed(upload: UploadFile, *, request_id: str) -> str:
        path = harness.tmp_path / "spoofed.wav"
        harness.saved.append(path)
        write_wav(path, 0.0)
        # Append 21 s of PCM bytes past a header that declares 0 frames.
        with path.open("ab") as handle:
            handle.write(b"\x00\x00" * (16000 * 21))
        return str(path)

    harness.save_upload.side_effect = save_spoofed
    response = await harness.preview(client)
    assert response.status_code == 400
    assert "header" in response.json()["detail"].lower()
    harness.backend.transcribe.assert_not_awaited()
    assert harness.leftover_uploads() == []


@pytest.mark.asyncio
async def test_preview_rejects_oversized_sized_and_streamed_uploads_with_413(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    big = b"0" * (4 * 1024 * 1024 + 1024)
    sized = await client.post(
        PREVIEW_URL,
        headers={**AUTH, "content-type": "multipart/form-data; boundary=x"},
        content=big,
    )
    assert sized.status_code == 413
    harness.save_upload.assert_not_awaited()

    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(5):
            yield b"0" * (1024 * 1024)

    streamed = await client.post(
        PREVIEW_URL,
        headers={**AUTH, "content-type": "multipart/form-data; boundary=x"},
        content=chunks(),
    )
    assert streamed.status_code == 413
    harness.save_upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_cohere_speech_gate_skips_silent_clip(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    harness.load(COHERE)
    with patch("siren.api.transcriptions.file_has_speech", MagicMock(return_value=False)):
        response = await harness.preview(client, model=COHERE, seq="7")
    assert response.status_code == 200
    payload = response.json()
    assert payload["text"] == ""
    assert payload["gated"] is True
    assert payload["seq"] == 7
    assert payload["model"] == COHERE
    harness.backend.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_preview_cohere_invalid_language_returns_400_before_upload(
    client: httpx.AsyncClient, harness: Harness,
) -> None:
    harness.load(COHERE)
    response = await harness.preview(client, model=COHERE, language="xx")
    assert response.status_code == 400
    harness.save_upload.assert_not_awaited()
    harness.backend.transcribe.assert_not_awaited()
