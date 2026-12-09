import logging
import wave
import weakref
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
import pytest_asyncio

from siren import config, models
from siren.backends.cohere import CohereBackend, load_cohere_backend
from siren.jobs import worker
from siren.schemas import TranscriptionResult, TranscriptionSegment, TranscriptionWord
from siren.server import app

TOKEN = "dev_token"
COHERE_2B = "CohereLabs/cohere-transcribe-2.0"
COHERE_NANO = "CohereLabs/cohere-transcribe-2.0-nano"
PARAKEET = "nvidia/parakeet-tdt-0.6b-v2"


class FakeCohereLib:
    def __init__(self, *, text: str = "hello world", words: list[TranscriptionWord] | None = None) -> None:
        self.text = text
        self.words = words if words is not None else [
            TranscriptionWord(start=0.1, end=0.4, word="hello"),
            TranscriptionWord(start=0.5, end=0.9, word="world"),
        ]
        self.freed: list[int] = []
        self.calls: list[dict[str, object]] = []
        self.fail_next = False

    def backend(self) -> str:
        return "CUDA"

    def variant(self, ctx: int) -> str:
        assert ctx == 42
        return "cohere-transcribe-2.0"

    def free(self, ctx: int) -> None:
        self.freed.append(ctx)

    def transcribe(
        self,
        ctx: int,
        pcm: np.ndarray,
        *,
        language: str | None,
        clean: bool,
        word_timestamps: bool,
    ) -> tuple[str, list[TranscriptionWord], dict[str, float | int]]:
        self.calls.append(
            {
                "ctx": ctx,
                "samples": int(pcm.size),
                "language": language,
                "clean": clean,
                "word_timestamps": word_timestamps,
            }
        )
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("Cohere transcription failed (decoder reached 512-token limit)")
        return (
            self.text,
            list(self.words) if word_timestamps else [],
            {
                "audio_sec": pcm.size / 16000.0,
                "encode_ms": 12.5,
                "decode_ms": 8.3,
                "tokens": 2,
                "segments": 1,
            },
        )


def write_wav(path: Path, seconds: float = 1.0, *, value: int = 1000) -> str:
    frames = int(16000 * seconds)
    pcm = np.full(frames, value, dtype="<i2")
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(16000)
        wav_file.writeframes(pcm.tobytes())
    return str(path)


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as test_client:
        yield test_client


@pytest.mark.asyncio
async def test_cohere_backend_defaults_clean_and_en(tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "clip.wav", seconds=1.5)
    lib = FakeCohereLib()
    backend = CohereBackend(lib, 42, model_name=COHERE_2B)

    result = await backend.transcribe(wav)
    assert result.text == "hello world"
    assert result.language == "en"
    assert result.duration == pytest.approx(1.5)
    assert len(result.segments) == 1
    assert result.segments[0].words is None
    assert lib.calls == [
        {
            "ctx": 42,
            "samples": 24000,
            "language": "en",
            "clean": True,
            "word_timestamps": False,
        }
    ]


@pytest.mark.asyncio
async def test_cohere_backend_verbatim_autolid_and_word_timestamps(tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "meeting.wav", seconds=2.0)
    words = [
        TranscriptionWord(start=0.1, end=0.4, word="hello"),
        TranscriptionWord(start=1.5, end=1.8, word="world"),
    ]
    lib = FakeCohereLib(text="hello world", words=words)
    backend = CohereBackend(lib, 42, model_name=COHERE_2B)

    result = await backend.transcribe(
        wav,
        language="auto",
        word_timestamps=True,
        transcript_mode="verbatim",
    )
    assert result.language == "auto"
    assert len(result.segments) == 2
    assert [w.word for s in result.segments for w in (s.words or [])] == ["hello", "world"]
    assert lib.calls[0]["language"] is None
    assert lib.calls[0]["clean"] is False
    assert lib.calls[0]["word_timestamps"] is True


@pytest.mark.asyncio
async def test_cohere_backend_handles_empty_audio_without_calling_c(tmp_path: Path) -> None:
    wav = write_wav(tmp_path / "empty.wav", seconds=0.0)
    lib = FakeCohereLib()
    backend = CohereBackend(lib, 42, model_name=COHERE_2B)

    result = await backend.transcribe(wav)
    assert result.text == ""
    assert result.segments == []
    assert lib.calls == []


@pytest.mark.asyncio
async def test_cohere_backend_recovers_after_failed_call_and_closes_once(
    tmp_path: Path,
) -> None:
    wav = write_wav(tmp_path / "clip.wav", seconds=1.0)
    lib = FakeCohereLib()
    backend = CohereBackend(lib, 42, model_name=COHERE_2B)

    lib.fail_next = True
    with pytest.raises(RuntimeError, match="512-token limit"):
        await backend.transcribe(wav, transcript_mode="verbatim")

    # Context remains valid for subsequent requests.
    ok = await backend.transcribe(wav, transcript_mode="clean")
    assert ok.text == "hello world"

    backend.close()
    backend.close()
    assert lib.freed == [42]

    with pytest.raises(RuntimeError, match="closed"):
        await backend.transcribe(wav)


def test_load_cohere_backend_requires_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SIREN_COHERE_LIB", raising=False)
    with pytest.raises(RuntimeError, match="SIREN_COHERE_LIB"):
        load_cohere_backend(COHERE_2B)


def test_normalize_cohere_language() -> None:
    assert config.normalize_cohere_language(None) == "en"
    assert config.normalize_cohere_language("  ") == "en"
    assert config.normalize_cohere_language("English") == "en"
    assert config.normalize_cohere_language("AUTO") == "auto"
    assert config.normalize_cohere_language("it") == "it"
    with pytest.raises(ValueError, match="Unsupported language"):
        config.normalize_cohere_language("xx")


@pytest.mark.asyncio
async def test_models_endpoint_includes_cohere_and_close_on_unload() -> None:
    ids = {m.id for m in models.get_available_models()}
    assert COHERE_2B in ids
    assert COHERE_NANO in ids

    class TrackedBackend:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    old = TrackedBackend()
    ref = weakref.ref(old)
    models.current_backend = old  # type: ignore[assignment]
    del old

    alive_during_empty_cache: list[bool] = []

    def check_empty_cache() -> None:
        alive_during_empty_cache.append(ref() is not None)

    with patch("siren.models.torch.cuda.empty_cache", side_effect=check_empty_cache):
        models.unload_model()

    assert alive_during_empty_cache == [False]
    assert models.current_backend is None


@pytest.mark.asyncio
async def test_model_switch_releases_previous_backend_before_empty_cache_and_load() -> None:
    closed_events: list[str] = []

    class OldBackend:
        def close(self) -> None:
            closed_events.append("closed")

    class NewBackend:
        async def transcribe(self, path: str, **kwargs: object) -> TranscriptionResult:
            del path, kwargs
            return TranscriptionResult(text="", language="en", duration=1.5, segments=[])

    old = OldBackend()
    old_ref = weakref.ref(old)
    models.current_backend = old  # type: ignore[assignment]
    models.current_model_name = PARAKEET
    del old

    seen_alive: dict[str, bool] = {}

    def check_empty_cache() -> None:
        seen_alive["empty_cache"] = old_ref() is not None

    def check_load(model_name: str, *, request_id: str | None = None) -> NewBackend:
        del model_name, request_id
        seen_alive["load_backend"] = old_ref() is not None
        return NewBackend()

    with (
        patch("siren.models.torch.cuda.empty_cache", side_effect=check_empty_cache),
        patch("siren.models.load_backend", side_effect=check_load),
    ):
        loaded = await models.ensure_model_loaded(COHERE_2B)

    assert isinstance(loaded, NewBackend)
    assert closed_events == ["closed"]
    assert seen_alive == {"empty_cache": False, "load_backend": False}


@pytest.fixture
def cohere_harness(tmp_path: Path) -> Iterator[tuple[str, MagicMock, AsyncMock]]:
    wav = write_wav(tmp_path / "clip.wav", seconds=1.5, value=0)
    backend = MagicMock()
    backend.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            text="clean output",
            language="en",
            duration=1.5,
            segments=[TranscriptionSegment(id=0, start=0.0, end=1.5, text="clean output")],
        )
    )
    get_backend = AsyncMock(return_value=backend)
    save_upload = AsyncMock(return_value=wav)
    with (
        patch("siren.models.get_transcription_backend", get_backend),
        patch("siren.api.transcriptions.save_upload_file", save_upload),
        patch("siren.api.transcriptions.ensure_16k_wav", AsyncMock(return_value=wav)),
    ):
        yield wav, backend, save_upload


@pytest.mark.asyncio
async def test_api_validates_transcript_mode_and_cohere_language_before_upload(
    client: httpx.AsyncClient,
    cohere_harness: tuple[str, MagicMock, AsyncMock],
) -> None:
    _, _, save_upload = cohere_harness

    bad_mode = await client.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {TOKEN}"},
        files={"file": ("clip.wav", b"data", "audio/wav")},
        data={"model": COHERE_2B, "transcript_mode": "invalid"},
    )
    assert bad_mode.status_code == 400
    assert "Invalid transcript_mode" in bad_mode.json()["detail"]

    bad_lang = await client.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {TOKEN}"},
        files={"file": ("clip.wav", b"data", "audio/wav")},
        data={"model": COHERE_2B, "language": "klingon"},
    )
    assert bad_lang.status_code == 400
    assert "Unsupported language" in bad_lang.json()["detail"]
    save_upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_api_cohere_speech_gate_rejects_silence_by_default(
    client: httpx.AsyncClient,
    cohere_harness: tuple[str, MagicMock, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, backend, _ = cohere_harness
    monkeypatch.delenv("SIREN_COHERE_SPEECH_GATE", raising=False)

    gated = await client.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {TOKEN}"},
        files={"file": ("clip.wav", b"data", "audio/wav")},
        data={"model": COHERE_2B},
    )
    assert gated.status_code == 200
    assert gated.json() == {"text": ""}
    backend.transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_api_cohere_forwards_transcript_mode_when_gate_disabled(
    client: httpx.AsyncClient,
    cohere_harness: tuple[str, MagicMock, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, backend, _ = cohere_harness
    monkeypatch.setenv("SIREN_COHERE_SPEECH_GATE", "false")
    resp = await client.post(
        "/v1/audio/transcriptions",
        headers={"Authorization": f"Bearer {TOKEN}"},
        files={"file": ("clip.wav", b"data", "audio/wav")},
        data={"model": COHERE_2B, "transcript_mode": "verbatim"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"text": "clean output"}
    assert backend.transcribe.call_args.kwargs["transcript_mode"] == "verbatim"


@pytest.mark.asyncio
async def test_cohere_meeting_job_uses_verbatim_via_resident_backend(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SIREN_JOB_ASR_URL", "http://127.0.0.1:8301")
    chunk = tmp_path / "chunk-0.wav"
    chunk.write_bytes(b"test wave")
    seen_bodies: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        seen_bodies.append((await request.aread()).decode())
        return httpx.Response(
            200,
            json={
                "task": "transcribe",
                "text": "meeting words",
                "language": "en",
                "duration": 1.0,
                "segments": [
                    {
                        "id": 0,
                        "text": "meeting words",
                        "start": 0.1,
                        "end": 0.9,
                        "words": [
                            {"word": "meeting", "start": 0.1, "end": 0.4},
                            {"word": "words", "start": 0.5, "end": 0.9},
                        ],
                    }
                ],
            },
        )

    actual_client = httpx.AsyncClient
    monkeypatch.setattr(
        worker.httpx,
        "AsyncClient",
        lambda **kwargs: actual_client(transport=httpx.MockTransport(handle), **kwargs),
    )

    text, language, words = await worker._transcribe_chunks(
        [(chunk, 10.0)],
        model_name=COHERE_2B,
        language=None,
    )
    assert text == "meeting words"
    assert language == "en"
    assert [(w.word, w.start, w.end) for w in words] == [
        ("meeting", 10.1, 10.4),
        ("words", 10.5, 10.9),
    ]
    assert len(seen_bodies) == 1
    assert 'name="transcript_mode"' in seen_bodies[0]
    assert "verbatim" in seen_bodies[0]


@pytest.mark.asyncio
async def test_jobs_api_rejects_unsupported_cohere_language(
    client: httpx.AsyncClient,
) -> None:
    resp = await client.post(
        "/v1/jobs/transcripts",
        headers={"Authorization": f"Bearer {TOKEN}"},
        files={"file": ("meeting.wav", b"data", "audio/wav")},
        data={"model": COHERE_2B, "language": "xx"},
    )
    assert resp.status_code == 400
    assert "Unsupported language" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_parakeet_and_whisper_ignore_transcript_mode(
    client: httpx.AsyncClient,
    cohere_harness: tuple[str, MagicMock, AsyncMock],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("SIREN_PARAKEET_SPEECH_GATE", "false")
    with caplog.at_level(logging.INFO):
        resp = await client.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {TOKEN}"},
            files={"file": ("clip.wav", b"data", "audio/wav")},
            data={"model": PARAKEET, "transcript_mode": "verbatim"},
        )
    assert resp.status_code == 200
