import json
import logging
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
import pytest_asyncio

from siren import config, models
from siren.backends.cohere import CohereBackend
from siren.backends.parakeet import BoostingDecoder, ParakeetBackend
from siren.backends.whisper import WhisperBackend
from siren.canonicalize import PhoneticCanon, canonicalize_result, canonicalize_text
from siren.jobs import worker
from siren.jobs.resident import ResidentBackend
from siren.schemas import (
    DiarizationTurn,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
)
from siren.server import app

TOKEN = "dev_token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
COHERE_2B = "CohereLabs/cohere-transcribe-2.0"
PARAKEET = "nvidia/parakeet-tdt-0.6b-v2"

GLOSSARY = [
    "Claude",
    "Claude Code",
    "Codex",
    "OpenCode",
    "CodeRabbit",
    "T3 Code",
    "Niri",
    "Hyprland",
    "Omarchy",
    "Ghostty",
    "Tailscale",
    "agenix",
    "Stillsuit",
    "PageBin",
    "Hark",
    "Jacurutu",
    "Jupyter",
    "Vaultwarden",
    "Bitbucket",
    "Moberg",
    "qEEG",
    "CNSUtils",
    "E-BOOST",
    "PRECICECAP",
    "TrackTBI",
    "IntelliVue",
    "Masimo",
    "Zujun",
    "Ribal",
    "Arpit",
    "Hruday",
    "Sai",
    "Atuin",
]


def _write_wav(path: Path, seconds: float = 1.0, *, value: int = 1000) -> str:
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


# --- Tier 0: Exact / plural / casing / hyphen / multi-word ---


def test_exact_tier_canonicalizes_camelcase_hyphens_allcaps_and_plurals() -> None:
    canon = PhoneticCanon(GLOSSARY)

    text = (
        "We ran open code, code rabbit, and t3 code on e boost and qeeg data "
        "in cns utils, then checked page bins and still suits."
    )
    updated, edits = canon.canonicalize_with_edits(text)
    assert updated == (
        "We ran OpenCode, CodeRabbit, and T3 Code on E-BOOST and qEEG data "
        "in CNSUtils, then checked PageBins and Stillsuits."
    )
    assert all(edit.tier == "exact" for edit in edits)
    assert len(edits) == 8


def test_exact_tier_preserves_possessives_and_skips_already_canonical() -> None:
    canon = PhoneticCanon(["Claude", "E-BOOST", "CNSUtils"])
    updated, edits = canon.canonicalize_with_edits("check claude's e-boost's and CNSUtils")
    assert updated == "check Claude's E-BOOST's and CNSUtils"
    assert [(e.orig, e.repl, e.tier) for e in edits] == [
        ("claude", "Claude", "exact"),
        ("e-boost", "E-BOOST", "exact"),
    ]


def test_exact_tier_longest_term_protects_nested_shorter_term() -> None:
    canon = PhoneticCanon(["Claude Code", "code"])
    updated, edits = canon.canonicalize_with_edits("Use claude code and some CODE")
    assert updated == "Use Claude Code and some code"
    assert [(e.orig, e.repl) for e in edits] == [
        ("claude code", "Claude Code"),
        ("CODE", "code"),
    ]


# --- Tier 1 & Tier 2: Phonetic + OOV rewrites ---


@pytest.mark.parametrize(
    ("raw", "expected", "expected_tier"),
    [
        ("open Ghosty terminal", "open Ghostty terminal", "phonetic1"),
        ("running on Hyperland", "running on Hyprland", "phonetic1"),
        ("check IntelliView monitor", "check IntelliVue monitor", "phonetic1"),
        ("read Massimo sensor", "read Masimo sensor", "phonetic1"),
        ("ssh into Jackurutu", "ssh into Jacurutu", "phonetic1"),
        ("ask Zujin about it", "ask Zujun about it", "phonetic1"),
        ("use cloud code now", "use Claude Code now", "phonetic_mw"),
        ("check precise cap trial", "check PRECICECAP trial", "phonetic_mw"),
        ("email Morberg team", "email Moberg team", "oov_fuzzy"),
        ("try Amarchi linux", "try Omarchy linux", "oov_fuzzy"),
        ("upload to PageMan", "upload to PageBin", "oov_fuzzy"),
    ],
)
def test_phonetic_and_oov_rewrites(
    raw: str, expected: str, expected_tier: str
) -> None:
    canon = PhoneticCanon(GLOSSARY)
    updated, edits = canon.canonicalize_with_edits(raw)
    assert updated == expected
    assert len(edits) == 1
    assert edits[0].tier == expected_tier


# --- Protection rules: common words, 2-word cap, boundary words, exact spans ---


@pytest.mark.parametrize(
    "sentence",
    [
        "The cloud is dark over the park and I sigh.",
        "Write clean code in the cloud.",
        "Keep it on my Tailnet.",
        "I still use it every day.",
        "Claude Code I think is great.",
        "OpenCode I already installed.",
        "Tailscale is already running on the Tailnet.",
    ],
)
def test_common_word_boundary_and_two_word_cap_protection(sentence: str) -> None:
    canon = PhoneticCanon(GLOSSARY)
    updated, edits = canon.canonicalize_with_edits(sentence)
    assert updated == sentence
    assert edits == []


def test_boundary_word_protection_rewrites_pair_without_swallowing_trailing_word() -> None:
    canon = PhoneticCanon(GLOSSARY)
    updated, edits = canon.canonicalize_with_edits("cloud code I think works")
    assert updated == "Claude Code I think works"
    assert [(e.orig, e.repl, e.tier) for e in edits] == [
        ("cloud code", "Claude Code", "phonetic_mw")
    ]


def test_exact_canonical_multiword_span_is_protected_in_phonetic_pass() -> None:
    # Even without "Claude" alone in the glossary, "Code" inside exact "Claude Code"
    # must not be modified or merged with a following token.
    canon = PhoneticCanon(["Claude Code", "CodeRabbit"])
    updated, edits = canon.canonicalize_with_edits("Claude Code I saw it")
    assert updated == "Claude Code I saw it"
    assert edits == []


def test_empty_vocabulary_and_punctuation_only_terms_are_noops() -> None:
    text = "cloud code and still suit"
    assert canonicalize_text(text, []) == (text, [])
    assert canonicalize_text(text, ["---", "!!!"]) == (text, [])


def test_canonicalization_is_idempotent() -> None:
    canon = PhoneticCanon(GLOSSARY)
    sample = "Run cloud code on Hyperland with e boost, Ghosty, and Morberg."
    once = canon.canonicalize(sample)
    twice, second_edits = canon.canonicalize_with_edits(once)
    assert twice == once
    assert second_edits == []


def test_boundary_punctuation_terms_do_not_duplicate_across_passes() -> None:
    canon = PhoneticCanon([".NET", "C++", "@Ghostty"])

    already_exact = "I use .NET, C++, and @Ghostty daily."
    assert canon.canonicalize_with_edits(already_exact) == (already_exact, [])

    once = canon.canonicalize("I use .net, c++, and @Ghosty daily.")
    assert once == "I use .NET, C++, and @Ghostty daily."
    twice, second_edits = canon.canonicalize_with_edits(once)
    assert twice == once
    assert second_edits == []


def test_canonicalize_result_updates_text_and_segments_preserving_words() -> None:
    words = [
        TranscriptionWord(start=0.1, end=0.4, word="cloud"),
        TranscriptionWord(start=0.5, end=0.8, word="code"),
    ]
    result = TranscriptionResult(
        text="cloud code on Ghosty",
        language="en",
        duration=2.0,
        segments=[
            TranscriptionSegment(
                id=0,
                start=0.1,
                end=0.8,
                text="cloud code",
                words=words,
            ),
            TranscriptionSegment(
                id=1,
                start=1.0,
                end=1.8,
                text="on Ghosty",
                words=None,
            ),
        ],
    )
    updated, edits = canonicalize_result(result, GLOSSARY)
    assert updated.text == "Claude Code on Ghostty"
    assert [s.text for s in updated.segments] == ["Claude Code", "on Ghostty"]
    assert updated.segments[0].words == words
    assert len(edits) == 2


# --- Config default vocabulary resolution ---


@pytest.mark.parametrize(
    ("env", "expected_default", "expected_parakeet"),
    [
        ({}, [], []),
        ({"SIREN_DEFAULT_VOCABULARY": '["Stillsuit", "Niri"]'}, ["Stillsuit", "Niri"], ["Stillsuit", "Niri"]),
        ({"SIREN_DEFAULT_VOCABULARY": "[]", "SIREN_PARAKEET_CLAUDE_HINT": "true"}, [], []),
        ({"SIREN_PARAKEET_BOOST_TERMS": '["tmux"]'}, ["tmux"], ["tmux"]),
        (
            {
                "SIREN_DEFAULT_VOCABULARY": '["Stillsuit"]',
                "SIREN_PARAKEET_BOOST_TERMS": '["tmux"]',
            },
            ["Stillsuit"],
            ["tmux"],
        ),
    ],
)
def test_default_vocabulary_precedence(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    expected_default: list[str],
    expected_parakeet: list[str],
) -> None:
    for var in ("SIREN_DEFAULT_VOCABULARY", "SIREN_PARAKEET_BOOST_TERMS", "SIREN_PARAKEET_CLAUDE_HINT"):
        monkeypatch.delenv(var, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert config.default_vocabulary() == expected_default
    assert config.parakeet_default_vocabulary() == expected_parakeet


def test_resolve_vocabulary_empty_list_opts_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SIREN_DEFAULT_VOCABULARY", '["Stillsuit"]')
    assert config.resolve_vocabulary(None) == ["Stillsuit"]
    assert config.resolve_vocabulary([]) == []
    assert config.resolve_vocabulary(["Niri"]) == ["Niri"]


# --- Backend integration tests ---


class _FakeCohereLib:
    def __init__(self, text: str, words: list[TranscriptionWord] | None = None) -> None:
        self.text = text
        self.words = words or []

    def backend(self) -> str:
        return "CUDA"

    def variant(self, ctx: int) -> str:
        del ctx
        return "cohere-transcribe-2.0"

    def free(self, ctx: int) -> None:
        del ctx

    def transcribe(
        self,
        ctx: int,
        pcm: np.ndarray,
        *,
        language: str | None,
        clean: bool,
        word_timestamps: bool,
    ) -> tuple[str, list[TranscriptionWord], dict[str, float | int]]:
        del ctx, language, clean
        return (
            self.text,
            list(self.words) if word_timestamps else [],
            {
                "audio_sec": pcm.size / 16000.0,
                "encode_ms": 5.0,
                "decode_ms": 4.0,
                "tokens": 4,
                "segments": 1,
            },
        )


@pytest.mark.asyncio
async def test_cohere_backend_canonicalizes_and_logs_vocab_edits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("SIREN_DEFAULT_VOCABULARY", '["Stillsuit", "Claude Code"]')
    wav = _write_wav(tmp_path / "clip.wav")
    words = [
        TranscriptionWord(start=0.1, end=0.3, word="cloud"),
        TranscriptionWord(start=0.35, end=0.6, word="code"),
        TranscriptionWord(start=1.5, end=1.7, word="still"),
        TranscriptionWord(start=1.75, end=1.95, word="suit"),
    ]
    backend = CohereBackend(
        _FakeCohereLib("cloud code still suit", words=words),
        42,
        model_name=COHERE_2B,
    )

    with caplog.at_level(logging.INFO):
        # Default vocabulary applies when vocabulary=None.
        res_default = await backend.transcribe(wav, word_timestamps=True)
        # Explicit empty list opts out.
        res_optout = await backend.transcribe(wav, vocabulary=[])
        # Explicit per-request vocabulary overrides default.
        res_override = await backend.transcribe(wav, vocabulary=["Ghostty"])

    assert res_default.text == "Claude Code Stillsuit"
    assert [s.text for s in res_default.segments] == ["Claude Code", "Stillsuit"]
    assert [w.word for s in res_default.segments for w in (s.words or [])] == [
        "cloud",
        "code",
        "still",
        "suit",
    ]
    assert res_optout.text == "cloud code still suit"
    assert res_override.text == "cloud code still suit"
    assert "vocabulary_ignored" not in caplog.text
    assert '"vocab_edits": 2' in caplog.text
    assert '"vocab_terms": 2' in caplog.text


@pytest.mark.asyncio
async def test_whisper_backend_canonicalizes_and_omits_vocabulary_ignored(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = MagicMock()
    raw_seg = SimpleNamespace(start=0.0, end=1.2, text=" open Ghosty on Hyperland", words=None)
    model.transcribe.side_effect = lambda *_args, **_kwargs: (
        iter([raw_seg]),
        SimpleNamespace(language="en", duration=1.2),
    )
    backend = WhisperBackend(model)

    with caplog.at_level(logging.INFO):
        res = await backend.transcribe("clip.wav", vocabulary=["Ghostty", "Hyprland"])
        res_optout = await backend.transcribe("clip.wav", vocabulary=[])

    assert res.text == "open Ghostty on Hyprland"
    assert res.segments[0].text == "open Ghostty on Hyprland"
    assert res_optout.text == "open Ghosty on Hyperland"
    assert "vocabulary_ignored" not in caplog.text
    assert '"vocab_edits": 2' in caplog.text


@pytest.mark.asyncio
async def test_parakeet_non_boosting_backend_canonicalizes_without_vocabulary_ignored(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    wav = _write_wav(tmp_path / "clip.wav")
    model = MagicMock()
    model.transcribe.return_value = [
        SimpleNamespace(
            text="check e boost and Ghosty",
            timestamp={"segment": [{"start": 0.0, "end": 1.0, "segment": "check e boost and Ghosty"}]},
        )
    ]
    backend = ParakeetBackend(model, decoder=None)

    with caplog.at_level(logging.INFO):
        res = await backend.transcribe(wav, vocabulary=["E-BOOST", "Ghostty"])
        res_optout = await backend.transcribe(wav, vocabulary=[])

    assert res.text == "check E-BOOST and Ghostty"
    assert res.segments[0].text == "check E-BOOST and Ghostty"
    assert res_optout.text == "check e boost and Ghosty"
    assert "vocabulary_ignored" not in caplog.text
    assert '"vocab_edits": 2' in caplog.text


@pytest.mark.asyncio
async def test_parakeet_boosting_backend_uses_decoder_defaults_and_opt_out(
    tmp_path: Path,
) -> None:
    from omegaconf import OmegaConf, open_dict

    wav = _write_wav(tmp_path / "clip.wav")

    class FakeBoostModel:
        def __init__(self) -> None:
            self.cfg = OmegaConf.create({"decoding": {"durations": [0, 1, 2, 3, 4]}})
            self.joint = SimpleNamespace(fuse_loss_wer=False, temperature=1.0)
            self.decoding = SimpleNamespace(terms=None)
            self.wer = SimpleNamespace(decoding=self.decoding)
            self.loss = None

        def change_decoding_strategy(self, cfg: object, verbose: bool = True) -> None:
            del verbose
            with open_dict(self.cfg.decoding):
                self.cfg.decoding = cfg

        def transcribe(self, paths: list[str], **kwargs: object) -> list[object]:
            del paths, kwargs
            return [SimpleNamespace(text="run still suit", timestamp={})]

    model = FakeBoostModel()
    decoder = BoostingDecoder(
        model,
        default_terms=["Stillsuit"],
        params=config.BoostingParams(),
    )
    backend = ParakeetBackend(model, decoder=decoder)

    assert (await backend.transcribe(wav)).text == "run Stillsuit"
    assert (await backend.transcribe(wav, vocabulary=[])).text == "run still suit"


# --- API & durable jobs integration ---


@pytest.mark.asyncio
async def test_api_pause_segmentation_canonicalizes_rebuilt_segments(
    client: httpx.AsyncClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIREN_PARAKEET_SPEECH_GATE", "false")
    wav = _write_wav(tmp_path / "clip.wav")
    words = [
        TranscriptionWord(start=0.1, end=0.3, word="cloud"),
        TranscriptionWord(start=0.35, end=0.6, word="code"),
        TranscriptionWord(start=1.5, end=1.7, word="Ghosty"),
    ]
    backend = MagicMock()
    backend.decoder = None
    backend.transcribe = AsyncMock(
        return_value=TranscriptionResult(
            text="Claude Code Ghostty",
            language="en",
            duration=2.0,
            segments=[
                TranscriptionSegment(
                    id=0,
                    start=0.1,
                    end=1.7,
                    text="Claude Code Ghostty",
                    words=words,
                )
            ],
        )
    )
    with (
        patch("siren.models.get_transcription_backend", AsyncMock(return_value=backend)),
        patch("siren.api.transcriptions.save_upload_file", AsyncMock(return_value=wav)),
        patch("siren.api.transcriptions.ensure_16k_wav", AsyncMock(return_value=wav)),
    ):
        resp = await client.post(
            "/v1/audio/transcriptions",
            headers=AUTH,
            files={"file": ("clip.wav", b"data", "audio/wav")},
            data={
                "model": PARAKEET,
                "response_format": "verbose_json",
                "segmentation": "pause",
                "vocabulary": '["Claude Code", "Ghostty"]',
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert [seg["text"] for seg in body["segments"]] == ["Claude Code", "Ghostty"]


@pytest.mark.asyncio
async def test_jobs_api_validates_and_forwards_vocabulary(
    client: httpx.AsyncClient,
) -> None:
    bad = await client.post(
        "/v1/jobs/transcripts",
        headers=AUTH,
        files={"file": ("meeting.wav", b"audio", "audio/wav")},
        data={"model": COHERE_2B, "vocabulary": "not-json"},
    )
    assert bad.status_code == 400
    assert "Invalid vocabulary" in bad.json()["detail"]

    with (
        patch(
            "siren.api.jobs.models.resolve_transcription_model_name",
            return_value=COHERE_2B,
        ),
        patch(
            "siren.api.jobs.job_runner.enqueue",
            AsyncMock(return_value=("job_" + "a" * 32, 1)),
        ) as enqueue,
    ):
        ok = await client.post(
            "/v1/jobs/transcripts",
            headers=AUTH,
            files={"file": ("meeting.wav", b"audio", "audio/wav")},
            data={"model": COHERE_2B, "vocabulary": '["Stillsuit", "stillsuit"]'},
        )
    assert ok.status_code == 202
    assert enqueue.await_args is not None
    assert enqueue.await_args.kwargs["vocabulary"] == ["Stillsuit"]


@pytest.mark.asyncio
async def test_resident_backend_forwards_vocabulary_when_provided(tmp_path: Path) -> None:
    wav = tmp_path / "chunk.wav"
    wav.write_bytes(b"audio")
    seen: list[str] = []

    async def handle(request: httpx.Request) -> httpx.Response:
        seen.append((await request.aread()).decode())
        return httpx.Response(
            200,
            json={
                "task": "transcribe",
                "text": "Stillsuit",
                "language": "en",
                "duration": 1.0,
                "segments": [],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http_client:
        resident = ResidentBackend(http_client, "http://127.0.0.1:8301", COHERE_2B)
        await resident.transcribe(str(wav), vocabulary=["Stillsuit"])
        await resident.transcribe(str(wav), vocabulary=[])
        await resident.transcribe(str(wav))

    assert 'name="vocabulary"' in seen[0] and '["Stillsuit"]' in seen[0]
    assert 'name="vocabulary"' in seen[1] and "[]" in seen[1]
    assert 'name="vocabulary"' not in seen[2]


def test_job_worker_pipeline_canonicalizes_text_and_aligned_segments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / "input.wav").write_bytes(b"fake")
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "job_" + "b" * 32,
                "input_file": "input.wav",
                "model": COHERE_2B,
                "language": "en",
                "vocabulary": ["Claude Code", "Ghostty"],
            }
        )
    )

    monkeypatch.setattr(worker.torch.cuda, "set_per_process_memory_fraction", lambda _f: None)
    monkeypatch.setattr(worker, "_convert_to_wav", lambda _src, dst: dst.write_bytes(b"wav"))
    monkeypatch.setattr(worker, "get_wav_info", lambda _p: {"audio_duration_sec": 2.0})
    monkeypatch.setattr(worker, "_detect_silences", lambda _p, _d: [])
    monkeypatch.setattr(worker, "_split_wav", lambda _w, _s, _c, _d: [(tmp_path / "c0.wav", 0.0)])

    async def fake_transcribe_chunks(
        chunks: object,
        *,
        model_name: str,
        language: str | None,
        vocabulary: object = None,
    ) -> tuple[str, str, list[TranscriptionWord]]:
        del chunks, model_name, language
        assert vocabulary == ["Claude Code", "Ghostty"]
        return (
            "cloud code on Ghosty",
            "en",
            [
                TranscriptionWord(start=0.1, end=0.3, word="cloud"),
                TranscriptionWord(start=0.35, end=0.6, word="code"),
                TranscriptionWord(start=0.65, end=0.8, word="on"),
                TranscriptionWord(start=0.85, end=1.1, word="Ghosty"),
            ],
        )

    monkeypatch.setattr(worker, "_transcribe_chunks", fake_transcribe_chunks)
    monkeypatch.setattr(
        worker,
        "_diarize",
        lambda _w: ("sortformer", [DiarizationTurn(start=0.0, end=2.0, speaker="SPEAKER_00")]),
    )

    payload = worker.run_pipeline(job_dir)
    assert payload["text"] == "Claude Code on Ghostty"
    segments = payload["segments"]
    assert isinstance(segments, list)
    assert segments[0]["text"] == "Claude Code on Ghostty"


def test_job_worker_pipeline_respects_empty_vocabulary_opt_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIREN_DEFAULT_VOCABULARY", '["Claude Code", "Ghostty"]')
    job_dir = tmp_path / "job-optout"
    job_dir.mkdir()
    (job_dir / "input.wav").write_bytes(b"fake")
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "job_" + "c" * 32,
                "input_file": "input.wav",
                "model": COHERE_2B,
                "language": "en",
                "vocabulary": [],
            }
        )
    )

    monkeypatch.setattr(worker.torch.cuda, "set_per_process_memory_fraction", lambda _f: None)
    monkeypatch.setattr(worker, "_convert_to_wav", lambda _src, dst: dst.write_bytes(b"wav"))
    monkeypatch.setattr(worker, "get_wav_info", lambda _p: {"audio_duration_sec": 2.0})
    monkeypatch.setattr(worker, "_detect_silences", lambda _p, _d: [])
    monkeypatch.setattr(worker, "_split_wav", lambda _w, _s, _c, _d: [(tmp_path / "c0.wav", 0.0)])

    async def fake_transcribe_chunks(
        chunks: object,
        *,
        model_name: str,
        language: str | None,
        vocabulary: object = None,
    ) -> tuple[str, str, list[TranscriptionWord]]:
        del chunks, model_name, language
        assert vocabulary == []
        return (
            "cloud code on Ghosty",
            "en",
            [
                TranscriptionWord(start=0.1, end=0.3, word="cloud"),
                TranscriptionWord(start=0.35, end=0.6, word="code"),
                TranscriptionWord(start=0.65, end=0.8, word="on"),
                TranscriptionWord(start=0.85, end=1.1, word="Ghosty"),
            ],
        )

    monkeypatch.setattr(worker, "_transcribe_chunks", fake_transcribe_chunks)
    monkeypatch.setattr(
        worker,
        "_diarize",
        lambda _w: ("sortformer", [DiarizationTurn(start=0.0, end=2.0, speaker="SPEAKER_00")]),
    )

    payload = worker.run_pipeline(job_dir)
    assert payload["text"] == "cloud code on Ghosty"
    segments = payload["segments"]
    assert isinstance(segments, list)
    assert segments[0]["text"] == "cloud code on Ghosty"


def test_job_worker_pipeline_uses_parakeet_default_for_boosting_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIREN_DEFAULT_VOCABULARY", '["Stillsuit"]')
    monkeypatch.setenv("SIREN_PARAKEET_BOOST_TERMS", '["Ghostty"]')
    job_dir = tmp_path / "job-parakeet-default"
    job_dir.mkdir()
    (job_dir / "input.wav").write_bytes(b"fake")
    (job_dir / "job.json").write_text(
        json.dumps(
            {
                "id": "job_" + "d" * 32,
                "input_file": "input.wav",
                "model": PARAKEET,
                "language": "en",
            }
        )
    )

    monkeypatch.setattr(worker.torch.cuda, "set_per_process_memory_fraction", lambda _f: None)
    monkeypatch.setattr(worker, "_convert_to_wav", lambda _src, dst: dst.write_bytes(b"wav"))
    monkeypatch.setattr(worker, "get_wav_info", lambda _p: {"audio_duration_sec": 2.0})
    monkeypatch.setattr(worker, "_detect_silences", lambda _p, _d: [])
    monkeypatch.setattr(worker, "_split_wav", lambda _w, _s, _c, _d: [(tmp_path / "c0.wav", 0.0)])

    async def fake_transcribe_chunks(
        chunks: object,
        *,
        model_name: str,
        language: str | None,
        vocabulary: object = None,
    ) -> tuple[str, str, list[TranscriptionWord]]:
        del chunks, model_name, language
        assert vocabulary is None
        return (
            "run Ghostty",
            "en",
            [
                TranscriptionWord(start=0.1, end=0.3, word="run"),
                TranscriptionWord(start=0.35, end=0.7, word="Ghosty"),
            ],
        )

    monkeypatch.setattr(worker, "_transcribe_chunks", fake_transcribe_chunks)
    monkeypatch.setattr(
        worker,
        "_diarize",
        lambda _w: ("sortformer", [DiarizationTurn(start=0.0, end=2.0, speaker="SPEAKER_00")]),
    )

    payload = worker.run_pipeline(job_dir)
    assert payload["text"] == "run Ghostty"
    segments = payload["segments"]
    assert isinstance(segments, list)
    assert segments[0]["text"] == "run Ghostty"


@pytest.mark.asyncio
async def test_preview_endpoint_canonicalizes_with_cohere_backend(
    client: httpx.AsyncClient,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SIREN_COHERE_SPEECH_GATE", "false")
    wav = _write_wav(tmp_path / "preview.wav", seconds=1.5)
    backend = CohereBackend(_FakeCohereLib("check still suit and Ghosty"), 42, model_name=COHERE_2B)
    models.current_backend = backend
    models.current_model_name = COHERE_2B
    models.model_load_error = None

    with (
        patch("siren.api.transcriptions.save_upload_file", AsyncMock(return_value=wav)),
        patch("siren.api.transcriptions.ensure_16k_wav", AsyncMock(return_value=wav)),
    ):
        resp = await client.post(
            "/v1/audio/transcriptions/preview",
            headers=AUTH,
            files={"file": ("clip.wav", b"data", "audio/wav")},
            data={
                "model": COHERE_2B,
                "seq": "1",
                "vocabulary": '["Stillsuit", "Ghostty"]',
            },
        )
    assert resp.status_code == 200
    assert resp.json()["text"] == "check Stillsuit and Ghostty"
