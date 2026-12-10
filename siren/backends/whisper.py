import logging
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from numpy.typing import NDArray

from siren import config
from siren.backends.speech_gate import has_speech
from siren.canonicalize import canonicalize_result
from siren.concurrency import run_in_worker_thread
from siren.logging_utils import log_event
from siren.schemas import (
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
)


async def process_whisper_transcription(
    audio_path: str,
    model: WhisperModel,
    language: str | None = None,
    *,
    word_timestamps: bool = False,
) -> TranscriptionResult:
    def transcribe() -> tuple[list[Any], Any]:
        resolved_language = language or "en"
        kwargs: dict[str, Any] = {
            "language": resolved_language,
            "beam_size": 1,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "vad_filter": False,
            "initial_prompt": (
                config.WHISPER_INITIAL_PROMPT if resolved_language == "en" else None
            ),
        }
        if word_timestamps:
            kwargs["word_timestamps"] = True
        audio: str | NDArray[np.float32] = audio_path
        if config.whisper_speech_gate_enabled():
            audio = decode_audio(audio_path, sampling_rate=16000)
            if not has_speech(audio):
                return [], SimpleNamespace(
                    language=resolved_language, duration=len(audio) / 16000
                )
        raw_segments, info = model.transcribe(audio, **kwargs)
        return list(raw_segments), info

    raw_segments, info = await run_in_worker_thread(transcribe)
    segments: list[TranscriptionSegment] = []
    for segment in raw_segments:
        text = segment.text.strip()
        if text:
            words = None
            if word_timestamps:
                words = sorted(
                    [
                        TranscriptionWord(
                            start=float(word.start),
                            end=float(word.end),
                            word=str(word.word).strip(),
                        )
                        for word in (segment.words or [])
                    ],
                    key=lambda word: word.start,
                )
            segments.append(
                TranscriptionSegment(
                    id=len(segments),
                    start=float(segment.start),
                    end=float(segment.end),
                    text=text,
                    words=words,
                )
            )
    return TranscriptionResult(
        text=" ".join(segment.text for segment in segments),
        language=str(getattr(info, "language", language or "unknown")),
        duration=float(
            getattr(info, "duration", segments[-1].end if segments else 0.0)
        ),
        segments=segments,
    )


class WhisperBackend:
    def __init__(self, model: WhisperModel) -> None:
        self.model = model

    async def transcribe(
        self,
        audio_path: str,
        *,
        language: str | None = None,
        word_timestamps: bool = False,
        request_id: str | None = None,
        vocabulary: Sequence[str] | None = None,
        transcript_mode: str | None = None,
    ) -> TranscriptionResult:
        if transcript_mode is not None:
            log_event(
                logging.INFO,
                "transcript_mode_ignored",
                request_id=request_id,
                reason="model does not support transcript_mode",
            )
        active_vocabulary = config.resolve_vocabulary(vocabulary)
        result = await process_whisper_transcription(
            audio_path,
            self.model,
            language,
            word_timestamps=word_timestamps,
        )
        result, vocab_edits = canonicalize_result(result, active_vocabulary)
        log_event(
            logging.INFO,
            "whisper_transcribe",
            request_id=request_id,
            vocab_terms=len(active_vocabulary),
            vocab_edits=len(vocab_edits),
        )
        return result
