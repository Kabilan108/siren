import asyncio
import contextlib
import logging
import time
import uuid
import wave
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import JSONResponse

from siren import config, models
from siren.api.auth import verify_token
from siren.audio import ensure_16k_wav, get_wav_info, save_upload_file
from siren.backends.base import TranscriptionBackend
from siren.backends.speech_gate import file_has_speech
from siren.canonicalize import canonicalize_text
from siren.concurrency import run_in_worker_thread
from siren.logging_utils import log_event
from siren.scheduling import PreviewRejectedError, Priority
from siren.schemas import (
    PreviewTranscriptionResponse,
    TranscriptionResponse,
    TranscriptionResult,
    VerboseTranscriptionResponse,
)
from siren.segmentation import segment_words
from siren.vocabulary import MAX_TERM_CHARS, MAX_TERMS, parse_vocabulary

router = APIRouter()

MAX_PREVIEW_SECONDS = 20.0
MAX_PREVIEW_WAV_OVERHEAD_BYTES = 4096
CLIENT_CLOSED_REQUEST = 499


def _speech_gate_enabled(target_model: str) -> bool:
    return (
        models.is_parakeet_model(target_model)
        and config.parakeet_speech_gate_enabled()
    ) or (
        models.is_cohere_model(target_model)
        and config.cohere_speech_gate_enabled()
    )


async def _speech_gate_rejects(audio_path: str, *, request_id: str) -> tuple[bool, int]:
    """Return (no speech found, gate ms). A failing check lets the request through."""
    start = time.perf_counter()
    try:
        speech = await run_in_worker_thread(file_has_speech, audio_path)
    except Exception as exc:
        log_event(
            logging.WARNING,
            "speech_gate_failed",
            request_id=request_id,
            error=str(exc),
        )
        speech = True
    gate_ms = int((time.perf_counter() - start) * 1000)
    if not speech:
        log_event(
            logging.INFO,
            "transcribe_gated",
            request_id=request_id,
            gate_ms=gate_ms,
        )
    return not speech, gate_ms


@router.post(
    "/v1/audio/transcriptions",
    response_model=VerboseTranscriptionResponse | TranscriptionResponse,
    response_model_exclude_none=True,
    dependencies=[Depends(verify_token)],
)
async def transcribe_audio(
    file: UploadFile = File(...),
    model: str | None = Form(
        None,
        description="ID of the model to use. Supports Whisper models and Parakeet models (e.g., nvidia/parakeet-tdt-0.6b-v2).",
    ),
    language: str | None = Form(
        None,
        description="The language of the input audio. Supplying the input language in ISO-639-1 format will improve accuracy and latency. Note: Parakeet models only support English.",
    ),
    response_format: str = Form(
        "json",
        description="Response shape: json for text only, or verbose_json for timestamped segments.",
    ),
    timestamp_granularities: list[str] | None = Form(
        None,
        alias="timestamp_granularities[]",
        description="Timestamp granularities to populate for verbose_json responses. Supported timestamp_granularities[] values: word and segment.",
    ),
    segmentation: str = Form(
        "native",
        description="Segment construction mode. Supported segmentation values: native (backend-native segments) and pause (word-driven Parakeet segments).",
    ),
    vocabulary: str | None = Form(
        None,
        description=(
            "JSON array of glossary terms for phonetic canonicalization across all models "
            "(and GPU boosting for nvidia/parakeet-tdt-0.6b-v2), "
            f"at most {MAX_TERMS} terms of 1-{MAX_TERM_CHARS} characters. "
            "Omit it to use the server default; [] disables canonicalization and boosting."
        ),
    ),
    transcript_mode: str | None = Form(
        None,
        description=(
            "Transcript style for Cohere Transcribe 2 models: 'clean' (default "
            "for interactive dictation; omits fillers and false starts) or "
            "'verbatim' (keeps fillers and repetitions). Other models ignore it."
        ),
    ),
) -> VerboseTranscriptionResponse | TranscriptionResponse:
    original_path: str | None = None
    converted_path: str | None = None
    request_id = uuid.uuid4().hex
    request_start = time.perf_counter()
    try:
        if segmentation not in {"native", "pause"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid segmentation: '{segmentation}'. Supported values: 'native', 'pause'.",
            )
        if segmentation == "pause" and response_format != "verbose_json":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="segmentation=pause requires response_format=verbose_json.",
            )
        if timestamp_granularities:
            unknown = set(timestamp_granularities) - {"word", "segment"}
            if unknown:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid timestamp_granularities: {sorted(unknown)}. Supported values: 'word', 'segment'.",
                )
            if response_format != "verbose_json":
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="timestamp_granularities requires response_format=verbose_json.",
                )
        if (
            transcript_mode is not None
            and transcript_mode not in config.COHERE_TRANSCRIPT_MODES
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Invalid transcript_mode: '{transcript_mode}'. "
                    "Supported values: 'clean', 'verbatim'."
                ),
            )
        boost_terms: list[str] | None = None
        if vocabulary is not None:
            try:
                boost_terms = parse_vocabulary(vocabulary)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid vocabulary: {exc}",
                )
        return_word_timestamps = (
            timestamp_granularities is not None
            and "word" in timestamp_granularities
        )
        word_timestamps = return_word_timestamps or segmentation == "pause"
        target_model = models.resolve_transcription_model_name(model)
        if models.is_cohere_model(target_model):
            try:
                config.normalize_cohere_language(language)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                )
        if segmentation == "pause" and not models.is_parakeet_model(target_model):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="segmentation=pause is currently supported only for Parakeet models",
            )

        original_path = await save_upload_file(file, request_id=request_id)
        audio_path = await ensure_16k_wav(original_path, request_id=request_id)
        if audio_path != original_path:
            converted_path = audio_path
        audio_size = Path(original_path).stat().st_size
        audio_info = get_wav_info(audio_path, request_id=request_id)
        log_event(
            logging.INFO,
            "transcribe_request",
            request_id=request_id,
            model=target_model,
            language=language,
            filename=file.filename,
            audio_bytes=audio_size,
            word_timestamps=word_timestamps,
            segmentation=segmentation,
            vocabulary_terms=None if boost_terms is None else len(boost_terms),
            **audio_info,
        )

        gated = False
        gate_ms: int | None = None
        backend: TranscriptionBackend | None = None
        if _speech_gate_enabled(target_model):
            # Silero runs on the CPU, so the gate stays outside the GPU semaphore.
            gated, gate_ms = await _speech_gate_rejects(audio_path, request_id=request_id)
        if gated:
            gated_language = (
                config.normalize_cohere_language(language)
                if models.is_cohere_model(target_model)
                else "en"
            )
            result = TranscriptionResult(
                text="",
                language=gated_language,
                duration=float(audio_info.get("audio_duration_sec", 0.0)),
                segments=[],
            )
        else:
            async with models.inference_semaphore:
                backend = await models.get_transcription_backend(
                    target_model,
                    request_id=request_id,
                )
                result = await backend.transcribe(
                    audio_path,
                    language=language,
                    word_timestamps=word_timestamps,
                    request_id=request_id,
                    vocabulary=boost_terms,
                    transcript_mode=transcript_mode,
                )

        if segmentation == "pause" and not gated:
            words = [
                word
                for segment in result.segments
                for word in (segment.words or [])
            ]
            if words:
                pause_segments = segment_words(words)
                decoder = getattr(backend, "decoder", None)
                decoder_defaults = getattr(decoder, "default_terms", None)
                active_pause_vocab = config.resolve_vocabulary(
                    boost_terms,
                    default=decoder_defaults if isinstance(decoder_defaults, list) else None,
                )
                if active_pause_vocab:
                    pause_segments = [
                        segment.model_copy(
                            update={
                                "text": canonicalize_text(
                                    segment.text, active_pause_vocab
                                )[0]
                            }
                        )
                        for segment in pause_segments
                    ]
                result.segments = pause_segments
            else:
                log_event(
                    logging.WARNING,
                    "segmentation_fallback_native",
                    request_id=request_id,
                    reason="backend returned no word timestamps",
                )

        total_ms = int((time.perf_counter() - request_start) * 1000)
        log_event(
            logging.INFO,
            "transcribe_complete",
            request_id=request_id,
            model=target_model,
            latency_ms=total_ms,
            text_length=len(result.text),
            segment_count=len(result.segments),
            word_timestamps=word_timestamps,
            segmentation=segmentation,
            gated=gated,
            gate_ms=gate_ms,
        )
        if response_format == "verbose_json":
            payload = result.model_dump()
            if not return_word_timestamps:
                for segment in payload["segments"]:
                    segment.pop("words", None)
            return VerboseTranscriptionResponse(**payload)
        return TranscriptionResponse(text=result.text)
    except HTTPException as exc:
        log_event(
            logging.ERROR,
            "transcribe_error",
            request_id=request_id,
            status_code=exc.status_code,
            error=str(exc.detail),
        )
        raise
    except Exception as exc:
        log_event(
            logging.ERROR,
            "transcribe_error",
            request_id=request_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Transcription failed: {str(exc)}",
        )
    finally:
        await file.close()
        for path in {converted_path, original_path}:
            if path:
                Path(path).unlink(missing_ok=True)


def _preview_conflict(code: str) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_409_CONFLICT,
        content={"detail": code, "code": code},
    )


async def _client_disconnected(request: Request) -> None:
    """Return once the client goes away. Call only after the body is read."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


def _validate_preview_wav(audio_path: str) -> None:
    """Reject header-spoofed or overlong preview WAVs."""
    with wave.open(audio_path, "rb") as wav_file:
        frames = wav_file.getnframes()
        rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()

    expected_pcm_bytes = frames * channels * sampwidth
    file_size = Path(audio_path).stat().st_size
    if file_size > expected_pcm_bytes + MAX_PREVIEW_WAV_OVERHEAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Preview audio WAV header does not match file size.",
        )

    if frames / rate > MAX_PREVIEW_SECONDS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Preview audio exceeds maximum duration of {MAX_PREVIEW_SECONDS:g} seconds.",
        )


def _loaded_backend(target_model: str) -> TranscriptionBackend | None:
    if (
        models.current_backend is None
        or models.current_model_name != target_model
        or models.model_load_error is not None
    ):
        return None
    return models.current_backend


@router.post(
    "/v1/audio/transcriptions/preview",
    response_model=PreviewTranscriptionResponse,
    dependencies=[Depends(verify_token)],
)
async def transcribe_preview(
    request: Request,
    file: UploadFile = File(...),
    model: str | None = Form(None),
    language: str | None = Form(None),
    vocabulary: str | None = Form(None),
    session_id: str | None = Form(None),
    seq: int = Form(0),
) -> PreviewTranscriptionResponse | Response:
    """Transcribe a short live-dictation window on the already loaded model.

    Previews never load or switch models and yield the GPU to final
    transcriptions; a preview that loses its place answers 409 with a code
    the client can ignore.
    """
    original_path: str | None = None
    converted_path: str | None = None
    request_id = uuid.uuid4().hex
    request_start = time.perf_counter()

    def elapsed_ms() -> int:
        return int((time.perf_counter() - request_start) * 1000)

    def rejected(code: str) -> JSONResponse:
        log_event(
            logging.INFO,
            "preview_rejected",
            request_id=request_id,
            session_id=session_id,
            seq=seq,
            code=code,
            latency_ms=elapsed_ms(),
        )
        return _preview_conflict(code)

    def disconnected_response() -> Response:
        log_event(
            logging.INFO,
            "preview_disconnected",
            request_id=request_id,
            session_id=session_id,
            seq=seq,
        )
        return Response(status_code=CLIENT_CLOSED_REQUEST)

    try:
        boost_terms: list[str] | None = None
        if vocabulary is not None:
            try:
                boost_terms = parse_vocabulary(vocabulary)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid vocabulary: {exc}",
                )
        if model is None and models.current_model_name is None:
            return rejected("model_not_loaded")
        target_model = models.resolve_transcription_model_name(model)
        if models.is_cohere_model(target_model):
            try:
                config.normalize_cohere_language(language)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                )
        if _loaded_backend(target_model) is None:
            return rejected("model_not_loaded")

        original_path = await save_upload_file(file, request_id=request_id)
        audio_path = await ensure_16k_wav(original_path, request_id=request_id)
        if audio_path != original_path:
            converted_path = audio_path
        _validate_preview_wav(audio_path)

        if _speech_gate_enabled(target_model):
            gated, _ = await _speech_gate_rejects(audio_path, request_id=request_id)
            if gated:
                return PreviewTranscriptionResponse(
                    text="",
                    seq=seq,
                    model=target_model,
                    latency_ms=elapsed_ms(),
                    gated=True,
                )

        if await request.is_disconnected():
            return disconnected_response()

        disconnected = asyncio.create_task(_client_disconnected(request))
        try:
            async with models.inference_gate.slot(
                Priority.PREVIEW, session_id=session_id, abandon=disconnected
            ) as held:
                if not held or disconnected.done():
                    return disconnected_response()
                backend = _loaded_backend(target_model)
                if backend is None:
                    return rejected("model_not_loaded")
                result = await backend.transcribe(
                    audio_path,
                    language=language,
                    word_timestamps=False,
                    request_id=request_id,
                    vocabulary=boost_terms,
                )
        except PreviewRejectedError as exc:
            return rejected(exc.code)
        finally:
            disconnected.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await disconnected

        latency_ms = elapsed_ms()
        log_event(
            logging.INFO,
            "preview_complete",
            request_id=request_id,
            session_id=session_id,
            seq=seq,
            model=target_model,
            latency_ms=latency_ms,
            text_length=len(result.text),
        )
        return PreviewTranscriptionResponse(
            text=result.text,
            seq=seq,
            model=target_model,
            latency_ms=latency_ms,
        )
    except HTTPException as exc:
        log_event(
            logging.ERROR,
            "preview_error",
            request_id=request_id,
            status_code=exc.status_code,
            error=str(exc.detail),
        )
        raise
    except Exception as exc:
        log_event(
            logging.ERROR,
            "preview_error",
            request_id=request_id,
            error=str(exc),
        )
        raise HTTPException(
            status_code=500,
            detail=f"Preview transcription failed: {exc}",
        )
    finally:
        await file.close()
        for path in {converted_path, original_path}:
            if path:
                Path(path).unlink(missing_ok=True)
