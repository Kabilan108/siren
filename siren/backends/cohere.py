import ctypes
import logging
import math
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from siren import config
from siren.audio import get_wav_info
from siren.backends.speech_gate import read_16k_mono
from siren.canonicalize import canonicalize_result
from siren.concurrency import run_in_worker_thread
from siren.logging_utils import log_event
from siren.schemas import (
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
)
from siren.segmentation import segment_words

COHERE_ALLOW_PATTERNS = (
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
    "model.safetensors",
)

COHERE_EMIT_CB = ctypes.CFUNCTYPE(None, ctypes.c_char_p, ctypes.c_void_p)
COHERE_WORD_CB = ctypes.CFUNCTYPE(
    None, ctypes.c_char_p, ctypes.c_double, ctypes.c_double, ctypes.c_void_p
)


class CohereOptions(ctypes.Structure):
    _fields_ = [
        ("language", ctypes.c_char_p),
        ("clean", ctypes.c_int),
        ("segment_sec", ctypes.c_double),
        ("search_sec", ctypes.c_double),
        ("emit", COHERE_EMIT_CB),
        ("userdata", ctypes.c_void_p),
        ("word", COHERE_WORD_CB),
    ]


class CohereStats(ctypes.Structure):
    _fields_ = [
        ("audio_sec", ctypes.c_double),
        ("encode_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("tokens", ctypes.c_int),
        ("segments", ctypes.c_int),
    ]


class CohereLibrary:
    """Thin ctypes wrapper over libcohere_asr.so (antirez/cohere-asr.c)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lib = ctypes.CDLL(path)
        self._libc = ctypes.CDLL(None)
        self._libc.free.argtypes = [ctypes.c_void_p]
        self._libc.free.restype = None

        self._lib.cohere_load_timed.argtypes = [ctypes.c_char_p, ctypes.c_int]
        self._lib.cohere_load_timed.restype = ctypes.c_void_p

        self._lib.cohere_free.argtypes = [ctypes.c_void_p]
        self._lib.cohere_free.restype = None

        self._lib.cohere_backend.argtypes = []
        self._lib.cohere_backend.restype = ctypes.c_char_p

        self._lib.cohere_variant.argtypes = [ctypes.c_void_p]
        self._lib.cohere_variant.restype = ctypes.c_char_p

        self._lib.cohere_language_id.argtypes = [ctypes.c_char_p]
        self._lib.cohere_language_id.restype = ctypes.c_int

        self._lib.cohere_transcribe.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(CohereOptions),
            ctypes.POINTER(CohereStats),
        ]
        # c_void_p (not c_char_p) so we can free() the C heap allocation cleanly.
        self._lib.cohere_transcribe.restype = ctypes.c_void_p

    def load_timed(self, model_dir: str, threads: int = 0) -> int:
        ctx = self._lib.cohere_load_timed(model_dir.encode("utf-8"), int(threads))
        if not ctx:
            raise RuntimeError(f"cohere_load_timed failed for model_dir={model_dir!r}")
        return int(ctx)

    def free(self, ctx: int) -> None:
        self._lib.cohere_free(ctypes.c_void_p(ctx))

    def backend(self) -> str:
        raw = self._lib.cohere_backend()
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    def variant(self, ctx: int) -> str:
        raw = self._lib.cohere_variant(ctypes.c_void_p(ctx))
        return raw.decode("utf-8", errors="replace") if raw else "unknown"

    def language_id(self, language: str | None) -> int:
        arg = None if language is None else language.encode("utf-8")
        return int(self._lib.cohere_language_id(arg))

    def transcribe(
        self,
        ctx: int,
        pcm: np.ndarray,
        *,
        language: str | None,
        clean: bool,
        word_timestamps: bool,
    ) -> tuple[str, list[TranscriptionWord], dict[str, float | int]]:
        samples = np.ascontiguousarray(pcm, dtype=np.float32)
        if samples.ndim != 1:
            samples = samples.reshape(-1)
        if samples.size == 0:
            return "", [], {
                "audio_sec": 0.0,
                "encode_ms": 0.0,
                "decode_ms": 0.0,
                "tokens": 0,
                "segments": 0,
            }

        raw_words: list[TranscriptionWord] = []
        dropped_nonfinite = 0

        def on_word(word_bytes: bytes | None, start: float, end: float, _ud: Any) -> None:
            nonlocal dropped_nonfinite
            if not word_bytes:
                return
            text = word_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                return
            if not (math.isfinite(start) and math.isfinite(end)):
                dropped_nonfinite += 1
                return
            raw_words.append(
                TranscriptionWord(start=float(start), end=float(end), word=text)
            )

        opts = CohereOptions()
        lang_bytes = None if language is None else language.encode("utf-8")
        opts.language = lang_bytes
        opts.clean = 1 if clean else 0
        opts.segment_sec = 0.0
        opts.search_sec = 0.0
        opts.emit = COHERE_EMIT_CB(0)
        opts.userdata = None
        # Keep callback alive across the C call.
        word_cb = COHERE_WORD_CB(on_word) if word_timestamps else COHERE_WORD_CB(0)
        opts.word = word_cb

        stats = CohereStats()
        ptr = self._lib.cohere_transcribe(
            ctypes.c_void_p(ctx),
            samples.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(samples.size),
            ctypes.byref(opts),
            ctypes.byref(stats),
        )
        if not ptr:
            raise RuntimeError(
                "Cohere transcription failed (invalid input or decoder reached 512-token limit)"
            )
        try:
            text = ctypes.string_at(ptr).decode("utf-8", errors="replace").strip()
        finally:
            self._libc.free(ctypes.c_void_p(ptr))

        if dropped_nonfinite:
            log_event(
                logging.WARNING,
                "word_timestamps_nonfinite_dropped",
                dropped=dropped_nonfinite,
            )
        words = sorted(raw_words, key=lambda w: w.start)
        return text, words, {
            "audio_sec": float(stats.audio_sec),
            "encode_ms": float(stats.encode_ms),
            "decode_ms": float(stats.decode_ms),
            "tokens": int(stats.tokens),
            "segments": int(stats.segments),
        }


def resolve_cohere_model_dir(model_name: str) -> Path:
    local = Path(model_name)
    if local.is_dir():
        return local

    token: str | None = None
    token_path_str = os.environ.get("HF_TOKEN_PATH")
    if token_path_str:
        token_path = Path(token_path_str)
        if token_path.is_file():
            token = token_path.read_text().strip() or None

    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=model_name,
        allow_patterns=list(COHERE_ALLOW_PATTERNS),
        token=token,
    )
    return Path(downloaded)


class CohereLibraryProtocol(Protocol):
    def backend(self) -> str: ...
    def variant(self, ctx: int) -> str: ...
    def free(self, ctx: int) -> None: ...
    def transcribe(
        self,
        ctx: int,
        pcm: np.ndarray,
        *,
        language: str | None,
        clean: bool,
        word_timestamps: bool,
    ) -> tuple[str, list[TranscriptionWord], dict[str, float | int]]: ...


class CohereBackend:
    def __init__(
        self,
        lib: CohereLibraryProtocol,
        ctx: int,
        *,
        model_name: str,
    ) -> None:
        self._lib = lib
        self._ctx: int | None = ctx
        self._lock = threading.Lock()
        self.model_name = model_name
        self.backend_name = lib.backend()
        self.variant_name = lib.variant(ctx)

    def close(self) -> None:
        with self._lock:
            ctx = self._ctx
            self._ctx = None
            if ctx is not None:
                self._lib.free(ctx)

    def __del__(self) -> None:
        if getattr(self, "_ctx", None) is not None:
            self.close()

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
        active_vocabulary = config.resolve_vocabulary(vocabulary)
        resolved_language = config.normalize_cohere_language(language)
        resolved_mode = transcript_mode if transcript_mode is not None else "clean"
        if resolved_mode not in {"clean", "verbatim"}:
            raise ValueError(
                f"Invalid transcript_mode: '{resolved_mode}'. Supported values: 'clean', 'verbatim'."
            )
        clean = resolved_mode == "clean"
        c_language = None if resolved_language == "auto" else resolved_language
        audio_info = get_wav_info(audio_path, request_id=request_id)

        def run() -> tuple[str, list[TranscriptionWord], dict[str, float | int], float]:
            pcm = read_16k_mono(audio_path)
            duration = float(audio_info.get("audio_duration_sec", pcm.size / 16000.0))
            if pcm.size == 0:
                return "", [], {
                    "audio_sec": duration,
                    "encode_ms": 0.0,
                    "decode_ms": 0.0,
                    "tokens": 0,
                    "segments": 0,
                }, duration
            with self._lock:
                if self._ctx is None:
                    raise RuntimeError("CohereBackend has been closed")
                text, words, stats = self._lib.transcribe(
                    self._ctx,
                    pcm,
                    language=c_language,
                    clean=clean,
                    word_timestamps=word_timestamps,
                )
            return text, words, stats, duration

        start = time.perf_counter()
        text, words, stats, duration = await run_in_worker_thread(run)
        elapsed_ms = int((time.perf_counter() - start) * 1000)

        if word_timestamps and words:
            segments = segment_words(words)
        elif text:
            segments = [
                TranscriptionSegment(
                    id=0,
                    start=0.0,
                    end=duration,
                    text=text,
                    words=[] if word_timestamps else None,
                )
            ]
        else:
            segments = []

        result = TranscriptionResult(
            text=text,
            language=resolved_language,
            duration=duration,
            segments=segments,
        )
        result, vocab_edits = canonicalize_result(result, active_vocabulary)

        log_event(
            logging.INFO,
            "cohere_transcribe",
            request_id=request_id,
            model=self.model_name,
            backend=self.backend_name,
            language=resolved_language,
            transcript_mode=resolved_mode,
            word_timestamps=word_timestamps,
            latency_ms=elapsed_ms,
            encode_ms=round(float(stats["encode_ms"]), 1),
            decode_ms=round(float(stats["decode_ms"]), 1),
            tokens=int(stats["tokens"]),
            c_segments=int(stats["segments"]),
            vocab_terms=len(active_vocabulary),
            vocab_edits=len(vocab_edits),
            **audio_info,
        )

        return result


def load_cohere_backend(model_name: str) -> CohereBackend:
    lib_path = config.cohere_library_path()
    if not lib_path:
        raise RuntimeError(
            "SIREN_COHERE_LIB is not set; build libcohere_asr.so via Nix or set SIREN_COHERE_LIB."
        )
    # Validate default vocabulary before slow model load so bad env values fail fast.
    config.default_vocabulary()
    lib = CohereLibrary(lib_path)
    model_dir = resolve_cohere_model_dir(model_name)
    ctx = lib.load_timed(str(model_dir), threads=0)
    return CohereBackend(lib, ctx, model_name=model_name)
