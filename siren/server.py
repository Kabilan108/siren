import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from siren import config, models
from siren.api import (
    align_router,
    diarize_router,
    health_router,
    jobs_router,
    models_router,
    transcriptions_router,
)
from siren.diarization.supervisor import terminate_active_worker
from siren.jobs import get_max_upload_bytes
from siren.jobs.runner import job_runner
from siren.logging_utils import log_event


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        await job_runner.start()
    except Exception as exc:
        log_event(logging.ERROR, "job_runner_start_failed", error=str(exc))
    try:
        # Read per request; fail startup instead of the first request on a typo.
        config.parakeet_speech_gate_enabled()
        config.cohere_speech_gate_enabled()
        models.current_model_name = config.load_model_name()
        await models.ensure_model_loaded(models.current_model_name)
        yield
    finally:
        log_event(logging.INFO, "shutdown_started")
        await job_runner.stop()
        await terminate_active_worker()
        models.unload_model()
        log_event(logging.INFO, "shutdown_complete")


_BODY_LIMITS = (
    # buffer_when_unsized is False where the handler already caps the body as
    # it streams; buffering a multi-gigabyte upload here would defeat that.
    ("/v1/jobs/transcripts", lambda: get_max_upload_bytes() + 1024 * 1024, False),
    ("/v1/audio/align", lambda: 64 * 1024 * 1024, True),
    ("/v1/audio/transcriptions/preview", lambda: 4 * 1024 * 1024, True),
)


app = FastAPI(
    title="siren",
    description="API for transcribing audio using Whisper and Parakeet models, compatible with OpenAI schema",
    version=config.SIREN_VERSION,
    lifespan=lifespan,
)
app.include_router(health_router)
app.include_router(models_router)
app.include_router(transcriptions_router)
app.include_router(jobs_router)
app.include_router(diarize_router)
app.include_router(align_router)


class _BodyLimitMiddleware:
    """Pure ASGI body-size enforcement so BaseHTTPMiddleware never masks disconnects."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope.get("method") == "POST":
            path = scope.get("path", "")
            for prefix, limit, buffer_when_unsized in _BODY_LIMITS:
                if not path.startswith(prefix):
                    continue
                max_bytes = limit()
                too_large = JSONResponse(
                    status_code=413,
                    content={
                        "detail": (
                            f"Request body exceeds the maximum of {max_bytes} bytes."
                        )
                    },
                )
                content_length = _header_value(scope, b"content-length")
                if content_length and content_length.isdigit():
                    if int(content_length) > max_bytes:
                        await too_large(scope, receive, send)
                        return
                elif buffer_when_unsized:
                    body = bytearray()
                    while True:
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            return
                        if message["type"] != "http.request":
                            continue
                        body.extend(message.get("body", b""))
                        if len(body) > max_bytes:
                            await too_large(scope, receive, send)
                            return
                        if not message.get("more_body", False):
                            break

                    buffered = bytes(body)
                    sent_body = False

                    async def replay_receive() -> Message:
                        nonlocal sent_body
                        if not sent_body:
                            sent_body = True
                            return {
                                "type": "http.request",
                                "body": buffered,
                                "more_body": False,
                            }
                        return await receive()

                    await self.app(scope, replay_receive, send)
                    return
                break
        await self.app(scope, receive, send)


def _header_value(scope: Scope, name: bytes) -> str | None:
    for header_name, header_value in scope.get("headers", ()):
        if header_name.lower() == name:
            return header_value.decode("latin-1")
    return None


app.add_middleware(_BodyLimitMiddleware)
