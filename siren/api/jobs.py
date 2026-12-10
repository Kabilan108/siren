from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from siren import config, models
from siren.api.auth import verify_token
from siren.jobs.errors import sanitize_job_error
from siren.jobs.runner import (
    JobQueueFullError,
    JobUploadTooLargeError,
    job_runner,
)
from siren.schemas import (
    TranscriptJobAccepted,
    TranscriptJobResult,
    TranscriptJobStatus,
)
from siren.vocabulary import MAX_TERM_CHARS, MAX_TERMS, parse_vocabulary

router = APIRouter()


@router.post(
    "/v1/jobs/transcripts",
    response_model=TranscriptJobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=[Depends(verify_token)],
)
async def create_transcript_job(
    file: UploadFile = File(...),
    model: str | None = Form(
        None,
        description="ID of the ASR model to use.",
    ),
    language: str | None = Form(
        None,
        description="Optional ISO-639-1 input language.",
    ),
    vocabulary: str | None = Form(
        None,
        description=(
            "Optional JSON array of glossary terms for phonetic canonicalization, "
            f"at most {MAX_TERMS} terms of 1-{MAX_TERM_CHARS} characters. "
            "Omit to use the server default; [] disables canonicalization."
        ),
    ),
) -> TranscriptJobAccepted:
    try:
        vocab_terms: list[str] | None = None
        if vocabulary is not None:
            try:
                vocab_terms = parse_vocabulary(vocabulary)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid vocabulary: {exc}",
                )
        target_model = models.resolve_transcription_model_name(model)
        if models.is_cohere_model(target_model):
            try:
                config.normalize_cohere_language(language)
            except ValueError as exc:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=str(exc),
                )
        if vocab_terms is not None:
            job_id, position = await job_runner.enqueue(
                file,
                model=target_model,
                language=language,
                vocabulary=vocab_terms,
            )
        else:
            job_id, position = await job_runner.enqueue(
                file,
                model=target_model,
                language=language,
            )
        return TranscriptJobAccepted(
            id=job_id,
            status="queued",
            position=position,
        )
    except JobUploadTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except JobQueueFullError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()


@router.get(
    "/v1/jobs/transcripts/{job_id}",
    response_model=TranscriptJobStatus,
    response_model_exclude_none=True,
    dependencies=[Depends(verify_token)],
)
async def get_transcript_job(
    job_id: str,
) -> TranscriptJobStatus | JSONResponse:
    state = await job_runner.status(job_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )
    response = TranscriptJobStatus.model_validate(state)
    payload = response.model_dump(exclude_none=True)
    payload["phase"] = response.phase
    if "error" in payload:
        payload["error"] = sanitize_job_error(str(payload["error"]))
    return JSONResponse(content=payload)


@router.get(
    "/v1/jobs/transcripts/{job_id}/result",
    response_model=TranscriptJobResult,
    dependencies=[Depends(verify_token)],
)
async def get_transcript_job_result(job_id: str) -> TranscriptJobResult:
    state = await job_runner.status(job_id)
    if state is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found",
        )
    if state.get("status") != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job is not completed",
        )
    result = job_runner.result(job_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Job result is unavailable",
        )
    return TranscriptJobResult.model_validate(result)
