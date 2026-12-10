# siren

A simple server using OpenAI's Whisper model for my personal audio transcription needs.

[![Tests](https://github.com/Kabilan108/whisper-server/actions/workflows/tests.yml/badge.svg)](https://github.com/Kabilan108/whisper-server/actions/workflows/tests.yml)

## About

This project sets up a lightweight server to process audio files using Whisper. It’s designed for personal use and includes tests to ensure reliability. It's meant to be used with [dictator] - a local vocie typing app for linux.

## Setup

### Running Locally

1. Install dependencies with `uv sycn --frozen`.
2. Run the server with `uv run fastapi run server.py`.

### Running via Docker

Run this if your machine has nvidia gpu (make sure you have the Nvidia Container Toolkit installed):

```bash
docker compose up -d siren-gpu
```

If your machine does not have a GPU:

```bash
docker compose up -d siren-cpu
```

## Running Tests

Tests are run automatically via GitHub Actions. To run locally:
```bash
uv run pytest
```

## Timestamped transcriptions

`POST /v1/audio/transcriptions` keeps the OpenAI-compatible text response by
default. Request `verbose_json` to include sentence-level timestamps:

```bash
curl -H "Authorization: Bearer $SIREN_API_KEY" \
  -F "file=@meeting.flac" \
  -F "model=nvidia/parakeet-tdt-0.6b-v2" \
  -F "response_format=verbose_json" \
  https://siren.example/v1/audio/transcriptions
```

The verbose response contains `text`, `language`, `duration`, and `segments`
with `start`, `end`, and `text`. Other response-format values retain the legacy
JSON `{ "text": ... }` response. Multipart uploads are streamed to a temporary
file in 1 MiB blocks, and model inference is serialized to keep concurrent
requests from exhausting GPU memory.

For long recordings on the current 24 GB GPU host, clients should submit
bounded chunks. A representative meeting benchmark completed 5-minute and
10-minute Parakeet chunks successfully; a 20-minute chunk exhausted GPU memory.
The meeting pipeline therefore uses 10 minutes as its retry and progress unit.

## Speaker smoothing

Transcript jobs and `POST /v1/audio/align` can fold short speaker flickers back
into the surrounding turn after assigning words to diarization turns. It is off
by default; set `SIREN_SPEAKER_SMOOTHING=true` to enable it. Its folds still
need review by ear; see `results/diarization-smoothing-eval-2026-10-30-r3/`.

A candidate is a run of at most `SIREN_SMOOTH_MAX_WORDS` words (default 3)
spanning at most `SIREN_SMOOTH_MAX_SECONDS` (default 1.0) between two runs of
the same other speaker. Runs are decided left to right against the already
merged turn. A candidate keeps its speaker when:

- the gap before or after it is negative (overlap) or at least
  `SIREN_SMOOTH_MAX_PAUSE` seconds (default 0.5),
- it starts with a reply word ("yeah", "no", "okay", "mhm", "thanks", ...),
- the word before it ends in a question (`?`, `?!`, `!?`, ...), or
- it ends a sentence (`.`, `?`, `!`, `…` or a cluster of them, closing quotes
  allowed). The exception is when the word before it is unfinished and
  flows into it with no silent 80 ms frame (gap under 0.04 s).

Every other candidate is folded.

## Whisper recognition defaults

Whisper backends share a fixed recognition recipe for dictation and durable
transcript jobs: English unless a language is explicitly supplied, beam size 1,
temperature 0, previous-text conditioning off, and no VAD trimming. English
requests use the bounded terminology prompt in `siren/config.py`. Explicit
non-English requests omit that English prompt. Word timestamps remain opt-in
for ordinary transcription and enabled by the long-form job worker.

`SIREN_WHISPER_SPEECH_GATE=true` enables a whole-input speech check. If the first
check finds no speech, a second check uses a peak-normalized copy to rescue quiet
speech. Only two negative checks suppress transcription. When speech is found,
Whisper receives the complete original samples, without trimming or amplification.
Empty responses preserve the audio duration and contain no segments.

The gate defaults to off pending the real-recording review. Setting it to `false`
disables only this check; the Whisper recognition recipe stays in place. This
change does not switch a saved server model or load a second resident model.

To share the API process's resident ASR model with durable jobs, set
`SIREN_JOB_ASR_URL=http://127.0.0.1:8301` in the server service environment,
using its actual listening port. Job workers inherit it and send each chunk to
the authenticated local transcription endpoint, requesting word timestamps.
They do not load a second ASR backend. The URL must be an HTTP loopback origin;
proxies and redirects are disabled. Without the setting, workers retain their
standalone model-loading behavior.

Use the same model ID in every client to avoid model reloads. Foreground and
job transcription share the existing inference semaphore; a foreground request
may wait for the current chunk. Conversion, job isolation, diarization and
alignment remain in the worker. Speaker diarization still loads a separate,
temporary model after ASR. Parakeet support can remain installed without loading
it. Changing these defaults requires updating clients and the server's persisted
model selection; changing the Python default alone does not override saved state.

## Cohere Transcribe 2

Siren supports `CohereLabs/cohere-transcribe-2.0` and
`CohereLabs/cohere-transcribe-2.0-nano` through a native C/CUDA shared library
built from pinned `antirez/cohere-asr.c` (`SIREN_COHERE_LIB`, wired
automatically to the CUDA build by the Nix flake devShell and NixOS module;
point `SIREN_COHERE_LIB` at the `cohere-asr-cpu` package output for OpenBLAS
CPU inference). Checkpoints download into `HF_HOME` and use `HF_TOKEN_PATH` if
present to avoid Hugging Face Hub rate limits.

- **Transcript mode:** `POST /v1/audio/transcriptions` accepts an optional
  `transcript_mode` form field (`clean` or `verbatim`). Interactive dictation
  defaults to `clean` (omits fillers and false starts); durable meeting jobs
  (`/v1/jobs/transcripts` and `ResidentBackend`) default to `verbatim` with
  10 ms word timestamps.
- **Language:** Defaults to `en` when omitted. Pass `auto` or any of Cohere's
  14 supported ISO codes (`ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`,
  `nl`, `pl`, `pt`, `vi`, `zh`) explicitly. In `auto` mode, responses report
  `"auto"` because the C API does not expose the detected language label. For
  `ja` and `zh` with word timestamps, reconstructed segment text joins token
  pieces with spaces; top-level `text` is authoritative.
- **Speech gate:** `SIREN_COHERE_SPEECH_GATE` defaults to `true`, running the
  whole-input Silero speech check outside the GPU semaphore to skip silent
  dictation clips.
- **Meeting jobs:** Set `SIREN_JOB_ASR_URL=http://127.0.0.1:8301` so durable
  meeting jobs reuse the resident Cohere model rather than loading a second
  native CUDA context in the worker subprocess.

## Live dictation previews

`POST /v1/audio/transcriptions/preview` transcribes short rolling windows (at
most 20 seconds and 4 MiB) for live preview overlays without delaying final
`POST /v1/audio/transcriptions` requests. It shares the active
`TranscriptionBackend` through a priority-aware GPU gate (`FINAL` > `PREVIEW`):

- **Priority & superseding:** Any arriving final transcription immediately
  preempts queued previews (`409` `{"code": "preempted"}`). A newer preview for
  the same `session_id` supersedes an older queued preview (`409`
  `{"code": "superseded"}`). Client disconnects return `499` without touching
  the GPU.
- **No model reloads:** Previews only run on the already-loaded model; a
  different or unloaded model returns `409` `{"code": "model_not_loaded"}`.
- **Speech gate & validation:** Applies the same CPU Silero speech gate (when
  enabled for Parakeet or Cohere), Cohere language validation, and optional
  `vocabulary` boosting as `/v1/audio/transcriptions`. Returns
  `{"text", "seq", "model", "latency_ms", "gated"}`.

## Health check

`GET /health` is unauthenticated and returns the running service version:

```json
{"status":"ok","version":"1.2.1"}
```

## Dictation on Parakeet

These settings apply to `POST /v1/audio/transcriptions` with a Parakeet model.
Settings are read when the model loads; restart the service after changing them.

### Warmup

After a model loads or is swapped in, siren transcribes 1.5 s of near-silent
noise through the normal request path, including the default boost list. The
first real request then skips most of the CUDA, cuDNN and Triton first-use cost.
The log records `model_warmup_complete` with `latency_ms`. A failed warmup logs
`model_warmup_failed` and the model still serves requests.
With `SIREN_WHISPER_SPEECH_GATE=true` the gate rejects the warmup clip, so
Whisper models stay cold until their first real request.

### Speech gate

`SIREN_PARAKEET_SPEECH_GATE` (default `true`) runs the same whole-input Silero
check as the Whisper gate before Parakeet inference. When it finds no speech,
the response is `{"text": ""}` with status 200 (or an empty `verbose_json` with
the audio duration) and no inference runs. Gated requests log
`transcribe_gated`. If the check itself fails, siren logs `speech_gate_failed`
and transcribes anyway. Set it to `false` to always transcribe.

Durable jobs call their backend directly and are not gated, except when
`SIREN_JOB_ASR_URL` routes their chunks through this endpoint; then a chunk
with no detected speech returns no words.

### Vocabulary canonicalization and boosting

`POST /v1/audio/transcriptions`, `POST /v1/audio/transcriptions/preview`, and
`POST /v1/jobs/transcripts` accept an optional multipart field `vocabulary`,
a JSON array of glossary terms:

```bash
curl -H "Authorization: Bearer $SIREN_API_KEY" \
  -F "file=@dictation.wav" \
  -F "model=CohereLabs/cohere-transcribe-2.0" \
  -F 'vocabulary=["Claude", "tmux", "Sietch"]' \
  https://siren.example/v1/audio/transcriptions
```

- At most 200 terms, each 1-64 characters after trimming, with no control
  characters. Duplicates are dropped case-insensitively; the first spelling
  wins. Anything else is a 400 with a message naming the problem.
- Omitting the field, or sending it empty, uses the server default list (other
  form fields treat an empty value the same way). `[]` disables both
  canonicalization and boosting for that request.
- Every backend (Cohere, Parakeet, and Whisper) runs shared CPU phonetic
  glossary canonicalization (`PhoneticCanon`) on transcript text and segment
  text without modifying GPU decoding.
- On `nvidia/parakeet-tdt-0.6b-v2`, `vocabulary` also drives NeMo's GPU greedy
  boosting tree before post-processing canonicalization. Whisper keeps its
  fixed terminology prompt in addition to post-processing canonicalization.

On `nvidia/parakeet-tdt-0.6b-v2`, boosting builds a NeMo greedy boosting tree. siren keeps the four most recently
used lists built, keyed by the normalized term set (order does not matter), and
swaps decoding state only when a request's list differs from the active one.
Swaps happen under the inference lock, so they never overlap a running request.
On the RTX 3090, a 50-term list outside the cache adds about 100 ms to its
first request: about 50 ms to build the tree and decoder, the rest to capture
CUDA graphs on the first decode. Swapping in a cached list takes about 5 ms,
and each cached list holds about 30 MiB of GPU memory. Once active, a 50-term
list decodes as fast as no list. Send the same list on every request.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SIREN_DEFAULT_VOCABULARY` | unset | Server default glossary as a JSON array, same rules as `vocabulary`. `[]` disables default canonicalization/boosting. |
| `SIREN_PARAKEET_BOOST_TERMS` | unset | Legacy Parakeet default list (also used as fallback default if `SIREN_DEFAULT_VOCABULARY` is unset). `[]` means no default boosting. |
| `SIREN_PARAKEET_CLAUDE_HINT` | `false` | When `SIREN_PARAKEET_BOOST_TERMS` is unset, `true` makes the default `["Claude"]`. |
| `SIREN_PARAKEET_BOOST_CONTEXT_SCORE` | `1.0` | Score per arc in the boosting tree. |
| `SIREN_PARAKEET_BOOST_DEPTH_SCALING` | `2.0` | Depth scaling of the boosting tree. |
| `SIREN_PARAKEET_BOOST_ALPHA` | `0.125` | Fusion weight of the tree (`boosting_tree_alpha`), at least 0. |

The defaults are the evaluated single-term `Claude` hint. It improved selected
name spellings, not sentence-level recognition or negations. Boosting also needs
Triton; on NixOS set `TRITON_LIBCUDA_PATH=/run/opengl-driver/lib` for its CUDA
discovery.
