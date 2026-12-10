# Changelog

## 1.4.0 - 2026-12-10

- Added PhoneticCanon algorithmic phonetic glossary canonicalization across Cohere, Parakeet, and Whisper.
- Added shared defaults through `SIREN_DEFAULT_VOCABULARY` and per-request `vocabulary` overrides. Pass `[]` to opt out.
- Added `vocabulary` support to `POST /v1/jobs/transcripts`.
- Added structured `vocab_terms` and `vocab_edits` logging.

## 1.3.0 - 2026-12-09

- Added the Cohere Transcribe 2.0 backend backed by `cohere-asr.c` (CUDA) with Nix packaging.
- Added the model-agnostic live preview endpoint (`POST /v1/audio/transcriptions/preview`) and a priority `InferenceGate` so final transcription passes preempt speculative previews and return `409` on contention.
- Added per-request vocabulary boosting and a whole-recording speech gate on Parakeet TDT v2, plus ASR warm-up on server startup.
- Added optional diarization speaker-flicker smoothing (off by default).

## 1.2.1 - 2026-10-27

- Updated the locked certifi and pip releases after the eMudhra CA compromise.
- Switched the NixOS module and development shell to nixpkgs' Python 3.13 so
  interpreter and OpenSSL security updates follow the consumer's nixpkgs pin.
- Limited uv resolution to x86_64 Linux, the only platform with kaldialign wheels.

## 1.2.0 - 2026-09-21

- Added an optional low-strength Claude terminology hint for Parakeet TDT 0.6B v2.
- Set explicit Whisper decoding defaults for dictation and retained word timestamps for jobs.
- Added an optional whole-recording speech gate without trimming recognized speech.
- Added an optional loopback ASR adapter so job workers can reuse the resident model.
- Kept Parakeet as the default model; speech gating and resident job routing remain opt-in.

## 1.1.0 - 2026-07-28

- Added an async job API (`POST /v1/jobs/transcripts`, plus status and
  `/result` endpoints) that runs chunking, transcription, diarization, and
  alignment server-side from a single upload.
- Added speaker diarization at `POST /v1/audio/diarize`, backed by streaming
  Sortformer v2.1 running in a supervised worker subprocess.
- Added word-to-speaker alignment at `POST /v1/audio/align`.
- Added OpenAI-compatible word-level timestamps to both transcription
  backends, including streamed responses.
- Added word-driven pause segmentation for Parakeet transcripts.
- Added a NixOS module for running siren as a native service.
- Split the server into a package and added a golden regression harness
  pinning the pre-existing response bytes.

## 0.1.0 - 2026-07-08

- Initial release of the OpenAI-compatible audio transcription server.
- Added Faster Whisper and NVIDIA Parakeet transcription backends.
- Added Docker Compose support for CPU and GPU deployments.
- Added comparison and recording-duration helper scripts.
- Added tests for server behavior, audio helpers, and model loading.
- Added local release tooling for building and pushing GPU Docker images.
