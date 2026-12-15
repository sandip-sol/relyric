# Architecture

## Implemented: local Phase 1 engine

`relyric.cli` → rights check → ingest → supplied stems / scientific Demucs
→ musical DSP → optional local Whisper or imported transcript → JSON artifacts.

The CLI calls the same Python service entry point (`relyric.pipeline.analyze`) that a
future worker can call. Pydantic contracts live in `packages/relyric/contracts.py`.
No API, web server, Redis, database or background service is required in this phase.
Future modules are added when their gates open; empty placeholder apps are not shipped.

All project artifacts are under `workspace/projects/<id>/`:

| Directory | Contents |
| --- | --- |
| source | Original source bytes, supplied stem source bytes, float32 working WAV |
| stems | Aligned working instrumental/vocals; immutable once published |
| analysis | DSP result and final combined analysis/transcription |
| jobs | One immutable identity per attempt, atomically updated state |
| lyrics, melody, vocals, mixes | Reserved artifact locations, no generated claims |

The manifest references every completed artifact by relative path, byte count and
SHA-256. Source copies are verified while copying. Supplied instrumental bytes remain
unchanged; working PCM may be resampled. Separated instrumental is explicitly an estimate.
Music Lock applies to source preservation, never a claim that separation recovered the
original studio instrumental. Source and artifact hashes are checked on resume and finish.

## Execution and recovery

One process holds a project file lock. Stages publish JSON atomically; stems are
generated in a temporary directory and published only after both validate. Retry runs
failed/interrupted stages and reuses successful stages. Fingerprints include audio,
configuration, transcript and checkpoint hashes, package versions and engine version.
Changed inputs/settings use a new project ID in Phase 1. Per-stage cache invalidation
across lyric/melody revisions belongs to the later versioned engine.

Inference runs in a child process with a timeout and bounded CPU threads. Device
selection defaults to CPU; explicit unavailable CUDA fails. No implicit model download,
network audio fetching, ordinary-TTS singing substitute, or private-data upload occurs.
CPU runtime and RAM depend on model and track duration. This is not yet a multi-user
sandbox: local model files and the workspace must belong to a trusted operator.

Progress is stage-boundary state, not an estimated inference percentage. Interrupted
processes leave evidence; rerunning performs integrity checks and resumes. There is no
automatic daemon recovery/heartbeat until the durable Phase 6 queue exists.

## Estimates and uncertainty

Librosa beat tracking, Krumhansl major/minor chroma correlation, coarse triad matches,
energy activity windows and monophonic YIN pitch provide reference information.
Confidence fields are documented heuristics, not calibrated correctness probabilities.
No verified downbeat or structural section estimator is enabled. Unknown values have
reasons. Modal/raga music may not fit these tonal hypotheses. ASR is unreviewed until
explicitly corrected by a user; user transcript text is never executed.

## Planned extension boundaries

LyricsProvider, MelodyPlanner, SingingProvider, evaluation and mixing remain future
phases. Phase 6 adds FastAPI, Next.js, private object storage, PostgreSQL migrations,
ownership checks and durable workers only after real transformed-audio gates pass.
See ROADMAP.md and docs/adr/ for decisions and blockers.
