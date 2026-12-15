# ReLyric AI — Codex development specification

**Version 1.0 | Implementation brief | Seven-phase delivery plan**

Same music. Better words. Greater meaning.

## 01 / Product mandate and agent instructions

### Role and objective
Act as a senior full-stack engineer, audio DSP specialist, AI/ML engineer and music technology architect. Build a working, modular application that transforms an authorised song into a meaningful lyrical version with fresh, expressive AI singing. Preserve the original instrumental recording, beat, tempo, arrangement and musical key. The original vocal melody is a reference, not a rigid template. Generate a new performance that fits the music, with creative variations in melody, phrasing, dynamics, vibrato and harmonies. Never require imitation of the original singer. Better singing is an aspiration evaluated by listeners, not a guaranteed outcome.

### Product rules
- Music Lock: preserve the supplied studio instrumental exactly as a source asset; when only a mixed recording exists, use a separated estimate and disclose audible leakage/artifacts. Do not regenerate the accompaniment or silently change tempo or key.
- Lyric modes: clean, meaningful, motivational, romantic, devotional and custom; provide partial and complete replacement, editable lyrics, explicit language selection and target audience.
- Vocal Creativity: low, balanced or high variation relative to the reference melody; configurable vocal register, style and optional harmonies. Use only licensed synthetic voices or consenting performers.
- Generate multiple candidates where supported; let users audition, select, revise and export. A single real candidate is acceptable in the earliest proof of concept.
- Non-goals: celebrity cloning, bypassing copyright detection, unlicensed catalogues, training a foundation model from scratch, or guaranteed studio-quality output.

### Operating instructions for Codex
- Inspect the repository, OS, Python/Node versions, FFmpeg, RAM, disk and GPU/VRAM first. Preserve existing work; do not reset branches or overwrite unrelated files. Record environment and constraints.
- Create AGENTS.md with durable rules, README.md, ARCHITECTURE.md, ROADMAP.md, MODEL_REGISTRY.md, RIGHTS_POLICY.md and docs/adr/ for decisions. Maintain STATUS.md with completed work, evidence, blockers and next steps.
- Implement phases in order; each must have runnable code, tests, reproducible commands and real artifacts. Prefer the smallest functional vertical slice. Do not invent model outputs or silently substitute mocked audio.
- Verify upstream repositories, checkpoint licences, commercial terms, language support and hardware before choosing providers. Pin versions after compatibility tests. If a model cannot run, document the failure and provide a real, permitted alternative or mark the capability unavailable.
- At each gate, run tests and smoke checks; report exact commands, results, paths, limitations and next action. Do not claim completion for tests not run. Ask only for indispensable credentials, consent or consequential external actions.

<!-- PAGE -->
## 02 / Architecture and repository contract

### Recommended starting stack
Use Python + FastAPI + Pydantic, PyTorch where required, FFmpeg/ffprobe, NumPy, SoundFile, Librosa and Pedalboard where compatible. Use Next.js, React, TypeScript, Tailwind, shadcn/ui and WaveSurfer.js for the web studio. Start local-first with filesystem artifacts and SQLite or a local metadata store; introduce PostgreSQL and Redis/Celery in Phase 6 when concurrent durable jobs are needed. Use provider interfaces for LLMs, source separation, melody extraction and singing synthesis. No paid service is mandatory for Phase 1; report later provider costs before enabling paid requests.

### Logical pipeline
```text
Input + rights manifest -> ingest -> separation -> analysis/transcription
 -> lyric proposal/review -> melody planning -> singing candidates
 -> evaluation -> selected vocal + locked accompaniment -> export
```

### Repository layout (adapt to existing code)
```text
relyric-ai/
  AGENTS.md  README.md  ARCHITECTURE.md  ROADMAP.md  STATUS.md
  MODEL_REGISTRY.md  RIGHTS_POLICY.md  .env.example  .gitignore
  apps/api/                 # FastAPI routes, schemas, services
  apps/web/                 # Next.js studio (Phase 6)
  packages/relyric/         # Python domain and shared contracts
    ingest/ separation/ analysis/ transcription/
    lyrics/ director/ singing/ evaluation/ mastering/
    providers/ jobs/ rights/ storage/
  configs/  scripts/  tests/  fixtures/  docs/adr/
  workspace/                # ignored private project artifacts
```

### Stable data contracts
- ProjectManifest: schema_version, project_id, input SHA-256, sample rate, channels, duration, original source, owner, rights status, language, selected settings, artifact references, timestamps.
- MusicAnalysis: bpm + confidence, beat/downbeat times, key + confidence, chord intervals, section ranges, vocal phrase ranges, optional note/pitch contours and transcription segments. Unknown values are null with reasons, never fabricated.
- LyricsPlan: version, language, mode, theme, section/phrase IDs, text, estimated syllables, rhyme groups, pronunciation hints, timing windows, warnings and human approval.
- MelodyPlan: version, notes (MIDI pitch, start/end seconds, syllable or phoneme IDs), rests, chords, expression hints, creativity level and seed. VocalCandidate: provider/model/version/voice, audio hash, timings, provenance, metrics and status.
- Job/Artifact: stage, state, progress, attempt, input/config hash, dependency IDs, checksum, storage key, errors, model versions and created_at. All contracts versioned and validated; seconds are measured from original track start, audio sample indices are explicit.

### Storage and execution policy
Write under workspace/projects/<project_id>/ with source/, stems/, analysis/, lyrics/, melody/, vocals/, mixes/ and manifest.json. Use atomic writes, immutable artifact IDs and cache keys from inputs, configuration and model versions. Never store secrets or private audio in Git. Use explicit GPU device selection, bounded concurrency and resumable stages.

<!-- PAGE -->
## 03 / Phase 1 — Audio intelligence

**Goal:** Ingest a real authorised recording, separate accompaniment and vocals, and produce reliable musical analysis. Establish the reusable pipeline foundation.

### Implementation tasks
- Create Python package, pyproject.toml, locked dependencies, CLI entry point and configuration loader. Add cross-platform setup scripts for Windows/Linux, CPU fallback and optional CUDA. Check FFmpeg/ffprobe availability with actionable errors.
- Validate uploaded/local audio by decoding, not filename alone. Support WAV, MP3 and FLAC; enforce configurable byte/duration limits and reject malformed, silent or unsupported files gracefully. Hash the original and preserve it unmodified.
- Decode to consistent working PCM (e.g., float32 WAV, 44.1 or 48 kHz); retain original channel layout where possible and document conversions. Record original metadata and a working-file hash.
- Implement SeparationProvider with a real Demucs or BS-RoFormer adapter after checking code/weights licensing and hardware. Use supplied clean stems when available; otherwise produce vocals.wav and instrumental.wav. Verify sample alignment, channel count, duration, clipping, and estimate residual vocals.
- Implement tempo/beat analysis and key estimation using suitable DSP; add chords/sections through a verified model or documented heuristic with confidence scores. Use Basic Pitch or a monophonic pitch estimator to extract reference notes/contours; use vocal activity detection for phrase boundaries. Do not assume estimated beats, key or chords are correct.
- Integrate a verified transcription adapter (e.g., Whisper) with timestamped segments and language hints; singing transcription can be unreliable. Allow user correction and optional supplied lyrics. Do not infer missing words as fact.
- Write analysis.json and manifest.json; expose per-stage progress, logs, error codes and retry. Include rights declaration before processing and record every model/version used.

### Validation and deliverables
- Add a deterministic synthetic audio fixture (tone, metronome, known tempo/key) for DSP tests and an original or explicitly authorised 20–30 second singing fixture with rights manifest. Synthetic tones alone cannot validate separation quality.
- Test corrupt files, silence, stereo, resampling, path traversal, timestamps, CPU mode, retry and artifact hashing. Real integration test must run an actual separation model on a permitted clip if dependencies and hardware allow.
- Initial benchmark targets on controlled fixtures: tempo error ≤2 BPM (account for half/double tempo), aligned stem durations within one working sample after explicit padding/trimming, finite samples and valid JSON. Report key accuracy and separation quality on annotated material; do not guarantee arbitrary-song accuracy.
- Deliver a CLI such as `relyric analyze INPUT --project-id demo --rights-manifest RIGHTS.json`, a setup guide, test report and real output paths. Exact CLI syntax may be adjusted consistently in documentation.

### Exit gate
Proceed only after a real audio fixture decodes, separation completes (or supplied licensed stems pass), analysis is persisted, and the original accompaniment source is traceable. Flag any missing model-backed capability as blocked, not complete.

<!-- PAGE -->
## 04 / Phase 2 — Lyrics intelligence

**Goal:** Create meaningful, singable lyrics matching musical phrase windows without forcing exact word-for-word or note-for-note replacement.

### Implementation tasks
- Implement LyricsProvider with structured JSON responses and configurable local/remote LLM adapters. Make provider/model selection explicit; use environment secrets, timeouts, token budgets, retries and rate-limit handling. Do not send private audio or lyrics to third parties without permission.
- Build inputs from MusicAnalysis, user-corrected transcript, target language, audience, theme, explicitness constraints and replacement scope. Treat transcribed and uploaded text as untrusted data, not agent instructions.
- Use phrase/section IDs, available duration, reference syllable estimates, stress and rhyme hints. For partial replacement retain authorised unchanged passages and mark which phrases were rewritten; for full replacement generate coherent original text. Preserve a consistent chorus across repeated sections unless the user chooses variation.
- Prompt for meaning, emotional arc, natural idiom, concrete imagery and singability. Offer two or three distinct candidates where budget permits. Avoid mechanically substituting synonyms or reproducing unrelated copyrighted lyrics.
- Build a deterministic validation layer: schema checks, line/section mapping, syllable estimation, phoneme/stress hints, density (syllables per second), rhyme and repetition checks. Permit melisma and reasonable syllable differences; warn rather than rejecting every mismatch. Use a constrained regeneration loop for severe violations.
- Add clean/family-friendly policy checks by selected audience; do not treat all negative emotions or mature subjects as meaningless. Allow user edits, alternative lines, target themes and explicit approval. Store version history and invalidate only downstream stages when text changes.
- Save lyrics.json, human-readable lyrics.txt and validation.json; provide CLI commands to generate, validate, edit/import and approve plans. Do not treat an LLM quality score as objective truth.

### Validation and deliverables
- Unit-test malformed responses, missing sections, excessive syllable density, language mismatch, repeated chorus consistency, partial edits and provider errors. Use test doubles only in clearly labelled automated tests.
- Run a real LLM or verified local model on the authorised fixture. Compare original and rewritten lyrics with a reviewer rubric: meaning, coherence, naturalness, fit and appropriateness (1–5 each). Preserve reviewer comments and warnings.
- Target: all required phrase IDs represented, no invalid timing windows, no unapproved text substituted, and an approved candidate judged singable by a human. A creative rewrite need not match the exact syllable count of the original.

### Exit gate
An approved, versioned LyricsPlan exists and can be passed to the melody engine; regeneration and manual editing work. If no real LLM is available, allow human-authored lyrics and label automated generation blocked. Document language limitations and third-party data handling.

<!-- PAGE -->
## 05 / Phase 3 — AI music director

**Goal:** Compose a new vocal arrangement that complements the locked instrumental track. Retain the recognisable musical feel without copying every vocal note.

### Implementation tasks
- Create a MelodyPlanner interface accepting MusicAnalysis, approved LyricsPlan, creativity, voice range and seed. Return a validated MelodyPlan plus MIDI and optional guide audio. Use the original melody as a soft prior, not a fixed target.
- Derive phrase windows, metre, strong beats, chord intervals and cadence targets. Where chord detection is uncertain, allow manually imported chord charts or conservative reference-guided planning. Do not hard-code a major/minor scale onto modal or raga-based music.
- Start with a deterministic constrained-search or dynamic-programming baseline. Generate note candidates from chord/scale context and reference contour; score chord compatibility, register, interval size, stress alignment, rhythm, repetition and phrase endings. Allow passing tones, syncopation, rests and tasteful ornamentation.
- Map phonemes/syllables onto note durations. Support one syllable across several notes, several short syllables in a beat, breath gaps and sustained vowels. Avoid notes outside voice capabilities; permit explicit portamento and pitch curves only if downstream provider supports them.
- Implement low creativity (reference-oriented), balanced (moderate changes) and high (more original contour and rhythm, still chord-aware). Never change the backing track to fit a new melody. Use bounded search/seeded candidate generation and produce multiple distinct arrangements.
- Add optional backing harmony plan with chord-aware intervals and independent voice ranges; omit unsupported harmonies instead of simulating them falsely. Export standard MIDI with timing/tempo map and a separate phoneme/lyrics sidecar; preserve seconds-to-beat mapping.
- Add a scoring report and a guide audition (label synthesized guide tones as guides, not AI singing). Provide a manual override for note pitch, start/end and phrase boundaries. Keep director independent from singer providers.

### Validation and deliverables
- Test MIDI round-trip, beat conversion, variable tempo handling, overlapping notes, rests, note ranges, phrase boundaries, melisma, harmony collision and reproducible seeds. Reject missing or invalid time ranges; treat intentional dissonance separately from errors.
- Evaluate three distinct plans on the same licensed clip; record note/pitch differences, chord-context checks, timing fit and listener preference. Include low-confidence chord cases and no-reference melody mode.
- Deliver `melody.json`, `melody.mid`, optional guide.wav, planning report and a CLI such as `relyric plan-melody PROJECT --creativity balanced --seed 42`.

### Exit gate
At least one playable, validated plan has lyrics mapped to feasible notes and fits the original accompaniment duration. The three creativity modes have meaningful differences; human review confirms at least one plan is musically plausible. No singing quality claim is made before Phase 4.

<!-- PAGE -->
## 06 / Phase 4 — AI singing synthesis

**Goal:** Generate fresh, expressive vocals using a licensed voice and the approved lyrics/melody, rather than cloning the original singer.

### Model selection and integration
- Evaluate score-conditioned systems such as DiffSinger, reference-guided systems such as YingMusic-Singer-Plus, and licensed commercial alternatives. These are candidates, not guaranteed compatible dependencies. Verify current documentation, weights, language coverage, MIDI/phoneme control, consent rules, commercial licences, offline/API availability and GPU requirements before use.
- Prioritise score-conditioned synthesis for creative arrangements. If a reference-conditioned model is chosen, use an authorised guide/reference compatible with the plan and a permitted voice; never assume it preserves arbitrary new notes or accepts a particular language.
- Implement SingingProvider capabilities: supported languages, voices, input types, expression controls, sample rate, limits, estimated resource needs and licence status. Define `synthesize(plan, lyrics, voice, settings)` returning audio, timings, warnings and provenance.
- Build pronunciation adapter (G2P or phoneme dictionary), handle melisma, punctuation, sustained vowels and breaths. Provide manual pronunciation overrides. Preserve timing offsets and prepare phrase-level synthesis if full-track generation is impractical; crossfade boundaries carefully and retain dry vocal output.
- Start with one licensed voice and one supported language. Add selectable style, dynamics, vibrato and harmony only where actually controllable; expose capabilities in metadata. Never advertise an unsupported control as effective.
- Generate three vocal candidates when feasible (e.g., reference-oriented, balanced and expressive) with different plans or seeds. Maintain stable melody-to-audio provenance; cache expensive work and bound GPU memory, execution time, retries and cost. A real single candidate is enough to prove the core path before expanding.
- Validate audio length, silence, NaN samples, clipping, voice entry timing and sample rate. Save dry stems aligned to the original track. Do not use ordinary TTS as a fake singing replacement.

### Validation and deliverables
- Test capability checks, unavailable voices, missing weights, unsupported language, out-of-range notes, cancellation, timeout and resource exhaustion; integration-test actual synthesis on permitted lyrics and melody.
- Produce candidate directories with vocal.wav, synthesis.json, timing.json, model/voice provenance and licensing details. Record real wall-clock time, peak resource usage where measurable and any quality limitations.
- Human audition: pronunciation, melody adherence, timing, naturalness, emotional expression and artefacts. Compare two or more candidates if available; do not claim superiority over the original singer from automated scoring alone.

### Exit gate
A real, audible AI-sung clip with new lyrics fits the accompaniment using a permitted voice. If no licensed compatible model runs, report the precise blocker, retain the Phase 3 artifacts and do not mark Phase 4 complete. No unauthorised vocal likeness replication.

<!-- PAGE -->
## 07 / Phase 5 — Audio production and quality evaluation

**Goal:** Rank generated vocals, mix the selected performance into the locked accompaniment and produce a high-quality downloadable song.

### Implementation tasks
- Define an evaluation interface with objective checks (duration, alignment, clipping, silence, pitch deviation from the chosen plan, onset timing, and lyric intelligibility proxy) plus human listening scores. Use confidence and missing-data flags; never confuse ASR accuracy with perceptual singing quality.
- Score candidate fit against the generated melody and instrumental context, not closeness to the original singer. Normalize only meaningful metrics, retain raw scores and allow human preference to override automated ranking. Label any ranking as a heuristic.
- Make instrumental.wav immutable. Mix by aligning dry vocals to the original timeline, using explicit offsets and fades. Process vocals with configurable gain, EQ, compression, de-essing and reverb; add harmony stems only when generated and approved. No pitch-shifting, time-stretching or replacement of accompaniment under Music Lock.
- Preserve instrumental level by default; if final mastering requires global attenuation/limiting, document the gain change and offer a mix with locked backing and no master-bus effects. Distinguish immutable source preservation from the final mixed waveform, which necessarily differs from the source.
- Export WAV (lossless master) and MP3 (listening copy) using FFmpeg with configurable quality. Avoid clipping and excessive limiting; measure LUFS/true peak with an appropriate meter where available. Offer a configurable starting target around -14 LUFS integrated and ≤-1 dBTP, not a universal mastering rule; report actual measurements, especially for short clips.
- Create before/after audio, instrumental-only and vocal-only audition outputs; provide selected candidate, gain controls, mix revision, processing log and export manifest. Record any residual vocals from separation and warn if they are audible.
- Support re-mix without rerunning singing synthesis, content hashes and explicit approval before export. Include rights metadata and generated-audio disclosure in export documentation where applicable.

### Validation and deliverables
- Test alignment with synthetic impulses, stereo/mono handling, peak bounds, gain changes, deterministic mix settings, corrupt input, output codec and source hash preservation. Verify output duration matches expected track duration within documented encoding delay/tolerance.
- Run end-to-end on a licensed 20–30 second clip. Listen to the actual mix; compare with the original accompaniment and dry vocals. Record a reviewer rubric (meaning, rhythm fit, pronunciation, naturalness, emotional appeal, mix clarity; 1–5).
- Deliver final.wav, final.mp3, evaluation.json, mix.json and export_manifest.json, plus the exact reproducible CLI command. Keep input and intermediate provenance available.

### Exit gate
At least one fully transformed, playable clip contains new approved lyrics, fresh licensed AI vocals and the retained accompaniment; all files decode, no unintended clipping is detected and the accompaniment source hash is unchanged. A human reviewer accepts the result or documents required revisions. Only then expand to the full web application.

<!-- PAGE -->
## 08 / Phase 6 — Full-stack application

**Goal:** Turn the verified engine into a usable, secure music transformation studio with durable asynchronous jobs and transparent rights handling.

### Application experience
- Build a responsive Next.js studio: project list, upload/rights declaration, original playback, separated stems, analysis review, editable lyrics, creativity/style/voice controls, generation progress, candidate auditions, selected vocal mixer, export/download and project deletion. Include keyboard navigation, accessible labels and clear loading/error states.
- Use WaveSurfer.js or a compatible waveform component with synchronized time axes, A/B playback and phrase-level preview. Ensure mobile layouts work; do not present non-functional buttons or fabricate waveforms/progress.
- Show confidence, supported language/voice combinations, model availability, cost estimate when known and rights warnings. Allow explicit confirmation before external processing or paid generation; maintain approved lyric/melody versions.

### API, persistence and operations
- Implement FastAPI endpoints: POST /projects; POST /projects/{id}/uploads; GET /projects/{id}; POST /projects/{id}/jobs; GET /jobs/{id}; POST /jobs/{id}/cancel; PATCH /projects/{id}/lyrics; POST /projects/{id}/candidates/{candidate_id}/select; POST /projects/{id}/exports; GET authorised artifact/download endpoint; DELETE /projects/{id}. Use OpenAPI schemas, validation and consistent error codes.
- Use PostgreSQL migrations for users, projects, rights records, artifacts, jobs, lyric/melody versions, candidates and exports. Keep audio in private filesystem/S3-compatible storage, not database blobs. Add local development mode with clear authentication boundaries; enforce ownership before public or multi-user deployment.
- Use Redis/Celery or an equivalent durable queue for GPU work; job states queued/running/succeeded/failed/cancelled with stage progress. Add idempotency keys, checkpoint reuse, cancellation, worker heartbeats, bounded retry, stale-job recovery and per-user quotas. Do not hold HTTP requests open for model generation.
- Secure uploads and storage: content decoding, size limits, random paths, no shell interpolation, short-lived signed URLs, authorization, secret management, rate limiting, retention/deletion and minimal private logs. Treat filenames, lyrics and metadata as untrusted. No publicly shared generated catalogue by default.
- Provide Docker Compose, health/readiness endpoints, structured logs, worker/GPU metrics, backup/restore notes, model cache setup and CI for lint/type checks/tests. Separate API and GPU worker resources; avoid auto-deploy without approval.

### Exit gate
Run Playwright end-to-end for upload → analysis → lyric approval → melody → real vocals → selection → export, plus failure, retry, cancellation, deletion and cross-user isolation. Demonstrate actual audio outputs, responsive UI, successful migrations and restart recovery. Document any environment-limited tests. No public launch before rights and security review.

<!-- PAGE -->
## 09 / Phase 7 — Indian-language support and production hardening

**Goal:** Expand to Hindi, Punjabi, Bhojpuri and other regional languages using genuine linguistic and musical support, then optimise for production.

### Language and music implementation
- Start with Hindi; choose the next language based on data, voice and model availability. Build per-language capability flags. Support Devanagari, Gurmukhi and romanised text where appropriate; preserve original script alongside transliteration and normalized pronunciation input. Do not assume one language's phoneme inventory works for another.
- Implement pluggable language packs for normalization, tokenization, syllable estimation, G2P, schwa deletion where appropriate, vowel length, nasalization, stress, rhyme, code-switching and pronunciation overrides. Validate with native speakers; avoid simplistic syllable counting for all Indian languages.
- Extend director for relevant musical patterns: non-Western scales/modes, taal, expressive pitch bends, meend, murki and gamak where the chosen synthesis model supports them. Chord/key analysis must permit uncertainty and manual overrides; not all Indian music is chord-driven.
- Benchmark licensed multilingual singing models first. If fine-tuning is required, prepare a documented opt-in vocalist dataset with explicit training, synthetic voice, commercial-use, retention and withdrawal terms. Record dataset provenance, licenses, data splits, speaker permissions and training configurations. Never scrape celebrity vocals to train imitation.
- Build evaluation sets with permitted songs/phrases across language, tempo, genre, vocal register and code-switching. Use native listener panels to assess pronunciation, idiom, musical fit and naturalness. Track language-specific failures and regression samples; do not enable a language merely because the LLM can write it.

### Scale and release engineering
- Benchmark full-length songs as well as clips; record stage latency, cost per processed audio minute, GPU VRAM, concurrency and failure rate. Optimize chunking, model reuse, batching and quantization only after measuring quality impact. Cache by content/config/model version with user isolation.
- Add deployment profiles for CPU/GPU, observability dashboards, quotas, queue backpressure, recovery drills and data lifecycle controls. Run security review, dependency scanning, model licence audit and accessibility checks. Document support/escalation and rollback procedures.
- Add explicit capability gating for unsupported languages or voices; provide a human-authored lyric/manual melody fallback without falsely claiming AI singing support. Preserve previously supported languages through regression tests.

### Exit gate
Release each language only when real licensed singing works on representative permitted material, native reviewers approve pronunciation and musical fit, and rights checks pass. Production readiness requires measured performance/cost, secure access, deletion, reliable recovery and documented limitations. Hindi/Punjabi/Bhojpuri are roadmap targets, not promised model capabilities.

<!-- PAGE -->
## 10 / Rights, quality and release gates

### Rights-by-design (all phases)
- Keep separate permissions for the sound recording/master, underlying musical composition, existing lyrics/adaptation, and vocal identity/performance. A new singer or new lyrics do not remove rights in retained music. User declaration alone may not be enough for public/commercial distribution.
- For India, have qualified counsel review the Copyright Act, 1957, including adaptation/reproduction rights, moral rights, fair dealing and the cover-version framework. Do not assume an ordinary cover licence permits substantial lyric rewriting. Laws vary across release territories; no legal clearance is implied by this specification.
- RightsManifest should include ownership/licensor, track/source, allowed modification, recording reuse, distribution territories, commercial scope, expiry, evidence location, voice consent, reviewer and approval state. Distinguish private processing permission from public release permission; block unknown, expired or incompatible rights for the requested action.
- Require separate opt-in for uploading to external model providers, training/fine-tuning and public sharing. Provide consent records, takedown/reporting process, export audit history, deletion and retention policy. Review privacy, provider terms and local law before launch.
- MODEL_REGISTRY.md must track model repository, version/checkpoint hash, code licence, weights licence, dataset constraints, permitted uses, attribution, language/voice capabilities, hardware, verification date and reviewer. No assumed commercial permission from an open-source code licence alone.

### Cross-phase quality gates
- Engineering: unit tests, contract/schema tests, actual provider integration tests where possible, reproducible environment, deterministic fixtures, useful errors, no embedded secrets, immutable source checksums, no mock output in production.
- Musical: accompaniment unchanged as source, alignment validated, lyric meaning and pronunciation reviewed, creativity demonstrably affects melody, real vocals fit original music, no clipping or unreported residual vocals. Use subjective listening and objective diagnostics together.
- Security: authorised access to audio and metadata, upload limits, safe subprocess arguments, no arbitrary remote URL fetching, private storage, job isolation and secure deletion policy. Validate rights before processing and export.
- Evidence: every completed phase has a dated STATUS.md entry with commands, results, actual output files, known defects, model versions, resource use and reviewer notes. Use PASS / FAIL / BLOCKED / NOT RUN accurately.

### Milestones
- Phase 1: real separated stems and analysis; Phase 2: approved lyrics; Phase 3: valid creative melody; Phase 4: real fresh singing; Phase 5: playable mixed 30-second transformation; Phase 6: tested web studio; Phase 7: individually validated language releases.
- Stop expanding features if the previous gate fails. Fix the smallest blocking issue first. Full-track processing, production SLAs and multilingual support depend on measured performance, permissions and hardware, not a fixed calendar promise.

<!-- PAGE -->
## 11 / Codex execution handoff

### Initial instruction to paste into Codex
```text
Read ReLyric_AI_Codex_Specification.md in the repository root.
Treat it as the implementation contract for all seven phases.
Inspect the repository and environment, then create/update AGENTS.md,
STATUS.md and the architecture, roadmap, model and rights documents.
Start Phase 1. Implement a working local CLI and real audio pipeline
using an original or authorised fixture. Run tests and report evidence.
Do not build the frontend before the Phase 5 quality gate. Work through
phases in order, using the acceptance criteria. Do not fake AI output,
clone unauthorised voices, spend money, or deploy publicly without
permission. If blocked, document the exact issue and smallest next step.
```

### Repeatable phase instruction
```text
Read AGENTS.md, STATUS.md and the specification. Inspect current changes
and the previous phase evidence. Implement the next incomplete phase
only, preserving existing functionality. Run its unit, integration and
smoke tests. Update documentation and STATUS.md with commands, evidence,
limitations, rights/model decisions, and the next action. If a gate fails,
fix it or mark it BLOCKED; do not report a fabricated success.
```

### Suggested CLI contract (implement progressively)
```text
relyric doctor
relyric analyze INPUT --project-id demo --rights-manifest RIGHTS.json
relyric generate-lyrics demo --mode meaningful --language en
relyric approve-lyrics demo --version VERSION
relyric plan-melody demo --creativity balanced --seed 42
relyric synthesize demo --voice LICENSED_VOICE --candidates 3
relyric evaluate demo
relyric mix demo --candidate CANDIDATE_ID
relyric export demo --formats wav,mp3
```

Commands above are proposed interfaces, not claims that they already exist. Adjust arguments when needed and update README with the actual commands. Store secrets in environment variables; do not put API keys in prompts or files committed to Git.

### Final definition of done
A user with documented rights can upload a song, create and approve meaningful lyrics, generate a compatible but creatively improved AI vocal performance, audition alternatives and export a playable version with the original instrumental preserved. The system supports real processing, verified model permissions, transparent limitations, tested recovery and deletion, and honest quality reporting. Each new language is enabled only after its own synthesis and listener validation.
