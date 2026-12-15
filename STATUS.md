# Status — 2026-12-15 (Asia/Calcutta)

**Project setup and Phase 1 engineering slice implemented. Overall specification is not complete.**
Real local separation and transcription run successfully on a permitted 25-second
singing fixture. The user reported a positive listening review of this clip on
2026-12-15. Phase 1's broader musical-validation gate remains open: annotated
quality benchmarking and structural analysis are not complete.
Phases 2–7 have not been started; the web studio is gated by Phase 5.

## Environment inspected

- Initial repository: specification only; no existing source or runnable project.
- At initial setup, `.git` was an environment-owned read-only placeholder rather than
  an initialized Git repository. No branch reset or deployment was performed.
- Linux x86_64 / WSL2, Python 3.10.12, Node 24.10.0, npm 11.6.1.
- FFmpeg/ffprobe 4.4.2 (Ubuntu build), approximately 11 GiB RAM, 800 GiB free disk initially.
- No `nvidia-smi`; CPU PyTorch 2.8.0+cpu selected. CUDA/Windows not tested.
- Isolated `.venv`, pinned core and optional model dependency locks; no paid provider.
- Initial network sandbox blocked package/model hosts. Explicit approved installation
  and download commands succeeded outside the network sandbox. Audio inference itself
  ran locally inside the sandbox, with no external upload.

## Implemented

Installable CLI, Linux/Windows setup scripts, configuration, Pydantic contracts,
rights bound to source hashes, immutable original/stem copies, content-based decoding,
size/duration limits, sample alignment, heuristic DSP, optional scientific Demucs,
optional local Whisper, imported corrected transcript, stage progress, job attempts,
project locks, atomic metadata, integrity-checked resume, cancellation, deletion,
fixture generator, tests, build configuration, CI workflow, architecture/rights/model
documents and ADRs. No placeholder AI outputs or web controls.

## Evidence

### Real singing fixture — PASS for engineering execution

Karissa Hobbs, *Let's Go Fishin'*, CC BY 3.0 per the track-specific librosa record.
The local excerpt covers original seconds 30–55. Attribution, original OGG hash, clip
hash, processing rights and derivation are preserved in `workspace/fixtures/fishin/`.
No public release, training or voice-cloning permission is asserted. See fixtures/README.md.

```bash
.venv/bin/python scripts/fetch_validation.py --fixture --demucs-research --whisper
.venv/bin/relyric analyze workspace/fixtures/fishin/clip.wav --project-id fishin-validation \
  --rights-manifest workspace/fixtures/fishin/rights.json \
  --checkpoint workspace/models/955717e8-8726e21a.th --scientific-use \
  --whisper-checkpoint workspace/models/tiny.en.pt --language en
```

Actual outputs:

- `workspace/projects/fishin-validation/source/original.asset` — preserved input.
- `workspace/projects/fishin-validation/stems/instrumental.wav` — real separated estimate.
- `workspace/projects/fishin-validation/stems/vocals.wav` — real extracted vocals.
- `workspace/projects/fishin-validation/analysis/analysis.json` — DSP and unreviewed local ASR.
- `workspace/projects/fishin-validation/manifest.json` — provenance, rights, hashes, jobs.
- `workspace/reports/fishin-validation-progress.jsonl`, `fishin-validation-cli.json`,
  `fishin-validation-resources.txt` — actual command evidence.

Demucs 4.0.1 / htdemucs; Whisper 20250625 / tiny.en; PyTorch/Torchaudio 2.8.0+cpu.
Combined CLI wall time: **31.52 s**; maximum resident set: **1,772,536 KiB** (about 1.69 GiB),
measured by `/usr/bin/time -v`. Initial separation/DSP-only run: 29.20 s / 1,678,572 KiB.
Two CPU threads, seven-second Demucs segments, zero random shifts. No speed SLA is implied.

### Human listening review — PASS for the reviewed clip

On 2026-12-15 (Asia/Calcutta), the user reported the following after being directed
to the `fishin-validation` instrumental and vocal stems listed above:

- Singer audible in instrumental: **none**.
- Instrumental quality: **clean**.
- Vocal clarity: **clear**.

This is a subjective user review of one 25-second clip, not an automated measurement
or an independent assistant audition. It supports acceptable perceived separation
for this clip; it does not establish zero measurable residual vocals, general-song
quality, transcription accuracy, or AI singing quality. No numerical listening
scores were supplied. Annotated separation and tempo/key benchmarks remain NOT RUN.
This update only records review evidence; no code changed and tests were not rerun.

### Deterministic DSP fixture — PASS

```bash
.venv/bin/relyric fixture
.venv/bin/relyric analyze workspace/fixtures/synthetic/original.wav --project-id synthetic-validated \
  --rights-manifest workspace/fixtures/synthetic/rights.json \
  --instrumental workspace/fixtures/synthetic/instrumental.wav \
  --vocals workspace/fixtures/synthetic/vocals.wav
```

24-second stereo tone/click fixture: **120.1853 BPM** versus 120 (0.1853 BPM error);
**C major** hypothesis matches the constructed triad. This single easy fixture is not a
general key-accuracy benchmark. Generated tones cannot validate singing or separation.

### Checks

| Command | Result |
| --- | --- |
| `RELYRIC_RUN_MODELS=1 .venv/bin/python -m pytest -q --junitxml=workspace/reports/all-tests.xml` | **PASS — 44 tests**, including real Demucs + Whisper inference; 34.50 s |
| `.venv/bin/ruff check .` | **PASS** |
| `.venv/bin/python -m pip check` | **PASS**, no broken requirements |
| `.venv/bin/python -m build --no-isolation` | **PASS**, wheel + source distribution |
| `PIP_NO_INDEX=1 bash scripts/setup.sh` | **PASS**, setup rerun against installed pinned dependencies |
| Repeat identical `fishin-validation` analyze command | **PASS**, all four stages reused after checksum verification |
| `.venv/bin/python scripts/verify_artifacts.py workspace/projects/synthetic-validated workspace/projects/fishin-validation --output docs/reports/phase1-artifacts.json` | **PASS**, finite aligned stems, no samples at/above full scale, unchanged source hashes |

Build outputs: `dist/relyric_ai-0.1.0-py3-none-any.whl` and `dist/relyric_ai-0.1.0.tar.gz`.
Machine-readable checks are in `docs/reports/phase1-artifacts.json`; local test/build/setup
logs are in `workspace/reports/`. Real stems each contain exactly **1,102,500 frames**
at 44.1 kHz, stereo, with peaks **0.82350** instrumental and **0.62657** vocals.
Whisper returned three unreviewed segments. Real-song BPM/key estimates are not scored
as correct because no ground truth is available. Synthetic tempo/key evidence is above.

The ordinary suite skips the one opt-in model integration test unless `RELYRIC_RUN_MODELS=1`.
CI workflow is provided; remote CI has not run. Windows setup and CUDA: NOT RUN.

## Open gates and next action

- **BLOCKED for commercial model use:** Demucs weights are restricted to scientific
  purposes by the upstream maintainer. Obtain suitable permission or validate a
  separately licensed alternative; supplied authorised studio stems remain supported.
- **PASS for this clip's user audition:** no singer heard in the instrumental,
  clean instrumental quality, and clear vocals; see the dated listening review above.
- **NOT RUN:** annotated singing separation metrics, residual-vocal measurement
  and annotated real-song tempo/key accuracy. The listening review does not replace
  these measurements.
- **UNAVAILABLE:** verified sections/downbeats. Chords, activity boundaries and pitch
  are conservative DSP estimates with limitations, not reliable musical annotations.
- **NOT APPROVED:** Whisper words require human correction; no lyric plan exists.
- **NOT STARTED:** lyric generation, creative melody, licensed AI singing, mixing/export,
  full-stack UI and Indian-language release validation.

Smallest next step: add the missing structural analysis/manual annotation path,
review/correct the saved transcript, benchmark against reviewed annotations, and
resolve provider permissions for the
intended usage. Then open Phase 2 using adaptation-authorised material and explicit
human lyric approval. Do not build the frontend before the Phase 5 quality gate.
