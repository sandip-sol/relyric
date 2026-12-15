# Status — 2026-12-15 (Asia/Calcutta)

**Phase 1 exit gate: PASS (version 0.2.0), for private scientific validation.** A real
authorised singing recording decodes, real separation completes, analysis is persisted
and the original is traceable by hash. Phase 1 is not cleared for commercial use: the
Demucs weights are research-only (BLOCKED below). Phases 2–7 have not been started;
the web studio is gated by Phase 5.

## Phase 1 completion — version 0.2.0

Added since 0.1.0: human review import, `benchmark` command, reference-based separation
scores, residual-vocal estimate, section heuristic, untimed supplied lyrics, and an
annotated benchmark on openly licensed real recordings.

### Annotated benchmark

`docs/reports/phase1-benchmark.json`. Items were fixed before scoring; labels are
independent of ReLyric. These are small samples and do not predict other songs.

| Measurement | Material | Result |
| --- | --- | --- |
| Tempo within 2 BPM | 24 labelled tone/click fixtures, 70–162 BPM | **24/24**, largest error 0.27 BPM |
| Tempo within 2 BPM | 8 full CC BY instrumentals, composer-published BPM | **8/8**, largest error 1.05 BPM |
| Key, exact | 24 labelled tone fixtures, all major/minor keys | **24/24** |
| Key, exact | 20 unaccompanied sung scales/excerpts, written key | **9/20 (45%)**; weighted score 0.51 |
| Separation, SI-SDR gain | 3 controlled mixes of real singing and real music | median **20.7 dB** instrumental, **21.4 dB** vocals |
| True vocal leakage left in instrumental | same 3 mixes | **−38.5, −30.1, −37.3 dB** relative to the vocals |
| Residual estimate without references | same 3 mixes | **−38.1, −29.2, −38.6 dB** |
| Whisper tiny.en word error rate | same 3 mixes, known words | **22%, 67%, 33%** |

- **Key detection is not reliable on real singing.** Unaccompanied voice is harder than
  the accompaniment the pipeline normally uses, and singers may have transposed, but no
  annotated accompanied recordings were tested. Treat every key as a suggestion.
- **Transcripts need human correction.** On these mixes, between one word in five and two in three were wrong.
- The mixes join unrelated recordings at equal loudness. Real productions with reverb
  and backing vocals are harder to separate.
- The tempo steadiness limit (0.15 beat), the residual formula and Whisper's retry
  setting were corrected after seeing the first run. First-run results: tones 23/24,
  real tempo 7/8, word error rate 22%, 67% and 311%.

### Defects found by the benchmark and fixed

1. Whisper end times can pass the end of a recording, which failed the whole
   transcription stage. They are now trimmed with a warning.
2. Float WAV headers contained the current time, so identical audio hashed differently.
   This broke fixture reproducibility and resuming a half-published separation.
3. Whisper could loop ("O, O, O…") because its own retry was disabled. It is enabled
   with a fixed seed, and remaining loops are reported.
4. Tempo was rounded to a grid about 3 BPM wide. Steady beats now give a fitted tempo.

### Real song — `workspace/projects/fishin-phase1`

*Let's Go Fishin'* excerpt, same fixture as below. 32.69 s wall time, 1,730,872 KiB peak.
Both stems are sample-identical to the `fishin-validation` stems the user reviewed, so
that listening review (no singer heard, clean, clear) was imported with its source.
Residual estimate: −27.3 dB, just above its −28.7 dB floor. Tempo estimate 117.5 BPM with
uneven beats; key estimate A# major. Neither has been checked by a musician. No section
boundary was found in the 25-second clip.

### Checks

| Command | Result |
| --- | --- |
| `RELYRIC_RUN_MODELS=1 .venv/bin/python -m pytest -q --junitxml=workspace/reports/all-tests.xml` | **PASS — 90 tests**, including real Demucs + Whisper; 53.50 s |
| `.venv/bin/ruff check .` and `.venv/bin/ruff format --check .` | **PASS** |
| `.venv/bin/python -m build --no-isolation` | **PASS**, `dist/relyric_ai-0.2.0*` |
| `.venv/bin/python -m pip check` | **PASS** |
| `.venv/bin/python scripts/phase1_benchmark.py --models --output docs/reports/phase1-benchmark.json` | **PASS**, 152.32 s, 1,719,504 KiB peak |
| Repeat `fishin-phase1` analyze after importing the review | **PASS**, four stages reused |
| `.venv/bin/python scripts/verify_artifacts.py workspace/projects/synthetic-phase1 workspace/projects/fishin-phase1 --output docs/reports/phase1-artifacts.json` | **PASS** |

Windows setup, CUDA and remote CI: **NOT RUN**.

## Open items and next action

- **BLOCKED for commercial use:** upstream restricts the Demucs weights to scientific
  purposes. Obtain permission, validate a separately licensed separator, or use supplied
  authorised studio stems, which remain supported.
- **UNAVAILABLE:** automatic downbeats, with no verified estimator. They can be entered
  through the review path.
- **UNVERIFIED:** chords, vocal phrases, pitch and sections have no real-music labels.
  Sections were tested only on constructed audio.
- **NOT RUN:** musician annotation and corrected transcript for `fishin-phase1`. A draft
  and checklist are in `workspace/projects/fishin-phase1/analysis/`.
- **NOT STARTED:** lyric generation, creative melody, AI singing, mixing/export, web
  studio and Indian-language validation.

Next: Phase 2 (lyrics). It needs material whose rights allow lyric adaptation, which the
current song's manifest does not grant, plus a corrected transcript and human lyric approval.

# Earlier evidence — version 0.1.0

Kept as recorded. Version 0.2.0 refuses to resume 0.1.0 projects; their files are unchanged.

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
