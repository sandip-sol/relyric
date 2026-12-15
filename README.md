# ReLyric AI

Local-first audio intelligence foundation for **Same music. Better words. Greater meaning.**

The Phase 1 CLI is implemented. This is not yet a lyrics generator, AI singer or web studio.
See [STATUS.md](STATUS.md) for actual validation results and gates. The seven-phase
[specification](ReLyric_AI_Codex_Specification.md) remains the implementation contract.

Phase 1 passed its exit gate for private scientific validation: **90 tests pass**,
including real CPU separation and transcription of a 25-second CC BY singing recording.
Separation and tempo scored well on a small annotated benchmark. Key detection (9 of 20
on real singing) and transcription need human checking. Commercial use is blocked by the
separation model's licence.

## Setup

Python 3.10–3.12, FFmpeg and ffprobe on PATH are required. Python 3.10/Linux is the
tested target. Install FFmpeg with your OS package manager. No GPU or paid API is
needed for supplied-stem analysis. Setup downloads Python packages, not audio/models.

```bash
bash scripts/setup.sh
source .venv/bin/activate
relyric doctor
```

Windows PowerShell: `./scripts/setup.ps1`, then `./.venv/Scripts/Activate.ps1`.
Windows setup is supplied but has not been executed in this Linux environment.
Dependencies are pinned in `requirements.lock`; editable installation does not resolve
additional packages. FFmpeg is an external dependency; its tested version is in STATUS.

## Run the deterministic DSP demonstration

```bash
relyric fixture
relyric analyze workspace/fixtures/synthetic/original.wav --project-id synthetic-phase1 \
  --rights-manifest workspace/fixtures/synthetic/rights.json \
  --instrumental workspace/fixtures/synthetic/instrumental.wav \
  --vocals workspace/fixtures/synthetic/vocals.wav
relyric status synthetic-phase1
```

This fixture contains mathematical tones and clicks, **not singing**. It tests decoding,
120 BPM estimation, C-major estimation, timeline alignment and immutable sources.
It does not validate source-separation or AI singing quality.

## Your own authorised recording

Use WAV, MP3 or FLAC, mono/stereo, up to 100 MiB and ten minutes by default. Names and
extensions are not trusted: FFprobe and FFmpeg inspect and decode the content.
Create a rights JSON matching [fixtures/rights.example.json](fixtures/rights.example.json),
including SHA-256 digests of the recording **and both stems**. Replace every placeholder;
the example deliberately does not grant permission. Linux: `sha256sum your-audio.wav`.
Windows: `Get-FileHash your-audio.wav -Algorithm SHA256` (lowercase in the JSON).

```bash
relyric analyze song.wav --project-id my-song --rights-manifest rights.json \
  --instrumental instrumental.wav --vocals vocals.wav --language en
```

Supplied stems must use the same mono/stereo layout and full timeline as the song.
Resampling to float32 44.1 kHz is explicit. At most one working sample is padded or
trimmed; larger mismatches fail. Original bytes are separately preserved in `source/`.
Equal length does not prove that supplied stems start at the correct time.

Optional corrected transcript: `--transcript transcript.json`, a JSON array such as:
`[{"id":"line-1","start":0.5,"end":3.0,"text":"Your own words","human_corrected":true}]`.
No transcript means unknown words, not fabricated lyrics. Model ASR is an optional local
Whisper adapter; see [MODEL_REGISTRY.md](MODEL_REGISTRY.md). Untimed words can be supplied
with `--lyrics lyrics.txt` (UTF-8). They are stored and compared, never treated as a transcript.

## Review and score the analysis

```bash
relyric review-template my-song   # writes analysis/review-draft.json and a checklist
relyric review-import my-song     # after you edit the draft
relyric benchmark my-song
```

Fill in only what you checked and leave the rest `null`. Set `basis` to `human` and name the
reviewer and evidence. Automated estimates appear in the checklist, never in the draft, so they
cannot become their own answer key. Importing keeps the raw analysis and writes a separate
reviewed version. Each import replaces the current review, and older versions are kept.

To score separation, supply independent clean recordings on the same timeline. Their hashes
must be covered by a rights manifest:

```bash
relyric benchmark my-song --reference-vocals vocals.wav \
  --reference-instrumental instrumental.wav --reference-rights rights.json
```

Without clean references you still get `residual_vocals`, an estimate of sound shared by both
stems. It does not replace listening.

## Files, retries and deletion

Artifacts live in `workspace/projects/<id>/`. `manifest.json` records rights, input hashes,
working format, settings, models, timings and artifact hashes. `analysis/analysis.json`
contains confidence-labelled estimates; `jobs/` records attempts and failures.
`stems/instrumental.wav` is the locked working accompaniment. Its original supplied
source is preserved byte-for-byte in `source/instrumental.asset`.

Repeat an identical command to resume failed work; successful stages are checksum-verified
and reused. Changed inputs/settings require a new project ID. Jobs are synchronous local
processes with project locks; they are not a durable distributed queue. Ctrl+C cancels a
stage while retaining completed stages. Progress reports stage boundaries, not invented
model percentages. `relyric delete ID --confirm ID` removes a local project, not external
original files or OS backups; it is not a secure disk-erasure guarantee.

Global flags precede the command: `relyric --workspace /private/path --config configs/local.json doctor`.
The CLI uses environment variables from `.env.example` only when exported by your shell.
No private audio or lyrics are uploaded. No models are silently downloaded at runtime.

## Validation and build

```bash
python -m pytest
ruff check .
python -m build --no-isolation
python scripts/phase1_benchmark.py --download --models --output docs/reports/phase1-benchmark.json
```

The benchmark downloads about 85 MB of CC BY recordings into `workspace/` and checks their hashes.
`--models` also needs the optional scientific models. Delete the `bench-*` projects before
rerunning it after a code change, because finished stages are reused.

The wheel and source distribution appear in `dist/`. See [ARCHITECTURE.md](ARCHITECTURE.md),
[ROADMAP.md](ROADMAP.md), and [RIGHTS_POLICY.md](RIGHTS_POLICY.md) before extending the engine.
