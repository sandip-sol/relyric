# Model and provider registry

Verification date: **2026-12-15**. Reviewer: Codex development source/document checks;
not legal counsel. No model output is evidence of commercial clearance or singing quality.

| Provider | Code / weights | Version and checkpoint | Capability / constraints |
| --- | --- | --- | --- |
| Supplied stems | Caller must authorise recording/composition/stems | adapter 1; source hashes in manifest | Preserves supplied studio source bytes. No AI separation claim. |
| Demucs | MIT code; official maintainer restricts pretrained weights to scientific purposes | package 4.0.1; htdemucs `955717e8-8726e21a.th` | Real local CPU separation tested. Explicit `--scientific-use`; no commercial clearance. |
| Whisper | MIT code **and** weights per upstream README | package 20250625; `tiny.en.pt` | Local English ASR. Singing accuracy unverified; corrections required. |
| Librosa DSP | ISC library; no learned checkpoint used | librosa 0.11.0, NumPy 2.2.6, SciPy 1.15.3 | Beats, major/minor hypothesis, coarse triads, contrast sections, energy phrases, YIN contour. No singing or voice model. |
| LLM, singing, Basic Pitch, BS-RoFormer | Not selected/verified | none | Unavailable; not installed or represented as working features. |

## Demucs evidence

[Repository](https://github.com/facebookresearch/demucs),
[code licence](https://github.com/facebookresearch/demucs/blob/main/LICENSE),
[maintainer's weights statement](https://github.com/facebookresearch/demucs/issues/327),
[checkpoint registry](https://github.com/facebookresearch/demucs/blob/main/demucs/remote/files.txt).
The original repository is archived. Upstream describes training on MUSDB HQ plus 800
additional songs. Dataset permissions do not establish blanket commercial rights for
this product. Do not redistribute the weights or enable commercial service use here.

Official checkpoint URL:
`https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th`

Full downloaded SHA-256, verified against upstream's filename prefix and pinned by the adapter:
`8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4`.
PyTorch pickle loading requires trusted, verified weights; never accept arbitrary uploads
as model files. This adapter does not download weights during processing.

Audio input is converted internally to the model's stereo 44.1 kHz rate. Mono outputs
are explicitly downmixed back; original working duration/channels are restored. Float
stems retain model levels without silent normalization. CPU uses two threads, seven-second
segments, zero random shifts, one job. CUDA device selection exists but is untested.
Observed resource use, timings and scores on three controlled mixes are in STATUS.md.
There is no language-specific separation quality guarantee.

## Whisper evidence

[Repository and explicit code/weights MIT statement](https://github.com/openai/whisper#license),
[checkpoint URLs and hashes](https://github.com/openai/whisper/blob/main/whisper/__init__.py),
[model card](https://github.com/openai/whisper/blob/main/model-card.md).

English `tiny.en` checkpoint SHA-256:
`d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03`.
The worker verifies official hashes before loading. This integration does not use
remote inference. Multilingual Whisper models exist upstream, but only English tiny
is selected for this validation; no Hindi/Punjabi/Bhojpuri product capability is claimed.
ASR is trained for speech, can hallucinate over music, and does not validate pronunciation
or lyric rights. Word error rate was 22–67% on three sung English test mixes. Whisper's
temperature retry is enabled with a fixed seed to stop repetition loops. No provider fees; local CPU/storage cost is operator-managed.

## Optional scientific model setup (Linux CPU)

```bash
.venv/bin/python -m pip install torch==2.8.0+cpu torchaudio==2.8.0+cpu \
  --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-models.lock
.venv/bin/python scripts/fetch_validation.py --fixture --demucs-research --whisper
.venv/bin/relyric analyze workspace/fixtures/fishin/clip.wav --project-id fishin-phase1 \
  --rights-manifest workspace/fixtures/fishin/rights.json \
  --checkpoint workspace/models/955717e8-8726e21a.th --scientific-use \
  --whisper-checkpoint workspace/models/tiny.en.pt --language en
```

The core lock excludes ML dependencies; the optional lock records tested transitive
versions. PyTorch CPU packages use their own index. Windows/CUDA model installation is
not validated; avoid treating this Linux model lock as a cross-platform GPU setup.
Keep MIT notices when redistributing model code. Keep the fixture's CC BY attribution
and derivation notes with any permitted fixture copies. No voice licence is involved
because this phase does not synthesize or clone any voice.
