# Validation material

`relyric fixture` generates deterministic original mathematical signals under
`workspace/fixtures/synthetic`. These are not singing. Expected tempo: 120 BPM;
tonal hypothesis: C major. The files, hashes and a private-analysis declaration
are generated together. No recordings are committed.

The public singing fixture is **Let's Go Fishin' by Karissa Hobbs**, from *Age of Flowers*,
via librosa's example-data archive. Librosa records a CC BY 3.0 licence in its
[track-specific attribution](https://github.com/librosa/data/blob/main/audio/Karissa_Hobbs_-_Lets_Go_Fishin.txt).
[Original source](https://freemusicarchive.org/music/Karissa_Hobbs/Age_of_Flowers/09_Lets_Go_Fishin).
[Licence](https://creativecommons.org/licenses/by/3.0/).

`python scripts/fetch_validation.py --fixture` explicitly downloads the public OGG,
checks its published SHA-256, and extracts 30–55 seconds to WAV. The original download,
attribution, clip, rights declaration and derivation provenance remain under ignored
`workspace/fixtures/fishin/`. The 25-second excerpt is a real recording of singing.
Its BPM, key, transcription and separated-stem quality have no ground-truth labels.
No voice replication or model-training permission is asserted. The fixture is used
only for local engineering validation, not to authorise product/public distribution.

`python scripts/phase1_benchmark.py --download` fetches the annotated benchmark audio into
`workspace/fixtures/benchmark/` and checks it against `phase1-benchmark.sha256.json`:

- [VocalSet 1.2](https://doi.org/10.5281/zenodo.1442513), CC BY 4.0: real unaccompanied
  singing. Its sheet music supplies the key and word labels.
- Eight instrumentals by Kevin MacLeod ([incompetech.com](https://incompetech.com)),
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The composer publishes their BPM.

Attribution and changes are recorded beside the audio. The same limits apply: no voice
cloning, training or public release.

Synthetic/supplied-stem tests do not replace actual model-backed separation validation.
The optional Demucs download requires `--demucs-research`; see MODEL_REGISTRY.md.
