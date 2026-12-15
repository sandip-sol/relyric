"""Annotated Phase 1 benchmark on openly licensed real recordings plus labelled tones.

The selection below was fixed before any score was computed. Labels are independent of
ReLyric: the dataset's sheet music (keys, words), the composer's published tempo, and
clean source recordings (separation). Run with --download once; audio stays in workspace/.
The separation mixes combine unrelated recordings, so they are controlled tests, not songs.
"""

import argparse
import io
import json
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from relyric import evaluation as score
from relyric.analysis import analyze_music
from relyric.config import Settings
from relyric.contracts import RightsManifest
from relyric.fixtures import make_fixture
from relyric.ingest import decode
from relyric.pipeline import analyze
from relyric.review import benchmark
from relyric.storage import atomic_json, sha256, write_audio

VOCALSET = "https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content"
MUSIC = "https://incompetech.com/music/royalty-free/mp3-royaltyfree/"
ATTRIBUTION = """Local validation material. No endorsement, voice cloning or training is implied.

VocalSet 1.2 (Wilkins, Seetharaman, Wahl, Pardo), CC BY 4.0.
https://doi.org/10.5281/zenodo.1442513
Changes: excerpts joined, resampled, gain-adjusted and mixed with unrelated music.

Music by Kevin MacLeod (incompetech.com), licensed under Creative Commons:
By Attribution 4.0, http://creativecommons.org/licenses/by/4.0/
Titles: {titles}
Changes: excerpted, resampled, gain-adjusted and mixed with unrelated singing.
"""
WORDS = (
    "Row row row your boat gently down the stream "
    "merrily merrily merrily merrily life is but a dream\n"
)
# Composer-published BPM (incompetech pieces.json, retrieved 2026-12-15).
TEMPOS = {
    "Vibe Ace": 130,
    "Cipher2": 150,
    "Carefree": 96,
    "Monkeys Spinning Monkeys": 144,
    "Sneaky Snitch": 87,
    "Fluffing a Duck": 122,
    "Funkorama": 101,
    "Wallpaper": 92,
}
SINGERS = {"f1": "female1", "f5": "female5", "m1": "male1", "m4": "male4"}
KEYS = {  # Written keys in DataSetVocalises.pdf; a singer may have transposed.
    **{
        f"FULL/{folder}/scales/slow_forte/{s}_scales_{k}_slow_forte_a.wav": f"{k.upper()} major"
        for s, folder in SINGERS.items()
        for k in "cf"
    },
    **{
        f"FULL/{folder}/excerpts/straight/{s}_{piece}_straight.wav": key
        for s, folder in SINGERS.items()
        for piece, key in (("row", "C major"), ("dona", "F major"), ("caro", "D major"))
    },
}
MIXES = {
    "bench-f1-vibe-ace": ("female1", "f1", "Vibe Ace"),
    "bench-m4-carefree": ("male4", "m4", "Carefree"),
    "bench-f9-funkorama": ("female9", "f9", "Funkorama"),
}


def takes(folder: str, singer: str) -> list[str]:
    return [
        f"FULL/{folder}/excerpts/{style}/{singer}_row_{style}.wav"
        for style in ("straight", "vibrato")
    ]


class RemoteFile(io.RawIOBase):
    """Range reads from the fixed public archive, avoiding its 2 GB full download."""

    def __init__(self, url: str):
        self.url, self.position = url, 0
        self.size = int(self.fetch(0, 0).headers["Content-Range"].split("/")[1])

    def fetch(self, start: int, end: int):
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        response = urllib.request.urlopen(request, timeout=60)
        if response.status != 206:
            raise ValueError("Server ignored the range request")
        return response

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer):
        end = min(self.position + len(buffer), self.size)
        if end <= self.position:
            return 0
        with self.fetch(self.position, end - 1) as response:
            data = response.read(end - self.position)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


def download(root: Path, pins: dict[str, str]):
    names = sorted({*KEYS, *(n for f, s, _ in MIXES.values() for n in takes(f, s))})
    (root / "vocals").mkdir(parents=True, exist_ok=True)
    (root / "music").mkdir(exist_ok=True)
    missing = [n for n in names if not (root / "vocals" / Path(n).name).exists()]
    if missing:
        with zipfile.ZipFile(io.BufferedReader(RemoteFile(VOCALSET), 1 << 20)) as archive:
            for name in missing:
                if archive.getinfo(name).file_size > 20 * 1024**2:
                    raise ValueError("Unexpectedly large dataset member")
                (root / "vocals" / Path(name).name).write_bytes(archive.read(name))
    for title in TEMPOS:
        path = root / "music" / f"{title}.mp3"
        if not path.exists():
            with urllib.request.urlopen(
                MUSIC + urllib.parse.quote(path.name), timeout=60
            ) as response:
                data = response.read(30 * 1024**2 + 1)
            if len(data) > 30 * 1024**2:
                raise ValueError("Unexpectedly large music file")
            path.write_bytes(data)
    (root / "ATTRIBUTION.txt").write_text(ATTRIBUTION.format(titles=", ".join(TEMPOS)))
    verify(root, pins)


def verify(root: Path, pins: dict[str, str]) -> dict[str, str]:
    files = sorted([*(root / "vocals").glob("*.wav"), *(root / "music").glob("*.mp3")])
    actual = {f"{p.parent.name}/{p.name}": sha256(p) for p in files}
    if pins and actual != pins:
        raise ValueError("Benchmark audio differs from the pinned SHA-256 list")
    return actual


def measured(path: Path, work: Path, settings: Settings):
    """Full-length estimates with no vocal stem supplied."""
    wav, silent = work / "item.wav", work / "silent.wav"
    _, info = decode(path, wav, settings)
    write_audio(silent, np.zeros((info["frames"], 1)), info["sample_rate"])
    return analyze_music(wav, silent, info["sample_rate"])


def summary(rows: list[dict], field: str) -> dict:
    hits = sum(bool(row[field]) for row in rows)
    return {"count": len(rows), field: hits, "rate": round(hits / len(rows), 4)}


def synthetic_grid(work: Path) -> dict:
    tempos, keys = [], []
    for i, (tonic, mode) in enumerate((t, m) for t in range(12) for m in ("major", "minor")):
        bpm = 70 + 4 * i  # 70 to 162 BPM
        paths = make_fixture(work / "tones", duration=20, bpm=bpm, tonic=tonic, mode=mode)
        expected = json.loads((work / "tones/expected.json").read_text())
        result = analyze_music(Path(paths["instrumental"]), Path(paths["vocals"]), 44100)
        tempos.append(score.tempo_metrics(result.bpm.value, bpm))
        keys.append(score.key_metrics(result.key.value, expected["key"]))
    return {
        "kind": "Labelled tones and clicks; NOT singing and not evidence for real songs",
        "tempo": {**summary(tempos, "within_2_bpm"), "items": tempos},
        "key": {**summary(keys, "exact"), "items": keys},
    }


def make_mix(root: Path, project: str) -> dict[str, Path]:
    folder, singer, title = MIXES[project]
    output = root / "mixes" / project
    output.mkdir(parents=True, exist_ok=True)
    rate = 44100
    voice = []
    for name in takes(folder, singer):
        audio, sr = sf.read(root / "vocals" / Path(name).name, always_2d=True)
        voice.append(librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=rate))
    voice = np.concatenate(voice)
    music, sr = librosa.load(
        root / "music" / f"{title}.mp3", sr=rate, mono=False, offset=10, duration=len(voice) / rate
    )
    music = np.atleast_2d(music).T[: len(voice)]
    vocals = np.column_stack((voice, voice))[: len(music)]
    # Equal RMS is a fixed, demanding balance; a shared gain avoids clipping.
    vocals = vocals * np.sqrt(np.mean(music**2) / np.mean(vocals**2))
    gain = 0.9 / max(np.abs(x).max() for x in (music, vocals, music + vocals))
    paths = {}
    for name, audio in (("vocals", vocals), ("instrumental", music), ("mix", vocals + music)):
        paths[name] = output / f"{name}.wav"
        write_audio(paths[name], audio * gain, rate)
    paths["lyrics"] = output / "lyrics.txt"
    paths["lyrics"].write_text(WORDS * len(takes(folder, singer)))
    rights = RightsManifest(
        owner="VocalSet authors; Kevin MacLeod",
        track=f"Controlled mix: {singer} 'Row' excerpts + {title}",
        source=f"{VOCALSET}; {MUSIC}",
        recording_permission=True,
        composition_permission=True,
        lyrics_adaptation_permission=False,
        private_processing=True,
        recording_reuse=True,
        allowed_modifications=["analysis", "separation"],
        evidence="CC BY 4.0 for both; traditional song. See ATTRIBUTION.txt",
        reviewer="ReLyric development: upstream licence statements checked",
        approval_state="approved",
        asset_sha256=[sha256(paths[n]) for n in ("mix", "vocals", "instrumental")],
    )
    paths["rights"] = output / "rights.json"
    atomic_json(paths["rights"], rights.model_dump(mode="json"))
    return paths


def separation(root: Path, models: Path, settings: Settings) -> dict:
    items = []
    for project in MIXES:
        paths = make_mix(root, project)
        manifest = analyze(
            paths["mix"],
            project,
            paths["rights"],
            settings,
            checkpoint=models / "955717e8-8726e21a.th",
            scientific_use=True,
            whisper_checkpoint=models / "tiny.en.pt",
            language="en",
            lyrics=paths["lyrics"],
        )
        result = benchmark(
            settings, project, paths["vocals"], paths["instrumental"], paths["rights"]
        )
        items.append(
            {
                "project_id": project,
                "duration": manifest.duration,
                "input_sha256": manifest.input_sha256,
                "separation": result["separation"],
                "residual_vocals_estimate": result["residual_vocals_estimate"],
                "transcription": result["metrics"]["transcription_vs_supplied_lyrics"],
            }
        )
    improvements = [
        [item["separation"][stem]["si_sdr_improvement_db"] for item in items]
        for stem in ("instrumental", "vocals")
    ]
    return {
        "kind": "Real singing and real music from unrelated recordings, mixed at equal RMS",
        "count": len(items),
        "median_si_sdr_improvement_db": {
            "instrumental": float(np.median(improvements[0])),
            "vocals": float(np.median(improvements[1])),
        },
        "median_wer": float(np.median([i["transcription"]["wer"] for i in items])),
        "items": items,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--models", action="store_true", help="Also run Demucs/Whisper mixes")
    parser.add_argument("--workspace", type=Path, default=Path("workspace"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pin_file = Path(__file__).resolve().parents[1] / "fixtures/phase1-benchmark.sha256.json"
    pins = json.loads(pin_file.read_text()) if pin_file.exists() else {}
    root = args.workspace / "fixtures/benchmark"
    if args.download:
        download(root, pins)
    actual = verify(root, pins)
    if not pins:
        atomic_json(pin_file, actual)
    settings = Settings(workspace=args.workspace)
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    tempos = []
    for title, bpm in TEMPOS.items():
        result = measured(root / "music" / f"{title}.mp3", work, settings)
        tempos.append({"item": title, **score.tempo_metrics(result.bpm.value, bpm)})
    keys = []
    for name, key in KEYS.items():
        result = measured(root / "vocals" / Path(name).name, work, settings)
        keys.append({"item": Path(name).stem, **score.key_metrics(result.key.value, key)})
    report = {
        "schema_version": "1.0",
        "synthetic": synthetic_grid(work),
        "real_tempo": {
            "kind": "Full CC BY instrumentals; composer-published BPM",
            **summary(tempos, "within_2_bpm"),
            "items": tempos,
        },
        "real_key": {
            "kind": "Unaccompanied real singing; written key from the dataset sheet music",
            **summary(keys, "exact"),
            "mean_weighted_score": round(float(np.mean([k["score"] for k in keys])), 4),
            "items": keys,
        },
        "separation": separation(root, args.workspace / "models", settings)
        if args.models
        else {"state": "NOT RUN", "reason": "--models was not requested"},
        "limitations": "Small fixed sample. Results do not predict accuracy on other songs.",
    }
    atomic_json(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k != "synthetic"}, indent=2)[:200])


if __name__ == "__main__":
    main()
