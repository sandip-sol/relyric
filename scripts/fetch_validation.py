"""Explicit public fixture/model downloads; never uploads private data.

Run with --fixture and/or --demucs-research. Research weights are not distributed
in the package and are not cleared for commercial use. See MODEL_REGISTRY.md.
"""

import argparse
import hashlib
import os
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from relyric.contracts import RightsManifest
from relyric.storage import atomic_json, sha256

BASE = "https://librosa.org/data/audio/"
FILENAME = "Karissa_Hobbs_-_Lets_Go_Fishin.hq.ogg"
FIXTURE_HASH = "85901bde0bc5f2cad28acb83487ccf99bd6908d7359f1a449fd799d8bebb3319"
MODEL_URL = "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th"


def fetch(url: str, destination: Path, expected: str):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and sha256(destination).startswith(expected):
        return
    fd, temp = tempfile.mkstemp(dir=destination.parent)
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as handle, urllib.request.urlopen(url, timeout=60) as response:
            total = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                total += len(chunk)
                if total > 200 * 1024 * 1024:
                    raise ValueError("Download exceeds 200 MiB safety limit")
                handle.write(chunk)
                digest.update(chunk)
        if not digest.hexdigest().startswith(expected):
            raise ValueError("Upstream checksum mismatch")
        os.replace(temp, destination)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--demucs-research", action="store_true")
    parser.add_argument(
        "--whisper", action="store_true", help="Download official English tiny model"
    )
    parser.add_argument("--output", type=Path, default=Path("workspace"))
    args = parser.parse_args()
    if args.fixture:
        root = args.output / "fixtures" / "fishin"
        original = root / "original.ogg"
        fetch(BASE + FILENAME, original, FIXTURE_HASH)
        clip = root / "clip.wav"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-i",
                str(original),
                "-ss",
                "30",
                "-t",
                "25",
                "-c:a",
                "pcm_f32le",
                str(clip),
            ],
            check=True,
        )
        attribution = (
            "Let's Go Fishin' — Karissa Hobbs, Age of Flowers. CC BY 3.0.\n"
            "https://creativecommons.org/licenses/by/3.0/\n"
            "https://freemusicarchive.org/music/Karissa_Hobbs/Age_of_Flowers/09_Lets_Go_Fishin\n"
            "Licence evidence: https://github.com/librosa/data/blob/main/audio/"
            "Karissa_Hobbs_-_Lets_Go_Fishin.txt\n"
            "Local validation derivative: excerpt 30–55 seconds, decoded to float32 WAV.\n"
            "No artist endorsement, voice cloning, training or public release "
            "permission asserted.\n"
        )
        (root / "ATTRIBUTION.txt").write_text(attribution)
        rights = RightsManifest(
            owner="Karissa Hobbs",
            track="Let's Go Fishin' (30–55s excerpt)",
            source=BASE + FILENAME,
            recording_permission=True,
            composition_permission=True,
            lyrics_adaptation_permission=False,
            private_processing=True,
            recording_reuse=True,
            allowed_modifications=["analysis", "separation"],
            commercial_use=False,
            public_distribution=False,
            evidence="CC BY 3.0; see ATTRIBUTION.txt and fixtures/README.md",
            reviewer="ReLyric development: upstream fixture licence checked",
            approval_state="approved",
            asset_sha256=[sha256(clip)],
        )
        atomic_json(root / "rights.json", rights.model_dump(mode="json"))
        atomic_json(
            root / "provenance.json",
            {
                "url": BASE + FILENAME,
                "original_sha256": sha256(original),
                "clip_sha256": sha256(clip),
                "offset_seconds": 30,
                "duration_seconds": 25,
                "licence": "CC-BY-3.0",
            },
        )
        print(clip)
    if args.demucs_research:
        path = args.output / "models" / "955717e8-8726e21a.th"
        fetch(MODEL_URL, path, "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4")
        atomic_json(
            path.with_suffix(".provenance.json"),
            {
                "url": MODEL_URL,
                "sha256": sha256(path),
                "use": "scientific validation only",
                "licence_evidence": "https://github.com/facebookresearch/demucs/issues/327",
            },
        )
        print(path)
    if args.whisper:
        import whisper

        url = whisper._MODELS["tiny.en"]
        path = args.output / "models" / "tiny.en.pt"
        fetch(url, path, url.split("/")[-2])
        atomic_json(
            path.with_suffix(".provenance.json"),
            {
                "url": url,
                "sha256": sha256(path),
                "licence": "MIT",
                "licence_evidence": "https://github.com/openai/whisper#license",
            },
        )
        print(path)


if __name__ == "__main__":
    main()
