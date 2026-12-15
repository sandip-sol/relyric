"""Isolated local inference. No implicit model or private-data network requests."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["demucs", "whisper"])
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--language")
    args = parser.parse_args()
    try:
        import torch

        torch.set_num_threads(args.threads)
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        args.output.mkdir(parents=True, exist_ok=True)
        if args.kind == "demucs":
            import librosa
            import numpy as np
            import soundfile as sf
            from demucs.apply import apply_model
            from demucs.states import load_model

            from .storage import write_audio

            # PyTorch pickle checkpoints must come from the verified upstream source.
            package = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            model = load_model(package).eval()
            audio, sr = sf.read(args.input, dtype="float32", always_2d=True)
            original_channels = audio.shape[1]
            original_frames = len(audio)
            signal = librosa.resample(audio.T, orig_sr=sr, target_sr=model.samplerate)
            if signal.shape[0] == 1:
                signal = np.repeat(signal, 2, axis=0)
            tensor = torch.from_numpy(signal.copy())
            reference = tensor.mean(0)
            mean, std = reference.mean(), reference.std()
            if std < 1e-8:
                raise RuntimeError("No usable signal for separation")
            with torch.inference_mode():
                stems = apply_model(
                    model,
                    ((tensor - mean) / std)[None],
                    device=args.device,
                    shifts=0,
                    split=True,
                    overlap=0.25,
                    segment=7.0,
                    num_workers=0,
                    progress=False,
                )[0]
                stems = stems * std + mean
            index = model.sources.index("vocals")
            vocals = stems[index]
            backing = sum(stems[i] for i in range(len(model.sources)) if i != index)
            for name, data in (("vocals", vocals), ("instrumental", backing)):
                data = librosa.resample(data.cpu().numpy(), orig_sr=model.samplerate, target_sr=sr)
                if original_channels == 1:
                    data = data.mean(axis=0, keepdims=True)
                data = librosa.util.fix_length(data, size=original_frames, axis=-1)
                write_audio(args.output / f"{name}.wav", data.T, sr)
        else:
            import whisper

            from .storage import atomic_json, sha256

            # Accept official models only, and verify their published full SHA-256.
            known = {url.split("/")[-2]: name for name, url in whisper._MODELS.items()}
            digest = sha256(args.checkpoint)
            if digest not in known:
                raise RuntimeError("Whisper checkpoint is not an official verified model")
            if known[digest].endswith(".en") and args.language not in (None, "en", "english"):
                print(
                    json.dumps(
                        {
                            "code": "UNSUPPORTED_LANGUAGE",
                            "message": "This Whisper checkpoint supports only English",
                        }
                    )
                )
                raise SystemExit(1)
            model = whisper.load_model(str(args.checkpoint), device=args.device)
            # Whisper retries at higher temperatures when output loops or is improbable.
            # Those retries sample, so seed them to keep repeated runs identical.
            torch.manual_seed(0)
            result = model.transcribe(
                str(args.input),
                language=args.language,
                fp16=False,
                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
                condition_on_previous_text=False,
            )
            segments = [
                {
                    "id": f"segment-{i}",
                    "start": s["start"],
                    "end": s["end"],
                    "text": s["text"],
                    "human_corrected": False,
                }
                for i, s in enumerate(result["segments"])
                if s["end"] > s["start"]
            ]
            warnings = ["Unreviewed ASR: sung words may be incorrect or hallucinated"]
            looping = sum(s["compression_ratio"] > 2.4 for s in result["segments"])
            if looping:
                warnings.append(f"{looping} segment(s) still look like a repetition loop")
            if any(s["temperature"] > 0 for s in result["segments"]):
                warnings.append("Some segments needed a lower-confidence decoding retry")
            atomic_json(
                args.output / "transcription.json",
                {
                    "provider": "whisper",
                    "language": result["language"],
                    "segments": segments,
                    "warnings": warnings,
                },
            )
    except Exception as exc:
        code = "RESOURCE_EXHAUSTED" if isinstance(exc, MemoryError) else "MODEL_FAILED"
        print(json.dumps({"code": code, "message": f"{args.kind}: {type(exc).__name__}"}))
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
