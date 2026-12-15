# ADR 0002: Separate scientific model validation from product permission

Date: 2026-12-15. Status: accepted.

The upstream Demucs maintainer states that pretrained weights are not covered by
the MIT code licence and are for scientific purposes:
https://github.com/facebookresearch/demucs/issues/327.

Use supplied authorised stems as the default unencumbered processing path. Add a
Demucs adapter gated by `--scientific-use`, restricted to the official htdemucs hash,
and do not bundle weights in distributions. Downloading weights is a separate explicit
command. No commercial permission is inferred from code or third-party mirrors.

Use a CC BY singing fixture for local scientific integration validation. Preserve its
source, attribution, clip boundaries and hashes. It cannot authorise voice cloning.
Actual separation success is distinguished from perceptual quality validation.

Whisper code and weights have an explicit MIT statement upstream. Restrict checkpoint
loading to official published SHA-256 values. Singing transcripts remain unreviewed
estimates; unsupported fields stay null with reasons. Do not fetch models at inference time.
