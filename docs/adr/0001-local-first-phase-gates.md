# ADR 0001: Local CPU-first engine before web application

Date: 2026-12-15. Status: accepted for this development slice.

The repository initially contains only a specification, with Python 3.10, FFmpeg,
11 GiB RAM and no CUDA device available. Start with an installable Python CLI and
filesystem manifests. Keep heavy ML dependencies optional and default to CPU.

Consequences: no paid service, web frontend or deployment is needed to validate the
audio foundation. A wheel build is the current project build. Next.js/FastAPI and
PostgreSQL/Redis arrive after the Phase 5 quality gate, as required by the brief.
Python 3.10/Linux is the verified setup target; Windows and CUDA remain untested.
