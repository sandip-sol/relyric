# Rights and privacy policy — development prototype

The local CLI requires an approved declaration for private analysis, sound recording,
composition and retained recording reuse. It binds that declaration to every source
SHA-256, including supplied stems, checks expiry and verifies separation is allowed.
Unknown/rejected/expired/incompatible declarations fail before processing.

The manifest separately records adaptation of existing lyrics, commercial scope,
territories, public distribution, external processing, training and vocal consent.
Those permissions are not inferred from private analysis rights. No lyric rewrite,
voice replication, export licence or public-release clearance is established by this
phase. An operator declaration is recorded evidence, not independent legal verification.

Private audio stays in an ignored local workspace. The only network-enabled helper is
an explicit public test-data/model downloader with fixed URLs and checksums. Inference
requires local weights; no remote model service is configured. There is no paid usage.
Treat the workspace as private OS data: restrict filesystem permissions, use encrypted
storage as needed, and do not serve it directly from a web server. No authentication
or cross-user access guarantee is implemented in this local-only prototype.

`relyric delete ID --confirm ID` removes that project's files. Caller-owned originals,
shared fixture/model caches and backups are retained. SSD/backup secure erasure is
not guaranteed. Retention is operator-managed until a hosted service is implemented.
Do not put private audio, rights evidence or credentials in Git.

Model code and weights need separate review. The Demucs checkpoint is available here
only for explicit scientific validation; commercial integration is blocked pending
suitable permission or a separately licensed model. See MODEL_REGISTRY.md.

Before any public service: add ownership enforcement, consent history, retention and
takedown/contact workflows, export audit records, provider privacy review and qualified
legal review in the intended territories. No conclusions about Indian or other copyright
law are claimed by this implementation. The specification's legal review remains pending.
