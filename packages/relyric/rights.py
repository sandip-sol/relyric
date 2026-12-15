from datetime import datetime, timezone

from .contracts import RightsManifest
from .errors import ReLyricError


def require_processing(rights: RightsManifest, hashes: list[str]):
    if (
        rights.approval_state != "approved"
        or not rights.private_processing
        or not rights.recording_permission
        or not rights.composition_permission
        or not rights.recording_reuse
        or "analysis" not in rights.allowed_modifications
    ):
        raise ReLyricError(
            "RIGHTS_REQUIRED", "Approved recording/composition and analysis rights required"
        )
    if rights.expires and rights.expires < datetime.now(timezone.utc).date():
        raise ReLyricError("RIGHTS_EXPIRED", "The rights declaration has expired")
    if not set(hashes).issubset(rights.asset_sha256):
        raise ReLyricError(
            "RIGHTS_ASSET_MISMATCH", "Every source/stem hash must be covered by rights"
        )
