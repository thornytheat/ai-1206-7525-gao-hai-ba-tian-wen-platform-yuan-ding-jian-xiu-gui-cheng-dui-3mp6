"""SQLite WAL optimistic-locking vault for dome/mirror SOP lifecycle transitions."""

from .contracts import (
    EditionConflictError,
    EditionMutationReceipt,
    EditionPublishRequest,
    EditionRevokeRequest,
    EditionSupersedeRequest,
    StaleVersionError,
    StoredSopClause,
    StoredSopEdition,
)
from .service import DomeEditionVaultService

__all__ = [
    "DomeEditionVaultService",
    "EditionConflictError",
    "EditionMutationReceipt",
    "EditionPublishRequest",
    "EditionRevokeRequest",
    "EditionSupersedeRequest",
    "StaleVersionError",
    "StoredSopClause",
    "StoredSopEdition",
]
