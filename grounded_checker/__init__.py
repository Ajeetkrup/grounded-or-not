"""Grounded or not — deterministic claim-level policy grounding checker."""

from .checker import check_grounding, extract_key_constraints
from .models import (
    ClaimResult,
    EvidenceMatch,
    FactStatus,
    GroundingReport,
    Quantity,
    ReferenceClause,
    RequiredFactResult,
    TriageAction,
    Verdict,
)

__all__ = [
    "ClaimResult",
    "EvidenceMatch",
    "FactStatus",
    "GroundingReport",
    "Quantity",
    "ReferenceClause",
    "RequiredFactResult",
    "TriageAction",
    "Verdict",
    "check_grounding",
    "extract_key_constraints",
]
