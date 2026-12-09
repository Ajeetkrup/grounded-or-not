"""Data structures for claim-level grounding verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNSUPPORTED = "UNSUPPORTED"


class TriageAction(str, Enum):
    """Actionable routing decision inspired by Assure/WAWM human-in-the-loop triage."""

    PASS = "PASS"
    ESCALATE_TO_HUMAN = "ESCALATE_TO_HUMAN"
    FAIL = "FAIL"


class FactStatus(str, Enum):
    COVERED = "COVERED"
    MISSING = "MISSING"
    CONTRADICTED = "CONTRADICTED"


@dataclass(frozen=True)
class Quantity:
    """Structured numeric fact extracted from a clause."""

    value: float
    unit_type: str  # e.g. "currency:USD", "duration", "percent", "availability", "number"
    unit: str  # e.g. "USD", "day", "hour", "%", "24/7", ""
    raw: str
    comparator: str = "exact"  # "exact", "min", "max", "approx"
    canonical_value: float | None = None  # e.g. hours for durations


@dataclass(frozen=True)
class ReferenceClause:
    """Indexed sentence or bullet from the reference policy."""

    clause_id: str
    text: str
    section: str = ""


@dataclass(frozen=True)
class EvidenceMatch:
    """Reference clause cited to support, partially support, or contradict a claim."""

    clause_id: str
    text: str
    score: float


@dataclass(frozen=True)
class ClaimResult:
    """Verification outcome for a single atomic claim extracted from the AI answer."""

    claim_id: str
    claim: str
    verdict: Verdict
    confidence: float
    reason: str
    off_topic: bool = False
    evidence: list[EvidenceMatch] = field(default_factory=list)
    ungrounded_terms: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RequiredFactResult:
    """Verification outcome for a required policy fact (stretch goal)."""

    fact: str
    status: FactStatus
    reason: str
    matched_claim_id: str | None = None


@dataclass(frozen=True)
class GroundingReport:
    """Full grounding report for an AI answer checked against a reference document."""

    triage_action: TriageAction
    summary: str
    claims: list[ClaimResult]
    required_facts: list[RequiredFactResult] = field(default_factory=list)
    skipped_filler: list[str] = field(default_factory=list)
    reference_clause_count: int = 0

    def counts(self) -> dict[str, int]:
        counts = {v.value: 0 for v in Verdict}
        for c in self.claims:
            counts[c.verdict.value] += 1
        counts["MISSING_REQUIRED"] = sum(
            1 for rf in self.required_facts if rf.status != FactStatus.COVERED
        )
        return counts

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["triage_action"] = self.triage_action.value
        for claim in data["claims"]:
            claim["verdict"] = (
                claim["verdict"].value
                if isinstance(claim["verdict"], Enum)
                else claim["verdict"]
            )
        for rf in data["required_facts"]:
            rf["status"] = (
                rf["status"].value if isinstance(rf["status"], Enum) else rf["status"]
            )
        data["counts"] = self.counts()
        return data
