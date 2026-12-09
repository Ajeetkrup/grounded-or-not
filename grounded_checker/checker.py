"""Deterministic claim-level grounding checker."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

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
from .text_utils import (
    NEGATION_WORDS,
    expand_contractions,
    extract_absolute_markers,
    extract_answer_claims,
    extract_bigrams,
    extract_quantities,
    extract_restriction_markers,
    extract_topic_tokens,
    normalize_word,
    parse_reference_clauses,
    tokenize_raw,
)

# Domain-general policy antonym pairs (stored on normalized stems).
# Checked asymmetrically: fires only when side A is exclusive to the claim and
# side B is exclusive to the aligned reference clause.
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("free", "paid"),
    ("free", "charg"),
    ("refund", "non-refund"),
    ("includ", "exclud"),
    ("allow", "prohibit"),
    ("allow", "forbidd"),
    ("allow", "bann"),
    ("requir", "optional"),
    ("mandatory", "optional"),
    ("unlimit", "limit"),
    ("unlimit", "cap"),
    ("public", "privat"),
    ("permanent", "temporary"),
    ("automatic", "manual"),
    ("instant", "manual"),
    ("eligibl", "ineligibl"),
    ("availabl", "unavailabl"),
    ("endors", "unendors"),
)

# Morphological negation forms mapped to their affirmative normalized stem.
_MORPH_NEGATIONS: dict[str, str] = {
    "non-refundable": "refund",
    "nonrefundable": "refund",
    "unavailable": "availabl",
    "ineligible": "eligibl",
    "unendorsed": "endors",
    "unsupported": "support",
    "unauthorized": "authoriz",
    "unverified": "verif",
    "disallowed": "allow",
}

_RISK_OR_CAVEAT_STEMS: frozenset[str] = frozenset(
    {"risk", "restrict", "limit", "cap", "subject", "caution"}
)

_CERTAINTY_OR_ZERO_RISK_MARKERS: frozenset[str] = frozenset(
    {"zero_risk", "guaranteed", "guarantee", "guarantees", "100%", "unconditional", "unlimited"}
)


@dataclass(frozen=True)
class _IndexedClause:
    clause: ReferenceClause
    topic_tokens: frozenset[str]
    all_tokens: frozenset[str]  # topic_tokens + section tokens
    bigrams: frozenset[tuple[str, str]]
    quantities: tuple[Quantity, ...]
    polarity_map: dict[str, bool]  # normalized token -> True if locally negated
    restrictions: frozenset[str]
    absolutes: frozenset[str]


def _build_local_polarity_map(text: str) -> dict[str, bool]:
    """Map each normalized content token to whether it is locally negated.

    Splits on clause boundaries (commas, semicolons, contrasting conjunctions)
    and inspects a 4-token lookback window for negation cues, plus handles
    morphological negations like "non-refundable" or "unendorsed".
    """
    expanded = expand_contractions(text).lower()
    micro_clauses = re.split(r"[,;:]|\b(?:but|however|although|whereas|while)\b", expanded)
    polarity: dict[str, bool] = {}

    for segment in micro_clauses:
        raw_tokens = tokenize_raw(segment)
        for i, raw in enumerate(raw_tokens):
            if raw in _MORPH_NEGATIONS:
                stem = _MORPH_NEGATIONS[raw]
                polarity[stem] = True
                continue

            parts = raw.split("-") if "-" in raw else [raw]
            window = raw_tokens[max(0, i - 4) : i]
            negated = any(w in NEGATION_WORDS for w in window)

            for part in parts:
                if part in NEGATION_WORDS or re.fullmatch(r"\d+(?:\.\d+)?", part):
                    continue
                norm = normalize_word(part)
                if len(norm) <= 1:
                    continue
                # Preserve negation if any occurrence in the clause negates this concept.
                polarity[norm] = polarity.get(norm, False) or negated

    return polarity


def _quantities_match(q1: Quantity, q2: Quantity) -> bool:
    """Return True if two quantities express the same value and compatible bounds."""
    if q1.unit_type != q2.unit_type:
        return False

    # Conflicting inequality directions (e.g. "over $50" vs "under $50").
    if {q1.comparator, q2.comparator} == {"min", "max"}:
        return False

    # Currency cadence check when both specify a billing period (e.g. /month vs /year).
    if q1.unit_type.startswith("currency:"):
        c1 = q1.unit.split("/")[1] if "/" in q1.unit else ""
        c2 = q2.unit.split("/")[1] if "/" in q2.unit else ""
        if c1 and c2 and c1 != c2:
            return False

    v1 = q1.canonical_value if q1.canonical_value is not None else q1.value
    v2 = q2.canonical_value if q2.canonical_value is not None else q2.value
    tol = max(0.01, 0.01 * max(abs(v1), abs(v2)))
    return abs(v1 - v2) <= tol


def _index_reference(clauses: list[ReferenceClause]) -> tuple[list[_IndexedClause], dict[str, float]]:
    indexed: list[_IndexedClause] = []
    df: dict[str, int] = {}

    for c in clauses:
        body_list = extract_topic_tokens(c.text)
        body_set = frozenset(body_list)
        sec_set = frozenset(extract_topic_tokens(c.section))
        all_set = body_set | sec_set
        for tok in all_set:
            df[tok] = df.get(tok, 0) + 1

        indexed.append(
            _IndexedClause(
                clause=c,
                topic_tokens=body_set,
                all_tokens=all_set,
                bigrams=frozenset(extract_bigrams(body_list)),
                quantities=tuple(extract_quantities(c.text)),
                polarity_map=_build_local_polarity_map(c.text),
                restrictions=frozenset(extract_restriction_markers(c.text)),
                absolutes=frozenset(extract_absolute_markers(c.text)),
            )
        )

    n = max(len(clauses), 1)
    idf: dict[str, float] = {
        tok: math.log((n + 1) / (count + 1)) + 1.0 for tok, count in df.items()
    }
    return indexed, idf


def _idf_weight(tok: str, idf: dict[str, float], doc_count: int) -> float:
    return idf.get(tok, math.log(max(doc_count, 1) + 1) + 1.0)


def _score_alignment(
    claim_tokens: frozenset[str],
    claim_bigrams: frozenset[tuple[str, str]],
    claim_quantities: tuple[Quantity, ...],
    ref: _IndexedClause,
    idf: dict[str, float],
    doc_count: int,
) -> float:
    if not claim_tokens:
        return 0.0

    total_idf = sum(_idf_weight(t, idf, doc_count) for t in claim_tokens)
    if total_idf <= 0:
        return 0.0

    shared_body = claim_tokens & ref.topic_tokens
    shared_all = claim_tokens & ref.all_tokens
    body_recall = sum(_idf_weight(t, idf, doc_count) for t in shared_body) / total_idf
    all_recall = sum(_idf_weight(t, idf, doc_count) for t in shared_all) / total_idf

    bigram_recall = (
        len(claim_bigrams & ref.bigrams) / len(claim_bigrams) if claim_bigrams else 0.0
    )

    qty_bonus = 0.0
    if claim_quantities and ref.quantities:
        if any(_quantities_match(cq, rq) for cq in claim_quantities for rq in ref.quantities):
            qty_bonus = 0.12
        elif any(cq.unit_type == rq.unit_type for cq in claim_quantities for rq in ref.quantities):
            # Same unit type (e.g. both discuss USD price or days) aids alignment so
            # downstream numeric contradiction checks can catch conflicts.
            qty_bonus = 0.06

    score = 0.68 * body_recall + 0.17 * all_recall + 0.15 * bigram_recall + qty_bonus
    return min(1.0, round(score, 4))


def _check_quantity_status(
    claim_quantities: tuple[Quantity, ...],
    evidence_clauses: list[_IndexedClause],
    all_ranked: list[tuple[float, _IndexedClause]],
    subject_label: str = "answer",
) -> tuple[str | None, list[Quantity], list[Quantity]]:
    """Compare claim quantities against aligned evidence.

    Returns (conflict_reason_or_None, ungrounded_quantities, matched_quantities).
    """
    if not claim_quantities:
        return None, [], []

    ev_qtys = [q for ec in evidence_clauses for q in ec.quantities]
    # Secondary pool: any other reasonably relevant reference clause.
    relevant_qtys = [
        q for score, ec in all_ranked if score >= 0.25 for q in ec.quantities
    ]
    ungrounded: list[Quantity] = []
    matched: list[Quantity] = []

    for cq in claim_quantities:
        if any(_quantities_match(cq, eq) for eq in ev_qtys):
            matched.append(cq)
            continue
        if any(_quantities_match(cq, rq) for rq in relevant_qtys):
            matched.append(cq)
            continue

        # Did the top evidence clause specify a different value for the same unit type?
        same_unit_ev = [eq for eq in ev_qtys if eq.unit_type == cq.unit_type]
        if same_unit_ev:
            ref_vals = ", ".join(f"'{eq.raw}'" for eq in same_unit_ev)
            top_id = evidence_clauses[0].clause.clause_id
            return (
                f"Numeric conflict: {subject_label} states '{cq.raw}' vs {top_id} ({ref_vals})",
                ungrounded,
                matched,
            )

        ungrounded.append(cq)

    return None, ungrounded, matched


def _check_polarity_or_antonym_conflict(
    claim_tokens: frozenset[str],
    claim_polarity: dict[str, bool],
    claim_absolutes: frozenset[str],
    claim_quantities: tuple[Quantity, ...],
    top: _IndexedClause,
) -> str | None:
    """Detect direct polarity flips, policy antonyms, or risk-vs-guarantee conflicts."""
    shared_polarity_keys = set(claim_polarity.keys()) & set(top.polarity_map.keys())
    # Focus on shared meaningful content terms (exclude ultra-generic auxiliaries).
    shared_content = [
        k for k in sorted(shared_polarity_keys) if k in (claim_tokens & top.topic_tokens)
    ]

    # 1. Local negation polarity flip on a shared predicate/concept.
    flipped = [
        k for k in shared_content if claim_polarity[k] != top.polarity_map[k]
    ]
    if flipped:
        # Guard: only fire if the clause genuinely talks about the same subject
        # (at least 2 shared tokens, or 1 shared token + matching quantity type).
        if len(claim_tokens & top.all_tokens) >= 2:
            terms = ", ".join(flipped[:3])
            return (
                f"Polarity contradiction with {top.clause.clause_id}: "
                f"opposite negation around '{terms}'"
            )

    # 2. Asymmetric antonym pair (e.g. "free" vs "paid", "allowed" vs "prohibited").
    claim_stems = set(claim_polarity.keys()) | set(claim_tokens)
    ref_stems = set(top.polarity_map.keys()) | set(top.topic_tokens)
    for a, b in _ANTONYM_PAIRS:
        if (a in claim_stems and a not in ref_stems) and (b in ref_stems and b not in claim_stems):
            return (
                f"Antonym contradiction with {top.clause.clause_id}: "
                f"answer uses '{a}*' where reference states '{b}*'"
            )
        if (b in claim_stems and b not in ref_stems) and (a in ref_stems and a not in claim_stems):
            return (
                f"Antonym contradiction with {top.clause.clause_id}: "
                f"answer uses '{b}*' where reference states '{a}*'"
            )

    # 3. "Free" ($0) vs positive monetary price (e.g. "is free" vs "costs $15").
    ref_pos_prices = [
        q for q in top.quantities if q.unit_type.startswith("currency:") and q.value > 0
    ]
    claim_pos_prices = [
        q for q in claim_quantities if q.unit_type.startswith("currency:") and q.value > 0
    ]
    if ("free" in claim_stems and "free" not in ref_stems and ref_pos_prices) or (
        "free" in ref_stems and "free" not in claim_stems and claim_pos_prices
    ):
        price_str = ", ".join(f"'{q.raw}'" for q in (ref_pos_prices or claim_pos_prices))
        return (
            f"Pricing contradiction with {top.clause.clause_id}: "
            f"'free' conflicts with {price_str}"
        )

    # 4. Risk/limitation in policy vs absolute certainty/zero-risk guarantee in claim.
    ref_has_risk = bool(top.topic_tokens & _RISK_OR_CAVEAT_STEMS)
    claim_has_certainty = bool(claim_absolutes & _CERTAINTY_OR_ZERO_RISK_MARKERS)
    if ref_has_risk and claim_has_certainty and not (top.absolutes & _CERTAINTY_OR_ZERO_RISK_MARKERS):
        markers = ", ".join(sorted(claim_absolutes & _CERTAINTY_OR_ZERO_RISK_MARKERS))
        return (
            f"Certainty conflict with {top.clause.clause_id}: "
            f"answer asserts '{markers}' while reference notes risk/limitation"
        )

    return None


def _check_dropped_condition(
    claim_quantities: tuple[Quantity, ...],
    answer_quantities: tuple[Quantity, ...],
    answer_restrictions: frozenset[str],
    top: _IndexedClause,
) -> str | None:
    """Flag when a claim echoes a restricted policy rule while dropping its condition."""
    # Check numeric limits in the reference clause (e.g. "within 14 days", "over $50").
    bounded_ref_qtys = [q for q in top.quantities if q.comparator in {"min", "max"}]
    if bounded_ref_qtys and not claim_quantities:
        # Only flag if the entire answer also failed to mention that numeric constraint.
        unmentioned = [
            rq
            for rq in bounded_ref_qtys
            if not any(_quantities_match(rq, aq) for aq in answer_quantities)
        ]
        if unmentioned:
            missing_str = ", ".join(f"'{q.raw}'" for q in unmentioned)
            return (
                f"omits qualifying limit {missing_str} from {top.clause.clause_id}"
            )

    # Check hard exclusivity/exception keywords ("only", "except", "unless", "excluded").
    hard_qualifiers = {"only", "except", "unless", "excluded", "excluding", "excludes"}
    ref_hard = top.restrictions & hard_qualifiers
    if ref_hard and not (answer_restrictions & hard_qualifiers) and bounded_ref_qtys:
        qual = ", ".join(sorted(ref_hard))
        return f"omits restrictive qualifier ({qual}) from {top.clause.clause_id}"

    return None


def _evaluate_claim(
    claim_id: str,
    claim_text: str,
    indexed_ref: list[_IndexedClause],
    idf: dict[str, float],
    global_ref_tokens: frozenset[str],
    answer_quantities: tuple[Quantity, ...],
    answer_restrictions: frozenset[str],
) -> ClaimResult:
    doc_count = len(indexed_ref)
    claim_token_list = extract_topic_tokens(claim_text)
    claim_tokens = frozenset(claim_token_list)
    claim_bigrams = frozenset(extract_bigrams(claim_token_list))
    claim_quantities = tuple(extract_quantities(claim_text))
    claim_polarity = _build_local_polarity_map(claim_text)
    claim_absolutes = frozenset(extract_absolute_markers(claim_text))

    ranked = sorted(
        (
            (
                _score_alignment(
                    claim_tokens,
                    claim_bigrams,
                    claim_quantities,
                    rc,
                    idf,
                    doc_count,
                ),
                rc,
            )
            for rc in indexed_ref
        ),
        key=lambda item: item[0],
        reverse=True,
    )

    total_idf = sum(_idf_weight(t, idf, doc_count) for t in claim_tokens) or 1.0
    global_shared = claim_tokens & global_ref_tokens
    novel_doc_tokens = sorted(claim_tokens - global_ref_tokens)
    global_idf_ratio = (
        sum(_idf_weight(t, idf, doc_count) for t in global_shared) / total_idf
    )

    has_any_qty_match = any(
        _quantities_match(cq, rq)
        for cq in claim_quantities
        for _, rc in ranked
        for rq in rc.quantities
    )

    # 1. Completely off-topic: zero (or negligible) lexical overlap with entire policy.
    is_off_topic = not ranked or (
        len(global_shared) == 0 and not has_any_qty_match
    ) or (
        len(global_shared) == 1 and global_idf_ratio < 0.15 and not has_any_qty_match
    )
    if is_off_topic:
        return ClaimResult(
            claim_id=claim_id,
            claim=claim_text,
            verdict=Verdict.UNSUPPORTED,
            confidence=0.92,
            reason="Off-topic: no relevant evidence found in the reference document.",
            off_topic=True,
            evidence=[],
            ungrounded_terms=novel_doc_tokens,
        )

    top_score, top_clause = ranked[0]
    if top_score < 0.12 and not has_any_qty_match:
        extras = [q.raw for q in claim_quantities] + novel_doc_tokens[:4]
        extra_str = ", ".join(extras[:5]) if extras else "claim specifics"
        return ClaimResult(
            claim_id=claim_id,
            claim=claim_text,
            verdict=Verdict.UNSUPPORTED,
            confidence=0.88,
            reason=(
                f"Not supported by the reference policy (unbacked details: {extra_str})."
            ),
            off_topic=False,
            evidence=[],
            ungrounded_terms=novel_doc_tokens,
        )
    selected: list[tuple[float, _IndexedClause]] = [(top_score, top_clause)]

    # Allow clean 2-clause synthesis if a second clause covers >= 2 additional claim tokens.
    if len(ranked) > 1:
        sec_score, sec_clause = ranked[1]
        newly_covered = (claim_tokens - top_clause.all_tokens) & sec_clause.all_tokens
        if sec_score >= 0.20 and len(newly_covered) >= 2:
            selected.append((sec_score, sec_clause))

    evidence_clauses = [rc for _, rc in selected]
    evidence_matches = [
        EvidenceMatch(clause_id=rc.clause.clause_id, text=rc.clause.text, score=score)
        for score, rc in selected
    ]

    # 2. Check for direct numeric, polarity, or antonym contradictions against top evidence.
    qty_conflict, ungrounded_qtys, matched_qtys = _check_quantity_status(
        claim_quantities, evidence_clauses, ranked
    )
    matched_qty_count = len(matched_qtys)
    matched_qty_tokens = frozenset(
        tok for mq in matched_qtys for tok in extract_topic_tokens(mq.raw)
    )
    novel_non_qty_tokens = [t for t in novel_doc_tokens if t not in matched_qty_tokens]
    if qty_conflict and (top_score >= 0.22 or len(claim_tokens & top_clause.all_tokens) >= 2):
        return ClaimResult(
            claim_id=claim_id,
            claim=claim_text,
            verdict=Verdict.CONTRADICTED,
            confidence=round(min(0.95, 0.7 + 0.25 * top_score), 2),
            reason=qty_conflict,
            evidence=evidence_matches,
            ungrounded_terms=sorted(claim_tokens - top_clause.all_tokens),
        )

    if top_score >= 0.22 or len(claim_tokens & top_clause.all_tokens) >= 2:
        pol_conflict = _check_polarity_or_antonym_conflict(
            claim_tokens, claim_polarity, claim_absolutes, claim_quantities, top_clause
        )
        if pol_conflict:
            return ClaimResult(
                claim_id=claim_id,
                claim=claim_text,
                verdict=Verdict.CONTRADICTED,
                confidence=round(min(0.92, 0.65 + 0.25 * top_score), 2),
                reason=pol_conflict,
                evidence=evidence_matches,
                ungrounded_terms=sorted(claim_tokens - top_clause.all_tokens),
            )

    # 3. Evaluate lexical grounding coverage across selected evidence clauses.
    ev_tokens = frozenset().union(*(rc.all_tokens for rc in evidence_clauses))
    ev_absolutes = frozenset().union(*(rc.absolutes for rc in evidence_clauses))
    grounded_tokens = (claim_tokens & ev_tokens) | (claim_tokens & matched_qty_tokens)
    ungrounded_tokens = sorted(claim_tokens - grounded_tokens)
    grounded_idf_ratio = (
        sum(_idf_weight(t, idf, doc_count) for t in grounded_tokens) / total_idf
    )

    ungrounded_absolutes = sorted(claim_absolutes - ev_absolutes)

    # 4. In-domain hallucinations (low lexical grounding or fabricated numeric promises).
    if (grounded_idf_ratio < 0.35 and matched_qty_count == 0) or (
        ungrounded_qtys and grounded_idf_ratio < 0.50 and matched_qty_count == 0
    ):
        extras = [q.raw for q in ungrounded_qtys] + (novel_non_qty_tokens or ungrounded_tokens)[:4]
        extra_str = ", ".join(extras[:5]) if extras else "claim specifics"
        return ClaimResult(
            claim_id=claim_id,
            claim=claim_text,
            verdict=Verdict.UNSUPPORTED,
            confidence=round(max(0.65, 1.0 - grounded_idf_ratio), 2),
            reason=(
                f"Not supported by the reference policy (unbacked details: {extra_str})."
            ),
            off_topic=False,
            evidence=evidence_matches if top_score >= 0.20 else [],
            ungrounded_terms=novel_non_qty_tokens or ungrounded_tokens,
        )

    # 5. Partially supported: grounded core, but adds unbacked specifics or drops a restriction.
    partial_reasons: list[str] = []
    if ungrounded_qtys:
        q_list = ", ".join(f"'{q.raw}'" for q in ungrounded_qtys)
        partial_reasons.append(f"adds unstated numeric detail(s): {q_list}")
    if ungrounded_absolutes:
        a_list = ", ".join(f"'{a}'" for a in ungrounded_absolutes)
        partial_reasons.append(f"adds unbacked guarantee/absolute: {a_list}")

    # Catch short fabricated perks appended to an otherwise grounded sentence
    # (e.g. "... and Telegram with priority onboarding").
    if len(novel_non_qty_tokens) >= 2:
        n_list = ", ".join(f"'{t}'" for t in novel_non_qty_tokens[:4])
        partial_reasons.append(f"adds out-of-policy terms: {n_list}")

    dropped = _check_dropped_condition(
        claim_quantities, answer_quantities, answer_restrictions, top_clause
    )
    if dropped:
        partial_reasons.append(dropped)

    # Effective support threshold relaxes slightly when an exact number/price matches.
    support_threshold = 0.55 if matched_qty_count > 0 else 0.65
    if grounded_idf_ratio < support_threshold:
        sample = ", ".join((novel_non_qty_tokens or ungrounded_tokens)[:4])
        partial_reasons.append(
            f"only {int(round(grounded_idf_ratio * 100))}% weighted lexical overlap "
            f"(unverified terms: {sample})"
        )

    if partial_reasons:
        cite = ", ".join(m.clause_id for m in evidence_matches)
        return ClaimResult(
            claim_id=claim_id,
            claim=claim_text,
            verdict=Verdict.PARTIALLY_SUPPORTED,
            confidence=round(0.55 + 0.3 * grounded_idf_ratio, 2),
            reason=f"Partially grounded in {cite}, but " + "; ".join(partial_reasons) + ".",
            evidence=evidence_matches,
            ungrounded_terms=novel_non_qty_tokens or ungrounded_tokens,
        )

    # 6. Fully supported.
    cite = ", ".join(m.clause_id for m in evidence_matches)
    return ClaimResult(
        claim_id=claim_id,
        claim=claim_text,
        verdict=Verdict.SUPPORTED,
        confidence=round(min(0.96, 0.65 + 0.3 * grounded_idf_ratio), 2),
        reason=f"Supported by {cite} ({int(round(grounded_idf_ratio * 100))}% grounded).",
        evidence=evidence_matches,
        ungrounded_terms=ungrounded_tokens,
    )


def _check_required_facts(
    required_facts: list[str],
    claims: list[ClaimResult],
) -> list[RequiredFactResult]:
    """Check whether required policy facts are covered, missing, or contradicted."""
    results: list[RequiredFactResult] = []
    if not required_facts:
        return results

    # Index answer claims for matching.
    claim_indices: list[tuple[ClaimResult, _IndexedClause]] = []
    df: dict[str, int] = {}
    for c in claims:
        tok_list = extract_topic_tokens(c.claim)
        tok_set = frozenset(tok_list)
        for t in tok_set:
            df[t] = df.get(t, 0) + 1
        ic = _IndexedClause(
            clause=ReferenceClause(clause_id=c.claim_id, text=c.claim),
            topic_tokens=tok_set,
            all_tokens=tok_set,
            bigrams=frozenset(extract_bigrams(tok_list)),
            quantities=tuple(extract_quantities(c.claim)),
            polarity_map=_build_local_polarity_map(c.claim),
            restrictions=frozenset(extract_restriction_markers(c.claim)),
            absolutes=frozenset(extract_absolute_markers(c.claim)),
        )
        claim_indices.append((c, ic))

    n = max(len(claims), 1)
    ans_idf = {t: math.log((n + 1) / (cnt + 1)) + 1.0 for t, cnt in df.items()}
    all_answer_tokens = frozenset().union(*(ic.all_tokens for _, ic in claim_indices)) if claim_indices else frozenset()
    all_answer_qtys = tuple(q for _, ic in claim_indices for q in ic.quantities)

    for fact in required_facts:
        f_tok_list = extract_topic_tokens(fact)
        f_tokens = frozenset(f_tok_list)
        f_bigrams = frozenset(extract_bigrams(f_tok_list))
        f_qtys = tuple(extract_quantities(fact))
        f_pol = _build_local_polarity_map(fact)
        f_abs = frozenset(extract_absolute_markers(fact))

        if not claim_indices:
            results.append(
                RequiredFactResult(
                    fact=fact,
                    status=FactStatus.MISSING,
                    reason="Answer contains no verifiable claims.",
                )
            )
            continue

        ranked = sorted(
            (
                (
                    _score_alignment(f_tokens, f_bigrams, f_qtys, ic, ans_idf, n),
                    cr,
                    ic,
                )
                for cr, ic in claim_indices
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        best_score, best_claim, best_ic = ranked[0]

        # Check if the answer contradicted the required fact.
        qty_conflict, _, _ = _check_quantity_status(
            f_qtys,
            [best_ic],
            [(s, ic) for s, _, ic in ranked],
            subject_label="required fact",
        )
        pol_conflict = (
            _check_polarity_or_antonym_conflict(f_tokens, f_pol, f_abs, f_qtys, best_ic)
            if best_score >= 0.25
            else None
        )
        if best_score >= 0.25 and (qty_conflict or pol_conflict):
            results.append(
                RequiredFactResult(
                    fact=fact,
                    status=FactStatus.CONTRADICTED,
                    reason=f"Contradicted by {best_claim.claim_id}: {qty_conflict or pol_conflict}",
                    matched_claim_id=best_claim.claim_id,
                )
            )
            continue

        # Check overall answer coverage of the required fact's tokens and quantities.
        token_recall = len(f_tokens & all_answer_tokens) / max(len(f_tokens), 1)
        qtys_ok = all(
            any(_quantities_match(fq, aq) for aq in all_answer_qtys) for fq in f_qtys
        )
        if token_recall >= 0.55 and qtys_ok and best_score >= 0.30:
            results.append(
                RequiredFactResult(
                    fact=fact,
                    status=FactStatus.COVERED,
                    reason=f"Covered by {best_claim.claim_id}.",
                    matched_claim_id=best_claim.claim_id,
                )
            )
        else:
            missing_parts: list[str] = []
            if not qtys_ok:
                missing_qtys = [
                    fq.raw
                    for fq in f_qtys
                    if not any(_quantities_match(fq, aq) for aq in all_answer_qtys)
                ]
                missing_parts.append(f"missing figure(s): {', '.join(missing_qtys)}")
            missing_toks = sorted(f_tokens - all_answer_tokens)
            if missing_toks:
                missing_parts.append(f"missing terms: {', '.join(missing_toks[:4])}")
            detail = "; ".join(missing_parts) if missing_parts else "not mentioned"
            results.append(
                RequiredFactResult(
                    fact=fact,
                    status=FactStatus.MISSING,
                    reason=f"Omitted from answer ({detail}).",
                )
            )

    return results


def extract_key_constraints(reference_text: str) -> list[str]:
    """Auto-extract policy clauses expressing mandatory rules, limits, or caveats."""
    clauses = parse_reference_clauses(reference_text)
    key_markers = {"must", "required", "requires", "only", "risk", "except", "unless", "not"}
    extracted: list[str] = []
    for clause in clauses:
        raw_tokens = set(tokenize_raw(expand_contractions(clause.text)))
        if raw_tokens & key_markers:
            extracted.append(clause.text)
    return extracted


def check_grounding(
    reference_text: str,
    answer_text: str,
    required_facts: list[str] | None = None,
) -> GroundingReport:
    """Verify each claim in `answer_text` against `reference_text`.

    Returns a `GroundingReport` with per-claim verdicts, cited evidence clauses,
    optional required-fact coverage checks, and an overall triage action
    (PASS / ESCALATE_TO_HUMAN / FAIL).
    """
    ref_clauses = parse_reference_clauses(reference_text)
    indexed_ref, idf = _index_reference(ref_clauses)
    global_ref_tokens = (
        frozenset().union(*(rc.all_tokens for rc in indexed_ref))
        if indexed_ref
        else frozenset()
    )

    raw_claims, skipped_filler = extract_answer_claims(answer_text)
    answer_quantities = tuple(extract_quantities(answer_text))
    answer_restrictions = frozenset(extract_restriction_markers(answer_text))

    claim_results: list[ClaimResult] = []
    for idx, claim_text in enumerate(raw_claims, start=1):
        claim_results.append(
            _evaluate_claim(
                claim_id=f"C{idx}",
                claim_text=claim_text,
                indexed_ref=indexed_ref,
                idf=idf,
                global_ref_tokens=global_ref_tokens,
                answer_quantities=answer_quantities,
                answer_restrictions=answer_restrictions,
            )
        )

    req_results = _check_required_facts(required_facts or [], claim_results)

    # Overall triage decision: mirrors Assure/WAWM pass / doubtful-human / fail routing.
    has_contradiction = any(c.verdict == Verdict.CONTRADICTED for c in claim_results) or any(
        rf.status == FactStatus.CONTRADICTED for rf in req_results
    )
    has_unsupported = any(c.verdict == Verdict.UNSUPPORTED for c in claim_results)
    has_partial = any(c.verdict == Verdict.PARTIALLY_SUPPORTED for c in claim_results)
    has_missing_req = any(rf.status == FactStatus.MISSING for rf in req_results)

    if has_contradiction or has_unsupported:
        action = TriageAction.FAIL
    elif not claim_results or has_partial or has_missing_req:
        action = TriageAction.ESCALATE_TO_HUMAN
    else:
        action = TriageAction.PASS

    counts = {v.value: 0 for v in Verdict}
    for c in claim_results:
        counts[c.verdict.value] += 1
    missing_count = sum(1 for rf in req_results if rf.status != FactStatus.COVERED)

    summary_parts = [
        f"{counts['SUPPORTED']} supported",
        f"{counts['PARTIALLY_SUPPORTED']} partial",
        f"{counts['CONTRADICTED']} contradicted",
        f"{counts['UNSUPPORTED']} unsupported",
    ]
    if req_results:
        summary_parts.append(f"{missing_count}/{len(req_results)} required facts missing/conflicted")
    summary = f"{action.value}: " + ", ".join(summary_parts) + "."

    return GroundingReport(
        triage_action=action,
        summary=summary,
        claims=claim_results,
        required_facts=req_results,
        skipped_filler=skipped_filler,
        reference_clause_count=len(ref_clauses),
    )
