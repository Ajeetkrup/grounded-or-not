"""Command-line interface for running the grounding checker or built-in examples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .checker import check_grounding, extract_key_constraints
from .models import FactStatus, GroundingReport, Verdict

_VERDICT_BADGE = {
    Verdict.SUPPORTED: "[SUPPORTED]          ",
    Verdict.PARTIALLY_SUPPORTED: "[PARTIALLY_SUPPORTED]",
    Verdict.CONTRADICTED: "[CONTRADICTED]       ",
    Verdict.UNSUPPORTED: "[UNSUPPORTED]        ",
}

_FACT_BADGE = {
    FactStatus.COVERED: "[COVERED]     ",
    FactStatus.MISSING: "[MISSING]     ",
    FactStatus.CONTRADICTED: "[CONTRADICTED]",
}


def format_report(report: GroundingReport, title: str | None = None) -> str:
    """Format a GroundingReport for crisp, readable terminal inspection."""
    lines: list[str] = []
    if title:
        lines.append("=" * 78)
        lines.append(title)
        lines.append("=" * 78)

    lines.append(f"Triage Action : {report.triage_action.value}")
    lines.append(f"Summary       : {report.summary}")
    lines.append("")
    lines.append("Claims:")
    if not report.claims:
        lines.append("  (No verifiable factual claims extracted.)")
    for c in report.claims:
        badge = _VERDICT_BADGE[c.verdict]
        tag = " (off-topic)" if c.off_topic else ""
        lines.append(f"  {c.claim_id} {badge}{tag} {c.claim}")
        lines.append(f"     Reason   : {c.reason}")
        if c.evidence:
            cite_str = "; ".join(f'{e.clause_id}: "{e.text}"' for e in c.evidence)
            lines.append(f"     Evidence : {cite_str}")

    if report.required_facts:
        lines.append("")
        lines.append("Required Facts Check:")
        for rf in report.required_facts:
            lines.append(f"  {_FACT_BADGE[rf.status]} {rf.fact}")
            lines.append(f"     Detail   : {rf.reason}")

    if report.skipped_filler:
        lines.append("")
        lines.append(
            f"Skipped filler ({len(report.skipped_filler)}): "
            + " | ".join(report.skipped_filler)
        )

    return "\n".join(lines)


def _run_demo(as_json: bool, include_limitations: bool) -> int:
    # Ensure project root is importable when invoked as `python -m grounded_checker`.
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from examples.cases import EXAMPLE_CASES, KNOWN_LIMITATION_CASES, POLICY_DOCUMENT

    cases = list(EXAMPLE_CASES)
    if include_limitations:
        cases.extend(KNOWN_LIMITATION_CASES)

    if as_json:
        payload = []
        for case in cases:
            report = check_grounding(
                POLICY_DOCUMENT,
                case["answer"],
                required_facts=case.get("required_facts"),
            )
            payload.append(
                {
                    "id": case["id"],
                    "label": case["label"],
                    "expected_triage": case["expected_triage"],
                    "report": report.to_dict(),
                }
            )
        print(json.dumps(payload, indent=2))
        return 0

    for case in cases:
        report = check_grounding(
            POLICY_DOCUMENT,
            case["answer"],
            required_facts=case.get("required_facts"),
        )
        header = f"CASE: {case['id']} — {case['label']}"
        print(format_report(report, title=header))
        if case.get("note"):
            print(f"\nNote: {case['note']}")
        print()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m grounded_checker",
        description=(
            "Check which claims in an AI support answer are supported by a reference "
            "policy document. Run with no arguments to see all built-in example cases."
        ),
    )
    parser.add_argument("--ref", type=Path, help="Path to reference policy text file.")
    parser.add_argument("--answer", type=Path, help="Path to AI answer text file.")
    parser.add_argument("--ref-text", type=str, help="Inline reference policy text.")
    parser.add_argument("--answer-text", type=str, help="Inline AI answer text.")
    parser.add_argument(
        "--required",
        action="append",
        default=[],
        help="Required fact that must appear in the answer (repeatable).",
    )
    parser.add_argument(
        "--auto-required",
        action="store_true",
        help="Auto-extract mandatory/caveat clauses from the reference as required facts.",
    )
    parser.add_argument(
        "--include-limitations",
        action="store_true",
        help="When running built-in examples, also show documented failure modes.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    has_custom = any([args.ref, args.answer, args.ref_text, args.answer_text])
    if not has_custom:
        return _run_demo(as_json=args.json, include_limitations=args.include_limitations)

    ref_text = args.ref_text
    if args.ref:
        ref_text = args.ref.read_text(encoding="utf-8")

    answer_text = args.answer_text
    if args.answer:
        answer_text = args.answer.read_text(encoding="utf-8")

    if not ref_text or not answer_text:
        parser.error("Provide both a reference (--ref or --ref-text) and an answer (--answer or --answer-text).")

    required = list(args.required)
    if args.auto_required:
        required.extend(extract_key_constraints(ref_text))

    report = check_grounding(ref_text, answer_text, required_facts=required)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(format_report(report))
    return 0
