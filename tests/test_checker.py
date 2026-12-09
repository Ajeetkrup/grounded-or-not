"""Automated unit tests for the deterministic grounding checker."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from examples.cases import (
    EXAMPLE_CASES,
    KNOWN_LIMITATION_CASES,
    POLICY_DOCUMENT,
    STANDARD_REQUIRED_FACTS,
)
from grounded_checker import (
    FactStatus,
    TriageAction,
    Verdict,
    check_grounding,
    extract_key_constraints,
)


class GroundingCheckerTests(unittest.TestCase):
    def _case_by_id(self, case_id: str) -> dict:
        for case in EXAMPLE_CASES + KNOWN_LIMITATION_CASES:
            if case["id"] == case_id:
                return case
        raise KeyError(case_id)

    def test_case_01_supported(self) -> None:
        case = self._case_by_id("01_supported")
        report = check_grounding(
            POLICY_DOCUMENT,
            case["answer"],
            required_facts=case["required_facts"],
        )
        self.assertEqual(report.triage_action, TriageAction.PASS)
        self.assertGreaterEqual(len(report.claims), 4)
        self.assertTrue(all(c.verdict == Verdict.SUPPORTED for c in report.claims))
        self.assertTrue(all(c.evidence for c in report.claims))
        self.assertTrue(
            all(rf.status == FactStatus.COVERED for rf in report.required_facts)
        )
        # Greeting and sign-off should be filtered out cleanly.
        self.assertTrue(any("Hope this helps" in s for s in report.skipped_filler))

    def test_case_02_unsupported_hallucinations(self) -> None:
        case = self._case_by_id("02_unsupported")
        report = check_grounding(POLICY_DOCUMENT, case["answer"])
        self.assertEqual(report.triage_action, TriageAction.FAIL)
        self.assertEqual(len(report.claims), 3)
        self.assertTrue(all(c.verdict == Verdict.UNSUPPORTED for c in report.claims))
        # In-domain hallucinations touch policy terms (e.g. account/enterprise/RelayDesk)
        # and should be distinguished from completely off-topic text.
        self.assertTrue(all(not c.off_topic for c in report.claims))

    def test_case_03_in_between_partial_and_missing_required(self) -> None:
        case = self._case_by_id("03_in_between")
        report = check_grounding(
            POLICY_DOCUMENT,
            case["answer"],
            required_facts=case["required_facts"],
        )
        self.assertEqual(report.triage_action, TriageAction.ESCALATE_TO_HUMAN)
        self.assertEqual(
            [c.verdict for c in report.claims],
            [
                Verdict.SUPPORTED,
                Verdict.PARTIALLY_SUPPORTED,
                Verdict.PARTIALLY_SUPPORTED,
            ],
        )
        self.assertIn("14 days", report.claims[1].reason)
        self.assertIn("out-of-policy", report.claims[2].reason)

        statuses = {rf.fact: rf.status for rf in report.required_facts}
        self.assertEqual(statuses["Paid plans start at $29/month"], FactStatus.COVERED)
        self.assertEqual(
            statuses["Monthly paid plans are refundable only within 14 days of purchase"],
            FactStatus.MISSING,
        )
        self.assertEqual(
            statuses["Connected WhatsApp numbers carry some risk of account restriction"],
            FactStatus.MISSING,
        )

    def test_case_04_contradicts_reference(self) -> None:
        case = self._case_by_id("04_contradicts")
        report = check_grounding(
            POLICY_DOCUMENT,
            case["answer"],
            required_facts=case["required_facts"],
        )
        self.assertEqual(report.triage_action, TriageAction.FAIL)
        self.assertEqual(len(report.claims), 4)
        self.assertTrue(
            all(c.verdict == Verdict.CONTRADICTED for c in report.claims),
            msg=[(c.claim, c.verdict, c.reason) for c in report.claims],
        )
        # Required facts contradicted by the wrong numbers/polarity should be flagged.
        self.assertTrue(
            any(rf.status == FactStatus.CONTRADICTED for rf in report.required_facts)
        )

    def test_case_05_off_topic(self) -> None:
        case = self._case_by_id("05_off_topic")
        report = check_grounding(POLICY_DOCUMENT, case["answer"])
        self.assertEqual(report.triage_action, TriageAction.FAIL)
        self.assertEqual(len(report.claims), 2)
        self.assertTrue(all(c.verdict == Verdict.UNSUPPORTED for c in report.claims))
        self.assertTrue(all(c.off_topic for c in report.claims))

    def test_comparator_direction_flip_detected(self) -> None:
        ref = "Free shipping applies only to orders over $50."
        ans = "Free shipping applies to orders under $50."
        report = check_grounding(ref, ans)
        self.assertEqual(report.triage_action, TriageAction.FAIL)
        self.assertEqual(report.claims[0].verdict, Verdict.CONTRADICTED)

    def test_duration_equivalence_two_weeks_equals_14_days(self) -> None:
        ref = "Monthly paid plans are refundable only within 14 days of purchase."
        ans = "Monthly paid plans are refundable only within two weeks of purchase."
        report = check_grounding(ref, ans)
        self.assertEqual(report.claims[0].verdict, Verdict.SUPPORTED)

    def test_two_sentence_condition_split_is_not_penalized(self) -> None:
        ref = "Monthly paid plans are refundable only within 14 days of initial purchase."
        ans = (
            "Monthly paid plans are refundable. "
            "Refunds apply only within 14 days of initial purchase."
        )
        report = check_grounding(ref, ans)
        self.assertEqual(report.triage_action, TriageAction.PASS)
        self.assertTrue(all(c.verdict == Verdict.SUPPORTED for c in report.claims))

    def test_auto_extract_constraints(self) -> None:
        constraints = extract_key_constraints(POLICY_DOCUMENT)
        self.assertGreaterEqual(len(constraints), 4)
        self.assertTrue(any("14 days" in c for c in constraints))
        self.assertTrue(any("phone support" in c.lower() for c in constraints))

    def test_documented_limitation_heavy_paraphrase_does_not_false_pass(self) -> None:
        """Documents where lexical checking falls short: heavy synonym paraphrase.

        The claim is semantically supported by R4, yet lexical overlap is low.
        We verify the checker fails *safely* (does NOT return an overconfident PASS
        on unverified terms), motivating a Tier-2 semantic verifier for escalated cases.
        """
        case = self._case_by_id("limit_01_paraphrase")
        report = check_grounding(POLICY_DOCUMENT, case["answer"])
        self.assertNotEqual(report.triage_action, TriageAction.PASS)

    def test_cli_runs_with_one_command_and_json_output(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [sys.executable, "-m", "grounded_checker", "--json"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(len(data), len(EXAMPLE_CASES))
        for item in data:
            self.assertEqual(
                item["report"]["triage_action"],
                item["expected_triage"],
                msg=f"Mismatch on {item['id']}: {item['report']['summary']}",
            )

    def test_cli_inline_custom_check(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "grounded_checker",
                "--ref-text",
                "Standard shipping takes 5 business days. Express shipping costs $15.",
                "--answer-text",
                "Standard shipping takes 5 business days. Express shipping is free.",
                "--required",
                "Express shipping costs $15",
                "--json",
            ],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["triage_action"], "FAIL")
        self.assertEqual(data["claims"][0]["verdict"], "SUPPORTED")
        self.assertEqual(data["claims"][1]["verdict"], "CONTRADICTED")
        self.assertEqual(data["required_facts"][0]["status"], "CONTRADICTED")


if __name__ == "__main__":
    unittest.main()
