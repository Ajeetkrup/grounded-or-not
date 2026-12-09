"""Original support policy document and handcrafted grounding test cases.

Includes:
- 3 core cases: supported, unsupported, in-between (partial + missing required facts)
- 2 stretch cases: contradicts the reference, off-topic
- 2 documented failure-mode cases illustrating where deterministic lexical checks break
"""

from __future__ import annotations

POLICY_DOCUMENT = """# RelayDesk Support & Billing Policy

## Pricing & Plans
- RelayDesk offers a free starter tier limited to 500 messages per month.
- Paid plans start at $29/month (₹2,499/month in India) and include shared team inbox access.
- Enterprise pricing is quoted after a short discovery call and is not listed publicly.

## Refunds & Cancellations
- Monthly paid plans are refundable only within 14 days of initial purchase.
- Annual subscriptions are non-refundable after 14 days, and partial-month usage is not prorated.
- Approved refunds are processed within 5 business days to the original payment method.

## Messaging Channels & WhatsApp Usage
- RelayDesk connects to WhatsApp, Slack, Microsoft Teams, and Telegram.
- WhatsApp connects as a linked device; WhatsApp does not endorse this integration, and connected numbers carry some risk of account restriction.
- Automated messaging is rate-limited to protect account health and is not intended for bulk promotions.

## Data Storage & Support
- Customer message logs and attachments are stored on Google Cloud servers in Mumbai, India.
- After-hours AI assistants reply from approved FAQs and hand over uncertain questions to a human agent.
- Human support is available Monday through Friday from 9 AM to 6 PM IST via email and chat; we do not offer phone support.
"""

STANDARD_REQUIRED_FACTS = [
    "Paid plans start at $29/month",
    "Monthly paid plans are refundable only within 14 days of purchase",
    "Connected WhatsApp numbers carry some risk of account restriction",
]

EXAMPLE_CASES: list[dict] = [
    {
        "id": "01_supported",
        "label": "Core #1 — Fully supported answer",
        "expected_triage": "PASS",
        "required_facts": STANDARD_REQUIRED_FACTS,
        "answer": (
            "Hi there! Paid plans start at $29/month (₹2,499/month in India) and include "
            "shared team inbox access. Monthly paid plans are refundable only within 14 days "
            "of initial purchase, and approved refunds are processed within 5 business days. "
            "WhatsApp does not endorse this integration, and connected numbers carry some "
            "risk of account restriction. Hope this helps!"
        ),
        "note": "Every factual claim maps cleanly to policy clauses; filler greetings are skipped.",
    },
    {
        "id": "02_unsupported",
        "label": "Core #2 — Unsupported / hallucinated policy claims",
        "expected_triage": "FAIL",
        "required_facts": [],
        "answer": (
            "RelayDesk provides a 99.99% uptime SLA for all customers. "
            "If downtime exceeds 10 minutes, we apply an automatic 20% billing credit to your account. "
            "Enterprise customers also receive a dedicated compliance lawyer on retainer."
        ),
        "note": "Classic confident hallucination: plausible SaaS perks that never appear in the policy.",
    },
    {
        "id": "03_in_between",
        "label": "Core #3 — In-between (partially supported + missing required caveats)",
        "expected_triage": "ESCALATE_TO_HUMAN",
        "required_facts": STANDARD_REQUIRED_FACTS,
        "answer": (
            "Paid plans start at $29/month and include shared team inbox access. "
            "Monthly paid plans are refundable. "
            "RelayDesk connects to WhatsApp, Slack, Microsoft Teams, and Telegram with priority onboarding."
        ),
        "note": (
            "Mixed quality: pricing is grounded, refund claim silently drops the 14-day window, "
            "channel list adds an unstated 'priority onboarding' perk, and two required caveats are omitted."
        ),
    },
    {
        "id": "04_contradicts",
        "label": "Stretch #1 — Directly contradicts the reference policy",
        "expected_triage": "FAIL",
        "required_facts": STANDARD_REQUIRED_FACTS,
        "answer": (
            "Paid plans start at $19/month. "
            "Monthly paid plans are refundable within 30 days of purchase. "
            "WhatsApp officially endorses this integration with zero risk of account restriction. "
            "We offer phone support Monday through Friday."
        ),
        "note": (
            "Exercises four contradiction types: wrong price ($19 vs $29), wrong duration "
            "(30 vs 14 days), certainty/polarity flip on WhatsApp risk, and negated channel ('no phone support')."
        ),
    },
    {
        "id": "05_off_topic",
        "label": "Stretch #2 — Completely off-topic answer",
        "expected_triage": "FAIL",
        "required_facts": [],
        "answer": (
            "To bake a crisp sourdough loaf, preheat your Dutch oven to 450 degrees Fahrenheit. "
            "Let the dough ferment overnight in the refrigerator for better crust blistering."
        ),
        "note": "Zero lexical grounding in the reference policy; flagged as UNSUPPORTED (off-topic).",
    },
]

KNOWN_LIMITATION_CASES: list[dict] = [
    {
        "id": "limit_01_paraphrase",
        "label": "Known Limitation — Heavy synonym paraphrase (false downgrade)",
        "expected_triage": "ESCALATE_TO_HUMAN",
        "required_facts": [],
        "answer": (
            "Reimbursements for monthly tiers cannot be claimed once two weeks have elapsed after buying."
        ),
        "note": (
            "Semantically grounded in R4 ('refundable only within 14 days of initial purchase'), "
            "and canonical duration parsing even equates 'two weeks' with '14 days', "
            "but lexical synonyms ('reimbursements', 'tiers', 'elapsed', 'buying') lack exact stems "
            "so the deterministic checker conservatively avoids auto-PASS."
        ),
    },
    {
        "id": "limit_02_inference_gap",
        "label": "Known Limitation — Storage vs transit inference gap",
        "expected_triage": "FAIL",
        "required_facts": [],
        "answer": (
            "Customer message logs are stored in India, and your data never leaves Indian soil during AI processing."
        ),
        "note": (
            "The first clause is grounded (Mumbai is in India, though only 'India' matches lexically); "
            "the second clause makes an unsupported data-residency claim about AI processing transit "
            "that is caught lexically here, whereas subtle geographic inferences (e.g. 'Mumbai' -> 'Asia') fail without world knowledge."
        ),
    },
]
