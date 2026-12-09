# Grounded or Not

A small, deterministic, zero-dependency Python checker that verifies an AI support answer claim-by-claim against a reference policy document—flagging what is supported, what is partially grounded or missing required caveats, what contradicts the policy, and what was invented out of thin air.

Built with Python 3 standard library only (`>= 3.10`). No paid APIs, no external packages, no secrets.

---

## Run It in One Command

```bash
# Run all 5 handcrafted example cases (3 core + 2 stretches)
python -m grounded_checker

# Run the automated test suite (12 tests)
python -m unittest discover -s tests -v
```

### Other CLI options

```bash
# Also display documented failure-mode cases (where deterministic checks fall short)
python -m grounded_checker --include-limitations

# Check your own reference policy and AI answer
python -m grounded_checker --ref policy.txt --answer answer.txt --required "Refunds within 14 days"

# Check inline strings and emit machine-readable JSON
python -m grounded_checker \
  --ref-text "Paid plans start at $29/month. Refunds are only within 14 days." \
  --answer-text "Paid plans start at $19/month. Refunds are available anytime." \
  --json

# Auto-extract mandatory/caveat clauses from the reference as required facts
python -m grounded_checker --ref policy.txt --answer answer.txt --auto-required
```

### Python API

```python
from grounded_checker import check_grounding

report = check_grounding(
    reference_text="Monthly paid plans are refundable only within 14 days of purchase.",
    answer_text="Monthly paid plans are refundable within 30 days of purchase.",
    required_facts=["Refunds are only within 14 days of purchase"],
)
print(report.triage_action)  # TriageAction.FAIL
print(report.claims[0])      # Verdict.CONTRADICTED + Numeric conflict reason + cited R1
```

---

## How It Works

Each check runs through five readable, deterministic stages:

1. **Reference indexing (`text_utils.py`)**
   Splits the policy into numbered clauses (`R1`, `R2`, …) with heading/section context, computes per-term IDF weights across clauses, and extracts structured **quantities** (currencies + billing cadences, percentages, canonicalized durations so `2 weeks == 14 days`, rates, counts, `24/7`, and comparator bounds like `within` / `over` / `under`).
2. **Atomic claim extraction (`text_utils.py`)**
   Splits the AI answer into individual claims (handling `;`, contrasting clauses like `, but`, and independent `, and` clauses without breaking comma-separated lists) while stripping phatic filler (`"Hi there!"`, `"Hope this helps!"`) and logging skipped filler transparently.
3. **Evidence alignment (`checker.py`)**
   Ranks reference clauses for each claim using IDF-weighted topic overlap, bigram recall, and quantity-type affinity. Supports clean 2-clause synthesis when a claim combines two policy rules.
4. **Claim-level verification (`checker.py`)**
   Evaluates each claim in strict priority order:
   - **`UNSUPPORTED` (`off_topic=True`)**: Negligible lexical overlap with the entire reference document (e.g., baking sourdough when asked about billing).
   - **`CONTRADICTED`**: Same topic as a reference clause, but conflicts on a number/price/duration/comparator direction (`$19` vs `$29`, `30 days` vs `14 days`, `under $50` vs `over $50`), flips **local negation polarity** around shared terms (`we offer phone support` vs `we do not offer phone support`), uses an asymmetric policy antonym (`free` vs `paid`), or asserts certainty/zero-risk against a policy risk warning.
   - **`UNSUPPORTED` (in-domain hallucination)**: Touches domain words (`RelayDesk`, `account`, `enterprise`) but invents unbacked perks/SLAs (`99.99% uptime SLA`, `automatic 20% billing credit`).
   - **`PARTIALLY_SUPPORTED`**: Grounded core, but adds out-of-policy terms (`with priority onboarding`), adds unbacked numbers/absolutes (`guaranteed`, `unlimited`, `24/7`), or **silently drops a qualifying limit** from the cited clause (e.g., `"Monthly paid plans are refundable"` dropping `"only within 14 days"`, while not penalizing clean multi-sentence answers that state the condition in the next sentence).
   - **`SUPPORTED`**: High weighted lexical grounding with matching quantities, matching polarity, and no unbacked additions. Every verdict cites exact reference clause IDs (`R2`, `R4`, …).
5. **Required facts & triage routing (`checker.py`)**
   Checks optional `required_facts` (covered / missing / contradicted) and rolls up an answer-level `TriageAction`:
   - **`PASS`**: All claims supported, all required facts covered.
   - **`ESCALATE_TO_HUMAN`**: No outright contradictions or fabrications, but at least one partial/ambiguous claim or missing required caveat.
   - **`FAIL`**: Any contradicted or unsupported claim.

---

## Project Layout

```text
grounded-or-not/
├── grounded_checker/
│   ├── __init__.py     # Public API exports
│   ├── __main__.py     # Enables `python -m grounded_checker`
│   ├── models.py       # Dataclasses & enums (Verdict, TriageAction, GroundingReport)
│   ├── text_utils.py   # Sentence/claim splitting, stemming, quantity & negation parsing
│   ├── checker.py      # IDF alignment, contradiction/omission rules, required-fact check
│   └── cli.py          # Formatted terminal & JSON CLI
├── examples/
│   └── cases.py        # Original policy + 5 example cases + 2 documented failure modes
└── tests/
    └── test_checker.py # 12 unit tests covering core, stretches, edge cases, and CLI
```

---

## Handcrafted Cases Included

All 5 cases run against an original messaging/billing support policy (`examples/cases.py`):

| Case | Category | What it tests | Expected Triage |
|---|---|---|---|
| `01_supported` | Core | Fully grounded claims, filler greetings skipped, all 3 required caveats covered | `PASS` |
| `02_unsupported` | Core | Confident in-domain hallucinations (`99.99% SLA`, `20% credit`, `compliance lawyer`) | `FAIL` |
| `03_in_between` | Core + Stretch | Pricing grounded, refund claim silently drops `14 days`, channels claim appends unstated `priority onboarding`, 2 required caveats missing | `ESCALATE_TO_HUMAN` |
| `04_contradicts` | Stretch | 4 distinct contradictions: wrong price (`$19` vs `$29`), wrong window (`30` vs `14 days`), WhatsApp certainty/polarity flip, negated channel (`phone support`) | `FAIL` |
| `05_off_topic` | Stretch | Completely unrelated sourdough baking advice (`off_topic=True`) | `FAIL` |

---

## Where This Checker Gets It Wrong

Deterministic lexical + rule checks are fast, transparent, and great at catching exact numeric/polarity drift—but they have real failure modes (two are runnable via `python -m grounded_checker --include-limitations`):

1. **Heavy synonym paraphrases (false downgrades / false escalations)**
   `"Reimbursements for monthly tiers cannot be claimed once two weeks have elapsed after buying"` is semantically grounded in `R4` (`"Monthly paid plans are refundable only within 14 days of initial purchase"`). Canonical duration parsing equates `two weeks` with `14 days`, yet lexical mismatches (`reimbursements`/`refunds`, `tiers`/`plans`, `buying`/`purchase`) prevent an auto-`PASS` and route it to `ESCALATE_TO_HUMAN`.
2. **World-knowledge & implicit inferences**
   If the policy says logs are stored in `"Mumbai, India"`, the checker has no geographic or architectural knowledge to know `"stored in Asia"` is true while `"never leaves Indian soil during AI processing"` conflates *storage* with *inference transit*.
3. **Cross-sentence coreference & multi-hop rules**
   If `R1` defines `"Pro plans"` and `R2` starts with `"They exclude custom SLAs"`, sentence-local indexing can miss what `"They"` refers to.
4. **Complex or double-negation syntax**
   A 4-token lookback window handles standard support prose (`"does not endorse"`, `"we do not offer phone support"`, `"zero risk"`), but can misfire on nested or passive double negations (`"It is not uncommon for refunds not to be delayed"`).

Importantly, the checker is tuned to **fail conservatively**: unknown phrasing routes to `ESCALATE_TO_HUMAN` rather than silently returning a confident `PASS`.

---

## One Thing I'd Change Next

Keep this deterministic engine as a **Tier-1 fast gate** (zero cost, sub-millisecond, deterministic on prices/durations/negations/required checklists), and add a **calibrated Tier-2 semantic verifier** (a small NLI cross-encoder like DeBERTa-v3-NLI, or a structured LLM judge constrained to return verbatim evidence spans) **only on claims that land in `PARTIALLY_SUPPORTED` / `ESCALATE_TO_HUMAN`**.

Alongside that, I would build a labeled **golden eval set (~100–200 real support transcripts)** and optimize thresholds for **asymmetric error cost**: a confident *false pass* (sending a hallucinated refund promise to a customer) is far more expensive than a *false escalation* (holding a paraphrased answer for human review).

---

## Note on frty2 (Assure, Academy & WAWM)

Looking at [frty2.ai](https://frty2.ai/), the same core verification pattern shows up across all three products—only the evidence modality changes:

- **WAWM (after-hours FAQ & price-list assistants)**: Directly mirrors this repo. Before sending an after-hours WhatsApp reply, a two-tier checker verifies prices, policies, and mandatory disclosures (e.g., WhatsApp restriction risk), blocking hallucinations and routing `ESCALATE_TO_HUMAN` replies into the shared team inbox instead of guessing.
- **Assure (video-call inspections)**: Assure *"goes by what it sees, never by what it is told"*—marking each checklist item pass/fail with photo evidence and routing doubtful cases to a human officer (~85% auto-resolved). That is the exact same `PASS / ESCALATE_TO_HUMAN / FAIL` funnel: replace text spans (`R4`) with visual crop evidence + freshness checks, replace required policy facts with mandatory inspection items, and calibrate the escalation band so false passes stay near zero.
- **Academy (live software tutor)**: Grounding splits into two checks—verifying the tutor's next instruction against the expert's recorded workflow (preventing hallucinated menu steps) and verifying the learner's live screen state before advancing to the next lesson.
