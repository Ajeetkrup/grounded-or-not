"""Text segmentation, normalization, and structured fact extraction (stdlib only)."""

from __future__ import annotations

import re
from typing import Iterable

from .models import Quantity, ReferenceClause

# Contractions expanded before tokenization so negations are preserved explicitly.
_CONTRACTIONS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bcan['’]t\b", re.I), "can not"),
    (re.compile(r"\bcannot\b", re.I), "can not"),
    (re.compile(r"\bwon['’]t\b", re.I), "will not"),
    (re.compile(r"\bshan['’]t\b", re.I), "shall not"),
    (re.compile(r"\bdon['’]t\b", re.I), "do not"),
    (re.compile(r"\bdoesn['’]t\b", re.I), "does not"),
    (re.compile(r"\bdidn['’]t\b", re.I), "did not"),
    (re.compile(r"\bisn['’]t\b", re.I), "is not"),
    (re.compile(r"\baren['’]t\b", re.I), "are not"),
    (re.compile(r"\bwasn['’]t\b", re.I), "was not"),
    (re.compile(r"\bweren['’]t\b", re.I), "were not"),
    (re.compile(r"\bhaven['’]t\b", re.I), "have not"),
    (re.compile(r"\bhasn['’]t\b", re.I), "has not"),
    (re.compile(r"\bhadn['’]t\b", re.I), "had not"),
    (re.compile(r"\bwouldn['’]t\b", re.I), "would not"),
    (re.compile(r"\bshouldn['’]t\b", re.I), "should not"),
    (re.compile(r"\bcouldn['’]t\b", re.I), "could not"),
    (re.compile(r"\bmustn['’]t\b", re.I), "must not"),
    (re.compile(r"\bit['’]s\b", re.I), "it is"),
    (re.compile(r"\bwe['’]re\b", re.I), "we are"),
    (re.compile(r"\byou['’]re\b", re.I), "you are"),
    (re.compile(r"\bthey['’]re\b", re.I), "they are"),
    (re.compile(r"\bwe['’]ll\b", re.I), "we will"),
    (re.compile(r"\byou['’]ll\b", re.I), "you will"),
]

# General function words excluded from topic alignment.
# Negation, modality, and truth-bearing qualifiers are handled separately.
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "for",
        "from",
        "get",
        "gets",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "him",
        "his",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "let",
        "may",
        "me",
        "might",
        "more",
        "most",
        "my",
        "of",
        "on",
        "or",
        "our",
        "out",
        "per",
        "please",
        "shall",
        "she",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "us",
        "very",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
        # Keep negation/modality out of topic matching so opposite-polarity
        # sentences still align to each other before polarity comparison.
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "only",
        "must",
        "also",
        "about",
        "still",
        "even",
        "already",
        "currently",
    }
)

NEGATION_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "unable",
        "unavailable",
        "ineligible",
        "non-refundable",
        "nonrefundable",
        "unendorsed",
        "prohibited",
        "forbidden",
        "excluded",
        "excludes",
        "excluding",
        "disallow",
        "disallowed",
        "zero",
    }
)

# Phrases that denote negation or absence even without a bare "not".
NEGATION_PHRASES: tuple[str, ...] = (
    "no risk",
    "zero risk",
    "not endorsed",
    "does not endorse",
    "do not endorse",
    "not available",
    "not eligible",
    "not included",
    "not covered",
    "not supported",
    "not guaranteed",
    "not allowed",
    "not intended",
    "not for",
    "cannot be",
    "can not be",
)

RESTRICTION_MARKERS: frozenset[str] = frozenset(
    {
        "only",
        "except",
        "unless",
        "excluding",
        "excluded",
        "excludes",
        "subject",
        "limited",
        "limit",
        "cap",
        "capped",
        "within",
        "risk",
        "restricted",
        "restriction",
        "must",
        "require",
        "required",
        "requires",
        "eligible",
        "prorated",
        "non-refundable",
        "nonrefundable",
    }
)

ABSOLUTE_OR_GUARANTEE_MARKERS: frozenset[str] = frozenset(
    {
        "always",
        "every",
        "unconditional",
        "unconditionally",
        "unlimited",
        "guarantee",
        "guaranteed",
        "guarantees",
        "instant",
        "instantly",
        "automatic",
        "automatically",
        "officially",
        "24/7",
    }
)

# Common greetings / phatic closings in support bot replies.
_FILLER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(hi|hello|hey|dear\s+\w+|good\s+(morning|afternoon|evening))[\s,!.]*$",
        re.I,
    ),
    re.compile(
        r"^(thanks|thank\s+you)(\s+for\s+(reaching\s+out|contacting\s+us|asking|your\s+message|getting\s+in\s+touch))?[\s,!.]*$",
        re.I,
    ),
    re.compile(
        r"^(happy|glad|here)\s+to\s+help[\s,!.]*$",
        re.I,
    ),
    re.compile(
        r"^(please\s+)?let\s+(me|us)\s+know\s+if\s+you\s+(have|need)\b.*$",
        re.I,
    ),
    re.compile(
        r"^(feel\s+free\s+to\s+(reach\s+out|ask|contact))\b.*$",
        re.I,
    ),
    re.compile(
        r"^(hope\s+this\s+helps|have\s+a\s+(great|good|nice)\s+day|best\s+regards|cheers)[\s,!.]*$",
        re.I,
    ),
    re.compile(
        r"^(sure|certainly|of\s+course|great\s+question),?\s*(here\s+(is|are)\s+(the\s+)?(details|info|information|what\s+you\s+need))?[\s:!.]*$",
        re.I,
    ),
)

_GREETING_PREFIX = re.compile(
    r"^(?:hi(?:\s+there)?|hello|hey|sure|certainly|of\s+course|thanks\s+for\s+asking|great\s+question)[,!]\s+",
    re.I,
)

# Common abbreviations that should not trigger sentence splits.
_ABBREV_PATTERN = re.compile(
    r"\b(?:e\.g|i\.e|etc|vs|mr|ms|mrs|dr|rs|u\.s|u\.k|no|inc|ltd|co)\.$",
    re.I,
)

# Verbs / auxiliaries signaling that a clause after ", and " is an independent claim.
_CLAUSE_VERBS: frozenset[str] = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "be",
        "has",
        "have",
        "had",
        "can",
        "cannot",
        "will",
        "would",
        "should",
        "must",
        "may",
        "might",
        "do",
        "does",
        "did",
        "include",
        "includes",
        "included",
        "offer",
        "offers",
        "offered",
        "provide",
        "provides",
        "provided",
        "take",
        "takes",
        "cost",
        "costs",
        "start",
        "starts",
        "require",
        "requires",
        "required",
        "allow",
        "allows",
        "allowed",
        "guarantee",
        "guarantees",
        "guaranteed",
        "apply",
        "applies",
        "cover",
        "covers",
        "covered",
        "carry",
        "carries",
        "support",
        "supports",
        "supported",
        "reply",
        "replies",
        "hand",
        "hands",
        "store",
        "stores",
        "stored",
        "receive",
        "receives",
        "get",
        "gets",
        "give",
        "gives",
        "remain",
        "remains",
        "work",
        "works",
        "run",
        "runs",
        "connect",
        "connects",
        "endorse",
        "endorses",
        "endorsed",
        "limit",
        "limits",
        "send",
        "sends",
        "use",
        "uses",
        "leave",
        "leaves",
        "stay",
        "stays",
        "route",
        "routes",
        "exceed",
        "exceeds",
        "bake",
        "bakes",
        "preheat",
        "keep",
        "keeps",
    }
)

_NUMBER_WORDS: dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "two": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "forty": 40.0,
    "forty-five": 45.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "ninety": 90.0,
    "hundred": 100.0,
}

_CURRENCY_SYMBOLS: dict[str, str] = {
    "$": "USD",
    "usd": "USD",
    "₹": "INR",
    "inr": "INR",
    "rs": "INR",
    "rs.": "INR",
    "€": "EUR",
    "eur": "EUR",
    "£": "GBP",
    "gbp": "GBP",
}

_DURATION_TO_HOURS: dict[str, float] = {
    "minute": 1.0 / 60.0,
    "min": 1.0 / 60.0,
    "hour": 1.0,
    "hr": 1.0,
    "day": 24.0,
    "business_day": 24.0,
    "week": 168.0,
    "wk": 168.0,
    "month": 720.0,
    "mo": 720.0,
    "year": 8760.0,
    "yr": 8760.0,
}

# Small, transparent set of protected words that must not lose trailing letters.
_PROTECTED_WORDS: frozenset[str] = frozenset(
    {
        "business",
        "address",
        "access",
        "process",
        "status",
        "focus",
        "plus",
        "less",
        "unless",
        "always",
        "free",
        "fee",
        "fees",
        "agree",
        "guarantee",
        "service",
        "services",
        "whatsapp",
        "teams",
        "aws",
        "sla",
        "sms",
        "api",
        "faq",
        "faqs",
        "usd",
        "inr",
        "eur",
        "gbp",
        "india",
        "indian",
        "mumbai",
        "singapore",
        "english",
        "hindi",
        "phone",
        "online",
        "uptime",
        "offline",
    }
)


def expand_contractions(text: str) -> str:
    """Expand common English contractions while preserving meaning and negation."""
    result = text
    for pattern, repl in _CONTRACTIONS:
        result = pattern.sub(repl, result)
    return result


def normalize_word(word: str) -> str:
    """Conservative, deterministic stemmer for policy and support prose."""
    w = word.lower().strip("’'")
    if w.endswith("'s") or w.endswith("’s"):
        w = w[:-2]
    if len(w) <= 3 or w in _PROTECTED_WORDS:
        if w == "fees":
            return "fee"
        if w == "faqs":
            return "faq"
        if w == "services":
            return "service"
        return w

    # Plurals
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("sses") and len(w) > 5:
        w = w[:-2]
    elif re.search(r"(ch|sh|x|z)es$", w) and len(w) > 4:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "ys", "os")):
        w = w[:-1]

    if w in _PROTECTED_WORDS or len(w) <= 3:
        return w

    # Nominalization (-ation / -tion / -sion) for policy nouns like restriction/connection
    if w.endswith("ation") and len(w) > 7:
        return w[:-5]
    if w.endswith("tion") and len(w) > 6:
        return w[:-3]  # restriction -> restrict, connection -> connect

    # Inflections (-ing / -ed / -able)
    if w.endswith("able") and len(w) > 6 and w != "available":
        base = w[:-4]
        if len(base) >= 4:
            return base
    if w.endswith("ing") and len(w) > 5:
        base = w[:-3]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsfz":
            base = base[:-1]
        return base
    if w.endswith("ed") and len(w) > 4:
        if w.endswith("eed"):
            return w[:-1]  # guaranteed -> guarantee
        base = w[:-2]
        if base.endswith("i") and len(base) > 3:
            return base[:-1] + "y"  # applied -> apply
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsfz":
            base = base[:-1]
        return base

    # Strip silent trailing 'e' on longer stems so endorse/endorsed and include/included align.
    if w.endswith("e") and len(w) > 4 and not w.endswith(("ee", "ie", "ye", "ce", "ge")):
        return w[:-1]

    return w


def tokenize_raw(text: str) -> list[str]:
    """Return lowercased word tokens (preserving hyphenated words and 24/7)."""
    expanded = expand_contractions(text)
    raw_tokens = re.findall(r"24/7|[a-zA-Z0-9]+(?:[-'][a-zA-Z0-9]+)*", expanded.lower())
    return raw_tokens


def extract_topic_tokens(text: str, include_numbers: bool = False) -> list[str]:
    """Extract normalized content tokens for topic alignment (stopwords removed)."""
    tokens: list[str] = []
    for raw in tokenize_raw(text):
        if raw == "24/7":
            tokens.append("24/7")
            continue
        if not include_numbers and re.fullmatch(r"\d+(?:\.\d+)?", raw):
            continue
        # Split hyphenated compounds into parts as well as keeping non-trivial stems.
        parts = raw.split("-") if "-" in raw else [raw]
        for part in parts:
            if not part or part in STOPWORDS:
                continue
            if not include_numbers and re.fullmatch(r"\d+", part):
                continue
            norm = normalize_word(part)
            if norm and norm not in STOPWORDS and len(norm) > 1:
                tokens.append(norm)
    return tokens


def extract_bigrams(tokens: Iterable[str]) -> set[tuple[str, str]]:
    seq = list(tokens)
    return {(seq[i], seq[i + 1]) for i in range(len(seq) - 1)}


def split_sentences(text: str) -> list[str]:
    """Split text into clean sentences without breaking decimals or abbreviations."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    for match in re.finditer(r"([.!?])(?:\s+|$)", cleaned):
        end = match.end(1)
        candidate = cleaned[start:end].strip()
        # Avoid splitting on abbreviations like "e.g." or "Rs."
        if match.group(1) == "." and _ABBREV_PATTERN.search(candidate):
            continue
        # Avoid splitting inside decimals (defensive; whitespace check handles most).
        if (
            match.group(1) == "."
            and end < len(cleaned)
            and cleaned[end - 2 : end - 1].isdigit()
            and cleaned[end : end + 1].isdigit()
        ):
            continue
        if candidate:
            sentences.append(candidate)
        start = match.end()

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _is_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("#"):
        return True
    if stripped.endswith(":") and len(stripped.split()) <= 6 and "." not in stripped:
        return True
    return False


def parse_reference_clauses(reference_text: str) -> list[ReferenceClause]:
    """Parse a reference document into indexed clauses (R1, R2, ...) with section context."""
    clauses: list[ReferenceClause] = []
    doc_title = ""
    current_section = ""
    idx = 1

    for raw_line in reference_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _is_heading(line):
            clean_heading = line.lstrip("#").rstrip(":").strip()
            if line.startswith("# ") and not doc_title:
                doc_title = clean_heading
                current_section = clean_heading
            else:
                current_section = (
                    f"{doc_title} - {clean_heading}" if doc_title else clean_heading
                )
            continue

        # Strip markdown bullet / numbered list prefix.
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue

        for sentence in split_sentences(line):
            # Also split semicolon-separated rules inside a single bullet.
            subparts = [p.strip() for p in sentence.split(";") if len(p.strip().split()) >= 3]
            if len(subparts) >= 2:
                for sub in subparts:
                    clauses.append(
                        ReferenceClause(
                            clause_id=f"R{idx}",
                            text=sub,
                            section=current_section,
                        )
                    )
                    idx += 1
            else:
                clauses.append(
                    ReferenceClause(
                        clause_id=f"R{idx}",
                        text=sentence,
                        section=current_section,
                    )
                )
                idx += 1

    return clauses


def is_filler_sentence(sentence: str) -> bool:
    """Return True if the sentence is purely conversational filler with no factual claim."""
    stripped = sentence.strip()
    if not stripped:
        return True
    for pattern in _FILLER_PATTERNS:
        if pattern.match(stripped):
            return True
    # Very short sentence with no numbers and <= 1 topic token (e.g. "Sure!", "Got it.")
    if len(extract_topic_tokens(stripped)) <= 1 and not re.search(r"\d", stripped):
        return True
    return False


def _looks_like_independent_clause(fragment: str) -> bool:
    words = tokenize_raw(fragment)
    if len(words) < 4:
        return False
    return any(w in _CLAUSE_VERBS for w in words)


def _split_compound_sentence(sentence: str) -> list[str]:
    """Split a compound sentence into atomic factual clauses without breaking lists."""
    # 1. Semicolons
    segments = [s.strip() for s in sentence.split(";") if s.strip()]

    # 2. Contrasting conjunctions (", but ", ", however, ", ", although ", ", whereas ")
    contrast_re = re.compile(
        r",\s+(?:but|however|although|whereas)\b,?\s+",
        re.I,
    )
    after_contrast: list[str] = []
    for seg in segments:
        parts = [p.strip() for p in contrast_re.split(seg) if p.strip()]
        if len(parts) > 1 and all(len(p.split()) >= 3 for p in parts):
            after_contrast.extend(parts)
        else:
            after_contrast.append(seg)

    # 3. Coordinating ", and " ONLY when both sides are independent clauses.
    final_claims: list[str] = []
    and_re = re.compile(r",\s+and\s+", re.I)
    for seg in after_contrast:
        parts = [p.strip() for p in and_re.split(seg) if p.strip()]
        if len(parts) > 1:
            merged: list[str] = [parts[0]]
            for right in parts[1:]:
                if len(merged[-1].split()) >= 4 and _looks_like_independent_clause(right):
                    merged.append(right)
                else:
                    merged[-1] = f"{merged[-1]}, and {right}"
            final_claims.extend(merged)
        else:
            final_claims.append(seg)

    return final_claims


def extract_answer_claims(answer_text: str) -> tuple[list[str], list[str]]:
    """Extract atomic claims and skipped conversational filler from an AI answer."""
    claims: list[str] = []
    skipped: list[str] = []

    for raw_line in answer_text.splitlines():
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", raw_line.strip()).strip()
        if not line:
            continue

        for sentence in split_sentences(line):
            if is_filler_sentence(sentence):
                skipped.append(sentence)
                continue

            cleaned = _GREETING_PREFIX.sub("", sentence).strip()
            if not cleaned or is_filler_sentence(cleaned):
                skipped.append(sentence)
                continue

            for subclaim in _split_compound_sentence(cleaned):
                if is_filler_sentence(subclaim):
                    skipped.append(subclaim)
                else:
                    claims.append(subclaim)

    return claims, skipped


def _detect_comparator(prefix: str) -> str:
    tail = " ".join(prefix.lower().split()[-4:])
    if re.search(
        r"\b(within|up to|at most|under|less than|below|maximum|max|before|no more than)\b",
        tail,
    ):
        return "max"
    if re.search(
        r"\b(at least|over|more than|above|minimum|min|starting at|starts at|starting from|from|after)\b",
        tail,
    ):
        return "min"
    if re.search(r"\b(about|around|roughly|approximately|nearly)\b", tail):
        return "approx"
    return "exact"


def _parse_number_str(raw_num: str) -> float:
    low = raw_num.lower().strip()
    if low in _NUMBER_WORDS:
        return _NUMBER_WORDS[low]
    return float(low.replace(",", ""))


def extract_quantities(text: str) -> list[Quantity]:
    """Extract structured currencies, percentages, durations, rates, and 24/7 markers."""
    quantities: list[Quantity] = []
    used_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in used_spans)

    # 1. Special availability marker: 24/7
    for m in re.finditer(r"\b24/7\b", text):
        quantities.append(
            Quantity(
                value=24.0,
                unit_type="availability",
                unit="24/7",
                raw=m.group(0),
            )
        )
        used_spans.append(m.span())

    # 2. Currencies ($29.99/month, ₹2,499, USD 50, Rs. 2499 per month)
    currency_re = re.compile(
        r"(?P<sym>\$|₹|€|£|\b(?:USD|INR|EUR|GBP|Rs\.?)\s*)(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)"
        r"(?:\s*(?:/|\bper\s+|\ba\s+)(?P<cadence>month|mo|year|yr|week|day)\b)?",
        re.I,
    )
    for m in currency_re.finditer(text):
        if _overlaps(*m.span()):
            continue
        sym_key = m.group("sym").strip().lower()
        code = _CURRENCY_SYMBOLS.get(sym_key, sym_key.upper())
        val = _parse_number_str(m.group("num"))
        cadence = (m.group("cadence") or "").lower()
        if cadence == "mo":
            cadence = "month"
        elif cadence == "yr":
            cadence = "year"
        unit = f"{code}/{cadence}" if cadence else code
        comp = _detect_comparator(text[: m.start()])
        quantities.append(
            Quantity(
                value=val,
                unit_type=f"currency:{code}",
                unit=unit,
                raw=m.group(0).strip(),
                comparator=comp,
            )
        )
        used_spans.append(m.span())

    # 3. Percentages (99.99%, 20 percent)
    percent_re = re.compile(
        r"(?P<num>\d+(?:\.\d+)?)\s*(?:%|\bpercent\b)",
        re.I,
    )
    for m in percent_re.finditer(text):
        if _overlaps(*m.span()):
            continue
        val = _parse_number_str(m.group("num"))
        comp = _detect_comparator(text[: m.start()])
        quantities.append(
            Quantity(
                value=val,
                unit_type="percent",
                unit="%",
                raw=m.group(0).strip(),
                comparator=comp,
            )
        )
        used_spans.append(m.span())

    # 4. Durations (14 days, 5 business days, 48 hours, two weeks, 6 months)
    num_words_alt = "|".join(sorted(_NUMBER_WORDS.keys(), key=len, reverse=True))
    duration_re = re.compile(
        rf"\b(?P<num>\d+(?:\.\d+)?|{num_words_alt})(?:\s*-?\s*|\s+)"
        r"(?P<biz>business\s+|working\s+)?"
        r"(?P<unit>minutes?|mins?|hours?|hrs?|days?|weeks?|wks?|months?|mos?|years?|yrs?)\b",
        re.I,
    )
    for m in duration_re.finditer(text):
        if _overlaps(*m.span()):
            continue
        val = _parse_number_str(m.group("num"))
        raw_unit = m.group("unit").lower().rstrip("s")
        if raw_unit == "min":
            raw_unit = "minute"
        elif raw_unit == "hr":
            raw_unit = "hour"
        elif raw_unit == "wk":
            raw_unit = "week"
        elif raw_unit == "mo":
            raw_unit = "month"
        elif raw_unit == "yr":
            raw_unit = "year"
        unit = "business_day" if (m.group("biz") and raw_unit == "day") else raw_unit
        canonical = val * _DURATION_TO_HOURS.get(unit, 1.0)
        comp = _detect_comparator(text[: m.start()])
        quantities.append(
            Quantity(
                value=val,
                unit_type="duration",
                unit=unit,
                raw=m.group(0).strip(),
                comparator=comp,
                canonical_value=canonical,
            )
        )
        used_spans.append(m.span())

    # 5. Rates / bandwidth (0.3 Mbps, 500 ms, 10 GB)
    rate_re = re.compile(
        r"\b(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\s*(?P<unit>mbps|kbps|gbps|ms|gb|mb|tb)\b",
        re.I,
    )
    for m in rate_re.finditer(text):
        if _overlaps(*m.span()):
            continue
        val = _parse_number_str(m.group("num"))
        unit = m.group("unit").lower()
        comp = _detect_comparator(text[: m.start()])
        quantities.append(
            Quantity(
                value=val,
                unit_type=f"rate:{unit}",
                unit=unit,
                raw=m.group(0).strip(),
                comparator=comp,
            )
        )
        used_spans.append(m.span())

    # 6. Generic counted quantities (10,000 contacts, 3 retries, 5 seats)
    count_re = re.compile(
        r"\b(?P<num>\d+(?:,\d{3})*(?:\.\d+)?)\+?\s+(?P<noun>[a-zA-Z]{3,})\b"
    )
    for m in count_re.finditer(text):
        if _overlaps(*m.span()):
            continue
        noun = normalize_word(m.group("noun"))
        if noun in STOPWORDS:
            continue
        val = _parse_number_str(m.group("num"))
        comp = _detect_comparator(text[: m.start()])
        quantities.append(
            Quantity(
                value=val,
                unit_type=f"count:{noun}",
                unit=noun,
                raw=m.group(0).strip(),
                comparator=comp,
            )
        )
        used_spans.append(m.span())

    return quantities


def has_negation(text: str) -> bool:
    """Detect whether a clause carries explicit negation polarity."""
    expanded = expand_contractions(text).lower()
    if any(phrase in expanded for phrase in NEGATION_PHRASES):
        return True
    tokens = tokenize_raw(expanded)
    return any(t in NEGATION_WORDS for t in tokens)


def extract_restriction_markers(text: str) -> set[str]:
    tokens = set(tokenize_raw(text))
    return {t for t in tokens if t in RESTRICTION_MARKERS}


def extract_absolute_markers(text: str) -> set[str]:
    tokens = set(tokenize_raw(text))
    found = {t for t in tokens if t in ABSOLUTE_OR_GUARANTEE_MARKERS}
    low = expand_contractions(text).lower()
    if "zero risk" in low or "no risk" in low:
        found.add("zero_risk")
    if "100%" in low or "100 percent" in low:
        found.add("100%")
    return found
