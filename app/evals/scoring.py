"""Comparing an extraction against its label.

Field equality is not string equality. "Rs. 50,00,000" and 5000000.0 are the
same answer; "Shri Ramesh Kulkarni" and "Ramesh Kulkarni" name the same
person; 1200.0 and 1200 are the same area. Scoring that treated these as
mismatches would report a false failure rate and send us optimising the wrong
thing.

Equally, it must not be generous in the direction that hides real errors — so
numeric tolerance is tight, and a value extracted where the label says the
document was silent is counted as a fabrication, not a miss.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

# Honorifics and suffixes that carry no identity.
_NAME_NOISE = re.compile(
    r"\b(shri|smt|sri|mr|mrs|ms|dr|late|s/o|d/o|w/o|aged|about|years)\b\.?",
    re.I,
)
_PUNCTUATION = re.compile(r"[^\w\s]")
_WHITESPACE = re.compile(r"\s+")

# Absolute, not relative. Tolerance exists only to absorb representation
# differences — 1200 vs 1200.0, "50,00,000" vs 5000000 — so it must not scale
# with the amount. A relative band is generous exactly where it matters least:
# 1e-6 of a five-crore consideration still waves through a fifty-rupee error,
# and 0.5% waves through two and a half lakh.
NUMERIC_EPSILON = 0.01


class Outcome(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    # Document stated it, extraction left it null.
    MISSED = "missed"
    # Document did not state it, extraction invented a value.
    FABRICATED = "fabricated"
    # Both agree it is absent. Correct, but not evidence of capability.
    CORRECT_ABSTENTION = "correct_abstention"


def normalise_name(value: Any) -> str:
    text = _NAME_NOISE.sub(" ", str(value or "").lower())
    text = _PUNCTUATION.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def normalise_text(value: Any) -> str:
    text = _PUNCTUATION.sub(" ", str(value or "").lower())
    return _WHITESPACE.sub(" ", text).strip()


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        cleaned = re.sub(r"[^\d.\-]", "", value)
        try:
            return float(cleaned) if cleaned not in ("", "-", ".") else None
        except ValueError:
            return None
    return None


def _as_date(value: Any) -> dt.date | None:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    return None


def _is_blank(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {}


def values_match(expected: Any, actual: Any, *, field_name: str = "") -> bool:
    """Type-aware equality for one field."""
    if _is_blank(expected) and _is_blank(actual):
        return True
    if _is_blank(expected) or _is_blank(actual):
        return False

    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) is bool(actual)

    if isinstance(expected, list):
        actual_list = actual if isinstance(actual, list) else [actual]
        normaliser = normalise_name if "name" in field_name else normalise_text
        left = {normaliser(v) for v in expected if not _is_blank(v)}
        right = {normaliser(v) for v in actual_list if not _is_blank(v)}
        return left == right

    expected_date = _as_date(expected)
    if expected_date is not None and ("date" in field_name or isinstance(expected, dt.date)):
        return expected_date == _as_date(actual)

    expected_number = _as_number(expected)
    if expected_number is not None and not isinstance(expected, str):
        actual_number = _as_number(actual)
        if actual_number is None:
            return False
        return abs(actual_number - expected_number) <= NUMERIC_EPSILON

    normaliser = normalise_name if "name" in field_name else normalise_text
    expected_text, actual_text = normaliser(expected), normaliser(actual)
    if not expected_text or not actual_text:
        return expected_text == actual_text
    # Substring either way: a deed may print the office as "Sub-Registrar,
    # Haveli" where the label says "Sub-Registrar, Haveli, Pune".
    return (
        expected_text == actual_text or expected_text in actual_text or actual_text in expected_text
    )


def classify_field(expected: Any, actual: Any, *, field_name: str = "") -> Outcome:
    expected_blank, actual_blank = _is_blank(expected), _is_blank(actual)
    if expected_blank and actual_blank:
        return Outcome.CORRECT_ABSTENTION
    if expected_blank:
        return Outcome.FABRICATED
    if actual_blank:
        return Outcome.MISSED
    matched = values_match(expected, actual, field_name=field_name)
    return Outcome.CORRECT if matched else Outcome.WRONG


@dataclass(slots=True)
class FieldScore:
    name: str
    outcome: Outcome
    expected: Any = None
    actual: Any = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"field": self.name, "outcome": str(self.outcome)}
        if self.outcome in {Outcome.WRONG, Outcome.MISSED, Outcome.FABRICATED}:
            payload |= {"expected": self.expected, "actual": self.actual}
        return payload


@dataclass(slots=True)
class DocumentScore:
    document_id: str
    document_kind: str
    rendering: str
    fields: list[FieldScore] = field(default_factory=list)
    expected_red_flag: str | None = None
    red_flags_found: list[str] = field(default_factory=list)
    # Critical/high flags raised on a document with no planted defect.
    spurious_critical_flags: list[str] = field(default_factory=list)
    confidence: float = 0.0
    requires_review: bool = True
    cost_usd: float = 0.0
    latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None

    def count(self, outcome: Outcome) -> int:
        return sum(1 for f in self.fields if f.outcome is outcome)

    @property
    def scored_fields(self) -> int:
        """Fields the document actually stated — the denominator for accuracy."""
        return sum(1 for f in self.fields if f.outcome is not Outcome.CORRECT_ABSTENTION)

    @property
    def accuracy(self) -> float:
        total = self.scored_fields
        return self.count(Outcome.CORRECT) / total if total else 0.0

    @property
    def red_flag_detected(self) -> bool:
        return self.expected_red_flag is not None and self.expected_red_flag in self.red_flags_found

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_kind": self.document_kind,
            "rendering": self.rendering,
            "accuracy": round(self.accuracy, 4),
            "scored_fields": self.scored_fields,
            "correct": self.count(Outcome.CORRECT),
            "wrong": self.count(Outcome.WRONG),
            "missed": self.count(Outcome.MISSED),
            "fabricated": self.count(Outcome.FABRICATED),
            "expected_red_flag": self.expected_red_flag,
            "red_flag_detected": self.red_flag_detected,
            "red_flags_found": self.red_flags_found,
            "spurious_critical_flags": self.spurious_critical_flags,
            "confidence": round(self.confidence, 4),
            "requires_review": self.requires_review,
            "cost_usd": round(self.cost_usd, 6),
            "latency_ms": self.latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "error": self.error,
            "field_detail": [f.to_dict() for f in self.fields],
        }


def score_document(
    document_id: str,
    document_kind: str,
    rendering: str,
    labels: dict[str, Any],
    extracted: dict[str, Any],
) -> list[FieldScore]:
    """Compare every labelled field, plus anything extracted beyond the labels."""
    scores = [
        FieldScore(
            name=name,
            outcome=classify_field(expected, extracted.get(name), field_name=name),
            expected=expected,
            actual=extracted.get(name),
        )
        for name, expected in labels.items()
    ]

    # A value produced for a field the generator never populated is a
    # fabrication, and would otherwise go unmeasured.
    for name, value in extracted.items():
        if name not in labels and not _is_blank(value):
            scores.append(
                FieldScore(name=name, outcome=Outcome.FABRICATED, expected=None, actual=value)
            )
    return scores
