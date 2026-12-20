"""Rule-based checks over extracted document fields.

The model is asked to flag concerns too, but anything that is arithmetic, a
date comparison or a format check is done here instead. Those checks have a
right answer, and a rule that compares two numbers will not occasionally
decide they match — which matters when the output is "the amount in words
disagrees with the figure on a sale deed".

Model-generated flags are merged in afterwards; see
``app.agents.document_extractor``.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any

from app.models.enums import DocumentKind, RedFlagSeverity

# --- Indian numbering in words --------------------------------------------

_WORD_VALUES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_MULTIPLIERS: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "cr": 10_000_000,
}
_IGNORED_WORDS = frozenset(
    {"rupees", "rupee", "inr", "rs", "only", "and", "paise", "paisa", "of", "the"}
)


def words_to_number(text: str | None) -> float | None:
    """Parse an Indian amount written in words.

    Handles the lakh/crore grouping that Western parsers get wrong:
    "One Crore Twenty Five Lakh" is 1.25e7, not 1e7 + 25.
    """
    if not text:
        return None

    words = [w for w in re.findall(r"[a-z]+", text.lower()) if w not in _IGNORED_WORDS]
    if not words:
        return None

    total = 0
    current = 0
    seen_value = False

    for word in words:
        if word in _WORD_VALUES:
            current += _WORD_VALUES[word]
            seen_value = True
        elif word == "hundred":
            current = (current or 1) * 100
            seen_value = True
        elif word in _MULTIPLIERS:
            total += (current or 1) * _MULTIPLIERS[word]
            current = 0
            seen_value = True
        else:
            # An unrecognised word means this is prose, not an amount.
            return None

    if not seen_value:
        return None
    return float(total + current)


# --- RERA registration numbers --------------------------------------------

# State authorities use different formats; these cover the large markets.
# A number matching none of them is suspicious but not conclusive, because
# smaller states use their own schemes.
_RERA_PATTERNS = (
    re.compile(r"^P\d{11}$", re.I),  # MahaRERA project
    re.compile(r"^A\d{11}$", re.I),  # MahaRERA agent
    re.compile(r"^UPRERA(?:PRJ|AGT)\d{4,8}$", re.I),  # Uttar Pradesh
    re.compile(r"^PRM/KA/RERA/[\w/\-]+$", re.I),  # Karnataka
    re.compile(r"^(?:HRERA|RC/REP)[\w/\-]+$", re.I),  # Haryana
    re.compile(r"^TS/\d+/\d+/\d+$", re.I),  # Telangana
    re.compile(r"^RAJ/P/\d{4}/\d+$", re.I),  # Rajasthan
    re.compile(r"^[A-Z]{2,6}/?\d{6,14}$", re.I),  # Generic fallback
)


def looks_like_rera_number(value: str | None) -> bool:
    if not value:
        return False
    candidate = value.strip().replace(" ", "")
    return any(pattern.match(candidate) for pattern in _RERA_PATTERNS)


# --- Flags ----------------------------------------------------------------


@dataclass(slots=True)
class RedFlag:
    code: str
    severity: RedFlagSeverity
    message: str
    page: int | None = None
    quote: str | None = None
    source: str = "rule"
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": str(self.severity),
            "message": self.message,
            "page": self.page,
            "quote": self.quote,
            "source": self.source,
            **({"detail": self.detail} if self.detail else {}),
        }


def _page_of(evidence: dict[str, Any], field_name: str) -> int | None:
    entry = (evidence or {}).get(field_name) or {}
    page = entry.get("page")
    return page if isinstance(page, int) else None


def _as_date(value: Any) -> dt.date | None:
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError:
            return None
    return None


def _as_number(value: Any) -> float | None:
    if isinstance(value, int | float):
        return float(value)
    return None


def _check_amount_in_words(fields: dict, evidence: dict) -> list[RedFlag]:
    """The classic deed discrepancy: figures and words disagree."""
    figure = _as_number(fields.get("consideration_amount"))
    words = words_to_number(fields.get("consideration_in_words"))
    if figure is None or words is None:
        return []

    # A rounding difference of a rupee or two is OCR noise, not a discrepancy.
    if abs(figure - words) <= max(2.0, figure * 0.001):
        return []

    return [
        RedFlag(
            code="consideration_words_figures_mismatch",
            severity=RedFlagSeverity.CRITICAL,
            message=(
                f"The consideration in figures (₹{figure:,.0f}) does not match the "
                f"amount written in words (₹{words:,.0f})."
            ),
            page=_page_of(evidence, "consideration_amount"),
            quote=fields.get("consideration_in_words"),
            detail={"figure": figure, "words": words},
        )
    ]


def _check_registration(kind: DocumentKind, fields: dict, evidence: dict) -> list[RedFlag]:
    flags: list[RedFlag] = []
    if kind is DocumentKind.SALE_DEED:
        if not fields.get("registration_number"):
            flags.append(
                RedFlag(
                    code="missing_registration_number",
                    severity=RedFlagSeverity.CRITICAL,
                    message=(
                        "No registration number was found. An unregistered sale deed "
                        "does not transfer title under the Registration Act."
                    ),
                )
            )
        if not fields.get("sub_registrar_office"):
            flags.append(
                RedFlag(
                    code="missing_sub_registrar",
                    severity=RedFlagSeverity.MEDIUM,
                    message="The sub-registrar office is not identified on the document.",
                )
            )
    if kind is DocumentKind.LEASE_AGREEMENT:
        tenure = fields.get("tenure_months")
        registered = fields.get("is_registered")
        # Leases of a year or more must be registered to be enforceable.
        if isinstance(tenure, int) and tenure >= 12 and registered is False:
            flags.append(
                RedFlag(
                    code="long_lease_unregistered",
                    severity=RedFlagSeverity.HIGH,
                    message=(
                        f"A {tenure}-month lease is stated as unregistered. Leases of "
                        "12 months or more generally require registration."
                    ),
                    page=_page_of(evidence, "is_registered"),
                )
            )
    return flags


def _check_dates(kind: DocumentKind, fields: dict, evidence: dict) -> list[RedFlag]:
    flags: list[RedFlag] = []
    today = dt.date.today()

    execution = _as_date(fields.get("execution_date"))
    registration = _as_date(fields.get("registration_date"))
    if execution and registration and registration < execution:
        flags.append(
            RedFlag(
                code="registration_before_execution",
                severity=RedFlagSeverity.HIGH,
                message=(
                    f"The deed is recorded as registered on {registration} but executed "
                    f"on {execution}; registration cannot precede execution."
                ),
                page=_page_of(evidence, "registration_date"),
                detail={"execution": str(execution), "registration": str(registration)},
            )
        )

    for name in ("execution_date", "registration_date", "agreement_date"):
        value = _as_date(fields.get(name))
        if value and value > today:
            flags.append(
                RedFlag(
                    code="future_dated_document",
                    severity=RedFlagSeverity.MEDIUM,
                    message=f"{name.replace('_', ' ').capitalize()} is in the future ({value}).",
                    page=_page_of(evidence, name),
                )
            )

    start = _as_date(fields.get("lease_start_date"))
    end = _as_date(fields.get("lease_end_date"))
    if start and end:
        if end <= start:
            flags.append(
                RedFlag(
                    code="lease_ends_before_it_starts",
                    severity=RedFlagSeverity.HIGH,
                    message=f"The lease is stated to run from {start} to {end}.",
                    page=_page_of(evidence, "lease_end_date"),
                )
            )
        else:
            stated = fields.get("tenure_months")
            actual = round((end - start).days / 30.44)
            if isinstance(stated, int) and stated > 0 and abs(stated - actual) > 1:
                flags.append(
                    RedFlag(
                        code="tenure_inconsistent_with_dates",
                        severity=RedFlagSeverity.MEDIUM,
                        message=(
                            f"The stated term of {stated} months does not match the "
                            f"period from {start} to {end} (about {actual} months)."
                        ),
                        detail={"stated_months": stated, "implied_months": actual},
                    )
                )

    if kind is DocumentKind.RERA_CERTIFICATE:
        validity = _as_date(fields.get("validity_end_date"))
        if validity and validity < today:
            flags.append(
                RedFlag(
                    code="rera_registration_expired",
                    severity=RedFlagSeverity.HIGH,
                    message=f"The RERA registration expired on {validity}.",
                    page=_page_of(evidence, "validity_end_date"),
                )
            )
    return flags


def _check_areas(fields: dict, evidence: dict) -> list[RedFlag]:
    """Carpet area cannot exceed built-up area, which cannot exceed the plot."""
    carpet = _as_number(fields.get("carpet_area_sqft"))
    built_up = _as_number(fields.get("built_up_area_sqft"))
    plot = _as_number(fields.get("plot_area_sqft"))
    flags: list[RedFlag] = []

    if carpet and built_up and carpet > built_up * 1.02:
        flags.append(
            RedFlag(
                code="carpet_exceeds_built_up",
                severity=RedFlagSeverity.MEDIUM,
                message=(
                    f"Carpet area ({carpet:,.0f} sq ft) is larger than the built-up "
                    f"area ({built_up:,.0f} sq ft)."
                ),
                page=_page_of(evidence, "carpet_area_sqft"),
                detail={"carpet": carpet, "built_up": built_up},
            )
        )
    if built_up and plot and built_up > plot * 1.02 and plot > 0:
        # Legitimate for a multi-storey building, so only informational.
        flags.append(
            RedFlag(
                code="built_up_exceeds_plot",
                severity=RedFlagSeverity.INFO,
                message=(
                    f"Built-up area ({built_up:,.0f} sq ft) exceeds the plot area "
                    f"({plot:,.0f} sq ft), which is expected only for multi-storey "
                    "construction."
                ),
                page=_page_of(evidence, "built_up_area_sqft"),
            )
        )
    return flags


def _check_encumbrances(fields: dict, evidence: dict) -> list[RedFlag]:
    if fields.get("encumbrances_mentioned") is True:
        return [
            RedFlag(
                code="encumbrance_disclosed",
                severity=RedFlagSeverity.HIGH,
                message=(
                    "The document references an encumbrance, mortgage or charge. "
                    "Confirm it has been discharged before completion."
                ),
                page=_page_of(evidence, "encumbrance_details"),
                quote=fields.get("encumbrance_details"),
            )
        ]
    return []


def _check_parties(kind: DocumentKind, fields: dict) -> list[RedFlag]:
    flags: list[RedFlag] = []
    pairs = {
        DocumentKind.SALE_DEED: ("seller_names", "buyer_names"),
        DocumentKind.LEASE_AGREEMENT: ("lessor_names", "lessee_names"),
    }.get(kind)
    if not pairs:
        return flags

    for name in pairs:
        if not fields.get(name):
            flags.append(
                RedFlag(
                    code=f"missing_{name}",
                    severity=RedFlagSeverity.HIGH,
                    message=f"No {name.replace('_', ' ')} were identified in the document.",
                )
            )

    left = {n.strip().lower() for n in (fields.get(pairs[0]) or [])}
    right = {n.strip().lower() for n in (fields.get(pairs[1]) or [])}
    overlap = left & right
    if overlap:
        flags.append(
            RedFlag(
                code="party_on_both_sides",
                severity=RedFlagSeverity.CRITICAL,
                message=(
                    f"The same party appears on both sides of the transaction: "
                    f"{', '.join(sorted(overlap))}."
                ),
                detail={"names": sorted(overlap)},
            )
        )
    return flags


def _check_rera(kind: DocumentKind, fields: dict, evidence: dict) -> list[RedFlag]:
    if kind is not DocumentKind.RERA_CERTIFICATE:
        return []
    number = fields.get("rera_registration_number")
    if not number:
        return [
            RedFlag(
                code="missing_rera_number",
                severity=RedFlagSeverity.CRITICAL,
                message="No RERA registration number was found on the certificate.",
            )
        ]
    if not looks_like_rera_number(number):
        return [
            RedFlag(
                code="rera_number_malformed",
                severity=RedFlagSeverity.MEDIUM,
                message=(
                    f"'{number}' does not match any known state RERA format. It may be "
                    "an OCR error, or the certificate may not be genuine."
                ),
                page=_page_of(evidence, "rera_registration_number"),
                quote=str(number),
            )
        ]
    return []


def evaluate_rules(
    kind: DocumentKind,
    fields: dict[str, Any],
    evidence: dict[str, Any] | None = None,
) -> list[RedFlag]:
    """Run every deterministic check for this document kind."""
    evidence = evidence or {}
    flags: list[RedFlag] = []
    flags += _check_amount_in_words(fields, evidence)
    flags += _check_registration(kind, fields, evidence)
    flags += _check_dates(kind, fields, evidence)
    flags += _check_areas(fields, evidence)
    flags += _check_encumbrances(fields, evidence)
    flags += _check_parties(kind, fields)
    flags += _check_rera(kind, fields, evidence)
    return flags


SEVERITY_ORDER = {
    RedFlagSeverity.CRITICAL: 0,
    RedFlagSeverity.HIGH: 1,
    RedFlagSeverity.MEDIUM: 2,
    RedFlagSeverity.LOW: 3,
    RedFlagSeverity.INFO: 4,
}


def merge_flags(rule_flags: list[RedFlag], model_flags: list[RedFlag]) -> list[RedFlag]:
    """Combine both sources, most severe first.

    Where both produced the same code the rule wins, because its finding is
    derived rather than inferred.
    """
    by_code: dict[str, RedFlag] = {}
    for flag in [*model_flags, *rule_flags]:
        by_code[flag.code] = flag
    return sorted(
        by_code.values(),
        key=lambda f: (SEVERITY_ORDER.get(f.severity, 9), f.code),
    )
