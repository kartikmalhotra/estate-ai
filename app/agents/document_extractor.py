"""Turning OCR text into validated, evidenced, flagged structured data.

The model proposes; the schema and the rules dispose. Its reply is validated
against the per-kind Pydantic schema, its numbers are re-checked by
``app.services.red_flags``, and anything it could not evidence drags the
confidence down until a human is asked to look. Nothing here trusts the model
with a figure that can be verified another way.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.agents.prompts import DOCUMENT_RED_FLAGS, document_extraction_prompt
from app.core.errors import LLMContentError
from app.core.logging import get_logger
from app.llm.anthropic_provider import parse_json_response
from app.llm.gateway import CallContext, LLMGateway
from app.llm.types import CompletionRequest, Message, Usage
from app.models.enums import DocumentKind, RedFlagSeverity
from app.services.document_schemas import (
    SCHEMA_VERSION,
    critical_fields_for,
    extraction_json_schema,
    schema_for,
)
from app.services.red_flags import RedFlag, evaluate_rules, merge_flags

logger = get_logger(__name__)

# Model context is finite and registered deeds run long. Extraction reads the
# head and tail of an over-long document: the parties, consideration and dates
# are in the opening recitals, the registration endorsement and signatures at
# the end. The middle is usually the schedule of property.
MAX_INPUT_CHARS = 60_000
HEAD_SHARE = 0.65

# Below this a human is asked to confirm before the data is relied on.
REVIEW_CONFIDENCE_THRESHOLD = 0.75


@dataclass(slots=True)
class ExtractionResult:
    document_kind: DocumentKind
    schema_version: str
    fields: dict[str, Any]
    evidence: dict[str, Any]
    red_flags: list[RedFlag] = field(default_factory=list)
    overall_confidence: float = 0.0
    requires_review: bool = True
    review_reason: str | None = None
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    provider: str = ""
    latency_ms: int = 0
    truncated: bool = False

    @property
    def critical_flags(self) -> list[RedFlag]:
        return [
            f
            for f in self.red_flags
            if f.severity in {RedFlagSeverity.CRITICAL, RedFlagSeverity.HIGH}
        ]


def _render_pages(pages: list[dict[str, Any]]) -> tuple[str, bool]:
    """Lay out OCR text with page markers so evidence can cite a page."""
    blocks = [
        f"--- PAGE {page.get('page', index + 1)} ---\n{(page.get('text') or '').strip()}"
        for index, page in enumerate(pages)
    ]
    document = "\n\n".join(blocks)
    if len(document) <= MAX_INPUT_CHARS:
        return document, False

    head = int(MAX_INPUT_CHARS * HEAD_SHARE)
    tail = MAX_INPUT_CHARS - head
    return (
        document[:head]
        + "\n\n--- [MIDDLE OF DOCUMENT OMITTED FOR LENGTH] ---\n\n"
        + document[-tail:],
        True,
    )


async def classify_document(
    gateway: LLMGateway,
    pages: list[dict[str, Any]],
    *,
    call_context: CallContext,
) -> tuple[DocumentKind, float]:
    """Identify the kind of document from its opening pages.

    Only called when the uploader did not declare a kind. The first two pages
    carry the title and recitals, which is all this needs.
    """
    sample, _ = _render_pages(pages[:2])
    kinds = ", ".join(k.value for k in DocumentKind if k is not DocumentKind.UNKNOWN)

    completion = await gateway.complete(
        CompletionRequest(
            messages=[Message.user(sample[:8000])],
            system=(
                "Identify this Indian property document. Reply with a single JSON "
                f'object: {{"kind": one of [{kinds}, unknown], "confidence": 0..1}}. '
                "Use 'unknown' if it is not clearly one of these."
            ),
            json_mode=True,
            temperature=0.0,
            max_tokens=120,
        ),
        context=call_context,
    )
    try:
        payload = parse_json_response(completion.content)
        kind = DocumentKind(str(payload.get("kind", "unknown")))
        raw_confidence = payload.get("confidence")
        confidence = float(raw_confidence) if raw_confidence is not None else 0.5
    except (LLMContentError, ValueError, TypeError):
        logger.warning("document.classification_unparseable", reply=completion.content[:200])
        return DocumentKind.UNKNOWN, 0.0
    return kind, max(0.0, min(confidence, 1.0))


def _field_confidences(evidence: dict[str, Any], filled: set[str]) -> dict[str, float]:
    """Per-field confidence, defaulting to low when unevidenced.

    A value the model could not point at in the text is exactly the kind of
    value that turns out to be invented, so absent evidence is penalised
    rather than ignored.
    """
    scores: dict[str, float] = {}
    for name in filled:
        entry = evidence.get(name) or {}
        # A quoted field we could not score is treated as weak-but-supported;
        # an unquoted one as barely supported at all.
        fallback = 0.4 if entry.get("quote") else 0.25
        raw = entry.get("confidence")
        if isinstance(raw, bool) or not isinstance(raw, int | float | str):
            score = fallback
        else:
            try:
                score = float(raw)
            except ValueError:
                score = fallback
        scores[name] = max(0.0, min(score, 1.0))
    return scores


def _assess(
    kind: DocumentKind,
    fields: dict[str, Any],
    evidence: dict[str, Any],
    flags: list[RedFlag],
    *,
    truncated: bool,
) -> tuple[float, bool, str | None]:
    """Score the extraction and decide whether a human must confirm it."""
    filled = {k for k, v in fields.items() if v not in (None, [], {}, "")}
    scores = _field_confidences(evidence, filled)
    confidence = round(sum(scores.values()) / len(scores), 4) if scores else 0.0

    reasons: list[str] = []
    critical = critical_fields_for(kind)
    missing = [name for name in critical if name not in filled]
    if missing:
        reasons.append("missing required fields: " + ", ".join(missing))
    weak = sorted(n for n in critical if scores.get(n, 1.0) < 0.6)
    if weak:
        reasons.append("low confidence on: " + ", ".join(weak))
    if confidence < REVIEW_CONFIDENCE_THRESHOLD:
        reasons.append(f"overall confidence {confidence:.2f}")
    if any(f.severity is RedFlagSeverity.CRITICAL for f in flags):
        reasons.append("critical red flag raised")
    if truncated:
        reasons.append("document was too long to read in full")
    if kind is DocumentKind.UNKNOWN:
        reasons.append("document kind could not be determined")

    return confidence, bool(reasons), "; ".join(reasons) or None


def _parse_model_flags(payload: dict[str, Any]) -> list[RedFlag]:
    """Normalise the model's flags, discarding anything malformed."""
    flags: list[RedFlag] = []
    for item in payload.get("red_flags") or []:
        if not isinstance(item, dict):
            continue
        code = str(item.get("code") or "").strip().lower().replace(" ", "_")
        message = str(item.get("message") or "").strip()
        if not code or not message:
            continue
        try:
            severity = RedFlagSeverity(str(item.get("severity", "medium")).lower())
        except ValueError:
            severity = RedFlagSeverity.MEDIUM
        page = item.get("page")
        flags.append(
            RedFlag(
                code=code,
                severity=severity,
                message=message[:500],
                page=page if isinstance(page, int) else None,
                quote=(str(item["quote"])[:400] if item.get("quote") else None),
                source="model",
            )
        )
    return flags


async def extract_document(
    gateway: LLMGateway,
    *,
    kind: DocumentKind,
    pages: list[dict[str, Any]],
    call_context: CallContext,
    model: str | None = None,
) -> ExtractionResult:
    """Extract fields and red flags from one document's OCR text."""
    document_text, truncated = _render_pages(pages)
    if not document_text.strip():
        raise LLMContentError(
            "The document contains no readable text to extract from.",
            code="document_empty",
        )

    schema = extraction_json_schema(kind)
    usage = Usage()
    latency = 0

    # --- Pass 1: fields with evidence -------------------------------------
    extraction = await gateway.complete(
        CompletionRequest(
            messages=[
                Message.user(
                    f"Schema to fill:\n{json.dumps(schema, ensure_ascii=False)}\n\n"
                    f"Document text:\n{document_text}"
                )
            ],
            system=document_extraction_prompt(kind.value),
            json_mode=True,
            # Extraction is a reading task, not a writing one.
            temperature=0.0,
            max_tokens=4096,
        ),
        context=call_context,
        model=model,
    )
    usage = usage + extraction.usage
    latency += extraction.latency_ms

    payload = parse_json_response(extraction.content)
    raw_fields = payload.get("fields")
    if not isinstance(raw_fields, dict):
        # Models sometimes return the fields at the top level.
        raw_fields = {k: v for k, v in payload.items() if k not in {"evidence", "red_flags"}}
    raw_evidence = payload.get("evidence")
    evidence = raw_evidence if isinstance(raw_evidence, dict) else {}

    model_class = schema_for(kind)
    try:
        validated = model_class.model_validate(raw_fields)
    except ValidationError as exc:
        # Drop only the fields that failed rather than losing the extraction.
        bad = {str(err["loc"][0]) for err in exc.errors() if err["loc"]}
        logger.warning("document.fields_partially_invalid", dropped=sorted(bad))
        validated = model_class.model_validate(
            {k: v for k, v in raw_fields.items() if k not in bad}
        )
    fields = validated.model_dump(mode="json")

    # --- Pass 2: red flags, from the same text ----------------------------
    model_flags: list[RedFlag] = []
    try:
        review = await gateway.complete(
            CompletionRequest(
                messages=[
                    Message.user(
                        f"Extracted fields:\n{json.dumps(fields, ensure_ascii=False)}\n\n"
                        f"Document text:\n{document_text}"
                    )
                ],
                system=DOCUMENT_RED_FLAGS,
                json_mode=True,
                temperature=0.0,
                max_tokens=2048,
            ),
            context=call_context,
            model=model,
        )
        usage = usage + review.usage
        latency += review.latency_ms
        model_flags = _parse_model_flags(parse_json_response(review.content))
    except LLMContentError:
        # Losing the model's flags is survivable; the rules still run, and the
        # extraction itself is the primary output.
        logger.warning("document.red_flag_pass_unparseable")

    rule_flags = evaluate_rules(kind, fields, evidence)
    flags = merge_flags(rule_flags, model_flags)

    confidence, requires_review, reason = _assess(
        kind, fields, evidence, flags, truncated=truncated
    )

    return ExtractionResult(
        document_kind=kind,
        schema_version=SCHEMA_VERSION,
        fields=fields,
        evidence=evidence,
        red_flags=flags,
        overall_confidence=confidence,
        requires_review=requires_review,
        review_reason=reason,
        usage=usage,
        model=extraction.model,
        provider=extraction.provider,
        latency_ms=latency,
        truncated=truncated,
    )
