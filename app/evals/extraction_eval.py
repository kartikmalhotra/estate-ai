"""Measure document extraction against the labelled corpus.

Reports four things, because each can regress independently:

* **Field accuracy** — of the fields a document actually states, how many were
  extracted correctly.
* **Fabrication rate** — how often a value was produced for something the
  document never said. This is weighted separately from a miss, because a
  missing field is a nuisance and an invented field is a liability.
* **Red-flag recall** — of the documents carrying a planted defect, how many
  were caught, and how many clean documents were wrongly alarmed.
* **Cost and latency** — per document, so a quality gain can be weighed
  against what it costs to serve.

Run against whichever provider is configured, so the same harness compares a
hosted model with a self-hosted one.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.agents.document_extractor import extract_document
from app.core.config import settings
from app.core.logging import get_logger
from app.evals.scoring import DocumentScore, Outcome, score_document
from app.llm.gateway import CallContext, LLMGateway, build_gateway
from app.llm.pricing import estimate_cost_usd
from app.models.enums import DocumentKind, LLMPurpose, RedFlagSeverity
from app.services.ocr import extract_text

logger = get_logger(__name__)

CORPUS_DIR = Path(__file__).resolve().parent / "corpus"
REPORTS_DIR = Path(__file__).resolve().parents[2] / "eval-reports"


@dataclass(slots=True)
class Thresholds:
    """What CI treats as a pass.

    Set from measured baselines rather than aspiration: a gate nobody can meet
    gets disabled, and a gate that never fails tells you nothing.
    """

    min_field_accuracy: float = 0.80
    max_fabrication_rate: float = 0.05
    min_red_flag_recall: float = 0.70
    max_false_alarm_rate: float = 0.20
    max_p95_latency_ms: int = 120_000
    max_mean_cost_usd: float = 0.50

    @classmethod
    def from_file(cls, path: Path, provider: str | None = None) -> Thresholds:
        """Load gates, letting a provider override individual values.

        Quality gates are the same whichever model serves them — a wrong
        consideration amount is wrong either way. Latency and cost are not:
        a self-hosted 7B model on a laptop is minutes per document where a
        hosted model is seconds, and holding both to one number would either
        wave through a slow hosted deployment or permanently fail the
        self-hosted one.
        """
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        known = set(cls.__slots__)

        values = {k: v for k, v in data.get("default", data).items() if k in known}
        if provider:
            overrides = (data.get("providers") or {}).get(provider) or {}
            values |= {k: v for k, v in overrides.items() if k in known}
        return cls(**values)


@dataclass(slots=True)
class EvalReport:
    provider: str
    model: str
    started_at: str
    documents: list[DocumentScore] = field(default_factory=list)
    duration_seconds: float = 0.0

    # --- Aggregates -------------------------------------------------------

    @property
    def completed(self) -> list[DocumentScore]:
        return [d for d in self.documents if d.error is None]

    @property
    def field_accuracy(self) -> float:
        correct = sum(d.count(Outcome.CORRECT) for d in self.completed)
        scored = sum(d.scored_fields for d in self.completed)
        return correct / scored if scored else 0.0

    @property
    def fabrication_rate(self) -> float:
        """Fabrications as a share of every field decision, abstentions included.

        The denominator includes correct abstentions on purpose: the question
        is "how often does it invent something", and every field it left
        correctly empty is an opportunity it declined to take.
        """
        fabricated = sum(d.count(Outcome.FABRICATED) for d in self.completed)
        total = sum(len(d.fields) for d in self.completed)
        return fabricated / total if total else 0.0

    @property
    def miss_rate(self) -> float:
        missed = sum(d.count(Outcome.MISSED) for d in self.completed)
        scored = sum(d.scored_fields for d in self.completed)
        return missed / scored if scored else 0.0

    @property
    def defective_documents(self) -> list[DocumentScore]:
        return [d for d in self.completed if d.expected_red_flag]

    @property
    def clean_documents(self) -> list[DocumentScore]:
        return [d for d in self.completed if not d.expected_red_flag]

    @property
    def red_flag_recall(self) -> float:
        defective = self.defective_documents
        if not defective:
            return 1.0
        return sum(1 for d in defective if d.red_flag_detected) / len(defective)

    @property
    def false_alarm_rate(self) -> float:
        """Clean documents that nonetheless raised a critical or high flag."""
        clean = self.clean_documents
        if not clean:
            return 0.0
        return sum(1 for d in clean if d.spurious_critical_flags) / len(clean)

    @property
    def review_rate(self) -> float:
        if not self.completed:
            return 0.0
        return sum(1 for d in self.completed if d.requires_review) / len(self.completed)

    def _latencies(self) -> list[int]:
        return sorted(d.latency_ms for d in self.completed)

    @property
    def p50_latency_ms(self) -> int:
        values = self._latencies()
        return int(statistics.median(values)) if values else 0

    @property
    def p95_latency_ms(self) -> int:
        values = self._latencies()
        if not values:
            return 0
        index = max(0, min(len(values) - 1, round(0.95 * (len(values) - 1))))
        return values[index]

    @property
    def mean_cost_usd(self) -> float:
        costs = [d.cost_usd for d in self.completed]
        return sum(costs) / len(costs) if costs else 0.0

    @property
    def total_cost_usd(self) -> float:
        return sum(d.cost_usd for d in self.completed)

    def accuracy_by(self, attribute: str) -> dict[str, dict[str, Any]]:
        buckets: dict[str, list[DocumentScore]] = {}
        for doc in self.completed:
            buckets.setdefault(getattr(doc, attribute), []).append(doc)
        summary: dict[str, dict[str, Any]] = {}
        for key, docs in sorted(buckets.items()):
            correct = sum(d.count(Outcome.CORRECT) for d in docs)
            scored = sum(d.scored_fields for d in docs)
            summary[key] = {
                "documents": len(docs),
                "field_accuracy": round(correct / scored, 4) if scored else 0.0,
                "mean_latency_ms": int(sum(d.latency_ms for d in docs) / len(docs)),
            }
        return summary

    def worst_fields(self, limit: int = 10) -> list[dict[str, Any]]:
        """The fields that fail most often — where to spend prompt effort next."""
        tally: dict[str, dict[str, int]] = {}
        for doc in self.completed:
            for score in doc.fields:
                entry = tally.setdefault(
                    score.name, {"correct": 0, "wrong": 0, "missed": 0, "fabricated": 0}
                )
                if str(score.outcome) in entry:
                    entry[str(score.outcome)] += 1
        rows: list[dict[str, Any]] = []
        for name, counts in tally.items():
            attempted = counts["correct"] + counts["wrong"] + counts["missed"]
            if attempted < 3:
                continue
            rows.append(
                {
                    "field": name,
                    "accuracy": round(counts["correct"] / attempted, 4),
                    "attempted": attempted,
                    **counts,
                }
            )
        return sorted(rows, key=lambda r: float(r["accuracy"]))[:limit]

    def evaluate(self, thresholds: Thresholds) -> list[str]:
        """Return the list of gate failures; empty means pass."""
        failures: list[str] = []
        if self.field_accuracy < thresholds.min_field_accuracy:
            failures.append(
                f"field accuracy {self.field_accuracy:.1%} below "
                f"{thresholds.min_field_accuracy:.1%}"
            )
        if self.fabrication_rate > thresholds.max_fabrication_rate:
            failures.append(
                f"fabrication rate {self.fabrication_rate:.1%} above "
                f"{thresholds.max_fabrication_rate:.1%}"
            )
        if self.red_flag_recall < thresholds.min_red_flag_recall:
            failures.append(
                f"red-flag recall {self.red_flag_recall:.1%} below "
                f"{thresholds.min_red_flag_recall:.1%}"
            )
        if self.false_alarm_rate > thresholds.max_false_alarm_rate:
            failures.append(
                f"false-alarm rate {self.false_alarm_rate:.1%} above "
                f"{thresholds.max_false_alarm_rate:.1%}"
            )
        if self.p95_latency_ms > thresholds.max_p95_latency_ms:
            failures.append(
                f"p95 latency {self.p95_latency_ms}ms above {thresholds.max_p95_latency_ms}ms"
            )
        if self.mean_cost_usd > thresholds.max_mean_cost_usd:
            failures.append(
                f"mean cost ${self.mean_cost_usd:.4f} above ${thresholds.max_mean_cost_usd:.4f}"
            )
        errors = [d for d in self.documents if d.error]
        if errors:
            failures.append(f"{len(errors)} document(s) failed to process")
        return failures

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "started_at": self.started_at,
            "duration_seconds": round(self.duration_seconds, 2),
            "document_count": len(self.documents),
            "completed": len(self.completed),
            "failed": len(self.documents) - len(self.completed),
            "metrics": {
                "field_accuracy": round(self.field_accuracy, 4),
                "fabrication_rate": round(self.fabrication_rate, 4),
                "miss_rate": round(self.miss_rate, 4),
                "red_flag_recall": round(self.red_flag_recall, 4),
                "false_alarm_rate": round(self.false_alarm_rate, 4),
                "review_rate": round(self.review_rate, 4),
                "p50_latency_ms": self.p50_latency_ms,
                "p95_latency_ms": self.p95_latency_ms,
                "mean_cost_usd": round(self.mean_cost_usd, 6),
                "total_cost_usd": round(self.total_cost_usd, 4),
            },
            "by_kind": self.accuracy_by("document_kind"),
            "by_rendering": self.accuracy_by("rendering"),
            "worst_fields": self.worst_fields(),
            "documents": [d.to_dict() for d in self.documents],
        }

    def summary_lines(self) -> list[str]:
        lines = [
            f"Extraction eval — {self.provider}/{self.model}",
            f"  documents        : {len(self.completed)}/{len(self.documents)} processed",
            f"  field accuracy   : {self.field_accuracy:.1%}",
            f"  fabrication rate : {self.fabrication_rate:.2%}",
            f"  miss rate        : {self.miss_rate:.1%}",
            f"  red-flag recall  : {self.red_flag_recall:.1%} "
            f"({len(self.defective_documents)} defective docs)",
            f"  false alarms     : {self.false_alarm_rate:.1%} "
            f"({len(self.clean_documents)} clean docs)",
            f"  review rate      : {self.review_rate:.1%}",
            f"  latency p50/p95  : {self.p50_latency_ms}ms / {self.p95_latency_ms}ms",
            f"  cost mean/total  : ${self.mean_cost_usd:.4f} / ${self.total_cost_usd:.4f}",
        ]
        if self.by_rendering_lines():
            lines += self.by_rendering_lines()
        return lines

    def by_rendering_lines(self) -> list[str]:
        rows = self.accuracy_by("rendering")
        return [
            f"  {name:16s} : {row['field_accuracy']:.1%} over {row['documents']} docs"
            for name, row in rows.items()
        ]


async def _score_one(
    gateway: LLMGateway,
    entry: dict[str, Any],
    semaphore: asyncio.Semaphore,
) -> DocumentScore:
    score = DocumentScore(
        document_id=entry["id"],
        document_kind=entry["document_kind"],
        rendering=entry["rendering"],
        expected_red_flag=entry.get("expected_red_flag"),
    )
    path = CORPUS_DIR / entry["file"]

    async with semaphore:
        try:
            # OCR is CPU-bound and blocking; keep the event loop free.
            ocr = await asyncio.to_thread(extract_text, path, entry["content_type"])
            result = await extract_document(
                gateway,
                kind=DocumentKind(entry["document_kind"]),
                pages=[p.to_dict() for p in ocr.pages],
                call_context=CallContext(purpose=LLMPurpose.EVALUATION),
            )
        except Exception as exc:
            logger.warning("eval.document_failed", document=entry["id"], error=str(exc))
            score.error = f"{type(exc).__name__}: {exc}"
            return score

    score.fields = score_document(
        entry["id"], entry["document_kind"], entry["rendering"], entry["labels"], result.fields
    )
    score.red_flags_found = [f.code for f in result.red_flags]
    if not score.expected_red_flag:
        score.spurious_critical_flags = [
            f.code
            for f in result.red_flags
            if f.severity in {RedFlagSeverity.CRITICAL, RedFlagSeverity.HIGH}
        ]
    score.confidence = result.overall_confidence
    score.requires_review = result.requires_review
    score.prompt_tokens = result.usage.prompt_tokens
    score.completion_tokens = result.usage.completion_tokens
    score.cost_usd = estimate_cost_usd(result.usage, result.model, result.provider)
    score.latency_ms = result.latency_ms + ocr.duration_ms
    return score


async def run_eval(
    *,
    limit: int | None = None,
    concurrency: int = 3,
    kinds: set[str] | None = None,
    gateway: LLMGateway | None = None,
) -> EvalReport:
    manifest_path = CORPUS_DIR / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit("No corpus found. Run: python scripts/generate_eval_corpus.py --count 50")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    entries = manifest["documents"]
    if kinds:
        entries = [e for e in entries if e["document_kind"] in kinds]
    if limit:
        entries = entries[:limit]

    gateway = gateway or build_gateway()
    model = (
        settings.anthropic_extraction_model
        if settings.llm_provider == "anthropic"
        else settings.openai_compat_model
    )
    report = EvalReport(
        provider=settings.llm_provider,
        model=model,
        started_at=dt.datetime.now(dt.UTC).isoformat(),
    )

    started = asyncio.get_running_loop().time()
    semaphore = asyncio.Semaphore(concurrency)
    report.documents = list(
        await asyncio.gather(*[_score_one(gateway, e, semaphore) for e in entries])
    )
    report.duration_seconds = asyncio.get_running_loop().time() - started
    return report


def write_report(report: EvalReport, directory: Path | None = None) -> Path:
    directory = directory or REPORTS_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"extraction-{report.provider}-{stamp}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    # Stable filename so CI can always find the newest run.
    (directory / "extraction-latest.json").write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path
