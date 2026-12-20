"""Run the evaluation suites and gate on the results.

    python scripts/run_evals.py extraction --limit 10
    python scripts/run_evals.py extraction --concurrency 4 --fail-under-gate

Exits non-zero when a gate fails, so CI can use it directly.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evals.extraction_eval import (
    REPORTS_DIR,
    Thresholds,
    run_eval,
    write_report,
)
from app.llm.gateway import close_providers

THRESHOLD_FILE = Path(__file__).resolve().parents[1] / "app" / "evals" / "thresholds.json"


async def _extraction(args: argparse.Namespace) -> int:
    report = await run_eval(
        limit=args.limit,
        concurrency=args.concurrency,
        kinds=set(args.kinds) if args.kinds else None,
    )
    await close_providers()

    print()
    for line in report.summary_lines():
        print(line)

    worst = report.worst_fields(limit=8)
    if worst:
        print("\n  weakest fields:")
        for row in worst:
            print(
                f"    {row['field']:28s} {row['accuracy']:6.1%}  "
                f"(correct {row['correct']}, wrong {row['wrong']}, "
                f"missed {row['missed']}, fabricated {row['fabricated']})"
            )

    failed = [d for d in report.documents if d.error]
    if failed:
        print(f"\n  {len(failed)} document(s) errored:")
        for doc in failed[:5]:
            print(f"    {doc.document_id}: {doc.error}")

    path = write_report(report, args.output)
    print(f"\n  report: {path}")

    thresholds = Thresholds.from_file(THRESHOLD_FILE, provider=report.provider)
    failures = report.evaluate(thresholds)
    if failures:
        print("\n  GATE FAILURES:")
        for failure in failures:
            print(f"    - {failure}")
        return 1 if args.fail_under_gate else 0

    print("\n  all gates passed")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="suite", required=True)

    extraction = sub.add_parser("extraction", help="Document extraction accuracy.")
    extraction.add_argument("--limit", type=int, default=None)
    extraction.add_argument("--concurrency", type=int, default=3)
    extraction.add_argument("--kinds", nargs="*", default=None)
    extraction.add_argument("--output", type=Path, default=REPORTS_DIR)
    extraction.add_argument(
        "--fail-under-gate",
        action="store_true",
        help="Exit non-zero when a threshold is breached (use in CI).",
    )
    extraction.set_defaults(handler=_extraction)

    args = parser.parse_args()
    raise SystemExit(asyncio.run(args.handler(args)))


if __name__ == "__main__":
    main()
