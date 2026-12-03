"""Summarise manually categorised error causes from a test-errors CSV.

The expected input is the file produced by ``evaluate_final.py`` after the
``error_cause`` column has been filled in, for example:

    outputs/logs/test_errors.csv

Blank causes are counted as ``uncategorized`` so the report shows how much
manual review is still outstanding.  The Markdown table is printed and saved to
``outputs/logs/error_causes_summary.md``.

Usage:
    python src/summarize_errors.py
    python src/summarize_errors.py \
        --errors outputs/logs/test_errors.csv \
        --output outputs/logs/error_causes_summary.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

import eval_utils as eu
from waste_config import PROJECT_ROOT

DEFAULT_ERRORS_PATH = PROJECT_ROOT / "outputs" / "logs" / "test_errors.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "logs" / "error_causes_summary.md"


def build_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if "error_cause" not in frame.columns:
        raise ValueError(
            "Errors CSV has no 'error_cause' column; run evaluate_final.py "
            "first and fill in the blank categories."
        )

    causes = frame["error_cause"].map(eu.normalise_error_cause)
    counts = causes.value_counts(dropna=False)
    total = int(counts.sum())

    summary = counts.rename_axis("error_cause").reset_index(name="count")
    summary["percentage"] = summary["count"].map(
        lambda count: 100.0 * float(count) / max(1, total)
    )
    return summary


def markdown_table(summary: pd.DataFrame, total: int) -> str:
    lines = [
        "| Error cause | Count | Percentage |",
        "|---|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['error_cause']} | {int(row['count'])} | "
            f"{float(row['percentage']):.1f}% |"
        )
    total_percentage = 100.0 if total else 0.0
    lines.append(
        f"| **Total** | **{total}** | **{total_percentage:.1f}%** |"
    )
    return "\n".join(lines)


def write_report(
    summary: pd.DataFrame,
    total: int,
    errors_path: Path,
    output_path: Path,
) -> None:
    lines = [
        "# Error-cause summary",
        "",
        f"- Source: `{eu.relative_path(errors_path)}`",
        f"- Error rows: `{total}`",
        "- Blank `error_cause` values are counted as `uncategorized`.",
        "",
        markdown_table(summary, total),
        "",
        "## Notes",
        "",
        "- Categories are free text from `evaluate_final.py`; keep spellings "
        "consistent when reviewing rows.",
        "- Use `uncategorized` to track errors that still need a root-cause "
        "label.",
        "",
    ]
    output_path = eu.ensure_parent(output_path)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count error-cause categories and write a Markdown summary."
    )
    parser.add_argument(
        "--errors",
        default=str(DEFAULT_ERRORS_PATH),
        help="Categorised errors CSV (default: outputs/logs/test_errors.csv)",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Markdown summary output path",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    errors_path = eu.resolve_path(args.errors)
    output_path = eu.resolve_path(args.output)

    if not errors_path.exists():
        print(f"Errors CSV not found: {errors_path}")
        print(
            "Run src/evaluate_final.py first, then fill in the error_cause "
            "column."
        )
        return 1

    try:
        frame = pd.read_csv(errors_path)
        summary = build_summary(frame)
    except (ValueError, pd.errors.ParserError) as exc:
        print(exc)
        return 1

    total = int(summary["count"].sum())
    print("## Error-cause summary")
    print(f"Source: {eu.relative_path(errors_path)}")
    print(f"Total error rows: {total}")
    print()
    print(markdown_table(summary, total))

    write_report(summary, total, errors_path, output_path)
    print(f"\nSummary written: {eu.relative_path(output_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
