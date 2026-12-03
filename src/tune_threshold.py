"""Validation-only confidence-threshold sweep for the waste classifier.

The script loads a trained Phase 2/3 checkpoint and runs inference STRICTLY on
the ``val`` rows of ``data/processed/metadata.csv``.  The ``test`` split is
never read or opened.

For every threshold in 0.30 .. 0.95 (step 0.05) it reports coverage, answered
and unsure counts, accuracy on answered photos and macro-F1 on answered photos.
A deployment threshold is recommended by maximising accuracy on answered photos
subject to ``coverage >= --min-coverage`` (default 0.80), and is written to
``configs/deployment.yaml``.

Usage:
    python src/tune_threshold.py --checkpoint models/reference.pt
    python src/tune_threshold.py --checkpoint models/reference.pt \
        --min-coverage 0.85
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import f1_score

import eval_utils as eu
from waste_config import PROJECT_ROOT, load_config

SWEEP_PATH = PROJECT_ROOT / "outputs" / "logs" / "threshold_sweep.csv"
PLOT_PATH = (
    PROJECT_ROOT / "outputs" / "figures" / "threshold_coverage_accuracy.png"
)
DEPLOYMENT_PATH = PROJECT_ROOT / "configs" / "deployment.yaml"


def threshold_grid() -> list[float]:
    """0.30, 0.35, ..., 0.95 (14 values, rounded to avoid float noise)."""
    return [round(0.30 + 0.05 * index, 2) for index in range(14)]


def compute_sweep(
    predictions: pd.DataFrame,
    thresholds: list[float],
    num_classes: int,
) -> pd.DataFrame:
    true_ids = predictions["true_id"].to_numpy(dtype=np.int64)
    pred_ids = predictions["pred_id"].to_numpy(dtype=np.int64)
    confidences = predictions["pred_confidence"].to_numpy(dtype=np.float64)
    total = len(predictions)

    rows: list[dict[str, object]] = []
    for threshold in thresholds:
        answered = confidences >= threshold
        answered_count = int(answered.sum())
        unsure_count = total - answered_count
        coverage = answered_count / max(1, total)

        if answered_count:
            accuracy = float(
                np.mean(true_ids[answered] == pred_ids[answered])
            )
            macro_f1 = float(
                f1_score(
                    true_ids[answered],
                    pred_ids[answered],
                    labels=list(range(num_classes)),
                    average="macro",
                    zero_division=0,
                )
            )
        else:
            accuracy = float("nan")
            macro_f1 = float("nan")

        rows.append(
            {
                "threshold": float(threshold),
                "coverage": float(coverage),
                "answered_count": answered_count,
                "unsure_count": int(unsure_count),
                "accuracy_on_answered": accuracy,
                "macro_f1_on_answered": macro_f1,
                "total_samples": total,
            }
        )

    return pd.DataFrame(rows)


def recommend_threshold(
    sweep: pd.DataFrame,
    min_coverage: float,
) -> tuple[pd.Series, str]:
    qualified = sweep.loc[sweep["coverage"] >= min_coverage].copy()
    note = ""

    if qualified.empty:
        qualified = sweep.sort_values(
            ["coverage", "threshold"], ascending=[False, True]
        ).head(1)
        note = (
            f"No threshold reached coverage >= {min_coverage:.2f}; "
            "falling back to the highest-coverage threshold."
        )

    # Highest accuracy first, then the widest coverage, then the lowest
    # threshold (more useful answers at the same quality).
    best = qualified.sort_values(
        ["accuracy_on_answered", "coverage", "threshold"],
        ascending=[False, False, True],
        na_position="last",
    ).iloc[0]
    return best, note


def _format_metric(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{float(value):.4f}"


def plot_sweep(
    sweep: pd.DataFrame,
    best_threshold: float,
    min_coverage: float,
    total_samples: int,
    output_path: Path,
) -> None:
    figure, axis_left = plt.subplots(figsize=(9.5, 5.6))
    axis_right = axis_left.twinx()

    coverage_line = axis_left.plot(
        sweep["threshold"],
        sweep["coverage"],
        color="#1f77b4",
        marker="o",
        linewidth=2.0,
        label="Coverage",
    )[0]
    min_line = axis_left.axhline(
        min_coverage,
        color="#1f77b4",
        linestyle=":",
        linewidth=1.3,
        alpha=0.75,
        label=f"Minimum coverage ({min_coverage:.2f})",
    )
    accuracy_line = axis_right.plot(
        sweep["threshold"],
        sweep["accuracy_on_answered"],
        color="#d62728",
        marker="s",
        linewidth=2.0,
        label="Accuracy on answered",
    )[0]
    f1_line = axis_right.plot(
        sweep["threshold"],
        sweep["macro_f1_on_answered"],
        color="#2ca02c",
        linestyle="--",
        linewidth=1.6,
        label="Macro-F1 on answered",
    )[0]

    recommended_line = axis_left.axvline(
        best_threshold,
        color="#111111",
        linestyle="--",
        linewidth=1.4,
        alpha=0.8,
        label=f"Recommended threshold ({best_threshold:.2f})",
    )

    best_row = sweep.loc[sweep["threshold"] == best_threshold].iloc[0]
    axis_left.annotate(
        (
            f"{best_threshold:.2f}\n"
            f"coverage {best_row['coverage']:.2f}\n"
            f"acc {_format_metric(best_row['accuracy_on_answered'])}"
        ),
        xy=(best_threshold, best_row["coverage"]),
        xytext=(10, 16),
        textcoords="offset points",
        fontsize=8.5,
        bbox={
            "boxstyle": "round,pad=0.35",
            "facecolor": "white",
            "edgecolor": "#999999",
            "alpha": 0.9,
        },
    )

    axis_left.set_xlabel("Softmax max-confidence threshold")
    axis_left.set_ylabel("Coverage", color="#1f77b4")
    axis_right.set_ylabel("Accuracy / macro-F1 on answered", color="#d62728")
    axis_left.tick_params(axis="y", labelcolor="#1f77b4")
    axis_right.tick_params(axis="y", labelcolor="#d62728")
    axis_left.set_ylim(0.0, 1.05)
    axis_right.set_ylim(0.0, 1.05)
    axis_left.set_xlim(0.28, 0.97)
    axis_left.grid(True, linestyle=":", alpha=0.45)
    axis_left.set_title(
        f"Validation confidence-threshold trade-off (n={total_samples})"
    )

    handles = [
        coverage_line,
        min_line,
        accuracy_line,
        f1_line,
        recommended_line,
    ]
    labels = [handle.get_label() for handle in handles]
    axis_left.legend(handles, labels, loc="lower left", fontsize=8.5)

    output_path = eu.ensure_parent(output_path)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_deployment_config(
    path: Path,
    checkpoint_path: Path,
    threshold: float,
    img_size: int,
    arch: str,
) -> None:
    path = eu.ensure_parent(path)
    payload = {
        "confidence_threshold": round(float(threshold), 2),
        "checkpoint_path": eu.relative_path(checkpoint_path),
        "img_size": int(img_size),
        "arch": str(arch),
    }
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)


def print_sweep(sweep: pd.DataFrame, recommended: pd.Series) -> None:
    print("\n## Validation threshold sweep")
    print(
        "| Threshold | Coverage | Answered | Unsure | "
        "Accuracy (answered) | Macro-F1 (answered) |"
    )
    print("|---:|---:|---:|---:|---:|---:|")
    for _, row in sweep.iterrows():
        marker = " **<- recommended**" if (
            float(row["threshold"]) == float(recommended["threshold"])
        ) else ""
        print(
            f"| {float(row['threshold']):.2f} | "
            f"{float(row['coverage']):.4f} | "
            f"{int(row['answered_count'])} | {int(row['unsure_count'])} | "
            f"{_format_metric(row['accuracy_on_answered'])} | "
            f"{_format_metric(row['macro_f1_on_answered'])} |{marker}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep confidence thresholds on the validation split only."
    )
    parser.add_argument("--checkpoint", required=True, help="Trained .pt file")
    parser.add_argument(
        "--metadata",
        default=str(eu.METADATA_PATH),
        help="Processed metadata CSV",
    )
    parser.add_argument(
        "--min-coverage",
        type=float,
        default=0.80,
        help="Minimum fraction of validation photos that must be answered",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Inference DataLoader workers (default: 0)",
    )
    parser.add_argument(
        "--output-csv",
        default=str(SWEEP_PATH),
        help="Threshold sweep CSV path",
    )
    parser.add_argument(
        "--output-plot",
        default=str(PLOT_PATH),
        help="Threshold trade-off plot path",
    )
    parser.add_argument(
        "--deployment-config",
        default=str(DEPLOYMENT_PATH),
        help="Deployment YAML path",
    )
    args = parser.parse_args(argv)

    if not 0.0 <= args.min_coverage <= 1.0:
        parser.error("--min-coverage must be in [0, 1]")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    checkpoint_path = eu.resolve_path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Checkpoint not found: {checkpoint_path}")
        return 1

    try:
        config = load_config()
        val_frame = eu.load_split_frame("val", args.metadata)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bundle = eu.load_inference_bundle(checkpoint_path, device)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc)
        return 1

    num_classes = len(bundle.class_names)
    print("Phase 4 - validation-only confidence threshold sweep")
    print(f"Checkpoint : {eu.relative_path(checkpoint_path)}")
    print(f"Arch       : {bundle.arch} | image size: {bundle.img_size}")
    print(f"Classes    : {num_classes}")
    print(f"Validation : {len(val_frame)} rows (test split not read)")
    print(f"Device     : {device.type}")

    try:
        predictions = eu.predict_frame(
            bundle,
            val_frame,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Inference failed: {exc}")
        return 1

    thresholds = threshold_grid()
    sweep = compute_sweep(predictions, thresholds, num_classes)
    recommended, note = recommend_threshold(sweep, args.min_coverage)

    sweep_path = eu.ensure_parent(args.output_csv)
    sweep.to_csv(sweep_path, index=False)

    plot_path = eu.resolve_path(args.output_plot)
    plot_sweep(
        sweep=sweep,
        best_threshold=float(recommended["threshold"]),
        min_coverage=args.min_coverage,
        total_samples=len(predictions),
        output_path=plot_path,
    )

    deployment_path = eu.resolve_path(args.deployment_config)
    write_deployment_config(
        path=deployment_path,
        checkpoint_path=checkpoint_path,
        threshold=float(recommended["threshold"]),
        img_size=bundle.img_size,
        arch=bundle.arch,
    )

    print_sweep(sweep, recommended)
    if note:
        print(f"\nWarning: {note}")
    print(
        f"\nRecommended threshold: {float(recommended['threshold']):.2f} "
        f"(coverage={float(recommended['coverage']):.4f}, "
        f"accuracy={_format_metric(recommended['accuracy_on_answered'])}, "
        f"macro_f1={_format_metric(recommended['macro_f1_on_answered'])})"
    )
    print(f"Sweep CSV       : {eu.relative_path(sweep_path)}")
    print(f"Trade-off plot  : {eu.relative_path(plot_path)}")
    print(f"Deployment YAML : {eu.relative_path(deployment_path)}")
    print("\nValidation only: the test split was never loaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
