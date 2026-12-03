"""Held-out test-set / stress-set evaluation for the waste classifier.

Two evaluation sources are supported:

* ``--split test`` (default) reads only ``test`` rows from
  ``data/processed/metadata.csv``.  ``--split val`` is available for smoke
  testing.
* ``--stress-dir data/stress_set`` reads class subfolders from the
  hard-condition stress set.

The confidence threshold is applied only to coverage / answered-sample metrics.
Overall accuracy and macro-F1 use the top-1 argmax of every image.

Outputs (``{tag}`` is ``test``, ``val`` or the stress-directory slug):

    outputs/logs/{tag}_per_class_metrics.csv
    outputs/logs/{tag}_eval_summary.md
    outputs/logs/{tag}_errors.csv
    outputs/figures/{tag}_confusion_matrix.png
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

import eval_utils as eu
from waste_config import PROJECT_ROOT, load_config

LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
ERROR_COLUMNS = [
    "image_id",
    "filepath",
    "true_label",
    "pred_label",
    "pred_confidence",
    "top2_label",
    "top2_conf",
    "error_cause",
    "notes",
]


def format_metric(value: float) -> str:
    return "n/a" if pd.isna(value) else f"{float(value):.4f}"


def resolve_threshold(args: argparse.Namespace) -> tuple[float, str]:
    if args.threshold is not None:
        return float(args.threshold), "command line"

    deployment = eu.load_deployment_config(args.deployment_config)
    if deployment and "confidence_threshold" in deployment:
        return (
            float(deployment["confidence_threshold"]),
            eu.relative_path(args.deployment_config),
        )

    return 0.5, "default (configs/deployment.yaml not found)"


def top_confusions(
    true_ids: np.ndarray,
    pred_ids: np.ndarray,
    limit: int = 3,
) -> list[tuple[int, int, int]]:
    counts = Counter(
        (int(true_id), int(pred_id))
        for true_id, pred_id in zip(true_ids, pred_ids)
        if int(true_id) != int(pred_id)
    )
    return [
        (true_id, pred_id, count)
        for (true_id, pred_id), count in counts.most_common(limit)
    ]


def per_class_metrics(
    true_ids: np.ndarray,
    pred_ids: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        true_ids,
        pred_ids,
        labels=labels,
        zero_division=0,
    )
    return pd.DataFrame(
        {
            "class_id": labels,
            "class_name": class_names,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(int),
        }
    )


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    tag: str,
    output_path: Path,
) -> None:
    figure, axis = plt.subplots(figsize=(10.0, 8.0))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Count"},
        linewidths=0.4,
        linecolor="white",
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title(f"{tag} confusion matrix (n={int(matrix.sum())})")
    axis.set_xticklabels(class_names, rotation=45, ha="right")
    axis.set_yticklabels(class_names, rotation=0)
    figure.tight_layout()

    output_path = eu.ensure_parent(output_path)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def write_errors(
    predictions: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    wrong = predictions.loc[~predictions["correct"]].copy()
    errors = pd.DataFrame(
        {
            "image_id": wrong["image_id"].astype(str),
            "filepath": wrong["filepath"].astype(str),
            "true_label": wrong["true_label"].astype(str),
            "pred_label": wrong["pred_label"].astype(str),
            "pred_confidence": wrong["pred_confidence"].map(
                lambda value: f"{float(value):.6f}"
            ),
            "top2_label": wrong["top2_label"].astype(str),
            "top2_conf": wrong["top2_conf"].map(
                lambda value: f"{float(value):.6f}"
            ),
            "error_cause": "",
            "notes": "",
        },
        columns=ERROR_COLUMNS,
    )

    output_path = eu.ensure_parent(output_path)
    errors.to_csv(output_path, index=False)
    return errors


def write_summary(
    *,
    output_path: Path,
    tag: str,
    checkpoint_path: Path,
    bundle: eu.InferenceBundle,
    source: str,
    threshold: float,
    threshold_source: str,
    sample_count: int,
    metrics: dict[str, float | int],
    confusions: list[tuple[int, int, int]],
    error_count: int,
    per_class_path: Path,
    confusion_path: Path,
    errors_path: Path,
) -> None:
    lines = [
        f"# Evaluation summary - {tag}",
        "",
        f"- **Checkpoint:** `{eu.relative_path(checkpoint_path)}`",
        f"- **Architecture:** `{bundle.arch}`",
        f"- **Image size:** `{bundle.img_size}`",
        f"- **Data source:** {source}",
        f"- **Samples evaluated:** {sample_count}",
        f"- **Confidence threshold:** `{threshold:.2f}` "
        f"(from {threshold_source})",
        "",
        "## Metrics",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Overall accuracy (all samples, argmax) | "
        f"{format_metric(metrics['overall_accuracy'])} |",
        f"| Overall macro-F1 (all samples, argmax) | "
        f"{format_metric(metrics['overall_macro_f1'])} |",
        f"| Coverage at threshold | "
        f"{format_metric(metrics['coverage'])} |",
        f"| Answered samples | {int(metrics['answered_count'])} |",
        f"| Unsure samples | {int(metrics['unsure_count'])} |",
        f"| Accuracy on answered | "
        f"{format_metric(metrics['answered_accuracy'])} |",
        f"| Macro-F1 on answered | "
        f"{format_metric(metrics['answered_macro_f1'])} |",
        "",
        "## Top class confusions",
        "",
    ]

    if confusions:
        lines.extend(
            [
                "| Rank | True | Predicted | Count | Share of errors |",
                "|---:|---|---|---:|---:|",
            ]
        )
        for rank, (true_id, pred_id, count) in enumerate(confusions, start=1):
            share = count / max(1, error_count)
            lines.append(
                f"| {rank} | {bundle.class_names[true_id]} | "
                f"{bundle.class_names[pred_id]} | {count} | {share:.1%} |"
            )
    else:
        lines.append("_No misclassifications._")

    lines.extend(
        [
            "",
            "## Outputs",
            "",
            f"- Per-class metrics: `{eu.relative_path(per_class_path)}`",
            f"- Confusion matrix: `{eu.relative_path(confusion_path)}`",
            f"- Error rows: `{eu.relative_path(errors_path)}` "
            f"({error_count} rows; `error_cause` and `notes` are blank for "
            "manual categorisation)",
            "",
            "## Notes",
            "",
            "- Overall accuracy and macro-F1 use top-1 argmax for every image, "
            "regardless of confidence.",
            "- The threshold affects only coverage and the answered-sample "
            "metrics; it does not change the confusion matrix.",
            "- Test-set results must not be used to tune the model. Use the "
            "validation-only threshold sweep for deployment decisions.",
            "",
        ]
    )

    output_path = eu.ensure_parent(output_path)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a checkpoint on the held-out test split or a stress set."
        )
    )
    parser.add_argument("--checkpoint", required=True, help="Trained .pt file")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Unsure threshold; defaults to configs/deployment.yaml",
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Metadata split to evaluate (default: test; val for smoke tests)",
    )
    parser.add_argument(
        "--stress-dir",
        default=None,
        help="Hard-condition stress set with class subfolders (overrides --split)",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Output tag (default: split name or stress-dir slug)",
    )
    parser.add_argument(
        "--metadata",
        default=str(eu.METADATA_PATH),
        help="Processed metadata CSV",
    )
    parser.add_argument(
        "--deployment-config",
        default=str(eu.DEPLOYMENT_PATH),
        help="Deployment YAML used when --threshold is omitted",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Inference DataLoader workers (default: 0)",
    )
    args = parser.parse_args(argv)

    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be in [0, 1]")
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
        threshold, threshold_source = resolve_threshold(args)
        config = load_config()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bundle = eu.load_inference_bundle(checkpoint_path, device)

        if args.stress_dir:
            stress_dir = eu.resolve_path(args.stress_dir)
            frame = eu.load_stress_frame(stress_dir, config)
            tag = eu.slugify(args.tag or stress_dir.name)
            source = f"stress set `{eu.relative_path(stress_dir)}`"
        else:
            frame = eu.load_split_frame(args.split, args.metadata)
            tag = eu.slugify(args.tag or args.split)
            source = f"metadata split `{args.split}`"
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc)
        return 1

    print("Phase 4 - final evaluation")
    print(f"Checkpoint : {eu.relative_path(checkpoint_path)}")
    print(f"Arch       : {bundle.arch} | image size: {bundle.img_size}")
    print(f"Data       : {source}")
    print(f"Samples    : {len(frame)}")
    print(f"Threshold  : {threshold:.2f} ({threshold_source})")
    print(f"Device     : {device.type}")

    try:
        predictions = eu.predict_frame(
            bundle,
            frame,
            device,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Inference failed: {exc}")
        return 1

    class_names = bundle.class_names
    num_classes = len(class_names)
    true_ids = predictions["true_id"].to_numpy(dtype=np.int64)
    pred_ids = predictions["pred_id"].to_numpy(dtype=np.int64)
    confidences = predictions["pred_confidence"].to_numpy(dtype=np.float64)
    answered = confidences >= threshold
    answered_count = int(answered.sum())
    sample_count = len(predictions)

    overall_accuracy = float(np.mean(true_ids == pred_ids))
    overall_macro_f1 = float(
        f1_score(
            true_ids,
            pred_ids,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    coverage = answered_count / max(1, sample_count)
    if answered_count:
        answered_accuracy = float(
            np.mean(true_ids[answered] == pred_ids[answered])
        )
        answered_macro_f1 = float(
            f1_score(
                true_ids[answered],
                pred_ids[answered],
                labels=list(range(num_classes)),
                average="macro",
                zero_division=0,
            )
        )
    else:
        answered_accuracy = float("nan")
        answered_macro_f1 = float("nan")

    metrics: dict[str, float | int] = {
        "overall_accuracy": overall_accuracy,
        "overall_macro_f1": overall_macro_f1,
        "coverage": coverage,
        "answered_count": answered_count,
        "unsure_count": sample_count - answered_count,
        "answered_accuracy": answered_accuracy,
        "answered_macro_f1": answered_macro_f1,
    }

    metrics_frame = per_class_metrics(true_ids, pred_ids, class_names)
    per_class_path = eu.ensure_parent(
        LOG_DIR / f"{tag}_per_class_metrics.csv"
    )
    metrics_frame.to_csv(per_class_path, index=False)

    matrix = confusion_matrix(
        true_ids,
        pred_ids,
        labels=list(range(num_classes)),
    )
    confusion_path = FIGURE_DIR / f"{tag}_confusion_matrix.png"
    plot_confusion_matrix(matrix, class_names, tag, confusion_path)

    errors_path = LOG_DIR / f"{tag}_errors.csv"
    errors = write_errors(predictions, errors_path)
    confusions = top_confusions(true_ids, pred_ids, limit=3)

    summary_path = LOG_DIR / f"{tag}_eval_summary.md"
    write_summary(
        output_path=summary_path,
        tag=tag,
        checkpoint_path=checkpoint_path,
        bundle=bundle,
        source=source,
        threshold=threshold,
        threshold_source=threshold_source,
        sample_count=sample_count,
        metrics=metrics,
        confusions=confusions,
        error_count=len(errors),
        per_class_path=per_class_path,
        confusion_path=confusion_path,
        errors_path=errors_path,
    )

    print("\n## Overall")
    print(f"Accuracy (all, argmax) : {overall_accuracy:.4f}")
    print(f"Macro-F1 (all, argmax) : {overall_macro_f1:.4f}")
    print(f"Coverage @ {threshold:.2f}      : {coverage:.4f}")
    print(f"Answered / unsure      : {answered_count} / {sample_count - answered_count}")
    print(f"Accuracy on answered   : {format_metric(answered_accuracy)}")
    print(f"Macro-F1 on answered   : {format_metric(answered_macro_f1)}")

    print("\n## Top 3 class confusions")
    if confusions:
        for rank, (true_id, pred_id, count) in enumerate(confusions, start=1):
            share = count / max(1, len(errors))
            print(
                f"{rank}. {class_names[true_id]} -> {class_names[pred_id]}: "
                f"{count} ({share:.1%} of errors)"
            )
    else:
        print("No misclassifications.")

    print("\n## Output files")
    print(f"Per-class metrics : {eu.relative_path(per_class_path)}")
    print(f"Confusion matrix  : {eu.relative_path(confusion_path)}")
    print(f"Errors CSV        : {eu.relative_path(errors_path)}")
    print(f"Summary           : {eu.relative_path(summary_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
