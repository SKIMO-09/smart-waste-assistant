"""Run the Phase 3 controlled transfer-learning ablation matrix.

Reference configuration (one variable changes per comparison):

    arch=resnet18, stage=partial_finetune, aug=strong, dropout=0.3,
    weight_decay=1e-2, lr_schedule=cosine, class_weights=True,
    img_size=224, epochs=20, lr=1e-3

Experiments:
    1. Transfer stage: frozen (first ablation seed) vs partial_finetune
       (reference seeds)
    2. Data augmentation: basic vs strong (reference)
    3. Regularization: dropout=0.0 + weight_decay=0.0 vs reference defaults
    4. LR schedule: constant vs cosine (reference)

The reference runs are reused by all three ablations, so every comparison is a
true single-variable change.  Only ``train`` and ``val`` metadata rows are used;
``test`` is never opened.

After training, the script reads ``outputs/logs/experiment_log.csv``, filters
to the runs from this batch, computes mean ± std, and writes
``outputs/logs/experiment_summary.md``.

Usage:
    python src/run_ablations.py
    python src/run_ablations.py --ablation-seeds 42 123 999 --epochs 20
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import train_transfer
from waste_config import PROJECT_ROOT, load_config

SUMMARY_PATH = PROJECT_ROOT / "outputs" / "logs" / "experiment_summary.md"

REFERENCE: dict[str, Any] = {
    "stage": "partial_finetune",
    "aug_strategy": "strong",
    "dropout": 0.3,
    "weight_decay": 1e-2,
    "lr_schedule": "cosine",
    "use_class_weights": True,
    "img_size": 224,
    "lr": 1e-3,
}


@dataclass
class ExperimentSpec:
    tag: str
    label: str
    comparison: str
    seeds: list[int]
    overrides: dict[str, Any] = field(default_factory=dict)
    is_reference: bool = False

    @property
    def config(self) -> dict[str, Any]:
        return {**REFERENCE, **self.overrides}


def build_specs(ablation_seeds: list[int]) -> list[ExperimentSpec]:
    return [
        ExperimentSpec(
            tag="reference",
            label=(
                "partial_finetune + strong + dropout=0.3 + "
                "wd=1e-2 + cosine"
            ),
            comparison="Reference",
            seeds=list(ablation_seeds),
            is_reference=True,
        ),
        ExperimentSpec(
            tag="stage_frozen",
            label="stage=frozen (classifier head only)",
            comparison="Transfer stage",
            # Single-seed control by design; use the first ablation seed so the
            # run stays inside the requested seed set.
            seeds=[ablation_seeds[0]],
            overrides={"stage": "frozen"},
        ),
        ExperimentSpec(
            tag="aug_basic",
            label="aug=basic",
            comparison="Ablation 1 - Augmentation",
            seeds=list(ablation_seeds),
            overrides={"aug_strategy": "basic"},
        ),
        ExperimentSpec(
            tag="reg_off",
            label="dropout=0.0 + weight_decay=0.0",
            comparison="Ablation 2 - Regularization",
            seeds=list(ablation_seeds),
            overrides={"dropout": 0.0, "weight_decay": 0.0},
        ),
        ExperimentSpec(
            tag="schedule_constant",
            label="lr_schedule=constant",
            comparison="Ablation 3 - LR schedule",
            seeds=list(ablation_seeds),
            overrides={"lr_schedule": "constant"},
        ),
    ]


COMPARISONS = [
    (
        "Transfer stage",
        "stage_frozen",
        "frozen",
        "partial_finetune (reference)",
    ),
    (
        "Ablation 1 - Augmentation",
        "aug_basic",
        "basic",
        "strong (reference)",
    ),
    (
        "Ablation 2 - Regularization",
        "reg_off",
        "dropout=0.0, wd=0.0",
        "dropout=0.3, wd=1e-2 (reference)",
    ),
    (
        "Ablation 3 - LR schedule",
        "schedule_constant",
        "constant",
        "cosine (reference)",
    ),
]


def build_args(
    spec: ExperimentSpec,
    cli_args: argparse.Namespace,
    *,
    metadata_path: Path,
    models_dir: Path,
) -> argparse.Namespace:
    config = spec.config
    argv = [
        "--stage",
        str(config["stage"]),
        "--aug-strategy",
        str(config["aug_strategy"]),
        "--dropout",
        str(config["dropout"]),
        "--weight-decay",
        str(config["weight_decay"]),
        "--lr-schedule",
        str(config["lr_schedule"]),
        "--img-size",
        str(config["img_size"]),
        "--lr",
        str(config["lr"]),
        "--seeds",
        *[str(seed) for seed in spec.seeds],
        "--epochs",
        str(cli_args.epochs),
        "--batch-size",
        str(cli_args.batch_size),
        "--ablation-name",
        spec.tag,
        "--num-workers",
        str(cli_args.num_workers),
        "--metadata",
        str(metadata_path),
        "--models-dir",
        str(models_dir),
    ]
    argv.append(
        "--use-class-weights"
        if config["use_class_weights"]
        else "--no-class-weights"
    )
    return train_transfer.parse_args(argv)


def mean_std(values: pd.Series) -> tuple[float, float]:
    array = values.to_numpy(dtype=np.float64)
    return float(array.mean()), float(array.std(ddof=0))


def compute_group_stats(
    log_frame: pd.DataFrame,
    tag: str,
) -> dict[str, Any]:
    subset = log_frame.loc[log_frame["ablation"] == tag]
    if subset.empty:
        raise RuntimeError(f"No experiment_log rows found for ablation tag {tag!r}")

    acc_mean, acc_std = mean_std(subset["val_acc"])
    f1_mean, f1_std = mean_std(subset["val_macro_f1"])
    loss_mean, loss_std = mean_std(subset["val_loss"])
    return {
        "tag": tag,
        "runs": int(len(subset)),
        "seeds": sorted(int(seed) for seed in subset["seed"].tolist()),
        "acc_mean": acc_mean,
        "acc_std": acc_std,
        "f1_mean": f1_mean,
        "f1_std": f1_std,
        "loss_mean": loss_mean,
        "loss_std": loss_std,
    }


def read_batch_log(run_ids: list[str]) -> pd.DataFrame:
    if not train_transfer.LOG_PATH.exists():
        raise RuntimeError(
            f"Experiment log not found after training: {train_transfer.LOG_PATH}"
        )
    frame = pd.read_csv(train_transfer.LOG_PATH)
    required = {
        "run_id",
        "ablation",
        "seed",
        "stage",
        "val_acc",
        "val_macro_f1",
        "val_loss",
        "checkpoint_path",
    }
    missing = required - set(frame.columns)
    if missing:
        raise RuntimeError(
            "experiment_log.csv is missing columns: " + ", ".join(sorted(missing))
        )

    batch = frame.loc[frame["run_id"].isin(run_ids)].copy()
    missing_runs = set(run_ids) - set(batch["run_id"])
    if missing_runs:
        raise RuntimeError(
            "Some runs were not found in experiment_log.csv: "
            + ", ".join(sorted(missing_runs))
        )
    return batch.drop_duplicates(subset="run_id", keep="last")


def format_seeds(seeds: list[int]) -> str:
    return ", ".join(str(seed) for seed in seeds)


def write_summary(
    *,
    log_frame: pd.DataFrame,
    specs: list[ExperimentSpec],
    stats: dict[str, dict[str, Any]],
    winner_tag: str,
    cli_args: argparse.Namespace,
    metadata_path: Path,
    test_rows: int,
) -> None:
    spec_by_tag = {spec.tag: spec for spec in specs}
    winner_spec = spec_by_tag[winner_tag]
    winner_stats = stats[winner_tag]

    lines: list[str] = [
        "# Phase 3 - Transfer Learning Ablation Summary",
        "",
        f"Generated: `{pd.Timestamp.now().isoformat(timespec='seconds')}`",
        "",
        "## Protocol",
        "",
        f"- Metadata: `{metadata_path.as_posix()}`",
        f"- Runs in this batch: `{len(log_frame)}` (train/val only; the split "
        "itself is unchanged).",
        f"- Validation only; `test` rows (`{test_rows}`) were deliberately ignored.",
        f"- Epochs per run: `{cli_args.epochs}`",
        f"- Ablation seeds: `{format_seeds(cli_args.ablation_seeds)}`",
        f"- Stage-1 frozen control uses seed "
        f"`{format_seeds(stats['stage_frozen']['seeds'])}` "
        "(single-seed control by design).",
        "- Reference runs are reused across all three ablations, so each "
        "comparison changes exactly one variable.",
        "",
        "Reference configuration:",
        "",
        "```text",
        "arch=resnet18",
        f"stage={REFERENCE['stage']}",
        f"aug_strategy={REFERENCE['aug_strategy']}",
        f"dropout={REFERENCE['dropout']}",
        f"weight_decay={REFERENCE['weight_decay']}",
        f"lr_schedule={REFERENCE['lr_schedule']}",
        f"use_class_weights={REFERENCE['use_class_weights']}",
        f"img_size={REFERENCE['img_size']}",
        f"epochs={cli_args.epochs}",
        f"lr={REFERENCE['lr']}",
        "```",
        "",
        "## Group means (validation)",
        "",
        "| Configuration | Tag | Seeds | n | Val Acc (mean ± std) | "
        "Val Macro-F1 (mean ± std) | Val Loss (mean ± std) | Note |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]

    for spec in specs:
        group = stats[spec.tag]
        note = "**WINNER**" if spec.tag == winner_tag else ""
        label = f"**{spec.label}**" if spec.tag == winner_tag else spec.label
        lines.append(
            f"| {label} | `{spec.tag}` | {format_seeds(group['seeds'])} | "
            f"{group['runs']} | {group['acc_mean']:.4f} ± {group['acc_std']:.4f} | "
            f"{group['f1_mean']:.4f} ± {group['f1_std']:.4f} | "
            f"{group['loss_mean']:.4f} ± {group['loss_std']:.4f} | {note} |"
        )

    lines.extend(
        [
            "",
            "## Controlled comparisons (one variable at a time)",
            "",
            "| Comparison | Variant | Reference | Variant Macro-F1 | "
            "Reference Macro-F1 | Δ Macro-F1 |",
            "|---|---|---|---:|---:|---:|",
        ]
    )

    for comparison, variant_tag, variant_label, reference_label in COMPARISONS:
        variant = stats[variant_tag]
        reference = stats["reference"]
        delta = variant["f1_mean"] - reference["f1_mean"]
        lines.append(
            f"| {comparison} | {variant_label} | {reference_label} | "
            f"{variant['f1_mean']:.4f} ± {variant['f1_std']:.4f} | "
            f"{reference['f1_mean']:.4f} ± {reference['f1_std']:.4f} | "
            f"{delta:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Winning final configuration",
            "",
            f"**{winner_spec.label}** (`{winner_tag}`) achieved the highest mean "
            f"validation macro-F1: **{winner_stats['f1_mean']:.4f} ± "
            f"{winner_stats['f1_std']:.4f}** over "
            f"{winner_stats['runs']} run(s), seeds "
            f"`{format_seeds(winner_stats['seeds'])}`.",
            "",
            "Note: the frozen stage is a single-seed control by design; its mean "
            "is therefore less stable than the multi-seed ablation groups.",
            "",
            "## Per-run results",
            "",
            "| Run ID | Tag | Seed | Stage | Aug | Dropout | WD | Schedule | "
            "Val Acc | Val Macro-F1 | Val Loss | Checkpoint |",
            "|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---|",
        ]
    )

    for _, row in log_frame.sort_values(["ablation", "seed"]).iterrows():
        spec = spec_by_tag[str(row["ablation"])]
        config = spec.config
        lines.append(
            f"| `{row['run_id']}` | `{row['ablation']}` | {int(row['seed'])} | "
            f"{row['stage']} | {config['aug_strategy']} | "
            f"{float(row['dropout']):.2f} | {float(row['weight_decay']):.0e} | "
            f"{config['lr_schedule']} | {float(row['val_acc']):.4f} | "
            f"{float(row['val_macro_f1']):.4f} | {float(row['val_loss']):.4f} | "
            f"`{row['checkpoint_path']}` |"
        )

    lines.extend(
        [
            "",
            "## Conclusion placeholder",
            "",
            "_Replace this paragraph with the final interpretation after the "
            "completed dataset run. Pre-registered hypotheses are in "
            "`docs/ablation_hypotheses.md`._",
            "",
        ]
    )

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text("\n".join(lines), encoding="utf-8")


def print_console_summary(
    specs: list[ExperimentSpec],
    stats: dict[str, dict[str, Any]],
    winner_tag: str,
) -> None:
    print("\n## Phase 3 group means (validation)")
    print(
        "| Configuration | Tag | Seeds | Val Acc | Val Macro-F1 | Val Loss |"
    )
    print("|---|---|---|---:|---:|---:|")
    for spec in specs:
        group = stats[spec.tag]
        marker = " **WINNER**" if spec.tag == winner_tag else ""
        print(
            f"| {spec.label}{marker} | `{spec.tag}` | "
            f"{format_seeds(group['seeds'])} | "
            f"{group['acc_mean']:.4f} ± {group['acc_std']:.4f} | "
            f"{group['f1_mean']:.4f} ± {group['f1_std']:.4f} | "
            f"{group['loss_mean']:.4f} ± {group['loss_std']:.4f} |"
        )

    print("\n## Controlled comparisons")
    # Keep the console summary ASCII-only: the Windows console code page may not
    # be able to encode Greek letters, even though the Markdown file is UTF-8.
    print("| Comparison | Variant | Reference | Delta Macro-F1 |")
    print("|---|---|---|---:|")
    for comparison, variant_tag, variant_label, reference_label in COMPARISONS:
        delta = stats[variant_tag]["f1_mean"] - stats["reference"]["f1_mean"]
        print(
            f"| {comparison} | {variant_label} | {reference_label} | "
            f"{delta:+.4f} |"
        )

    winner = next(spec for spec in specs if spec.tag == winner_tag)
    group = stats[winner_tag]
    print(
        f"\nWinning final configuration: **{winner.label}** "
        f"(mean val_macro_f1={group['f1_mean']:.4f} ± {group['f1_std']:.4f}, "
        f"seeds={format_seeds(group['seeds'])})"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the controlled Phase 3 transfer-learning ablations."
    )
    parser.add_argument(
        "--ablation-seeds",
        nargs="+",
        type=int,
        default=[42, 123, 999],
        help="Seeds for the reference and multi-seed ablations",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="DataLoader workers (default: 4)",
    )
    parser.add_argument(
        "--metadata",
        default=str(train_transfer.METADATA_PATH),
        help="Processed metadata CSV",
    )
    parser.add_argument(
        "--models-dir",
        default=str(train_transfer.MODELS_DIR),
        help="Checkpoint output directory",
    )
    args = parser.parse_args(argv)

    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    if not args.ablation_seeds:
        parser.error("--ablation-seeds must contain at least one seed")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()
    metadata_path = train_transfer.resolve_path(args.metadata)
    models_dir = train_transfer.resolve_path(args.models_dir)

    try:
        train_frame, val_frame, test_rows = train_transfer.load_train_val_frames(
            metadata_path
        )
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        print("Run src/prepare_dataset.py first if the metadata is missing.")
        return 1

    num_classes = len(config.classes)
    invalid_labels = set(train_frame["class_id"].astype(int)) - set(config.classes)
    if invalid_labels:
        print(f"Unknown class ids in training rows: {sorted(invalid_labels)}")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = build_specs(args.ablation_seeds)
    total_runs = sum(len(spec.seeds) for spec in specs)

    print("Smart Waste-Sorting Assistant - Phase 3 ablation orchestrator")
    print(f"Metadata   : {metadata_path}")
    print(f"Train rows : {len(train_frame)}")
    print(f"Val rows   : {len(val_frame)}")
    print(f"Test rows  : {test_rows} (deliberately ignored)")
    print(f"Device     : {device.type}")
    print(f"Epochs     : {args.epochs}")
    print(f"Seeds      : {args.ablation_seeds}")
    print(f"Total runs : {total_runs}")

    all_run_ids: list[str] = []

    for spec in specs:
        run_args = build_args(
            spec,
            args,
            metadata_path=metadata_path,
            models_dir=models_dir,
        )
        print(
            f"\n=== {spec.comparison} | {spec.label} | "
            f"seeds={format_seeds(spec.seeds)} ==="
        )
        results = train_transfer.run_experiment(
            args=run_args,
            config=config,
            train_frame=train_frame,
            val_frame=val_frame,
            num_classes=num_classes,
            device=device,
            models_dir=models_dir,
        )
        all_run_ids.extend(result.run_id for result in results)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    log_frame = read_batch_log(all_run_ids)
    stats = {
        spec.tag: compute_group_stats(log_frame, spec.tag)
        for spec in specs
    }
    winner_tag = max(stats, key=lambda tag: stats[tag]["f1_mean"])

    write_summary(
        log_frame=log_frame,
        specs=specs,
        stats=stats,
        winner_tag=winner_tag,
        cli_args=args,
        metadata_path=metadata_path,
        test_rows=test_rows,
    )
    print_console_summary(specs, stats, winner_tag)
    print(f"\nSummary written: {SUMMARY_PATH}")
    print(f"Experiment log : {train_transfer.LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
