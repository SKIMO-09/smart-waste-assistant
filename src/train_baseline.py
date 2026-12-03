"""Train the Phase 2 scratch CNN baseline on the leak-free split.

The model is a small ``SmallWasteCNN`` trained from scratch.  Training reads
``data/processed/metadata.csv`` and uses ONLY the ``train`` split.  Validation
uses ONLY the ``val`` split.  The ``test`` split is never loaded or touched.

Usage:
    python src/train_baseline.py
    python src/train_baseline.py --seeds 42 123 999 --epochs 25 \
        --use-class-weights

Every run is appended to ``outputs/logs/experiment_log.csv``.  The best
checkpoint per seed (by validation macro-F1) is written to
``models/baseline_cnn_seed{seed}.pt``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import random
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from waste_config import PROJECT_ROOT, WasteConfig, load_config

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements.txt
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable


METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
MODELS_DIR = PROJECT_ROOT / "models"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "experiment_log.csv"

MODEL_NAME = "SmallWasteCNN"
STAGE = "baseline"
DROPOUT = 0.3

EXPERIMENT_COLUMNS = [
    "timestamp",
    "run_id",
    "model_name",
    "stage",
    "ablation",
    "seed",
    "epochs",
    "img_size",
    "lr",
    "weight_decay",
    "dropout",
    "class_weights",
    "val_acc",
    "val_macro_f1",
    "val_loss",
    "train_time_sec",
    "checkpoint_path",
]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class SmallWasteCNN(nn.Module):
    """4 x (Conv2d -> BatchNorm -> ReLU -> MaxPool) -> GAP -> Dropout -> FC."""

    def __init__(self, num_classes: int, dropout: float = DROPOUT) -> None:
        super().__init__()

        def block(in_channels: int, out_channels: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2),
            )

        self.features = nn.Sequential(
            block(3, 32),
            block(32, 64),
            block(64, 128),
            block(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def resolve_path(value: str) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


class WasteImageDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        img_size: int,
    ) -> None:
        self.paths = [resolve_path(value) for value in frame["filepath"].tolist()]
        self.labels = [int(value) for value in frame["class_id"].tolist()]
        self.transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = self.transform(image)
        return tensor, self.labels[index]


# ---------------------------------------------------------------------------
# reproducibility / AMP helpers
# ---------------------------------------------------------------------------
def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def amp_context(use_amp: bool):
    if use_amp:
        return torch.amp.autocast("cuda", enabled=True)
    return contextlib.nullcontext()


def autocast_enabled(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    return torch.cuda.is_available()


# ---------------------------------------------------------------------------
# one seed
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    seed: int
    best_epoch: int
    val_acc: float
    val_macro_f1: float
    val_loss: float
    train_time_sec: float
    checkpoint_path: Path


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    use_amp: bool,
) -> tuple[float, float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total_samples = 0
    all_targets: list[int] = []
    all_predictions: list[int] = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with amp_context(use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size
            all_targets.extend(targets.detach().cpu().tolist())
            all_predictions.extend(logits.argmax(dim=1).detach().cpu().tolist())

    val_loss = total_loss / max(1, total_samples)
    val_acc = float(
        np.mean(np.asarray(all_targets) == np.asarray(all_predictions))
    ) if all_targets else 0.0
    val_macro_f1 = float(
        f1_score(
            all_targets,
            all_predictions,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    ) if all_targets else 0.0
    return val_acc, val_macro_f1, val_loss


def class_weight_tensor(
    labels: list[int],
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes)
    weights = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    if present.any():
        weights[present] = len(labels) / (int(present.sum()) * counts[present])
    return torch.tensor(weights, dtype=torch.float32, device=device)


def train_one_seed(
    seed: int,
    args: argparse.Namespace,
    config: WasteConfig,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    num_classes: int,
    device: torch.device,
) -> RunResult:
    set_deterministic_seed(seed)

    train_dataset = WasteImageDataset(train_frame, args.img_size)
    val_dataset = WasteImageDataset(val_frame, args.img_size)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        # Keep worker processes alive between epochs on Windows; otherwise the
        # spawn cost is paid again for every epoch.
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    model = SmallWasteCNN(num_classes=num_classes, dropout=DROPOUT).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    if args.use_class_weights:
        weights = class_weight_tensor(
            train_dataset.labels, num_classes, device
        )
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()

    use_amp = autocast_enabled(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint_path = MODELS_DIR / f"baseline_cnn_seed{seed}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    best_metrics = (0.0, -1.0, float("inf"))

    print(f"\n--- seed {seed} ---")
    print(
        f"train={len(train_dataset)} val={len(val_dataset)} "
        f"device={device.type} amp={use_amp} "
        f"class_weights={'inverse_freq' if args.use_class_weights else 'none'}"
    )

    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for images, targets in tqdm(
            train_loader,
            desc=f"seed {seed} epoch {epoch:02d}/{args.epochs}",
            leave=False,
        ):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with amp_context(use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = targets.size(0)
            running_loss += float(loss.item()) * batch_size
            seen += batch_size

        train_loss = running_loss / max(1, seen)
        val_acc, val_macro_f1, val_loss = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            num_classes=num_classes,
            use_amp=use_amp,
        )

        improved = val_macro_f1 > best_f1 or (
            val_macro_f1 == best_f1 and val_loss < best_loss
        )
        if improved:
            best_f1 = val_macro_f1
            best_loss = val_loss
            best_epoch = epoch
            best_metrics = (val_acc, val_macro_f1, val_loss)
            torch.save(
                {
                    "model_name": MODEL_NAME,
                    "state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "class_names": [
                        config.classes[index].name
                        for index in sorted(config.classes)
                    ],
                    "img_size": args.img_size,
                    "dropout": DROPOUT,
                    "seed": seed,
                    "epoch": epoch,
                    "val_acc": val_acc,
                    "val_macro_f1": val_macro_f1,
                    "val_loss": val_loss,
                },
                checkpoint_path,
            )

        print(
            f"epoch {epoch:02d}/{args.epochs} | train_loss {train_loss:.4f} | "
            f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f} | "
            f"val_macro_f1 {val_macro_f1:.4f} | best {best_f1:.4f}"
        )

    train_time_sec = time.perf_counter() - started
    val_acc, val_macro_f1, val_loss = best_metrics

    return RunResult(
        seed=seed,
        best_epoch=best_epoch,
        val_acc=val_acc,
        val_macro_f1=val_macro_f1,
        val_loss=val_loss,
        train_time_sec=train_time_sec,
        checkpoint_path=checkpoint_path,
    )


# ---------------------------------------------------------------------------
# experiment log / summary
# ---------------------------------------------------------------------------
def append_experiment_log(
    result: RunResult,
    args: argparse.Namespace,
    checkpoint_relative: str,
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0

    if not is_new:
        with LOG_PATH.open("r", newline="", encoding="utf-8") as handle:
            existing_header = handle.readline().strip().split(",")
        if existing_header != EXPERIMENT_COLUMNS:
            raise SystemExit(
                f"Existing experiment log has an unexpected header:\n{LOG_PATH}\n"
                f"Expected: {EXPERIMENT_COLUMNS}\nFound: {existing_header}"
            )

    now = datetime.now()
    timestamp = now.isoformat(timespec="seconds")
    run_id = (
        f"baseline_cnn_seed{result.seed}_"
        f"{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )
    with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": timestamp,
                "run_id": run_id,
                "model_name": MODEL_NAME,
                "stage": STAGE,
                "ablation": (
                    "class_weights" if args.use_class_weights else "none"
                ),
                "seed": result.seed,
                "epochs": args.epochs,
                "img_size": args.img_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "dropout": DROPOUT,
                "class_weights": (
                    "inverse_freq" if args.use_class_weights else "none"
                ),
                "val_acc": f"{result.val_acc:.6f}",
                "val_macro_f1": f"{result.val_macro_f1:.6f}",
                "val_loss": f"{result.val_loss:.6f}",
                "train_time_sec": f"{result.train_time_sec:.2f}",
                "checkpoint_path": checkpoint_relative,
            }
        )


def print_summary(results: list[RunResult]) -> None:
    print("\n## Baseline CNN - per seed")
    print("| Seed | Best epoch | Val Acc | Val Macro-F1 | Val Loss | Time (s) | Checkpoint |")
    print("|---:|---:|---:|---:|---:|---:|---|")
    for result in results:
        checkpoint = result.checkpoint_path
        try:
            checkpoint_text = checkpoint.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            checkpoint_text = str(checkpoint)
        print(
            f"| {result.seed} | {result.best_epoch} | {result.val_acc:.4f} | "
            f"{result.val_macro_f1:.4f} | {result.val_loss:.4f} | "
            f"{result.train_time_sec:.1f} | `{checkpoint_text}` |"
        )

    def stats(values: list[float]) -> tuple[float, float]:
        array = np.asarray(values, dtype=np.float64)
        return float(array.mean()), float(array.std(ddof=0))

    acc_mean, acc_std = stats([r.val_acc for r in results])
    f1_mean, f1_std = stats([r.val_macro_f1 for r in results])
    loss_mean, loss_std = stats([r.val_loss for r in results])
    time_mean, time_std = stats([r.train_time_sec for r in results])

    print("\n## Mean ± Std across seeds")
    print("| Metric | Mean ± Std |")
    print("|---|---:|")
    print(f"| Val Accuracy | {acc_mean:.4f} ± {acc_std:.4f} |")
    print(f"| Val Macro-F1 | {f1_mean:.4f} ± {f1_std:.4f} |")
    print(f"| Val Loss | {loss_mean:.4f} ± {loss_std:.4f} |")
    print(f"| Train Time (s) | {time_mean:.1f} ± {time_std:.1f} |")

    best = max(results, key=lambda result: result.val_macro_f1)
    print(
        f"\nBest seed: {best.seed} "
        f"(val_macro_f1={best.val_macro_f1:.4f}, "
        f"checkpoint={best.checkpoint_path})"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the scratch SmallWasteCNN baseline."
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds to train (default: 42)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Use inverse class-frequency weights in CrossEntropyLoss",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help=(
            "DataLoader workers (default: 0; 0 was fastest in the local "
            "Windows benchmark, persistent workers enabled when > 0)"
        ),
    )
    parser.add_argument(
        "--metadata",
        default=str(METADATA_PATH),
        help="Processed metadata CSV (default: data/processed/metadata.csv)",
    )
    parser.add_argument(
        "--models-dir",
        default=str(MODELS_DIR),
        help="Checkpoint output directory (default: models/)",
    )
    args = parser.parse_args(argv)
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.img_size <= 0:
        parser.error("--img-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    global MODELS_DIR
    args = parse_args(argv)
    config = load_config()

    MODELS_DIR = resolve_path(args.models_dir)
    metadata_path = resolve_path(args.metadata)
    if not metadata_path.exists():
        print(f"Metadata not found: {metadata_path}")
        print("Run src/prepare_dataset.py first.")
        return 1

    frame = pd.read_csv(metadata_path)
    required = {"filepath", "class_label", "class_id", "split"}
    missing = required - set(frame.columns)
    if missing:
        print(f"Metadata is missing columns: {', '.join(sorted(missing))}")
        return 1

    # STRICT: only train and val rows are ever passed to a dataset.  Test rows
    # are ignored here and their image paths are never opened.
    train_frame = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    val_frame = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    test_rows = int((frame["split"] == "test").sum())

    if train_frame.empty:
        print("No training rows found in the metadata.")
        return 1
    if val_frame.empty:
        print("No validation rows found in the metadata.")
        return 1

    num_classes = len(config.classes)
    invalid_labels = set(train_frame["class_id"].astype(int)) - set(config.classes)
    if invalid_labels:
        print(f"Unknown class ids in training rows: {sorted(invalid_labels)}")
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Device: {torch.cuda.get_device_name(0)} (AMP enabled)")
    else:
        print("Device: CPU (AMP disabled)")

    print(f"Metadata   : {metadata_path}")
    print(f"Train rows : {len(train_frame)}")
    print(f"Val rows   : {len(val_frame)}")
    print(f"Test rows  : {test_rows} (deliberately ignored)")
    print(f"Classes    : {num_classes}")
    print(f"Class weights: {'inverse_freq' if args.use_class_weights else 'none'}")
    print(f"Seeds      : {args.seeds}")

    results: list[RunResult] = []
    for seed in args.seeds:
        result = train_one_seed(
            seed=seed,
            args=args,
            config=config,
            train_frame=train_frame,
            val_frame=val_frame,
            num_classes=num_classes,
            device=device,
        )
        results.append(result)

        try:
            checkpoint_relative = result.checkpoint_path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        except ValueError:
            checkpoint_relative = str(result.checkpoint_path)

        append_experiment_log(result, args, checkpoint_relative)
        print(
            f"Seed {seed} done: val_acc={result.val_acc:.4f} "
            f"val_macro_f1={result.val_macro_f1:.4f} "
            f"checkpoint={result.checkpoint_path}"
        )

    print_summary(results)
    print(f"\nExperiment log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
