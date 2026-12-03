"""Phase 3 transfer learning on the leak-free train/val split.

The backbone is an ImageNet-pretrained ``resnet18`` with a new
``Dropout -> Linear(512, num_classes)`` head.  Two transfer stages are
supported:

* ``frozen``          - train only the new classifier head.
* ``partial_finetune`` - train ``layer4`` (at ``lr * 0.1``) and the head
                         (at ``lr``); conv1/bn1/layer1/layer2/layer3 remain
                         frozen.

Training reads ``data/processed/metadata.csv`` and uses ONLY ``train`` rows for
optimisation and ONLY ``val`` rows for model selection.  The ``test`` split is
never loaded or opened.

Usage:
    python src/train_transfer.py --stage frozen --seeds 42
    python src/train_transfer.py --stage partial_finetune \
        --seeds 42 123 999 --epochs 20 --use-class-weights

Every run is appended to ``outputs/logs/experiment_log.csv`` with the same
schema as ``src/train_baseline.py``.  The best checkpoint per run (by
validation macro-F1) is written to ``models/{run_id}.pt``.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import random
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from train_baseline import EXPERIMENT_COLUMNS
from waste_config import PROJECT_ROOT, WasteConfig, load_config

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements.txt
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable


METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
MODELS_DIR = PROJECT_ROOT / "models"
LOG_PATH = PROJECT_ROOT / "outputs" / "logs" / "experiment_log.csv"

ARCH = "resnet18"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# config / paths / seeding
# ---------------------------------------------------------------------------
def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "run"


def resolve_path(value: str | Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id: int) -> None:
    """Seed Python/numpy RNGs inside DataLoader workers.

    torchvision transforms use torch's RNG (already seeded by DataLoader), but
    Albumentations uses ``random`` and ``numpy.random``.  Seeding both from the
    worker's torch seed keeps the strong-augmentation pipeline reproducible.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def amp_context(use_amp: bool):
    if use_amp:
        return torch.amp.autocast("cuda", enabled=True)
    return contextlib.nullcontext()


def autocast_enabled(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available()


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------
def load_train_val_frames(
    metadata_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Load metadata and return (train, val, number_of_test_rows_ignored)."""
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    frame = pd.read_csv(metadata_path)
    required = {"filepath", "class_label", "class_id", "split"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(
            f"Metadata is missing columns: {', '.join(sorted(missing))}"
        )

    # STRICT: only train/val rows are ever passed to a Dataset.  Test rows
    # are counted for transparency but their image paths are never opened.
    train_frame = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    val_frame = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    test_rows = int((frame["split"] == "test").sum())

    if train_frame.empty:
        raise ValueError("No training rows found in the metadata.")
    if val_frame.empty:
        raise ValueError("No validation rows found in the metadata.")
    return train_frame, val_frame, test_rows


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
def set_requires_grad(model: nn.Module, stage: str) -> None:
    for name, parameter in model.named_parameters():
        if stage == "frozen":
            parameter.requires_grad = name.startswith("fc.")
        elif stage == "partial_finetune":
            parameter.requires_grad = name.startswith("layer4.") or name.startswith(
                "fc."
            )
        else:
            raise ValueError(f"Unknown transfer stage: {stage}")


def build_model(
    num_classes: int,
    dropout: float,
    stage: str,
    pretrained: bool = True,
) -> nn.Module:
    """Build resnet18 with ``Dropout -> Linear(512, num_classes)`` head."""
    weights = "DEFAULT" if pretrained else None
    model = models.resnet18(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    set_requires_grad(model, stage)
    return model


def set_train_mode(model: nn.Module, stage: str) -> None:
    """Set train mode while keeping frozen BatchNorm statistics fixed."""
    model.train()
    if stage == "frozen":
        frozen_modules = (
            model.conv1,
            model.bn1,
            model.layer1,
            model.layer2,
            model.layer3,
            model.layer4,
        )
    elif stage == "partial_finetune":
        frozen_modules = (
            model.conv1,
            model.bn1,
            model.layer1,
            model.layer2,
            model.layer3,
        )
    else:
        raise ValueError(f"Unknown transfer stage: {stage}")

    for module in frozen_modules:
        module.eval()


# ---------------------------------------------------------------------------
# augmentation / dataset
# ---------------------------------------------------------------------------
def basic_transform(img_size: int, train: bool) -> transforms.Compose:
    operations: list[object] = [transforms.Resize((img_size, img_size))]
    if train:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(operations)


def strong_transform(img_size: int) -> A.Compose:
    """Albumentations pipeline for varied lighting, angles and distances."""
    return A.Compose(
        [
            A.RandomResizedCrop(
                size=(img_size, img_size),
                scale=(0.60, 1.0),
                ratio=(0.75, 1.3333),
                p=1.0,
            ),
            # Albumentations 2.x calls this HorizontalFlip (50% probability).
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.10,
                scale_limit=0.15,
                rotate_limit=20,
                p=0.5,
            ),
            A.ColorJitter(
                brightness=0.30,
                contrast=0.30,
                saturation=0.30,
                hue=0.05,
                p=0.7,
            ),
            A.RandomBrightnessContrast(
                brightness_limit=0.25,
                contrast_limit=0.25,
                p=0.5,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            A.ToTensorV2(),
        ]
    )


class TransferImageDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        img_size: int,
        train: bool,
        aug_strategy: str,
    ) -> None:
        self.paths = [resolve_path(value) for value in frame["filepath"].tolist()]
        self.labels = [int(value) for value in frame["class_id"].tolist()]
        self.use_albumentations = train and aug_strategy == "strong"
        self.albumentations = (
            strong_transform(img_size) if self.use_albumentations else None
        )
        self.torch_transform = (
            None
            if self.use_albumentations
            else basic_transform(img_size, train=train)
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if self.albumentations is not None:
                tensor = self.albumentations(image=np.array(image))["image"]
            else:
                assert self.torch_transform is not None
                tensor = self.torch_transform(image)
        return tensor, self.labels[index]


# ---------------------------------------------------------------------------
# loss / metrics
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------
@dataclass
class RunResult:
    run_id: str
    seed: int
    stage: str
    aug_strategy: str
    dropout: float
    weight_decay: float
    lr_schedule: str
    ablation_name: str
    use_class_weights: bool
    epochs: int
    img_size: int
    lr: float
    best_epoch: int
    val_acc: float
    val_macro_f1: float
    val_loss: float
    train_time_sec: float
    checkpoint_path: Path


def make_run_id(args: argparse.Namespace, seed: int) -> str:
    now = datetime.now()
    return (
        f"{ARCH}_{args.stage}_{args.aug_strategy}_{args.lr_schedule}_"
        f"{slugify(args.ablation_name)}_s{seed}_"
        f"{now.strftime('%Y%m%d_%H%M%S_%f')}"
    )


def build_optimizer(
    model: nn.Module,
    args: argparse.Namespace,
) -> torch.optim.AdamW:
    fc_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if name.startswith("fc.") and parameter.requires_grad
    ]
    if args.stage == "frozen":
        parameter_groups = [{"params": fc_parameters, "lr": args.lr}]
    elif args.stage == "partial_finetune":
        layer4_parameters = [
            parameter
            for name, parameter in model.named_parameters()
            if name.startswith("layer4.") and parameter.requires_grad
        ]
        parameter_groups = [
            {"params": layer4_parameters, "lr": args.lr * 0.1},
            {"params": fc_parameters, "lr": args.lr},
        ]
    else:
        raise ValueError(f"Unknown transfer stage: {args.stage}")

    return torch.optim.AdamW(
        parameter_groups,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def train_one_seed(
    seed: int,
    args: argparse.Namespace,
    config: WasteConfig,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    num_classes: int,
    device: torch.device,
    models_dir: Path,
) -> RunResult:
    set_deterministic_seed(seed)
    run_id = make_run_id(args, seed)

    train_dataset = TransferImageDataset(
        train_frame,
        img_size=args.img_size,
        train=True,
        aug_strategy=args.aug_strategy,
    )
    val_dataset = TransferImageDataset(
        val_frame,
        img_size=args.img_size,
        train=False,
        aug_strategy="basic",
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        # Persistent workers avoid re-spawning Python processes on every epoch
        # on Windows.  With num_workers=0 PyTorch requires this to be False.
        "persistent_workers": args.num_workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    model = build_model(
        num_classes=num_classes,
        dropout=args.dropout,
        stage=args.stage,
        pretrained=True,
    ).to(device)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    optimizer = build_optimizer(model, args)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=0.0,
        )
        if args.lr_schedule == "cosine"
        else None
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

    checkpoint_path = models_dir / f"{run_id}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_f1 = -1.0
    best_loss = float("inf")
    best_epoch = 0
    best_metrics = (0.0, -1.0, float("inf"))

    print(f"\n--- {run_id} ---")
    print(
        f"stage={args.stage} aug={args.aug_strategy} "
        f"dropout={args.dropout} wd={args.weight_decay} "
        f"schedule={args.lr_schedule} seed={seed}"
    )
    print(
        f"train={len(train_dataset)} val={len(val_dataset)} "
        f"device={device.type} amp={use_amp} "
        f"trainable_params={trainable_parameters:,} "
        f"class_weights={'inverse_freq' if args.use_class_weights else 'none'}"
    )

    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        set_train_mode(model, args.stage)
        running_loss = 0.0
        seen = 0

        for images, targets in tqdm(
            train_loader,
            desc=f"{args.stage} s{seed} epoch {epoch:02d}/{args.epochs}",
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

        if scheduler is not None:
            scheduler.step()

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
                    "arch": ARCH,
                    "run_id": run_id,
                    "state_dict": model.state_dict(),
                    "num_classes": num_classes,
                    "class_names": [
                        config.classes[index].name
                        for index in sorted(config.classes)
                    ],
                    "stage": args.stage,
                    "img_size": args.img_size,
                    "dropout": args.dropout,
                    "aug_strategy": args.aug_strategy,
                    "lr_schedule": args.lr_schedule,
                    "weight_decay": args.weight_decay,
                    "use_class_weights": args.use_class_weights,
                    "ablation_name": args.ablation_name,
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
        run_id=run_id,
        seed=seed,
        stage=args.stage,
        aug_strategy=args.aug_strategy,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        lr_schedule=args.lr_schedule,
        ablation_name=args.ablation_name,
        use_class_weights=args.use_class_weights,
        epochs=args.epochs,
        img_size=args.img_size,
        lr=args.lr,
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
    log_path: Path = LOG_PATH,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log_path.exists() or log_path.stat().st_size == 0

    if not is_new:
        with log_path.open("r", newline="", encoding="utf-8") as handle:
            existing_header = handle.readline().strip().split(",")
        if existing_header != EXPERIMENT_COLUMNS:
            raise SystemExit(
                f"Existing experiment log has an unexpected header:\n{log_path}\n"
                f"Expected: {EXPERIMENT_COLUMNS}\nFound: {existing_header}"
            )

    now = datetime.now()
    timestamp = now.isoformat(timespec="seconds")
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPERIMENT_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp": timestamp,
                "run_id": result.run_id,
                "model_name": ARCH,
                "stage": result.stage,
                "ablation": result.ablation_name,
                "seed": result.seed,
                "epochs": result.epochs,
                "img_size": result.img_size,
                "lr": result.lr,
                "weight_decay": result.weight_decay,
                "dropout": result.dropout,
                "class_weights": (
                    "inverse_freq" if result.use_class_weights else "none"
                ),
                "val_acc": f"{result.val_acc:.6f}",
                "val_macro_f1": f"{result.val_macro_f1:.6f}",
                "val_loss": f"{result.val_loss:.6f}",
                "train_time_sec": f"{result.train_time_sec:.2f}",
                "checkpoint_path": checkpoint_relative,
            }
        )


def print_summary(results: list[RunResult]) -> None:
    print("\n## Transfer learning - per run")
    print(
        "| Run ID | Stage | Aug | Dropout | WD | Schedule | Seed | "
        "Best epoch | Val Acc | Val Macro-F1 | Val Loss | Time (s) |"
    )
    print(
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"
    )
    for result in results:
        print(
            f"| `{result.run_id}` | {result.stage} | {result.aug_strategy} | "
            f"{result.dropout:.2f} | {result.weight_decay:.0e} | "
            f"{result.lr_schedule} | {result.seed} | {result.best_epoch} | "
            f"{result.val_acc:.4f} | {result.val_macro_f1:.4f} | "
            f"{result.val_loss:.4f} | {result.train_time_sec:.1f} |"
        )

    def stats(values: list[float]) -> tuple[float, float]:
        array = np.asarray(values, dtype=np.float64)
        return float(array.mean()), float(array.std(ddof=0))

    acc_mean, acc_std = stats([result.val_acc for result in results])
    f1_mean, f1_std = stats([result.val_macro_f1 for result in results])
    loss_mean, loss_std = stats([result.val_loss for result in results])
    time_mean, time_std = stats([result.train_time_sec for result in results])

    print("\n## Mean ± Std across seeds")
    print("| Metric | Mean ± Std |")
    print("|---|---:|")
    print(f"| Val Accuracy | {acc_mean:.4f} ± {acc_std:.4f} |")
    print(f"| Val Macro-F1 | {f1_mean:.4f} ± {f1_std:.4f} |")
    print(f"| Val Loss | {loss_mean:.4f} ± {loss_std:.4f} |")
    print(f"| Train Time (s) | {time_mean:.1f} ± {time_std:.1f} |")

    best = max(results, key=lambda result: result.val_macro_f1)
    print(
        f"\nBest run: {best.run_id} "
        f"(seed={best.seed}, val_macro_f1={best.val_macro_f1:.4f}, "
        f"checkpoint={best.checkpoint_path})"
    )


def run_experiment(
    args: argparse.Namespace,
    config: WasteConfig,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    num_classes: int,
    device: torch.device,
    models_dir: Path,
) -> list[RunResult]:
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
            models_dir=models_dir,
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
            f"Run {result.run_id} done: val_acc={result.val_acc:.4f} "
            f"val_macro_f1={result.val_macro_f1:.4f} "
            f"checkpoint={result.checkpoint_path}"
        )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an ImageNet-pretrained resnet18 on the waste split."
    )
    parser.add_argument(
        "--stage",
        choices=["frozen", "partial_finetune"],
        default="partial_finetune",
        help="Transfer stage (default: partial_finetune)",
    )
    parser.add_argument(
        "--aug-strategy",
        choices=["basic", "strong"],
        default="strong",
        help="Train-time augmentation pipeline (default: strong)",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument(
        "--lr-schedule",
        choices=["constant", "cosine"],
        default="cosine",
        help="Learning-rate schedule (default: cosine)",
    )
    parser.add_argument(
        "--use-class-weights",
        dest="use_class_weights",
        action="store_true",
        default=True,
        help="Use inverse-frequency class weights (default: enabled)",
    )
    parser.add_argument(
        "--no-class-weights",
        dest="use_class_weights",
        action="store_false",
        help="Disable inverse-frequency class weights",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42],
        help="Random seeds to train (default: 42)",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument(
        "--ablation-name",
        default="reference",
        help="Tag written to the experiment log's ablation column",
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
    if not 0.0 <= args.dropout <= 1.0:
        parser.error("--dropout must be in [0, 1]")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be >= 0")
    if args.lr <= 0.0:
        parser.error("--lr must be positive")
    if not args.seeds:
        parser.error("--seeds must contain at least one seed")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()
    models_dir = resolve_path(args.models_dir)
    metadata_path = resolve_path(args.metadata)

    try:
        train_frame, val_frame, test_rows = load_train_val_frames(metadata_path)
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
    if device.type == "cuda":
        print(f"Device: {torch.cuda.get_device_name(0)} (AMP enabled)")
    else:
        print("Device: CPU (AMP disabled)")

    print(f"Metadata   : {metadata_path}")
    print(f"Train rows : {len(train_frame)}")
    print(f"Val rows   : {len(val_frame)}")
    print(f"Test rows  : {test_rows} (deliberately ignored)")
    print(f"Classes    : {num_classes}")
    print(f"Stage      : {args.stage}")
    print(f"Augment    : {args.aug_strategy}")
    print(
        f"Dropout    : {args.dropout} | Weight decay: {args.weight_decay} | "
        f"Schedule: {args.lr_schedule}"
    )
    print(
        f"Class weights: "
        f"{'inverse_freq' if args.use_class_weights else 'none'} | "
        f"Seeds: {args.seeds}"
    )

    results = run_experiment(
        args=args,
        config=config,
        train_frame=train_frame,
        val_frame=val_frame,
        num_classes=num_classes,
        device=device,
        models_dir=models_dir,
    )
    print_summary(results)
    print(f"\nExperiment log: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
