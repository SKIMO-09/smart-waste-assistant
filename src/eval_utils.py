"""Shared inference helpers for the Phase 4 evaluation and explainability scripts.

The checkpoint formats produced by Phase 2/3 are both supported:

* ``train_baseline.py`` -> ``model_name: SmallWasteCNN``
* ``train_transfer.py`` -> ``arch: resnet18``

All image loading and preprocessing is deterministic.  Evaluation scripts must
never use this module to train; it only builds an inference model and turns a
metadata/stress frame into per-image predictions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from train_baseline import SmallWasteCNN
from waste_config import (
    PROJECT_ROOT,
    WasteClass,
    WasteConfig,
    load_config,
    normalise_folder_name,
)

METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
DEPLOYMENT_PATH = PROJECT_ROOT / "configs" / "deployment.yaml"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
BASELINE_MEAN = (0.5, 0.5, 0.5)
BASELINE_STD = (0.5, 0.5, 0.5)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

METADATA_COLUMNS = ["image_id", "filepath", "class_label", "class_id", "split"]


# ---------------------------------------------------------------------------
# paths / naming
# ---------------------------------------------------------------------------
def resolve_path(value: str | Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def relative_path(value: str | Path) -> str:
    """Return a project-relative POSIX path when possible."""
    path = resolve_path(value)
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "eval"


def ensure_parent(path: str | Path) -> Path:
    path = resolve_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# checkpoint loading
# ---------------------------------------------------------------------------
@dataclass
class InferenceBundle:
    model: nn.Module
    arch: str
    class_names: list[str]
    img_size: int
    checkpoint: dict


def load_checkpoint(checkpoint_path: str | Path) -> dict:
    path = resolve_path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint is not a dictionary: {path}")
    if "state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint has no state_dict: {path}")
    return checkpoint


def normalise_arch(checkpoint: dict) -> str:
    raw = str(checkpoint.get("arch") or checkpoint.get("model_name") or "").strip()
    lowered = raw.lower()
    if lowered.startswith("resnet18"):
        return "resnet18"
    if lowered in {"smallwastecnn", "small_waste_cnn", "baseline_cnn"}:
        return "SmallWasteCNN"
    raise ValueError(
        "Unsupported checkpoint architecture "
        f"{raw!r}; expected resnet18 or SmallWasteCNN"
    )


def class_names_from_checkpoint(
    checkpoint: dict,
    config: WasteConfig | None = None,
) -> list[str]:
    names = checkpoint.get("class_names")
    if names:
        return [str(name) for name in names]

    if config is None:
        config = load_config()
    return [config.classes[index].name for index in sorted(config.classes)]


def load_inference_bundle(
    checkpoint_path: str | Path,
    device: torch.device,
) -> InferenceBundle:
    checkpoint = load_checkpoint(checkpoint_path)
    arch = normalise_arch(checkpoint)
    class_names = class_names_from_checkpoint(checkpoint)
    num_classes = int(checkpoint.get("num_classes") or len(class_names))
    if num_classes != len(class_names):
        raise ValueError(
            f"Checkpoint num_classes={num_classes} but class_names has "
            f"{len(class_names)} entries"
        )

    dropout = float(checkpoint.get("dropout", 0.3))
    img_size = int(checkpoint.get("img_size", 224))

    if arch == "resnet18":
        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    elif arch == "SmallWasteCNN":
        model = SmallWasteCNN(num_classes=num_classes, dropout=dropout)
    else:  # pragma: no cover - normalise_arch already validates
        raise ValueError(f"Unsupported architecture: {arch}")

    state_dict = checkpoint["state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint state_dict must be a dictionary")
    cleaned_state = {
        str(key).removeprefix("module."): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(cleaned_state, strict=True)
    model.to(device)
    model.eval()

    return InferenceBundle(
        model=model,
        arch=arch,
        class_names=class_names,
        img_size=img_size,
        checkpoint=checkpoint,
    )


def gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch == "resnet18":
        return model.layer4[-1]
    if arch == "SmallWasteCNN":
        return model.features[-1][0]
    raise ValueError(f"Unsupported architecture for Grad-CAM: {arch}")


# ---------------------------------------------------------------------------
# inference data
# ---------------------------------------------------------------------------
def inference_transform(arch: str, img_size: int) -> transforms.Compose:
    if arch == "resnet18":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    elif arch == "SmallWasteCNN":
        mean, std = BASELINE_MEAN, BASELINE_STD
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class InferenceDataset(Dataset):
    """Deterministic image/label/index dataset used by all Phase 4 scripts."""

    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.paths = [resolve_path(value) for value in frame["filepath"].tolist()]
        self.labels = [int(value) for value in frame["class_id"].tolist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        with Image.open(self.paths[index]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            tensor = self.transform(image)
        return tensor, self.labels[index], index


def predict_frame(
    bundle: InferenceBundle,
    frame: pd.DataFrame,
    device: torch.device,
    *,
    batch_size: int = 32,
    num_workers: int = 0,
) -> pd.DataFrame:
    """Return one prediction row per input frame row, in frame order."""
    if frame.empty:
        raise ValueError("Cannot predict on an empty frame")

    transform = inference_transform(bundle.arch, bundle.img_size)
    dataset = InferenceDataset(frame, transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )

    use_amp = device.type == "cuda" and torch.cuda.is_available()
    image_ids = (
        frame["image_id"].astype(str).tolist()
        if "image_id" in frame.columns
        else [Path(str(value)).stem for value in frame["filepath"].tolist()]
    )
    filepaths = frame["filepath"].astype(str).tolist()
    rows: list[dict[str, object]] = []

    with torch.no_grad():
        for images, targets, indices in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = bundle.model(images)
            probabilities = torch.softmax(logits.float(), dim=1)
            k = min(2, probabilities.shape[1])
            top_probs, top_ids = torch.topk(probabilities, k=k, dim=1)

            top_probs = top_probs.cpu().numpy()
            top_ids = top_ids.cpu().numpy()
            targets = targets.cpu().numpy()
            indices = indices.cpu().numpy()

            for row_offset, frame_index in enumerate(indices.tolist()):
                true_id = int(targets[row_offset])
                pred_id = int(top_ids[row_offset, 0])
                top2_id = int(top_ids[row_offset, 1]) if k > 1 else -1
                top2_conf = float(top_probs[row_offset, 1]) if k > 1 else 0.0
                rows.append(
                    {
                        "image_id": image_ids[frame_index],
                        "filepath": filepaths[frame_index],
                        "true_id": true_id,
                        "true_label": bundle.class_names[true_id],
                        "pred_id": pred_id,
                        "pred_label": bundle.class_names[pred_id],
                        "pred_confidence": float(top_probs[row_offset, 0]),
                        "top2_id": top2_id,
                        "top2_label": (
                            bundle.class_names[top2_id] if top2_id >= 0 else ""
                        ),
                        "top2_conf": top2_conf,
                        "correct": true_id == pred_id,
                    }
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# metadata / stress set discovery
# ---------------------------------------------------------------------------
def load_split_frame(
    split: str,
    metadata_path: str | Path = METADATA_PATH,
) -> pd.DataFrame:
    path = resolve_path(metadata_path)
    if not path.exists():
        raise FileNotFoundError(f"Metadata not found: {path}")

    frame = pd.read_csv(path)
    missing = set(METADATA_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            "Metadata is missing columns: " + ", ".join(sorted(missing))
        )

    subset = frame.loc[frame["split"] == split].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No rows found for split={split!r} in {path}")
    return subset


def _resolve_stress_class(
    folder_name: str,
    config: WasteConfig,
) -> WasteClass | None:
    mapped = config.class_for_raw_folder(folder_name)
    if mapped is not None:
        return config.classes_by_name[mapped]

    normalised = normalise_folder_name(folder_name)
    for waste_class in config.classes.values():
        if normalise_folder_name(waste_class.name) == normalised:
            return waste_class
    return None


def load_stress_frame(
    stress_dir: str | Path,
    config: WasteConfig | None = None,
) -> pd.DataFrame:
    """Read a hard-condition stress set laid out as ``<class>/<images>``."""
    root = resolve_path(stress_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Stress directory not found: {root}")

    if config is None:
        config = load_config()

    rows: list[dict[str, object]] = []
    recognised_classes = ", ".join(
        waste_class.name for waste_class in config.classes.values()
    )

    for class_dir in sorted(
        (path for path in root.iterdir() if path.is_dir()),
        key=lambda path: path.name.lower(),
    ):
        files = [
            path
            for path in sorted(class_dir.rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not files:
            continue

        waste_class = _resolve_stress_class(class_dir.name, config)
        if waste_class is None:
            raise ValueError(
                f"Unrecognised stress-set class folder {class_dir.name!r}. "
                f"Expected one of: {recognised_classes}"
            )

        for path in files:
            relative = path.relative_to(root).as_posix()
            rows.append(
                {
                    "image_id": relative,
                    "filepath": relative_path(path),
                    "class_label": waste_class.name,
                    "class_id": int(waste_class.index),
                    "split": "stress",
                    "session_id": root.name,
                }
            )

    if not rows:
        raise ValueError(
            f"No images found in stress set {root}. Expected class subfolders."
        )

    frame = pd.DataFrame(rows)
    return frame.sort_values(["class_id", "image_id"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# deployment config
# ---------------------------------------------------------------------------
def load_deployment_config(path: str | Path = DEPLOYMENT_PATH) -> dict | None:
    config_path = resolve_path(path)
    if not config_path.exists():
        return None

    import yaml

    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Deployment config is not a mapping: {config_path}")
    return data


# ---------------------------------------------------------------------------
# shared metric helpers
# ---------------------------------------------------------------------------
def normalise_error_cause(value: object) -> str:
    try:
        if pd.isna(value):
            return "uncategorized"
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text or "uncategorized"
