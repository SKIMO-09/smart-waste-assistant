"""Canonical label configuration shared by the data-collection scripts.

`configs/classes.yaml` is the single source of truth.  This module only
normalises it into convenient lookups so that `quick_sorter.py`,
`audit_raw_data.py` and `prepare_dataset.py` cannot drift apart.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "classes.yaml"


def normalise_folder_name(name: str) -> str:
    """Case/punctuation-insensitive key for raw OneDrive folder names.

    OneDrive occasionally HTML-escapes characters (e.g. ``&#x3a;`` for ``:``),
    so entities are decoded before punctuation is stripped.
    """
    name = html.unescape(str(name)).lower()
    return re.sub(r"[^a-z0-9]+", "", name)


@dataclass(frozen=True)
class WasteClass:
    index: int | None
    name: str
    label: str
    key: str
    onedrive_folder: str | None
    is_training: bool
    is_review: bool = False


@dataclass(frozen=True)
class WasteConfig:
    classes: dict[int, WasteClass]      # canonical training classes by index
    review: WasteClass                  # uncertain_review bucket
    raw_folder_map: dict[str, str]      # normalised raw folder -> class name
    excluded_raw_folders: set[str]      # normalised raw folder names
    target_per_class: int
    project_root: Path
    session_metadata: dict[str, dict[str, str]]  # session_id -> metadata overrides

    @property
    def classes_by_name(self) -> dict[str, WasteClass]:
        return {cls.name: cls for cls in self.classes.values()}

    @property
    def key_bindings(self) -> dict[str, WasteClass]:
        bindings = {cls.key: cls for cls in self.classes.values()}
        bindings[self.review.key] = self.review
        return bindings

    @property
    def all_folder_names(self) -> set[str]:
        """Folder names that may hold labelled images (training + review)."""
        return set(self.classes_by_name) | {self.review.name}

    def class_for_raw_folder(self, folder_name: str) -> str | None:
        """Return the canonical class for a raw OneDrive folder, if mapped."""
        return self.raw_folder_map.get(normalise_folder_name(folder_name))

    def is_excluded_raw_folder(self, folder_name: str) -> bool:
        return normalise_folder_name(folder_name) in self.excluded_raw_folders


def load_config(path: Path | str = CONFIG_PATH) -> WasteConfig:
    """Load and validate ``configs/classes.yaml``."""
    import yaml

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Class config not found: {path}")

    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    if not raw.get("classes"):
        raise ValueError(f"{path} does not define any classes")

    classes: dict[int, WasteClass] = {}
    for index, entry in raw["classes"].items():
        classes[int(index)] = WasteClass(
            index=int(index),
            name=str(entry["name"]),
            label=str(entry["label"]),
            key=str(entry["key"]),
            onedrive_folder=entry.get("onedrive_folder"),
            is_training=True,
        )

    review_entry = raw.get("review_class") or {}
    if not review_entry:
        raise ValueError(f"{path} does not define review_class")
    review = WasteClass(
        index=None,
        name=str(review_entry["name"]),
        label=str(review_entry["label"]),
        key=str(review_entry["key"]),
        onedrive_folder=review_entry.get("onedrive_folder"),
        is_training=False,
        is_review=True,
    )

    raw_map: dict[str, str] = {}
    for folder, class_name in (raw.get("raw_folder_map") or {}).items():
        class_name = str(class_name)
        if class_name not in {cls.name for cls in classes.values()}:
            raise ValueError(
                f"raw_folder_map entry {folder!r} points at unknown class {class_name!r}"
            )
        raw_map[normalise_folder_name(folder)] = class_name

    excluded = {
        normalise_folder_name(folder)
        for folder in (raw.get("excluded_raw_folders") or [])
    }

    # The review bucket is excluded from training even if it is missing from
    # the explicit exclusion list.
    excluded.add(normalise_folder_name(review.name))

    session_metadata: dict[str, dict[str, str]] = {}
    for session_id, values in (raw.get("session_metadata") or {}).items():
        if not isinstance(values, dict):
            raise ValueError(
                f"session_metadata[{session_id!r}] must be a mapping of fields"
            )
        session_metadata[str(session_id)] = {
            str(key): str(value)
            for key, value in values.items()
            if value is not None
        }

    return WasteConfig(
        classes=classes,
        review=review,
        raw_folder_map=raw_map,
        excluded_raw_folders=excluded,
        target_per_class=int(raw.get("target_per_class", 150)),
        project_root=PROJECT_ROOT,
        session_metadata=session_metadata,
    )
