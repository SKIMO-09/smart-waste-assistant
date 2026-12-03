"""Audit the raw photo pool before training.

* Counts valid images per canonical class in ``data/raw_onedrive/`` and
  ``data/team_sessions/``.
* Flags corrupted / unreadable files.
* Flags near-duplicates inside each class (perceptual hash, Hamming <= 5).
* Prints a markdown table against the 150-images-per-class target and writes
  ``outputs/logs/raw_data_audit.csv``.

Usage:
    python src/audit_raw_data.py
    python src/audit_raw_data.py --threshold 5
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageOps

from waste_config import PROJECT_ROOT, WasteConfig, load_config

try:
    import imagehash
except ImportError:  # pragma: no cover - friendly message at runtime
    imagehash = None  # type: ignore[assignment]

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements.txt
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable


DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw_onedrive"
TEAM_DIR = DATA_DIR / "team_sessions"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
CSV_PATH = LOG_DIR / "raw_data_audit.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass
class ImageRecord:
    path: Path
    source: str                 # "onedrive" | "sessions"
    class_name: str
    phash: "imagehash.ImageHash | None" = None
    error: str | None = None


@dataclass
class ClassStats:
    name: str
    label: str
    index: int
    records: list[ImageRecord] = field(default_factory=list)
    duplicate_groups: list[list[ImageRecord]] = field(default_factory=list)

    @property
    def valid(self) -> list[ImageRecord]:
        return [record for record in self.records if record.error is None]

    @property
    def corrupt(self) -> list[ImageRecord]:
        return [record for record in self.records if record.error is not None]

    @property
    def raw_count(self) -> int:
        return sum(
            1 for record in self.valid if record.source == "onedrive"
        )

    @property
    def session_count(self) -> int:
        return sum(
            1 for record in self.valid if record.source == "sessions"
        )

    @property
    def duplicate_files(self) -> int:
        return sum(len(group) - 1 for group in self.duplicate_groups)

    @property
    def unique_count(self) -> int:
        return len(self.valid) - self.duplicate_files


def iter_images(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        ),
        key=lambda path: str(path).lower(),
    )


def inspect_image(path: Path) -> tuple["imagehash.ImageHash | None", str | None]:
    """Return (phash, error).  A file is valid only if it fully decodes."""
    if imagehash is None:
        return None, "imagehash is not installed"
    try:
        # verify() catches truncated/corrupt containers cheaply ...
        with Image.open(path) as image:
            image.verify()
        # ... and a second pass proves that all pixel data decodes.
        with Image.open(path) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            digest = imagehash.phash(rgb)
        return digest, None
    except Exception as exc:  # noqa: BLE001 - any decoder failure counts
        return None, f"{type(exc).__name__}: {exc}"


def validate_image(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.convert("RGB").load()
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"


def find_class_in_path(path: Path, team_dir: Path, config: WasteConfig) -> str | None:
    """Find a canonical class or review folder among the path components."""
    try:
        parts = path.relative_to(team_dir).parts
    except ValueError:
        return None

    for part in reversed(parts[:-1]):
        if part in config.classes_by_name:
            return part
        if part == config.review.name:
            return part
    return None


def collect_paths(
    config: WasteConfig,
) -> tuple[
    dict[str, dict[str, list[Path]]],
    list[Path],
    list[str],
    int,
]:
    """Collect image paths per class and per source."""
    sources: dict[str, dict[str, list[Path]]] = {
        name: {"onedrive": [], "sessions": []} for name in config.classes_by_name
    }
    review_paths: list[Path] = []
    unmapped_folders: list[str] = []
    unknown_session_images = 0

    if RAW_DIR.is_dir():
        for folder in sorted(RAW_DIR.iterdir(), key=lambda p: p.name.lower()):
            if not folder.is_dir():
                continue
            if config.is_excluded_raw_folder(folder.name):
                review_paths.extend(iter_images(folder))
                continue
            class_name = config.class_for_raw_folder(folder.name)
            if class_name is None:
                unmapped_folders.append(folder.name)
                continue
            sources[class_name]["onedrive"].extend(iter_images(folder))

    if TEAM_DIR.is_dir():
        for path in iter_images(TEAM_DIR):
            class_name = find_class_in_path(path, TEAM_DIR, config)
            if class_name is None:
                unknown_session_images += 1
                continue
            if class_name == config.review.name:
                review_paths.append(path)
            else:
                sources[class_name]["sessions"].append(path)

    return sources, review_paths, unmapped_folders, unknown_session_images


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def find_near_duplicates(
    records: list[ImageRecord], threshold: int
) -> list[list[ImageRecord]]:
    """Group valid images whose phash Hamming distance is <= threshold."""
    valid = [
        record
        for record in records
        if record.error is None and record.phash is not None
    ]
    if len(valid) < 2:
        return []

    dsu = DisjointSet(len(valid))
    for left in range(len(valid)):
        for right in range(left + 1, len(valid)):
            if valid[left].phash - valid[right].phash <= threshold:
                dsu.union(left, right)

    groups: dict[int, list[ImageRecord]] = defaultdict(list)
    for index, record in enumerate(valid):
        groups[dsu.find(index)].append(record)

    return sorted(
        (group for group in groups.values() if len(group) > 1),
        key=lambda group: (-len(group), str(group[0].path).lower()),
    )


def print_table(stats: list[ClassStats], target: int) -> None:
    print("| # | Class | Bin / description | OneDrive | Sessions | Valid | Unique | Near-dups | Corrupt | Target | Gap |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for item in stats:
        gap = max(0, target - len(item.valid))
        label = item.label.replace("|", "\\|")
        print(
            f"| {item.index} | `{item.name}` | {label} | {item.raw_count} | "
            f"{item.session_count} | {len(item.valid)} | {item.unique_count} | "
            f"{item.duplicate_files} | {len(item.corrupt)} | {target} | {gap} |"
        )

    total_valid = sum(len(item.valid) for item in stats)
    total_unique = sum(item.unique_count for item in stats)
    total_dupes = sum(item.duplicate_files for item in stats)
    total_corrupt = sum(len(item.corrupt) for item in stats)
    total_target = target * len(stats)
    total_gap = sum(max(0, target - len(item.valid)) for item in stats)
    print(
        f"| | **TOTAL** | | | | **{total_valid}** | **{total_unique}** | "
        f"**{total_dupes}** | **{total_corrupt}** | **{total_target}** | "
        f"**{total_gap}** |"
    )


def print_problems(stats: list[ClassStats], max_groups: int = 25) -> None:
    print()
    print("## Corrupted / unreadable files")
    any_corrupt = False
    for item in stats:
        for record in item.corrupt:
            any_corrupt = True
            print(f"- `{item.name}`: {record.path}  ({record.error})")
    if not any_corrupt:
        print("- None found.")

    print()
    print("## Near-duplicate groups (phash Hamming distance <= threshold)")
    any_groups = False
    shown = 0
    for item in stats:
        for group in item.duplicate_groups:
            any_groups = True
            shown += 1
            if shown > max_groups:
                continue
            print(f"- `{item.name}` ({len(group)} files):")
            for record in group[:6]:
                print(f"    - {record.path}")
            if len(group) > 6:
                print(f"    - ... and {len(group) - 6} more")
    if not any_groups:
        print("- None found.")
    elif shown > max_groups:
        print(f"- ... {shown - max_groups} additional group(s) not shown")


def write_csv(stats: list[ClassStats], target: int) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "class_index",
                "class_name",
                "label",
                "raw_onedrive_valid",
                "team_sessions_valid",
                "total_valid",
                "unique_images",
                "near_duplicate_files",
                "corrupted_files",
                "target",
                "gap",
                "corrupted_paths",
            ]
        )
        for item in stats:
            writer.writerow(
                [
                    item.index,
                    item.name,
                    item.label,
                    item.raw_count,
                    item.session_count,
                    len(item.valid),
                    item.unique_count,
                    item.duplicate_files,
                    len(item.corrupt),
                    target,
                    max(0, target - len(item.valid)),
                    " | ".join(str(record.path) for record in item.corrupt),
                ]
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit raw waste photos for completeness and quality."
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=5,
        help="Maximum phash Hamming distance for near-duplicates (default: 5)",
    )
    args = parser.parse_args(argv)
    if not 0 <= args.threshold <= 64:
        parser.error("--threshold must be between 0 and 64")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if imagehash is None:
        print("[FAIL] imagehash is required. Install requirements.txt first.")
        return 1

    config = load_config()
    print("Smart Waste-Sorting Assistant - raw data audit")
    print(f"Raw OneDrive : {RAW_DIR}")
    print(f"Team sessions: {TEAM_DIR}")
    print(f"Target       : {config.target_per_class} images per class")
    print()

    sources, review_paths, unmapped, unknown_session = collect_paths(config)
    total_paths = sum(
        len(paths) for class_sources in sources.values() for paths in class_sources.values()
    )
    if total_paths == 0:
        print("No labelled images found. Add photos and run the sorter first.")
        return 0

    stats: list[ClassStats] = []
    with tqdm(total=total_paths, desc="Hashing images", unit="img") as progress:
        for index in sorted(config.classes):
            definition = config.classes[index]
            item = ClassStats(
                name=definition.name,
                label=definition.label,
                index=index,
            )
            for source, paths in sources[definition.name].items():
                for path in paths:
                    digest, error = inspect_image(path)
                    item.records.append(
                        ImageRecord(
                            path=path,
                            source=source,
                            class_name=definition.name,
                            phash=digest,
                            error=error,
                        )
                    )
                    progress.update(1)
            item.duplicate_groups = find_near_duplicates(
                item.records, args.threshold
            )
            stats.append(item)

    print()
    print_table(stats, config.target_per_class)
    print()
    print_problems(stats)

    if review_paths:
        review_valid = sum(1 for path in review_paths if validate_image(path) is None)
        print()
        print(
            f"## Excluded: uncertain_review -> {review_valid} valid / "
            f"{len(review_paths) - review_valid} corrupt "
            "(not counted for training)"
        )

    if unmapped:
        print()
        print("## Unmapped raw folders (ignored by the audit)")
        for folder in unmapped:
            print(f"- {folder}")

    if unknown_session:
        print()
        print(
            f"## Team-session images outside a known class folder: "
            f"{unknown_session} (ignored)"
        )

    write_csv(stats, config.target_per_class)
    print()
    print(f"CSV written: {CSV_PATH}")

    below_target = [item.name for item in stats if len(item.valid) < config.target_per_class]
    if below_target:
        print("Classes below target: " + ", ".join(below_target))
    else:
        print("All classes meet the target.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
