"""Prepare the leak-free train / val / test dataset for Phase 2.

What this script does
---------------------
1. Scans ``data/raw_onedrive/`` and ``data/team_sessions/`` for labelled
   photos (``uncertain_review`` is always ignored).
2. Skips any raw filename that already exists in ``team_sessions`` (the sorter
   writes both copies, so the raw upload copy is a duplicate) and any filename
   containing ``_thumb`` (Telegram thumbnail duplicates).
3. Reads EXIF ``Model`` (fallback ``unknown_phone``) and ``DateTimeOriginal``.
4. Resizes every valid image to at most 512 px on the longest side and writes
   an RGB JPEG (quality 92) to ``data/processed/images/<class>/``.
5. Splits STRICTLY by whole session id / collector.  A single session is never
   divided between train, val and test.
6. Writes ``data/processed/metadata.csv`` and the split summary tables.

Usage:
    python src/prepare_dataset.py
    python src/prepare_dataset.py --test-sessions teymur_session1 \
        --val-sessions ayyoub_val
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from PIL import ExifTags, Image, ImageOps

from waste_config import (
    PROJECT_ROOT,
    WasteClass,
    WasteConfig,
    load_config,
    normalise_folder_name,
)

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - tqdm is in requirements.txt
    def tqdm(iterable, **_kwargs):  # type: ignore[no-redef]
        return iterable


DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw_onedrive"
TEAM_DIR = DATA_DIR / "team_sessions"
PROCESSED_DIR = DATA_DIR / "processed"
IMAGES_DIR = PROCESSED_DIR / "images"
METADATA_PATH = PROCESSED_DIR / "metadata.csv"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
SUMMARY_CSV = LOG_DIR / "split_summary.csv"
SUMMARY_MD = LOG_DIR / "split_summary.md"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_SIDE = 512
JPEG_QUALITY = 92

METADATA_COLUMNS = [
    "image_id",
    "filepath",
    "class_label",
    "class_id",
    "collector",
    "session_id",
    "device",
    "location",
    "lighting",
    "split",
    "capture_time",
]


# ---------------------------------------------------------------------------
# paths / small helpers
# ---------------------------------------------------------------------------
def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).lower()).strip("_") or "unknown"


def iter_image_files(root: Path) -> list[Path]:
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


def is_thumb(path: Path) -> bool:
    return "_thumb" in path.name.lower()


# ---------------------------------------------------------------------------
# source records
# ---------------------------------------------------------------------------
@dataclass
class SourceImage:
    path: Path
    source: str            # "onedrive" | "sessions"
    class_index: int
    class_name: str
    collector: str
    session_id: str


@dataclass
class ProcessedImage:
    image_id: str
    filepath: str
    class_label: str
    class_id: int
    collector: str
    session_id: str
    device: str
    location: str
    lighting: str
    capture_time: str = ""
    split: str = ""

    def as_row(self) -> dict[str, object]:
        return {
            "image_id": self.image_id,
            "filepath": self.filepath,
            "class_label": self.class_label,
            "class_id": self.class_id,
            "collector": self.collector,
            "session_id": self.session_id,
            "device": self.device,
            "location": self.location,
            "lighting": self.lighting,
            "split": self.split,
            "capture_time": self.capture_time,
        }


@dataclass
class ScanStats:
    skipped: Counter = field(default_factory=Counter)
    unmapped_raw_folders: list[str] = field(default_factory=list)


def resolve_class_folder(folder_name: str, config: WasteConfig) -> WasteClass | None:
    """Return the canonical class for a folder, ignoring review/excluded dirs."""
    if config.is_excluded_raw_folder(folder_name):
        return None

    mapped = config.class_for_raw_folder(folder_name)
    if mapped is not None:
        return config.classes_by_name[mapped]

    normalised = normalise_folder_name(folder_name)
    for cls in config.classes.values():
        if normalise_folder_name(cls.name) == normalised:
            return cls
    return None


def collector_from_session_name(folder_name: str) -> str:
    """Parse ``teymur_session1`` -> ``teymur`` and ``ayyoub_val`` -> ``ayyoub``."""
    tokens = [token for token in re.split(r"[^a-z0-9]+", folder_name.lower()) if token]

    # A team-session folder may itself be named "team_a_darya_session1".
    if tokens and tokens[0] == "team":
        tokens = tokens[1:]
        if len(tokens) > 1:
            tokens = tokens[1:]  # drop the single-letter team marker

    for token in tokens:
        if token in {"session", "val", "train", "test"}:
            continue
        if token.isdigit() or re.fullmatch(r"session\d+", token):
            continue
        return token
    return "unknown"


def parse_raw_identity(filename: str, config: WasteConfig) -> tuple[str, str]:
    """Derive (session_id, collector) from a raw OneDrive filename.

    ``team a_darya_paper_001.jpg`` -> (``onedrive_team_a_darya``, ``darya``)
    ``team_k_kirill_Paper_001.jpg`` -> (``onedrive_team_k_kirill``, ``kirill``)
    Anything without a team prefix -> (``onedrive_instructor_seed``,
    ``instructor``).
    """
    stem = Path(filename).stem.lower()
    match = re.match(r"^team[\s_-]+([a-z0-9]+)[\s_-]+([a-z0-9]+)", stem)
    if match:
        team, collector = match.group(1), match.group(2)
        class_words = {
            normalise_folder_name(name) for name in config.classes_by_name
        }
        if (
            normalise_folder_name(collector) not in class_words
            and collector not in {"session", "val", "train", "test"}
        ):
            team_slug = slugify(team)
            collector_slug = slugify(collector)
            return (
                f"onedrive_team_{team_slug}_{collector_slug}",
                collector_slug,
            )
    return "onedrive_instructor_seed", "instructor"


def scan_team_sessions(
    config: WasteConfig,
    stats: ScanStats,
) -> tuple[list[SourceImage], set[str]]:
    records: list[SourceImage] = []
    if not TEAM_DIR.is_dir():
        return records, set()

    # Used to discard the duplicate raw OneDrive copy of every sorter image.
    team_filenames = {path.name.lower() for path in iter_image_files(TEAM_DIR)}

    for session_dir in sorted(TEAM_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not session_dir.is_dir():
            continue

        session_id = slugify(session_dir.name)
        collector = collector_from_session_name(session_dir.name)

        for class_dir in sorted(session_dir.iterdir(), key=lambda p: p.name.lower()):
            if not class_dir.is_dir():
                continue

            waste_class = resolve_class_folder(class_dir.name, config)
            if waste_class is None:
                if config.is_excluded_raw_folder(class_dir.name):
                    stats.skipped["uncertain_review_images"] += len(
                        iter_image_files(class_dir)
                    )
                else:
                    stats.skipped["unknown_session_class_images"] += len(
                        iter_image_files(class_dir)
                    )
                continue

            for path in iter_image_files(class_dir):
                if is_thumb(path):
                    stats.skipped["thumbnail_files"] += 1
                    continue
                records.append(
                    SourceImage(
                        path=path,
                        source="sessions",
                        class_index=int(waste_class.index),
                        class_name=waste_class.name,
                        collector=collector,
                        session_id=session_id,
                    )
                )

    return records, team_filenames


def scan_raw_onedrive(
    config: WasteConfig,
    team_filenames: set[str],
    stats: ScanStats,
) -> list[SourceImage]:
    records: list[SourceImage] = []
    if not RAW_DIR.is_dir():
        return records

    seen_names = set(team_filenames)

    for folder in sorted(RAW_DIR.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir():
            continue

        if config.is_excluded_raw_folder(folder.name):
            stats.skipped["uncertain_review_images"] += len(iter_image_files(folder))
            continue

        waste_class = resolve_class_folder(folder.name, config)
        if waste_class is None:
            stats.unmapped_raw_folders.append(folder.name)
            continue

        for path in iter_image_files(folder):
            if is_thumb(path):
                stats.skipped["thumbnail_files"] += 1
                continue

            lowered = path.name.lower()
            if lowered in seen_names:
                stats.skipped["duplicate_of_team_session"] += 1
                continue
            seen_names.add(lowered)

            session_id, collector = parse_raw_identity(path.name, config)
            records.append(
                SourceImage(
                    path=path,
                    source="onedrive",
                    class_index=int(waste_class.index),
                    class_name=waste_class.name,
                    collector=collector,
                    session_id=session_id,
                )
            )

    return records


# ---------------------------------------------------------------------------
# EXIF + image processing
# ---------------------------------------------------------------------------
def read_exif(image: Image.Image) -> tuple[str, str]:
    """Return (device_model, DateTimeOriginal) with safe fallbacks."""
    device = "unknown_phone"
    capture_time = ""

    try:
        exif = image.getexif()
        for tag_id, value in exif.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag == "Model" and str(value).strip():
                device = str(value).strip()
            elif tag == "DateTime" and not capture_time and str(value).strip():
                capture_time = str(value).strip()

        # DateTimeOriginal lives in the Exif IFD on most phone cameras.
        try:
            exif_ifd = exif.get_ifd(ExifTags.IFD.Exif)
        except Exception:  # noqa: BLE001 - malformed EXIF is common
            exif_ifd = {}
        for tag_id, value in exif_ifd.items():
            tag = ExifTags.TAGS.get(tag_id, str(tag_id))
            if tag == "DateTimeOriginal" and str(value).strip():
                capture_time = str(value).strip()
                break
    except Exception:  # noqa: BLE001 - never fail a whole run on EXIF
        pass

    return device or "unknown_phone", capture_time


def processed_filename(record: SourceImage) -> str:
    source_relative = relative_to_project(record.path)
    digest = hashlib.sha1(source_relative.encode("utf-8")).hexdigest()[:8]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", record.path.stem).strip("._")[:60]
    return f"{record.session_id}__{stem or 'image'}__{digest}.jpg"


def process_images(
    records: list[SourceImage],
    config: WasteConfig,
) -> tuple[list[ProcessedImage], int]:
    processed: list[ProcessedImage] = []
    failures = 0

    with tqdm(total=len(records), desc="Resizing images", unit="img") as progress:
        for record in records:
            destination = (
                IMAGES_DIR / slugify(record.class_name) / processed_filename(record)
            )
            try:
                with Image.open(record.path) as source:
                    device, capture_time = read_exif(source)
                    image = ImageOps.exif_transpose(source)
                    if image.mode in ("RGBA", "LA") or (
                        image.mode == "P" and "transparency" in image.info
                    ):
                        rgba = image.convert("RGBA")
                        background = Image.new("RGB", rgba.size, (255, 255, 255))
                        background.paste(rgba, mask=rgba.split()[-1])
                        image = background
                    else:
                        image = image.convert("RGB")

                    image.thumbnail(
                        (MAX_SIDE, MAX_SIDE), Image.Resampling.LANCZOS
                    )
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    image.save(
                        destination,
                        format="JPEG",
                        quality=JPEG_QUALITY,
                        optimize=True,
                    )
            except Exception as exc:  # noqa: BLE001 - report and continue
                failures += 1
                print(f"\n[skip] {record.path}: {type(exc).__name__}: {exc}")
                progress.update(1)
                continue

            meta = config.session_metadata.get(record.session_id, {})
            processed.append(
                ProcessedImage(
                    image_id=destination.stem,
                    filepath=relative_to_project(destination),
                    class_label=record.class_name,
                    class_id=record.class_index,
                    collector=meta.get("collector", record.collector),
                    session_id=record.session_id,
                    device=meta.get("device", device),
                    location=meta.get("location", "indoor_mixed"),
                    lighting=meta.get("lighting", "mixed"),
                    capture_time=capture_time,
                )
            )
            progress.update(1)

    return processed, failures


# ---------------------------------------------------------------------------
# leak-free split selection
# ---------------------------------------------------------------------------
def choose_splits(
    images: list[ProcessedImage],
    config: WasteConfig,
    test_sessions: list[str],
    val_sessions: list[str],
    val_max_fraction: float,
) -> dict[str, str]:
    """Return session_id -> split, using whole sessions only."""
    session_sizes = Counter(image.session_id for image in images)
    session_classes: dict[str, set[int]] = defaultdict(set)
    for image in images:
        session_classes[image.session_id].add(image.class_id)

    available = set(session_sizes)
    all_classes = {image.class_id for image in images}

    requested_test = [slugify(name) for name in test_sessions]
    requested_val = [slugify(name) for name in val_sessions]

    if set(requested_test) & set(requested_val):
        overlap = sorted(set(requested_test) & set(requested_val))
        raise SystemExit(
            "Test and val session lists overlap: " + ", ".join(overlap)
        )

    test_set = {name for name in requested_test if name in available}
    for name in requested_test:
        if name not in available:
            print(f"[warn] Test session not found in the data: {name}")

    val_set = {
        name
        for name in requested_val
        if name in available and name not in test_set
    }
    for name in requested_val:
        if name not in available:
            print(f"[info] Val session does not exist yet: {name}")

    def covered(sessions: Iterable[str]) -> set[int]:
        result: set[int] = set()
        for session in sessions:
            result |= session_classes[session]
        return result

    missing_val_classes = all_classes - covered(val_set)
    fallback_used = False

    if missing_val_classes:
        # Hold out whole OneDrive collector sessions (prefer the smallest
        # sessions first so the training pool stays as large as possible).
        candidates = [
            session
            for session in available
            if session.startswith("onedrive_")
            and session not in test_set
            and session not in val_set
        ]
        if not candidates:
            candidates = [
                session
                for session in available
                if session not in test_set and session not in val_set
            ]

        candidates.sort(key=lambda session: (session_sizes[session], session))
        budget = max(1, int(round(len(images) * val_max_fraction)))
        current_size = sum(session_sizes[session] for session in val_set)
        missing = set(missing_val_classes)

        for candidate in candidates:
            new_classes = session_classes[candidate] & missing
            if not new_classes:
                continue
            size = session_sizes[candidate]
            if val_set and current_size + size > budget:
                continue

            val_set.add(candidate)
            current_size += size
            missing -= session_classes[candidate]
            fallback_used = True
            print(
                f"[info] Adding whole session {candidate!r} to val "
                f"({size} images, covers {len(new_classes)} missing class(es))"
            )
            if not missing:
                break

    train_set = available - val_set - test_set
    if not train_set:
        raise SystemExit(
            "No training sessions remain after assigning test/val sessions. "
            "Adjust --test-sessions / --val-sessions."
        )
    if not test_set:
        print("[warn] No test sessions matched the available data; test split is empty.")

    if fallback_used:
        print(
            "[warn] Val fallback was used because the configured val session "
            "did not exist or did not cover every class. Whole sessions only."
        )

    # Hard, programmatic leak-free guarantees.
    assert set(train_set) & set(val_set) == set(), "train/val session overlap"
    assert set(train_set) & set(test_set) == set(), "train/test session overlap"
    assert set(val_set) & set(test_set) == set(), "val/test session overlap"

    split_by_session = {session: "train" for session in train_set}
    split_by_session.update({session: "val" for session in val_set})
    split_by_session.update({session: "test" for session in test_set})

    val_missing = sorted(all_classes - covered(val_set))
    test_missing = sorted(all_classes - covered(test_set))
    train_missing = sorted(all_classes - covered(train_set))
    if val_missing or test_missing:
        print("\nWARNING: classes with 0 images in an evaluation split:")
        if val_missing:
            names = ", ".join(config.classes[index].name for index in val_missing)
            print(f"  - val : {names}")
        if test_missing:
            names = ", ".join(config.classes[index].name for index in test_missing)
            print(f"  - test: {names}")
    if train_missing:
        names = ", ".join(config.classes[index].name for index in train_missing)
        print("\nWARNING: classes with 0 training images (cannot be learned):")
        print(f"  - train: {names}")

    print("\nSessions:")
    for name in sorted(train_set):
        print(f"  train | {name:<32} {session_sizes[name]:>4} images")
    for name in sorted(val_set):
        print(f"  val   | {name:<32} {session_sizes[name]:>4} images")
    for name in sorted(test_set):
        print(f"  test  | {name:<32} {session_sizes[name]:>4} images")

    return split_by_session


# ---------------------------------------------------------------------------
# summary + writing
# ---------------------------------------------------------------------------
def build_summary(
    images: list[ProcessedImage],
    config: WasteConfig,
) -> tuple[list[dict[str, object]], int, float]:
    counts: Counter = Counter()
    for image in images:
        counts[(image.class_id, image.split)] += 1

    rows: list[dict[str, object]] = []
    totals: list[int] = []
    for index in sorted(config.classes):
        definition = config.classes[index]
        train = counts[(index, "train")]
        val = counts[(index, "val")]
        test = counts[(index, "test")]
        total = train + val + test
        totals.append(total)
        rows.append(
            {
                "class_id": index,
                "class_name": definition.name,
                "train": train,
                "val": val,
                "test": test,
                "total": total,
            }
        )

    max_total = max(totals) if totals else 0
    for row in rows:
        total = int(row["total"])
        row["imbalance_ratio"] = (
            round(max_total / total, 3) if total else 0.0
        )

    positive = [value for value in totals if value > 0]
    overall_ratio = round(max(positive) / min(positive), 3) if positive else 0.0
    return rows, sum(totals), overall_ratio


def write_metadata(images: list[ProcessedImage]) -> None:
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        images,
        key=lambda image: (
            image.class_id,
            image.session_id,
            image.image_id,
        ),
    )
    with METADATA_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METADATA_COLUMNS)
        writer.writeheader()
        for image in ordered:
            writer.writerow(image.as_row())


def write_summary(
    rows: list[dict[str, object]],
    total_images: int,
    overall_ratio: float,
) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    total_train = sum(int(row["train"]) for row in rows)
    total_val = sum(int(row["val"]) for row in rows)
    total_test = sum(int(row["test"]) for row in rows)

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "class_id",
                "class_name",
                "train",
                "val",
                "test",
                "total",
                "imbalance_ratio",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row["class_id"],
                    row["class_name"],
                    row["train"],
                    row["val"],
                    row["test"],
                    row["total"],
                    row["imbalance_ratio"],
                ]
            )
        writer.writerow(
            ["", "TOTAL", total_train, total_val, total_test, total_images, ""]
        )

    lines = [
        "# Images per Class per Split",
        "",
        "| ID | Class | Train | Val | Test | Total | Imbalance ratio |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['class_id']} | `{row['class_name']}` | {row['train']} | "
            f"{row['val']} | {row['test']} | {row['total']} | "
            f"{row['imbalance_ratio']:.2f}x |"
        )
    lines.append(
        f"| | **TOTAL** | **{total_train}** | **{total_val}** | "
        f"**{total_test}** | **{total_images}** | |"
    )
    lines.extend(
        [
            "",
            f"Overall class imbalance (largest / smallest class): "
            f"**{overall_ratio:.2f}x**.",
            "",
            "The `Imbalance ratio` column is `largest class total / this class total`.",
            "",
        ]
    )
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")

    print("\n## Images per Class per Split")
    # header + separator + per-class rows + TOTAL row
    print("\n".join(lines[2 : 5 + len(rows)]))
    print(f"\nOverall class imbalance (largest / smallest class): {overall_ratio:.2f}x")
    print(f"\nSummary CSV: {SUMMARY_CSV}")
    print(f"Summary MD : {SUMMARY_MD}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resize images and create a leak-free train/val/test split."
    )
    parser.add_argument(
        "--test-sessions",
        nargs="+",
        default=["teymur_session1"],
        help="Whole session ids assigned to test (default: teymur_session1)",
    )
    parser.add_argument(
        "--val-sessions",
        nargs="+",
        default=["ayyoub_val"],
        help="Whole session ids assigned to val (default: ayyoub_val)",
    )
    parser.add_argument(
        "--val-max-fraction",
        type=float,
        default=0.30,
        help=(
            "Maximum fraction of images held out for the val fallback "
            "(default: 0.30)"
        ),
    )
    args = parser.parse_args(argv)
    if not 0.0 < args.val_max_fraction <= 1.0:
        parser.error("--val-max-fraction must be in (0, 1]")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()

    print("Smart Waste-Sorting Assistant - Phase 2 data preparation")
    print(f"Raw OneDrive : {RAW_DIR}")
    print(f"Team sessions: {TEAM_DIR}")
    print(f"Output images: {IMAGES_DIR}")
    print(f"Metadata     : {METADATA_PATH}")
    print()

    stats = ScanStats()
    session_records, team_filenames = scan_team_sessions(config, stats)
    raw_records = scan_raw_onedrive(config, team_filenames, stats)
    source_records = session_records + raw_records

    print(f"Found {len(session_records)} team-session image(s)")
    print(f"Found {len(raw_records)} raw OneDrive image(s) after de-duplication")
    if stats.skipped:
        print("Skipped:")
        for key, count in sorted(stats.skipped.items()):
            print(f"  - {key.replace('_', ' ')}: {count}")
    if stats.unmapped_raw_folders:
        print("Unmapped raw folders (ignored):")
        for folder in stats.unmapped_raw_folders:
            print(f"  - {folder}")

    if not source_records:
        print("\nNo labelled images found. Run the sorter first.")
        return 1

    images, failures = process_images(source_records, config)
    if failures:
        print(f"\n[fail] {failures} image(s) could not be processed.")
    if not images:
        print("No valid images were processed.")
        return 1

    split_by_session = choose_splits(
        images=images,
        config=config,
        test_sessions=args.test_sessions,
        val_sessions=args.val_sessions,
        val_max_fraction=args.val_max_fraction,
    )
    for image in images:
        image.split = split_by_session[image.session_id]

    write_metadata(images)
    rows, total_images, overall_ratio = build_summary(images, config)
    write_summary(rows, total_images, overall_ratio)

    print(f"\nProcessed images: {total_images}")
    print(f"Metadata written: {METADATA_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
