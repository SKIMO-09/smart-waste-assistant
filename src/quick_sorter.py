"""One-keystroke photo sorter for the Smart Waste-Sorting Assistant.

Run:
    python src/quick_sorter.py --collector teymur
    python src/quick_sorter.py --input data/photos --collector darya

Keys:
    1..8   label as paper / plastic / metal / glass / ewaste / organic /
           municipal / other_reject
    9      uncertain_review (manual review, never used for training)
    0/Del  discard (moved to data/discarded/)
    Bksp   undo the last action (saved copies removed, original restored)
    Esc    quit

Every accepted photo is copied (RGB JPEG, quality 95) to:
    data/onedrive_upload_ready/<OneDrive folder>/      (keys 1-7 and 9)
    data/team_sessions/<collector>_session1/<class>/   (keys 1-8)
and the original is moved to data/inbox_processed/<collector>/ so that
closing the window midway never loses progress.
"""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageTk
import tkinter as tk
from tkinter import messagebox

from waste_config import PROJECT_ROOT, WasteClass, load_config

DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_INPUT = DATA_DIR / "photos"
INBOX_DIR = DATA_DIR / "inbox_processed"
DISCARD_DIR = DATA_DIR / "discarded"
UPLOAD_DIR = DATA_DIR / "onedrive_upload_ready"
SESSIONS_DIR = DATA_DIR / "team_sessions"
LOG_PATH = SESSIONS_DIR / "sorting_log.csv"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
PREVIEW_SIZE = (860, 456)

LOG_HEADER = ["filename", "original_file", "collector", "class_label", "timestamp"]


def safe_name(value: str) -> str:
    """Make a value safe for Windows file/folder names."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return cleaned or "collector"


def unique_path(path: Path) -> Path:
    """Return ``path`` or the first free ``name_2.ext`` / ``name_3.ext`` ..."""
    if not path.exists():
        return path
    for counter in range(2, 10_000):
        candidate = path.with_name(f"{path.stem}_{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find a free filename for {path}")


def load_rgb(path: Path) -> Image.Image:
    """Open an image, honour EXIF rotation and flatten transparency to white."""
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            return background
        return image.convert("RGB")


def save_jpeg(image: Image.Image, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(
        destination,
        format="JPEG",
        quality=95,
        optimize=True,
        progressive=True,
    )


def find_images(root: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTS
            # Telegram/OneDrive thumbnail duplicates must never enter the queue.
            and "_thumb" not in path.name.lower()
        ),
        key=lambda path: str(path).lower(),
    )


def next_serial(collector: str, class_name: str, folders: list[Path]) -> int:
    """Next free 3-digit serial, considering every destination folder."""
    pattern = re.compile(
        rf"^team_ayyoub_{re.escape(collector)}_{re.escape(class_name)}_(\d+)\.jpg$",
        re.IGNORECASE,
    )
    highest = 0
    for folder in folders:
        if not folder.is_dir():
            continue
        for item in folder.iterdir():
            match = pattern.match(item.name)
            if match:
                highest = max(highest, int(match.group(1)))

    serial = highest + 1
    while serial < 1000 and any(
        (folder / f"team_ayyoub_{collector}_{class_name}_{serial:03d}.jpg").exists()
        for folder in folders
    ):
        serial += 1
    if serial > 999:
        raise RuntimeError(
            f"Serial space exhausted for {class_name!r} (more than 999 images)"
        )
    return serial


def append_log(
    filename: str,
    original: Path,
    collector: str,
    class_label: str,
) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
    with LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(LOG_HEADER)
        writer.writerow(
            [
                filename,
                relative_to_project(original),
                collector,
                class_label,
                datetime.now().isoformat(timespec="seconds"),
            ]
        )


def remove_last_log_row(filename: str) -> None:
    """Drop the newest log row for ``filename`` (used by undo)."""
    if not LOG_PATH.exists():
        return
    lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    for index in range(len(lines) - 1, 0, -1):
        try:
            row = next(csv.reader([lines[index]]))
        except (csv.Error, StopIteration):
            continue
        if row and row[0] == filename:
            del lines[index]
            break
    LOG_PATH.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def relative_to_project(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


class QuickSorter:
    def __init__(
        self,
        root: tk.Tk,
        images: list[Path],
        collector: str,
        bindings: dict[str, WasteClass],
        target_per_class: int,
    ) -> None:
        self.root = root
        self.images = images
        self.collector = collector
        self.bindings = bindings
        self.target_per_class = target_per_class
        self.index = 0
        self.history: list[dict[str, Any]] = []
        self.saved_counts: dict[str, int] = {}
        self.discarded = 0
        self._photo: ImageTk.PhotoImage | None = None
        self._last_key = ""
        self._last_key_time = 0.0

        self.collector_slug = safe_name(collector)

        root.title(f"Smart Waste Sorter - {collector}")
        root.geometry("900x700")
        root.minsize(760, 620)
        root.configure(bg="#10151b")
        root.bind("<KeyPress>", self.on_key)

        self._build_ui()
        self.render()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg="#10151b")
        header.pack(fill="x", padx=14, pady=(12, 6))

        self.progress_var = tk.StringVar()
        tk.Label(
            header,
            textvariable=self.progress_var,
            bg="#10151b",
            fg="#e6edf3",
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left")

        self.name_var = tk.StringVar()
        tk.Label(
            header,
            textvariable=self.name_var,
            bg="#10151b",
            fg="#8b949e",
            font=("Consolas", 10),
        ).pack(side="right")

        self.image_label = tk.Label(
            self.root,
            bg="#05080b",
            fg="#ff7b72",
            font=("Segoe UI", 12),
            wraplength=820,
            justify="center",
        )
        self.image_label.pack(fill="both", expand=True, padx=14)

        self.status_var = tk.StringVar()
        tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#10151b",
            fg="#7ee787",
            font=("Consolas", 9),
            anchor="w",
        ).pack(fill="x", padx=14, pady=(6, 2))

        legend = tk.Frame(self.root, bg="#161d26", padx=12, pady=8)
        legend.pack(fill="x", padx=14, pady=(2, 12))

        ordered = sorted(self.bindings.values(), key=lambda cls: int(cls.key))
        split = 4
        for column, chunk in enumerate((ordered[:split], ordered[split:])):
            box = tk.Frame(legend, bg="#161d26")
            box.grid(row=0, column=column, sticky="nw", padx=(0, 20))
            for cls in chunk:
                text = f"[{cls.key}]  {cls.name:<14} {cls.label}"
                tk.Label(
                    box,
                    text=text,
                    bg="#161d26",
                    fg="#d8dee6",
                    font=("Consolas", 8),
                    anchor="w",
                    justify="left",
                ).pack(anchor="w")

        controls = (
            "[0]/[Del]  discard (move to data/discarded)     "
            "[Backspace]  undo last     [Esc]  quit"
        )
        tk.Label(
            legend,
            text=controls,
            bg="#161d26",
            fg="#ffa657",
            font=("Consolas", 8),
            anchor="w",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))

        tk.Label(
            legend,
            text=(
                "1-7 + 9: upload copy + session copy;  8: local only.  "
                f"Target ~{self.target_per_class} images/class."
            ),
            bg="#161d26",
            fg="#8b949e",
            font=("Consolas", 8),
            anchor="w",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))

    # -------------------------------------------------------------- rendering
    def render(self) -> None:
        total = len(self.images)
        if self.index >= total:
            summary = self._summary()
            self.progress_var.set(f"Done - {total} / {total}")
            self.name_var.set("")
            self.status_var.set(summary.replace("\n", "   |   "))
            self.image_label.configure(
                image="",
                text=(
                    "All photos in this queue have been processed.\n\n"
                    f"{summary}\n\nClose the window (Esc) when you are finished."
                ),
                fg="#7ee787",
            )
            print(summary)
            return

        image_path = self.images[self.index]
        self.progress_var.set(f"Image {self.index + 1} / {total}")
        self.name_var.set(image_path.name)
        self.status_var.set(
            f"Saved this session: {sum(self.saved_counts.values())}   "
            f"Discarded: {self.discarded}   "
            f"Pending: {total - self.index}"
        )

        try:
            preview = load_rgb(image_path)
            preview.thumbnail(PREVIEW_SIZE, Image.Resampling.LANCZOS)
            self._photo = ImageTk.PhotoImage(preview)
            self.image_label.configure(image=self._photo, text="")
        except Exception as exc:  # noqa: BLE001 - show any decoder failure
            self._photo = None
            self.image_label.configure(
                image="",
                text=(
                    f"Cannot preview this file:\n{image_path.name}\n\n{exc}\n\n"
                    "Press 0 to discard it, or Backspace to undo the previous photo."
                ),
                fg="#ff7b72",
            )

    def _summary(self) -> str:
        if not self.saved_counts and not self.discarded:
            return "No labels were saved in this session."
        parts = [
            f"{self.bindings[key].name}: {count}"
            for key, count in sorted(
                self.saved_counts.items(),
                key=lambda item: int(self.bindings[item[0]].key),
            )
        ]
        parts.append(f"discarded: {self.discarded}")
        return f"Session totals -> {', '.join(parts)}"

    # --------------------------------------------------------------- actions
    def on_key(self, event: tk.Event) -> None:
        key = event.keysym

        if key == "Escape":
            self.root.destroy()
            return

        now = time.monotonic()
        if key == self._last_key and now - self._last_key_time < 0.12:
            return  # guard against key auto-repeat
        self._last_key, self._last_key_time = key, now

        if key == "BackSpace":
            self.undo()
            return

        if self.index >= len(self.images):
            return

        if key == "Delete" or event.char == "0":
            self.discard()
            return
        if event.char in self.bindings:
            self.classify(self.bindings[event.char])

    def classify(self, cls: WasteClass) -> None:
        if self.index >= len(self.images):
            return
        source = self.images[self.index]

        upload_folder = (
            UPLOAD_DIR / cls.onedrive_folder if cls.onedrive_folder else None
        )
        session_folder = (
            SESSIONS_DIR / f"{self.collector_slug}_session1" / cls.name
            if cls.is_training
            else None
        )
        destinations = [
            folder for folder in (upload_folder, session_folder) if folder is not None
        ]
        if not destinations:
            messagebox.showerror("No destination", f"No folders configured for {cls.name}")
            return

        serial = next_serial(self.collector_slug, cls.name, destinations)
        filename = f"team_ayyoub_{self.collector_slug}_{cls.name}_{serial:03d}.jpg"

        saved: list[Path] = []
        processed_path: Path | None = None
        try:
            rgb = load_rgb(source)
            for folder in destinations:
                destination = folder / filename
                save_jpeg(rgb, destination)
                saved.append(destination)

            inbox_folder = INBOX_DIR / self.collector_slug
            processed_path = unique_path(inbox_folder / source.name)
            processed_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(processed_path))

            append_log(filename, source, self.collector, cls.name)
        except Exception as exc:  # noqa: BLE001 - report and stay on the image
            for path in saved:
                path.unlink(missing_ok=True)
            if processed_path and processed_path.exists():
                shutil.move(str(processed_path), str(source))
            messagebox.showerror("Could not save photo", f"{source.name}\n\n{exc}")
            return

        self.history.append(
            {
                "kind": "save",
                "filename": filename,
                "original": source,
                "processed": processed_path,
                "saved": saved,
                "class_key": cls.key,
            }
        )
        self.saved_counts[cls.key] = self.saved_counts.get(cls.key, 0) + 1
        print(f"[{serial:03d}] {cls.name:<16} <- {source.name}")

        self.index += 1
        self.render()

    def discard(self) -> None:
        if self.index >= len(self.images):
            return
        source = self.images[self.index]
        destination = unique_path(DISCARD_DIR / source.name)
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
            append_log(destination.name, source, self.collector, "discarded")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not discard photo", f"{source.name}\n\n{exc}")
            return

        self.history.append(
            {
                "kind": "discard",
                "filename": destination.name,
                "original": source,
                "processed": destination,
                "saved": [],
                "class_key": None,
            }
        )
        self.discarded += 1
        print(f"[discard] {source.name}")

        self.index += 1
        self.render()

    def undo(self) -> None:
        if not self.history:
            self.status_var.set("Nothing to undo.")
            return

        record = self.history.pop()
        try:
            for path in record["saved"]:
                path.unlink(missing_ok=True)

            processed: Path | None = record.get("processed")
            original: Path = record["original"]
            if processed and processed.exists():
                if original.exists():
                    raise FileExistsError(f"Original already exists: {original}")
                original.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(processed), str(original))

            remove_last_log_row(record["filename"])
        except Exception as exc:  # noqa: BLE001
            self.history.append(record)  # keep it so the user can retry
            messagebox.showerror("Could not undo", f"{record['filename']}\n\n{exc}")
            return

        if record["kind"] == "save" and record["class_key"]:
            key = record["class_key"]
            self.saved_counts[key] = max(0, self.saved_counts.get(key, 0) - 1)
            if self.saved_counts[key] == 0:
                self.saved_counts.pop(key)
        elif record["kind"] == "discard":
            self.discarded = max(0, self.discarded - 1)

        self.index = max(0, self.index - 1)
        print(f"[undo] {record['filename']}")
        self.render()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-keystroke desktop sorter for waste photos."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Folder scanned recursively for photos (default: data/photos)",
    )
    parser.add_argument(
        "--collector",
        default="teymur",
        help="Collector name used in filenames and session folders",
    )
    return parser.parse_args(argv)


def resolve_input(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config()

    input_dir = resolve_input(args.input)
    if not input_dir.is_dir():
        print(f"Input folder not found: {input_dir}")
        print("Create it and put raw photos there, then run the sorter again.")
        return 1

    images = find_images(input_dir)
    if not images:
        print(f"No images found in: {input_dir}")
        print("Supported formats: " + ", ".join(sorted(IMAGE_EXTS)))
        return 1

    print(f"Sorter queue: {len(images)} image(s) from {input_dir}")
    print(f"Collector: {args.collector}")
    print("Close the window or press Esc to stop. Progress is saved after every key.")

    root = tk.Tk()
    QuickSorter(
        root=root,
        images=images,
        collector=args.collector,
        bindings=config.key_bindings,
        target_per_class=config.target_per_class,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
