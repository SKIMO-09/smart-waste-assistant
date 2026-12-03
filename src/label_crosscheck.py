"""Second-person label cross-check on a random sample of 50 images.

The rubric requires an independent human review of a random subset.  This tool
shows the image and its currently assigned label, then records whether the
reviewer confirmed or corrected it.

Keys:
    Enter / Space   confirm the current label is correct
    1 .. 8          change the label to that class
    Backspace       undo the previous decision
    Esc             close the window (progress is already saved)

Usage:
    python src/label_crosscheck.py --reviewer ayyoub
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
import tkinter as tk
from PIL import Image, ImageOps, ImageTk

from waste_config import PROJECT_ROOT, WasteConfig, load_config

METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "metadata.csv"
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "logs" / "label_crosscheck_50.csv"

CSV_COLUMNS = [
    "image_id",
    "original_label",
    "reviewed_label",
    "changed",
    "reviewer",
]

DISPLAY_SIZE = (880, 560)
BACKGROUND = "#10151b"


def resolve_path(value: str) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_rgb(path: Path) -> Image.Image:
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


class CrossCheckApp:
    def __init__(
        self,
        root: tk.Tk,
        sample: pd.DataFrame,
        config: WasteConfig,
        reviewer: str,
        output_path: Path,
    ) -> None:
        self.root = root
        self.records = sample.to_dict("records")
        self.config = config
        self.reviewer = reviewer
        self.output_path = output_path
        self.decisions: list[dict[str, object]] = []
        self.index = 0
        self._photo: ImageTk.PhotoImage | None = None
        self._finished = False

        root.title(f"Label cross-check - {reviewer}")
        root.geometry("960x820")
        root.minsize(820, 700)
        root.configure(bg=BACKGROUND)
        root.bind("<KeyPress>", self.on_key)

        self._build_ui()
        self.render()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        header = tk.Frame(self.root, bg=BACKGROUND)
        header.pack(fill="x", padx=16, pady=(12, 6))

        self.progress_var = tk.StringVar()
        tk.Label(
            header,
            textvariable=self.progress_var,
            bg=BACKGROUND,
            fg="#e6edf3",
            font=("Segoe UI", 14, "bold"),
        ).pack(side="left")

        self.file_var = tk.StringVar()
        tk.Label(
            header,
            textvariable=self.file_var,
            bg=BACKGROUND,
            fg="#8b949e",
            font=("Consolas", 9),
        ).pack(side="right")

        self.image_label = tk.Label(
            self.root,
            bg="#05080b",
            fg="#ff7b72",
            font=("Segoe UI", 12),
            wraplength=900,
            justify="center",
        )
        self.image_label.pack(fill="both", expand=True, padx=16)

        self.assignment_var = tk.StringVar()
        tk.Label(
            self.root,
            textvariable=self.assignment_var,
            bg=BACKGROUND,
            fg="#7ee787",
            font=("Segoe UI", 18, "bold"),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(10, 2))

        self.status_var = tk.StringVar(value="")
        tk.Label(
            self.root,
            textvariable=self.status_var,
            bg=BACKGROUND,
            fg="#ffa657",
            font=("Consolas", 10),
            anchor="w",
        ).pack(fill="x", padx=16, pady=(0, 4))

        legend = tk.Frame(self.root, bg="#161d26", padx=12, pady=8)
        legend.pack(fill="x", padx=16, pady=(4, 12))

        ordered = sorted(self.config.classes.values(), key=lambda cls: int(cls.key))
        for cls in ordered:
            tk.Label(
                legend,
                text=f"[{cls.key}] {cls.name}",
                bg="#161d26",
                fg="#d8dee6",
                font=("Consolas", 8),
                anchor="w",
            ).pack(side="left", padx=(0, 14))

        tk.Label(
            legend,
            text="[Enter/Space] confirm   [Backspace] undo   [Esc] quit",
            bg="#161d26",
            fg="#ffa657",
            font=("Consolas", 8),
            anchor="e",
        ).pack(side="right")

    # -------------------------------------------------------------- rendering
    def render(self) -> None:
        total = len(self.records)
        if self.index >= total:
            self.finish()
            return

        record = self.records[self.index]
        original = str(record.get("class_label", ""))
        class_id = record.get("class_id")
        definition = self.config.classes.get(int(class_id)) if class_id is not None else None
        label_text = definition.label if definition else ""

        self.progress_var.set(f"Image {self.index + 1} / {total}")
        self.file_var.set(str(record.get("image_id", "")))
        self.assignment_var.set(f"Assigned: {original}   -   {label_text}")
        self.status_var.set(
            f"Reviewed: {len(self.decisions)}   |   "
            f"Changed: {sum(1 for row in self.decisions if row['changed'])}"
        )

        try:
            path = resolve_path(str(record.get("filepath", "")))
            preview = load_rgb(path)
            preview.thumbnail(DISPLAY_SIZE, Image.Resampling.LANCZOS)
            self._photo = ImageTk.PhotoImage(preview)
            self.image_label.configure(image=self._photo, text="")
        except Exception as exc:  # noqa: BLE001 - show any decoder failure
            self._photo = None
            self.image_label.configure(
                image="",
                text=(
                    f"Cannot preview this image:\n{record.get('filepath', '')}\n\n"
                    f"{type(exc).__name__}: {exc}\n\n"
                    "Use the keys to review/change it anyway, or Backspace to undo."
                ),
                fg="#ff7b72",
            )

    def finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        self.progress_var.set(f"Done - {len(self.records)} / {len(self.records)}")
        self.file_var.set("")
        self.assignment_var.set("Cross-check complete")
        self.image_label.configure(
            image="",
            text=(
                "All sampled images have been reviewed.\n\n"
                "Close the window (Esc) when you are finished."
            ),
            fg="#7ee787",
        )
        self.save()
        self.print_summary()

    # --------------------------------------------------------------- actions
    def on_key(self, event: tk.Event) -> None:
        if event.keysym == "Escape":
            self.root.destroy()
            return

        if self._finished or self.index >= len(self.records):
            return

        if event.keysym == "BackSpace":
            self.undo()
            return

        if event.keysym in ("Return", "KP_Enter") or event.char == " ":
            self.record(reviewed_label=str(self.records[self.index]["class_label"]))
            return

        char = event.char
        if char in self.config.key_bindings:
            binding = self.config.key_bindings[char]
            if binding.is_training:
                self.record(reviewed_label=binding.name)

    def record(self, reviewed_label: str) -> None:
        record = self.records[self.index]
        original_label = str(record.get("class_label", ""))
        decision = {
            "image_id": record.get("image_id", ""),
            "original_label": original_label,
            "reviewed_label": reviewed_label,
            "changed": reviewed_label != original_label,
            "reviewer": self.reviewer,
        }
        self.decisions.append(decision)
        self.save()

        self.index += 1
        self.render()

    def undo(self) -> None:
        if not self.decisions:
            self.status_var.set("Nothing to undo.")
            return
        self.decisions.pop()
        self.index = max(0, self.index - 1)
        self.save()
        self.render()

    def save(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(self.decisions)

    def print_summary(self) -> None:
        reviewed = len(self.decisions)
        changed = sum(1 for row in self.decisions if row["changed"])
        percent = (changed / reviewed * 100.0) if reviewed else 0.0
        print(f"Reviewed: {reviewed} | Changed: {changed} ({percent:.1f}%)")
        print(f"Cross-check CSV: {self.output_path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Second-person review of 50 randomly sampled labels."
    )
    parser.add_argument(
        "--metadata",
        default=str(METADATA_PATH),
        help="Processed metadata CSV (default: data/processed/metadata.csv)",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_PATH),
        help="Review log CSV (default: outputs/logs/label_crosscheck_50.csv)",
    )
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--reviewer",
        default="second_reviewer",
        help="Name recorded in the reviewer column",
    )
    args = parser.parse_args(argv)
    if args.sample_size <= 0:
        parser.error("--sample-size must be positive")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    metadata_path = resolve_path(args.metadata)
    if not metadata_path.exists():
        print(f"Metadata not found: {metadata_path}")
        print("Run src/prepare_dataset.py first.")
        return 1

    frame = pd.read_csv(metadata_path)
    required = {"image_id", "filepath", "class_label", "class_id"}
    missing = required - set(frame.columns)
    if missing:
        print(f"Metadata is missing columns: {', '.join(sorted(missing))}")
        return 1
    if frame.empty:
        print("Metadata contains no rows.")
        return 1

    sample_size = min(args.sample_size, len(frame))
    if sample_size < args.sample_size:
        print(
            f"[warn] Only {sample_size} image(s) available; "
            f"sampling all of them instead of {args.sample_size}."
        )
    sample = frame.sample(n=sample_size, random_state=args.seed).reset_index(drop=True)

    config = load_config()
    root = tk.Tk()
    CrossCheckApp(
        root=root,
        sample=sample,
        config=config,
        reviewer=args.reviewer,
        output_path=resolve_path(args.output),
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
