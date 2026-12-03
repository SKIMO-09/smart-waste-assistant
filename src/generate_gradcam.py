"""Grad-CAM explainability for correctly and incorrectly classified photos.

Selects up to 12 correct and up to 12 wrong predictions from the chosen split
(``test`` by default, ``val`` for smoke testing), then saves side-by-side
Original | Grad-CAM Overlay images and two 2x5 report grids.

Target layer:
    * resnet18      -> model.layer4[-1] (final residual block)
    * SmallWasteCNN -> model.features[-1][0] (last convolution)

Outputs:
    outputs/figures/gradcam/correct/*.png
    outputs/figures/gradcam/wrong/*.png
    outputs/figures/gradcam_correct_grid.png
    outputs/figures/gradcam_wrong_grid.png
    outputs/logs/gradcam_manifest.csv

Usage:
    python src/generate_gradcam.py --checkpoint models/reference.pt --split test
    python src/generate_gradcam.py --checkpoint models/smoke.pt --split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

import eval_utils as eu
from waste_config import PROJECT_ROOT

GRADCAM_DIR = PROJECT_ROOT / "outputs" / "figures" / "gradcam"
CORRECT_GRID_PATH = PROJECT_ROOT / "outputs" / "figures" / "gradcam_correct_grid.png"
WRONG_GRID_PATH = PROJECT_ROOT / "outputs" / "figures" / "gradcam_wrong_grid.png"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "logs" / "gradcam_manifest.csv"
MANIFEST_COLUMNS = [
    "image_id",
    "filepath",
    "outcome",
    "true_label",
    "pred_label",
    "pred_confidence",
    "individual_path",
    "in_grid",
    "grid_path",
]
GRID_ROWS = 2
GRID_COLS = 5


def select_predictions(
    predictions: pd.DataFrame,
    limit: int,
    seed: int,
) -> pd.DataFrame:
    if predictions.empty or limit <= 0:
        return predictions.iloc[0:0].copy()

    generator = np.random.default_rng(seed)
    order = generator.permutation(len(predictions))
    selected = predictions.iloc[order[: min(limit, len(order))]]
    return selected.reset_index(drop=True)


def render_overlay(
    bundle: eu.InferenceBundle,
    row: pd.Series,
    device: torch.device,
    cam: GradCAM,
) -> tuple[Image.Image, np.ndarray]:
    image_path = eu.resolve_path(row["filepath"])
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as raw_image:
        image = ImageOps.exif_transpose(raw_image).convert("RGB")

    transform = eu.inference_transform(bundle.arch, bundle.img_size)
    input_tensor = transform(image).unsqueeze(0).to(device)

    bundle.model.zero_grad(set_to_none=True)
    grayscale_cam = cam(
        input_tensor=input_tensor,
        targets=[ClassifierOutputTarget(int(row["pred_id"]))],
    )[0]

    original = np.asarray(image, dtype=np.float32) / 255.0
    cam_resized = np.asarray(
        Image.fromarray(grayscale_cam).resize(image.size, Image.BILINEAR)
    )
    overlay = show_cam_on_image(original, cam_resized, use_rgb=True)
    return image, overlay


def save_individual(
    image: Image.Image,
    overlay: np.ndarray,
    row: pd.Series,
    output_path: Path,
) -> None:
    true_label = str(row["true_label"])
    pred_label = str(row["pred_label"])
    confidence = float(row["pred_confidence"]) * 100.0

    figure, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    axes[0].imshow(image)
    axes[0].set_title("Original")
    axes[1].imshow(overlay)
    axes[1].set_title(f"{true_label} | {pred_label} ({confidence:.1f}%)")
    for axis in axes:
        axis.axis("off")

    figure.suptitle(
        f"{true_label} | {pred_label} ({confidence:.1f}%)",
        fontsize=11,
    )
    figure.tight_layout()

    output_path = eu.ensure_parent(output_path)
    figure.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def save_grid(
    rows: list[dict[str, object]],
    overlays: list[np.ndarray],
    title: str,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(
        GRID_ROWS,
        GRID_COLS,
        figsize=(20.0, 8.4),
    )
    flat_axes = axes.ravel()
    for axis in flat_axes:
        axis.axis("off")

    if not rows:
        flat_axes[0].text(
            0.5,
            0.5,
            "No predictions available",
            ha="center",
            va="center",
            fontsize=12,
            transform=flat_axes[0].transAxes,
        )
    else:
        for axis, row, overlay in zip(flat_axes, rows, overlays):
            true_label = str(row["true_label"])
            pred_label = str(row["pred_label"])
            confidence = float(row["pred_confidence"]) * 100.0
            axis.imshow(overlay)
            axis.set_title(
                f"{true_label} | {pred_label} ({confidence:.1f}%)",
                fontsize=9,
            )
            axis.axis("off")

    figure.suptitle(title, fontsize=15)
    figure.tight_layout()

    output_path = eu.ensure_parent(output_path)
    figure.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def process_group(
    *,
    rows: pd.DataFrame,
    outcome: str,
    bundle: eu.InferenceBundle,
    device: torch.device,
    cam: GradCAM,
    individual_dir: Path,
    grid_path: Path,
    grid_title: str,
    manifest_rows: list[dict[str, object]],
) -> None:
    selected_rows: list[dict[str, object]] = []
    overlays: list[np.ndarray] = []
    grid_path_text = eu.relative_path(grid_path)

    for rank, (_, row) in enumerate(rows.iterrows()):
        image, overlay = render_overlay(bundle, row, device, cam)
        individual_path = individual_dir / (
            f"{rank:02d}_{eu.slugify(str(row['image_id']))[:100]}.png"
        )
        save_individual(image, overlay, row, individual_path)

        in_grid = rank < GRID_ROWS * GRID_COLS
        manifest_rows.append(
            {
                "image_id": str(row["image_id"]),
                "filepath": str(row["filepath"]),
                "outcome": outcome,
                "true_label": str(row["true_label"]),
                "pred_label": str(row["pred_label"]),
                "pred_confidence": f"{float(row['pred_confidence']):.6f}",
                "individual_path": eu.relative_path(individual_path),
                "in_grid": int(in_grid),
                "grid_path": grid_path_text if in_grid else "",
            }
        )

        if in_grid:
            selected_rows.append(
                {
                    "true_label": str(row["true_label"]),
                    "pred_label": str(row["pred_label"]),
                    "pred_confidence": float(row["pred_confidence"]),
                }
            )
            overlays.append(overlay)

    save_grid(selected_rows, overlays, grid_title, grid_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM explanations for correct and wrong predictions."
    )
    parser.add_argument("--checkpoint", required=True, help="Trained .pt file")
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Metadata split to explain (default: test; val for smoke tests)",
    )
    parser.add_argument(
        "--metadata",
        default=str(eu.METADATA_PATH),
        help="Processed metadata CSV",
    )
    parser.add_argument(
        "--max-correct",
        type=int,
        default=12,
        help="Maximum correct predictions to visualise (default: 12)",
    )
    parser.add_argument(
        "--max-wrong",
        type=int,
        default=12,
        help="Maximum wrong predictions to visualise (default: 12)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Inference DataLoader workers (default: 0)",
    )
    args = parser.parse_args(argv)

    if args.max_correct < 0:
        parser.error("--max-correct must be >= 0")
    if args.max_wrong < 0:
        parser.error("--max-wrong must be >= 0")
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
        frame = eu.load_split_frame(args.split, args.metadata)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        bundle = eu.load_inference_bundle(checkpoint_path, device)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc)
        return 1

    print("Phase 4 - Grad-CAM explainability")
    print(f"Checkpoint : {eu.relative_path(checkpoint_path)}")
    print(f"Arch       : {bundle.arch} | image size: {bundle.img_size}")
    print(f"Split      : {args.split} ({len(frame)} rows)")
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

    correct = select_predictions(
        predictions.loc[predictions["correct"]],
        args.max_correct,
        args.seed,
    )
    wrong = select_predictions(
        predictions.loc[~predictions["correct"]],
        args.max_wrong,
        args.seed + 1,
    )

    print(
        f"Available predictions: {len(correct)} correct / {len(wrong)} wrong "
        f"selected"
    )
    if len(correct) < 10 or len(wrong) < 10:
        print(
            "Note: fewer than 10 images in at least one outcome group; "
            "the corresponding grid will contain blank cells."
        )

    target_layer = eu.gradcam_target_layer(bundle.model, bundle.arch)
    manifest_rows: list[dict[str, object]] = []

    with GradCAM(model=bundle.model, target_layers=[target_layer]) as cam:
        process_group(
            rows=correct,
            outcome="correct",
            bundle=bundle,
            device=device,
            cam=cam,
            individual_dir=GRADCAM_DIR / "correct",
            grid_path=CORRECT_GRID_PATH,
            grid_title=(
                f"Grad-CAM - correct predictions "
                f"(showing {min(len(correct), GRID_ROWS * GRID_COLS)} of "
                f"{len(correct)})"
            ),
            manifest_rows=manifest_rows,
        )
        process_group(
            rows=wrong,
            outcome="wrong",
            bundle=bundle,
            device=device,
            cam=cam,
            individual_dir=GRADCAM_DIR / "wrong",
            grid_path=WRONG_GRID_PATH,
            grid_title=(
                f"Grad-CAM - wrong predictions "
                f"(showing {min(len(wrong), GRID_ROWS * GRID_COLS)} of "
                f"{len(wrong)})"
            ),
            manifest_rows=manifest_rows,
        )

    manifest_path = eu.ensure_parent(MANIFEST_PATH)
    pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS).to_csv(
        manifest_path, index=False
    )

    print(f"Correct images : {eu.relative_path(GRADCAM_DIR / 'correct')}")
    print(f"Wrong images   : {eu.relative_path(GRADCAM_DIR / 'wrong')}")
    print(f"Correct grid   : {eu.relative_path(CORRECT_GRID_PATH)}")
    print(f"Wrong grid     : {eu.relative_path(WRONG_GRID_PATH)}")
    print(f"Manifest       : {eu.relative_path(manifest_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
