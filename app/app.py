"""CPU-only Gradio web app for the Smart Waste-Sorting Assistant.

Runtime dependencies are intentionally limited to Gradio, ONNX Runtime,
Pillow, NumPy and PyYAML.  PyTorch and CUDA are never imported, so the app can
run on a laptop without a GPU:

    python app/app.py
    python app/app.py --model models/final_model_fp32.onnx --server-port 7861

The quantized ONNX model is executed with ``CPUExecutionProvider`` only.
"""

from __future__ import annotations

import argparse
import html
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES_PATH = PROJECT_ROOT / "configs" / "classes.yaml"
DEPLOYMENT_PATH = PROJECT_ROOT / "configs" / "deployment.yaml"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "final_model_int8.onnx"

PROVIDER = "CPUExecutionProvider"
DEFAULT_THRESHOLD = 0.50
DEFAULT_IMG_SIZE = 224
DEFAULT_ARCH = "resnet18"

IMAGENET_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)
BASELINE_MEAN = np.asarray((0.5, 0.5, 0.5), dtype=np.float32)
BASELINE_STD = np.asarray((0.5, 0.5, 0.5), dtype=np.float32)

FALLBACK_CLASSES: tuple[tuple[str, str], ...] = (
    ("paper", "Blue Bin - Paper & Cardboard"),
    ("plastic", "Yellow Bin - Plastic & Packaging / Taromatas"),
    ("metal", "Yellow Bin - Metal Packaging / Taromatas"),
    ("glass", "Green Bin - Glass / Taromatas"),
    ("ewaste", "E-Waste Collection Point / Store Drop-off"),
    ("organic", "Orange Bag / Food & Compost Bin"),
    ("municipal", "Grey Bin - Mixed Residual Municipal Waste"),
    ("other_reject", "Reject Class - Other or Not a Waste Item"),
)

APP_TITLE = "Smart Waste-Sorting Assistant"
APP_INTRO = (
    "Upload a photo of a waste item and the model will suggest the matching "
    "**Vilnius bin or collection point**."
)
APP_DISCLAIMER = (
    "> **Important:** this assistant can make mistakes. Always double-check "
    "ambiguous, dirty or hazardous items (batteries, electronics, chemicals, "
    "medical waste) with the official Vilnius sorting rules or a collection "
    "point before disposing of them."
)

CSS = """
.sw-banner {
    border-radius: 14px;
    padding: 18px 22px;
    margin: 4px 0 14px 0;
    border-left: 8px solid #607d8b;
    background: #eceff1;
    color: #102027;
}
.sw-banner h2 {
    margin: 0 0 6px 0;
    font-size: 1.25rem;
}
.sw-banner p {
    margin: 0;
    line-height: 1.45;
}
.sw-banner.ok {
    border-left-color: #2e7d32;
    background: #e8f5e9;
}
.sw-banner.warn {
    border-left-color: #ef6c00;
    background: #fff3e0;
}
.sw-banner.reject {
    border-left-color: #c62828;
    background: #fdecea;
}
.sw-banner.info {
    border-left-color: #1565c0;
    background: #e3f2fd;
}
"""


@dataclass
class AppState:
    model_path: Path
    session: ort.InferenceSession
    input_name: str
    class_names: tuple[str, ...]
    class_labels: dict[str, str]
    img_size: int
    mean: np.ndarray
    std: np.ndarray
    confidence_threshold: float
    arch: str


def resolve_path(value: str | Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def load_class_catalog(
    path: Path = CLASSES_PATH,
) -> tuple[tuple[str, ...], dict[str, str]]:
    """Read class names and Vilnius bin labels from configs/classes.yaml."""
    if path.exists():
        try:
            with path.open(encoding="utf-8") as handle:
                data = yaml.safe_load(handle) or {}
            entries = data.get("classes") or {}
            ordered = sorted(entries.items(), key=lambda item: int(item[0]))
            names = tuple(str(entry["name"]) for _, entry in ordered)
            labels = {
                str(entry["name"]): str(entry.get("label") or entry["name"])
                for _, entry in ordered
            }
            if names:
                return names, labels
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            pass

    names = tuple(name for name, _ in FALLBACK_CLASSES)
    labels = dict(FALLBACK_CLASSES)
    return names, labels


def load_deployment(path: Path = DEPLOYMENT_PATH) -> dict:
    """Return the deployment mapping, or an empty one when it is missing."""
    if not path.exists():
        return {}
    try:
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def resolve_threshold(deployment: dict) -> float:
    value = deployment.get("confidence_threshold", DEFAULT_THRESHOLD)
    try:
        threshold = float(value)
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD
    return min(1.0, max(0.0, threshold))


def resolve_img_size(deployment: dict) -> int:
    value = deployment.get("img_size", DEFAULT_IMG_SIZE)
    try:
        img_size = int(value)
    except (TypeError, ValueError):
        return DEFAULT_IMG_SIZE
    return img_size if img_size > 0 else DEFAULT_IMG_SIZE


def resolve_arch(deployment: dict) -> str:
    return str(deployment.get("arch") or DEFAULT_ARCH).strip() or DEFAULT_ARCH


def normalisation_for(arch: str) -> tuple[np.ndarray, np.ndarray]:
    if arch.lower().startswith("resnet"):
        return IMAGENET_MEAN, IMAGENET_STD
    return BASELINE_MEAN, BASELINE_STD


def resolve_model_path(
    requested: str | None,
    deployment: dict,
) -> Path:
    if requested:
        return resolve_path(requested)

    if DEFAULT_MODEL_PATH.exists():
        return DEFAULT_MODEL_PATH

    configured = deployment.get("onnx_int8_path")
    if configured:
        return resolve_path(str(configured))

    return DEFAULT_MODEL_PATH


def load_state(
    model_path: str | Path | None = None,
    deployment_path: str | Path = DEPLOYMENT_PATH,
) -> AppState:
    deployment = load_deployment(resolve_path(deployment_path))
    class_names, class_labels = load_class_catalog()
    resolved_model = resolve_model_path(
        str(model_path) if model_path else None,
        deployment,
    )

    if not resolved_model.exists():
        raise FileNotFoundError(
            f"ONNX model not found: {resolved_model}. "
            "Run src/export_and_quantize.py or pass --model."
        )

    session = ort.InferenceSession(
        str(resolved_model),
        providers=[PROVIDER],
    )
    providers = session.get_providers()
    if providers != [PROVIDER]:
        raise RuntimeError(
            "The app requires CPUExecutionProvider only, "
            f"but the session uses: {providers}"
        )

    input_spec = session.get_inputs()[0]
    input_name = input_spec.name
    img_size = resolve_img_size(deployment)
    shape = input_spec.shape
    if len(shape) == 4:
        height, width = shape[2], shape[3]
        if isinstance(height, int) and isinstance(width, int):
            if height != width:
                raise ValueError(
                    f"Expected a square model input, got {height}x{width}."
                )
            img_size = int(height)

    output_shape = session.get_outputs()[0].shape
    if isinstance(output_shape[-1], int) and output_shape[-1] != len(class_names):
        raise ValueError(
            "Model outputs "
            f"{output_shape[-1]} classes but configs/classes.yaml defines "
            f"{len(class_names)}."
        )

    arch = resolve_arch(deployment)
    mean, std = normalisation_for(arch)

    return AppState(
        model_path=resolved_model,
        session=session,
        input_name=input_name,
        class_names=class_names,
        class_labels=class_labels,
        img_size=img_size,
        mean=mean,
        std=std,
        confidence_threshold=resolve_threshold(deployment),
        arch=arch,
    )


def preprocess_image(
    image: Image.Image,
    img_size: int,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Match eval_utils.inference_transform with Pillow + NumPy only."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize(
        (img_size, img_size),
        Image.Resampling.BILINEAR,
    )
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - mean) / std
    array = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(array[None, ...], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - float(np.max(logits))
    exponentials = np.exp(shifted)
    return exponentials / max(float(exponentials.sum()), 1e-12)


def _banner(kind: str, title: str, body: str) -> str:
    return (
        f'<div class="sw-banner {kind}">'
        f"<h2>{html.escape(title)}</h2>"
        f"<p>{html.escape(body)}</p>"
        "</div>"
    )


def build_banner(
    predicted_class: str,
    confidence: float,
    threshold: float,
    class_labels: dict[str, str],
) -> str:
    confidence_percent = confidence * 100.0
    threshold_percent = threshold * 100.0

    if confidence < threshold:
        return _banner(
            "warn",
            "Unsure — please sort manually",
            (
                f"Confidence {confidence_percent:.1f}% is below the "
                f"{threshold_percent:.1f}% threshold. The best guess was "
                f"'{predicted_class}', but this photo needs a manual check."
            ),
        )

    if predicted_class == "other_reject":
        return _banner(
            "reject",
            "Not a waste item / Other (Rejected)",
            (
                "This item is not a recyclable waste stream. Dispose of it "
                "as mixed residual waste or follow local hazardous-waste "
                f"guidance. Confidence {confidence_percent:.1f}%."
            ),
        )

    recommendation = class_labels.get(
        predicted_class,
        "Check the official Vilnius sorting rules",
    )
    return _banner(
        "ok",
        f"Predicted class: {predicted_class}",
        (
            f"{recommendation}. Confidence {confidence_percent:.1f}%."
        ),
    )


def predict(
    image: Image.Image | None,
    state: AppState,
) -> tuple[str, dict[str, float], str]:
    if image is None:
        return (
            _banner(
                "info",
                "Upload a photo",
                "Add a photo of a single waste item to get a bin suggestion.",
            ),
            {},
            "",
        )

    try:
        tensor = preprocess_image(
            image,
            state.img_size,
            state.mean,
            state.std,
        )
        started = time.perf_counter()
        logits = state.session.run(
            None,
            {state.input_name: tensor},
        )[0][0]
        latency_ms = (time.perf_counter() - started) * 1000.0
    except Exception as exc:  # keep the UI responsive on bad input
        return (
            _banner(
                "warn",
                "Could not process this image",
                f"Inference failed: {exc}",
            ),
            {},
            "",
        )

    probabilities = softmax(logits)
    ranked = np.argsort(-probabilities)
    top_indices = ranked[:3]
    top_predictions = {
        state.class_names[int(index)]: float(probabilities[int(index)])
        for index in top_indices
    }

    predicted_index = int(ranked[0])
    predicted_class = state.class_names[predicted_index]
    confidence = float(probabilities[predicted_index])

    banner = build_banner(
        predicted_class,
        confidence,
        state.confidence_threshold,
        state.class_labels,
    )
    latency = (
        f"**CPU inference latency:** {latency_ms:.1f} ms "
        f"({PROVIDER}, ONNX Runtime)"
    )
    return banner, top_predictions, latency


def build_demo(state: AppState) -> gr.Blocks:
    initial_banner = _banner(
        "info",
        "Ready when you are",
        "Upload a waste photo, then press Sort this item.",
    )

    with gr.Blocks(title=APP_TITLE) as demo:
        gr.Markdown(f"# {APP_TITLE}")
        gr.Markdown(APP_INTRO)
        gr.Markdown(APP_DISCLAIMER)

        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="Waste photo",
                    height=360,
                )
                sort_button = gr.Button(
                    "Sort this item",
                    variant="primary",
                )
            with gr.Column(scale=1):
                banner_output = gr.HTML(initial_banner)
                predictions_output = gr.Label(
                    num_top_classes=3,
                    label="Top-3 predicted classes",
                )
                latency_output = gr.Markdown("")

        sort_button.click(
            fn=lambda image: predict(image, state),
            inputs=[image_input],
            outputs=[banner_output, predictions_output, latency_output],
        )

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CPU-only Gradio demo for the waste-sorting model."
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "ONNX model path (default: models/final_model_int8.onnx, then "
            "onnx_int8_path from configs/deployment.yaml)"
        ),
    )
    parser.add_argument(
        "--server-port",
        type=int,
        default=7860,
        help="Gradio server port (default: 7860)",
    )
    parser.add_argument(
        "--deployment-config",
        default=str(DEPLOYMENT_PATH),
        help="Deployment YAML with confidence_threshold / onnx_int8_path",
    )
    args = parser.parse_args(argv)

    if not 1 <= args.server_port <= 65535:
        parser.error("--server-port must be between 1 and 65535")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        state = load_state(
            args.model,
            args.deployment_config,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc)
        return 1

    print("Smart Waste-Sorting Assistant (CPU-only)")
    print(f"Model     : {state.model_path}")
    print(f"Providers : {state.session.get_providers()}")
    print(f"Arch      : {state.arch} | image size: {state.img_size}")
    print(f"Threshold : {state.confidence_threshold:.2f}")
    print(f"Classes   : {', '.join(state.class_names)}")
    print(f"URL       : http://127.0.0.1:{args.server_port}")

    demo = build_demo(state)
    demo.launch(
        server_port=args.server_port,
        theme=gr.themes.Soft(primary_hue="green"),
        css=CSS,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
