"""Export the trained classifier to ONNX and quantize it to static INT8.

Pipeline
--------
1. Load a Phase 2/3 checkpoint with the shared inference helpers.
2. Export FP32 ONNX with a dynamic batch axis (opset 17, legacy exporter).
3. Validate the FP32 graph with ``onnx.checker``.
4. Run ``onnxruntime.quantization.quant_pre_process`` to prepare the graph.
5. Calibrate with **validation images only** and write a QDQ S8S8 INT8 model.

The test split is never opened: calibration reads ``split == "val"`` rows and
verifies that every calibration image really belongs to ``val``.

Outputs
-------
    models/final_model_fp32.onnx
    models/final_model_int8.onnx
    configs/deployment.yaml  (onnx_fp32_path / onnx_int8_path added)

Usage
-----
    python src/export_and_quantize.py
    python src/export_and_quantize.py --checkpoint models/reference.pt
    python src/export_and_quantize.py --checkpoint models/reference.pt \
        --output-dir models --calib-split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import yaml
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)

import eval_utils as eu
from waste_config import PROJECT_ROOT

FP32_FILENAME = "final_model_fp32.onnx"
INT8_FILENAME = "final_model_int8.onnx"
PREPROCESSED_FILENAME = "_preprocessed_fp32.onnx"
INPUT_NAME = "input"
OUTPUT_NAME = "logits"


class WasteCalibrationDataReader(CalibrationDataReader):
    """Feed preprocessed val images one at a time to the quantizer.

    ``InferenceDataset`` is the exact dataset used by Phase 4 inference, so the
    calibration tensors use the same resize, RGB conversion, ``/255`` scaling
    and normalisation statistics.
    """

    def __init__(
        self,
        dataset: eu.InferenceDataset,
        input_name: str,
    ) -> None:
        self.dataset = dataset
        self.input_name = input_name
        self.index = 0

    def __len__(self) -> int:
        return len(self.dataset)

    def rewind(self) -> None:
        self.index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.index >= len(self.dataset):
            return None

        tensor, _, _ = self.dataset[self.index]
        self.index += 1
        batch = tensor.unsqueeze(0).numpy().astype(np.float32, copy=False)
        return {self.input_name: batch}


def resolve_checkpoint(
    checkpoint: str | None,
    deployment_config: str | Path,
) -> Path:
    if checkpoint:
        return eu.resolve_path(checkpoint)

    deployment = eu.load_deployment_config(deployment_config)
    if deployment and deployment.get("checkpoint_path"):
        return eu.resolve_path(str(deployment["checkpoint_path"]))

    raise ValueError(
        "No checkpoint supplied and configs/deployment.yaml has no "
        "checkpoint_path. Pass --checkpoint."
    )


def export_fp32(
    bundle: eu.InferenceBundle,
    output_path: Path,
    opset: int,
) -> None:
    dummy_input = torch.zeros(
        1,
        3,
        bundle.img_size,
        bundle.img_size,
        dtype=torch.float32,
    )
    output_path = eu.ensure_parent(output_path)

    torch.onnx.export(
        bundle.model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={
            INPUT_NAME: {0: "batch"},
            OUTPUT_NAME: {0: "batch"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(str(output_path))


def verify_session(
    model_path: Path,
    img_size: int,
) -> tuple[int, ...]:
    """Load the graph on CPU and run a zero tensor through it."""
    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    input_name = session.get_inputs()[0].name
    dummy = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
    output = session.run(None, {input_name: dummy})[0]
    return tuple(int(dim) for dim in output.shape)


def update_deployment_config(
    path: str | Path,
    checkpoint_path: Path,
    bundle: eu.InferenceBundle,
    fp32_path: Path,
    int8_path: Path,
) -> Path:
    path = eu.ensure_parent(path)
    payload = eu.load_deployment_config(path) or {}
    payload["checkpoint_path"] = eu.relative_path(checkpoint_path)
    payload["img_size"] = int(bundle.img_size)
    payload["arch"] = bundle.arch
    payload["onnx_fp32_path"] = eu.relative_path(fp32_path)
    payload["onnx_int8_path"] = eu.relative_path(int8_path)

    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False)
    return path


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Export a trained checkpoint to FP32 ONNX and static INT8 QDQ, "
            "calibrated on validation images only."
        )
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Trained .pt checkpoint (default: configs/deployment.yaml)",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Directory for final_model_fp32.onnx / final_model_int8.onnx",
    )
    parser.add_argument(
        "--calib-split",
        choices=["val"],
        default="val",
        help="Calibration split; only 'val' is allowed so test stays untouched",
    )
    parser.add_argument(
        "--opset",
        type=int,
        choices=[17, 18],
        default=17,
        help="ONNX opset version (default: 17)",
    )
    parser.add_argument(
        "--metadata",
        default=str(eu.METADATA_PATH),
        help="Processed metadata CSV",
    )
    parser.add_argument(
        "--deployment-config",
        default=str(eu.DEPLOYMENT_PATH),
        help="Deployment YAML to read the checkpoint and update ONNX paths",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        checkpoint_path = resolve_checkpoint(
            args.checkpoint,
            args.deployment_config,
        )
        bundle = eu.load_inference_bundle(
            checkpoint_path,
            torch.device("cpu"),
        )
        calibration_frame = eu.load_split_frame(
            args.calib_split,
            args.metadata,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc)
        return 1

    if not calibration_frame["split"].eq(args.calib_split).all():
        print(
            "Refusing to calibrate: calibration frame contains rows outside "
            f"split={args.calib_split!r}."
        )
        return 1

    output_dir = eu.resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / FP32_FILENAME
    int8_path = output_dir / INT8_FILENAME
    preprocessed_path = output_dir / PREPROCESSED_FILENAME

    print("Phase 5 - ONNX export and static INT8 quantization")
    print(f"Checkpoint     : {eu.relative_path(checkpoint_path)}")
    print(f"Architecture   : {bundle.arch} | image size: {bundle.img_size}")
    print(f"Classes        : {len(bundle.class_names)}")
    print(f"Calibration    : {args.calib_split} ({len(calibration_frame)} images)")
    print(f"Output dir     : {eu.relative_path(output_dir)}")
    print("Test split     : not read")

    try:
        print(
            f"\nExporting FP32 ONNX (dynamic batch, opset {args.opset})..."
        )
        export_fp32(bundle, fp32_path, args.opset)
        fp32_shape = verify_session(fp32_path, bundle.img_size)
        print(
            f"FP32 graph OK  : {eu.relative_path(fp32_path)} "
            f"({file_size_mb(fp32_path):.2f} MB, output {fp32_shape})"
        )
    except (RuntimeError, ValueError, onnx.checker.ValidationError) as exc:
        print(f"FP32 export failed: {exc}")
        return 1

    try:
        if preprocessed_path.exists():
            preprocessed_path.unlink()

        print("\nPre-processing graph for quantization...")
        quant_pre_process(
            input_model=str(fp32_path),
            output_model_path=str(preprocessed_path),
            skip_optimization=False,
            skip_onnx_shape=False,
            skip_symbolic_shape=False,
        )

        transform = eu.inference_transform(bundle.arch, bundle.img_size)
        dataset = eu.InferenceDataset(calibration_frame, transform)
        reader = WasteCalibrationDataReader(dataset, INPUT_NAME)

        print(
            "Running static QDQ INT8 quantization "
            f"(S8S8, {len(dataset)} calibration images)..."
        )
        quantize_static(
            model_input=str(preprocessed_path),
            model_output=str(int8_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibration_providers=["CPUExecutionProvider"],
        )

        onnx.checker.check_model(str(int8_path))
        int8_shape = verify_session(int8_path, bundle.img_size)
        print(
            f"INT8 graph OK  : {eu.relative_path(int8_path)} "
            f"({file_size_mb(int8_path):.2f} MB, output {int8_shape})"
        )
    except (RuntimeError, ValueError, onnx.checker.ValidationError) as exc:
        print(f"Quantization failed: {exc}")
        return 1
    finally:
        if preprocessed_path.exists():
            preprocessed_path.unlink()

    deployment_path = update_deployment_config(
        args.deployment_config,
        checkpoint_path,
        bundle,
        fp32_path,
        int8_path,
    )

    fp32_size = file_size_mb(fp32_path)
    int8_size = file_size_mb(int8_path)
    reduction = 100.0 * (1.0 - int8_size / max(fp32_size, 1e-9))

    print("\n## Export summary")
    print(f"FP32 ONNX : {eu.relative_path(fp32_path)} ({fp32_size:.2f} MB)")
    print(f"INT8 ONNX : {eu.relative_path(int8_path)} ({int8_size:.2f} MB)")
    print(f"Size reduction: {reduction:.1f}%")
    print(f"Deployment config: {eu.relative_path(deployment_path)}")
    print("\nThe test split was never opened for calibration.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
