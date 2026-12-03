"""Benchmark FP32 vs static-INT8 ONNX on CPU only.

Requirements covered
--------------------
* ``CPUExecutionProvider`` only, for a laptop without a GPU.
* File size in MB.
* Median single-image CPU latency over at least 50 timed forward passes
  (after 10 warm-up passes), plus p95 latency.
* Accuracy and macro-F1 on the selected split.
* Numerical parity between PyTorch and the FP32 ONNX graph (max absolute logit
  difference and top-1 agreement).

Outputs
-------
    outputs/logs/quantization_comparison.csv
    outputs/logs/quantization_comparison.md

Usage
-----
    python src/benchmark_onnx.py --split test
    python src/benchmark_onnx.py --split val          # smoke test
    python src/benchmark_onnx.py --split val --checkpoint models/smoke.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.metrics import f1_score

import eval_utils as eu
from waste_config import PROJECT_ROOT

FP32_PATH = PROJECT_ROOT / "models" / "final_model_fp32.onnx"
INT8_PATH = PROJECT_ROOT / "models" / "final_model_int8.onnx"
CSV_PATH = PROJECT_ROOT / "outputs" / "logs" / "quantization_comparison.csv"
MD_PATH = PROJECT_ROOT / "outputs" / "logs" / "quantization_comparison.md"
PROVIDER = "CPUExecutionProvider"
MIN_REPEATS = 50


def create_cpu_session(model_path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(
        str(model_path),
        providers=[PROVIDER],
    )


def load_inputs(
    frame: pd.DataFrame,
    arch: str,
    img_size: int,
) -> list[np.ndarray]:
    """Preprocess every image once into a (1, 3, H, W) float32 array."""
    transform = eu.inference_transform(arch, img_size)
    dataset = eu.InferenceDataset(frame, transform)

    inputs: list[np.ndarray] = []
    for index in range(len(dataset)):
        tensor, _, _ = dataset[index]
        inputs.append(
            tensor.unsqueeze(0).numpy().astype(np.float32, copy=False)
        )
    return inputs


def run_onnx(
    session: ort.InferenceSession,
    inputs: list[np.ndarray],
    batch_size: int,
) -> np.ndarray:
    input_name = session.get_inputs()[0].name
    logits: list[np.ndarray] = []

    for start in range(0, len(inputs), batch_size):
        batch = np.concatenate(inputs[start : start + batch_size], axis=0)
        output = session.run(None, {input_name: batch})[0]
        logits.append(np.asarray(output, dtype=np.float32))

    return np.concatenate(logits, axis=0)


def run_torch(
    checkpoint_path: Path,
    inputs: list[np.ndarray],
    batch_size: int,
) -> np.ndarray:
    bundle = eu.load_inference_bundle(
        checkpoint_path,
        torch.device("cpu"),
    )
    logits: list[np.ndarray] = []

    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = np.concatenate(inputs[start : start + batch_size], axis=0)
            tensor = torch.from_numpy(batch)
            output = bundle.model(tensor)
            logits.append(output.cpu().numpy().astype(np.float32))

    return np.concatenate(logits, axis=0)


def measure_latency(
    session: ort.InferenceSession,
    inputs: list[np.ndarray],
    warmup: int,
    repeats: int,
) -> tuple[float, float]:
    """Median and p95 wall time for single-image ``session.run`` calls."""
    input_name = session.get_inputs()[0].name
    count = len(inputs)

    for index in range(warmup):
        session.run(None, {input_name: inputs[index % count]})

    timings_ms: list[float] = []
    for index in range(repeats):
        feed = inputs[index % count]
        start = time.perf_counter()
        session.run(None, {input_name: feed})
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    values = np.asarray(timings_ms, dtype=np.float64)
    return float(np.median(values)), float(np.percentile(values, 95))


def evaluate(
    logits: np.ndarray,
    true_ids: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, float, float]:
    predictions = logits.argmax(axis=1)
    accuracy = float(np.mean(predictions == true_ids))
    macro_f1 = float(
        f1_score(
            true_ids,
            predictions,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    return predictions, accuracy, macro_f1


def file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def resolve_checkpoint(
    value: str | None,
    deployment_config: str | Path,
) -> Path:
    if value:
        return eu.resolve_path(value)

    deployment = eu.load_deployment_config(deployment_config)
    if deployment and deployment.get("checkpoint_path"):
        return eu.resolve_path(str(deployment["checkpoint_path"]))

    raise ValueError(
        "No checkpoint available for the PyTorch parity check. "
        "Pass --checkpoint or keep checkpoint_path in configs/deployment.yaml."
    )


def format_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def build_markdown(
    split: str,
    sample_count: int,
    repeats: int,
    warmup: int,
    rows: list[dict[str, object]],
    parity_max_abs: float,
    parity_mean_abs: float,
    parity_agreement: float,
    int8_fp32_agreement: float,
) -> str:
    fp32, int8 = rows
    size_change = 100.0 * (
        float(int8["file_size_mb"]) / max(float(fp32["file_size_mb"]), 1e-9) - 1.0
    )
    speed_ratio = float(fp32["median_latency_ms"]) / max(
        float(int8["median_latency_ms"]),
        1e-9,
    )
    if speed_ratio >= 1.0:
        latency_change = f"{speed_ratio:.2f}x faster"
    else:
        latency_change = f"{1.0 / max(speed_ratio, 1e-9):.2f}x slower"
    accuracy_delta = 100.0 * (
        float(int8["accuracy"]) - float(fp32["accuracy"])
    )
    f1_delta = 100.0 * (
        float(int8["macro_f1"]) - float(fp32["macro_f1"])
    )

    lines = [
        "# ONNX Runtime CPU quantization comparison",
        "",
        f"- **Evaluation split:** `{split}` (n={sample_count})",
        f"- **Execution provider:** `{PROVIDER}` (CPU only)",
        f"- **Latency protocol:** {repeats} single-image runs after "
        f"{warmup} warm-ups",
        "",
        "## Model metrics",
        "",
        "| Model | File size (MB) | Median latency (ms) | p95 latency (ms) | "
        "Accuracy | Macro-F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['display_name']} | "
            f"{format_float(float(row['file_size_mb']), 2)} | "
            f"{format_float(float(row['median_latency_ms']), 2)} | "
            f"{format_float(float(row['p95_latency_ms']), 2)} | "
            f"{format_float(float(row['accuracy']), 4)} | "
            f"{format_float(float(row['macro_f1']), 4)} |"
        )

    lines.extend(
        [
            "",
            "## INT8 vs FP32",
            "",
            "| Metric | Change |",
            "|---|---:|",
            f"| File size | {size_change:+.1f}% |",
            f"| Median CPU latency | {latency_change} |",
            f"| Accuracy | {accuracy_delta:+.2f} pp |",
            f"| Macro-F1 | {f1_delta:+.2f} pp |",
            f"| Top-1 agreement with FP32 | {int8_fp32_agreement * 100.0:.2f}% |",
            "",
            "## PyTorch vs FP32 ONNX parity",
            "",
            f"- Max absolute logit difference: {parity_max_abs:.6f}",
            f"- Mean absolute logit difference: {parity_mean_abs:.8f}",
            f"- Top-1 agreement: {parity_agreement * 100.0:.2f}%",
            f"- Samples compared: {sample_count}",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark FP32 and static-INT8 ONNX models on CPU only."
        )
    )
    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="Metadata split to evaluate (default: test)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint for PyTorch parity (default: deployment.yaml)",
    )
    parser.add_argument(
        "--metadata",
        default=str(eu.METADATA_PATH),
        help="Processed metadata CSV",
    )
    parser.add_argument(
        "--deployment-config",
        default=str(eu.DEPLOYMENT_PATH),
        help="Deployment YAML used to resolve the checkpoint",
    )
    parser.add_argument(
        "--fp32-path",
        default=str(FP32_PATH),
        help="FP32 ONNX model path",
    )
    parser.add_argument(
        "--int8-path",
        default=str(INT8_PATH),
        help="INT8 ONNX model path",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--repeats",
        type=int,
        default=60,
        help=f"Timed single-image runs (minimum {MIN_REPEATS})",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warm-up runs before timing (minimum 10)",
    )
    parser.add_argument(
        "--output-csv",
        default=str(CSV_PATH),
        help="Comparison CSV path",
    )
    parser.add_argument(
        "--output-md",
        default=str(MD_PATH),
        help="Markdown report path",
    )
    args = parser.parse_args(argv)

    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.repeats < MIN_REPEATS:
        parser.error(f"--repeats must be at least {MIN_REPEATS}")
    if args.warmup < 10:
        parser.error("--warmup must be at least 10")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    fp32_path = eu.resolve_path(args.fp32_path)
    int8_path = eu.resolve_path(args.int8_path)

    for path in (fp32_path, int8_path):
        if not path.exists():
            print(f"ONNX model not found: {path}")
            print("Run src/export_and_quantize.py first.")
            return 1

    if PROVIDER not in ort.get_available_providers():
        print(f"{PROVIDER} is not available in this onnxruntime build.")
        return 1

    try:
        checkpoint_path = resolve_checkpoint(
            args.checkpoint,
            args.deployment_config,
        )
        bundle = eu.load_inference_bundle(
            checkpoint_path,
            torch.device("cpu"),
        )
        frame = eu.load_split_frame(args.split, args.metadata)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(exc)
        return 1

    true_ids = frame["class_id"].to_numpy(dtype=np.int64)
    num_classes = len(bundle.class_names)

    print("Phase 5 - ONNX Runtime CPU benchmark")
    print(f"Split      : {args.split} ({len(frame)} images)")
    print(f"Provider   : {PROVIDER}")
    print(f"Checkpoint : {eu.relative_path(checkpoint_path)}")
    print(f"FP32 model : {eu.relative_path(fp32_path)}")
    print(f"INT8 model : {eu.relative_path(int8_path)}")
    print(
        f"Latency    : {args.repeats} runs after {args.warmup} warm-ups"
    )

    print("\nPreprocessing evaluation images once...")
    inputs = load_inputs(frame, bundle.arch, bundle.img_size)

    fp32_session = create_cpu_session(fp32_path)
    int8_session = create_cpu_session(int8_path)
    if fp32_session.get_providers() != [PROVIDER]:
        print(f"FP32 session is not CPU-only: {fp32_session.get_providers()}")
        return 1
    if int8_session.get_providers() != [PROVIDER]:
        print(f"INT8 session is not CPU-only: {int8_session.get_providers()}")
        return 1

    fp32_logits = run_onnx(fp32_session, inputs, args.batch_size)
    int8_logits = run_onnx(int8_session, inputs, args.batch_size)
    torch_logits = run_torch(checkpoint_path, inputs, args.batch_size)

    fp32_preds, fp32_accuracy, fp32_f1 = evaluate(
        fp32_logits,
        true_ids,
        num_classes,
    )
    int8_preds, int8_accuracy, int8_f1 = evaluate(
        int8_logits,
        true_ids,
        num_classes,
    )

    parity_diff = np.abs(torch_logits - fp32_logits)
    parity_max_abs = float(parity_diff.max())
    parity_mean_abs = float(parity_diff.mean())
    parity_agreement = float(
        np.mean(torch_logits.argmax(axis=1) == fp32_logits.argmax(axis=1))
    )
    int8_fp32_agreement = float(np.mean(int8_preds == fp32_preds))

    print("\nMeasuring CPU latency...")
    fp32_median, fp32_p95 = measure_latency(
        fp32_session,
        inputs,
        args.warmup,
        args.repeats,
    )
    int8_median, int8_p95 = measure_latency(
        int8_session,
        inputs,
        args.warmup,
        args.repeats,
    )

    rows: list[dict[str, object]] = [
        {
            "model": "fp32_onnx",
            "display_name": "FP32 ONNX",
            "file_size_mb": file_size_mb(fp32_path),
            "median_latency_ms": fp32_median,
            "p95_latency_ms": fp32_p95,
            "accuracy": fp32_accuracy,
            "macro_f1": fp32_f1,
            "samples": len(frame),
            "repeats": args.repeats,
        },
        {
            "model": "int8_onnx",
            "display_name": "INT8 ONNX (QDQ S8S8)",
            "file_size_mb": file_size_mb(int8_path),
            "median_latency_ms": int8_median,
            "p95_latency_ms": int8_p95,
            "accuracy": int8_accuracy,
            "macro_f1": int8_f1,
            "samples": len(frame),
            "repeats": args.repeats,
        },
    ]

    csv_path = eu.ensure_parent(args.output_csv)
    pd.DataFrame(rows)[
        [
            "model",
            "file_size_mb",
            "median_latency_ms",
            "p95_latency_ms",
            "accuracy",
            "macro_f1",
            "samples",
            "repeats",
        ]
    ].to_csv(csv_path, index=False)

    markdown = build_markdown(
        split=args.split,
        sample_count=len(frame),
        repeats=args.repeats,
        warmup=args.warmup,
        rows=rows,
        parity_max_abs=parity_max_abs,
        parity_mean_abs=parity_mean_abs,
        parity_agreement=parity_agreement,
        int8_fp32_agreement=int8_fp32_agreement,
    )
    md_path = eu.ensure_parent(args.output_md)
    md_path.write_text(markdown, encoding="utf-8")

    print("\n## Model metrics")
    print(
        "| Model | Size (MB) | Median (ms) | p95 (ms) | Accuracy | Macro-F1 |"
    )
    print("|---|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['display_name']} | "
            f"{float(row['file_size_mb']):.2f} | "
            f"{float(row['median_latency_ms']):.2f} | "
            f"{float(row['p95_latency_ms']):.2f} | "
            f"{float(row['accuracy']):.4f} | "
            f"{float(row['macro_f1']):.4f} |"
        )

    print("\n## PyTorch vs FP32 ONNX parity")
    print(f"Max absolute logit difference : {parity_max_abs:.6f}")
    print(f"Mean absolute logit difference: {parity_mean_abs:.8f}")
    print(f"Top-1 agreement               : {parity_agreement * 100.0:.2f}%")
    print(f"INT8 top-1 agreement vs FP32  : {int8_fp32_agreement * 100.0:.2f}%")

    print(f"\nComparison CSV : {eu.relative_path(csv_path)}")
    print(f"Markdown report: {eu.relative_path(md_path)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
