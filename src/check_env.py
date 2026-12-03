"""Environment sanity check for the Smart Waste-Sorting Assistant.

Verifies Python, PyTorch, CUDA, RTX 3060 detection and ONNX Runtime.
Run from the repository root:

    python src/check_env.py
"""

from __future__ import annotations

import platform
import sys

OK = "[ OK ]"
FAIL = "[FAIL]"
WARN = "[WARN]"

problems: list[str] = []
warnings: list[str] = []


def line(status: str, text: str) -> None:
    print(f"{status}  {text}")


def section(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def check_python() -> None:
    section("Python")
    version = ".".join(str(part) for part in sys.version_info[:3])
    line(OK, f"Python {version} on {platform.platform()}")
    line(OK, f"Interpreter: {sys.executable}")

    if sys.version_info < (3, 10):
        line(FAIL, "Python 3.10+ is required.")
        problems.append("Python is too old")
    elif sys.version_info >= (3, 13):
        line(
            WARN,
            "Python 3.13+ is very new; verify that PyTorch wheels exist for it. "
            "Python 3.10-3.12 is the safest choice.",
        )
        warnings.append("Very new Python version")


def check_torch() -> tuple[bool, bool]:
    """Return (torch_imported, cuda_available)."""
    section("PyTorch")
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        line(FAIL, f"PyTorch could not be imported: {exc}")
        print()
        print("Install the CUDA build first, for example:")
        print(
            "  pip install torch torchvision torchaudio "
            "--index-url https://download.pytorch.org/whl/cu121"
        )
        problems.append("PyTorch missing")
        return False, False

    line(OK, f"torch {torch.__version__}")
    try:
        import torchvision

        line(OK, f"torchvision {torchvision.__version__}")
    except Exception as exc:  # noqa: BLE001
        line(WARN, f"torchvision not available: {exc}")
        warnings.append("torchvision missing")

    cuda_build = torch.version.cuda
    if cuda_build:
        line(OK, f"PyTorch compiled for CUDA {cuda_build}")
    else:
        line(FAIL, "This is a CPU-only PyTorch build (torch.version.cuda is None).")
        problems.append("CPU-only PyTorch")

    cuda_available = bool(torch.cuda.is_available())
    if cuda_available:
        line(OK, "torch.cuda.is_available() -> True")
    else:
        line(FAIL, "torch.cuda.is_available() -> False")
        problems.append("CUDA not available to PyTorch")

    return True, cuda_available


def check_gpu(torch_ok: bool, cuda_available: bool) -> None:
    section("GPU / CUDA")
    if not torch_ok:
        line(FAIL, "Skipped: PyTorch is not importable.")
        return

    import torch

    if torch.backends.cudnn.is_available():
        line(OK, f"cuDNN {torch.backends.cudnn.version()}")
    else:
        line(WARN, "cuDNN is not available.")
        warnings.append("cuDNN unavailable")

    if not cuda_available:
        line(FAIL, "No CUDA device visible. Check the NVIDIA driver and the wheel.")
        return

    count = torch.cuda.device_count()
    line(OK, f"CUDA device count: {count}")

    found_3060 = False
    for index in range(count):
        props = torch.cuda.get_device_properties(index)
        name = props.name
        memory_gb = props.total_memory / (1024**3)
        capability = f"{props.major}.{props.minor}"
        line(
            OK,
            f"GPU {index}: {name} | {memory_gb:.1f} GB | compute capability {capability}",
        )
        if "3060" in name.upper():
            found_3060 = True
            if memory_gb < 5.5:
                line(
                    WARN,
                    "RTX 3060 reports less than ~6 GB; laptop 6 GB models share "
                    "memory with the display.",
                )
                warnings.append("Low reported VRAM")

    if found_3060:
        line(OK, "NVIDIA RTX 3060 detected.")
    else:
        line(
            WARN,
            "No RTX 3060 found in the visible devices. The project targets a "
            "6 GB RTX 3060 (batch sizes may need adjusting).",
        )
        warnings.append("RTX 3060 not detected")

    try:
        probe = torch.zeros(1, device="cuda")
        probe = probe + 1
        torch.cuda.synchronize()
        line(OK, f"CUDA allocation test passed (result on {probe.device}).")
    except Exception as exc:  # noqa: BLE001
        line(FAIL, f"CUDA allocation test failed: {exc}")
        problems.append("CUDA allocation failed")


def check_onnxruntime() -> None:
    section("ONNX Runtime")
    try:
        import onnxruntime as ort
    except Exception as exc:  # noqa: BLE001
        line(FAIL, f"onnxruntime could not be imported: {exc}")
        print("  pip install onnxruntime        (CPU)")
        print("  pip install onnxruntime-gpu    (CUDA)")
        problems.append("ONNX Runtime missing")
        return

    providers = ort.get_available_providers()
    line(OK, f"onnxruntime {ort.__version__}")
    line(OK, f"Providers: {', '.join(providers)}")

    if "CUDAExecutionProvider" in providers:
        line(OK, "CUDAExecutionProvider is available.")
    else:
        line(
            WARN,
            "CUDAExecutionProvider is NOT available. `onnxruntime` is CPU-only; "
            "install `onnxruntime-gpu` for GPU inference.",
        )
        warnings.append("ONNX Runtime CPU-only")


def main() -> int:
    print("Smart Waste-Sorting Assistant - environment check")
    check_python()
    torch_ok, cuda_available = check_torch()
    check_gpu(torch_ok, cuda_available)
    check_onnxruntime()

    section("Summary")
    if problems:
        line(FAIL, f"{len(problems)} problem(s): " + "; ".join(problems))
    else:
        line(OK, "All required components look good.")

    if warnings:
        line(WARN, f"{len(warnings)} warning(s): " + "; ".join(warnings))

    if problems:
        print()
        print("See README.md / docs/setup.md for the install commands.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
