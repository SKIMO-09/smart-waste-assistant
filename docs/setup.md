# Environment setup (Windows + RTX 3060 6 GB)

## 1. Python

Use 64-bit Python **3.11 or 3.12**. PyTorch wheels lag behind brand-new Python
releases, and this project needs CUDA-enabled wheels. 3.11 is installed on
this machine; use 3.12 only after checking that the CUDA wheel exists.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

## 2. PyTorch with CUDA

Install PyTorch from the CUDA index **before** the rest of the requirements,
otherwise pip may pull a CPU-only build. For an RTX 3060 (Ampere, `sm_86`):

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Check the current recommended CUDA version at
<https://pytorch.org/get-started/locally/>. `cu118`, `cu121` and `cu124`
wheels all support the RTX 3060; pick one that matches a recent NVIDIA driver.

## 3. Project dependencies

```powershell
pip install -r requirements.txt
```

`requirements.txt` installs `onnxruntime` (CPU). If ONNX GPU inference is
needed later, replace it with:

```powershell
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

## 4. Verify

```powershell
python src/check_env.py
```

Expected highlights:

- `Python 3.11.x`
- `torch ...` with `PyTorch compiled for CUDA 12.1`
- `torch.cuda.is_available() -> True`
- `GPU 0: NVIDIA GeForce RTX 3060 | 6.0 GB | compute capability 8.6`
- `NVIDIA RTX 3060 detected`
- `onnxruntime ...`

The script exits with code `1` if a required component is missing.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `torch.cuda.is_available() -> False` | Install a CUDA wheel, not the default CPU wheel. Update the NVIDIA driver. |
| `torch.version.cuda is None` | Same as above: the installed torch is CPU-only. |
| `No module named torch` after install | Activate `.venv` first; check `python -c "import sys; print(sys.executable)"`. |
| Python 3.13/3.14 install fails | Create the venv with 3.11 or 3.12; PyTorch wheel availability for very new versions can lag. |
| `CUDA out of memory` later | Use a 224 px input, batch size 16-32, AMP, and a small backbone (e.g. `resnet18`, `efficientnet_b0`). |
| `onnxruntime-gpu` still lists only CPU | Check `nvidia-smi`; install the CUDA/cuDNN versions expected by that onnxruntime release. |

## Training within 6 GB VRAM

- Input `224x224`, batch size 16-32, `torch.amp.autocast` + `GradScaler`.
- Freeze the backbone for the first epochs, then unfreeze the last block(s).
- Prefer `timm` models at `tf_efficientnet_b0` / `resnet18` / `mobilenetv3`.
- Save checkpoints to `models/` (ignored by git) and metrics/figures to
  `outputs/`.
