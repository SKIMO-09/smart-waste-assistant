# Smart Waste-Sorting Assistant

Reproducible deep-learning project that classifies waste photos into **8
canonical Vilnius waste streams** and recommends the matching bin or collection
point. The repository contains the complete pipeline: collection and labelling
tools, leak-free dataset preparation, a scratch CNN baseline, ImageNet
transfer learning with controlled ablations, held-out and stress-set
evaluation, Grad-CAM explainability, ONNX export, static INT8 quantization,
CPU benchmarking, and a CPU-only Gradio web app.

> **The web app is advisory only.** It can make mistakes. Double-check
> ambiguous, dirty or hazardous items (batteries, electronics, chemicals,
> medical waste) with the official Vilnius sorting rules or a collection point.

## Contents

- [Canonical classes](#canonical-classes)
- [Repository layout](#repository-layout)
- [Quick start: app-only laptop](#quick-start-app-only-laptop)
- [Full development setup](#full-development-setup)
- [Data collection and labelling](#data-collection-and-labelling)
- [Reproducible training](#reproducible-training)
- [Evaluation, threshold tuning and Grad-CAM](#evaluation-threshold-tuning-and-grad-cam)
- [ONNX export, quantization and CPU app](#onnx-export-quantization-and-cpu-app)
- [End-to-end reproduction checklist](#end-to-end-reproduction-checklist)
- [Project documentation](#project-documentation)
- [Fixed seeds and determinism](#fixed-seeds-and-determinism)
- [AI Coding Assistant Disclosure](#ai-coding-assistant-disclosure)
- [Troubleshooting](#troubleshooting)

## Canonical classes

`configs/classes.yaml` is the single source of truth for class indices, bin
descriptions, sorter keyboard shortcuts, OneDrive folder names and raw-folder
mapping.

| # | Class | Vilnius destination |
|---:|---|---|
| 0 | `paper` | Blue Bin - Paper & Cardboard |
| 1 | `plastic` | Yellow Bin - Plastic & Packaging / Taromatas |
| 2 | `metal` | Yellow Bin - Metal Packaging / Taromatas |
| 3 | `glass` | Green Bin - Glass / Taromatas |
| 4 | `ewaste` | E-Waste Collection Point / Store Drop-off |
| 5 | `organic` | Orange Bag / Food & Compost Bin |
| 6 | `municipal` | Grey Bin - Mixed Residual Municipal Waste |
| 7 | `other_reject` | Reject Class - Other or Not a Waste Item |

`uncertain_review` is a ninth, **non-training** bucket for photos that need a
second look. It is always excluded from training and evaluation.

## Repository layout

```text
configs/classes.yaml          class indices, bin labels, raw-folder mapping
configs/deployment.yaml       tuned threshold + checkpoint/ONNX paths (generated)
src/quick_sorter.py           1-keystroke Tkinter photo sorter
src/audit_raw_data.py         class counts, corruption + near-duplicate audit
src/prepare_dataset.py        resize, deduplicate, leak-free session split
src/label_crosscheck.py       second-person review of 50 sampled labels
src/check_env.py              Python / PyTorch / CUDA / ONNX Runtime check
src/train_baseline.py         scratch SmallWasteCNN baseline
src/train_transfer.py         ImageNet ResNet-18 transfer learning
src/run_ablations.py          controlled Phase 3 ablation orchestrator
src/tune_threshold.py         validation-only confidence-threshold sweep
src/evaluate_final.py         held-out test / stress-set evaluation
src/generate_gradcam.py       correct/wrong Grad-CAM artefacts
src/summarize_errors.py       error-cause count report
src/export_and_quantize.py    FP32 ONNX export + static INT8 QDQ
src/benchmark_onnx.py         CPU-only FP32 vs INT8 benchmark
src/eval_utils.py             shared inference/checkpoint helpers
src/waste_config.py           shared config loader
app/app.py                    CPU-only Gradio web app
models/                       checkpoints and ONNX exports (local; do not commit)
outputs/figures/              plots and Grad-CAM images
outputs/logs/                 experiment, evaluation and audit logs
docs/                         setup, model card, report draft, contribution log
data/                         all photos/sessions (fully local, never committed)
```

`data/` is not part of a fresh clone. Each team member keeps the raw and
processed photos locally, or restores the team archive before running the
pipeline.

## Quick start: app-only laptop

A classmate on a non-GPU laptop can run the web app without installing
PyTorch, CUDA or the training stack. The app uses **ONNX Runtime
`CPUExecutionProvider` only**.

```powershell
# Windows PowerShell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install onnxruntime numpy pillow pyyaml gradio
```

```bash
# macOS / Linux
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install onnxruntime numpy pillow pyyaml gradio
```

Put `models/final_model_int8.onnx` (and optionally
`configs/deployment.yaml`) in the repository, then:

```bash
python app/app.py
# or choose the FP32 model / a custom port
python app/app.py --model models/final_model_fp32.onnx --server-port 7861
```

The app prints a local URL such as `http://127.0.0.1:7860`. It loads
`configs/classes.yaml` for class names and Vilnius bin labels, and
`configs/deployment.yaml` for the tuned `confidence_threshold`, `img_size` and
`arch`; if the deployment file is missing it falls back to threshold `0.50`,
image size `224` and ImageNet normalization.

## Full development setup

### 1. Prerequisites

- 64-bit **Python 3.11 or 3.12**. This project was tested with Python 3.11.9.
- **Windows + NVIDIA GPU (RTX 3060, 6 GB)** for training; macOS/Linux work for
  CPU training and the app.
- No GPU is required for evaluation, ONNX export, quantization, benchmarking
  or the web app.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If script execution is blocked:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
```

You can also run commands without activating:

```powershell
.\.venv\Scripts\python.exe src\check_env.py
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install PyTorch

Install PyTorch **before** `requirements.txt` so pip does not pull an
unintended CPU build.

**Windows/Linux with an NVIDIA GPU (CUDA 12.1 wheel):**

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Check <https://pytorch.org/get-started/locally/> if a newer CUDA wheel is
recommended for your driver. `cu118`, `cu121` and `cu124` wheels support the
RTX 3060.

**CPU-only laptop (training/evaluation without a GPU):**

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

**macOS (CPU or Apple Silicon MPS):**

```bash
python -m pip install torch torchvision torchaudio
```

### 4. Install project dependencies

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` contains the training, evaluation, ONNX and Gradio
dependencies. It does **not** install PyTorch; that is the separate step above.
`onnxruntime` is the CPU build, which is what the benchmark and app require.
Do not replace it with `onnxruntime-gpu` unless you are deliberately testing
GPU inference; the app forces `CPUExecutionProvider`.

### 5. Verify the environment

```bash
python src/check_env.py
```

Expected highlights on the training laptop: Python 3.11.x, a CUDA-enabled
`torch` build, `torch.cuda.is_available() -> True`, the RTX 3060 and ONNX
Runtime. A CPU-only laptop is expected to show a warning that CUDA and
`CUDAExecutionProvider` are unavailable; that is fine for the app.

## Data collection and labelling

All photos stay local. Do not commit `data/`; the `.gitignore` excludes it.

### 1. Sort photos with the one-key tool

```bash
python src/quick_sorter.py --collector teymur
python src/quick_sorter.py --input data/photos --collector ayyoub
```

Keys: `1`-`8` assign the eight canonical classes, `9` marks
`uncertain_review`, `0`/`Delete` discards, `Backspace` undoes, `Esc` quits.
For keys `1`-`7` and `9`, the sorter writes an upload copy to
`data/onedrive_upload_ready/<folder>/` and a session copy to
`data/team_sessions/<collector>_session1/<class>/`. Key `8` (`other_reject`)
is local-only and writes just the session copy. The sorter moves the original
to `data/inbox_processed/<collector>/` and appends to
`data/team_sessions/sorting_log.csv`.

### 2. Audit raw data

```bash
python src/audit_raw_data.py
# optional: tighter near-duplicate threshold
python src/audit_raw_data.py --threshold 3
```

Writes `outputs/logs/raw_data_audit.csv` with valid counts against the
150-image target, corrupted files and near-duplicates.

### 3. Build the leak-free processed dataset

```bash
python src/prepare_dataset.py --test-sessions teymur_session1 --val-sessions ayyoub_val
```

The script scans `data/raw_onedrive/` and `data/team_sessions/`, skips
duplicate upload copies and Telegram thumbnails, reads EXIF device/time,
resizes to at most 512 px on the longest side, writes RGB JPEGs to
`data/processed/images/<class>/`, and splits **strictly by whole session id**.
A session is never divided across train/val/test.

Outputs:

- `data/processed/metadata.csv`
- `outputs/logs/split_summary.csv`
- `outputs/logs/split_summary.md`

If the configured validation session is absent or does not cover every class,
the script holds out whole OneDrive sessions as a validation fallback (it never
splits a session). At the time of writing, the curated metadata contains
**387 train / 51 val / 59 test** images, with test = `teymur_session1`,
val = `onedrive_team_a_darya` (fallback) and train = `onedrive_team_k_kirill`.
Re-check `outputs/logs/split_summary.md` after any data change.

Known coverage caveats in the current metadata:

- `train` has no `other_reject` images.
- `val` has no `ewaste` or `other_reject` images.
- `test` has no `glass`, `ewaste` or `municipal` images.

These gaps depress absolute macro-F1 and must be reported as a limitation.

### 4. Second-person label cross-check

Run the review tool on a desktop session (Tkinter). The default sample is 50
images, seed `42`, and the default output is
`outputs/logs/label_crosscheck_50.csv`.

```bash
python src/label_crosscheck.py --reviewer ayyoub
python src/label_crosscheck.py --reviewer teymur --output outputs/logs/label_crosscheck_50_teymur.csv
```

Keys: `Enter`/`Space` confirms, `1`-`8` corrects the label, `Backspace` undoes,
`Esc` closes (progress is saved after each decision).

## Reproducible training

All multi-seed experiments use the fixed seed set **`42`, `123`, `999`**.
`train_baseline.py` and `train_transfer.py` default to seed `42` only, so pass
all three explicitly for final runs. `run_ablations.py` defaults to all three.

Use `--num-workers 0` on Windows (measured fastest there); `4` is reasonable on
macOS/Linux. The training scripts set Python, NumPy and PyTorch seeds and enable
cuDNN deterministic mode.

### Scratch CNN baseline

```bash
python src/train_baseline.py --seeds 42 123 999 --epochs 25 --batch-size 32 --lr 1e-3 --weight-decay 1e-4 --img-size 224 --use-class-weights --num-workers 0
```

Outputs:

- `models/baseline_cnn_seed{42,123,999}.pt`
- `outputs/logs/experiment_log.csv`

### ResNet-18 transfer-learning reference

```bash
python src/train_transfer.py --stage partial_finetune --aug-strategy strong --lr-schedule cosine --dropout 0.3 --weight-decay 1e-2 --seeds 42 123 999 --epochs 20 --batch-size 32 --lr 1e-3 --img-size 224 --use-class-weights --num-workers 0 --ablation-name reference
```

Outputs:

- `models/resnet18_partial_finetune_strong_cosine_reference_s{seed}_<timestamp>.pt`
- `outputs/logs/experiment_log.csv`

For a quick single-seed smoke test:

```bash
python src/train_transfer.py --stage frozen --seeds 42 --epochs 1 --num-workers 0 --ablation-name smoke
```

### Controlled ablations

```bash
python src/run_ablations.py --ablation-seeds 42 123 999 --epochs 20 --batch-size 32 --num-workers 0
```

The orchestrator runs the reference configuration, the frozen-stage control
(first ablation seed only, by design), and one-variable ablations for
augmentation (`basic` vs `strong`), regularization (`dropout=0` +
`weight_decay=0` vs defaults) and LR schedule (`constant` vs `cosine`). It reads
the run log and writes:

- `outputs/logs/experiment_summary.md`
- additional rows in `outputs/logs/experiment_log.csv`
- checkpoints in `models/`

Pre-registered hypotheses and decision rules are in
[`docs/ablation_hypotheses.md`](docs/ablation_hypotheses.md). The test split is
never used for ablation decisions or model selection.

## Evaluation, threshold tuning and Grad-CAM

Use the checkpoint with the best **validation macro-F1** from
`outputs/logs/experiment_summary.md` or `outputs/logs/experiment_log.csv`.
Commands below use `models/<best>.pt` as a placeholder for that path.

### 1. Tune the deployment confidence threshold (validation only)

```bash
python src/tune_threshold.py --checkpoint models/<best>.pt --min-coverage 0.80 --batch-size 32 --num-workers 0
```

Sweeps thresholds `0.30`-`0.95` in `0.05` steps on `val` rows only and selects
the highest answered accuracy with coverage at least `--min-coverage`.
Outputs:

- `outputs/logs/threshold_sweep.csv`
- `outputs/figures/threshold_coverage_accuracy.png`
- `configs/deployment.yaml` with `confidence_threshold`, `checkpoint_path`,
  `img_size` and `arch`

### 2. Final held-out test evaluation

```bash
python src/evaluate_final.py --checkpoint models/<best>.pt --split test --batch-size 32 --num-workers 0
```

If `--threshold` is omitted it reads `configs/deployment.yaml`; if that file is
missing it falls back to `0.50`. Outputs:

- `outputs/logs/test_eval_summary.md`
- `outputs/logs/test_per_class_metrics.csv`
- `outputs/logs/test_errors.csv`
- `outputs/figures/test_confusion_matrix.png`

The errors CSV contains
`image_id, filepath, true_label, pred_label, pred_confidence, top2_label,
top2_conf, error_cause, notes`. Fill `error_cause` and `notes` manually, then:

```bash
python src/summarize_errors.py --errors outputs/logs/test_errors.csv --output outputs/logs/error_causes_summary.md
```

### 3. Stress-set evaluation (optional)

Place hard-condition images in class subfolders:

```text
data/stress_set/
  paper/
  plastic/
  metal/
  glass/
  ewaste/
  organic/
  municipal/
  other_reject/
```

Then:

```bash
python src/evaluate_final.py --checkpoint models/<best>.pt --stress-dir data/stress_set --tag stress_set --batch-size 32 --num-workers 0
```

Outputs follow the same pattern with the `stress_set` tag, e.g.
`outputs/logs/stress_set_eval_summary.md` and
`outputs/figures/stress_set_confusion_matrix.png`.

### 4. Grad-CAM explainability

```bash
python src/generate_gradcam.py --checkpoint models/<best>.pt --split test --max-correct 12 --max-wrong 12 --seed 42 --batch-size 32 --num-workers 0
```

Outputs:

- `outputs/figures/gradcam/correct/*.png`
- `outputs/figures/gradcam/wrong/*.png`
- `outputs/figures/gradcam_correct_grid.png`
- `outputs/figures/gradcam_wrong_grid.png`
- `outputs/logs/gradcam_manifest.csv`

The target layer is `model.layer4[-1]` for ResNet-18 and the last convolution
block for `SmallWasteCNN`.

## ONNX export, quantization and CPU app

### 1. Export FP32 ONNX and quantize to static INT8

```bash
python src/export_and_quantize.py --checkpoint models/<best>.pt --output-dir models --calib-split val --opset 17
```

The exporter writes FP32 ONNX with a dynamic batch axis, validates it with
`onnx.checker`, runs `quant_pre_process`, calibrates on `val` images only, and
writes a QDQ S8S8 INT8 model. The test split is never used for calibration.

Outputs:

- `models/final_model_fp32.onnx`
- `models/final_model_int8.onnx`
- `configs/deployment.yaml` updated with `onnx_fp32_path` and
  `onnx_int8_path`

### 2. Benchmark FP32 vs INT8 on CPU

```bash
python src/benchmark_onnx.py --split test --repeats 60 --warmup 10 --batch-size 32
```

The benchmark uses `CPUExecutionProvider` only, reports file size, median and
p95 single-image latency, accuracy and macro-F1, and checks PyTorch vs FP32
ONNX numerical parity. It writes:

- `outputs/logs/quantization_comparison.csv`
- `outputs/logs/quantization_comparison.md`

### 3. Run the CPU-only web app

```bash
python app/app.py --model models/final_model_int8.onnx --server-port 7860
```

The app shows a bin recommendation banner, an **Unsure — please sort manually**
warning when confidence is below the tuned threshold, the
**Not a waste item / Other (Rejected)** state for `other_reject`, top-3 classes
with confidence scores, and CPU inference latency. It never imports PyTorch or
requires CUDA.

## End-to-end reproduction checklist

Run from the repository root after activating `.venv`:

1. `python src/check_env.py`
2. Restore or collect data under `data/` and run `python src/quick_sorter.py --collector <name>` as needed.
3. `python src/audit_raw_data.py`
4. `python src/prepare_dataset.py --test-sessions teymur_session1 --val-sessions ayyoub_val`
5. `python src/label_crosscheck.py --reviewer <second-person-name>`
6. `python src/train_baseline.py --seeds 42 123 999 --epochs 25 --use-class-weights --num-workers 0`
7. `python src/train_transfer.py --stage partial_finetune --aug-strategy strong --lr-schedule cosine --dropout 0.3 --weight-decay 1e-2 --seeds 42 123 999 --epochs 20 --use-class-weights --num-workers 0 --ablation-name reference`
8. `python src/run_ablations.py --ablation-seeds 42 123 999 --epochs 20 --num-workers 0`
9. Choose the best validation checkpoint, then `python src/tune_threshold.py --checkpoint models/<best>.pt --min-coverage 0.80 --num-workers 0`
10. `python src/evaluate_final.py --checkpoint models/<best>.pt --split test --num-workers 0`
11. Fill `error_cause` / `notes` in `outputs/logs/test_errors.csv`, then `python src/summarize_errors.py`
12. Optional: `python src/evaluate_final.py --checkpoint models/<best>.pt --stress-dir data/stress_set --tag stress_set --num-workers 0`
13. `python src/generate_gradcam.py --checkpoint models/<best>.pt --split test --num-workers 0`
14. `python src/export_and_quantize.py --checkpoint models/<best>.pt --calib-split val`
15. `python src/benchmark_onnx.py --split test`
16. `python app/app.py --model models/final_model_int8.onnx --server-port 7860`

The final report uses `outputs/logs/quantization_comparison.md`,
`outputs/logs/test_eval_summary.md`, `outputs/logs/experiment_summary.md` and
the figures in `outputs/figures/`.

## Project documentation

- [`docs/setup.md`](docs/setup.md) - Windows/RTX environment setup notes.
- [`docs/ablation_hypotheses.md`](docs/ablation_hypotheses.md) - pre-registered
  Phase 3 hypotheses and decision rules.
- [`docs/model_card.md`](docs/model_card.md) - intended use, class edge cases,
  privacy, leak-free split, metrics, threshold/quantization trade-offs and
  limitations.
- [`docs/report_draft.md`](docs/report_draft.md) - four-page report draft with
  figure and metric placeholders.
- [`docs/contribution_log.md`](docs/contribution_log.md) - Ayyoub/Teymur
  workstream ownership, verification evidence and sign-off.

## Fixed seeds and determinism

- **Fixed seed set: `42`, `123`, `999`.**
- `train_baseline.py` and `train_transfer.py` default to `42`; final runs must
  pass `--seeds 42 123 999`.
- `run_ablations.py` defaults to `--ablation-seeds 42 123 999`; the frozen-stage
  control uses the first seed (`42`) only, by design.
- `label_crosscheck.py` samples with seed `42` by default.
- `generate_gradcam.py` selects images with seed `42` by default.
- Both trainers call `random.seed`, `np.random.seed`, `torch.manual_seed`,
  `torch.cuda.manual_seed_all`, `cudnn.deterministic = True` and
  `cudnn.benchmark = False`.
- Exact bitwise reproducibility across different GPUs/driver versions is not
  guaranteed; report the seed set and environment with final results.

## AI Coding Assistant Disclosure

This project used AI coding assistants transparently during development:

- **OpenCode (DeepSeek)** was used for code scaffolding, refactoring,
  debugging, command-line interface wiring and project-management checklists.
- **Gemini** was used for scaffolding support, debugging suggestions, project
  planning and documentation review.

The team performed and remains responsible for **all dataset collection,
photo labelling, second-person label cross-checks, experimental design and
ablation decisions, error-cause categorisation, final metric selection, and
verification of every script and artefact**. AI-generated code and text were
reviewed, executed and corrected by the team before being accepted. No photos,
personal data or private team data were sent to AI services; only code and
generic documentation text were used.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No module named torch` | Activate `.venv` and confirm `python -c "import sys; print(sys.executable)"` points inside it. Install a PyTorch wheel. |
| `torch.cuda.is_available() -> False` | Install a CUDA wheel, update the NVIDIA driver, and check `nvidia-smi`. |
| `CUDA out of memory` | Keep `--img-size 224`, use `--batch-size 16`, and close other GPU processes. |
| `onnxruntime` lists only CPU | Expected for `onnxruntime`; the app and benchmark intentionally use `CPUExecutionProvider`. |
| `Config file not found` | Run commands from the repository root, or pass absolute `--metadata` / `--deployment-config` paths. |
| `Checkpoint not found` | Replace `models/<best>.pt` with the real run id printed in `outputs/logs/experiment_summary.md`. |
| `configs/deployment.yaml` missing | Run `src/tune_threshold.py` and `src/export_and_quantize.py`; the app falls back to threshold `0.50` until then. |
| Gradio cannot bind the port | Use `--server-port 7861` (or another free port). |
| Tkinter tool does not open | Run `quick_sorter.py` / `label_crosscheck.py` on a desktop session, not over headless SSH. |

## Status

- [x] Canonical class config + environment check
- [x] One-keystroke collection tool with undo and session log
- [x] Raw-data audit and leak-free session split
- [x] Second-person label cross-check tool
- [x] Scratch CNN baseline
- [x] ResNet-18 transfer learning + controlled ablations
- [x] Validation threshold tuning and held-out/stress evaluation
- [x] Grad-CAM explainability and error-cause summary
- [x] FP32 ONNX export + static INT8 QDQ quantization
- [x] CPU-only ONNX benchmark and Gradio web app
- [ ] Final multi-seed results pasted into the model card and report draft
