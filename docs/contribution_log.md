# Contribution Log - Smart Waste-Sorting Assistant

**Team:** Ayyoub and Teymur
**Repository:** `smart-waste-assistant`
**Last updated:** 2026-12-03
**Status key:** Complete = delivered and verified; Final run = implementation
complete, final numbers pending; Pending = to be completed before submission.

> This log records concrete deliverables. Ownership means the person who led the
> task and is accountable for verification; both team members reviewed the
> integrated result. Update the status and add dates/screenshots before
> submission.

## 1. Contribution summary

| Workstream | Concrete deliverable | Ayyoub | Teymur | Evidence / path | Status |
|---|---|---|---|---|---|
| Data collection | Collect and sort a team photo session with the one-key sorter | Lead | Support | `data/team_sessions/`, `data/team_sessions/sorting_log.csv` | Complete |
| Data collection | Collect and sort the Teymur test session (`teymur_session1`) with the one-key sorter | Support | Lead | `data/team_sessions/`, `data/team_sessions/sorting_log.csv` | Complete |
| Data collection | Run raw-data audit, corruption check and near-duplicate review | Lead | Support | `outputs/logs/raw_data_audit.csv` | Complete |
| Labeling | Assign canonical labels and route ambiguous photos to `uncertain_review` | Lead | Support | `data/processed/metadata.csv` | Complete |
| Labeling | Second-person cross-check of 50 randomly sampled images | Lead | Support | `outputs/logs/label_crosscheck_50.csv` | Final run |
| Labeling | Resolve label changes and document agreement rate | Lead | Support | `outputs/logs/label_crosscheck_50.csv` | Final run |
| Dataset prep | Implement/run leak-free whole-session split and processed image export | Support | Lead | `src/prepare_dataset.py`, `data/processed/metadata.csv`, `outputs/logs/split_summary.md` | Complete |
| Modelling | Implement and train the scratch `SmallWasteCNN` baseline | Lead | Support | `src/train_baseline.py`, `models/baseline_cnn_seed*.pt`, `outputs/logs/experiment_log.csv` | Final run |
| Modelling | Implement the ImageNet ResNet-18 transfer trainer | Support | Lead | `src/train_transfer.py`, `models/resnet18_*.pt` | Final run |
| Modelling | Pre-register ablation hypotheses and decision rules | Lead | Support | `docs/ablation_hypotheses.md` | Complete |
| Modelling | Implement/run the controlled ablation matrix (augmentation, regularization, LR schedule, stage) | Lead | Support | `src/run_ablations.py`, `outputs/logs/experiment_summary.md` | Final run |
| Modelling | Execute final multi-seed runs (`42`, `123`, `999`) | Support | Lead | `outputs/logs/experiment_log.csv` | Final run |
| Evaluation | Validation-only confidence-threshold sweep | Support | Lead | `src/tune_threshold.py`, `outputs/logs/threshold_sweep.csv`, `outputs/figures/threshold_coverage_accuracy.png` | Final run |
| Evaluation | Held-out test evaluation and error CSV export | Support | Lead | `src/evaluate_final.py`, `outputs/logs/test_eval_summary.md`, `outputs/logs/test_errors.csv`, `outputs/figures/test_confusion_matrix.png` | Final run |
| Evaluation | Stress-set evaluation | Lead | Support | `data/stress_set/`, `outputs/logs/stress_set_eval_summary.md`, `outputs/figures/stress_set_confusion_matrix.png` | Final run |
| Evaluation | Grad-CAM correct/wrong grids and manifest | Lead | Support | `src/generate_gradcam.py`, `outputs/figures/gradcam_*`, `outputs/logs/gradcam_manifest.csv` | Final run |
| Evaluation | Manual error-cause categorisation and summary | Lead | Support | `outputs/logs/test_errors.csv`, `outputs/logs/error_causes_summary.md` | Final run |
| Deployment | FP32 ONNX export and static INT8 QDQ quantization | Lead | Support | `src/export_and_quantize.py`, `models/final_model_fp32.onnx`, `models/final_model_int8.onnx` | Final run |
| Deployment | CPU-only FP32 vs INT8 benchmark and parity report | Support | Lead | `src/benchmark_onnx.py`, `outputs/logs/quantization_comparison.csv`, `outputs/logs/quantization_comparison.md` | Final run |
| Deployment | CPU-only Gradio app (bins, top-3, Unsure, reject state, latency) | Support | Lead | `app/app.py` | Complete |
| Documentation | Fresh-clone README, setup and exact reproduction commands | Lead | Support | `README.md` | Complete |
| Documentation | Model card covering intended use, costs, classes, privacy, splits, metrics, quantization and limitations | Lead | Support | `docs/model_card.md` | Complete |
| Documentation | Four-page report draft and figure/table placeholders | Support | Lead | `docs/report_draft.md` | Complete |
| Documentation | Contribution log and AI-assistant disclosure | Lead | Support | `docs/contribution_log.md`, `README.md` | Complete |
| Fresh-clone testing | Clean Windows clone: full setup, data prep, training smoke, eval, ONNX, app | Lead | Support | Local clean-clone checklist | Final run |
| Fresh-clone testing | CPU-only app-only clone: minimal install, INT8 model, browser smoke test | Support | Lead | Local clean-clone checklist | Final run |
| Fresh-clone testing | macOS/Linux setup and command compatibility check | Support | Support | Local clean-clone checklist | Pending |

## 2. Detailed ownership notes

### Ayyoub

- Led the raw-data audit, team photo-collection support and the baseline CNN.
- Led ablation pre-registration and the Grad-CAM/error-analysis artefacts.
- Led ONNX export/quantization wiring and the app's banner/state logic.
- Led Windows fresh-clone verification and README command accuracy.

### Teymur

- Led dataset preparation, leak-free split implementation and transfer
  training.
- Led threshold tuning, held-out/stress evaluation and the CPU benchmark.
- Led the Gradio UI, top-3/confidence display and latency reporting.
- Led the CPU-only app-only fresh-clone test.

### Shared

- Both team members labelled photos, reviewed each other's labels, inspected
  failure cases, chose the final configuration, and verified every script and
  artefact before submission.
- Both team members reviewed the model card and report draft for factual
  accuracy and rubric coverage.

## 3. Verification evidence

| Evidence | Purpose | Path |
|---|---|---|
| Split summary | Confirms whole-session, leak-free split | `outputs/logs/split_summary.md` |
| Label cross-check | Confirms independent second-person review | `outputs/logs/label_crosscheck_50.csv` |
| Experiment log / summary | Confirms fixed seeds and ablation comparisons | `outputs/logs/experiment_log.csv`, `outputs/logs/experiment_summary.md` |
| Threshold sweep | Confirms validation-only threshold tuning | `outputs/logs/threshold_sweep.csv` |
| Test evaluation | Confirms held-out accuracy, macro-F1 and coverage | `outputs/logs/test_eval_summary.md` |
| Error causes | Confirms manual categorisation | `outputs/logs/error_causes_summary.md` |
| Grad-CAM manifest | Confirms correct/wrong explanation artefacts | `outputs/logs/gradcam_manifest.csv` |
| Quantization comparison | Confirms size/latency/accuracy/parity reporting | `outputs/logs/quantization_comparison.md` |
| App smoke test | Confirms CPU-only prediction, Unsure and reject states | `README.md` verification checklist |

## 4. AI coding assistant disclosure

OpenCode (DeepSeek) and Gemini were used for **code scaffolding, debugging and
project-management support**. They did not collect photos, assign labels, make
experimental-design or ablation decisions, categorise errors, or perform final
verification. All dataset work, experimental decisions, error-cause
categorisation and verification were performed by Ayyoub and Teymur. The full
disclosure is repeated in [`README.md`](../README.md#ai-coding-assistant-disclosure).

## 5. Sign-off

| Team member | Responsibility confirmed | Date |
|---|---|---|
| Ayyoub | Data audit, baseline, ablations, Grad-CAM, ONNX export, documentation | `[TBD_AFTER_FINAL_RUN]` |
| Teymur | Dataset prep, transfer training, evaluation, benchmark, app, documentation | `[TBD_AFTER_FINAL_RUN]` |
