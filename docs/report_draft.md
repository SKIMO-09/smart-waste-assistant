# Smart Waste-Sorting Assistant: From Leak-Free Data to a CPU-Only Deployment

**Authors:** Ayyoub and Teymur
**Course / project:** `[TBD_AFTER_FINAL_RUN]`
**Date:** `[TBD_AFTER_FINAL_RUN]`
**Target length:** 4 pages (references and appendix excluded)
**Status:** Draft template. Insert final metrics and figures, then export to PDF.
**Suggested page budget:** 0.4 abstract, 1.0 §1, 1.0 §2, 1.1 §3, 0.9 §4,
0.4 references. If the draft runs long, compress Table 1 and move the
stress-set table to an appendix.

> Replace every `[TBD_AFTER_FINAL_RUN]` with the final multi-seed/held-out
> result. Keep the figure and table numbering consistent after insertion.

---

## Abstract

We present a reproducible waste-sorting assistant for Vilnius that classifies a
single phone photo into eight waste streams, recommends the matching bin or
collection point, and abstains with an **Unsure** warning when confidence is
low. The pipeline covers one-key collection, second-person label review, a
leak-free whole-session split, a scratch CNN baseline, ImageNet ResNet-18
transfer learning with controlled ablations, validation-only threshold tuning,
held-out and stress-set evaluation, Grad-CAM explanations and manual error-cause
analysis. The final model is exported to ONNX, statically quantized to INT8
(QDQ S8S8) and served by a CPU-only Gradio app that never imports PyTorch.
On the held-out test split the selected model reaches
`[TBD_AFTER_FINAL_RUN]` accuracy and `[TBD_AFTER_FINAL_RUN]` macro-F1, with
`[TBD_AFTER_FINAL_RUN]` coverage at the tuned threshold. INT8 reduces the model
from `[TBD_AFTER_FINAL_RUN]` MB to `[TBD_AFTER_FINAL_RUN]` MB, while CPU
latency and the accuracy trade-off are reported honestly. The main limitations
are class imbalance, missing classes in some splits, and the gap between the
curated test session and real-world capture conditions.

---

## 1. Problem Framing & Dataset Protocol

### 1.1 Problem and users

Vilnius residents face a fragmented sorting rule set: paper, plastic, metal,
glass, e-waste, organic waste, mixed residual waste and a reject class each
have different destinations. Mistakes contaminate recycling streams, and
hazardous items such as batteries can cause fires. The assistant targets
households, students and sustainability staff who need a quick, explainable
suggestion rather than an automated industrial sorter. It is explicitly
advisory: ambiguous or hazardous items must be checked manually.

The cost of errors is asymmetric. A battery predicted as plastic is a safety
risk; a clean jar predicted as residual waste loses material value; an
over-cautious **Unsure** result only adds manual effort. This motivates both a
confidence threshold and a visible top-3 list rather than a single forced label.

### 1.2 Classes and edge cases

The canonical label space in `configs/classes.yaml` is:

| # | Class | Vilnius destination | Main edge cases |
|---:|---|---|---|
| 0 | `paper` | Blue Bin - Paper & Cardboard | Greasy boxes, lined cups, receipts |
| 1 | `plastic` | Yellow Bin - Plastic & Packaging / Taromatas | Black plastic, dirty film, compostable plastic |
| 2 | `metal` | Yellow Bin - Metal Packaging / Taromatas | Aerosols, paint tins, sharp cans |
| 3 | `glass` | Green Bin - Glass / Taromatas | Mirrors, ceramics, Pyrex, bulbs |
| 4 | `ewaste` | E-Waste Collection Point / Store Drop-off | Batteries, cables, large appliances |
| 5 | `organic` | Orange Bag / Food & Compost Bin | Compostable packaging, meat/bones |
| 6 | `municipal` | Grey Bin - Mixed Residual Municipal Waste | Hazardous or medical waste is excluded |
| 7 | `other_reject` | Reject Class - Other or Not a Waste Item | Non-waste, unknown or out-of-scope objects |

`uncertain_review` is a non-training bucket for genuinely ambiguous photos. The
second-person cross-check changes `[TBD_AFTER_FINAL_RUN]` of
`[TBD_AFTER_FINAL_RUN]` reviewed labels, giving an agreement rate of
`[TBD_AFTER_FINAL_RUN]`.

### 1.3 Collection, privacy and labelling

Photos are captured by the team with phone cameras under mixed indoor/outdoor
conditions. `src/quick_sorter.py` assigns a label with one key, writes a
session copy (plus an upload copy for uploadable classes), moves the original
to a processed inbox, and appends an audit row to `sorting_log.csv`. `src/audit_raw_data.py` checks class counts,
corruption and near-duplicates. `src/prepare_dataset.py` then reads EXIF
device/time metadata, resizes to at most 512 px on the longest side, writes RGB
JPEGs to `data/processed/images/<class>/`, and records the split in
`data/processed/metadata.csv`.

Privacy is handled by construction: only waste objects are photographed;
photos containing faces, documents, screens, addresses or other personal
information are discarded; `data/` is fully local and excluded from version
control; no photos are sent to AI services. Team members consented to local
session/collector metadata and to the contribution log. The app does not
intentionally persist uploads; Gradio may create temporary files for the
browser session, which are not part of the project dataset.

### 1.4 Leak-free split

The split is by **whole session id / collector**, so near-duplicate photos from
one capture session cannot appear in both training and evaluation. Test is
`teymur_session1`; validation is `ayyoub_val` when present, otherwise whole
OneDrive sessions are held out as a fallback until missing classes are covered.
Hard assertions in `prepare_dataset.choose_splits()` guarantee disjoint session
sets.

At the time of writing, `metadata.csv` contains **387 train / 51 val / 59
test** images (497 total). Train has no `other_reject`; validation has no
`ewaste` or `other_reject`; test has no `glass`, `ewaste` or `municipal`. These
gaps depress macro-F1 and mean that some classes are effectively unmeasured.
They are reported as a limitation, not hidden. Final counts after any data
update: `[TBD_AFTER_FINAL_RUN]`.

---

## 2. Modelling & Controlled Ablations

### 2.1 Baseline and transfer model

The scratch baseline is `SmallWasteCNN`: four Conv-BatchNorm-ReLU-MaxPool
blocks (`32-64-128-256` channels), global average pooling, dropout and a linear
head, trained with AdamW and class-weighted cross-entropy. It establishes how
much a small from-scratch model can learn from a few hundred images.

The main model is an ImageNet-pretrained ResNet-18 with a new
`Dropout -> Linear(512, 8)` head. Two stages are compared:

- `frozen`: train only the classifier head (linear probe).
- `partial_finetune`: train `layer4` at `lr * 0.1` and the head at `lr`; all
  earlier layers and frozen BatchNorm statistics stay fixed.

### 2.2 Fixed reference configuration and seeds

Every ablation changes exactly one variable relative to the reference:

| Setting | Reference value |
|---|---|
| Architecture | `resnet18` (ImageNet pretrained) |
| Stage | `partial_finetune` |
| Augmentation | `strong` |
| Dropout / weight decay | `0.3` / `1e-2` |
| Optimizer / LR | AdamW / `1e-3` |
| LR schedule | `cosine` |
| Class weights | inverse class frequency |
| Image size | `224` |
| Epochs / batch size | `20` / `32` |

Multi-seed runs use the fixed seed set **`42`, `123`, `999`**. The baseline and
transfer trainers set Python, NumPy and PyTorch seeds and enable deterministic
cuDNN behaviour. The frozen-stage control uses seed `42` only by design; the
multi-seed ablations use all three seeds. The primary metric is **validation
macro-F1**; accuracy and loss are secondary. The test split is never used for
training, model selection or ablation decisions.

### 2.3 Pre-registered ablations

Hypotheses were frozen before running in `docs/ablation_hypotheses.md`:

1. **Augmentation:** `strong` should beat `basic` by roughly +1 to +4 macro-F1
   points because capture conditions vary.
2. **Regularization:** default dropout + weight decay should beat turning both
   off by roughly +1 to +4 macro-F1 points, because the dataset is small.
3. **LR schedule:** cosine should beat constant by roughly +1 to +3 points.
4. **Transfer stage:** partial fine-tuning should beat frozen by roughly +3 to
   +8 points.

### 2.4 Results

| Comparison | Setting A (mean ± std) | Setting B (mean ± std) | Δ macro-F1 | Conclusion |
|---|---|---|---:|---|
| Augmentation | basic `[TBD_AFTER_FINAL_RUN]` | strong `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Regularization | off `[TBD_AFTER_FINAL_RUN]` | default `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| LR schedule | constant `[TBD_AFTER_FINAL_RUN]` | cosine `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Transfer stage | frozen `[TBD_AFTER_FINAL_RUN]` | partial `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Baseline vs transfer | SmallWasteCNN `[TBD_AFTER_FINAL_RUN]` | ResNet-18 `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

A difference smaller than the seed-to-seed standard deviation is treated as
inconclusive. The winning group by mean validation macro-F1 is
`[TBD_AFTER_FINAL_RUN]`, with mean ± std
`[TBD_AFTER_FINAL_RUN]`. Evidence:
`outputs/logs/experiment_summary.md` and `outputs/logs/experiment_log.csv`.

---

## 3. Held-Out Evaluation, Stress Set, Grad-CAM & Error Fix

### 3.1 Held-out test protocol

After freezing the configuration and threshold, the test split is opened
exactly once. Overall accuracy and macro-F1 use the top-1 argmax for every
image; the threshold only affects coverage and answered-sample metrics. The
final checkpoint is `models/[TBD_AFTER_FINAL_RUN].pt`.

| Metric | Value |
|---|---:|
| Test images | 59 |
| Overall accuracy (argmax) | `[TBD_AFTER_FINAL_RUN]` |
| Overall macro-F1 (argmax) | `[TBD_AFTER_FINAL_RUN]` |
| Coverage at threshold | `[TBD_AFTER_FINAL_RUN]` |
| Answered / unsure | `[TBD_AFTER_FINAL_RUN]` / `[TBD_AFTER_FINAL_RUN]` |
| Accuracy on answered | `[TBD_AFTER_FINAL_RUN]` |
| Macro-F1 on answered | `[TBD_AFTER_FINAL_RUN]` |

Top-3 confusions: `[TBD_AFTER_FINAL_RUN]`. Per-class metrics and the full
confusion matrix are in `outputs/logs/test_per_class_metrics.csv`,
`outputs/logs/test_eval_summary.md` and
`outputs/figures/test_confusion_matrix.png`.

![Held-out test confusion matrix](../outputs/figures/test_confusion_matrix.png)

*Figure 1. Test confusion matrix (n = 59). Insert the final figure and replace
this caption with the dominant confusion pattern: `[TBD_AFTER_FINAL_RUN]`.*

### 3.2 Confidence threshold and the Unsure path

The threshold is tuned on **validation only**. The sweep covers `0.30`-`0.95`
in `0.05` steps and selects the highest answered accuracy with coverage at
least `0.80`. The deployment threshold is
`[TBD_AFTER_FINAL_RUN]`; validation coverage is
`[TBD_AFTER_FINAL_RUN]`, answered accuracy is `[TBD_AFTER_FINAL_RUN]`, and
macro-F1 on answered is `[TBD_AFTER_FINAL_RUN]`.

![Validation threshold trade-off](../outputs/figures/threshold_coverage_accuracy.png)

*Figure 2. Validation coverage versus answered accuracy and macro-F1. Mark the
selected threshold and explain the coverage/quality trade-off:
`[TBD_AFTER_FINAL_RUN]`.*

In the app, `max_confidence < confidence_threshold` produces **Unsure — please
sort manually** with the score and threshold; `other_reject` produces **Not a
waste item / Other (Rejected)**; otherwise the app shows the class, bin
recommendation and confidence.

### 3.3 Stress set

The stress set contains hard conditions (low light, blur, clutter, reflective
or dirty packaging, unusual angles) in class subfolders under
`data/stress_set/`. It is never used for training or tuning.

| Metric | Stress set | Test set | Change |
|---|---:|---:|---:|
| Images | `[TBD_AFTER_FINAL_RUN]` | 59 | - |
| Overall accuracy | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Overall macro-F1 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Coverage | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Accuracy on answered | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

The key question is whether confidence falls with accuracy, so the **Unsure**
path catches the hardest cases instead of returning a confident wrong bin.
Stress evidence: `outputs/logs/stress_set_eval_summary.md`.

### 3.4 Grad-CAM and error-cause analysis

Grad-CAM targets `model.layer4[-1]` for ResNet-18 and the final convolution
block for `SmallWasteCNN`. The script samples up to 12 correct and 12 wrong
predictions and writes individual overlays plus 2×5 grids.

![Grad-CAM correct predictions](../outputs/figures/gradcam_correct_grid.png)

*Figure 3a. Correct predictions. Describe whether attention falls on the
object/material rather than the background: `[TBD_AFTER_FINAL_RUN]`.*

![Grad-CAM wrong predictions](../outputs/figures/gradcam_wrong_grid.png)

*Figure 3b. Wrong predictions. Identify the dominant shortcut or confusion:
`[TBD_AFTER_FINAL_RUN]`.*

Every test error is exported to `outputs/logs/test_errors.csv` with the true
label, prediction, confidence, runner-up and two blank columns for manual
`error_cause` and `notes`. After manual categorisation,
`src/summarize_errors.py` produces
`outputs/logs/error_causes_summary.md`.

| Error cause | Count | Share |
|---|---:|---:|
| `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Remediation plan: `[TBD_AFTER_FINAL_RUN]` (e.g. collect more examples of the
dominant confusion, add a stress subset, adjust the threshold, or add a manual
hazard warning).

---

## 4. ONNX Quantization, CPU App & Limitations

### 4.1 Export and static INT8 quantization

`src/export_and_quantize.py` exports FP32 ONNX with a dynamic batch axis
(opset 17, legacy exporter) and validates the graph with `onnx.checker`. It
then runs `quant_pre_process` and ONNX Runtime **static QDQ S8S8**
quantization (`activation_type=QInt8`, `weight_type=QInt8`), calibrated on
validation images only. The test split is never used for calibration.

`src/benchmark_onnx.py` compares FP32 and INT8 using
`CPUExecutionProvider` only. It reports file size, median and p95 single-image
latency (60 runs after 10 warm-ups), accuracy, macro-F1, and PyTorch-vs-FP32
parity.

| Metric | FP32 ONNX | INT8 ONNX | Change |
|---|---:|---:|---:|
| File size (MB) | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Median CPU latency (ms) | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| p95 CPU latency (ms) | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Accuracy | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Macro-F1 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Parity: max absolute logit difference `[TBD_AFTER_FINAL_RUN]`, mean absolute
difference `[TBD_AFTER_FINAL_RUN]`, top-1 agreement
`[TBD_AFTER_FINAL_RUN]`, INT8 top-1 agreement with FP32
`[TBD_AFTER_FINAL_RUN]`.

INT8 is a size/memory optimisation, not a guaranteed speedup. On CPUs without
VNNI/AVX-512 quantized kernels, QDQ Conv can be slower than FP32; the report
states the measured result rather than assuming a speedup. Evidence:
`outputs/logs/quantization_comparison.md`.

### 4.2 CPU-only app

`app/app.py` loads the INT8 ONNX model with `CPUExecutionProvider` only and
uses only ONNX Runtime, Pillow, NumPy, PyYAML and Gradio at runtime; PyTorch and
CUDA are not imported. It reads class names and Vilnius bin labels from
`configs/classes.yaml`, and the tuned threshold, image size and architecture
from `configs/deployment.yaml` (falling back to `0.50`, `224`, `resnet18` if
missing). Preprocessing is the same PIL resize + ImageNet normalization used by
`eval_utils.inference_transform`.

The UI shows a bin-recommendation banner, the **Unsure** warning, the
**other_reject** state, top-3 classes with confidence and CPU latency. Run it
with:

```bash
python app/app.py --model models/final_model_int8.onnx --server-port 7860
```

### 4.3 Limitations and future work

The main limitations are dataset scale and coverage: 497 images, missing
classes in some splits, a small number of capture sessions, and no
`other_reject` examples in training. The test session is also a different
collector/device domain, so the result measures cross-session generalisation
rather than random-image generalisation. Confidence is not perfectly
calibrated, hazardous items remain safety-critical, and the model has no
object detection for multiple items.

Future work: collect balanced `other_reject`, `ewaste`, `glass` and `municipal`
examples; expand the stress set; try temperature scaling or a dedicated
abstention head; compare ResNet-18 with EfficientNet/MobileNet under the same
leak-free protocol; and repeat the CPU benchmark on the target classroom
laptops. The deployment artefact should be re-quantized and re-thresholded
whenever the checkpoint or data changes.

---

## References

1. He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for
   Image Recognition. CVPR.
2. Selvaraju, R. R. et al. (2017). Grad-CAM: Visual Explanations from Deep
   Networks via Gradient-based Localization. ICCV.
3. Jacob, B. et al. (2018). Quantization and Training of Neural Networks for
   Efficient Integer-Arithmetic-Only Inference. CVPR.
4. ONNX Runtime documentation: quantization and `CPUExecutionProvider`.
5. Vilnius waste-sorting guidance: `[TBD_AFTER_FINAL_RUN]` (insert the official
   source URL used by the team).

---

## Insertion checklist before PDF export

- [ ] Replace every `[TBD_AFTER_FINAL_RUN]`.
- [ ] Insert the final test confusion matrix as Figure 1.
- [ ] Insert the threshold trade-off plot as Figure 2.
- [ ] Insert the Grad-CAM correct/wrong grids as Figure 3a/3b.
- [ ] Keep the report within 4 pages; move the references to page 5 if needed.
- [ ] Confirm that every claim matches `outputs/logs/` and `configs/`.
- [ ] Confirm that test numbers were produced once, after freezing the model.
