# Model Card - Smart Waste-Sorting Assistant

**Model version:** `[TBD_AFTER_FINAL_RUN]`
**Final checkpoint:** `models/[TBD_AFTER_FINAL_RUN].pt`
**ONNX artefacts:** `models/final_model_fp32.onnx`, `models/final_model_int8.onnx`
**Deployment config:** `configs/deployment.yaml`
**Primary users:** Vilnius households, students, and sustainability staff using a
browser on a CPU-only laptop.

> All `[TBD_AFTER_FINAL_RUN]` values must be replaced with the final
> multi-seed/held-out results before submission.

---

## 1. Intended Use & Users

### Intended use

The model accepts a single photo of a waste item and predicts one of eight
canonical waste classes. The app maps the prediction to a Vilnius bin or
collection point, shows the top-3 classes, and returns an **Unsure** state when
the maximum softmax confidence is below the tuned deployment threshold.

The model is a **decision-support and education tool**, not an authoritative
sorting authority. It is intended for:

- Households sorting everyday packaging, paper, glass, metal, organic waste and
  small electronics.
- Students and staff demonstrating image classification and responsible
  recycling.
- A CPU-only laptop demo through `app/app.py`, with no GPU or PyTorch runtime.

### Primary users

| User | Need | How the model helps |
|---|---|---|
| Vilnius resident | Quick bin suggestion | Upload a photo, read the banner and top-3 classes |
| Student / classmate | Run the demo without a GPU | CPU-only ONNX Runtime + Gradio app |
| Sustainability staff | Triage and education | Explainable predictions and confidence warnings |
| Project assessor | Reproduce results | Scripted training, evaluation and deployment pipeline |

### Out-of-scope use

- Automated industrial sorting or conveyor-belt control.
- Hazardous-waste compliance decisions without human confirmation.
- Identifying people, addresses, medical conditions or other personal data.
- Items that are not visible, heavily occluded, or outside the eight classes.
- Replacing official Vilnius sorting guidance or collection-point staff.

### Human oversight

Every prediction is advisory. Low-confidence photos must be handled as
**Unsure** and sorted manually. Hazardous items (batteries, electronics,
chemicals, medical waste, sharps) must always be double-checked with an
official collection point, regardless of the model's confidence.

---

## 2. Cost of Misclassification

Waste misclassification has asymmetric costs. A wrong recyclable prediction
can contaminate a recycling stream; a wrong residual prediction can remove
valuable material from recycling. Hazardous mistakes are the most serious.

| Error type | Example | Consequence | Severity |
|---|---|---|---|
| Hazardous item into recycling | Battery or e-waste predicted as plastic/metal | Fire, equipment damage, worker injury | **Critical** |
| Contamination of recyclables | Greasy pizza box predicted as paper | Whole batch rejected, extra processing cost | High |
| Recyclable into residual | Clean glass jar predicted as municipal | Lost material value, higher landfill use | Medium |
| Confusion between recyclables | Plastic predicted as paper | Wrong bin, user confusion, contamination | Medium |
| `other_reject` missed | Non-waste object predicted as a recyclable | Contamination and wasted user effort | Medium |
| Unsure over-triggered | Clear item flagged as unsure | Extra manual effort, lower convenience | Low |
| Unsure under-triggered | Wrong prediction accepted confidently | Wrong disposal decision | High |

Design response:

- The threshold sweep deliberately trades coverage for answered accuracy.
- The app shows confidence, top-3 alternatives and a manual-check warning.
- The model card and app disclaimer state that mistakes are possible.
- Hazardous categories are routed to collection-point guidance rather than a
  household bin.

**Measured error costs / error-cause distribution:**
`[TBD_AFTER_FINAL_RUN]` (see `outputs/logs/error_causes_summary.md`).

---

## 3. Class Definitions & Edge Cases

The canonical label space is defined in `configs/classes.yaml`. The model has
exactly eight outputs, in this index order.

| # | Class | Vilnius destination | Typical positives | Important edge cases |
|---:|---|---|---|---|
| 0 | `paper` | Blue Bin - Paper & Cardboard | Newspapers, office paper, flattened cardboard, paper bags | Greasy pizza boxes, waxed/plastic-lined coffee cups, receipts/thermal paper, dirty napkins and tissues are usually not recyclable as paper. |
| 1 | `plastic` | Yellow Bin - Plastic & Packaging / Taromatas | PET bottles, HDPE containers, plastic packaging, yogurt tubs | Black plastic, heavily food-soiled packaging, compostable bioplastics, plastic film and multi-layer pouches are ambiguous; check local rules. |
| 2 | `metal` | Yellow Bin - Metal Packaging / Taromatas | Drink cans, food tins, clean foil, metal lids | Aerosol/paint cans with residue, sharp cans, gas cylinders and large scrap metal require special handling. |
| 3 | `glass` | Green Bin - Glass / Taromatas | Bottles and jars (container glass) | Mirrors, ceramics, Pyrex/oven glass, light bulbs and broken glass are not container glass; handle sharps safely. |
| 4 | `ewaste` | E-Waste Collection Point / Store Drop-off | Phones, chargers, cables, small appliances, circuit boards | Batteries (especially lithium) are hazardous and must not go in household bins; large appliances need a collection point. |
| 5 | `organic` | Orange Bag / Food & Compost Bin | Food scraps, fruit/vegetable peels, garden waste, compostable food-soiled paper | Compostable plastics may not be accepted; meat, bones, liquids and packaging can be restricted. |
| 6 | `municipal` | Grey Bin - Mixed Residual Municipal Waste | Non-recyclable, heavily soiled or mixed-material items | Batteries, electronics, chemicals and medical waste are **not** municipal waste; they require special collection. |
| 7 | `other_reject` | Reject Class - Other or Not a Waste Item | Non-waste objects, unknown objects, items outside the seven streams | The app displays **Not a waste item / Other (Rejected)**; users should not force the item into a recycling bin. Hazardous items must go to a collection point. |

**Label ambiguity policy:** when a photo genuinely fits two classes, the team
uses the dominant material and the official Vilnius rule. Ambiguous photos are
moved to `uncertain_review` during collection and excluded from training. The
second-person cross-check records label changes in
`outputs/logs/label_crosscheck_50.csv`.

**Label noise / cross-check result:**
- Images reviewed: `[TBD_AFTER_FINAL_RUN]`
- Labels changed: `[TBD_AFTER_FINAL_RUN]`
- Agreement rate: `[TBD_AFTER_FINAL_RUN]`

---

## 4. Data Collection Protocol & Privacy/Consent Compliance

### Collection protocol

1. Photos are captured with team phones under indoor/outdoor mixed lighting.
2. `src/quick_sorter.py` assigns one of the eight classes, `uncertain_review`,
   or discard. It writes a session copy (plus an upload copy for the seven
   uploadable classes) and a `sorting_log.csv` audit row.
3. `src/audit_raw_data.py` checks class counts, corrupted files and
   near-duplicates (perceptual hash).
4. `src/prepare_dataset.py` scans `data/raw_onedrive/` and
   `data/team_sessions/`, skips duplicate upload copies and thumbnails, reads
   EXIF device/time, resizes to at most 512 px on the longest side, writes RGB
   JPEGs to `data/processed/images/<class>/`, and creates a whole-session split.
5. `src/label_crosscheck.py` provides an independent second-person review of a
   random sample (50 images by default, seed `42`).

### Metadata captured

`data/processed/metadata.csv` records `image_id`, project-relative `filepath`,
`class_label`, `class_id`, `collector`, `session_id`, `device`, `location`,
`lighting`, `split` and `capture_time`. The split summary is written to
`outputs/logs/split_summary.csv` and `.md`.

### Privacy and consent

- Only waste objects are photographed. The collection guide instructs
  collectors to avoid faces, documents, screens, addresses, licence plates and
  other personal information.
- Photos containing personal information are discarded during sorting and are
  never added to `data/processed/`.
- Team members consented to their session/collector names appearing in local
  metadata and the contribution log.
- `data/` is fully local and excluded from version control. Photos are not
  uploaded to AI services, cloud storage or the public repository.
- The model card, report and app use aggregate metrics only; no individual
  photos are published without team approval.
- The app does not intentionally store uploaded images. Gradio may create
  temporary upload files for the browser session; these are not part of the
  project dataset and should be cleared by the runtime or the user.

**Consent / ethics review status:** `[TBD_AFTER_FINAL_RUN]` (confirm that no
identifiable people or private documents remain in the processed set).

---

## 5. Leak-Free Split Definition

The split is **by whole session id / collector**, never by individual image.
This prevents near-duplicate photos from the same capture session appearing in
both training and evaluation.

- Test session: `teymur_session1`
- Validation session: `ayyoub_val` when present; otherwise whole OneDrive
  sessions are held out as a fallback until missing classes are covered.
- Train: all remaining sessions.
- Hard assertions in `prepare_dataset.choose_splits()` guarantee that train,
  validation and test session sets are disjoint.

### Current metadata snapshot

| Split | Session | Images |
|---|---|---:|
| train | `onedrive_team_k_kirill` | 387 |
| val | `onedrive_team_a_darya` (fallback) | 51 |
| test | `teymur_session1` | 59 |
| **Total** | | **497** |

Class coverage caveats at the time of writing:

- `train` contains no `other_reject` images.
- `val` contains no `ewaste` or `other_reject` images.
- `test` contains no `glass`, `ewaste` or `municipal` images.

These gaps mean macro-F1 is computed over classes with zero support in some
splits and absolute scores are depressed. Re-check
`outputs/logs/split_summary.md` after any dataset update and report the gaps as
a limitation.

**Final split counts and session ids:** `[TBD_AFTER_FINAL_RUN]` if the dataset
changes.

---

## 6. Validation & Test Metrics

### Validation protocol

- Used for model selection and threshold tuning only.
- Primary selection metric: **validation macro-F1**; accuracy and loss are
  secondary.
- Multi-seed results are reported as **mean ± std** across seeds `42`, `123`,
  `999`.
- Final configuration is frozen before the test split is opened.

### Selected configuration

| Item | Value |
|---|---|
| Architecture | ResNet-18 (ImageNet pretrained) |
| Transfer stage | `partial_finetune` (layer4 + fc) |
| Augmentation | `strong` |
| Dropout / weight decay | `0.3` / `1e-2` |
| LR schedule | `cosine` |
| Image size | `224` |
| Class weights | inverse frequency |
| Final checkpoint | `models/[TBD_AFTER_FINAL_RUN].pt` |

### Validation results

| Metric | Mean ± std (seeds 42/123/999) |
|---|---:|
| Validation accuracy | `[TBD_AFTER_FINAL_RUN]` |
| Validation macro-F1 | `[TBD_AFTER_FINAL_RUN]` |
| Validation loss | `[TBD_AFTER_FINAL_RUN]` |
| Best epoch | `[TBD_AFTER_FINAL_RUN]` |

Baseline vs transfer comparison:

| Model | Val accuracy | Val macro-F1 |
|---|---:|---:|
| `SmallWasteCNN` baseline | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| ResNet-18 transfer | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Evidence: `outputs/logs/experiment_summary.md`,
`outputs/logs/experiment_log.csv`.

### Held-out test results

Evaluated exactly once with the frozen checkpoint and deployment threshold.

| Metric | Value |
|---|---:|
| Test images | 59 |
| Overall accuracy (argmax) | `[TBD_AFTER_FINAL_RUN]` |
| Overall macro-F1 (argmax) | `[TBD_AFTER_FINAL_RUN]` |
| Coverage at threshold | `[TBD_AFTER_FINAL_RUN]` |
| Answered images | `[TBD_AFTER_FINAL_RUN]` |
| Unsure images | `[TBD_AFTER_FINAL_RUN]` |
| Accuracy on answered | `[TBD_AFTER_FINAL_RUN]` |
| Macro-F1 on answered | `[TBD_AFTER_FINAL_RUN]` |

Per-class test metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| paper | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| plastic | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| metal | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| glass | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| ewaste | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| organic | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| municipal | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| other_reject | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Top-3 confusions and error causes:

| Rank | True → predicted | Count | Share of errors |
|---:|---|---:|---:|
| 1 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| 2 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| 3 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Evidence: `outputs/logs/test_eval_summary.md`,
`outputs/logs/test_per_class_metrics.csv`,
`outputs/figures/test_confusion_matrix.png`,
`outputs/logs/test_errors.csv`, `outputs/logs/error_causes_summary.md`.

---

## 7. Stress-Set Results

The optional stress set targets conditions underrepresented in the curated
split: low light, motion blur, clutter, reflective packaging, unusual angles and
dirty items. It is stored as class subfolders under `data/stress_set/` and is
never used for training or threshold tuning.

**Stress-set composition:** `[TBD_AFTER_FINAL_RUN]` images across
`[TBD_AFTER_FINAL_RUN]` classes (list per-class counts).

| Metric | Stress set | Test set (reference) | Change |
|---|---:|---:|---:|
| Images | `[TBD_AFTER_FINAL_RUN]` | 59 | - |
| Overall accuracy | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Overall macro-F1 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Coverage at threshold | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Accuracy on answered | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Macro-F1 on answered | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Most common stress-set failures: `[TBD_AFTER_FINAL_RUN]`.

Interpretation: a stress-set drop is expected because the stress images violate
the training distribution. The important question is whether confidence falls
with accuracy and whether the **Unsure** path catches the hardest cases.

Evidence: `outputs/logs/stress_set_eval_summary.md`,
`outputs/logs/stress_set_per_class_metrics.csv`,
`outputs/figures/stress_set_confusion_matrix.png`.

---

## 8. Confidence Threshold ("Unsure") Trade-Off

### Method

`src/tune_threshold.py` runs inference on **validation rows only** and sweeps
softmax thresholds from `0.30` to `0.95` in `0.05` steps. For each threshold it
reports coverage, answered/unsure counts, accuracy on answered images and
macro-F1 on answered images. The recommended threshold maximises answered
accuracy subject to coverage at least `--min-coverage` (default `0.80`). The
result is written to `configs/deployment.yaml` as `confidence_threshold`.

### Deployment decision

| Item | Value |
|---|---|
| Minimum coverage | `0.80` |
| Recommended threshold | `[TBD_AFTER_FINAL_RUN]` |
| Validation coverage | `[TBD_AFTER_FINAL_RUN]` |
| Validation accuracy on answered | `[TBD_AFTER_FINAL_RUN]` |
| Validation macro-F1 on answered | `[TBD_AFTER_FINAL_RUN]` |
| Unsure count | `[TBD_AFTER_FINAL_RUN]` |

### Trade-off table

| Threshold | Coverage | Answered | Unsure | Accuracy (answered) | Macro-F1 (answered) |
|---:|---:|---:|---:|---:|---:|
| 0.50 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| 0.70 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| 0.80 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Recommended | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

### App behaviour

- `max_confidence < confidence_threshold` → **Unsure — please sort manually**
  with the confidence and threshold shown.
- Predicted class `other_reject` (and confidence above threshold) →
  **Not a waste item / Other (Rejected)**.
- Otherwise → predicted class, Vilnius bin recommendation and confidence.

Higher thresholds make the app safer but less useful. The chosen threshold is a
deployment decision, not a claim that low-confidence predictions are always
wrong.

Evidence: `outputs/logs/threshold_sweep.csv`,
`outputs/figures/threshold_coverage_accuracy.png`, `configs/deployment.yaml`.

---

## 9. Quantization Trade-Off

### Method

`src/export_and_quantize.py` exports FP32 ONNX with a dynamic batch axis
(opset 17, legacy exporter) and validates it with `onnx.checker`. It then runs
`quant_pre_process` and ONNX Runtime **static QDQ S8S8** quantization
(`QuantFormat.QDQ`, `activation_type=QInt8`, `weight_type=QInt8`) calibrated
only on `val` images.

`src/benchmark_onnx.py` compares FP32 and INT8 using
`CPUExecutionProvider` only, with 60 single-image runs after 10 warm-ups and
p95 latency reported alongside the median.

### Results

| Metric | FP32 ONNX | INT8 ONNX | Change |
|---|---:|---:|---:|
| File size (MB) | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Median CPU latency (ms) | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| p95 CPU latency (ms) | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Accuracy | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |
| Macro-F1 | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` | `[TBD_AFTER_FINAL_RUN]` |

Numerical parity:

| Check | Value |
|---|---:|
| Max absolute logit difference (PyTorch vs FP32 ONNX) | `[TBD_AFTER_FINAL_RUN]` |
| Mean absolute logit difference | `[TBD_AFTER_FINAL_RUN]` |
| Top-1 agreement (PyTorch vs FP32 ONNX) | `[TBD_AFTER_FINAL_RUN]` |
| INT8 top-1 agreement with FP32 | `[TBD_AFTER_FINAL_RUN]` |

### Interpretation

- INT8 targets **deployment size and memory**, not guaranteed speed. On CPUs
  without VNNI/AVX-512 quantized kernels, INT8 Conv can be slower than FP32
  even after a ~4× size reduction.
- The app defaults to INT8; users can switch to FP32 with
  `python app/app.py --model models/final_model_fp32.onnx`.
- Quantization must not be used to hide accuracy loss: report both accuracy and
  macro-F1 deltas.

Evidence: `outputs/logs/quantization_comparison.csv`,
`outputs/logs/quantization_comparison.md`.

---

## 10. Known Failure Cases & Limitations

### Dataset limitations

- Small dataset (`497` processed images at the time of writing) with strong
  class imbalance.
- `train` has zero `other_reject` images; `val` lacks `ewaste` and
  `other_reject`; `test` lacks `glass`, `ewaste` and `municipal`. Macro-F1 is
  therefore depressed and some classes are effectively unmeasured.
- The processed set is dominated by a small number of capture sessions and
  phone cameras. Background, lighting and framing shortcuts can be learned.
- `uncertain_review` images are excluded, so the model never learns to
  recognise genuinely ambiguous items.

### Visual failure modes

- Low light, motion blur, glare and reflections.
- Cluttered backgrounds or multiple objects in one photo.
- Transparent, black, shiny or multi-layer packaging.
- Dirty/greasy containers where the material cue is obscured.
- Very small e-waste components and cables.
- Unusual angles, partial occlusion and cropped objects.
- Objects outside the eight classes (out-of-distribution inputs).

### Behavioural / deployment limitations

- Softmax confidence is not perfectly calibrated; a high score can still be
  wrong.
- The threshold is tuned on a small validation split and may not transfer to
  every phone/camera.
- The app processes one image at a time and has no object detection or
  multi-item segmentation.
- CPU latency and INT8 speed vary by processor; INT8 is not automatically
  faster.
- The model does not know local collection schedules, temporary rules or
  hazardous-waste regulations.

### Safety-critical exclusions

Batteries, electronics, chemicals, medical waste, sharps and unknown objects
must be treated as hazardous or `other_reject` and confirmed with an official
collection point. The app cannot certify that an item is safe for a household
bin.

### Planned mitigations

- Collect `other_reject`, `ewaste`, `glass` and `municipal` examples for every
  split.
- Expand the stress set and report per-condition accuracy.
- Review the top confusions in `outputs/logs/test_errors.csv` and
  `outputs/logs/error_causes_summary.md`.
- Consider temperature scaling or a dedicated abstention model if confidence
  remains poorly calibrated.
- Re-run the threshold sweep whenever the checkpoint or data changes.

---

## 11. Maintenance & Reporting Checklist

- [ ] Final checkpoint selected by validation macro-F1.
- [ ] Threshold re-tuned on `val` only.
- [ ] Test split evaluated once; no test-driven tuning.
- [ ] Stress-set results inserted.
- [ ] Grad-CAM correct/wrong grids inserted.
- [ ] Error causes manually categorised and summarised.
- [ ] FP32/INT8 benchmark table inserted.
- [ ] Fresh-clone run completed on a clean environment.
- [ ] All `[TBD_AFTER_FINAL_RUN]` placeholders replaced.
- [ ] AI Coding Assistant Disclosure retained in `README.md`.
