# Phase 3 - Transfer Learning Ablation Hypotheses

**Status:** pre-registered before the Phase 3 ablation runs.

**Scope:** ImageNet-pretrained `resnet18` transfer learning on the leak-free
`train` / `val` split in `data/processed/metadata.csv`. The `test` split is
reserved for the final held-out evaluation and is not used for training,
model selection or any of the ablation decisions below.

## 1. Backbone rationale

### Why ResNet-18?

- **Pretrained feature quality with a small budget.** The project has a few
  hundred labelled images per class at most, not ImageNet scale. Fine-tuning a
  strong ImageNet backbone is much more sample-efficient than training a CNN
  from scratch.
- **RTX 3060 / 6 GB VRAM compatibility.** ResNet-18 is ~11.7 M parameters and
  trains comfortably at 224 px with batch size 32 under mixed precision. This
  lets us run all seeds and ablations without trading away image resolution or
  batch size for memory.
- **Speed and reproducibility.** A full 20-epoch run is fast enough to repeat
  across seeds and across the controlled ablation matrix, which matters more
  for reliable conclusions than using a larger backbone once.
- **Strong residual features at multiple scales.** The later residual stage
  captures object-part and material cues (edges, packaging, texture), while the
  early stages capture generic low-level structure that transfers well from
  ImageNet.

ResNet-18 is therefore the smallest standard residual backbone that gives a
credible pretrained baseline for this dataset and hardware. Larger backbones
(ResNet-50, EfficientNet-B0/B3) are deferred until the data scale and the
ablation conclusions justify the extra compute.

### Why unfreeze `layer4 + fc` for Stage 2?

- `layer4` is the final residual stage, where features become task-specific
  enough to adapt to waste material and packaging appearance.
- The earlier stages (`conv1`, `bn1`, `layer1`, `layer2`, `layer3`) contain
  generic visual features that are usually better preserved when the labelled
  dataset is small. Freezing them also reduces the number of trainable
  parameters and overfitting risk.
- The classifier head (`fc`) is new and must always be trained.
- A differential learning rate of `lr * 0.1` for `layer4` and `lr` for `fc`
  lets the new head learn quickly while adapting `layer4` gently. This avoids
  destroying pretrained filters with the full head learning rate.
- Frozen BatchNorm statistics in the frozen stages are kept in eval mode during
  training so that running statistics do not drift for blocks whose parameters
  are not being optimised.

### Transfer stages

| Stage | Trainable parameters | Purpose |
|---|---|---|
| `frozen` | `fc` only | Measures how linearly separable the pretrained features already are. |
| `partial_finetune` | `layer4` + `fc` | Measures the benefit of task-specific adaptation while controlling capacity. |

## 2. Fixed reference configuration

Every ablation changes exactly one variable relative to this reference:

```text
arch            = resnet18 (ImageNet pretrained)
stage           = partial_finetune
aug_strategy    = strong
dropout         = 0.3
weight_decay    = 1e-2
optimizer       = AdamW
lr_schedule     = cosine
class_weights   = inverse class frequency
img_size        = 224
epochs          = 20
lr              = 1e-3
```

The reference runs are reused across the three ablations. Evaluation is
validation-only during the ablation phase. The primary metric is **validation
macro-F1**, with validation accuracy and loss reported as secondary metrics.
Results are reported as **mean ± std across seeds** (`42`, `123`, `999` by
default). The frozen stage is a single-seed control at the first ablation seed
(`42` by default), as specified in the experimental plan.

## 3. Pre-registered hypotheses

### Ablation 1 - Data augmentation (`basic` vs `strong`)

**Question:** Does a stronger augmentation pipeline improve generalisation
compared with a minimal resize + horizontal-flip pipeline?

**Hypothesis:** `strong` will outperform `basic` on mean validation macro-F1.
The expected gain is modest, roughly **+1 to +4 macro-F1 points**, because the
dataset contains variable phone cameras, lighting, framing and distances.
RandomResizedCrop, ShiftScaleRotate, ColorJitter and RandomBrightnessContrast
should reduce overfitting to specific backgrounds and capture conditions.
The gain should be largest for under-represented classes and for the partially
fine-tuned stage.

**Risk:** Very aggressive crops or colour changes can remove the object or
destroy material cues, especially for small e-waste and glass items. If
`strong` underperforms, the likely explanation is that the dataset is already
visually diverse enough and the pipeline is too destructive.

#### Result & Conclusion

- **Observed mean ± std (basic):** _TBD_
- **Observed mean ± std (strong / reference):** _TBD_
- **Δ Macro-F1 (basic - strong):** _TBD_
- **Conclusion:** _TBD_

### Ablation 2 - Regularization (`dropout=0.0, weight_decay=0.0` vs default)

**Question:** Are dropout and weight decay necessary to control overfitting on
this dataset?

**Hypothesis:** The default regularization (`dropout=0.3`,
`weight_decay=1e-2`) will outperform the unregularized configuration on mean
validation macro-F1. With only a few hundred training images, the model is
expected to overfit quickly without both dropout and weight decay. The expected
gain is roughly **+1 to +4 macro-F1 points**, with a smaller train-validation
gap.

**Risk:** Strong augmentation may already provide enough regularization, in
which case removing dropout and weight decay could be neutral. If the
unregularized model wins, the conclusion should be that the strong augmentation
pipeline is carrying most of the regularization burden and the dropout/weight
decay settings should be re-tuned rather than simply removed.

#### Result & Conclusion

- **Observed mean ± std (regularization off):** _TBD_
- **Observed mean ± std (default / reference):** _TBD_
- **Δ Macro-F1 (off - default):** _TBD_
- **Conclusion:** _TBD_

### Ablation 3 - Learning-rate schedule (`constant` vs `cosine`)

**Question:** Does cosine annealing improve final validation performance over a
constant learning rate?

**Hypothesis:** `cosine` will outperform `constant` on mean validation
macro-F1, with an expected gain of roughly **+1 to +3 macro-F1 points**.
Cosine annealing should allow larger early updates and then settle into a
lower-rate refinement phase, which is useful when only `layer4 + fc` are
trainable. The constant schedule is more likely to oscillate late in training
or stop improving before the epoch budget is exhausted.

**Risk:** With only 20 epochs and a relatively small trainable parameter count,
the schedule difference may be small. If `constant` wins, the conclusion should
be that the model converges early and the schedule is not the limiting factor.

#### Result & Conclusion

- **Observed mean ± std (constant):** _TBD_
- **Observed mean ± std (cosine / reference):** _TBD_
- **Δ Macro-F1 (constant - cosine):** _TBD_
- **Conclusion:** _TBD_

## 4. Transfer-stage comparison (Stage 1 vs Stage 2)

**Question:** How much does partial fine-tuning of `layer4` add over training
only the classifier head?

**Hypothesis:** `partial_finetune` will outperform `frozen` on mean validation
macro-F1. The frozen head is a linear probe on generic ImageNet features and
should already be surprisingly strong, but `layer4` adaptation should add
domain-specific material and packaging cues. The expected gain is roughly
**+3 to +8 macro-F1 points**.

**Risk:** With a small dataset, partial fine-tuning could overfit `layer4`.
If `frozen` is close to or better than `partial_finetune`, the next step should
be stronger regularization or a lower `layer4` learning rate, not unfreezing
more layers.

#### Result & Conclusion

- **Observed mean ± std (frozen, first ablation seed):** _TBD_
- **Observed mean ± std (partial_finetune / reference):** _TBD_
- **Δ Macro-F1 (frozen - partial_finetune):** _TBD_
- **Conclusion:** _TBD_

## 5. Decision rule and final reporting

- The winning final configuration is the group with the highest **mean
  validation macro-F1**, with standard deviation reported alongside it.
- A difference smaller than the seed-to-seed standard deviation should be
  treated as inconclusive, even if the mean is numerically higher.
- Test-set evaluation is performed exactly once after the final configuration
  is frozen. Test results must not be used to choose among ablations.
- All runs are appended to `outputs/logs/experiment_log.csv`; the orchestrator
  writes the consolidated comparison to
  `outputs/logs/experiment_summary.md`.

## 6. Dataset caveat at pre-registration time

The current curated split has no `other_reject` images in `train` and the
validation fallback session does not cover `ewaste` or `other_reject`. This
depresses absolute macro-F1 for every configuration in the same way, so it does
not invalidate the one-variable comparisons, but the absolute numbers should be
reported only after the dataset is completed and the class coverage is
re-checked. In particular, `other_reject` must be collected in a training
session before the final Phase 3 results are treated as the definitive
8-class result.

## 7. Overall result placeholder

- **Winning configuration:** _TBD_
- **Mean validation macro-F1 ± std:** _TBD_
- **Secondary validation accuracy / loss:** _TBD_
- **Final conclusion for the report:** _TBD_
