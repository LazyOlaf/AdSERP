# Evidence-First Validation Protocol (No Reinvention Mode)

This protocol defines how to use established gaze/mouse workload patterns while avoiding ad-hoc metric invention.

## Objective

Use literature-supported feature families, then learn only the combination weights and calibration from data with strict holdout evaluation.

## Locked Inputs

- Pattern families in [`CORE_LOAD_PATTERNS.md`](/home/faria-ahmed/BadUI/AdSERP/CORE_LOAD_PATTERNS.md)
- Neutral config in [`core_load_pattern_config.json`](/home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json)

## What Is Fixed vs Learned

Fixed:
- Feature definitions (split-attention transitions, revisit pressure, pupil elevation, hesitation/submovements, etc.)
- Per-record z-score feature standardization
- Per-record min-max patch target scaling
- Non-negative weighted sum form

Learned:
- Final feature weights under constraints:
- `w_i >= 0`
- `sum_i w_i = 1`
- Optional intercept term

## Global and Local Scores

Patch heatmap score:
- `load_patch = sum_i(w_i * z_i_patch)`
- Min-max normalize `load_patch` within each record to `[0, 1]`

Global friction score:
- `friction_global_raw = mean(top_k_percent(load_patch, k=20))`
- `friction_score_0_100 = 100 * friction_global_raw`

Rationale:
- Top-k mean is robust to noisy low-load background patches.
- Produces interpretable severity from "most problematic regions".

## Data Splitting (Critical)

Do not random-split events. Split by layout/template families to test generalization:

1. Train: 70%
2. Validation: 15%
3. Test: 15%

All records from one template family must stay in one split.

## Fitting Procedure

1. Extract per-patch standardized feature matrix `X` and empirical target `y` (behavior-derived load proxy).
2. Fit constrained regression on train:
- Non-negative least squares with simplex projection, or constrained elastic net.
3. Select regularization on validation.
4. Freeze weights.
5. Report once on held-out test.

## Required Baselines

To claim value beyond heuristics, compare against:

1. Equal-weight baseline (current neutral config)
2. Saliency-only baseline
3. Click-density-only baseline
4. Single-best-feature baselines (pupil-only, split-attention-only, mouse-only)

## Required Metrics

Patch-level:
- Spearman rank correlation (predicted vs empirical patch load)
- Top-k hotspot overlap (k = 5%, 10%, 20%)
- MAE

Global:
- MAE and `R^2` for friction score
- Calibration error (ECE after scaling)

Classification (if typed risks enabled):
- AUROC/AUPRC per class

## Acceptance Gates

Production eligibility requires:

1. Learned model outperforms equal-weight baseline on test for:
- Spearman
- hotspot overlap
2. Calibration error below baseline after scaling
3. No severe failure on any major template family

## Traceability

For each released model artifact, store:

- feature config hash
- learned weights
- split manifest
- metric report
- calibration parameters

This keeps the method evidence-grounded and auditable.

