# Predictive Computational UI Evaluation Framework

## Goal

Build a context-aware, high-resolution Vision-Language Model (VLM) that predicts psychomotor friction from static UI pixels, using gaze and mouse-trajectory kinematics as supervision during training.

The framework is designed for information-dense interfaces where designers need objective pre-launch diagnostics of visual problems (for example, split-attention) without relying on:

- live user traffic,
- runtime telemetry instrumentation,
- or access to underlying DOM structure.

## Core Principle

Train on sessions where behavior is observable (gaze + cursor + clicks), then deploy on screenshots only.

- Training-time inputs: screenshot, patch geometry, gaze/fixation trajectories, mouse trajectories, optional metadata.
- Inference-time inputs: screenshot only.
- Inference-time outputs: global friction score, local risk heatmap, and typed warnings (split-attention, distraction funnels, low-salience targets).

## Data Assets in This Repository

Existing assets already support supervision:

- Full-page screenshots: `extracted/full-page-screenshots/full-page-screenshots/*.png`
- Mouse movement event streams: `extracted/mouse-movement-data/mouse-movement-data/*.csv`
- Fixation streams: `extracted/fixation-data/fixation-data/*.csv`
- Pupil streams: `extracted/pupil-data/pupil-data/*.csv`
- Patch-level aggregation tables: `processed/patch_events_long.csv`, `processed/patch_events_agg.csv`, `processed/patch_grid.csv`

## Problem Formulation

Let `I` be a screenshot and `B` be behavioral traces for that UI instance.

Train a model `f_theta(I)` to approximate `g(B)`, where `g` maps behavior into measurable friction outcomes:

- `F_global`: scalar psychomotor friction index.
- `H_local`: patch-level friction/risk values.
- `C_types`: multi-label visual problem classes.

At deployment, estimate `(F_global, H_local, C_types)` from `I` alone.

## Label Construction (Behavior-Derived Targets)

Construct labels from gaze/cursor kinematics in `processed` tables:

1. Global friction index (`F_global`)
Use a weighted sum of standardized terms: gaze dispersion entropy, fixation regressions (back-and-forth jumps), mean saccade distance to task-relevant clusters, mouse path inefficiency (actual path / shortest plausible path), click hesitation latency, and micro-corrections near targets.

2. Local patch friction (`H_local`)
Create per-patch targets from dwell, revisits, cursor deceleration, and local oscillation counts. Normalize within each UI to preserve relative hotspots.

3. Typed risk classes (`C_types`)
`split_attention_risk` captures alternating gaze between semantically coupled but spatially distant regions. `search_thrash_risk` captures broad scan with low commitment and repeated abandonments. `target_ambiguity_risk` captures high local cursor entropy before click. `banner_capture_risk` captures early high-salience attraction away from likely task path.

## Model Architecture

Use a high-resolution VLM encoder (image + optional textual prompt), with three prediction heads:

1. Global regression head
Predict `F_global` with Huber or MSE loss.

2. Patch map head
Predict `H_local` over a fixed patch grid with weighted BCE or focal loss plus smoothness regularization.

3. Multi-label classification head
Predict `C_types` with class-balanced sigmoid cross-entropy.

Recommended additions:

- Multi-scale visual tokens to preserve small UI artifacts (ads, labels, inline controls).
- Relative position encoding to model long-range dependencies causing split-attention.
- Uncertainty head (aleatoric variance) for risk calibration.

## Training Strategy

1. Pretrain/initialize
Start from a vision-language backbone already robust on documents/UI imagery.

2. Supervised fine-tuning
Input screenshot (and optional task prompt string if available) with targets `F_global`, `H_local`, and `C_types`. Use multi-task objective `L = w1 * L_global + w2 * L_local + w3 * L_types + w4 * L_uncertainty`.

3. Hard negative mining
Emphasize examples with near-identical layouts but different observed behavior. This improves context sensitivity beyond pure saliency.

4. Calibration
Fit isotonic or temperature scaling on validation splits for global score confidence, patch risk confidence, and class probability thresholds.

## Split-Attention Detection Mechanism

Operational definition:

- Two or more semantically linked information regions require joint reading,
- but are spatially separated enough to induce repeated gaze/cursor shuttling.

Derived training signal:

- Count bidirectional transitions between linked regions.
- Penalize long traversal distances and high revisit loops.
- Reward layouts with integrated clusters and low transition cost.

Model output:

- `split_attention_risk` probability,
- top contributing patch pairs,
- and a distance-weighted shuttling estimate.

## Inference Without Traffic or DOM

Given a single screenshot:

1. Tile/encode at training-consistent resolution and patch geometry.
2. Predict global friction score.
3. Predict patch-level heatmap.
4. Predict typed visual problem probabilities.
5. Generate design diagnostics:
For example: "High split-attention risk between patches A and K." and "Likely psychomotor bottleneck near CTA cluster."

This preserves a pure pixel pipeline suitable for design-time linting.

## Metrics

Primary:

- `R^2` / MAE for `F_global`.
- AUROC/AUPRC for each `C_types` class.
- Spearman correlation between predicted and observed patch rankings.

Secondary:

- Top-k hotspot overlap with empirical high-friction patches.
- Expected calibration error (ECE).
- Across-layout generalization (hold out entire UI templates).

## Deployment Pattern

Use as an offline design copilot:

1. Designer exports a static screen.
2. Framework returns friction report in seconds.
3. Team iterates layout before live experiments.

Recommended output schema:

- `friction_score`: float in `[0, 100]`
- `confidence`: float in `[0, 1]`
- `risk_types`: dictionary of class probabilities
- `heatmap`: patch-indexed risk tensor
- `evidence`: top contributing regions and distances

## Practical Integration in This Repo

Minimal next implementation steps:

1. Build a `training_labels.csv` from `processed/patch_events_long.csv` and raw fixation/mouse streams.
2. Add a training script that maps screenshot IDs to:
image tensor, `F_global`, `H_local`, and `C_types`.
3. Export inference artifacts:
`friction_report.json` and optional visualization overlay PNGs.

This turns the existing AdSERP data pipeline into a predictive, objective, pre-traffic UI friction evaluator.
