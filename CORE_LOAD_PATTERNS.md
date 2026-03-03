# Core Attention/ECL Patterns (Locked Set)

This is the approved high-confidence pattern set for region-level visual load heatmaps, selected from existing gaze/mouse literature and prioritized for implementation in this repository.

## Tier 1 (Primary Signals)

1. Split-attention transition load
- Definition: repeated bidirectional transitions between semantically linked but spatially separated regions.
- Patch proxy: transition count between patch pairs, weighted by patch-center distance.
- Why included: strongest direct link to extraneous load from split-attention/contiguity literature.

2. Gaze regression/revisit pressure
- Definition: frequent backtracking and revisits during information integration.
- Patch proxy: per-patch revisit count and incoming regressive transitions.
- Why included: robust indicator of integration difficulty.

3. Pupil workload elevation
- Definition: baseline-adjusted pupil dilation increase during the trial.
- Patch proxy: distribute trial-level pupil z-delta to attended patches by fixation-time share.
- Why included: most consistent physiological workload marker.

4. Mouse hesitation and submovement density
- Definition: delayed commitment and corrective micro-motions before click/selection.
- Patch proxy: hesitation latency, direction reversals, short stop-go bursts near patch.
- Why included: repeatedly linked to higher cognitive workload in mouse-trajectory work.

## Tier 2 (Secondary Signals)

5. Local path inefficiency
- Definition: actual cursor path length exceeds shortest plausible path around target region.
- Patch proxy: inefficiency ratio for trajectories traversing patch.

6. Fixation dwell outlier load
- Definition: unusually long fixations in a region under search/integration tasks.
- Patch proxy: long-fixation dwell proportion per patch.

7. AOI/patch transition entropy
- Definition: high uncertainty / broad scan behavior across many regions.
- Patch proxy: entropy of outgoing transitions from patch.

8. Early distractor capture
- Definition: initial attention diverted to non-task regions (for example ads/banner-like salience).
- Patch proxy: first-N-second fixation/cursor mass on non-task-likely patches.

## Heatmap Target Construction

For each `(record_id, patch_id)`, compute standardized feature values and define:

`load_patch = sum_i (w_i * z_i)`

Then min-max normalize within each `record_id` to `[0, 1]` for the final heatmap intensity.

## Initial Weighting

- Neutral initialization: all 8 features start at equal weight (`0.125` each).
- Final production weights are learned from data under constraints:
- `w_i >= 0`
- `sum_i w_i = 1`

See [`EVIDENCE_FIRST_VALIDATION_PROTOCOL.md`](/home/faria-ahmed/BadUI/AdSERP/EVIDENCE_FIRST_VALIDATION_PROTOCOL.md) for the required fitting and holdout validation process.
