# AdSERP Processing Pipeline

This folder is prepared for downloading and processing AdSERP into patch-level cursor/gaze tables for CogAgent workflows.

## Predictive UI Friction Framework (Pixel-Only Inference)

This repository now supports a predictive computational UI evaluation framework for information-dense interfaces:

- Supervise a high-resolution Vision-Language Model (VLM) with observed gaze and mouse-trajectory kinematics.
- Learn context-aware visual problem signals (for example: split-attention, visual search thrash, target ambiguity).
- Infer objective psychomotor friction directly from static screenshots, without live user traffic or DOM access.

See [`PREDICTIVE_UI_FRICTION_FRAMEWORK.md`](/home/faria-ahmed/BadUI/AdSERP/PREDICTIVE_UI_FRICTION_FRAMEWORK.md) for model design, labels, training setup, and deployment protocol.
Use [`CORE_LOAD_PATTERNS.md`](/home/faria-ahmed/BadUI/AdSERP/CORE_LOAD_PATTERNS.md) and [`core_load_pattern_config.json`](/home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json) as the locked pattern set and initial weighting for patch heatmap target creation.
Use [`EVIDENCE_FIRST_VALIDATION_PROTOCOL.md`](/home/faria-ahmed/BadUI/AdSERP/EVIDENCE_FIRST_VALIDATION_PROTOCOL.md) for constrained weight learning, holdout evaluation, and release gates.

## 1) Download AdSERP from Zenodo

```bash
python /home/faria-ahmed/BadUI/apchis-guidaeta/src/guidaeta/adserp_pipeline.py \
  download \
  --record-id 15236546 \
  --out-dir /home/faria-ahmed/BadUI/AdSERP \
  --include trial-metadata \
  --include serps \
  --include mouse-movement-data \
  --include ad-boundary-data \
  --include pupil-data \
  --include full-page-screenshots \
  --include fixation-data
```

Expected outputs:
- `/home/faria-ahmed/BadUI/AdSERP/raw/*`
- `/home/faria-ahmed/BadUI/AdSERP/extracted/*` (if ZIP files are present)
- `/home/faria-ahmed/BadUI/AdSERP/download_manifest.json`
- This selective command intentionally skips large recording-only archives.

## 2) Build patch-level tables

```bash
python /home/faria-ahmed/BadUI/apchis-guidaeta/src/guidaeta/adserp_pipeline.py \
  process \
  --dataset-root /home/faria-ahmed/BadUI/AdSERP/extracted \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/processed \
  --patch-width 64 \
  --patch-height 64 \
  --fallback-width 1280 \
  --fallback-height 720
```

Expected outputs:
- `patch_events_long.csv`: per-event normalized coords + assigned patch id.
- `patch_events_agg.csv`: patch hit counts by `(record_id, modality, patch_id)`.
- `patch_grid.csv`: patch bounding boxes in pixel and normalized coordinates.
- `processing_summary.json`: run summary.

## Notes

- Patch size is intentionally configurable and can be changed after deciding CogAgent patch geometry.
- Keep the same patch size during training and inference for consistency.

## 3) Learn weights and score heatmaps

First build the patch-level training table (feature IDs + `empirical_load` target):

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/build_training_labels_patch_load.py \
  --root /home/faria-ahmed/BadUI/AdSERP \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --out-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --out-summary /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.summary.json
```

Then learn weights and score:

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/learn_load_weights.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --target-col empirical_load \
  --out-json /home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json

python /home/faria-ahmed/BadUI/AdSERP/scripts/compute_load_scores.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --weights-json /home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json \
  --out-patch-csv /home/faria-ahmed/BadUI/AdSERP/processed/patch_load_scores.csv \
  --out-global-csv /home/faria-ahmed/BadUI/AdSERP/processed/global_friction_scores.csv
```

## 4) Generate demo visuals (Web UI -> Heatmap)

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/generate_system_demo_images.py \
  --record-id p004-b1-t1 \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/demo_output
```

Outputs include stage images, a storyboard, and a pipeline diagram.

## 5) Train and run CogAgent-style predictor

The training/inference scripts support a HuggingFace backbone path (for CogAgent-family checkpoints) and a tiny-CNN fallback for local smoke testing.

```bash
# Train (pixel -> patch heatmap + global friction)
conda run -n torch_gpu python /home/faria-ahmed/BadUI/AdSERP/scripts/train_cogagent_load_predictor.py \
  --root /home/faria-ahmed/BadUI/AdSERP \
  --labels-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --backbone-id /path/to/local/cogagent-or-vision-backbone \
  --local-files-only \
  --no-fallback \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model

# Inference on one screenshot
conda run -n torch_gpu python /home/faria-ahmed/BadUI/AdSERP/scripts/infer_cogagent_load_predictor.py \
  --checkpoint /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/best.pt \
  --image-path /home/faria-ahmed/BadUI/AdSERP/extracted/full-page-screenshots/full-page-screenshots/p004-b1-t1.png \
  --out-overlay /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/p004-b1-t1_overlay.png \
  --out-json /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/p004-b1-t1_report.json \
  --local-files-only
```

Dependencies:
- `torch`
- `transformers` (required when `--backbone-id` is used)
- Current workspace has these in conda env `torch_gpu` (used above).
- For a true pretrained run, provide a local backbone path or cached HF model and use `--no-fallback`.

## 6) Baselines + Unified Evaluation

Build baseline predictions on the test split:

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/build_baseline_predictions.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --learned-weights /home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json \
  --split test \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/processed/baselines
```

Run batch inference for the trained model:

```bash
conda run -n torch_gpu python /home/faria-ahmed/BadUI/AdSERP/scripts/infer_cogagent_load_predictor_batch.py \
  --root /home/faria-ahmed/BadUI/AdSERP \
  --labels-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --checkpoint /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/best.pt \
  --split test \
  --out-patch-csv /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/pred_patch_scores.test.csv \
  --out-global-csv /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/pred_global_scores.test.csv \
  --local-files-only
```

Create `methods.json` for evaluation:

```json
[
  {
    "name": "equal_weight",
    "patch_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/baselines/equal_weight_patch.test.csv",
    "global_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/baselines/equal_weight_global.test.csv"
  },
  {
    "name": "learned_linear",
    "patch_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/baselines/learned_linear_patch.test.csv",
    "global_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/baselines/learned_linear_global.test.csv"
  },
  {
    "name": "center_bias",
    "patch_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/baselines/center_bias_patch.test.csv",
    "global_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/baselines/center_bias_global.test.csv"
  },
  {
    "name": "cogagent_model",
    "patch_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/pred_patch_scores.test.csv",
    "global_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/pred_global_scores.test.csv"
  }
]
```

Evaluate all methods:

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/evaluate_load_predictions.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --split test \
  --methods-json /path/to/methods.json \
  --out-json /home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.test.json \
  --out-csv /home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.test.csv
```

## 7) XAI Explanations (Grad-CAM + Pattern Contributions)

Generate explanation artifacts for one screenshot:

```bash
conda run -n torch_gpu python /home/faria-ahmed/BadUI/AdSERP/scripts/explain_cogagent_prediction.py \
  --checkpoint /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/best.pt \
  --image-path /home/faria-ahmed/BadUI/AdSERP/extracted/full-page-screenshots/full-page-screenshots/p004-b1-t1.png \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model/xai_demo \
  --labels-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --device cpu
```

Outputs:
- `predicted_load_overlay.png`: model predicted patch-load map on UI.
- `xai_gradcam_global.png`: regions driving global friction score.
- `xai_gradcam_top_patch.png`: regions driving top predicted risky patch.
- `xai_report.json`: friction, top risky patches, and pattern-level contribution decomposition.
