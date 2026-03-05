#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/content/AdSERP}"
OUT="${OUT:-$ROOT/processed/cogagent_model_clip_trackA_freegpu}"

echo "[info] root=$ROOT"
echo "[info] out=$OUT"

# CLIP is a vision-language pretrained model; this pipeline uses its vision tokens only.
python "$ROOT/scripts/train_cogagent_load_predictor.py" \
  --root "$ROOT" \
  --labels-csv "$ROOT/processed/training_labels_patch_load.aux_targets.csv" \
  --target-col blend_emp70_eq30 \
  --backbone-id openai/clip-vit-base-patch32 \
  --no-fallback \
  --epochs 3 \
  --batch-size 4 \
  --grad-accum-steps 2 \
  --amp \
  --lr 2e-4 \
  --image-size 224 \
  --w-heat 1.0 \
  --w-global 0.2 \
  --w-rank 0.4 \
  --w-corr 0.7 \
  --rank-samples 256 \
  --rank-eps 0.02 \
  --freeze-backbone-epochs 1 \
  --device auto \
  --out-dir "$OUT"

python "$ROOT/scripts/infer_cogagent_load_predictor_batch.py" \
  --root "$ROOT" \
  --labels-csv "$ROOT/processed/training_labels_patch_load.csv" \
  --checkpoint "$OUT/best.pt" \
  --split test \
  --out-patch-csv "$OUT/pred_patch_scores.test.csv" \
  --out-global-csv "$OUT/pred_global_scores.test.csv"

echo "[ok] CLIP-VLM-pretrained training and batch inference complete"
