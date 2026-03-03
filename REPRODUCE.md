# Reproduce Experiments

This project is fully usable locally from `/home/faria-ahmed/BadUI/AdSERP`.

## Important

- GitHub repo excludes very large assets (raw/extracted data, big model checkpoints) via `.gitignore`.
- Your **local machine still has everything** needed to continue:
  - full project directory
  - generated outputs in `processed/`
  - full snapshot backup at:
    - `/home/faria-ahmed/BadUI/_snapshots/AdSERP_20260304_013611`

## Environment

Use your existing CUDA env:

```bash
conda activate torch_gpu
```

## 1) Build labels (template-family split)

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/build_training_labels_patch_load.py \
  --root /home/faria-ahmed/BadUI/AdSERP \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --out-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --out-summary /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.summary.json \
  --split-mode template
```

## 2) Learn constrained weights

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/learn_load_weights.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --target-col empirical_load \
  --out-json /home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json
```

## 3) Build protocol baselines

```bash
python /home/faria-ahmed/BadUI/AdSERP/scripts/build_baseline_predictions.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --config /home/faria-ahmed/BadUI/AdSERP/core_load_pattern_config.json \
  --learned-weights /home/faria-ahmed/BadUI/AdSERP/processed/learned_load_weights.json \
  --split test \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/processed/baselines
```

## 4) Create auxiliary training targets (Track A)

```bash
python - <<'PY'
import json
import pandas as pd
from pathlib import Path

root = Path('/home/faria-ahmed/BadUI/AdSERP')
df = pd.read_csv(root / 'processed/training_labels_patch_load.csv')
cfg = json.loads((root / 'core_load_pattern_config.json').read_text())
feats = [f['id'] for f in cfg['features']]

z = df[['record_id'] + feats].copy()
for c in feats:
    g = z.groupby('record_id')[c]
    z[c] = ((z[c] - g.transform('mean')) / g.transform('std').replace(0, pd.NA)).fillna(0.0)

eq_raw = z[feats].mean(axis=1)
g = eq_raw.groupby(df['record_id'])
eq = ((eq_raw - g.transform('min')) / (g.transform('max') - g.transform('min')).replace(0, pd.NA)).fillna(0.0)

df['eq_proxy_load'] = eq.astype(float)
df['blend_emp70_eq30'] = (0.7 * df['empirical_load'] + 0.3 * df['eq_proxy_load']).astype(float)
df['blend_emp50_eq50'] = (0.5 * df['empirical_load'] + 0.5 * df['eq_proxy_load']).astype(float)
df.to_csv(root / 'processed/training_labels_patch_load.aux_targets.csv', index=False)
print('wrote aux target csv')
PY
```

## 5) Train best local Track A model

Best current local run (on 4GB GPU) was `blend_emp70_eq30`.

```bash
conda run -n torch_gpu python /home/faria-ahmed/BadUI/AdSERP/scripts/train_cogagent_load_predictor.py \
  --root /home/faria-ahmed/BadUI/AdSERP \
  --labels-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.aux_targets.csv \
  --target-col blend_emp70_eq30 \
  --backbone-id google/vit-base-patch16-224-in21k \
  --local-files-only \
  --no-fallback \
  --epochs 2 \
  --batch-size 8 \
  --lr 3e-4 \
  --image-size 224 \
  --w-heat 1.0 \
  --w-global 0.2 \
  --w-rank 0.4 \
  --w-corr 0.7 \
  --rank-samples 256 \
  --rank-eps 0.02 \
  --freeze-backbone-epochs 1 \
  --device cuda \
  --out-dir /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model_vit_trackA_blend7030
```

## 6) Batch inference on test split

```bash
conda run -n torch_gpu python /home/faria-ahmed/BadUI/AdSERP/scripts/infer_cogagent_load_predictor_batch.py \
  --root /home/faria-ahmed/BadUI/AdSERP \
  --labels-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --checkpoint /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model_vit_trackA_blend7030/best.pt \
  --split test \
  --out-patch-csv /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model_vit_trackA_blend7030/pred_patch_scores.test.csv \
  --out-global-csv /home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model_vit_trackA_blend7030/pred_global_scores.test.csv \
  --local-files-only
```

## 7) Evaluate against baselines

```bash
cat > /home/faria-ahmed/BadUI/AdSERP/processed/methods.test.trackA.blend7030.json <<'JSON'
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
    "name": "cogagent_vit_trackA_blend7030",
    "patch_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model_vit_trackA_blend7030/pred_patch_scores.test.csv",
    "global_csv": "/home/faria-ahmed/BadUI/AdSERP/processed/cogagent_model_vit_trackA_blend7030/pred_global_scores.test.csv"
  }
]
JSON

python /home/faria-ahmed/BadUI/AdSERP/scripts/evaluate_load_predictions.py \
  --features-csv /home/faria-ahmed/BadUI/AdSERP/processed/training_labels_patch_load.csv \
  --split test \
  --methods-json /home/faria-ahmed/BadUI/AdSERP/processed/methods.test.trackA.blend7030.json \
  --out-json /home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.test.trackA.blend7030.json \
  --out-csv /home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.test.trackA.blend7030.csv
```

## Current best known local result

- File: `/home/faria-ahmed/BadUI/AdSERP/processed/evaluation_report.test.trackA.all.csv`
- Best model row: `cogagent_vit_trackA_blend7030`
- Patch Spearman: `0.308651`
- Baseline `equal_weight`: `0.475045`

