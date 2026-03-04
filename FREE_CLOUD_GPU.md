# Free Cloud GPU Plan (Current Best Path)

This is the fastest practical setup to continue training with free GPU access.

## Recommended order

1. Google Colab Free (primary)
2. Lightning Studios free hours (secondary)
3. Hugging Face ZeroGPU (for inference/demo only, not heavy training)

## 1) Colab Free: setup

Create a new Colab notebook and run:

```bash
!nvidia-smi
```

Then:

```python
from google.colab import drive
drive.mount('/content/drive')
```

Clone your repo:

```bash
%cd /content
!git clone https://github.com/LazyOlaf/AdSERP.git
%cd /content/AdSERP
```

Install deps:

```bash
!pip -q install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
!pip -q install transformers pandas numpy pillow scipy
```

## 2) Bring data from local machine

Since large data/checkpoints are not in GitHub, upload or sync these folders/files:

- `processed/training_labels_patch_load.csv`
- `processed/training_labels_patch_load.aux_targets.csv`
- `extracted/full-page-screenshots/full-page-screenshots/`
- optionally existing `processed/baselines/`

Simplest approach:

1. Zip needed folders locally.
2. Upload zip to Google Drive.
3. Unzip in Colab under `/content/AdSERP`.

## 3) Run best current training recipe

Use the helper script:

```bash
!bash /content/AdSERP/scripts/run_tracka_best_free_gpu.sh
```

This trains + infers test predictions into:

- `processed/cogagent_model_vit_trackA_freegpu/`

## 4) Evaluate in Colab

Create methods file:

```bash
%%bash
cat > /content/AdSERP/processed/methods.test.trackA.freegpu.json <<'JSON'
[
  {
    "name": "equal_weight",
    "patch_csv": "/content/AdSERP/processed/baselines/equal_weight_patch.test.csv",
    "global_csv": "/content/AdSERP/processed/baselines/equal_weight_global.test.csv"
  },
  {
    "name": "learned_linear",
    "patch_csv": "/content/AdSERP/processed/baselines/learned_linear_patch.test.csv",
    "global_csv": "/content/AdSERP/processed/baselines/learned_linear_global.test.csv"
  },
  {
    "name": "cogagent_vit_trackA_freegpu",
    "patch_csv": "/content/AdSERP/processed/cogagent_model_vit_trackA_freegpu/pred_patch_scores.test.csv",
    "global_csv": "/content/AdSERP/processed/cogagent_model_vit_trackA_freegpu/pred_global_scores.test.csv"
  }
]
JSON
```

Run evaluation:

```bash
!python /content/AdSERP/scripts/evaluate_load_predictions.py \
  --features-csv /content/AdSERP/processed/training_labels_patch_load.csv \
  --split test \
  --methods-json /content/AdSERP/processed/methods.test.trackA.freegpu.json \
  --out-json /content/AdSERP/processed/evaluation_report.test.trackA.freegpu.json \
  --out-csv /content/AdSERP/processed/evaluation_report.test.trackA.freegpu.csv
```

## 5) Save outputs back to Drive

```bash
!mkdir -p /content/drive/MyDrive/AdSERP_runs
!cp -r /content/AdSERP/processed/cogagent_model_vit_trackA_freegpu /content/drive/MyDrive/AdSERP_runs/
!cp /content/AdSERP/processed/evaluation_report.test.trackA.freegpu.* /content/drive/MyDrive/AdSERP_runs/
```

## Notes

- Colab free sessions can disconnect; save checkpoints to Drive each epoch if needed.
- If GPU RAM is small (T4), reduce:
  - `--batch-size` (e.g., 2)
  - increase `--grad-accum-steps` (e.g., 4)
- If time quota ends, resume from saved outputs and rerun evaluation.

