# Backbone Comparison Study

## Overview

This study compares VLM backbones for UI load prediction to empirically justify the architectural choice.

## Hypotheses Tested

1. **VLM over Pure Vision**: VLMs with language understanding outperform pure vision models on UI load prediction
2. **Architecture Comparison**: Qwen2.5-VL > UIX-Qwen2 > ViT for this task
3. **Web Specialization**: Web-specialized VLMs (UIX-Qwen2) outperform generic VLMs

## Backbones Compared

| Model | Type | Description |
|-------|------|-------------|
| ViT-L (DINOv2) | Pure Vision | Pure vision baseline (Facebook/dinov2-vitl14) |
| UIX-Qwen2 | Web-specialized VLM | Specialized for web/UI understanding |
| Qwen2.5-VL-7B | General VLM | Stronger architecture with general web priors |
| Qwen2.5-VL-7B + MultiUI | Fine-tuned VLM | Qwen2.5-VL with UI-specific fine-tuning |

## Metrics

### Gaze Prediction
- **KL Divergence** (↓ lower is better)
- **CC (Correlation Coefficient)** (↑ higher is better)
- **AUC-Judd** (↑ higher is better) - standard in gaze/saliency literature

### Mouse Prediction
- **ADE (Average Displacement Error)** (↓ lower is better)
- **FDE (Final Displacement Error)** (↓ lower is better)
- **DTW (Dynamic Time Warping)** (↓ lower is better)

### Patch-Level (Load Prediction)
- **Spearman Rank Correlation** (↑ higher is better)
- **MAE** (Mean Absolute Error) (↓ lower is better)
- **R²** (↑ higher is better)
- **Hotspot Overlap** at 5%, 10%, 20% (↑ higher is better)

## Running the Study

### Stage 1: Proxy Runs (1500 steps each)

```bash
cd /home/faria-ahmed/BadUI/AdSERP

# Run all proxy comparisons
bash scripts/run_backbone_comparison.sh
```

Or run individually:

```bash
# ViT-L baseline
python scripts/backbone_comparison_train.py train \
    --backbone-type vit \
    --backbone-id facebook/dinov2-vitl14 \
    --proxy-steps 1500 \
    --out-dir processed/backbone_comparison/vit_dinov2_proxy

# UIX-Qwen2
python scripts/backbone_comparison_train.py train \
    --backbone-type uix_qwen2 \
    --backbone-id Upendra/UIX-_Qwen2 \
    --proxy-steps 1500 \
    --out-dir processed/backbone_comparison/uix_qwen2_proxy

# Qwen2.5-VL-7B
python scripts/backbone_comparison_train.py train \
    --backbone-type qwen2_vl \
    --backbone-id Qwen/Qwen2.5-VL-7B-Instruct \
    --proxy-steps 1500 \
    --out-dir processed/backbone_comparison/qwen2_5_vl_proxy
```

### Stage 2: Full Run of Winner

After selecting winner from proxy runs, train to convergence:

```bash
python scripts/backbone_comparison_train.py train \
    --backbone-type <winner> \
    --backbone-id <winner_id> \
    --proxy-steps 5000 \
    --out-dir processed/backbone_comparison/<winner>_full
```

### Evaluate

```bash
python scripts/backbone_comparison_train.py eval \
    --checkpoint processed/backbone_comparison/<model>/best.pt \
    --backbone-type <model_type> \
    --out-dir processed/backbone_comparison/<model>
```

## Expected Results

### Hard Gates (Must Beat)

| Baseline | Spearman |
|----------|----------|
| equal_weight | 0.475 |
| learned_linear | 0.412 |

### Target Performance

| Metric | Target |
|--------|--------|
| Spearman | > 0.475 |
| KL Divergence | < 0.5 |
| CC | > 0.4 |
| AUC-Judd | > 0.7 |

## Paper Framing

This comparison becomes your **ablation study on backbone choice**:

> *"We evaluate three backbone candidates to empirically justify our architectural choice: UIX-Qwen2, Qwen2.5-VL, and Qwen2.5-VL augmented with web UI pretraining data. We additionally compare against a pure vision baseline (ViT-L) to validate the necessity of language-grounded visual understanding for behavioral prediction."*

## GPU Requirements

| Model | GPU Memory | Recommended |
|-------|-----------|------------|
| ViT-L (DINOv2) | ~8GB | T4 or better |
| UIX-Qwen2 | ~16GB | A10G or better |
| Qwen2.5-VL-7B | ~16GB (FP16) | A10G/A100 |

With LoRA (enabled by default): ~12GB for 7B models

## Reproducibility

All runs use fixed seeds:
```bash
--seed 42
```

## Output Structure

```
processed/backbone_comparison/
├── vit_dinov2_proxy/
│   ├── best.pt
│   ├── final.pt
│   ├── train_history.json
│   └── evaluation_results.json
├── uix_qwen2_proxy/
│   └── ...
├── qwen2_5_vl_proxy/
│   └── ...
├── vit_dinov2_full/  (if winner)
├── uix_qwen2_full/   (if winner)
├── qwen2_5_vl_full/  (if winner)
└── final_comparison.json
```
