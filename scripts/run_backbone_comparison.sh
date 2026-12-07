#!/bin/bash
# ============================================================================
# Backbone Comparison Runner
# Stage 1: Proxy runs (1500 steps each) to pick the winner
# Stage 2: Full run of winner to convergence
# ============================================================================

set -e

ROOT="/home/faria-ahmed/BadUI/AdSERP"
LABELS_CSV="$ROOT/processed/training_labels_patch_load.csv"
OUT_BASE="$ROOT/processed/backbone_comparison"

mkdir -p "$OUT_BASE"

# ============================================================================
# Configuration
# ============================================================================

PROXY_STEPS=1500
BATCH_SIZE=2  # Small batch for 7B models on T4
LR=1e-4
IMAGE_SIZE=448
DEVICE="cuda"

# ============================================================================
# Stage 1: Proxy Runs
# ============================================================================

echo "=============================================="
echo "STAGE 1: PROXY RUNS (1500 steps each)"
echo "=============================================="

# --------------------------------------------------------------------------
# 1. ViT-L (DINOv2) - Pure Vision Baseline
# --------------------------------------------------------------------------
echo ""
echo ">>> Training ViT-L (DINOv2) - Pure Vision Baseline"
VIT_DIR="$OUT_BASE/vit_dinov2_proxy"
mkdir -p "$VIT_DIR"

python "$ROOT/scripts/backbone_comparison_train.py" train \
    --backbone-type vit \
    --backbone-id "facebook/dinov2-vitl14" \
    --proxy-steps $PROXY_STEPS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --out-dir "$VIT_DIR" \
    --root "$ROOT" \
    --labels-csv "$LABELS_CSV" \
    --image-size $IMAGE_SIZE \
    --device $DEVICE

echo ">>> Evaluating ViT-L..."
python "$ROOT/scripts/backbone_comparison_train.py" eval \
    --checkpoint "$VIT_DIR/best.pt" \
    --backbone-type vit \
    --out-dir "$VIT_DIR" \
    --root "$ROOT" \
    --labels-csv "$LABELS_CSV" \
    --device $DEVICE

# --------------------------------------------------------------------------
# 2. UIX-Qwen2 - Web-specialized VLM
# --------------------------------------------------------------------------
echo ""
echo ">>> Training UIX-Qwen2 - Web-specialized VLM"
UIX_DIR="$OUT_BASE/uix_qwen2_proxy"
mkdir -p "$UIX_DIR"

python "$ROOT/scripts/backbone_comparison_train.py" train \
    --backbone-type uix_qwen2 \
    --backbone-id "Upendra/UIX-_Qwen2" \
    --proxy-steps $PROXY_STEPS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --out-dir "$UIX_DIR" \
    --root "$ROOT" \
    --labels-csv "$LABELS_CSV" \
    --image-size $IMAGE_SIZE \
    --device $DEVICE

echo ">>> Evaluating UIX-Qwen2..."
python "$ROOT/scripts/backbone_comparison_train.py" eval \
    --checkpoint "$UIX_DIR/best.pt" \
    --backbone-type uix_qwen2 \
    --out-dir "$UIX_DIR" \
    --root "$ROOT" \
    --labels-csv "$LABELS_CSV" \
    --device $DEVICE

# --------------------------------------------------------------------------
# 3. Qwen2.5-VL-7B - Stronger architecture
# --------------------------------------------------------------------------
echo ""
echo ">>> Training Qwen2.5-VL-7B - Stronger architecture"
Qwen_DIR="$OUT_BASE/qwen2_5_vl_proxy"
mkdir -p "$Qwen_DIR"

python "$ROOT/scripts/backbone_comparison_train.py" train \
    --backbone-type qwen2_vl \
    --backbone-id "Qwen/Qwen2.5-VL-7B-Instruct" \
    --proxy-steps $PROXY_STEPS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --out-dir "$Qwen_DIR" \
    --root "$ROOT" \
    --labels-csv "$LABELS_CSV" \
    --image-size $IMAGE_SIZE \
    --device $DEVICE

echo ">>> Evaluating Qwen2.5-VL-7B..."
python "$ROOT/scripts/backbone_comparison_train.py" eval \
    --checkpoint "$Qwen_DIR/best.pt" \
    --backbone-type qwen2_vl \
    --out-dir "$Qwen_DIR" \
    --root "$ROOT" \
    --labels-csv "$LABELS_CSV" \
    --device $DEVICE

# --------------------------------------------------------------------------
# 4. Qwen2.5-VL-7B + MultiUI (if available)
# --------------------------------------------------------------------------
# Note: MultiUI fine-tuned weights would need to be sourced separately
# If available, uncomment and configure:
# echo ""
# echo ">>> Training Qwen2.5-VL-7B + MultiUI"
# MULTIUI_DIR="$OUT_BASE/qwen2_5_vl_multiui_proxy"
# mkdir -p "$MULTIUI_DIR"
# 
# python "$ROOT/scripts/backbone_comparison_train.py" train \
#     --backbone-type qwen2_vl \
#     --backbone-id "/path/to/multiui/checkpoint" \
#     --proxy-steps $PROXY_STEPS \
#     --batch-size $BATCH_SIZE \
#     --lr $LR \
#     --out-dir "$MULTIUI_DIR" \
#     --root "$ROOT" \
#     --labels-csv "$LABELS_CSV" \
#     --image-size $IMAGE_SIZE \
#     --device $DEVICE

# ============================================================================
# Stage 2: Summary and Winner Selection
# ============================================================================

echo ""
echo "=============================================="
echo "PROXY RUN RESULTS SUMMARY"
echo "=============================================="

echo ""
echo "| Backbone        | Spearman (↑) | KL (↓) | CC (↑) | AUC-Judd (↑) |"
echo "|-----------------|--------------|--------|--------|--------------|"

for dir in "$VIT_DIR" "$UIX_DIR" "$Qwen_DIR"; do
    if [ -f "$dir/evaluation_results.json" ]; then
        name=$(basename $dir)
        spearman=$(python3 -c "import json; print(json.load(open('$dir/evaluation_results.json'))['spearman_mean'])")
        kl=$(python3 -c "import json; print(json.load(open('$dir/evaluation_results.json'))['kl_divergence_mean'])")
        cc=$(python3 -c "import json; print(json.load(open('$dir/evaluation_results.json'))['cc_mean'])")
        auc=$(python3 -c "import json; print(json.load(open('$dir/evaluation_results.json'))['auc_judd_mean'])")
        
        case $name in
            vit_dinov2_proxy) display_name="ViT-L (DINOv2)" ;;
            uix_qwen2_proxy) display_name="UIX-Qwen2" ;;
            qwen2_5_vl_proxy) display_name="Qwen2.5-VL-7B" ;;
            *) display_name="$name" ;;
        esac
        
        printf "| %-15s | %12.4f | %6.4f | %6.4f | %12.4f |\n" \
            "$display_name" "$spearman" "$kl" "$cc" "$auc"
    fi
done

# Select winner based on Spearman correlation
echo ""
echo ">>> Winner selection based on Spearman correlation..."

WINNER=$(python3 << 'EOF'
import json
import os

results = {}
base_dir = "/home/faria-ahmed/BadUI/AdSERP/processed/backbone_comparison"

for name, key in [("vit_dinov2_proxy", "vit"), 
                   ("uix_qwen2_proxy", "uix_qwen2"), 
                   ("qwen2_5_vl_proxy", "qwen2_vl")]:
    path = os.path.join(base_dir, name, "evaluation_results.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
            results[key] = data["spearman_mean"]

if results:
    winner = max(results, key=results.get)
    print(json.dumps({"winner": winner, "score": results[winner], "all": results}))
else:
    print(json.dumps({"error": "No results found"}))
EOF
)

echo "Winner: $WINNER"

# ============================================================================
# Stage 2: Full Run of Winner
# ============================================================================

if [ "$WINNER" != "null" ]; then
    echo ""
    echo "=============================================="
    echo "STAGE 2: FULL RUN OF WINNER"
    echo "=============================================="
    
    FULL_STEPS=5000
    
    case $WINNER in
        *"vit"*)
            BACKBONE_TYPE="vit"
            BACKBONE_ID="facebook/dinov2-vitl14"
            FULL_DIR="$OUT_BASE/vit_dinov2_full"
            ;;
        *"uix"*)
            BACKBONE_TYPE="uix_qwen2"
            BACKBONE_ID="Upendra/UIX-_Qwen2"
            FULL_DIR="$OUT_BASE/uix_qwen2_full"
            ;;
        *"qwen"*)
            BACKBONE_TYPE="qwen2_vl"
            BACKBONE_ID="Qwen/Qwen2.5-VL-7B-Instruct"
            FULL_DIR="$OUT_BASE/qwen2_5_vl_full"
            ;;
    esac
    
    mkdir -p "$FULL_DIR"
    
    echo ">>> Training $BACKBONE_TYPE to convergence ($FULL_STEPS steps)..."
    
    python "$ROOT/scripts/backbone_comparison_train.py" train \
        --backbone-type $BACKBONE_TYPE \
        --backbone-id $BACKBONE_ID \
        --proxy-steps $FULL_STEPS \
        --batch-size $BATCH_SIZE \
        --lr $LR \
        --out-dir "$FULL_DIR" \
        --root "$ROOT" \
        --labels-csv "$LABELS_CSV" \
        --image-size $IMAGE_SIZE \
        --device $DEVICE
    
    echo ">>> Evaluating full model..."
    python "$ROOT/scripts/backbone_comparison_train.py" eval \
        --checkpoint "$FULL_DIR/best.pt" \
        --backbone-type $BACKBONE_TYPE \
        --out-dir "$FULL_DIR" \
        --root "$ROOT" \
        --labels-csv "$LABELS_CSV" \
        --device $DEVICE
    
    echo ""
    echo ">>> Final Results for $BACKBONE_TYPE <<<"
    cat "$FULL_DIR/evaluation_results.json"
else
    echo "No winner selected - check training logs"
fi

# ============================================================================
# Generate Final Comparison Table
# ============================================================================

echo ""
echo "=============================================="
echo "FINAL COMPARISON TABLE"
echo "=============================================="

python3 << 'EOF'
import json
import os

base_dir = "/home/faria-ahmed/BadUI/AdSERP/processed/backbone_comparison"

rows = []
for name, label in [
    ("vit_dinov2_proxy", "ViT-L (DINOv2)"),
    ("uix_qwen2_proxy", "UIX-Qwen2"),
    ("qwen2_5_vl_proxy", "Qwen2.5-VL-7B"),
]:
    path = os.path.join(base_dir, name, "evaluation_results.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
            rows.append({
                "label": label,
                "spearman": f"{data['spearman_mean']:.4f} ± {data['spearman_std']:.4f}",
                "kl": f"{data['kl_divergence_mean']:.4f}",
                "cc": f"{data['cc_mean']:.4f}",
                "auc_judd": f"{data['auc_judd_mean']:.4f}",
                "ade": f"{data['ade_mean']:.2f}",
            })

# Full run results
for name, label in [
    ("vit_dinov2_full", "ViT-L (full)"),
    ("uix_qwen2_full", "UIX-Qwen2 (full)"),
    ("qwen2_5_vl_full", "Qwen2.5-VL-7B (full)"),
]:
    path = os.path.join(base_dir, name, "evaluation_results.json")
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
            rows.append({
                "label": label,
                "spearman": f"{data['spearman_mean']:.4f} ± {data['spearman_std']:.4f}",
                "kl": f"{data['kl_divergence_mean']:.4f}",
                "cc": f"{data['cc_mean']:.4f}",
                "auc_judd": f"{data['auc_judd_mean']:.4f}",
                "ade": f"{data['ade_mean']:.2f}",
            })

print("\n| Model                | Spearman     | KL     | CC     | AUC-Judd | ADE   |")
print("|----------------------|--------------|--------|--------|----------|-------|")
for r in rows:
    print(f"| {r['label']:<19} | {r['spearman']} | {r['kl']} | {r['cc']} | {r['auc_judd']} | {r['ade']} |")

# Baselines comparison
baselines = {
    "equal_weight": 0.475045,
    "learned_linear": 0.412457,
}
print("\n--- Baselines ---")
print(f"equal_weight Spearman: {baselines['equal_weight']}")
print(f"learned_linear Spearman: {baselines['learned_linear']}")

# Save summary
summary = {"models": rows, "baselines": baselines}
with open(os.path.join(base_dir, "final_comparison.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nSaved to {os.path.join(base_dir, 'final_comparison.json')}")
EOF

echo ""
echo "Done! Results in: $OUT_BASE"
