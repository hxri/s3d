#!/usr/bin/env bash
# =============================================================================
# ADTV: Full experiment pipeline
#
# Hardware: 2x RTX A6000 (48GB each)
# Models auto-download from HuggingFace on first run.
# =============================================================================

set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TARGET_MODEL="${TARGET_MODEL:-Qwen/Qwen3-4B}"
DRAFT_MODEL="${DRAFT_MODEL:-z-lab/Qwen3-4B-DFlash-b16}"
DATASET="${DATASET:-math500}"
MAX_SAMPLES="${MAX_SAMPLES:-50}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
TREE_BUDGET="${TREE_BUDGET:-512}"
BLOCK_SIZE="${BLOCK_SIZE:-16}"
TEMPERATURE="${TEMPERATURE:-0.0}"
EXIT_THRESHOLD="${EXIT_THRESHOLD:-0.8}"

OUTPUT_DIR="${OUTPUT_DIR:-./results}"
CLASSIFIER_DIR="${CLASSIFIER_DIR:-./classifiers}"

mkdir -p "$OUTPUT_DIR" "$CLASSIFIER_DIR"

echo "============================================="
echo "ADTV Experiment Pipeline"
echo "============================================="
echo "Target:  $TARGET_MODEL"
echo "Draft:   $DRAFT_MODEL"
echo "Dataset: $DATASET ($MAX_SAMPLES samples)"
echo "Budget:  $TREE_BUDGET"
echo ""

# ---------------------------------------------------------------------------
# Step 1: Convergence analysis (Section 3 — motivation data)
# ---------------------------------------------------------------------------
echo "[Step 1/5] Convergence Analysis"
python analyze_convergence.py \
    --target-model "$TARGET_MODEL" \
    --draft-model "$DRAFT_MODEL" \
    --dataset "$DATASET" \
    --tree-budget "$TREE_BUDGET" \
    --block-size "$BLOCK_SIZE" \
    --max-samples "$MAX_SAMPLES" \
    --output "$OUTPUT_DIR/convergence_${DATASET}.json"

# ---------------------------------------------------------------------------
# Step 2: Train exit classifier
# ---------------------------------------------------------------------------
echo ""
echo "[Step 2/5] Train Exit Classifier"
python train_classifier.py \
    --target-model "$TARGET_MODEL" \
    --draft-model "$DRAFT_MODEL" \
    --dataset "$DATASET" \
    --tree-budget "$TREE_BUDGET" \
    --block-size "$BLOCK_SIZE" \
    --max-samples "$MAX_SAMPLES" \
    --epochs 20 \
    --output-dir "$CLASSIFIER_DIR"

# ---------------------------------------------------------------------------
# Step 3: Oracle benchmark (quality validation)
# ---------------------------------------------------------------------------
echo ""
echo "[Step 3/5] Oracle Benchmark"

NUM_LAYERS=$(python -c "
from transformers import AutoConfig
c = AutoConfig.from_pretrained('$TARGET_MODEL')
print(c.num_hidden_layers)
")
HALF_LAYERS=$((NUM_LAYERS / 2))

CLASSIFIER_ARG=""
if [ -f "$CLASSIFIER_DIR/classifier_layer${HALF_LAYERS}.pt" ]; then
    CLASSIFIER_ARG="--classifier-path $CLASSIFIER_DIR/classifier_layer${HALF_LAYERS}.pt"
    echo "  Using trained classifier for layer $HALF_LAYERS"
fi

python benchmark.py \
    --target-model "$TARGET_MODEL" \
    --draft-model "$DRAFT_MODEL" \
    --dataset "$DATASET" \
    --tree-budget "$TREE_BUDGET" \
    --block-size "$BLOCK_SIZE" \
    --max-samples "$MAX_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --temperature "$TEMPERATURE" \
    --exit-threshold "$EXIT_THRESHOLD" \
    --adtv-mode oracle \
    $CLASSIFIER_ARG \
    --output "$OUTPUT_DIR/benchmark_oracle_${DATASET}.json"

# ---------------------------------------------------------------------------
# Step 4: Two-phase benchmark (speedup measurement)
# ---------------------------------------------------------------------------
echo ""
echo "[Step 4/5] Two-Phase Benchmark"
python benchmark.py \
    --target-model "$TARGET_MODEL" \
    --draft-model "$DRAFT_MODEL" \
    --dataset "$DATASET" \
    --tree-budget "$TREE_BUDGET" \
    --block-size "$BLOCK_SIZE" \
    --max-samples "$MAX_SAMPLES" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --temperature "$TEMPERATURE" \
    --exit-threshold "$EXIT_THRESHOLD" \
    --adtv-mode twophase \
    $CLASSIFIER_ARG \
    --output "$OUTPUT_DIR/benchmark_twophase_${DATASET}.json"

# ---------------------------------------------------------------------------
# Step 5: Ablations
# ---------------------------------------------------------------------------
echo ""
echo "[Step 5/5] Ablations"

echo "  Threshold sweep..."
for THRESH in 0.5 0.7 0.8 0.9 0.95; do
    python benchmark.py \
        --target-model "$TARGET_MODEL" \
        --draft-model "$DRAFT_MODEL" \
        --dataset "$DATASET" \
        --tree-budget "$TREE_BUDGET" \
        --block-size "$BLOCK_SIZE" \
        --max-samples "$MAX_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --temperature "$TEMPERATURE" \
        --exit-threshold "$THRESH" \
        --adtv-mode oracle \
        $CLASSIFIER_ARG \
        --output "$OUTPUT_DIR/ablation_thresh${THRESH}_${DATASET}.json" 2>/dev/null
    echo "    threshold=$THRESH done"
done

echo "  Exit layer sweep..."
for FRAC in 4 3 2; do
    EL=$((NUM_LAYERS / FRAC))
    python benchmark.py \
        --target-model "$TARGET_MODEL" \
        --draft-model "$DRAFT_MODEL" \
        --dataset "$DATASET" \
        --tree-budget "$TREE_BUDGET" \
        --block-size "$BLOCK_SIZE" \
        --max-samples "$MAX_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --temperature "$TEMPERATURE" \
        --exit-threshold "$EXIT_THRESHOLD" \
        --exit-layer "$EL" \
        --adtv-mode oracle \
        $CLASSIFIER_ARG \
        --output "$OUTPUT_DIR/ablation_layer${EL}_${DATASET}.json" 2>/dev/null
    echo "    exit_layer=$EL (L/$FRAC) done"
done

echo "  Budget sweep..."
for TB in 128 256 512; do
    python benchmark.py \
        --target-model "$TARGET_MODEL" \
        --draft-model "$DRAFT_MODEL" \
        --dataset "$DATASET" \
        --tree-budget "$TB" \
        --block-size "$BLOCK_SIZE" \
        --max-samples "$MAX_SAMPLES" \
        --max-new-tokens "$MAX_NEW_TOKENS" \
        --temperature "$TEMPERATURE" \
        --exit-threshold "$EXIT_THRESHOLD" \
        --adtv-mode oracle \
        $CLASSIFIER_ARG \
        --output "$OUTPUT_DIR/ablation_budget${TB}_${DATASET}.json" 2>/dev/null
    echo "    budget=$TB done"
done

echo ""
echo "============================================="
echo "All done! Results in $OUTPUT_DIR/"
echo "============================================="
