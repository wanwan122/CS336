#!/usr/bin/env bash
set -euo pipefail

# --- 1. 定义要测试的学习率列表 ---
LR_LIST=(1e-4 3e-4 6e-4 1e-3 3e-3 6e-3 1e-2 3e-2)

# --- 2. 固定参数配置 ---
MAX_ITERS=7000
WARMUP_ITERS=700
MAX_NORM=1.0
BATCH_SIZE=32
CONTEXT_LEN=256
VOCAB_SIZE=10000

OUTPUT_ROOT="model_result/sweep_lr"
WANDB_PROJECT="cs336-pretraining-TinyStories-LR"

TRAIN_TEXT="data/TinyStoriesV2-GPT4-train.txt"
VOCAB_PATH="outputs/TinyStoriesV2-GPT4-train_vocab_10000.json"
MERGES_PATH="outputs/TinyStoriesV2-GPT4-train_merges_10000.txt"

mkdir -p "$OUTPUT_ROOT"

# --- 3. 开始循环实验 ---
for LR in "${LR_LIST[@]}"; do
  # 自动计算 min_lr = lr * 0.1
  MIN_LR=$(awk "BEGIN {print $LR * 0.1}")

  OUT_DIR="${OUTPUT_ROOT}/lr_${LR}"
  RUN_NAME="lr_${LR}"
  mkdir -p "$OUT_DIR"

  echo "======================================"
  echo "Start run: LR=${LR}, MIN_LR=${MIN_LR}"
  echo "OUT_DIR=${OUT_DIR}"

  if ! bash scripts/train_lm.sh \
    --train_text "$TRAIN_TEXT" \
    --vocab_path "$VOCAB_PATH" \
    --merges_path "$MERGES_PATH" \
    --vocab_size "$VOCAB_SIZE" \
    --num_layers 4 --num_heads 16 --d_model 512 --d_ff 1344 \
    --max_iters "$MAX_ITERS" \
    --batch_size "$BATCH_SIZE" \
    --context_length "$CONTEXT_LEN" \
    --lr "$LR" \
    --min_lr "$MIN_LR" \
    --warmup_iters "$WARMUP_ITERS" \
    --max_norm "$MAX_NORM" \
    --out_dir "$OUT_DIR" \
    --run_name "$RUN_NAME" \
    --device cuda \
    --wandb_project "$WANDB_PROJECT"; then
    echo "Warning: run failed for LR=$LR, continue to next."
  fi
done

echo "Sweep finished."
