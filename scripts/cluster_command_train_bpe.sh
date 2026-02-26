#!/usr/bin/env bash
set -euo pipefail

# These variables are passed in from scripts/submit_train_bpe.sh.
REPO_DIR="${REPO_DIR:-/mnt/afs/lixiaowan/cs336/assignment1-basics}"
INPUT_PATH="${INPUT_PATH:-$REPO_DIR/data/owt_train.txt}"
VOCAB_SIZE="${VOCAB_SIZE:-50000}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/outputs}"
SPECIAL_TOKENS="${SPECIAL_TOKENS:-<|endoftext|>}"

TRAIN_SCRIPT="$REPO_DIR/scripts/train_bpe.sh"

if [[ ! -f "$TRAIN_SCRIPT" ]]; then
  echo "Error: train script not found: $TRAIN_SCRIPT" >&2
  exit 1
fi

if [[ ! -f "$INPUT_PATH" ]]; then
  echo "Error: input data not found: $INPUT_PATH" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

TOKEN_ARGS=()
IFS=',' read -r -a TOKENS <<< "$SPECIAL_TOKENS"
for token in "${TOKENS[@]}"; do
  # Keep empty tokens out in case the env var has trailing commas.
  if [[ -n "$token" ]]; then
    TOKEN_ARGS+=("$token")
  fi
done

if [[ ${#TOKEN_ARGS[@]} -eq 0 ]]; then
  TOKEN_ARGS+=("<|endoftext|>")
fi

echo "Running train_bpe.sh on cluster..."
echo "  REPO_DIR=$REPO_DIR"
echo "  INPUT_PATH=$INPUT_PATH"
echo "  VOCAB_SIZE=$VOCAB_SIZE"
echo "  OUT_DIR=$OUT_DIR"
echo "  SPECIAL_TOKENS=$SPECIAL_TOKENS"

cd "$REPO_DIR"
bash "$TRAIN_SCRIPT" "$INPUT_PATH" "$VOCAB_SIZE" "$OUT_DIR" "${TOKEN_ARGS[@]}"
