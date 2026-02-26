#!/usr/bin/env bash
set -euo pipefail

data_path="data/owt_train.txt"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_PATH="${1:-$ROOT_DIR/$data_path}"
VOCAB_SIZE="${2:-50000}"
OUT_DIR="${3:-$ROOT_DIR/outputs}"

SPECIAL_ARGS=()
if [[ $# -ge 4 ]]; then
  for token in "${@:4}"; do
    SPECIAL_ARGS+=(--special_token "$token")
  done
else
  SPECIAL_ARGS+=(--special_token "<|endoftext|>")
fi

mkdir -p "$OUT_DIR"

DATA_BASENAME="$(basename "$INPUT_PATH")"
DATA_STEM="${DATA_BASENAME%.*}"
VOCAB_OUT="$OUT_DIR/${DATA_STEM}_vocab_${VOCAB_SIZE}.json"
MERGES_OUT="$OUT_DIR/${DATA_STEM}_merges_${VOCAB_SIZE}.txt"

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python"
fi

"$PYTHON_BIN" -m cs336_basics.run_pbe \
  --train \
  --input_path "$INPUT_PATH" \
  --vocab_size "$VOCAB_SIZE" \
  "${SPECIAL_ARGS[@]}" \
  --vocab_out "$VOCAB_OUT" \
  --merges_out "$MERGES_OUT"

echo "Done. vocab: $VOCAB_OUT"
echo "Done. merges: $MERGES_OUT"
