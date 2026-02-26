#!/usr/bin/env bash
set -euo pipefail

data_path="data/owt_train.txt"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_PATH="${1:-$ROOT_DIR/$data_path}"
VOCAB_SIZE="${2:-50000}"
OUT_DIR="${3:-$ROOT_DIR/outputs}"

SPECIAL_ARGS=()
SPECIAL_TOKENS=()
if [[ $# -ge 4 ]]; then
  for token in "${@:4}"; do
    SPECIAL_TOKENS+=("$token")
    SPECIAL_ARGS+=(--special_token "$token")
  done
else
  SPECIAL_TOKENS+=("<|endoftext|>")
  SPECIAL_ARGS+=(--special_token "<|endoftext|>")
fi

mkdir -p "$OUT_DIR"

DATA_BASENAME="$(basename "$INPUT_PATH")"
DATA_STEM="${DATA_BASENAME%.*}"
VOCAB_OUT="$OUT_DIR/${DATA_STEM}_vocab_${VOCAB_SIZE}.json"
MERGES_OUT="$OUT_DIR/${DATA_STEM}_merges_${VOCAB_SIZE}.txt"
RUN_LOG="$OUT_DIR/${DATA_STEM}_train_${VOCAB_SIZE}.log"
TIME_LOG="$OUT_DIR/${DATA_STEM}_train_${VOCAB_SIZE}.time"
LONGEST_LOG="$OUT_DIR/${DATA_STEM}_longest_token_${VOCAB_SIZE}.txt"
STATS_OUT="$OUT_DIR/${DATA_STEM}_stats_${VOCAB_SIZE}.txt"

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="python"
fi

TRAIN_CMD=(
  "$PYTHON_BIN" "$ROOT_DIR/cs336_basics/run_pbe.py"
  --train
  --input_path "$INPUT_PATH"
  --vocab_size "$VOCAB_SIZE"
  "${SPECIAL_ARGS[@]}"
  --vocab_out "$VOCAB_OUT"
  --merges_out "$MERGES_OUT"
)

echo "Training started..."
echo "Input: $INPUT_PATH"
echo "Vocab size: $VOCAB_SIZE"
echo "Special tokens: ${SPECIAL_TOKENS[*]}"
echo "Run log: $RUN_LOG"

start_epoch="$(date +%s)"
heartbeat() {
  while true; do
    sleep 20
    now_epoch="$(date +%s)"
    elapsed="$((now_epoch - start_epoch))"
    msg="[train_bpe] still running... elapsed=${elapsed}s"
    echo "$msg" | tee -a "$RUN_LOG"
  done
}

heartbeat &
HEARTBEAT_PID=$!
cleanup_heartbeat() {
  if [[ -n "${HEARTBEAT_PID:-}" ]]; then
    kill "$HEARTBEAT_PID" >/dev/null 2>&1 || true
    wait "$HEARTBEAT_PID" 2>/dev/null || true
  fi
}
trap cleanup_heartbeat EXIT

if command -v /usr/bin/time >/dev/null 2>&1; then
  /usr/bin/time -f "elapsed_seconds=%e\nmax_rss_kb=%M" -o "$TIME_LOG" "${TRAIN_CMD[@]}" 2>&1 | tee "$RUN_LOG"
else
  "${TRAIN_CMD[@]}" 2>&1 | tee "$RUN_LOG"
  end_epoch="$(date +%s)"
  printf "elapsed_seconds=%s\nmax_rss_kb=NA\n" "$((end_epoch - start_epoch))" >"$TIME_LOG"
fi
cleanup_heartbeat
trap - EXIT

elapsed_seconds="$(awk -F= '/^elapsed_seconds=/{print $2}' "$TIME_LOG" | tail -n1)"
max_rss_kb="$(awk -F= '/^max_rss_kb=/{print $2}' "$TIME_LOG" | tail -n1)"
if [[ -z "${elapsed_seconds:-}" ]]; then
  elapsed_seconds="NA"
fi
if [[ -z "${max_rss_kb:-}" ]]; then
  max_rss_kb="NA"
fi
if [[ "$max_rss_kb" =~ ^[0-9]+$ ]]; then
  max_rss_gb="$(awk -v kb="$max_rss_kb" 'BEGIN {printf "%.3f", kb/1024/1024}')"
else
  max_rss_gb="NA"
fi

"$PYTHON_BIN" - "$VOCAB_OUT" <<'PY' >"$LONGEST_LOG"
import json
import sys

vocab_path = sys.argv[1]

with open(vocab_path, encoding="utf-8") as f:
    vocab_payload = json.load(f)


def gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


unicode_to_byte = gpt2_unicode_to_byte()
id_to_token = {int(token_id): token for token, token_id in vocab_payload.items()}

max_id = -1
max_len = -1
max_bytes = b""
for token_id, token_str in id_to_token.items():
    token_bytes = bytes(unicode_to_byte[ch] for ch in token_str)
    token_len = len(token_bytes)
    if token_len > max_len or (token_len == max_len and token_id < max_id):
        max_id = token_id
        max_len = token_len
        max_bytes = token_bytes

decoded_preview = max_bytes.decode("utf-8", errors="replace")
preview = decoded_preview.encode("unicode_escape").decode("ascii")
if len(preview) > 120:
    preview = preview[:117] + "..."

if max_bytes.startswith(b" "):
    reason = "leading-space frequent chunk; expected for GPT-2 style BPE."
elif all(32 <= b <= 126 for b in max_bytes):
    reason = "printable ASCII chunk; likely a frequent substring."
else:
    reason = "includes non-ASCII bytes; expected in byte-level BPE."

print(f"longest_token_id={max_id}")
print(f"longest_token_bytes={max_len}")
print(f"longest_token_preview={preview}")
print(f"longest_token_reason={reason}")
PY

longest_token_id="$(awk -F= '/^longest_token_id=/{print substr($0, index($0, "=")+1)}' "$LONGEST_LOG")"
longest_token_bytes="$(awk -F= '/^longest_token_bytes=/{print substr($0, index($0, "=")+1)}' "$LONGEST_LOG")"
longest_token_preview="$(awk -F= '/^longest_token_preview=/{print substr($0, index($0, "=")+1)}' "$LONGEST_LOG")"
longest_token_reason="$(awk -F= '/^longest_token_reason=/{print substr($0, index($0, "=")+1)}' "$LONGEST_LOG")"

{
  echo "input_path=$INPUT_PATH"
  echo "vocab_size=$VOCAB_SIZE"
  echo "special_tokens=${SPECIAL_TOKENS[*]}"
  echo "elapsed_seconds=$elapsed_seconds"
  echo "max_rss_kb=$max_rss_kb"
  echo "max_rss_gb=$max_rss_gb"
  echo "longest_token_id=$longest_token_id"
  echo "longest_token_bytes=$longest_token_bytes"
  echo "longest_token_preview=$longest_token_preview"
  echo "longest_token_reason=$longest_token_reason"
  echo "vocab_out=$VOCAB_OUT"
  echo "merges_out=$MERGES_OUT"
} >"$STATS_OUT"

echo "Done. vocab: $VOCAB_OUT"
echo "Done. merges: $MERGES_OUT"
echo "Done. train log: $RUN_LOG"
echo "Done. stats: $STATS_OUT"
echo "Summary: elapsed=${elapsed_seconds}s, max_rss=${max_rss_kb} KB (~${max_rss_gb} GB), longest_token_bytes=${longest_token_bytes}, preview='${longest_token_preview}'"
echo "Reasonableness: ${longest_token_reason}"
