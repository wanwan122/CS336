from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from cs336_basics.get_tokenizer import Tokenizer


def _build_tokenizer(
    vocab_path: Path, merges_path: Path, special_tokens: list[str]
) -> Tokenizer:
    return Tokenizer.from_files(
        vocab_filepath=vocab_path,
        merges_filepath=merges_path,
        special_tokens=special_tokens,
    )


def _iter_line_token_ids(
    input_path: Path,
    tokenizer: Tokenizer,
    clear_cache_every_lines: int,
):
    with input_path.open("rb") as f:
        for line_idx, raw_line in enumerate(f, start=1):
            text = raw_line.decode("utf-8")
            token_ids = tokenizer.encode(text)
            yield line_idx, token_ids, len(raw_line)

            if clear_cache_every_lines > 0 and line_idx % clear_cache_every_lines == 0:
                # Keep cache from growing unbounded on very large corpora.
                tokenizer._pretoken_cache.clear()


def _count_tokens(
    input_path: Path,
    tokenizer: Tokenizer,
    clear_cache_every_lines: int,
    log_every_lines: int,
) -> tuple[int, int, int]:
    total_tokens = 0
    total_bytes = 0
    max_token_id = -1
    t0 = time.time()

    for line_idx, token_ids, n_bytes in _iter_line_token_ids(
        input_path=input_path,
        tokenizer=tokenizer,
        clear_cache_every_lines=clear_cache_every_lines,
    ):
        total_tokens += len(token_ids)
        total_bytes += n_bytes
        if token_ids:
            max_token_id = max(max_token_id, max(token_ids))

        if line_idx % log_every_lines == 0:
            elapsed = time.time() - t0
            bpt = total_bytes / max(1, total_tokens)
            print(
                f"[count] lines={line_idx} tokens={total_tokens} "
                f"bytes={total_bytes} bytes/token={bpt:.4f} elapsed={elapsed:.1f}s"
            )

    elapsed = time.time() - t0
    bpt = total_bytes / max(1, total_tokens)
    print(
        f"[count] done lines={line_idx} tokens={total_tokens} "
        f"bytes={total_bytes} bytes/token={bpt:.4f} max_token_id={max_token_id} "
        f"elapsed={elapsed:.1f}s"
    )
    return total_tokens, total_bytes, max_token_id


def _split_sizes(total_tokens: int, val_ratio: float) -> tuple[int, int]:
    train_tokens = int(total_tokens * (1.0 - val_ratio))
    val_tokens = total_tokens - train_tokens
    return train_tokens, val_tokens


def _write_tokens(
    input_path: Path,
    tokenizer: Tokenizer,
    train_out: Path,
    val_out: Path,
    train_size: int,
    val_size: int,
    dtype: np.dtype,
    clear_cache_every_lines: int,
    log_every_lines: int,
) -> None:
    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)

    train_arr = np.lib.format.open_memmap(
        train_out, mode="w+", dtype=dtype, shape=(train_size,)
    )
    val_arr = np.lib.format.open_memmap(val_out, mode="w+", dtype=dtype, shape=(val_size,))

    train_idx = 0
    val_idx = 0
    written = 0
    t0 = time.time()

    for line_idx, token_ids, _ in _iter_line_token_ids(
        input_path=input_path,
        tokenizer=tokenizer,
        clear_cache_every_lines=clear_cache_every_lines,
    ):
        if not token_ids:
            continue

        ids = np.asarray(token_ids, dtype=np.int64)
        n = ids.size
        remain_train = train_size - train_idx

        if remain_train > 0:
            take_train = min(remain_train, n)
            train_arr[train_idx : train_idx + take_train] = ids[:take_train]
            train_idx += take_train
        else:
            take_train = 0

        take_val = n - take_train
        if take_val > 0:
            val_arr[val_idx : val_idx + take_val] = ids[take_train:]
            val_idx += take_val

        written += n
        if line_idx % log_every_lines == 0:
            elapsed = time.time() - t0
            print(
                f"[write] lines={line_idx} written={written} "
                f"train={train_idx}/{train_size} val={val_idx}/{val_size} "
                f"elapsed={elapsed:.1f}s"
            )

    if train_idx != train_size or val_idx != val_size:
        raise RuntimeError(
            "Token write size mismatch: "
            f"train={train_idx}/{train_size}, val={val_idx}/{val_size}"
        )

    train_arr.flush()
    val_arr.flush()
    elapsed = time.time() - t0
    print(
        f"[write] done written={written} train={train_idx} val={val_idx} "
        f"elapsed={elapsed:.1f}s"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Encode corpus text into train/val token .npy files."
    )
    parser.add_argument("--input", required=True, help="Path to input corpus txt file.")
    parser.add_argument("--vocab", required=True, help="Path to vocab json.")
    parser.add_argument("--merges", required=True, help="Path to merges txt.")
    parser.add_argument("--train-out", required=True, help="Output train .npy path.")
    parser.add_argument("--val-out", required=True, help="Output val .npy path.")
    parser.add_argument(
        "--special-token",
        action="append",
        default=None,
        help="Special token to reserve/match. Repeat for multiple.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.01,
        help="Validation split ratio (token-level, tail split). Default: 0.01",
    )
    parser.add_argument(
        "--dtype",
        choices=["uint16", "int32"],
        default="uint16",
        help="Output token dtype.",
    )
    parser.add_argument(
        "--clear-cache-every-lines",
        type=int,
        default=100000,
        help="Clear tokenizer pretoken cache every N lines to cap RAM.",
    )
    parser.add_argument(
        "--log-every-lines",
        type=int,
        default=50000,
        help="Print progress every N lines.",
    )
    parser.add_argument(
        "--count-only",
        action="store_true",
        help="Only count token stats and print size estimates.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    vocab_path = Path(args.vocab)
    merges_path = Path(args.merges)
    train_out = Path(args.train_out)
    val_out = Path(args.val_out)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab file not found: {vocab_path}")
    if not merges_path.exists():
        raise FileNotFoundError(f"Merges file not found: {merges_path}")
    if not (0.0 < args.val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {args.val_ratio}")

    if not args.count_only and not args.overwrite:
        for p in (train_out, val_out):
            if p.exists():
                raise FileExistsError(f"Output exists (use --overwrite): {p}")

    special_tokens = args.special_token if args.special_token is not None else ["<|endoftext|>"]

    tokenizer = _build_tokenizer(vocab_path, merges_path, special_tokens)
    total_tokens, total_bytes, max_token_id = _count_tokens(
        input_path=input_path,
        tokenizer=tokenizer,
        clear_cache_every_lines=args.clear_cache_every_lines,
        log_every_lines=args.log_every_lines,
    )

    train_size, val_size = _split_sizes(total_tokens, args.val_ratio)
    dtype = np.dtype(args.dtype)

    if dtype == np.dtype("uint16") and max_token_id > np.iinfo(np.uint16).max:
        raise ValueError(
            f"max token id {max_token_id} exceeds uint16 range; use --dtype int32"
        )

    est_total_gib = (total_tokens * dtype.itemsize) / (1024**3)
    est_train_gib = (train_size * dtype.itemsize) / (1024**3)
    est_val_gib = (val_size * dtype.itemsize) / (1024**3)
    bpt = total_bytes / max(1, total_tokens)
    print(
        f"[estimate] total_tokens={total_tokens} bytes/token={bpt:.4f} "
        f"dtype={dtype.name} total={est_total_gib:.3f}GiB "
        f"train={est_train_gib:.3f}GiB val={est_val_gib:.3f}GiB"
    )

    if args.count_only:
        return

    tokenizer = _build_tokenizer(vocab_path, merges_path, special_tokens)
    _write_tokens(
        input_path=input_path,
        tokenizer=tokenizer,
        train_out=train_out,
        val_out=val_out,
        train_size=train_size,
        val_size=val_size,
        dtype=dtype,
        clear_cache_every_lines=args.clear_cache_every_lines,
        log_every_lines=args.log_every_lines,
    )


if __name__ == "__main__":
    main()
