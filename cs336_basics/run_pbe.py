from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import regex as re

# GPT-2 同款预分词正则（来自作业文档）。
GPT2_PRETOKEN_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

Token = bytes
Pair = tuple[Token, Token]
Vocab = dict[int, Token]
PretokenCounts = Counter[str]
TokenizedPretokenCounts = Counter[tuple[Token, ...]]


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    *,
    pretoken_pattern: str = GPT2_PRETOKEN_PATTERN,
) -> tuple[Vocab, list[Pair]]:
    """
    字节级 BPE 训练主流程骨架。

    流程顺序（你主要在下方 TODO helper 里补实现）：
    1) 校验参数
    2) 初始化词表（special tokens + 256 字节）
    3) 预分词并计数
    4) 迭代选择最优 pair 做 merge，直到词表达到 `vocab_size`
    """
    _validate_train_bpe_args(input_path=input_path, vocab_size=vocab_size)

    vocab = build_initial_vocab(special_tokens=special_tokens)
    pretoken_counts = build_pretoken_counts(
        input_path=input_path,
        special_tokens=special_tokens,
        pretoken_pattern=pretoken_pattern,
    )
    tokenized_pretoken_counts = encode_pretokens_as_byte_tokens(pretoken_counts)

    pair_counts, pair_to_pretokens = _build_pair_statistics(tokenized_pretoken_counts)

    # 逐轮 merge：只更新受本轮 merge 影响的 pre-token，避免全量重算。
    merges: list[Pair] = []
    while len(vocab) < vocab_size:
        pair_to_merge = choose_merge_pair(pair_counts)
        if pair_to_merge is None:
            # 没有可合并 pair（例如所有 pre-token 长度都 <= 1）时提前结束。
            break

        merged_token = pair_to_merge[0] + pair_to_merge[1]
        affected_pretokens = list(pair_to_pretokens.get(pair_to_merge, ()))
        for pretoken in affected_pretokens:
            count = tokenized_pretoken_counts.pop(pretoken, 0)
            if count == 0:
                continue

            _remove_pretoken_pair_stats(
                pretoken=pretoken,
                count=count,
                pair_counts=pair_counts,
                pair_to_pretokens=pair_to_pretokens,
            )
            merged_pretoken = _merge_single_pretoken(
                pretoken=pretoken,
                pair_to_merge=pair_to_merge,
                merged_token=merged_token,
            )
            tokenized_pretoken_counts[merged_pretoken] += count
            _add_pretoken_pair_stats(
                pretoken=merged_pretoken,
                count=count,
                pair_counts=pair_counts,
                pair_to_pretokens=pair_to_pretokens,
            )

        merges.append(pair_to_merge)
        vocab[len(vocab)] = merged_token

    return vocab, merges


def _validate_train_bpe_args(input_path: str | os.PathLike, vocab_size: int) -> None:
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if not Path(input_path).exists():
        raise FileNotFoundError(f"input_path does not exist: {input_path}")


def build_initial_vocab(special_tokens: list[str]) -> Vocab:
    """
    构建初始词表：
    1) 先按给定顺序加入 special tokens（ID 固定）
    2) 再加入 256 个单字节 token
    """
    vocab: Vocab = {}
    for token in special_tokens:
        vocab[len(vocab)] = token.encode("utf-8")
    for byte_value in range(256):
        vocab[len(vocab)] = bytes([byte_value])
    return vocab


def build_pretoken_counts(
    input_path: str | os.PathLike,
    special_tokens: list[str],
    pretoken_pattern: str = GPT2_PRETOKEN_PATTERN,
) -> PretokenCounts:
    """
    TODO（建议按这个顺序写）：
    1) 读取语料文本
    2) 先按 special tokens 切分，保证后续 merge 不会跨边界
    3) 对每个普通文本 chunk 用 `re.finditer(pretoken_pattern, chunk)` 做预分词
    4) 统计并返回 `Counter[str]`（key 是 pre-token 字符串，value 是出现次数）

    提示：
    - `re.finditer` 比 `re.findall` 更省内存（可迭代处理）
    - special token 本身不要进入普通 pre-token 统计
    """
    context_list = []
    with open(input_path) as f:
        text = f.read()

    if special_tokens:
        pattern = "|".join(map(re.escape, special_tokens))
        context_list = re.split(pattern, text)
    else:
        context_list = [text]

    pretoken_counts = Counter()
    for chunk in context_list:
        pretoken_counts.update(
            match.group(0) for match in re.finditer(pretoken_pattern, chunk)
        )

    return pretoken_counts


def encode_pretokens_as_byte_tokens(pretoken_counts: PretokenCounts) -> TokenizedPretokenCounts:
    encoded_pretokens: TokenizedPretokenCounts = Counter()
    for pretoken, count in pretoken_counts.items():
        byte_seq = pretoken.encode("utf-8")
        encoded_pretokens[tuple(bytes([b]) for b in byte_seq)] = count
    return encoded_pretokens


def _iter_adjacent_pairs(pretoken: tuple[Token, ...]):
    token_iter = iter(pretoken)
    try:
        prev = next(token_iter)
    except StopIteration:
        return
    for curr in token_iter:
        yield (prev, curr)
        prev = curr


def _build_pair_statistics(
    tokenized_pretoken_counts: TokenizedPretokenCounts,
) -> tuple[Counter[Pair], dict[Pair, set[tuple[Token, ...]]]]:
    pair_counts: Counter[Pair] = Counter()
    pair_to_pretokens: dict[Pair, set[tuple[Token, ...]]] = {}
    for pretoken, count in tokenized_pretoken_counts.items():
        unique_pairs: set[Pair] = set()
        for pair in _iter_adjacent_pairs(pretoken):
            pair_counts[pair] += count
            unique_pairs.add(pair)
        for pair in unique_pairs:
            pair_to_pretokens.setdefault(pair, set()).add(pretoken)
    return pair_counts, pair_to_pretokens


def _add_pretoken_pair_stats(
    pretoken: tuple[Token, ...],
    count: int,
    pair_counts: Counter[Pair],
    pair_to_pretokens: dict[Pair, set[tuple[Token, ...]]],
) -> None:
    unique_pairs: set[Pair] = set()
    for pair in _iter_adjacent_pairs(pretoken):
        pair_counts[pair] += count
        unique_pairs.add(pair)
    for pair in unique_pairs:
        pair_to_pretokens.setdefault(pair, set()).add(pretoken)


def _remove_pretoken_pair_stats(
    pretoken: tuple[Token, ...],
    count: int,
    pair_counts: Counter[Pair],
    pair_to_pretokens: dict[Pair, set[tuple[Token, ...]]],
) -> None:
    unique_pairs: set[Pair] = set()
    for pair in _iter_adjacent_pairs(pretoken):
        updated = pair_counts[pair] - count
        if updated > 0:
            pair_counts[pair] = updated
        else:
            pair_counts.pop(pair, None)
        unique_pairs.add(pair)
    for pair in unique_pairs:
        pretoken_set = pair_to_pretokens.get(pair)
        if pretoken_set is None:
            continue
        pretoken_set.discard(pretoken)
        if not pretoken_set:
            pair_to_pretokens.pop(pair, None)


def _merge_single_pretoken(
    pretoken: tuple[Token, ...],
    pair_to_merge: Pair,
    merged_token: Token,
) -> tuple[Token, ...]:
    left, right = pair_to_merge
    merged_pretoken: list[Token] = []
    i = 0
    pretoken_len = len(pretoken)
    while i < pretoken_len:
        if i + 1 < pretoken_len and pretoken[i] == left and pretoken[i + 1] == right:
            merged_pretoken.append(merged_token)
            i += 2
        else:
            merged_pretoken.append(pretoken[i])
            i += 1
    return tuple(merged_pretoken)



def count_pair_frequencies(tokenized_pretoken_counts: TokenizedPretokenCounts) -> Counter[Pair]:
    """
    统计相邻 pair 频次（仅在同一个 pre-token 内部统计，不跨边界）。

    计数要点：
    - 对一个 token 序列 `(t0, t1, t2)`，贡献 `(t0,t1)` 和 `(t1,t2)`
    - 每个 pair 的贡献要乘上该序列的频次
    """
    pair_counts, _ = _build_pair_statistics(tokenized_pretoken_counts)
    return pair_counts


def choose_merge_pair(pair_counts: Counter[Pair]) -> Pair | None:
    """
    TODO：
    选出下一轮要 merge 的 pair。

    规则：
    - 主规则：频次最大
    - 平频：选字典序更大的 pair（保证确定性）
    - 若 `pair_counts` 为空，返回 `None`
    """
    if not pair_counts:
        return None

    # 主规则按频次最大，平频按 pair 字典序最大。
    return max(pair_counts.items(), key=lambda item: (item[1], item[0]))[0]


def apply_merge_to_pretokens(
    tokenized_pretoken_counts: TokenizedPretokenCounts,
    pair_to_merge: Pair,
    merged_token: Token,
) -> TokenizedPretokenCounts:
    """
    TODO：
    在每个 pre-token 序列里，把 `pair_to_merge` 替换为 `merged_token`。

    约束：
    - 从左到右
    - 非重叠替换
    - 序列频次保持不变（沿用输入 Counter 的 value）
    """
    new_tokenized_pretoken_counts: TokenizedPretokenCounts = Counter()
    left, right = pair_to_merge

    for pretoken, count in tokenized_pretoken_counts.items():
        pretoken_len = len(pretoken)
        if pretoken_len < 2:
            new_tokenized_pretoken_counts[pretoken] += count
            continue

        # 如果当前序列没有可合并 pair，直接复用原 key，避免无意义的新列表构造。
        first_match = -1
        for idx in range(pretoken_len - 1):
            if pretoken[idx] == left and pretoken[idx + 1] == right:
                first_match = idx
                break
        if first_match < 0:
            new_tokenized_pretoken_counts[pretoken] += count
            continue

        merged_pretoken = list(pretoken[:first_match])
        merged_pretoken.append(merged_token)
        i = first_match + 2
        while i < pretoken_len:
            if i + 1 < pretoken_len and pretoken[i] == left and pretoken[i + 1] == right:
                merged_pretoken.append(merged_token)
                i += 2
            else:
                merged_pretoken.append(pretoken[i])
                i += 1
        new_tokenized_pretoken_counts[tuple(merged_pretoken)] += count
    return new_tokenized_pretoken_counts


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    # 与 GPT-2 相同的 byte->可打印 unicode 映射，便于序列化可读输出。
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _serialize_vocab_and_merges(
    vocab: Vocab,
    merges: list[Pair],
    *,
    vocab_out: str | os.PathLike,
    merges_out: str | os.PathLike,
) -> None:
    byte_to_unicode = _gpt2_bytes_to_unicode()
    vocab_payload = {
        "".join(byte_to_unicode[b] for b in token_bytes): token_id
        for token_id, token_bytes in vocab.items()
    }
    with open(vocab_out, "w", encoding="utf-8") as f:
        json.dump(vocab_payload, f, ensure_ascii=False)

    with open(merges_out, "w", encoding="utf-8") as f:
        for left, right in merges:
            left_str = "".join(byte_to_unicode[b] for b in left)
            right_str = "".join(byte_to_unicode[b] for b in right)
            f.write(f"{left_str} {right_str}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train byte-level BPE tokenizer.")
    parser.add_argument("--train", action="store_true", help="Run BPE training.")
    parser.add_argument("--input_path", type=str, help="Path to training corpus.")
    parser.add_argument("--vocab_size", type=int, help="Target vocabulary size.")
    parser.add_argument(
        "--special_token",
        action="append",
        default=[],
        help="Special token to add. Can be passed multiple times.",
    )
    parser.add_argument(
        "--vocab_out",
        type=str,
        default=None,
        help="Output JSON path for serialized vocab.",
    )
    parser.add_argument(
        "--merges_out",
        type=str,
        default=None,
        help="Output TXT path for serialized merges.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.train:
        raise ValueError("Please pass --train to run BPE training.")
    if args.input_path is None:
        raise ValueError("--input_path is required when --train is set.")
    if args.vocab_size is None:
        raise ValueError("--vocab_size is required when --train is set.")

    vocab, merges = train_bpe(
        input_path=args.input_path,
        vocab_size=args.vocab_size,
        special_tokens=args.special_token,
    )

    if args.vocab_out is None or args.merges_out is None:
        raise ValueError("Please provide both --vocab_out and --merges_out.")

    vocab_out_path = Path(args.vocab_out)
    merges_out_path = Path(args.merges_out)
    vocab_out_path.parent.mkdir(parents=True, exist_ok=True)
    merges_out_path.parent.mkdir(parents=True, exist_ok=True)
    _serialize_vocab_and_merges(
        vocab,
        merges,
        vocab_out=vocab_out_path,
        merges_out=merges_out_path,
    )
    print(
        f"trained vocab={len(vocab)} merges={len(merges)} "
        f"vocab_out={vocab_out_path} merges_out={merges_out_path}"
    )


if __name__ == "__main__":
    main()
