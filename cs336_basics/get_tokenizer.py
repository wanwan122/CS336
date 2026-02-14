from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path

import regex as re

from cs336_basics.run_pbe import GPT2_PRETOKEN_PATTERN

Token = bytes
Pair = tuple[Token, Token]


def _gpt2_bytes_to_unicode() -> dict[int, str]:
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
    return dict(zip(bs, (chr(c) for c in cs)))


def _gpt2_unicode_to_byte() -> dict[str, int]:
    byte_to_unicode = _gpt2_bytes_to_unicode()
    return {unicode_char: byte for byte, unicode_char in byte_to_unicode.items()}


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self._id_to_token: dict[int, bytes] = dict(vocab)
        self._merges: list[tuple[bytes, bytes]] = list(merges)
        self.special_tokens: list[str] = list(special_tokens or [])

        # bytes -> id（若有重复 token bytes，保留更小 id）
        self._token_to_id: dict[bytes, int] = {}
        for token_id in sorted(self._id_to_token):
            token_bytes = self._id_to_token[token_id]
            self._token_to_id.setdefault(token_bytes, token_id)

        # merge 优先级：rank 越小越早 merge
        self._merge_rank: dict[tuple[bytes, bytes], int] = {}
        for rank, pair in enumerate(self._merges):
            self._merge_rank.setdefault(pair, rank)

        # special token -> id（若 vocab 里没有就补进去）
        self._special_token_to_id: dict[str, int] = {}
        next_id = (max(self._id_to_token) + 1) if self._id_to_token else 0
        for tok in self.special_tokens:
            tok_b = tok.encode("utf-8")
            if tok_b not in self._token_to_id:
                self._id_to_token[next_id] = tok_b
                self._token_to_id[tok_b] = next_id
                next_id += 1
            self._special_token_to_id[tok] = self._token_to_id[tok_b]

        # 预分词 regex
        self._pretoken_re = re.compile(GPT2_PRETOKEN_PATTERN)

        # special token 匹配 regex（长度降序，处理重叠 special token）
        if self.special_tokens:
            uniq = sorted(set(self.special_tokens), key=lambda s: (-len(s), s))
            self._special_re = re.compile("|".join(re.escape(s) for s in uniq))
        else:
            self._special_re = None

        # 可选：pretoken 编码缓存，加速 encode
        self._pretoken_cache: dict[bytes, tuple[int, ...]] = {}


    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        """
        TODO:
        从序列化文件加载 tokenizer，并返回 Tokenizer 实例。

        输入:
        - vocab_filepath: vocab JSON 路径
          格式通常是 {serialized_token_str: token_id}
        - merges_filepath: merges TXT 路径
          每行形如 "<left> <right>"
        - special_tokens: 同 __init__

        输出:
        - Tokenizer 实例

        关键点:
        - 需要把 GPT-2 的序列化字符串 token 还原为 bytes。
        - merges 也需要同样的还原逻辑。
        """
        unicode_to_byte = _gpt2_unicode_to_byte()

        with open(vocab_filepath, encoding="utf-8") as vocab_file:
            vocab_payload: dict[str, int] = json.load(vocab_file)

        vocab: dict[int, bytes] = {}
        for serialized_token, token_id in vocab_payload.items():
            vocab[int(token_id)] = bytes(unicode_to_byte[ch] for ch in serialized_token)

        merges: list[tuple[bytes, bytes]] = []
        with open(merges_filepath, encoding="utf-8") as merges_file:
            for raw_line in merges_file:
                line = raw_line.strip()
                if not line:
                    continue
                parts = line.split(" ")
                if len(parts) != 2:
                    continue
                left_str, right_str = parts
                left = bytes(unicode_to_byte[ch] for ch in left_str)
                right = bytes(unicode_to_byte[ch] for ch in right_str)
                merges.append((left, right))

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def encode(self, text: str) -> list[int]:
        """
        TODO:
        把输入字符串编码为 token id 序列。

        输入:
        - text: str
        输出:
        - list[int]

        行为要求（按作业/测试）:
        1) 特殊 token 必须优先整体匹配，不能被拆分。
        2) 普通文本用 GPT-2 预分词 regex 切分。
        3) 每个 pre-token 先转 UTF-8 bytes，再按 merges 顺序执行 BPE。
        4) 最终把 bytes token 映射成 token id。
        """
        if not text:
            return []

        token_ids: list[int] = []

        # 没有 special token 时，直接按普通预分词处理整段文本。
        if self._special_re is None:
            for pretoken in self._pretoken_re.findall(text):
                token_ids.extend(self._encode_pretoken(pretoken))
            return token_ids

        # 有 special token 时，先按 special token 切分：
        # - special 本身直接映射为单个 id
        # - 普通片段再走 GPT-2 预分词 + BPE
        chunk_start = 0
        for match in self._special_re.finditer(text):
            start, end = match.span()
            if start > chunk_start:
                ordinary_chunk = text[chunk_start:start]
                for pretoken in self._pretoken_re.findall(ordinary_chunk):
                    token_ids.extend(self._encode_pretoken(pretoken))

            special_token = match.group(0)
            token_ids.append(self._special_token_to_id[special_token])
            chunk_start = end

        if chunk_start < len(text):
            tail_chunk = text[chunk_start:]
            for pretoken in self._pretoken_re.findall(tail_chunk):
                token_ids.extend(self._encode_pretoken(pretoken))

        return token_ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        """
        TODO:
        流式编码接口，避免一次把大文本全读进内存。

        输入:
        - iterable: Iterable[str]，例如文件对象（按行迭代）
        输出:
        - Iterator[int]，逐个 yield token id

        行为要求:
        - 语义上应与把所有字符串拼起来再 encode 一致。
        - 内存友好：不要先把 iterable 全部 materialize 成一个大字符串。
        """
        for chunk in iterable:
            for token_id in self.encode(chunk):
                yield token_id

    def decode(self, ids: list[int]) -> str:
        """
        TODO:
        把 token id 序列还原成字符串。

        输入:
        - ids: list[int]
        输出:
        - str

        行为要求:
        - 先做 id -> token bytes，再拼接。
        - 用 UTF-8 解码，遇到非法字节使用替换字符（errors='replace'）。
        """
        token_bytes: list[bytes] = []
        for token_id in ids:
            token = self._id_to_token.get(token_id)
            if token is None:
                raise ValueError(f"Unknown token id: {token_id}")
            token_bytes.append(token)
        return b"".join(token_bytes).decode("utf-8", errors="replace")

    def _encode_pretoken(self, pretoken: str) -> tuple[int, ...]:
        """
        TODO（可选 helper）:
        编码单个 pre-token。

        输入:
        - pretoken: str
        输出:
        - tuple[int, ...]（该 pre-token 对应的一段 token ids）
        """
        if not pretoken:
            return ()

        pretoken_bytes = pretoken.encode("utf-8")
        cached = self._pretoken_cache.get(pretoken_bytes)
        if cached is not None:
            return cached

        tokens: list[bytes] = [bytes([b]) for b in pretoken_bytes]

        while len(tokens) > 1:
            best_pair: tuple[bytes, bytes] | None = None
            best_rank: int | None = None

            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self._merge_rank.get(pair)
                if rank is None:
                    continue
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_pair = pair

            if best_pair is None:
                break

            merged_tokens: list[bytes] = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best_pair:
                    merged_tokens.append(tokens[i] + tokens[i + 1])
                    i += 2
                else:
                    merged_tokens.append(tokens[i])
                    i += 1
            tokens = merged_tokens

        encoded_ids: list[int] = []
        for token_bytes in tokens:
            token_id = self._token_to_id.get(token_bytes)
            if token_id is None:
                raise ValueError(f"Token bytes not found in vocabulary: {token_bytes!r}")
            encoded_ids.append(token_id)

        result = tuple(encoded_ids)
        self._pretoken_cache[pretoken_bytes] = result
        return result