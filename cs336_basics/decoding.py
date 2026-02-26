from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn.functional as F


class TokenizerLike(Protocol):
    def encode(self, text: str) -> list[int]:
        ...

    def decode(self, ids: list[int]) -> str:
        ...


@dataclass(frozen=True)
class DecodeResult:
    token_ids: list[int]
    prompt_token_count: int
    text: str
    completion_text: str


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> int:
    """
    从最后一步 logits 中采样下一个 token。

    输入:
    - logits: shape=(vocab_size,)
    - temperature: 温度；<=0 时退化为贪心 argmax
    - top_p: nucleus 阈值，范围 (0, 1]
    """

    if logits.ndim != 1:
        raise ValueError(f"logits must be 1D, got shape {tuple(logits.shape)}")
    if top_p <= 0 or top_p > 1:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    # temperature<=0 时做贪心，避免除零
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    probs = F.softmax(logits / temperature, dim=-1)

    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)

        # 只保留最小前缀集合 V(p)：累计和首次超过 top_p 后的 token 全部置零
        remove_mask = cumulative > top_p
        remove_mask[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)

        denom = sorted_probs.sum()
        if denom <= 0:
            # 数值退化时回退贪心
            return int(sorted_indices[0].item())
        sorted_probs = sorted_probs / denom
        sampled_pos = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_indices[sampled_pos].item())

    sampled = torch.multinomial(probs, num_samples=1)
    return int(sampled.item())


@torch.no_grad()
def generate_ids(
    model: torch.nn.Module,
    prompt_token_ids: list[int],
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: int | None = None,
    context_length: int | None = None,
    device: str = "cpu",
) -> list[int]:
    """
    自回归生成 token id 序列（返回 prompt + 新生成的完整 ids）。
    """

    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be non-negative, got {max_new_tokens}")
    if len(prompt_token_ids) == 0:
        raise ValueError("prompt_token_ids must not be empty")

    model.eval()
    ids = list(prompt_token_ids)

    # 若未显式传 context_length，则尝试从模型对象上读取
    if context_length is None and hasattr(model, "context_length"):
        context_length = int(getattr(model, "context_length"))

    for _ in range(max_new_tokens):
        window_ids = ids if context_length is None else ids[-context_length:]
        x = torch.tensor(window_ids, dtype=torch.long, device=device).unsqueeze(0)
        logits = model(x)
        next_logits = logits[0, -1, :]
        next_id = sample_next_token(next_logits, temperature=temperature, top_p=top_p)
        ids.append(next_id)

        if eos_token_id is not None and next_id == eos_token_id:
            break

    return ids


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    tokenizer: TokenizerLike,
    prompt: str,
    max_new_tokens: int,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token: str | None = "<|endoftext|>",
    context_length: int | None = None,
    device: str = "cpu",
) -> DecodeResult:
    """
    从字符串 prompt 生成文本，支持温度和 top-p 采样。
    """

    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) == 0:
        raise ValueError("prompt becomes empty after tokenization")

    eos_token_id: int | None = None
    if eos_token is not None:
        eos_ids = tokenizer.encode(eos_token)
        if len(eos_ids) == 1:
            eos_token_id = eos_ids[0]

    all_ids = generate_ids(
        model=model,
        prompt_token_ids=prompt_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        eos_token_id=eos_token_id,
        context_length=context_length,
        device=device,
    )
    text = tokenizer.decode(all_ids)
    completion_text = tokenizer.decode(all_ids[len(prompt_ids) :])
    return DecodeResult(
        token_ids=all_ids,
        prompt_token_count=len(prompt_ids),
        text=text,
        completion_text=completion_text,
    )
