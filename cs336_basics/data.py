from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch


def get_batch(
    dataset: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从一维 token 序列中采样语言建模 batch。

    返回:
    - x: shape=(batch_size, context_length)
    - y: shape=(batch_size, context_length), 且 y = x 向右平移一位
    """

    if dataset.ndim != 1:
        raise ValueError(f"dataset must be 1D, got shape {dataset.shape}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}")
    if len(dataset) <= context_length:
        raise ValueError(
            "dataset length must be greater than context_length, "
            f"got len={len(dataset)}, context_length={context_length}"
        )

    num_possible_starts = len(dataset) - context_length
    starts = np.random.randint(0, num_possible_starts, size=batch_size)
    offsets = np.arange(context_length)
    indices = starts[:, None] + offsets[None, :]

    x_np = dataset[indices]
    y_np = dataset[indices + 1]

    x = torch.as_tensor(x_np, dtype=torch.long, device=device)
    y = torch.as_tensor(y_np, dtype=torch.long, device=device)
    return x, y
