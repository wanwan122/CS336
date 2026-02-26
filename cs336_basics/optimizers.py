from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Optional

import torch
from torch import Tensor


class SGD(torch.optim.Optimizer):
    """
    带学习率衰减 `lr / sqrt(t + 1)` 的 SGD。

    输入:
    - params: 可训练参数（或参数组）
    - lr: 初始学习率

    输出:
    - step() 返回 closure 的 loss（若提供），否则返回 None
    """

    def __init__(self, params: Iterable[Tensor], lr: float = 1e-3):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None):
        loss = None
        if closure is not None:
            # closure 需要在可求导上下文中执行
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("SGD does not support sparse gradients")

                state = self.state[p]
                t = int(state.get("t", 0))
                step_lr = lr / math.sqrt(t + 1)
                p.add_(grad, alpha=-step_lr)
                state["t"] = t + 1

        return loss


class AdamW(torch.optim.Optimizer):
    """
    Loshchilov & Hutter (2019) 的 decoupled AdamW。

    输入:
    - params: 可训练参数（或参数组）
    - lr: 学习率 alpha
    - betas: (beta1, beta2)
    - eps: 数值稳定项 epsilon
    - weight_decay: 权重衰减系数 lambda（与梯度更新解耦）

    输出:
    - step() 返回 closure 的 loss（若提供），否则返回 None
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        beta1, beta2 = betas
        if not 0.0 <= beta1 < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {beta1}")
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {beta2}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdamW does not support sparse gradients")

                state = self.state[p]
                if len(state) == 0:
                    state["t"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)

                state["t"] += 1
                t = state["t"]
                m = state["m"]
                v = state["v"]

                # 一阶矩 / 二阶矩更新
                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # bias correction
                m_hat = m / (1 - beta1**t)
                v_hat = v / (1 - beta2**t)

                # decoupled weight decay
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)

                denom = v_hat.sqrt().add_(eps)
                p.addcdiv_(m_hat, denom, value=-lr)

        return loss


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """
    带线性 warmup 的 cosine 学习率调度。

    分段:
    1) t < T_w: 线性 warmup（从 0 到 alpha_max）
    2) T_w <= t <= T_c: cosine 衰减（从 alpha_max 到 alpha_min）
    3) t > T_c: 保持 alpha_min
    """

    if it < 0:
        raise ValueError(f"it must be non-negative, got {it}")
    if warmup_iters < 0:
        raise ValueError(f"warmup_iters must be non-negative, got {warmup_iters}")
    if cosine_cycle_iters < warmup_iters:
        raise ValueError(
            "cosine_cycle_iters must be >= warmup_iters, "
            f"got {cosine_cycle_iters} < {warmup_iters}"
        )
    if max_learning_rate < 0 or min_learning_rate < 0:
        raise ValueError(
            "learning rates must be non-negative, "
            f"got max={max_learning_rate}, min={min_learning_rate}"
        )

    # 1) 线性 warmup
    if it < warmup_iters:
        if warmup_iters == 0:
            return max_learning_rate
        return max_learning_rate * (it / warmup_iters)

    # 3) 衰减结束后保持最小学习率
    if it > cosine_cycle_iters:
        return min_learning_rate

    # 2) cosine 衰减
    if cosine_cycle_iters == warmup_iters:
        return min_learning_rate
    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return min_learning_rate + cosine * (max_learning_rate - min_learning_rate)


@torch.no_grad()
def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float, eps: float = 1e-6) -> None:
    """
    对参数集合的全局梯度做 L2 norm 裁剪（in-place）。

    g <- g * max_l2_norm / (||g||_2 + eps), 当 ||g||_2 > max_l2_norm 时触发。
    """

    if max_l2_norm <= 0:
        raise ValueError(f"max_l2_norm must be positive, got {max_l2_norm}")

    params = [p for p in parameters if p.grad is not None]
    if len(params) == 0:
        return

    total_sq_norm = torch.zeros((), device=params[0].grad.device, dtype=torch.float32)
    for p in params:
        grad = p.grad
        total_sq_norm += grad.detach().float().pow(2).sum()
    total_norm = total_sq_norm.sqrt()

    clip_coef = max_l2_norm / (total_norm + eps)
    if clip_coef >= 1:
        return

    for p in params:
        p.grad.mul_(clip_coef)


def run_sgd_toy_experiment(lr: float, steps: int = 10, seed: int = 42) -> list[float]:
    """
    讲义 toy case 的最小复现实验。

    输入:
    - lr: 学习率
    - steps: 训练步数
    - seed: 随机种子

    输出:
    - 每一步更新前的 loss 列表
    """

    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")

    torch.manual_seed(seed)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    optimizer = SGD([weights], lr=lr)

    losses: list[float] = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = (weights**2).mean()
        losses.append(loss.detach().cpu().item())
        loss.backward()
        optimizer.step()
    return losses
