from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.data import get_batch
from cs336_basics.layers import Embedding, Linear, RMSNorm, TransformerBlock
from cs336_basics.optimizers import AdamW, get_lr_cosine_schedule, gradient_clipping


class CS336CausalLM(nn.Module):
    """
    默认使用你在 layers.py 实现的组件搭建语言模型。
    如需替换成其他模型，仍可用 --model-cls。
    """

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 6,
        d_ff: int = 2048,
        rope_theta: float = 10000.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        _ = dropout
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, weights=None)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    num_heads=n_heads,
                    d_ff=d_ff,
                    max_seq_len=context_length,
                    theta=rope_theta,
                    q_proj_weight=None,
                    k_proj_weight=None,
                    v_proj_weight=None,
                    o_proj_weight=None,
                    w1_weight=None,
                    w2_weight=None,
                    w3_weight=None,
                    ln1_weight=None,
                    ln2_weight=None,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model, eps=1e-5, weights=None)
        self.lm_head = Linear(d_model, vocab_size, weights=None)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, T) -> logits: (B, T, V)
        _, seq_len = input_ids.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"seq_len={seq_len} exceeds context_length={self.context_length}"
            )
        x = self.token_embeddings(input_ids)
        token_positions = torch.arange(seq_len, device=input_ids.device)
        for block in self.layers:
            x = block(x, token_positions=token_positions)
        x = self.ln_final(x)
        return self.lm_head(x)


@dataclass
class TrainConfig:
    train_tokens: str = ""
    val_tokens: str = ""
    token_dtype: str = "int32"
    device: str = "cpu"
    seed: int = 42

    vocab_size: int = 32000
    context_length: int = 256
    batch_size: int = 32

    # 默认模型（当未提供 --model-cls 时启用）
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    rope_theta: float = 10000.0
    dropout: float = 0.0

    max_iters: int = 10000
    eval_interval: int = 500
    eval_iters: int = 50
    log_interval: int = 50

    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 200
    cosine_cycle_iters: int = 10000
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0

    checkpoint_dir: str = "checkpoints"
    checkpoint_interval: int = 1000
    resume: str | None = None

    # 可选：动态加载你自己的模型类（module.path:ClassName）
    model_cls: str | None = None
    model_kwargs_json: str | None = None

    # 可选：W&B
    use_wandb: bool = False
    wandb_project: str = "cs336-assignment1"
    wandb_run_name: str | None = None

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any]) -> "TrainConfig":
        field_names = {f.name for f in fields(cls)}
        unknown = set(config_dict) - field_names
        if unknown:
            raise ValueError(f"Unknown config keys: {sorted(unknown)}")
        return cls(**config_dict)

    @classmethod
    def from_json(cls, path: str | os.PathLike) -> "TrainConfig":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"Config file must be a JSON object: {path}")
        return cls.from_dict(payload)

    def to_json(self, path: str | os.PathLike) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=True)


def _load_tokens_memmap(path: str, dtype: str) -> np.ndarray:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Token file not found: {p}")
    if p.suffix == ".npy":
        # .npy 走 mmap_mode='r'，避免整文件读入内存
        arr = np.load(p, mmap_mode="r")
    else:
        # 原始二进制走 memmap
        arr = np.memmap(p, mode="r", dtype=np.dtype(dtype))
    if arr.ndim != 1:
        raise ValueError(f"Token array must be 1D, got shape {arr.shape} from {p}")
    return arr


def _import_symbol(path: str) -> Any:
    # path 示例: "my_package.my_module:TransformerLM"
    if ":" not in path:
        raise ValueError(f"Invalid symbol path: {path}. Expect 'module.path:Symbol'.")
    module_path, symbol_name = path.split(":", 1)
    module = __import__(module_path, fromlist=[symbol_name])
    return getattr(module, symbol_name)


def _build_model(cfg: TrainConfig) -> nn.Module:
    if cfg.model_cls:
        model_cls = _import_symbol(cfg.model_cls)
        kwargs: dict[str, Any] = {}
        if cfg.model_kwargs_json:
            with open(cfg.model_kwargs_json, "r", encoding="utf-8") as f:
                kwargs = json.load(f)
        return model_cls(**kwargs)
    return CS336CausalLM(
        vocab_size=cfg.vocab_size,
        context_length=cfg.context_length,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        d_ff=cfg.d_ff,
        rope_theta=cfg.rope_theta,
        dropout=cfg.dropout,
    )


@torch.no_grad()
def _estimate_loss(
    model: nn.Module,
    dataset: np.ndarray,
    batch_size: int,
    context_length: int,
    eval_iters: int,
    device: str,
) -> float:
    model.eval()
    losses: list[float] = []
    for _ in range(eval_iters):
        x, y = get_batch(
            dataset=dataset,
            batch_size=batch_size,
            context_length=context_length,
            device=device,
        )
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train(cfg: TrainConfig) -> None:
    if not cfg.train_tokens or not cfg.val_tokens:
        raise ValueError("train_tokens and val_tokens must be provided in config.")

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    train_tokens = _load_tokens_memmap(cfg.train_tokens, cfg.token_dtype)
    val_tokens = _load_tokens_memmap(cfg.val_tokens, cfg.token_dtype)

    model = _build_model(cfg).to(cfg.device)
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.eps,
        weight_decay=cfg.weight_decay,
    )

    start_iter = 0
    if cfg.resume:
        start_iter = load_checkpoint(cfg.resume, model=model, optimizer=optimizer)
        print(f"[resume] loaded checkpoint={cfg.resume}, start_iter={start_iter}")

    wandb_run = None
    if cfg.use_wandb:
        try:
            import wandb  # type: ignore
        except ImportError as e:
            raise RuntimeError("use_wandb=True but wandb is not installed.") from e
        wandb_run = wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            config=cfg.__dict__,
        )

    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    t0 = time.time()

    for it in range(start_iter + 1, cfg.max_iters + 1):
        lr_t = get_lr_cosine_schedule(
            it=it,
            max_learning_rate=cfg.lr,
            min_learning_rate=cfg.min_lr,
            warmup_iters=cfg.warmup_iters,
            cosine_cycle_iters=cfg.cosine_cycle_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr_t

        x, y = get_batch(
            dataset=train_tokens,
            batch_size=cfg.batch_size,
            context_length=cfg.context_length,
            device=cfg.device,
        )

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()

        if cfg.grad_clip > 0:
            gradient_clipping(model.parameters(), max_l2_norm=cfg.grad_clip)

        optimizer.step()

        if it % cfg.log_interval == 0:
            elapsed = time.time() - t0
            msg = (
                f"[train] it={it:7d} "
                f"loss={loss.item():.4f} "
                f"lr={lr_t:.6e} "
                f"elapsed={elapsed:.1f}s"
            )
            print(msg)
            if wandb_run is not None:
                wandb_run.log(
                    {"train/loss": loss.item(), "train/lr": lr_t, "iter": it},
                    step=it,
                )

        if it % cfg.eval_interval == 0:
            val_loss = _estimate_loss(
                model=model,
                dataset=val_tokens,
                batch_size=cfg.batch_size,
                context_length=cfg.context_length,
                eval_iters=cfg.eval_iters,
                device=cfg.device,
            )
            print(f"[valid] it={it:7d} val_loss={val_loss:.4f}")
            if wandb_run is not None:
                wandb_run.log({"valid/loss": val_loss, "iter": it}, step=it)

        if it % cfg.checkpoint_interval == 0:
            ckpt_path = os.path.join(cfg.checkpoint_dir, f"iter_{it}.pt")
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                iteration=it,
                out=ckpt_path,
            )
            print(f"[ckpt] saved: {ckpt_path}")

    final_ckpt = os.path.join(cfg.checkpoint_dir, "last.pt")
    save_checkpoint(model=model, optimizer=optimizer, iteration=cfg.max_iters, out=final_ckpt)
    print(f"[done] final checkpoint: {final_ckpt}")

    if wandb_run is not None:
        wandb_run.finish()


def _coerce_override_value(raw: str) -> Any:
    # 支持命令行覆盖数字/布尔/null/数组/对象，字符串保持原样
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def _apply_overrides(cfg: TrainConfig, overrides: list[str]) -> TrainConfig:
    if not overrides:
        return cfg

    cfg_dict = asdict(cfg)
    field_names = set(cfg_dict.keys())
    for entry in overrides:
        if "=" not in entry:
            raise ValueError(
                f"Invalid --set format: {entry}. Expected key=value."
            )
        key, raw_value = entry.split("=", 1)
        if key not in field_names:
            raise ValueError(f"Unknown config key in --set: {key}")
        cfg_dict[key] = _coerce_override_value(raw_value)
    return TrainConfig.from_dict(cfg_dict)


def _parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train language model (assignment 1).")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to JSON training config.",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help='Override config field, e.g. --set lr=0.0005 --set max_iters=2000',
    )
    parser.add_argument(
        "--dump-default-config",
        type=str,
        default=None,
        help="Write default config JSON to this path and exit.",
    )
    args = parser.parse_args()

    if args.dump_default_config:
        TrainConfig().to_json(args.dump_default_config)
        print(f"[config] wrote default config to {args.dump_default_config}")
        raise SystemExit(0)

    cfg = TrainConfig.from_json(args.config)
    return _apply_overrides(cfg, args.set)


def main() -> None:
    cfg = _parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
