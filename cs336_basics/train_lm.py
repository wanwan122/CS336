from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

from cs336_basics.checkpointing import load_checkpoint, save_checkpoint
from cs336_basics.data import get_batch
from cs336_basics.get_tokenizer import Tokenizer
from cs336_basics.layers import (
    Embedding,
    Linear,
    MultiHeadSelfAttention,
    MultiHeadSelfAttentionWithRope,
    RMSNorm,
    SwiGLU,
)
from cs336_basics.optimizers import AdamW, get_lr_cosine_schedule, gradient_clipping


class IdentityNorm(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class TransformerBlockWithAblation(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        context_length: int,
        rope_theta: float,
        no_rms_norm: bool,
        norm_mode: str,
        no_rope: bool,
    ):
        super().__init__()
        self.norm_mode = norm_mode
        self.no_rope = no_rope

        if no_rope:
            self.attn = MultiHeadSelfAttention(
                d_model=d_model,
                num_heads=num_heads,
                q_proj_weight=None,
                k_proj_weight=None,
                v_proj_weight=None,
                o_proj_weight=None,
            )
        else:
            self.attn = MultiHeadSelfAttentionWithRope(
                d_model=d_model,
                num_heads=num_heads,
                q_proj_weight=None,
                k_proj_weight=None,
                v_proj_weight=None,
                o_proj_weight=None,
                max_seq_len=context_length,
                theta=rope_theta,
            )

        self.ffn = SwiGLU(
            d_model=d_model,
            d_ff=d_ff,
            w1_weight=None,
            w2_weight=None,
            w3_weight=None,
        )

        norm_cls: type[nn.Module]
        norm_cls = IdentityNorm if no_rms_norm else RMSNorm
        self.ln1 = norm_cls(d_model) if norm_cls is RMSNorm else norm_cls()
        self.ln2 = norm_cls(d_model) if norm_cls is RMSNorm else norm_cls()

    def _run_attn(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        if self.no_rope:
            return self.attn(x)
        return self.attn(x, token_positions=token_positions)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        if self.norm_mode == "pre":
            h = x + self._run_attn(self.ln1(x), token_positions)
            return h + self.ffn(self.ln2(h))

        h = self.ln1(x + self._run_attn(x, token_positions))
        return self.ln2(h + self.ffn(h))


class CS336CausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 2048,
        rope_theta: float = 10000.0,
        no_rms_norm: bool = False,
        norm_mode: str = "pre",
        no_rope: bool = False,
    ):
        super().__init__()
        self.context_length = context_length
        self.token_embeddings = Embedding(vocab_size, d_model, weights=None)
        self.blocks = nn.ModuleList(
            [
                TransformerBlockWithAblation(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    context_length=context_length,
                    rope_theta=rope_theta,
                    no_rms_norm=no_rms_norm,
                    norm_mode=norm_mode,
                    no_rope=no_rope,
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final: nn.Module = IdentityNorm() if no_rms_norm else RMSNorm(d_model)
        self.lm_head = Linear(d_model, vocab_size, weights=None)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, seq_len = input_ids.shape
        if seq_len > self.context_length:
            raise ValueError(
                f"seq_len={seq_len} exceeds context_length={self.context_length}"
            )

        x = self.token_embeddings(input_ids)
        token_positions = torch.arange(seq_len, device=input_ids.device)
        for block in self.blocks:
            x = block(x, token_positions=token_positions)
        x = self.ln_final(x)
        return self.lm_head(x)


def _parse_special_tokens(raw: str) -> list[str]:
    if not raw.strip():
        return ["<|endoftext|>"]
    return [tok for tok in (part.strip() for part in raw.split(",")) if tok]


def _load_token_array(path: str, dtype: str) -> npt.NDArray[np.integer]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Token file not found: {p}")
    if p.suffix == ".npy":
        arr = np.load(p, mmap_mode="r")
    else:
        arr = np.memmap(p, mode="r", dtype=np.dtype(dtype))
    if arr.ndim != 1:
        raise ValueError(f"Token array must be 1D, got shape {arr.shape} from {p}")
    return arr


def _build_token_cache_from_text(
    train_text: str,
    vocab_path: str,
    merges_path: str,
    token_dtype: str,
    val_ratio: float,
    cache_dir: str,
    rebuild_cache: bool,
    special_tokens: list[str],
    clear_cache_every_lines: int,
    data_log_every_lines: int,
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
    text_path = Path(train_text)
    if not text_path.exists():
        raise FileNotFoundError(f"Training text not found: {text_path}")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    dtype = np.dtype(token_dtype)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_prefix = f"{text_path.stem}_{Path(vocab_path).stem}_{dtype.name}"
    train_cache = cache_root / f"{cache_prefix}_train.npy"
    val_cache = cache_root / f"{cache_prefix}_val.npy"

    if not rebuild_cache and train_cache.exists() and val_cache.exists():
        print(f"[data] use cached tokens: {train_cache} / {val_cache}")
        return _load_token_array(str(train_cache), token_dtype), _load_token_array(
            str(val_cache), token_dtype
        )

    tokenizer = Tokenizer.from_files(
        vocab_filepath=vocab_path,
        merges_filepath=merges_path,
        special_tokens=special_tokens,
    )

    total_tokens = 0
    line_idx = 0
    with text_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            total_tokens += len(tokenizer.encode(line))
            if clear_cache_every_lines > 0 and line_idx % clear_cache_every_lines == 0:
                tokenizer._pretoken_cache.clear()
            if data_log_every_lines > 0 and line_idx % data_log_every_lines == 0:
                print(f"[count] lines={line_idx} total_tokens={total_tokens}")

    if line_idx == 0 or total_tokens == 0:
        raise ValueError("Input text has no tokens after encoding.")

    train_size = int(total_tokens * (1.0 - val_ratio))
    val_size = total_tokens - train_size
    if train_size <= 0 or val_size <= 0:
        raise ValueError(
            f"Invalid split from total_tokens={total_tokens}, val_ratio={val_ratio}"
        )

    print(
        f"[data] build cache total={total_tokens} train={train_size} "
        f"val={val_size} dtype={dtype.name}"
    )

    train_arr = np.lib.format.open_memmap(
        train_cache, mode="w+", dtype=dtype, shape=(train_size,)
    )
    val_arr = np.lib.format.open_memmap(
        val_cache, mode="w+", dtype=dtype, shape=(val_size,)
    )

    tokenizer._pretoken_cache.clear()
    train_idx = 0
    val_idx = 0
    written = 0
    with text_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f, start=1):
            token_ids = tokenizer.encode(line)
            if not token_ids:
                continue
            ids = np.asarray(token_ids, dtype=np.int64)
            n = ids.size

            remain_train = train_size - train_idx
            take_train = min(max(remain_train, 0), n)
            if take_train > 0:
                train_arr[train_idx : train_idx + take_train] = ids[:take_train]
                train_idx += take_train

            take_val = n - take_train
            if take_val > 0:
                val_arr[val_idx : val_idx + take_val] = ids[take_train:]
                val_idx += take_val

            written += n
            if clear_cache_every_lines > 0 and line_idx % clear_cache_every_lines == 0:
                tokenizer._pretoken_cache.clear()
            if data_log_every_lines > 0 and line_idx % data_log_every_lines == 0:
                print(
                    f"[write] lines={line_idx} train={train_idx}/{train_size} "
                    f"val={val_idx}/{val_size} written={written}"
                )

    if train_idx != train_size or val_idx != val_size:
        raise RuntimeError(
            f"Token write mismatch: train={train_idx}/{train_size}, "
            f"val={val_idx}/{val_size}"
        )

    train_arr.flush()
    val_arr.flush()
    print(f"[data] cached to {train_cache} and {val_cache}")

    return _load_token_array(str(train_cache), token_dtype), _load_token_array(
        str(val_cache), token_dtype
    )


def _load_train_val_data(
    args: argparse.Namespace,
) -> tuple[npt.NDArray[np.integer], npt.NDArray[np.integer]]:
    if args.train_tokens and args.val_tokens:
        return _load_token_array(args.train_tokens, args.token_dtype), _load_token_array(
            args.val_tokens, args.token_dtype
        )

    if not args.train_text:
        raise ValueError(
            "Need either (--train_tokens and --val_tokens) or "
            "(--train_text with --vocab_path and --merges_path)."
        )
    if not args.vocab_path or not args.merges_path:
        raise ValueError("--vocab_path and --merges_path are required for --train_text.")

    return _build_token_cache_from_text(
        train_text=args.train_text,
        vocab_path=args.vocab_path,
        merges_path=args.merges_path,
        token_dtype=args.token_dtype,
        val_ratio=args.val_ratio,
        cache_dir=args.token_cache_dir,
        rebuild_cache=args.rebuild_token_cache,
        special_tokens=_parse_special_tokens(args.special_tokens),
        clear_cache_every_lines=args.clear_cache_every_lines,
        data_log_every_lines=args.data_log_every_lines,
    )


@torch.no_grad()
def estimate_val_loss(
    model: nn.Module,
    val_data: npt.NDArray[np.integer],
    batch_size: int,
    context_length: int,
    eval_iters: int,
    device: str,
) -> float:
    model.eval()
    losses = []
    for _ in range(eval_iters):
        vx, vy = get_batch(val_data, batch_size, context_length, device)
        v_logits = model(vx)
        v_loss = F.cross_entropy(v_logits.reshape(-1, v_logits.size(-1)), vy.reshape(-1))
        losses.append(float(v_loss.item()))
    model.train()
    return float(np.mean(losses))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    # --- 数据参数 ---
    parser.add_argument("--train_text", type=str, default="")
    parser.add_argument("--vocab_path", type=str, default="")
    parser.add_argument("--merges_path", type=str, default="")
    parser.add_argument("--special_tokens", type=str, default="<|endoftext|>")
    parser.add_argument("--train_tokens", type=str, default="")
    parser.add_argument("--val_tokens", type=str, default="")
    parser.add_argument("--token_dtype", type=str, default="int32", choices=["uint16", "int32"])
    parser.add_argument("--val_ratio", type=float, default=0.01)
    parser.add_argument("--token_cache_dir", type=str, default="data/token_cache")
    parser.add_argument("--rebuild_token_cache", action="store_true")
    parser.add_argument("--clear_cache_every_lines", type=int, default=100000)
    parser.add_argument("--data_log_every_lines", type=int, default=50000)

    # --- 模型基础超参数 ---
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--context_length", type=int, default=256)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--d_ff", type=int, default=2048)
    parser.add_argument("--vocab_size", type=int, default=10000)
    parser.add_argument("--rope_theta", type=float, default=10000.0)

    # --- 实验/消融 (Ablation) 开关 ---
    parser.add_argument("--no_rms_norm", action="store_true")
    parser.add_argument(
        "--norm_mode",
        type=str,
        default="pre",
        choices=["pre", "post"],
        help="Normalization placement",
    )
    parser.add_argument("--no_rope", action="store_true")

    # --- 训练超参数 ---
    parser.add_argument("--max_iters", type=int, default=5000)
    parser.add_argument("--eval_interval", type=int, default=100)
    parser.add_argument("--eval_iters", type=int, default=20)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min_lr", type=float, default=3e-5)
    parser.add_argument("--warmup_iters", type=int, default=200)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max_norm", type=float, default=1.0)

    # --- 运行/日志参数 ---
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="checkpoints/tinystories")
    parser.add_argument("--run_name", type=str, default="tinystories-run")
    parser.add_argument("--checkpoint_interval", type=int, default=500)
    parser.add_argument("--wandb_project", type=str, default="cs336-assignment1")
    parser.add_argument("--wandb_entity", type=str, default="")
    parser.add_argument("--wandb_mode", type=str, default="online")
    parser.add_argument("--disable_wandb", action="store_true")
    parser.add_argument("--no_resume", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device=cuda but CUDA is not available.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_data, val_data = _load_train_val_data(args)

    model = CS336CausalLM(
        vocab_size=args.vocab_size,
        context_length=args.context_length,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        d_ff=args.d_ff,
        rope_theta=args.rope_theta,
        no_rms_norm=args.no_rms_norm,
        norm_mode=args.norm_mode,
        no_rope=args.no_rope,
    ).to(args.device)

    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        weight_decay=args.weight_decay,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    ckpt_path = os.path.join(args.out_dir, "ckpt.pt")

    start_iter = 0
    if not args.no_resume and os.path.exists(ckpt_path):
        start_iter = load_checkpoint(ckpt_path, model, optimizer)
        print(f"Resuming from iteration {start_iter}")

    wandb_run = None
    if not args.disable_wandb:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config=vars(args),
            entity=args.wandb_entity or None,
            mode=args.wandb_mode,
        )

    t0 = time.time()

    model.train()
    for it in range(start_iter, args.max_iters):
        lr = get_lr_cosine_schedule(
            it=it + 1,
            max_learning_rate=args.lr,
            min_learning_rate=args.min_lr,
            warmup_iters=args.warmup_iters,
            cosine_cycle_iters=args.max_iters,
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.context_length, args.device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        if torch.isnan(loss):
            raise RuntimeError(f"Loss is NaN at iter={it}")
        loss.backward()
        if args.max_norm > 0:
            gradient_clipping(model.parameters(), max_l2_norm=args.max_norm)
        optimizer.step()

        should_eval = (it % args.eval_interval == 0) or (it == args.max_iters - 1)
        if should_eval:
            val_loss = estimate_val_loss(
                model=model,
                val_data=val_data,
                batch_size=args.batch_size,
                context_length=args.context_length,
                eval_iters=args.eval_iters,
                device=args.device,
            )
            elapsed = time.time() - t0
            print(
                f"Iter {it}: train_loss {loss.item():.4f}, "
                f"val_loss {val_loss:.4f}, lr {lr:.2e}, elapsed {elapsed:.1f}s"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {
                        "train/loss": loss.item(),
                        "val/loss": val_loss,
                        "lr": lr,
                        "iter": it + 1,
                    },
                    step=it + 1,
                )
        elif (it + 1) % args.log_interval == 0:
            elapsed = time.time() - t0
            print(
                f"[train] iter={it + 1} loss={loss.item():.4f} "
                f"lr={lr:.2e} elapsed={elapsed:.1f}s"
            )
            if wandb_run is not None:
                wandb_run.log(
                    {"train/loss": loss.item(), "lr": lr, "iter": it + 1},
                    step=it + 1,
                )

        if (it + 1) % args.checkpoint_interval == 0:
            save_checkpoint(model, optimizer, it + 1, ckpt_path)
            print(f"Checkpoint saved to {ckpt_path}")

    save_checkpoint(model, optimizer, args.max_iters, ckpt_path)
    print(f"Training done. Final checkpoint: {ckpt_path}")

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
