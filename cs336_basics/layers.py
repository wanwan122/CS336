import torch
import torch.nn as nn
from jaxtyping import Float, Int, Bool
from torch import Tensor
import math

def silu(x: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    return x * torch.sigmoid(x)

def softmax(x: Float[Tensor, "... d"], dim: int) -> Float[Tensor, "... d"]:
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)

def scaled_dot_product_attention(Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    scores = torch.einsum("...qd,...kd->...qk", Q, K) / (Q.shape[-1] ** 0.5)
    
    if mask is not None:
        if mask.dtype is not torch.bool:
            mask = mask != 0
        scores = scores.masked_fill(~mask, float("-inf"))
    
    return torch.einsum("...qk,...kv->...qv", softmax(scores, dim=-1), V)

def cross_entropy(inputs: Float[Tensor, "... vocab_size"], targets: Int[Tensor, "..."]) -> Float[Tensor, ""]:
    # Stable cross-entropy:
    # CE = mean(logsumexp(logits) - logits[target])
    if inputs.shape[:-1] != targets.shape:
        raise ValueError("inputs 前导维度必须与 targets 形状一致")
    
    m = torch.max(inputs,dim=-1,keepdim=True).values
    targets = targets.to(dtype=torch.long, device=inputs.device)

    log_denom = m.squeeze(-1) + torch.log(torch.sum(torch.exp(inputs-m),dim=-1))
    target_logits = torch.gather(inputs, dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    return (log_denom - target_logits).mean()

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weights=None):
        super().__init__()
        if weights is None:
            weights = torch.empty((num_embeddings, embedding_dim))
            nn.init.trunc_normal_(weights, mean=0.0, std=1.0, a=-3.0, b=3.0)
            self.weights = nn.Parameter(weights)
        else:
            self.weights = nn.Parameter(weights)

    def forward(self, token_ids: Int[Tensor, " ..."]) -> Float[Tensor, " ... embedding_dim"]:
        one_hot = torch.nn.functional.one_hot(
            token_ids, num_classes=self.weights.shape[0]
        ).to(self.weights.dtype)
        return torch.einsum("...v,vd->...d", one_hot, self.weights)
        
class Linear(nn.Module):
    def __init__(self, d_in, d_out, weights):
        super().__init__()
        if weights is None:
            weights = torch.empty((d_out, d_in))
            std = (2.0 / (d_in + d_out)) ** 0.5
            nn.init.trunc_normal_(weights, mean=0.0, std=std, a=-3*std, b=3*std)
            self.weights = nn.Parameter(weights)
        else:
            self.weights = nn.Parameter(weights)

    def forward(self, in_features: Float[Tensor, " ... d_in"]) -> Float[Tensor, " ... d_out"]:
        return torch.einsum("...i,oi->...o", in_features, self.weights)

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6, weights=None):
        super().__init__()
        self.eps = eps
        if weights is None:
            self.weight = nn.Parameter(torch.ones(d_model))
        else:
            self.weight = nn.Parameter(weights)

    def forward(self, x: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        rms = (x.pow(2).mean(-1, keepdim=True) + self.eps) ** 0.5
        return torch.einsum("...d,d->...d", x / rms, self.weight)

class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, w1_weight, w2_weight, w3_weight):
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        if w1_weight is None:
            w1_weight = torch.empty((d_ff, d_model))
            std = (2.0 / (d_model + d_ff)) ** 0.5
            nn.init.trunc_normal_(w1_weight, mean=0.0, std=std, a=-3*std, b=3*std)
            self.w1 = nn.Parameter(w1_weight)
        else:
            self.w1 = nn.Parameter(w1_weight)
        
        if w2_weight is None:
            w2_weight = torch.empty((d_model, d_ff))
            std = (2.0 / (d_model + d_ff)) ** 0.5
            nn.init.trunc_normal_(w2_weight, mean=0.0, std=std, a=-3*std, b=3*std)
            self.w2 = nn.Parameter(w2_weight)
        else:
            self.w2 = nn.Parameter(w2_weight)
        
        if w3_weight is None:
            w3_weight = torch.empty((d_ff, d_model))
            std = (2.0 / (d_model + d_ff)) ** 0.5
            nn.init.trunc_normal_(w3_weight, mean=0.0, std=std, a=-3*std, b=3*std)
            self.w3 = nn.Parameter(w3_weight)
        else:
            self.w3 = nn.Parameter(w3_weight)

    def forward(self, in_features: Float[Tensor, " ... d_model"]) -> Float[Tensor, " ... d_model"]:
        # up-project to d_ff, apply SiLU gate, then down-project back to d_model
        w1_out = torch.einsum("...m,fm->...f", in_features, self.w1)
        w3_out = torch.einsum("...m,fm->...f", in_features, self.w3)
        hidden = silu(w1_out) * w3_out
        return torch.einsum("...f,mf->...m", hidden, self.w2)

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_position_embeddings, max_seq_len=2048, base=10000):
        super().__init__()
        self.d_model = d_model
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.inv_freq = 1.0 / (base ** (torch.arange(0, d_model, 2).float() / d_model))
        if max_seq_len is not None:
            t = torch.arange(max_seq_len).float()
            freqs = torch.einsum("t,d->td", t, self.inv_freq)
            cos = freqs.cos()
            sin = freqs.sin()
            self.register_buffer("cos", cos, persistent=False)
            self.register_buffer("sin", sin, persistent=False)

    def forward(self, in_query_or_key: Float[Tensor, " ... sequence_length d_k"], token_positions: Int[Tensor, " ... sequence_length"] = None):            
        d_k = in_query_or_key.shape[-1]
        if d_k % 2 != 0:
            raise ValueError("RoPE requires an even embedding dimension")
        
        seq_len = in_query_or_key.shape[-2]
        if token_positions is None:
            token_positions = torch.arange(seq_len, device=in_query_or_key.device)
        else:
            token_positions = token_positions.to(device=in_query_or_key.device)

        # Ensure token_positions can broadcast over leading dims (e.g., batch, heads)
        while token_positions.dim() < in_query_or_key.dim() - 1:
            token_positions = token_positions.unsqueeze(-2)

        max_pos = int(token_positions.max().item()) if token_positions.numel() > 0 else -1
        use_cache = (
            hasattr(self, "cos")
            and hasattr(self, "sin")
            and max_pos < self.cos.shape[0]
        )

        if use_cache:
            cos = self.cos[token_positions]
            sin = self.sin[token_positions]
        else:
            inv_freq = self.inv_freq
            positions = token_positions
            freqs = torch.einsum("...s,d->...sd", positions, inv_freq)
            cos = freqs.cos()
            sin = freqs.sin()

        x_even = in_query_or_key[..., ::2]
        x_odd = in_query_or_key[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).reshape_as(in_query_or_key)
        
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q = Linear(d_model, d_model, q_proj_weight)
        self.k = Linear(d_model, d_model, k_proj_weight)
        self.v = Linear(d_model, d_model, v_proj_weight)
        self.o = Linear(d_model, d_model, o_proj_weight)

    def forward(self, in_features: Float[Tensor, " ... sequence_length d_model"]):
        # Project to Q, K, V: (..., seq_len, d_model)
        Q = self.q(in_features)
        K = self.k(in_features)
        V = self.v(in_features)

        # Split heads: (..., num_heads, seq_len, head_dim)
        Q = Q.reshape(*Q.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        K = K.reshape(*K.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        V = V.reshape(*V.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)

        seq_len = in_features.shape[-2]
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device))
        attn = scaled_dot_product_attention(Q, K, V, mask=mask)

        # Merge heads back: (..., seq_len, d_model)
        attn = attn.transpose(-3, -2)
        attn = attn.reshape(*attn.shape[:-2], self.d_model)

        # Output projection
        out = self.o(attn)
        return out

class MultiHeadSelfAttentionWithRope(nn.Module):
    def __init__(self, d_model, num_heads, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, max_seq_len, theta):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q = Linear(d_model, d_model, q_proj_weight)
        self.k = Linear(d_model, d_model, k_proj_weight)
        self.v = Linear(d_model, d_model, v_proj_weight)
        self.o = Linear(d_model, d_model, o_proj_weight)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_position_embeddings=max_seq_len, base=theta)

    def forward(self, in_features: Float[Tensor, " ... sequence_length d_model"], token_positions: Float[Tensor, " ... sequence_length 1"] = None):
        # Project to Q, K, V: (..., seq_len, d_model)
        Q = self.q(in_features)
        K = self.k(in_features)
        V = self.v(in_features)

        # Split heads: (..., num_heads, seq_len, head_dim)
        Q = Q.reshape(*Q.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        K = K.reshape(*K.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)
        V = V.reshape(*V.shape[:-1], self.num_heads, self.head_dim).transpose(-3, -2)

        Q = self.rope(Q, token_positions)
        K = self.rope(K, token_positions)
        seq_len = in_features.shape[-2]
        mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=in_features.device))
        attn = scaled_dot_product_attention(Q, K, V, mask=mask)

        # Merge heads back: (..., seq_len, d_model)
        attn = attn.transpose(-3, -2)
        attn = attn.reshape(*attn.shape[:-2], self.d_model)

        # Output projection
        out = self.o(attn)
        return out


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, w1_weight, w2_weight, w3_weight, ln1_weight, ln2_weight):
        super().__init__()
        self.attn = MultiHeadSelfAttentionWithRope(d_model, num_heads, q_proj_weight, k_proj_weight, v_proj_weight, o_proj_weight, max_seq_len, theta)
        self.ffn = SwiGLU(d_model, d_ff, w1_weight, w2_weight, w3_weight)
        self.ln1 = RMSNorm(d_model, eps=1e-5, weights=ln1_weight)
        self.ln2 = RMSNorm(d_model, eps=1e-5, weights=ln2_weight)

    def forward(self, in_features: Float[Tensor, " ... sequence_length d_model"], token_positions: Float[Tensor, " ... sequence_length 1"] = None):
        attn_residual = in_features + self.attn(self.ln1(in_features), token_positions)
        return attn_residual + self.ffn(self.ln2(attn_residual))
