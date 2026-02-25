from __future__ import annotations

import os
from collections.abc import Iterable
from typing import IO, Any, BinaryIO

import numpy.typing as npt
import torch
from jaxtyping import Bool, Float, Int
from torch import Tensor


def run_linear(
    d_in: int,
    d_out: int,
    weights: Float[Tensor, " d_out d_in"],
    in_features: Float[Tensor, " ... d_in"],
) -> Float[Tensor, " ... d_out"]:
    """
    给定 Linear 层的权重，计算批量输入的线性变换结果。

    参数:
        in_dim (int): 输入维度大小
        out_dim (int): 输出维度大小
        weights (Float[Tensor, "d_out d_in"]): 要使用的线性权重
        in_features (Float[Tensor, "... d_in"]): 需要应用该线性变换的输入张量

    返回:
        Float[Tensor, "... d_out"]: 你的线性模块输出的变换结果。
    """
    from cs336_basics.layers import Linear
    linear = Linear(d_in, d_out, weights)
    return linear.forward(in_features)


def run_embedding(
    vocab_size: int,
    d_model: int,
    weights: Float[Tensor, " vocab_size d_model"],
    token_ids: Int[Tensor, " ..."],
) -> Float[Tensor, " ... d_model"]:
    """
    给定 Embedding 层的权重，获取一批 token id 对应的嵌入向量。

    参数:
        vocab_size (int): 词表中嵌入的数量
        d_model (int): 嵌入维度大小
        weights (Float[Tensor, "vocab_size d_model"]): 用来索引的嵌入矩阵
        token_ids (Int[Tensor, "..."]): 需要从 Embedding 层获取的 token id 集合

    返回:
        Float[Tensor, "... d_model"]: 你的 Embedding 层返回的嵌入批次。
    """

    from cs336_basics.layers import Embedding

    embedding_layer = Embedding(
        num_embeddings=vocab_size,
        embedding_dim=d_model,
        weights=weights
    )
    return embedding_layer.forward(token_ids)


def run_swiglu(
    d_model: int,
    d_ff: int,
    w1_weight: Float[Tensor, " d_ff d_model"],
    w2_weight: Float[Tensor, " d_model d_ff"],
    w3_weight: Float[Tensor, " d_ff d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """给定 SwiGLU 网络的权重，返回你用这些权重实现的输出结果。

    参数:
        d_model (int): 前馈层输入与输出的维度大小。
        d_ff (int): SwiGLU 内部上投影的维度大小。
        w1_weight (Float[Tensor, "d_ff d_model"]): W1 的权重
        w2_weight (Float[Tensor, "d_model d_ff"]): W2 的权重
        w3_weight (Float[Tensor, "d_ff d_model"]): W3 的权重
        in_features (Float[Tensor, "... d_model"]): 前馈层的输入嵌入。

    返回:
        Float[Tensor, "... d_model"]: 与输入嵌入形状相同的输出嵌入。
    """
    # 示例:
    # 如果你的 state dict 的 key 一致，可以直接用 `load_state_dict()`
    # swiglu.load_state_dict(weights)
    # 你也可以手动赋值权重
    # swiglu.w1.weight.data = w1_weight
    # swiglu.w2.weight.data = w2_weight
    # swiglu.w3.weight.data = w3_weight
    from cs336_basics.layers import SwiGLU
    swiglu = SwiGLU(d_model, d_ff, w1_weight, w2_weight, w3_weight)
    return swiglu.forward(in_features)


def run_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys d_k"],
    V: Float[Tensor, " ... values d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """
    给定 key (K)、query (Q) 和 value (V) 张量，返回你实现的缩放点积注意力输出。

    参数:
        Q (Float[Tensor, " ... queries d_k"]): Query 张量
        K (Float[Tensor, " ... keys d_k"]): Key 张量
        V (Float[Tensor, " ... values d_v"]): Value 张量
        mask (Bool[Tensor, " ... queries keys"] | None): 掩码张量
    返回:
        Float[Tensor, " ... queries d_v"]: SDPA 的输出
    """
    from cs336_basics.layers import scaled_dot_product_attention
    return scaled_dot_product_attention(Q, K, V, mask)
    


def run_multihead_self_attention(
    d_model: int,
    num_heads: int,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    给定朴素的非批处理多头注意力实现中的 Q/K/V 投影权重，返回你优化的
    批量化实现的输出。该实现应在一次矩阵乘法中完成所有注意力头的 Q/K/V 投影。
    该函数不应使用 RoPE。
    参考 Vaswani et al., 2017 的第 3.2.2 节。

    参数:
        d_model (int): 前馈层输入与输出的维度大小。
        num_heads (int): 多头注意力的 head 数量。
        max_seq_len (int): 如果你的实现会预缓存，需要的最大序列长度。
        q_proj_weight (Float[Tensor, "d_k d_in"]): Q 投影的权重
        k_proj_weight (Float[Tensor, "d_k d_in"]): K 投影的权重
        v_proj_weight (Float[Tensor, "d_k d_in"]): V 投影的权重
        o_proj_weight (Float[Tensor, "d_model d_v"]): 输出投影的权重
        in_features (Float[Tensor, "... sequence_length d_in"]): 需要运行实现的输入张量。

    返回:
        Float[Tensor, " ... sequence_length d_out"]: 使用给定 QKV 投影权重和输入特征运行你的
        优化批量化多头注意力实现后的输出张量。
    """
    from cs336_basics.layers import MultiHeadSelfAttention

    mha = MultiHeadSelfAttention(
        d_model=d_model,
        num_heads=num_heads,
        q_proj_weight=q_proj_weight,
        k_proj_weight=k_proj_weight,
        v_proj_weight=v_proj_weight,
        o_proj_weight=o_proj_weight,
    )
    return mha.forward(in_features)


def run_multihead_self_attention_with_rope(
    d_model: int,
    num_heads: int,
    max_seq_len: int,
    theta: float,
    q_proj_weight: Float[Tensor, " d_k d_in"],
    k_proj_weight: Float[Tensor, " d_k d_in"],
    v_proj_weight: Float[Tensor, " d_v d_in"],
    o_proj_weight: Float[Tensor, " d_model d_v"],
    in_features: Float[Tensor, " ... sequence_length d_in"],
    token_positions: Int[Tensor, " ... sequence_length"] | None = None,
) -> Float[Tensor, " ... sequence_length d_out"]:
    """
    给定朴素的非批处理多头注意力实现中的 Q/K/V 投影权重，返回你优化的
    批量化实现的输出。该实现应在一次矩阵乘法中完成所有注意力头的 Q/K/V 投影。
    该版本的多头注意力需要包含 RoPE。
    此时 RoPE 的嵌入维度必须是每个 head 的维度 (d_model // num_heads)。
    参考 Vaswani et al., 2017 的第 3.2.2 节。

    参数:
        d_model (int): 前馈层输入与输出的维度大小。
        num_heads (int): 多头注意力的 head 数量。
        max_seq_len (int): 如果你的实现会预缓存，需要的最大序列长度。
        theta (float): RoPE 参数。
        q_proj_weight (Float[Tensor, "d_k d_in"]): Q 投影的权重
        k_proj_weight (Float[Tensor, "d_k d_in"]): K 投影的权重
        v_proj_weight (Float[Tensor, "d_k d_in"]): V 投影的权重
        o_proj_weight (Float[Tensor, "d_model d_v"]): 输出投影的权重
        in_features (Float[Tensor, "... sequence_length d_in"]): 需要运行实现的输入张量。
        token_positions (Int[Tensor, " ... sequence_length"] | None): 可选的 token 位置张量

    返回:
        Float[Tensor, " ... sequence_length d_out"]: 使用给定 QKV 投影权重和输入特征运行你的
        优化批量化多头注意力实现后的输出张量。
    """
    from cs336_basics.layers import MultiHeadSelfAttentionWithRope
    mhar = MultiHeadSelfAttentionWithRope(
        d_model=d_model,
        num_heads=num_heads,
        max_seq_len=max_seq_len,
        theta=theta,
        q_proj_weight=q_proj_weight,
        k_proj_weight=k_proj_weight,
        v_proj_weight=v_proj_weight,
        o_proj_weight=o_proj_weight,
    )
    return mhar.forward(in_features)

def run_rope(
    d_k: int,
    theta: float,
    max_seq_len: int,
    in_query_or_key: Float[Tensor, " ... sequence_length d_k"],
    token_positions: Int[Tensor, " ... sequence_length"],
) -> Float[Tensor, " ... sequence_length d_k"]:
    """
    对给定的输入张量应用 RoPE。

    参数:
        d_k (int): query 或 key 张量的嵌入维度大小。
        theta (float): RoPE 参数。
        max_seq_len (int): 如果你的实现会预缓存，需要的最大序列长度。
        in_query_or_key (Float[Tensor, "... sequence_length d_k"]): 要应用 RoPE 的输入张量。
        token_positions (Int[Tensor, "... sequence_length"]): 形状为 (batch_size, sequence_length) 的 token 位置张量
    返回:
        Float[Tensor, " ... sequence_length d_k"]: 应用 RoPE 后的输入张量。
    """
    from cs336_basics.layers import RotaryPositionalEmbedding
    rope = RotaryPositionalEmbedding(d_k, max_seq_len, theta)
    return rope(in_query_or_key, token_positions)


def run_transformer_block(
    d_model: int,
    num_heads: int,
    d_ff: int,
    max_seq_len: int,
    theta: float,
    weights: dict[str, Tensor],
    in_features: Float[Tensor, " batch sequence_length d_model"],
) -> Float[Tensor, " batch sequence_length d_model"]:
    """
    给定预归一化 Transformer block 的权重和输入特征，
    返回在输入特征上运行 Transformer block 的输出。

    该函数应使用 RoPE。
    取决于你的实现，你可能只需要把相关参数传给 TransformerBlock 构造器，
    或者需要初始化自己的 RoPE 类并传入。

    参数:
        d_model (int): Transformer block 输入的维度大小。
        num_heads (int): 多头注意力的 head 数量。`d_model` 必须能被 `num_heads` 整除。
        d_ff (int): 前馈层内部维度大小。
        max_seq_len (int): 如果你的实现会预缓存，需要的最大序列长度。
        theta (float): RoPE 参数。
        weights (dict[str, Tensor]):
            我们参考实现的 state dict。
            该字典的 key 包括:
            - `attn.q_proj.weight`
                所有 `num_heads` 注意力头的 query 投影权重。
                形状为 (d_model, d_model)。
                行按形状 (num_heads, d_k) 的矩阵顺序排列，
                因此 `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`。
            - `attn.k_proj.weight`
                所有 `num_heads` 注意力头的 key 投影权重。
                形状为 (d_model, d_model)。
                行按形状 (num_heads, d_k) 的矩阵顺序排列，
                因此 `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`。
            - `attn.v_proj.weight`
                所有 `num_heads` 注意力头的 value 投影权重。
                形状为 (d_model, d_model)。
                行按形状 (num_heads, d_v) 的矩阵顺序排列，
                因此 `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`。
            - `attn.output_proj.weight`
                多头自注意力的输出投影权重。
                形状为 (d_model, d_model)。
            - `ln1.weight`
                Transformer block 中第一个 RMSNorm 的仿射变换权重。
                形状为 (d_model,)。
            - `ffn.w1.weight`
                FFN 中第一个线性变换的权重。
                形状为 (d_model, d_ff)。
            - `ffn.w2.weight`
                FFN 中第二个线性变换的权重。
                形状为 (d_ff, d_model)。
            - `ffn.w3.weight`
                FFN 中第三个线性变换的权重。
                形状为 (d_model, d_ff)。
            - `ln2.weight`
                Transformer block 中第二个 RMSNorm 的仿射变换权重。
                形状为 (d_model,)。
        in_features (Float[Tensor, "batch sequence_length d_model"]):
            需要运行你的实现的输入张量。

    返回:
        Float[Tensor, "batch sequence_length d_model"]: 使用 RoPE 在输入特征上运行
        Transformer block 的输出张量。
    """
    from cs336_basics.layers import TransformerBlock
    # ========== 第 1 个子层：pre-norm 自注意力残差 ==========
    # 输入: in_features, shape = (B, T, d_model)
    # 输出: attn_residual, shape = (B, T, d_model)
    transformer_block = TransformerBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        theta=theta,
        q_proj_weight=weights["attn.q_proj.weight"],
        k_proj_weight=weights["attn.k_proj.weight"],
        v_proj_weight=weights["attn.v_proj.weight"],
        o_proj_weight=weights["attn.output_proj.weight"],
        w1_weight=weights["ffn.w1.weight"],
        w2_weight=weights["ffn.w2.weight"],
        w3_weight=weights["ffn.w3.weight"],
        ln1_weight=weights["ln1.weight"],
        ln2_weight=weights["ln2.weight"],
    )
    return transformer_block.forward(in_features)


def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
    """给定 Transformer 语言模型的权重和输入索引，
    返回在输入索引上执行前向传播的输出。

    该函数应使用 RoPE。

    参数:
        vocab_size (int): 需要预测的输出词表中唯一项的数量。
        context_length (int): 一次最多处理的 token 数量。
        d_model (int): 模型嵌入与子层输出的维度大小。
        num_layers (int): 使用的 Transformer 层数。
        num_heads (int): 多头注意力的 head 数量。`d_model` 必须能被 `num_heads` 整除。
        d_ff (int): 前馈层内部维度大小（第 3.3 节）。
        rope_theta (float): RoPE 的 $Theta$ 参数。
        weights (dict[str, Tensor]):
            我们参考实现的 state dict。{num_layers} 是 `0` 到 `num_layers - 1`
            之间的整数（层索引）。
            该字典的 key 包括:
            - `token_embeddings.weight`
                Token 嵌入矩阵。形状为 (vocab_size, d_model)。
            - `layers.{num_layers}.attn.q_proj.weight`
                所有 `num_heads` 注意力头的 query 投影权重。
                形状为 (num_heads * (d_model / num_heads), d_model)。
                行按形状 (num_heads, d_k) 的矩阵顺序排列，
                因此 `attn.q_proj.weight == torch.cat([q_heads.0.weight, ..., q_heads.N.weight], dim=0)`。
            - `layers.{num_layers}.attn.k_proj.weight`
                所有 `num_heads` 注意力头的 key 投影权重。
                形状为 (num_heads * (d_model / num_heads), d_model)。
                行按形状 (num_heads, d_k) 的矩阵顺序排列，
                因此 `attn.k_proj.weight == torch.cat([k_heads.0.weight, ..., k_heads.N.weight], dim=0)`。
            - `layers.{num_layers}.attn.v_proj.weight`
                所有 `num_heads` 注意力头的 value 投影权重。
                形状为 (num_heads * (d_model / num_heads), d_model)。
                行按形状 (num_heads, d_v) 的矩阵顺序排列，
                因此 `attn.v_proj.weight == torch.cat([v_heads.0.weight, ..., v_heads.N.weight], dim=0)`。
            - `layers.{num_layers}.attn.output_proj.weight`
                多头自注意力输出投影权重。
                形状为 ((d_model / num_heads) * num_heads, d_model)。
            - `layers.{num_layers}.ln1.weight`
                Transformer block 中第一个 RMSNorm 的仿射变换权重。
                形状为 (d_model,)。
            - `layers.{num_layers}.ffn.w1.weight`
                FFN 中第一个线性变换的权重。
                形状为 (d_model, d_ff)。
            - `layers.{num_layers}.ffn.w2.weight`
                FFN 中第二个线性变换的权重。
                形状为 (d_ff, d_model)。
            - `layers.{num_layers}.ffn.w3.weight`
                FFN 中第三个线性变换的权重。
                形状为 (d_model, d_ff)。
            - `layers.{num_layers}.ln2.weight`
                Transformer block 中第二个 RMSNorm 的仿射变换权重。
                形状为 (d_model,)。
            - `ln_final.weight`
                应用于最终 Transformer block 输出的 RMSNorm 仿射变换权重。
                形状为 (d_model,)。
            - `lm_head.weight`
                语言模型输出嵌入的权重。
                形状为 (vocab_size, d_model)。
        in_indices (Int[Tensor, "batch_size sequence_length"]): 作为输入的索引张量。
            形状为 (batch_size, sequence_length)，其中 `sequence_length` 至多为 `context_length`。

    返回:
        Float[Tensor, "batch_size sequence_length vocab_size"]: 每个 token 预测的未归一化
        下一个词分布。
    """
    # ========= 输入检查 =========
    # in_indices: (B, T)，其中 T 不能超过 context_length
    if in_indices.shape[-1] > context_length:
        raise ValueError("in_indices 的 sequence_length 不能超过 context_length")

    # ========= 1) token embedding =========
    # hidden: (B, T, d_model)
    hidden = run_embedding(
        vocab_size=vocab_size,
        d_model=d_model,
        weights=weights["token_embeddings.weight"],
        token_ids=in_indices,
    )

    # ========= 2) 逐层 Transformer block =========
    # 每层所需键:
    # - layers.{i}.attn.{q,k,v,output}_proj.weight
    # - layers.{i}.ln1.weight
    # - layers.{i}.ffn.w{1,2,3}.weight
    # - layers.{i}.ln2.weight
    for layer_idx in range(num_layers):
        prefix = f"layers.{layer_idx}."
        block_weights = {
            "attn.q_proj.weight": weights[f"{prefix}attn.q_proj.weight"],
            "attn.k_proj.weight": weights[f"{prefix}attn.k_proj.weight"],
            "attn.v_proj.weight": weights[f"{prefix}attn.v_proj.weight"],
            "attn.output_proj.weight": weights[f"{prefix}attn.output_proj.weight"],
            "ln1.weight": weights[f"{prefix}ln1.weight"],
            "ffn.w1.weight": weights[f"{prefix}ffn.w1.weight"],
            "ffn.w2.weight": weights[f"{prefix}ffn.w2.weight"],
            "ffn.w3.weight": weights[f"{prefix}ffn.w3.weight"],
            "ln2.weight": weights[f"{prefix}ln2.weight"],
        }
        hidden = run_transformer_block(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            max_seq_len=context_length,
            theta=rope_theta,
            weights=block_weights,
            in_features=hidden,
        )

    # ========= 3) final RMSNorm + lm_head =========
    hidden = run_rmsnorm(
        d_model=d_model,
        eps=1e-5,
        weights=weights["ln_final.weight"],
        in_features=hidden,
    )
    logits = run_linear(
        d_in=d_model,
        d_out=vocab_size,
        weights=weights["lm_head.weight"],
        in_features=hidden,
    )
    return logits


def run_rmsnorm(
    d_model: int,
    eps: float,
    weights: Float[Tensor, " d_model"],
    in_features: Float[Tensor, " ... d_model"],
) -> Float[Tensor, " ... d_model"]:
    """给定 RMSNorm 的仿射变换权重，
    返回在输入特征上运行 RMSNorm 的输出。

    参数:
        d_model (int): RMSNorm 输入的维度大小。
        eps: (float): 为数值稳定性加到分母里的值。
        weights (Float[Tensor, "d_model"]): RMSNorm 权重。
        in_features (Float[Tensor, "... d_model"]): RMSNorm 的输入特征，前置维度可以任意。

    返回:
        Float[Tensor,"... d_model"]: 与 `in_features` 形状相同的张量，
        为对 `in_features` 运行 RMSNorm 后的结果。
    """
    from cs336_basics.layers import RMSNorm
    return RMSNorm(d_model, eps, weights).forward(in_features)


def run_silu(in_features: Float[Tensor, " ..."]) -> Float[Tensor, " ..."]:
    """给定输入张量，返回对每个元素应用 SiLU 的输出。

    参数:
        in_features(Float[Tensor, "..."]): 需要应用 SiLU 的输入特征，形状任意。

    返回:
        Float[Tensor,"..."]: 与 `in_features` 形状相同的张量，为对每个元素应用 SiLU 后的结果。
    """
    from cs336_basics.layers import silu
    return silu(in_features)


def run_get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    给定一个数据集（一维整数 numpy 数组）以及期望的 batch 大小和上下文长度，
    从数据集中采样语言建模的输入序列及其对应标签。

    参数:
        dataset (np.array): 数据集中的一维整数 token ID 数组。
        batch_size (int): 期望采样的 batch 大小。
        context_length (int): 每个采样样本的上下文长度。
        device (str): PyTorch 设备字符串（例如 'cpu' 或 'cuda:0'），用于放置采样得到的输入序列和标签。

    返回:
        形状为 (batch_size, context_length) 的 torch.LongTensor 元组。
        元组的第一个元素是采样得到的输入序列，第二个元素是对应的语言建模标签。
    """
    from cs336_basics.data import get_batch

    return get_batch(
        dataset=dataset,
        batch_size=batch_size,
        context_length=context_length,
        device=device,
    )


def run_softmax(in_features: Float[Tensor, " ..."], dim: int) -> Float[Tensor, " ..."]:
    """
    给定输入张量，返回在指定 `dim` 维度上做 softmax 的输出。

    参数:
        in_features (Float[Tensor, "..."]): 需要 softmax 的输入特征，形状任意。
        dim (int): 对 `in_features` 进行 softmax 的维度。

    返回:
        Float[Tensor, "..."]: 与 `in_features` 形状相同的张量，为在指定 `dim` 上归一化后的 softmax 输出。
    """
    from cs336_basics.layers import softmax
    return softmax(in_features, dim)


def run_cross_entropy(
    inputs: Float[Tensor, " batch_size vocab_size"], targets: Int[Tensor, " batch_size"]
) -> Float[Tensor, ""]:
    """给定输入和目标张量，计算样本之间的平均交叉熵损失。

    参数:
        inputs (Float[Tensor, "batch_size vocab_size"]): inputs[i][j] 是第 i 个样本对第 j 类的
            未归一化 logit。
        targets (Int[Tensor, "batch_size"]): 形状为 (batch_size,) 的正确类别索引张量。
            每个值必须在 0 到 `num_classes - 1` 之间。

    返回:
        Float[Tensor, ""]: 跨样本的平均交叉熵损失。
    """
    from cs336_basics.layers import cross_entropy
    return cross_entropy(inputs, targets)


def run_gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float) -> None:
    """给定一组参数，将它们的组合梯度裁剪到不超过 max_l2_norm 的 l2 范数。

    参数:
        parameters (Iterable[torch.nn.Parameter]): 可训练参数的集合。
        max_l2_norm (float): 最大 l2 范数的正值。

    参数的梯度（parameter.grad）应在原地修改。
    """
    from cs336_basics.optimizers import gradient_clipping

    gradient_clipping(parameters, max_l2_norm)


def get_adamw_cls() -> Any:
    """
    返回一个实现 AdamW 的 torch.optim.Optimizer。
    """
    from cs336_basics.optimizers import AdamW
    return AdamW


def run_get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    """
    给定带线性 warmup 的余弦学习率衰减参数以及迭代次数，返回该迭代下的学习率。

    参数:
        it (int): 需要获取学习率的迭代次数。
        max_learning_rate (float): alpha_max，余弦学习率调度（含 warmup）的最大学习率。
        min_learning_rate (float): alpha_min，余弦学习率调度（含 warmup）的最小/最终学习率。
        warmup_iters (int): T_w，线性 warmup 的迭代次数。
        cosine_cycle_iters (int): T_c，余弦退火的迭代次数。

    返回:
        在指定调度下该迭代的学习率。
    """
    from cs336_basics.optimizers import get_lr_cosine_schedule

    return get_lr_cosine_schedule(
        it=it,
        max_learning_rate=max_learning_rate,
        min_learning_rate=min_learning_rate,
        warmup_iters=warmup_iters,
        cosine_cycle_iters=cosine_cycle_iters,
    )


def run_save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    """
    给定模型、优化器和迭代次数，将它们序列化到磁盘。

    参数:
        model (torch.nn.Module): 需要序列化状态的模型。
        optimizer (torch.optim.Optimizer): 需要序列化状态的优化器。
        iteration (int): 需要序列化的迭代次数，表示已完成的训练迭代数量。
        out (str | os.PathLike | BinaryIO | IO[bytes]): 序列化模型、优化器和迭代次数的路径或类文件对象。
    """
    from cs336_basics.checkpointing import save_checkpoint

    save_checkpoint(
        model=model,
        optimizer=optimizer,
        iteration=iteration,
        out=out,
    )


def run_load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    """
    给定序列化的检查点（路径或类文件对象），将其状态恢复到给定的模型和优化器。
    返回先前在检查点中序列化的迭代次数。

    参数:
        src (str | os.PathLike | BinaryIO | IO[bytes]): 序列化检查点的路径或类文件对象。
        model (torch.nn.Module): 需要恢复状态的模型。
        optimizer (torch.optim.Optimizer): 需要恢复状态的优化器。
    返回:
        int: 之前序列化的迭代次数。
    """
    from cs336_basics.checkpointing import load_checkpoint

    return load_checkpoint(
        src=src,
        model=model,
        optimizer=optimizer,
    )


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> Any:
    """给定词表、merge 列表和特殊 token 列表，
    返回一个使用这些 vocab、merges 和 special tokens 的 BPE 分词器。

    参数:
        vocab (dict[int, bytes]): 分词器词表，从 int（词表中的 token ID）映射到 bytes（token 字节）。
        merges (list[tuple[bytes, bytes]]): BPE merges。列表中的每个元素是 bytes 的二元组 (<token1>, <token2>)，
            表示 <token1> 与 <token2> 被合并。
            merges 按创建顺序排列。
        special_tokens (list[str] | None): 分词器的特殊 token 字符串列表。这些字符串不会被拆分为多个 token，
            且会始终作为单个 token 保留。

    返回:
        使用提供的 vocab、merges 和 special tokens 的 BPE 分词器。
    """
    from cs336_basics.get_tokenizer import Tokenizer
    return Tokenizer(vocab, merges, special_tokens)


def run_train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
    **kwargs,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """给定输入语料的路径，训练一个 BPE 分词器并输出其词表和 merges。

    参数:
        input_path (str | os.PathLike): BPE 分词器训练数据的路径。
        vocab_size (int): 分词器词表的总大小（包含特殊 token）。
        special_tokens (list[str]): 需要加入词表的特殊 token 字符串列表。
            这些字符串不会被拆分为多个 token，并始终作为单个 token 保留。
            如果这些特殊 token 出现在 `input_path` 中，它们会被当作普通字符串处理。

    返回:
        tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
            vocab:
                训练得到的分词器词表，从 int（词表中的 token ID）映射到 bytes（token 字节）
            merges:
                BPE merges。列表中的每个元素是 bytes 的二元组 (<token1>, <token2>)，
                表示 <token1> 与 <token2> 被合并。
                merges 按创建顺序排列。
    """
    from cs336_basics.run_pbe import train_bpe

    return train_bpe(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        **kwargs,
    )
