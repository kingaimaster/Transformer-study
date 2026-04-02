# -*- coding: utf-8 -*-
"""
模块说明：掩码（Mask）拆解：Padding Mask + Causal Mask。

Transformer 的注意力中，掩码用于两类目的：
1. Padding Mask：忽略 padding token（这些位置没有真实语义）
2. Causal Mask：解码器自回归时禁止看到未来 token（只能看 <= 当前）

本文件包含：
- 构造 padding mask：根据 token_ids 中 pad_id 位置生成 0/1 掩码
- 构造 causal mask：生成下三角允许 attend 的掩码
- 用一个简化的 scaled dot-product attention 演示 mask 如何影响 attention 权重

运行后打印：
- 两种 mask 的 shape
- 应用 mask 后注意力权重中，被禁止位置是否趋近为 0
"""

# 本文件逻辑概览（便于快速抓住要点）：
# 1）根据 token_ids 生成 Padding Mask（padding 位置=0，不允许 attend）
# 2）根据 tgt_len 生成 Causal Mask（下三角=1，上三角=0）
# 3）把 mask 用于 attention scores 的 masked_fill，并观察被禁止位置的 attention 权重是否变为 0

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def make_padding_mask(token_ids: torch.Tensor, pad_id: int) -> torch.Tensor:
    """
    构造 Padding Mask。

    输入：
        token_ids: [batch, src_len] 的整数 token id
    输出：
        padding_mask: [batch, 1, 1, src_len]

    mask 的语义约定（与 attention 逻辑对齐）：
        mask==1 表示允许 attend
        mask==0 表示禁止 attend（padding 位置）

    这样做的好处：
        [batch, 1, 1, src_len] 可以广播到 [batch, heads, tgt_len, src_len]
        方便用于 scores.masked_fill(mask==0, -inf)
    """
    # token_ids == pad_id 得到布尔矩阵，True 表示是 padding
    is_pad = token_ids == pad_id  # [B, S]
    # 允许 attend 的位置是非 padding：~is_pad
    allow = ~is_pad  # [B, S]
    # 转成 float 或 int（本文件用 float 方便广播与 mask == 0 判断）
    padding_mask = allow.unsqueeze(1).unsqueeze(2).to(torch.int32)  # [B, 1, 1, S]
    return padding_mask


def make_causal_mask(tgt_len: int, device: torch.device | None = None) -> torch.Tensor:
    """
    构造 Causal Mask（Look-ahead / 下三角掩码）。

    输出：
        causal_mask: [tgt_len, tgt_len]
    约定：
        causal_mask[i, j] == 1 表示在位置 i 允许 attend 到 j
        causal_mask[i, j] == 0 表示禁止 attend
    """
    # torch.tril 产生下三角矩阵：i>=j 的位置为 1，其余为 0
    causal_mask = torch.tril(torch.ones(tgt_len, tgt_len, device=device, dtype=torch.int32))
    return causal_mask


def scaled_dot_product_attention_with_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    一个最小可用的 scaled dot-product attention（返回 output 与 attn_weights）。

    为了演示 mask 影响，这里直接对 scores 做 masked_fill。

    参数：
        q: [B, H, T, D]
        k: [B, H, S, D]
        v: [B, H, S, D]
        attn_mask:
            - padding mask 时通常是 [B, 1, 1, S]
            - causal mask 时通常是 [T, T] 或广播后 [B, H, T, T]
    """
    d_k = q.size(-1)
    # scores: [B, H, T, S]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if attn_mask is not None:
        # 约定 mask==0 表示禁止 attend
        scores = scores.masked_fill(attn_mask == 0, float("-inf"))
    # 注意力权重
    attn_weights = F.softmax(scores, dim=-1)  # [B, H, T, S]
    # 加权输出
    out = torch.matmul(attn_weights, v)  # [B, H, T, D]
    return out, attn_weights


def main() -> None:
    """
    主入口：构造 padding mask 与 causal mask，并演示其对 attention 权重的影响。
    """
    torch.manual_seed(7)

    # 假设一个批次 batch_size=2，src_len=6，pad_id=0
    pad_id = 0
    token_ids = torch.tensor(
        [
            [5, 6, 7, 0, 0, 0],  # 前 3 个是有效 token，后 3 个是 padding
            [1, 2, 3, 4, 0, 0],  # 前 4 个有效，后 2 个 padding
        ],
        dtype=torch.int64,
    )

    print("=== 06 Mask（Padding Mask + Causal Mask）拆解 ===\n")
    print(f"token_ids shape: {tuple(token_ids.shape)}  # [B, src_len]")
    print(f"token_ids:\n{token_ids}\n")

    padding_mask = make_padding_mask(token_ids, pad_id=pad_id)
    print("Padding Mask：允许 attend=1，禁止 attend=0（padding 位置为 0）")
    print(f"padding_mask shape: {tuple(padding_mask.shape)}  # [B, 1, 1, src_len]")
    print(f"padding_mask（batch0，去掉多余维度后可读示意）：\n{padding_mask[0, 0, 0].tolist()}\n")

    # 构造 causal mask，用于 decoder 的自回归 self-attn
    # 这里为了与后续 q/k/v 的长度一致，tgt_len 取与 token_ids 的 src_len 相同
    tgt_len = token_ids.size(1)
    causal_mask = make_causal_mask(tgt_len, device=token_ids.device)
    print("Causal Mask：下三角允许 attend，上三角禁止 attend")
    print(f"causal_mask shape: {tuple(causal_mask.shape)}  # [tgt_len, tgt_len]")
    print(f"causal_mask（0/1 矩阵，便于直观看允许范围）：\n{causal_mask.tolist()}\n")

    # 为了演示 padding mask 的效果，我们构造一个简单 attention：
    # 设定 q/k/v 的形状与 multi-head 约定一致：q/k/v: [B, H, T, D] / [B, H, S, D]
    batch_size = token_ids.size(0)
    src_len = token_ids.size(1)
    d_model = 16
    num_heads = 4
    head_dim = d_model // num_heads

    # 为简化，令 T == S == src_len（即用同一长度做自注意力演示）
    T = src_len
    S = src_len

    q = torch.randn(batch_size, num_heads, T, head_dim)
    k = torch.randn(batch_size, num_heads, S, head_dim)
    v = torch.randn(batch_size, num_heads, S, head_dim)

    # 将 padding_mask 用于 scores：其 shape [B,1,1,S] 可广播到 [B,H,T,S]
    out, attn_weights = scaled_dot_product_attention_with_mask(q, k, v, attn_mask=padding_mask)
    print("应用 Padding Mask 后：被 padding 禁止的位置，其 attention 概率应接近 0")
    print(f"attn_weights shape: {tuple(attn_weights.shape)}  # [B, H, T, S]")
    # 查看 batch0、head0、query位置 i=0，对每个 key 的权重
    i = 0
    print(
        f"batch0/head0/query i={i} 的注意力权重（长度 src_len）：\n"
        f"{attn_weights[0, 0, i].detach().cpu().round(decimals=4).tolist()}\n"
    )

    # 为演示 causal mask，再额外做一次：需要 causal_mask 扩展到 [B,H,T,T]
    # causal_mask: [T,T]，可以通过 unsqueeze 扩展为 [1,1,T,T] 后广播
    causal_broadcast = causal_mask.to(token_ids.device).unsqueeze(0).unsqueeze(0)  # [1,1,T,T]
    _, attn_weights_causal = scaled_dot_product_attention_with_mask(q, k, v, attn_mask=causal_broadcast)
    print("应用 Causal Mask 后：query i 只能 attend 到 j<=i")
    j_allowed_example = list(range(i + 1))  # 允许的 key 索引
    j_blocked_example = list(range(i + 1, S))  # 被禁止的 key 索引
    # 打印被允许/禁止的权重片段
    allowed_weights = attn_weights_causal[0, 0, i, j_allowed_example].detach().cpu()
    blocked_weights = attn_weights_causal[0, 0, i, j_blocked_example].detach().cpu()
    print(f"batch0/head0/query i={i} 的 allowed key 权重：{allowed_weights.round(decimals=4).tolist()}")
    print(f"batch0/head0/query i={i} 的 blocked key 权重（应接近 0）：{blocked_weights.round(decimals=6).tolist()}")


if __name__ == "__main__":
    main()

