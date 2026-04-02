# -*- coding: utf-8 -*-
"""
模块说明：拆解版（多头）Multi-Head Attention 的 PyTorch 实现与形状流转演示。

本文件把多头注意力拆成可观察的 4 个关键步骤，并打印每一步的张量形状：
1. 由输入 x 通过线性层得到 Q/K/V（仍是 [B, T, d_model]）
2. 将最后一维拆成多个头：d_model -> num_heads * head_dim
   然后 reshape/transpose 得到 [B, H, T, head_dim]
3. 对每个头做缩放点积注意力，得到每个头的 attention 权重 [B, H, T, T]
4. 把多头输出拼接回 [B, T, d_model]，再经输出线性层映射回 d_model

说明：
- 与 03a 不同，03b 使用 PyTorch 的向量化实现，主要让学员理解“多头拆分与拼接”的维度操作。
- 本文件不会依赖 03a/其他脚本（可独立运行）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    缩放点积注意力（适用于多头张量）。

    参数张量约定：
    - q: [B, H, T, head_dim]
    - k: [B, H, T, head_dim]
    - v: [B, H, T, head_dim]
    - attn_mask:
        可选，常见可广播到 scores 的形状 [B, H, T, T]
        约定 mask==0 表示禁止 attend（会在 softmax 前变为 -inf）

    返回：
    - out: [B, H, T, head_dim]
    - attn_weights: [B, H, T, T]
    """
    # d_k 即 head_dim：每个头内部的维度
    d_k = q.size(-1)
    # scores 形状：[B, H, T, T]
    # 计算方式：q 与 k 的转置做矩阵乘，最后得到对每个 query 位置的 key 打分
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

    # 若存在 mask：将禁止位置置为 -inf，softmax 后该位置概率趋近于 0
    if attn_mask is not None:
        scores = scores.masked_fill(attn_mask == 0, float("-inf"))

    # softmax 在最后一维（key 维）上归一化
    attn_weights = F.softmax(scores, dim=-1)
    # 用注意力权重对 V 加权求和
    out = torch.matmul(attn_weights, v)
    return out, attn_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力模块（教学版）。

    核心变量：
    - d_model: 输入/输出特征维度
    - num_heads: 注意力头数
    - head_dim = d_model / num_heads: 每个头的子空间维度

    forward 的张量流转：
    x [B, T, d_model]
        -> 线性投影得到 q/k/v [B, T, d_model]
        -> reshape/transposition 得到 [B, H, T, head_dim]
        -> 注意力计算得到每头输出 [B, H, T, head_dim]
        -> transpose + concat 得到 [B, T, d_model]
        -> 输出线性层得到最终 output [B, T, d_model]
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        """
        参数:
            d_model: 模型宽度
            num_heads: 头数
            dropout: 注意力权重 dropout（演示可设为 0）
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能整除 num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        # 线性投影：将 d_model -> d_model（随后再拆 head）
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        # 输出映射：把拼接后的 d_model 再映射回 d_model
        self.w_o = nn.Linear(d_model, d_model)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """
        参数:
            x: [B, T, d_model]
            attn_mask: 可选，广播到 [B, H, T, T] 的 mask（0 禁止 attend）

        返回:
            output: [B, T, d_model]
            attn_weights: [B, H, T, T]
            debug: 中间张量形状缓存，用于打印
        """
        # 读取维度
        b, t, _ = x.shape

        # 1）投影得到 Q/K/V（每个都是 [B, T, d_model]）
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        # 2）拆分头：
        # q: [B, T, d_model] -> [B, T, H, head_dim]
        # transpose(1,2) -> [B, H, T, head_dim]
        def split_heads(z: torch.Tensor) -> torch.Tensor:
            z = z.view(b, t, self.num_heads, self.head_dim)
            return z.transpose(1, 2).contiguous()

        q_h = split_heads(q)
        k_h = split_heads(k)
        v_h = split_heads(v)

        # 3）在每个头上计算注意力
        out_h, attn_weights = scaled_dot_product_attention(q_h, k_h, v_h, attn_mask=attn_mask)
        # 4）拼接多头：
        # out_h: [B, H, T, head_dim]
        # transpose(1,2) -> [B, T, H, head_dim]
        # view -> [B, T, d_model]
        out = out_h.transpose(1, 2).contiguous().view(b, t, self.d_model)
        # 5）输出线性层映射
        output = self.w_o(out)

        debug = {
            "x": x,
            "q": q,
            "k": k,
            "v": v,
            "q_h": q_h,
            "k_h": k_h,
            "v_h": v_h,
            "out_h": out_h,
            "out": out,
        }

        return output, attn_weights, debug


def main() -> None:
    """
    主入口：构造随机输入，跑多头注意力并打印关键 shape 与注意力权重示例。
    """
    torch.manual_seed(1)

    batch_size = 2
    seq_len = 4
    d_model = 16
    num_heads = 4

    x = torch.randn(batch_size, seq_len, d_model)
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0)
    output, attn_weights, debug = mha(x)

    print("=== 03b 多头注意力（PyTorch）===\n")
    print(f"x shape: {tuple(x.shape)}  # [B, T, d_model]")
    print(f"q/k/v shape: {tuple(debug['q'].shape)}  # [B, T, d_model]")
    print(f"拆分后 q_h shape: {tuple(debug['q_h'].shape)}  # [B, H, T, head_dim]")
    print(f"注意力权重 attn_weights shape: {tuple(attn_weights.shape)}  # [B, H, T, T]")
    print(f"拼接 out shape: {tuple(debug['out'].shape)}  # [B, T, d_model]")
    print(f"最终 output shape: {tuple(output.shape)}  # [B, T, d_model]")

    # 打印注意力权重数值示例：batch0、head0 的 query 位置 0 对所有 key 的分布
    b = 0
    h = 0
    i = 0
    print("\n注意力权重数值示例（batch0, head0, query i=0 对所有 key j）：")
    print(torch.round(attn_weights[b, h, i], decimals=4))

    # 打印 output 数值示例
    print("\n输出 output 数值示例（batch0, token0 的前 6 维）：")
    print(torch.round(output[b, 0, :6], decimals=4))


if __name__ == "__main__":
    main()

