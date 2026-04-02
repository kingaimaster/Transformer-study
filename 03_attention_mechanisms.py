# -*- coding: utf-8 -*-
"""
模块说明：缩放点积自注意力（Scaled Dot-Product Self-Attention）与多头注意力（Multi-Head Attention）。

先实现单头注意力：Q、K、V 线性投影（或给定张量）、缩放点积、Softmax、对 V 加权。
再实现多头：将 d_model 拆为 num_heads 份 head_dim，每头独立注意力后拼接再线性投影。
"""

# 说明：该文件为拆分版（`03a_attention_single.py` + `03b_attention_multi.py`）的合并参考实现。
# 初学者建议先跑拆分版再对照本文件，以避免不同版本的张量布局/实现细节造成困惑。

# 本文件逻辑概览（便于理解）：
# 1）先用单头 Scaled Dot-Product Attention：Q/K/V -> scores(点积) -> mask(可选) -> softmax -> 加权求和
# 2）再用 Multi-Head Attention：拆分为多个头计算 -> 拼接 -> 线性映射回 d_model
# 3）运行后分别打印注意力权重矩阵与最终输出的 shape（便于对照每一步维度）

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
    dropout_p: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    单头缩放点积注意力（与论文一致）。

    计算步骤：
        1. scores = Q @ K^T / sqrt(d_k)
        2. 若提供 attn_mask，在 softmax 前将 mask 位置置为 -inf（或加极大负数）
        3. attn_weights = softmax(scores, dim=-1)
        4. output = attn_weights @ V
        5. 可选对 attn_weights 做 dropout（训练时常用）

    参数:
        q: 查询，形状 [batch, seq_q, d_k]
        k: 键，形状 [batch, seq_k, d_k]
        v: 值，形状 [batch, seq_k, d_v]，通常 d_v == d_k
        attn_mask: 可选，广播到 scores 的形状，为 0/False 的位置可被掩盖
        dropout_p: 注意力权重 dropout 概率

    返回:
        output: [batch, seq_q, d_v]
        attn_weights: [batch, seq_q, seq_k]
    """
    # 最后一维即每个头的特征维度 d_k
    d_k = q.size(-1)
    # 点积注意力分数：每个 query 位置与所有 key 位置的内积
    # matmul: 最后一维 d_k 与 k^T 的前一维对齐，得到 [..., seq_q, seq_k]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    # 除以 sqrt(d_k) 防止点积幅值过大导致 softmax 进入近似 one-hot 的饱和区（梯度变小）
    # 掩码：例如下三角用于解码器自回归（本函数演示可不传）；0 表示该位置不可 attend
    if attn_mask is not None:
        scores = scores.masked_fill(attn_mask == 0, float("-inf"))
    # 在最后一个维度（key 维）上做 softmax，得到每个 query 对所有 key 的分布（每行和为 1）
    attn_weights = F.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
    # 用权重对 value 向量加权求和
    output = torch.matmul(attn_weights, v)
    return output, attn_weights


class SingleHeadAttentionDemo(nn.Module):
    """
    单头注意力演示类：内部用三个 Linear 从同一输入生成 Q、K、V。
    """

    def __init__(self, d_model: int) -> None:
        """
        参数:
            d_model: 输入与输出特征维度（单头时 Q、K、V 均为 d_model）
        """
        super().__init__()
        self.d_model = d_model
        # 三个独立线性层，将输入映射为 Q、K、V（实际实现常合并为一个大矩阵再切分）
        self.w_q = nn.Linear(d_model, d_model, bias=True)
        self.w_k = nn.Linear(d_model, d_model, bias=True)
        self.w_v = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            x: [batch, seq_len, d_model]

        返回:
            output: [batch, seq_len, d_model]
            attn_weights: [batch, seq_len, seq_len]
        """
        # 线性投影得到 Q、K、V，形状均与 x 相同（单头）
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)
        out, w = scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0)
        return out, w


class MultiHeadAttention(nn.Module):
    """
    多头注意力：num_heads 个并行头，每头维度 d_k = d_model // num_heads。

    流程：
        1. Linear 得到大矩阵 Q、K、V，形状 [batch, seq, d_model]
        2. reshape 为 [batch, seq, num_heads, head_dim] 并转置为 [batch, num_heads, seq, head_dim]
        3. 每头独立 scaled_dot_product_attention
        4. 拼接多头输出，经 output Linear 映射回 d_model
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        """
        参数:
            d_model: 模型维度，必须能被 num_heads 整除
            num_heads: 注意力头数
            dropout: 注意力权重上的 dropout（训练时使用）
        """
        super().__init__()
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = math.sqrt(self.head_dim)

        # 合并的 Q、K、V 投影（也可拆成三个 Linear）
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            x: [batch, seq_len, d_model]
            attn_mask: 可选，传给单头注意力的掩码

        返回:
            output: [batch, seq_len, d_model]
            attn_weights: [batch, num_heads, seq_len, seq_len]
        """
        batch_size, seq_len, _ = x.shape
        # 线性投影
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        # 拆分为多头：[batch, seq, num_heads, head_dim] -> [batch, num_heads, seq, head_dim]
        def split_heads(t: torch.Tensor) -> torch.Tensor:
            t = t.view(batch_size, seq_len, self.num_heads, self.head_dim)
            return t.transpose(1, 2)

        # 拆分后每个 head 独立一份 [seq, head_dim]，不同头学习不同子空间关系
        q = split_heads(q)
        k = split_heads(k)
        v = split_heads(v)

        # 形状 [batch, num_heads, seq, head_dim]，matmul 在 batch 与 head 维上并行计算
        out, attn_weights = scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout.p if self.training else 0.0
        )
        # out: [batch, num_heads, seq_len, head_dim]
        # 拼接多头：先转置再 reshape
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.w_o(out)
        return output, attn_weights


def main() -> None:
    """演示单头与多头注意力的形状与注意力权重矩阵形状。"""
    torch.manual_seed(123)

    batch_size = 2
    seq_len = 5
    d_model = 32

    x = torch.randn(batch_size, seq_len, d_model)

    print("=== 单头 Scaled Dot-Product Self-Attention ===")
    single = SingleHeadAttentionDemo(d_model=d_model)
    out1, w1 = single(x)
    print(f"输入 x shape: {tuple(x.shape)}  # [batch, seq_len, d_model]")
    print(f"Q/K/V（内部）与 x 同形状，点积后注意力权重 w shape: {tuple(w1.shape)}")
    print(f"输出 shape: {tuple(out1.shape)}")
    print(f"注意力权重数值示例（batch0 的前 3x3）:\n{w1[0, :3, :3].detach()}")

    print("\n=== 多头 Multi-Head Attention ===")
    num_heads = 4
    head_dim = d_model // num_heads
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=0.0)
    out2, w2 = mha(x)
    print(f"拆分后每头维度 head_dim = d_model // num_heads = {head_dim}")
    print(f"多头注意力权重 w shape: {tuple(w2.shape)}  # [batch, num_heads, seq, seq]")
    print(f"最终输出 shape: {tuple(out2.shape)}  # 经 w_o 投影回 d_model")
    print(f"输出数值示例（batch0, token0, 前 4 维）: {out2[0, 0, :4].detach()}")


if __name__ == "__main__":
    main()
