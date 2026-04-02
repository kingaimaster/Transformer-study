# -*- coding: utf-8 -*-
"""
模块说明：Transformer 解码器（Decoder）单层与堆叠组件演示。

每层包含：
  1）带因果掩码的多头自注意力（Masked Multi-Head Self-Attention）：只能看到当前及之前位置；
  2）交叉注意力（Cross-Attention）：Query 来自解码器，Key/Value 来自编码器输出；
  3）前馈网络（FFN）与残差、层归一化。

本文件自包含实现，构建下三角 Look-ahead 掩码，演示生成过程中各阶段张量形状。
"""

# 本文件逻辑概览（便于理解生成数据流）：
# 1）DecoderLayer：Masked 自注意力（使用 causal mask）-> 加残差 -> LayerNorm
# 2）DecoderLayer：Cross-Attention（Q 来自 decoder，K/V 来自 encoder memory）
# 3）Decoder 负责堆叠多层，并在主程序中逐层打印 shape，帮助理解维度不变性与注意力长度差异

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
    """缩放点积注意力。"""
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    if attn_mask is not None:
        scores = scores.masked_fill(attn_mask == 0, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)
    if dropout_p > 0.0:
        # dropout: 训练时随机置零，推理时关闭（本函数的 dropout_p 在 eval 时会被外部传入为 0）
        attn_weights = F.dropout(attn_weights, p=dropout_p, training=True)
    output = torch.matmul(attn_weights, v)
    return output, attn_weights


class MultiHeadAttention(nn.Module):
    """
    通用多头注意力：可用于自注意力（QKV 同源）或交叉注意力（Q 来自一端，K/V 来自另一端）。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(
        self,
        q_src: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            q_src: 查询序列，形状 [batch, tgt_len, d_model]
            k_src: 键序列，形状 [batch, src_len, d_model]（自注意力时与 q 同源长度）
            v_src: 值序列，形状 [batch, src_len, d_model]
            attn_mask: 广播到 scores [batch, heads, tgt_len, src_len] 或可广播形状
        """
        b, tq, _ = q_src.shape
        _, tk, _ = k_src.shape
        q = self.w_q(q_src).view(b, tq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(k_src).view(b, tk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(v_src).view(b, tk, self.num_heads, self.head_dim).transpose(1, 2)
        # dropout: 训练时随机置零，推理时关闭（通过 self.training 控制传入的 dropout_p）
        dropout_p = self.dropout if self.training else 0.0
        out, w = scaled_dot_product_attention(q, k, v, attn_mask, dropout_p)
        out = out.transpose(1, 2).contiguous().view(b, tq, self.d_model)
        return self.w_o(out), w


class FeedForward(nn.Module):
    """前馈网络，与编码器一致。"""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        return self.linear2(x)


def build_lookahead_mask(seq_len: int, device: torch.device | None = None) -> torch.Tensor:
    """
    构造解码器自注意力用的下三角掩码（Look-ahead / causal mask）。

    返回形状 [seq_len, seq_len]，上三角为 0（掩盖），下三角及对角为 1。

    参数:
        seq_len: 目标序列长度
        device: 张量设备

    返回:
        浮点或字节掩码，供 scaled_dot_product_attention 使用（0 表示屏蔽）
    """
    # 下三角矩阵：位置 i 只能 attend 到 j <= i
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask


class DecoderLayer(nn.Module):
    """
    单个解码器层：掩码自注意力 -> 交叉注意力 -> FFN，均采用 Pre-LN 与残差。
    """

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        参数:
            x: 解码器输入嵌入 [batch, tgt_len, d_model]
            memory: 编码器输出 [batch, src_len, d_model]
            self_attn_mask: [tgt_len, tgt_len] 或可广播到注意力分数
        """
        stages: dict[str, torch.Tensor] = {}
        stages["decoder_input"] = x
        # 1) 掩码自注意力：Q、K、V 均来自当前解码器隐状态 h（自回归：只能看已生成前缀）
        h = self.norm1(x)
        stages["after_norm_masked_self"] = h
        # 掩码从 [T,T] 扩成 [1,1,T,T]，与 scores [B,H,T,T] 广播对齐（被掩位置加 -inf）
        smask = self_attn_mask.unsqueeze(0).unsqueeze(0)
        sa_out, _ = self.self_attn(h, h, h, attn_mask=smask)
        # dropout: 训练时随机置零，推理时关闭（nn.Dropout 会在 model.eval() 后自动失效）
        x = x + self.dropout(sa_out)
        stages["after_masked_self_attn_residual"] = x
        # 2) 交叉注意力：Query 来自解码器侧，Key/Value 来自编码器 memory（源序列信息）
        # 注意力矩阵形状为 [batch, heads, tgt_len, src_len]，每个目标位置对齐到源端各位置
        h2 = self.norm2(x)
        stages["after_norm_cross"] = h2
        ca_out, _ = self.cross_attn(h2, memory, memory, attn_mask=None)
        # dropout: 训练时随机置零，推理时关闭（nn.Dropout 会在 model.eval() 后自动失效）
        x = x + self.dropout(ca_out)
        stages["after_cross_attn_residual"] = x
        # 3) FFN
        h3 = self.norm3(x)
        ffn_out = self.ffn(h3)
        # dropout: 训练时随机置零，推理时关闭（nn.Dropout 会在 model.eval() 后自动失效）
        x = x + self.dropout(ffn_out)
        stages["after_ffn_residual"] = x
        return x, stages


class Decoder(nn.Module):
    """堆叠多层 DecoderLayer。"""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        num_heads: int,
        dim_feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DecoderLayer(d_model, num_heads, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        self_attn_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        all_stages: list[dict[str, torch.Tensor]] = []
        for layer in self.layers:
            x, stages = layer(x, memory=memory, self_attn_mask=self_attn_mask)
            all_stages.append(stages)
        return x, all_stages


def main() -> None:
    """演示解码器端数据流：掩码形状、交叉注意力与编码器 memory 对齐，打印各阶段 shape。"""
    torch.manual_seed(42)

    batch_size = 2
    tgt_len = 6
    src_len = 8
    d_model = 64
    num_heads = 8
    num_layers = 2
    dim_feedforward = 256

    device = torch.device("cpu")
    # 解码器输入（已含位置信息的嵌入）
    dec_in = torch.randn(batch_size, tgt_len, d_model, device=device)
    # 编码器输出作为 memory
    memory = torch.randn(batch_size, src_len, d_model, device=device)

    causal = build_lookahead_mask(tgt_len, device=device)
    print("=== Look-ahead（因果）掩码 ===")
    print(f"掩码 shape: {tuple(causal.shape)}  # [tgt_len, tgt_len]，上三角为 0 禁止关注未来")

    decoder = Decoder(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        dim_feedforward=dim_feedforward,
        dropout=0.0,
    )
    out, all_stages = decoder(dec_in, memory=memory, self_attn_mask=causal)

    print("\n=== Transformer Decoder 数据流与形状 ===")
    print(f"解码器输入 dec_in shape: {tuple(dec_in.shape)}  # [batch, tgt_len, d_model]")
    print(f"编码器 memory shape: {tuple(memory.shape)}  # [batch, src_len, d_model]")
    for i, stages in enumerate(all_stages):
        print(f"\n--- 第 {i + 1} 层 DecoderLayer ---")
        for name, t in stages.items():
            print(f"  {name}: {tuple(t.shape)}")
    print(f"\nDecoder 最终输出 shape: {tuple(out.shape)}")
    print(f"交叉注意力中 K/V 序列长度恒为 src_len={src_len}，Q 序列长度为 tgt_len={tgt_len}")
    print(f"最终输出数值示例（batch0, pos0, 前 4 维）: {out[0, 0, :4].detach()}")


if __name__ == "__main__":
    main()
