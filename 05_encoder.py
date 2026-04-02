# -*- coding: utf-8 -*-
"""
模块说明：Transformer 编码器（Encoder）单层与堆叠组件演示。

将多头自注意力、前馈网络（FFN）、残差与层归一化组合为 EncoderLayer，
再堆叠多层得到 Encoder。本文件自包含实现（不依赖其他脚本导入），便于单独运行。

数据流（每层）：
  子层1：多头自注意力 -> 残差 -> LayerNorm（论文表述为对 x+Sublayer 做 Norm，实现上等价变体众多，此处采用常见写法）
  子层2：FFN -> 残差 -> LayerNorm

为清晰打印形状，采用：norm -> attn -> 残差 -> norm -> ffn -> 残差（Pre-LN 结构，训练更稳定，与部分开源实现一致）。
"""

# 本文件逻辑概览（便于理解）：
# 1）EncoderLayer：先 LayerNorm，再多头自注意力，然后残差，再 LayerNorm，再 FFN，再残差
# 2）Encoder：把多个 EncoderLayer 堆叠成更深的编码器
# 3）运行时逐层打印每个子阶段张量 shape，帮助学员追踪维度变化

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
    """缩放点积注意力，与教学模块 03 概念一致。"""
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


class MultiHeadSelfAttention(nn.Module):
    """
    编码器用多头自注意力（掩码可选，编码器通常无因果掩码）。

    Q、K、V 均由同一输入 x 线性投影得到，故称自注意力；若需 padding 掩码可传入 attn_mask。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        """
        参数:
            d_model: 模型宽度；num_heads: 头数；dropout: 注意力权重 dropout 概率。
        """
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
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        参数:
            x: [batch, seq_len, d_model]

        返回:
            投影后的输出与注意力权重（权重形状 [batch, heads, seq, seq]）。
        """
        b, t, _ = x.shape
        # view 将最后一维拆成 num_heads * head_dim，transpose 使 head 维与 batch 相邻便于并行
        q = self.w_q(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        # dropout: 训练时随机置零，推理时关闭（通过 self.training 控制传入的 dropout_p）
        dropout_p = self.dropout if self.training else 0.0
        out, w = scaled_dot_product_attention(q, k, v, attn_mask, dropout_p)
        # 多头拼接：先 [b, t, h, d] 再合并为 d_model
        out = out.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.w_o(out), w


class FeedForward(nn.Module):
    """
    位置前馈网络（FFN）：两层线性，中间带激活与 dropout。

    典型：FFN(x) = W2( dropout( act( W1(x) ) ) )，隐藏维常为 4 * d_model。
    """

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


class EncoderLayer(nn.Module):
    """
    单个编码器层：Pre-LN 结构（先 LayerNorm 再子层，再残差）。

    与原始论文「先子层再残差再 Norm」的表述不同，Pre-LN 在现代实现中常见且通常更利于优化；
    子层输出与残差相加后维度仍为 [batch, seq, d_model]，便于堆叠。

    forward 返回各阶段张量字典，便于教学打印每一步的 Shape。
    """

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout=dropout)
        self.ffn = FeedForward(d_model, dim_feedforward, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        返回:
            最终输出，以及包含各阶段张量的字典（用于打印形状）。
        """
        stages: dict[str, torch.Tensor] = {}
        stages["input"] = x
        # Pre-LN：先归一化再注意力
        h = self.norm1(x)
        stages["after_norm1"] = h
        attn_out, _ = self.self_attn(h, attn_mask=attn_mask)
        # dropout: 训练时随机置零，推理时关闭（nn.Dropout 会在 model.eval() 后自动失效）
        attn_out = self.dropout(attn_out)
        x = x + attn_out
        stages["after_self_attn_residual"] = x
        # FFN 子层
        h2 = self.norm2(x)
        stages["after_norm2"] = h2
        ffn_out = self.ffn(h2)
        # dropout: 训练时随机置零，推理时关闭（nn.Dropout 会在 model.eval() 后自动失效）
        ffn_out = self.dropout(ffn_out)
        x = x + ffn_out
        stages["after_ffn_residual"] = x
        return x, stages


class Encoder(nn.Module):
    """堆叠 num_layers 个 EncoderLayer。"""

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
                EncoderLayer(d_model, num_heads, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[dict[str, torch.Tensor]]]:
        """
        依次通过每一层，收集每层的阶段字典。
        """
        all_stages: list[dict[str, torch.Tensor]] = []
        for layer in self.layers:
            x, stages = layer(x, attn_mask=attn_mask)
            all_stages.append(stages)
        return x, all_stages


def main() -> None:
    """模拟句子嵌入输入，经过 Encoder，打印每层核心子层后的张量形状。"""
    torch.manual_seed(11)

    batch_size = 2
    seq_len = 7
    d_model = 64
    num_heads = 8
    num_layers = 3
    dim_feedforward = 256

    # 模拟已加位置信息的嵌入 [batch, seq, d_model]
    x = torch.randn(batch_size, seq_len, d_model)

    encoder = Encoder(
        num_layers=num_layers,
        d_model=d_model,
        num_heads=num_heads,
        dim_feedforward=dim_feedforward,
        dropout=0.0,
    )
    out, all_stages = encoder(x)

    print("=== Transformer Encoder（堆叠多层）===")
    print(f"输入嵌入 shape: {tuple(x.shape)}")
    for i, stages in enumerate(all_stages):
        print(f"\n--- 第 {i + 1} 层 EncoderLayer ---")
        for name, t in stages.items():
            print(f"  {name}: {tuple(t.shape)}")
    print(f"\nEncoder 最终输出 shape: {tuple(out.shape)}")
    print(f"最终输出数值示例（batch0, pos0, 前 4 维）: {out[0, 0, :4].detach()}")


if __name__ == "__main__":
    main()
