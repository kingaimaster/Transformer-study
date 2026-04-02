# -*- coding: utf-8 -*-
"""
模块说明：正余弦位置编码（Sinusoidal Positional Encoding）演示。

在「Attention Is All You Need」中，位置编码 PE(pos, 2i) 使用 sin，PE(pos, 2i+1) 使用 cos，
使模型能够利用相对位置信息。本脚本按论文公式实现，将位置编码与词嵌入相加，
并打印各阶段张量形状。
"""

# 本文件逻辑概览（便于快速理解）：
# 1）根据 sin/cos 公式预计算位置编码矩阵 PE（[max_len, d_model]）
# 2）截取前 seq_len 的位置编码并与词嵌入相加
# 3）打印位置编码与相加后输出的 shape，并给出数值示例

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    正余弦位置编码模块。

    对位置 pos 与维度索引 i，论文定义（偶数维为 sin，奇数维为 cos）:
        PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

    其中 pos 为位置（0 到 max_len-1），i 为维度对索引，d_model 为模型维度。
    该编码与序列内容无关，仅依赖位置；与词嵌入相加后，网络可同时利用语义与位置信息。
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.0) -> None:
        """
        参数:
            d_model: 模型维度，必须与词嵌入维度一致才能相加
            max_len: 预计算的最大序列长度，更长序列需调大该值
            dropout: 位置编码相加后的 dropout 概率（教学演示可设为 0）
        """
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        # 预分配 [max_len, d_model] 的位置编码矩阵，注册为 buffer（非可学习参数，但会随模型保存）
        pe = torch.zeros(max_len, d_model)
        # position: [max_len, 1]，每个位置的标量行号 0..max_len-1
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # div_term 用于分母中的 10000^(2i/d_model)，形状 [d_model//2]
        # i 取 0,1,...,d_model/2-1，对应公式中的 2i
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )
        # 偶数维度：sin(pos * div_term 的等价形式与论文一致，此处用广播乘法
        pe[:, 0::2] = torch.sin(position * div_term)
        # 奇数维度：cos
        pe[:, 1::2] = torch.cos(position * div_term)
        # 增加 batch 维：[1, max_len, d_model]，便于与 [batch, seq, d_model] 广播相加
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        将位置编码加到输入 x 上。

        参数:
            x: 词嵌入张量，形状 [batch_size, seq_len, d_model]

        返回:
            与 x 同形状，为 x + PE[:, :seq_len, :] 再 optional dropout
        """
        seq_len = x.size(1)
        # 截取前 seq_len 个位置，与 batch 维广播：每个 batch 共享同一套位置编码
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


def main() -> None:
    """演示：随机词嵌入 + 正余弦位置编码，打印形状与相加后示例。"""
    torch.manual_seed(0)

    batch_size = 2
    seq_len = 8
    d_model = 32

    # 模拟已得到的词嵌入（真实流程中来自 nn.Embedding）
    word_embeddings = torch.randn(batch_size, seq_len, d_model)

    pe_layer = SinusoidalPositionalEncoding(d_model=d_model, max_len=128, dropout=0.0)
    # 位置编码矩阵（不含 batch 时从 buffer 取）：展示预计算张量的形状
    pe_matrix = pe_layer.pe  # [1, max_len, d_model]

    output = pe_layer(word_embeddings)

    print("=== 正余弦位置编码（Sinusoidal PE）===")
    print("公式要点：偶数维 sin(pos/10000^(2i/d_model))，奇数维 cos(...)，与词向量维度对齐后逐元素相加。")
    print(f"词嵌入 x 的 shape: {tuple(word_embeddings.shape)}  # [batch, seq_len, d_model]")
    print(f"预存 PE 张量 pe 的 shape: {tuple(pe_matrix.shape)}  # [1, max_len, d_model]")
    print(f"相加后输出 shape: {tuple(output.shape)}  # 与词嵌入相同")
    print(f"位置编码实际使用片段 pe[:, :{seq_len}, :] 的 shape: (1, {seq_len}, {d_model})")
    sample = output[0, 0, :6].detach()
    print(f"输出数值示例（batch0, pos0, 前 6 维）: {sample}")


if __name__ == "__main__":
    main()
