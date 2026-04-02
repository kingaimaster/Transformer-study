# -*- coding: utf-8 -*-
"""
模块说明：前馈网络（FFN）结构与维度变化的拆解版演示。

在 Transformer 中，FFN 通常位于注意力子层之后，用于对每个 token 的向量进行逐位置非线性变换：
    FFN(x) = Linear2( Dropout( GELU( Linear1(x) ) ) )

本文件重点演示：
1. 输入 x 的 shape：[batch, seq_len, d_model]
2. Linear1 将最后一维从 d_model -> dim_feedforward
3. 激活（GELU）与 dropout 保持维度不变
4. Linear2 将最后一维从 dim_feedforward -> d_model
5. 残差连接中，FFN 输出与输入维度必须一致才能相加（此处只演示 FFN 本身）

运行后打印每一步的 shape，以及最后输出数值示例。
"""

# 本文件逻辑概览（便于快速对照）：
# 1）x: [B, T, d_model]
# 2）Linear1: [B, T, dim_feedforward]（维度扩张）
# 3）GELU + Dropout：维度保持 [B, T, dim_feedforward]
# 4）Linear2: [B, T, d_model]（维度回到可残差相加的形状）

from __future__ import annotations

import torch
import torch.nn as nn


class FeedForwardNetwork(nn.Module):
    """
    教学版前馈网络（FFN）。

    注意：
    - Transformer 的 FFN 是“逐 token 应用”的：形状上对每个 [batch, seq] 的位置独立做 MLP
    - 由于 PyTorch 的 Linear 默认对最后一维做仿射变换，所以我们只需关心最后一维维度变化
    """

    def __init__(
        self,
        d_model: int,
        dim_feedforward: int,
        dropout: float = 0.0,
    ) -> None:
        """
        参数:
            d_model: 输入与输出特征维度
            dim_feedforward: 隐藏层维度（一般取 4*d_model）
            dropout: dropout 概率（演示可设为 0）
        """
        super().__init__()

        # Linear1：把 d_model -> dim_feedforward
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        # 非线性激活
        self.activation = nn.GELU()
        # dropout：对激活输出做随机置零
        self.dropout = nn.Dropout(dropout)
        # Linear2：把 dim_feedforward -> d_model（恢复到可残差的维度）
        self.linear2 = nn.Linear(dim_feedforward, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x: [batch, seq_len, d_model]
        返回:
            y: [batch, seq_len, d_model]
        """
        # 线性层 1：最后一维变为 dim_feedforward
        h = self.linear1(x)
        # GELU：维度不变，只改变数值的非线性分布
        h = self.activation(h)
        # dropout：维度不变
        h = self.dropout(h)
        # 线性层 2：最后一维恢复为 d_model
        y = self.linear2(h)
        return y


def main() -> None:
    """
    主入口：构造随机输入并演示 FFN 的维度变化。
    """
    torch.manual_seed(1234)

    batch_size = 2
    seq_len = 5
    d_model = 16
    dim_feedforward = 64  # 教学常用：约等于 4*d_model
    dropout = 0.0

    # 输入 x：模拟已经经过注意力与残差的 token 表示
    x = torch.randn(batch_size, seq_len, d_model)

    ffn = FeedForwardNetwork(
        d_model=d_model,
        dim_feedforward=dim_feedforward,
        dropout=dropout,
    )

    # 为了更直观，我们分别跑出每个阶段
    with torch.no_grad():
        print("=== 05 FFN（前馈网络）拆解与维度变化 ===\n")
        print(f"输入 x shape: {tuple(x.shape)}  # [batch, seq_len, d_model]")
        h1 = ffn.linear1(x)
        print(f"经过 Linear1 后 h1 shape: {tuple(h1.shape)}  # [batch, seq_len, dim_feedforward]")
        h2 = ffn.activation(h1)
        print(f"经过 GELU 后 h2 shape: {tuple(h2.shape)}  # 维度不变")
        h3 = ffn.dropout(h2)
        print(f"经过 Dropout 后 h3 shape: {tuple(h3.shape)}  # 维度不变（dropout=0 时数值不变）")
        y = ffn.linear2(h3)
        print(f"经过 Linear2 后 y shape: {tuple(y.shape)}  # [batch, seq_len, d_model]")

        # 输出数值示例：展示第一个 batch 第一个 token 的前若干维
        print("\n输出 y 数值示例（batch0, token0, 前 6 维）：")
        print(torch.round(y[0, 0, :6], decimals=4))


if __name__ == "__main__":
    main()

