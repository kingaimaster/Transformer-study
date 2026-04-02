# -*- coding: utf-8 -*-
"""
模块说明：批归一化（BatchNorm）、层归一化（LayerNorm）与残差连接（Residual）演示。

在同一段随机数据上分别演示 BatchNorm1d、BatchNorm2d 与 LayerNorm 的输入形状要求；
通过注释说明 Transformer 中普遍采用 LayerNorm 而非 BatchNorm 的原因；
并实现标准的「残差相加 + 层归一化」（Add & Norm）子层。

补充：残差与归一化在 Transformer 中有两种常见组织方式：
1）Post-Norm（原始论文中更常见）：先做子层，再做 `x + sublayer(x)`，最后对结果做 Norm；
2）Pre-Norm（现代实践更常见，如 GPT、LLaMA 等）：先对输入做 Norm，再送入子层，最后再残差相加。
本项目后续 `05_encoder.py` / `06_decoder.py` 使用的是 Pre-LN 路线。
"""

# 本文件逻辑概览（便于理解）：
# 1）演示 BatchNorm1d/BatchNorm2d 的输入布局要求，并与 LayerNorm 的“按特征维独立归一化”对比
# 2）用同一张随机序列模拟说明 Transformer 为什么更常用 LayerNorm
# 3）实现一个 Add & Norm 模块：sub-layer(x) -> 残差相加 -> LayerNorm -> 输出

from __future__ import annotations

import torch
import torch.nn as nn


def demo_batch_and_layer_norm() -> None:
    """
    使用同一组随机数构造不同维度布局，分别送入 BN1d、BN2d、LayerNorm。

    说明要点（注释在打印中汇总）：
    - BatchNorm：在 batch 维（及部分空间维）上统计均值方差，batch 小或序列长度变化大时不稳定；
    - LayerNorm：在特征维上归一化，对每个样本、每个时间步独立统计，适合变长序列与自回归；
    - Transformer 序列长度常变、且训练 batch 可能较小，故更常用 LayerNorm。
    """
    torch.manual_seed(2024)
    # 原始随机张量：视为 [batch, channels, length] 的一维卷积风格布局，便于 BN1d
    batch, channels, length = 4, 8, 16
    raw = torch.randn(batch, channels, length)

    # BatchNorm1d：期望输入 [N, C, L]，在 N 与 L 维上聚合统计（每个通道一条统计）
    bn1d = nn.BatchNorm1d(num_features=channels)
    bn1d.eval()  # 演示形状用 eval，避免 running_mean 未初始化问题在首轮
    out_bn1d = bn1d(raw)
    print(f"BatchNorm1d 输入/输出 shape: {tuple(raw.shape)} -> {tuple(out_bn1d.shape)}")

    # BatchNorm2d：期望 [N, C, H, W]，将 length 视为宽度 W=length，高度 H=1
    raw2d = raw.unsqueeze(-2)  # [N, C, 1, L]
    bn2d = nn.BatchNorm2d(num_features=channels)
    bn2d.eval()
    out_bn2d = bn2d(raw2d)
    print(f"BatchNorm2d 输入/输出 shape: {tuple(raw2d.shape)} -> {tuple(out_bn2d.shape)}")

    # LayerNorm：对最后一维（特征维）归一化；Transformer 常用 [batch, seq, d_model] 在最后一维归一化
    # 将 raw 转为 [batch, length, channels] 更符合「序列 x 特征」习惯
    seq_style = raw.transpose(1, 2).contiguous()  # [batch, length, channels]
    ln = nn.LayerNorm(normalized_shape=channels)
    out_ln = ln(seq_style)
    print(f"LayerNorm 输入/输出 shape: {tuple(seq_style.shape)} -> {tuple(out_ln.shape)}")

    print("\n为何 Transformer 常用 LayerNorm 而非 BatchNorm（简要）：")
    print("  - 序列任务中长度常变化，BatchNorm 的 batch 统计与序列位置混合，不够自然；")
    print("  - 小 batch 时 BatchNorm 估计方差不稳；LayerNorm 不依赖 batch 大小；")
    print("  - LayerNorm 对每个 token 的特征向量独立归一化，与自注意力「逐位置」处理一致。")


class AddNorm(nn.Module):
    """
    残差连接 + 层归一化：y = LayerNorm(x + sublayer(x))。

    在 Transformer 中 sublayer 常为注意力或前馈网络；此处用可学习的线性层模拟子层输出。
    """

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        """
        参数:
            d_model: 最后一维特征维度，与 LayerNorm 的 normalized_shape 一致
            dropout: 子层输出的 dropout 概率
        """
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        # 模拟子层：线性变换，仅用于演示残差与归一化后的形状
        self.sublayer = nn.Linear(d_model, d_model)
        # dropout: 训练时随机置零，推理时关闭（由 PyTorch 的 model.train/eval 状态控制）
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        参数:
            x: [batch, seq_len, d_model] 或 [batch, d_model] 等，最后一维为 d_model

        返回:
            residual_sum: x + sublayer(x)
            output: LayerNorm(residual_sum)
        """
        # 子层输出，与 x 同形状，方可残差相加
        sub_out = self.sublayer(x)
        # dropout: 训练时随机置零，推理时不影响数值
        sub_out = self.dropout(sub_out)
        residual_sum = x + sub_out
        out = self.norm(residual_sum)
        return residual_sum, out


def main() -> None:
    """打印 BN/LN 演示与 Add & Norm 各阶段张量形状。"""
    print("=== BatchNorm 与 LayerNorm 对比（同一随机源的不同布局）===\n")
    demo_batch_and_layer_norm()

    torch.manual_seed(99)
    batch_size = 2
    seq_len = 10
    d_model = 24
    x = torch.randn(batch_size, seq_len, d_model)

    add_norm = AddNorm(d_model=d_model)
    residual_sum, normalized = add_norm(x)

    print("\n=== 残差连接 + 层归一化（Add & Norm）===")
    print(f"输入 x shape: {tuple(x.shape)}")
    print(f"残差相加后 (x + sublayer(x)) shape: {tuple(residual_sum.shape)}")
    print(f"LayerNorm 后 shape: {tuple(normalized.shape)}")
    print(f"归一化后数值示例（batch0, pos0, 前 5 维）: {normalized[0, 0, :5].detach()}")


if __name__ == "__main__":
    main()
