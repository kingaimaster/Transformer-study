# -*- coding: utf-8 -*-
"""
模块说明：旋转位置编码（Rotary Position Embedding, RoPE）核心逻辑演示。

RoPE 将二维子空间中的特征对视作复数或平面向量，并按位置施加旋转，
从而使注意力内积体现相对位置关系。与正余弦绝对位置编码不同：
- 正余弦 PE 常作为向量直接加到输入上，编码「绝对位置」；
- RoPE 在 Q、K 上施加与位置相关的旋转，内积自然编码「相对位置」，更利于长程外推。

本脚本实现简化版 RoPE（偶数维 d_model），演示旋转前后张量形状不变。
"""

# 本文件逻辑概览（便于快速理解）：
# 1）构造 RoPE 的 cos/sin 缓存（每个位置一组旋转角）
# 2）对输入特征执行旋转：x_rot = x*cos + rotate_half(x)*sin
# 3）打印旋转前后张量 shape，并在 pos=1 展示数值变化（pos=0 常退化为恒等）

from __future__ import annotations

import math

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    将最后一维拆成两半并交换取负，用于 RoPE 的旋转配对形式。

    参数:
        x: 任意张量，最后一维必须为偶数

    返回:
        与 x 同形状，用于与旋转后的另一半组合
    """
    # x 形状 [..., d]，取前一半与后一半
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    # 论文中常见写法：[-x2, x1] 拼回，与复数乘法实现旋转等价
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    对张量 x 应用 RoPE：x_rot = x * cos + rotate_half(x) * sin。

    参数:
        x: 待旋转特征，形状 [batch, num_heads, seq_len, head_dim] 或兼容广播的形状
        cos, sin: 与位置相关的余弦、正弦表，与 x 的最后一维对齐

    返回:
        与 x 同形状的旋转后张量
    """
    # 逐元素：前半与后半维度经旋转公式混合
    return (x * cos) + (rotate_half(x) * sin)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    为序列长度 seq_len、每个位置构造 cos/sin 表（与标准 RoPE 频率一致）。

    参数:
        seq_len: 序列长度
        head_dim: 每个注意力头的维度（必须为偶数）
        device: 计算设备
        dtype: 浮点类型
        base: 频率基数，与论文中 10000 类似

    返回:
        cos, sin，形状均可广播到 [..., seq_len, head_dim]
    """
    # 位置索引 0 .. seq_len-1
    pos = torch.arange(seq_len, device=device, dtype=dtype).unsqueeze(1)  # [seq_len, 1]
    # 维度对索引：i = 0, 2, ..., head_dim-2 对应 head_dim/2 个频率
    dim_idx = torch.arange(0, head_dim, 2, device=device, dtype=dtype)
    # inv_freq = 1 / base^(i/head_dim)
    inv_freq = 1.0 / (base ** (dim_idx / head_dim))
    # angles: [seq_len, head_dim//2]，每个位置、每个频率一个角度
    angles = pos * inv_freq.unsqueeze(0)
    # 将 angles 扩展为 head_dim：偶奇维共享同一角度的 cos/sin（标准实现方式之一）
    emb = torch.cat([angles, angles], dim=-1)  # [seq_len, head_dim]
    cos = emb.cos()
    sin = emb.sin()
    return cos, sin


class RoPEDemo(nn.Module):
    """
    演示用 RoPE 封装：对输入 x 按序列维施加旋转（教学简化，单头整体 head_dim）。
    """

    def __init__(self, head_dim: int, max_seq_len: int = 512) -> None:
        """
        参数:
            head_dim: 旋转所作用的最后一维大小（偶数）
            max_seq_len: 预计算的最大长度
        """
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        cos, sin = build_rope_cache(max_seq_len, head_dim)
        # 注册为 buffer，不参与梯度更新
        self.register_buffer("cos_cached", cos.unsqueeze(0).unsqueeze(0))  # [1,1,L,D]
        self.register_buffer("sin_cached", sin.unsqueeze(0).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        对 x 应用 RoPE。

        参数:
            x: [batch, seq_len, head_dim] 或 [batch, heads, seq_len, head_dim]

        返回:
            与 x 同形状
        """
        seq_len = x.size(-2) if x.dim() == 4 else x.size(1)
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        if x.dim() == 3:
            # 扩展为与 apply_rope 一致的四维：[B,1,L,D]
            x4 = x.unsqueeze(1)
            cos = cos.expand(x4.shape[0], 1, seq_len, self.head_dim)
            sin = sin.expand(x4.shape[0], 1, seq_len, self.head_dim)
            out = apply_rope(x4, cos, sin)
            return out.squeeze(1)
        # 已是 [B, H, L, D]
        b, h, l, d = x.shape
        cos = cos.expand(b, h, l, d)
        sin = sin.expand(b, h, l, d)
        return apply_rope(x, cos, sin)


def main() -> None:
    """打印应用 RoPE 前后张量形状及简要对比说明。"""
    torch.manual_seed(7)

    batch_size = 2
    seq_len = 6
    head_dim = 16

    # 模拟单头特征（或已拆分的 head 维）
    x_before = torch.randn(batch_size, seq_len, head_dim)

    rope = RoPEDemo(head_dim=head_dim, max_seq_len=64)
    x_after = rope(x_before)

    print("=== RoPE（旋转位置编码）===")
    print("与正余弦 PE 的对比（简要）：")
    print("  - 正余弦 PE：通常直接加到嵌入上，强调绝对位置；")
    print("  - RoPE：对 Q/K（或中间表示）做位置相关的旋转，注意力分数体现相对位置，利于外推。")
    print(f"应用 RoPE 前 x 的 shape: {tuple(x_before.shape)}")
    print(f"应用 RoPE 后 x 的 shape: {tuple(x_after.shape)}  # 形状不变，数值经旋转混合")
    # 位置 0 处旋转角为 0，cos=1、sin=0，故该位置常为恒等映射；用 pos>=1 展示非平凡旋转
    print("说明：pos=0 时 RoPE 常退化为恒等变换（相对位置为 0）。")
    print(f"前向数值示例（batch0, pos1, 前 4 维）应用前: {x_before[0, 1, :4].detach()}")
    print(f"前向数值示例（batch0, pos1, 前 4 维）应用后: {x_after[0, 1, :4].detach()}")


if __name__ == "__main__":
    main()
