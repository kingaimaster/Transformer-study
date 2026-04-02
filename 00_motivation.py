# -*- coding: utf-8 -*-
"""
模块说明：为什么需要 Transformer（动机）与自注意力直觉演示。

本文件不构建完整 Transformer，而是用一个“可解释”的小例子帮助学员建立直觉：
1）自注意力把“每个 token”当作查询（Query），去和所有 token 的键（Key）做相似度比较；
2）相似度越高，越多地从对应的值（Value）里“汇聚信息”；
3）因此，每个位置都能直接看到所有其它位置，长距离依赖不需要像 RNN 那样逐步传递。

文件内的演示特点：
- 使用非常小的人工 token 表示（one-hot），避免数值难以解释；
- 使用纯 NumPy 做演示计算（方便逐行理解与手推直觉）；
- 打印关键张量 shape，以及注意力权重矩阵，让学员看到“信息从哪里流向哪里”。
"""

# 本文件逻辑概览（便于快速抓住脉络）：
# 1）构造一个可解释的 token 序列（A/B/C/A），把 token 映射为 one-hot 向量
# 2）手动设置 Wq=Wk=Wv 为恒等映射，使注意力相似度等价于“token 是否相同”
# 3）计算 scores -> softmax 得到注意力矩阵 -> 用注意力权重对 V 做加权求和，并打印 shape

from __future__ import annotations

import math

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    数值稳定的 softmax 手写实现。

    参数:
        x: 任意形状的数组
        axis: softmax 归一化的维度

    返回:
        与 x 同形状的 softmax 输出
    """
    # 为了避免指数函数 exp 溢出，softmax 常用技巧：先减去最大值
    x_max = np.max(x, axis=axis, keepdims=True)
    x_shifted = x - x_max
    exp_x = np.exp(x_shifted)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    # exp_x / sum_exp 即 softmax
    return exp_x / sum_exp


def self_attention_one_head_numpy(
    x: np.ndarray,
    Wq: np.ndarray,
    Wk: np.ndarray,
    Wv: np.ndarray,
    attn_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    单头自注意力的 NumPy 版本（用于直觉演示）。

    输入说明（本函数采用最常见的张量布局）：
        x:   [seq_len, d_model]
        Wq:  [d_model, d_k]
        Wk:  [d_model, d_k]
        Wv:  [d_model, d_v]
    这里我们令 d_k == d_v 以便简化理解（教学中常见）。

    注意：
    - 真正的 Transformer 会使用 batch 维；这里为了直觉演示，直接省略 batch。
    """
    # 1）线性投影生成 Query / Key / Value
    q = x @ Wq  # [seq_len, d_k]
    k = x @ Wk  # [seq_len, d_k]
    v = x @ Wv  # [seq_len, d_v]

    # 2）计算缩放点积相似度：scores = q @ k^T / sqrt(d_k)
    d_k = q.shape[-1]
    scores = (q @ k.T) / math.sqrt(d_k)  # [seq_len, seq_len]

    # 3）可选掩码：mask 中值为 0 的位置表示禁止 attend
    #    若不提供 mask，本直觉演示不使用。
    if attn_mask is not None:
        # scores 的每个位置会被 mask 控制：mask==0 -> -inf，softmax 后对应权重趋近 0
        scores = np.where(attn_mask == 0, -1e9, scores)

    # 4）softmax 得到注意力权重分布
    attn_weights = softmax(scores, axis=-1)  # [seq_len, seq_len]

    # 5）用注意力权重对 Value 加权求和：output = attn_weights @ v
    output = attn_weights @ v  # [seq_len, d_v]

    return output, attn_weights


def main() -> None:
    """
    主入口：演示自注意力直觉。

    演示策略：
    - 构造 4 个 token（A, B, C, A），并把相同 token 映射为相同 one-hot 向量；
    - 令 Wq=Wk=Wv 为恒等映射，使得相似度由“token 是否相同”直接决定；
    - 观察注意力权重：A 的位置会更关注另一个 A 的位置。
    """
    # 为了可复现，one-hot 不需要随机种子；但我们仍保持风格一致。
    np.random.seed(0)

    # 定义一个玩具序列：token 表示为索引，并在 one-hot 中体现
    tokens = ["A", "B", "C", "A"]
    token_to_id = {"A": 0, "B": 1, "C": 2}

    # d_model 设置为 token 类型数（让 one-hot 具有“可解释性”）
    d_model = len(token_to_id)
    seq_len = len(tokens)

    # 构造 one-hot 嵌入矩阵 x: [seq_len, d_model]
    x = np.zeros((seq_len, d_model), dtype=np.float32)
    for i, tok in enumerate(tokens):
        x[i, token_to_id[tok]] = 1.0

    # 设置 Wq/Wk/Wv 为恒等映射（简化：q=k=v=x）
    # 因为 x 是 one-hot，所以 q 与 k 的点积等价于判断 token 是否相同。
    Wq = np.eye(d_model, dtype=np.float32)
    Wk = np.eye(d_model, dtype=np.float32)
    Wv = np.eye(d_model, dtype=np.float32)

    # 调用自注意力
    output, attn_weights = self_attention_one_head_numpy(x, Wq=Wq, Wk=Wk, Wv=Wv)

    # 打印关键张量 shape，让初学者理解维度流转
    print("=== 自注意力直觉演示（单头）===\n")
    print(f"token 序列: {tokens}")
    print(f"x one-hot 嵌入 shape: {tuple(x.shape)}  # [seq_len, d_model]")
    print(f"注意力权重 attn_weights shape: {tuple(attn_weights.shape)}  # [seq_len, seq_len]")
    print(f"输出 output shape: {tuple(output.shape)}  # [seq_len, d_model]")

    # 打印一个注意力矩阵示例：每一行 i 表示 token i 对所有 token j 的权重
    # 这里我们会重点看 0 号位置（A）如何分配到另一个 A（位置 3）。
    print("\n注意力权重矩阵（行 i 是 token i 的 attend 分布）：")
    # 为了可读性，round 数值
    print(np.round(attn_weights, 4))

    # 进一步给出一个非常具体的解释：token[0]=A 的权重集中在哪里
    print("\n解释：token[0]='A' 对各位置的权重（attn_weights[0, j]）：")
    print(np.round(attn_weights[0], 4))
    print("直觉：位置 0 与位置 3 都是 'A'，因此它们向量点积更大 -> softmax 后权重更高。")

    # 最后补充一句为何 Transformer 需要自注意力
    print("\n为何需要 Transformer（简短直觉）：")
    print("- 自注意力允许序列任意两个位置在一次计算中直接交互；")
    print("- 不必像 RNN 那样按时间步逐步传递信息，长距离依赖更易建模。")


if __name__ == "__main__":
    main()

