# -*- coding: utf-8 -*-
"""
模块说明：拆解版（单头）Scaled Dot-Product Attention 的纯 NumPy 手推实现。

本文件目标是让学员逐步看到单头注意力每个张量的来历与维度变化：
1. 从输入 x 通过线性层生成 Q、K、V（本示例中直接用矩阵乘法手写投影）
2. 计算相似度 scores = Q @ K^T / sqrt(d_k)
3. （可选）通过 mask 把不允许 attend 的位置置为一个很小的负数
4. 对 scores 做 softmax 得到注意力权重 attn_weights
5. output = attn_weights @ V 得到最终加权汇聚结果

学习输出：
- 程序运行后会打印 x、Q、K、V、scores、attn_weights、output 的 shape
- 打印少量注意力权重数值，帮助理解“每个 query 到底看向哪些 key”
"""

from __future__ import annotations

import math

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    NumPy 版 softmax（数值稳定）。

    逐行解释要点：
    - exp 前先减去每行最大值，避免 exp 造成溢出
    - 最后对 exp 值做归一化，让 softmax 输出在 axis 维度上求和为 1
    """
    # 计算沿 axis 的最大值（保持维度便于广播）
    x_max = np.max(x, axis=axis, keepdims=True)
    # 做平移：x_shifted 的最大值为 0
    x_shifted = x - x_max
    # 指数化
    exp_x = np.exp(x_shifted)
    # 归一化分母：sum(exp(x))
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    # softmax：exp_x / sum_exp
    return exp_x / sum_exp


def scaled_dot_product_attention_single_head_numpy(
    x: np.ndarray,
    Wq: np.ndarray,
    Wk: np.ndarray,
    Wv: np.ndarray,
    attn_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    单头缩放点积注意力（NumPy 手推版本）。

    参数张量约定（为教学统一）：
    - x:          [batch, seq_len, d_model]
    - Wq/Wk/Wv:  [d_model, d_k]（本实现中令 d_k == d_v）
    - attn_mask: 可选，shape 通常为 [batch, seq_len, seq_len]
                  约定 mask==0 表示该位置不可 attend，mask==1 表示允许

    返回：
    - output: [batch, seq_len, d_k]
    - cache: 记录 Q/K/V/scores/attn_weights 等中间量，便于打印与对照
    """
    # 读取输入维度
    batch_size, seq_len, d_model = x.shape
    # 由 Wq 的第二维推断 d_k
    d_k = Wq.shape[1]

    # 1）生成 Q/K/V：
    # 对最后一维 d_model 做矩阵乘法：x @ W
    # 结果形状会是 [batch, seq_len, d_k]
    q = x @ Wq  # [B, T, d_k]
    k = x @ Wk  # [B, T, d_k]
    v = x @ Wv  # [B, T, d_k]

    # 2）计算 scores：
    # 对每个 batch：
    # q[b] 的形状 [T, d_k]
    # k[b].T  的形状 [d_k, T]
    # q[b] @ k[b].T 得到 [T, T]
    #
    # 使用 einsum 可以直观表达批量矩阵乘：
    #   scores[b, i, j] = sum_d q[b, i, d] * k[b, j, d]
    scores = np.einsum("bid,bjd->bij", q, k)  # [B, T, T]
    # 进行缩放：除以 sqrt(d_k)
    scores = scores / math.sqrt(d_k)

    # 3）（可选）应用 mask：
    # mask==0 的位置要被“禁止”，做法是在 softmax 前把它们变成极小负数
    if attn_mask is not None:
        # 将 mask 为 0 的 scores 替换为 -1e9（足够小，使 softmax 后近似 0）
        scores = np.where(attn_mask == 0, -1e9, scores)

    # 4）softmax 得到注意力权重：
    # softmax 在 key 维度（最后一维）归一化，因此每个 query 行和为 1
    attn_weights = softmax(scores, axis=-1)  # [B, T, T]

    # 5）用权重加权 V：
    # output[b] = attn_weights[b] @ v[b]
    # attn_weights[b] 形状 [T, T]
    # v[b]            形状 [T, d_k]
    # output[b]       形状 [T, d_k]
    output = np.einsum("bij,bjd->bid", attn_weights, v)  # [B, T, d_k]

    cache = {
        "q": q,
        "k": k,
        "v": v,
        "scores": scores,
        "attn_weights": attn_weights,
    }
    return output, cache


def main() -> None:
    """
    主入口：构造随机输入与投影矩阵，手推计算单头注意力并打印形状。
    """
    # 为复现固定随机种子
    np.random.seed(42)

    batch_size = 2
    seq_len = 4
    d_model = 8
    d_k = 8  # 单头中本示例让 d_k == d_model 以便初学者对照

    # 构造输入 x
    x = np.random.randn(batch_size, seq_len, d_model).astype(np.float32)
    # 构造投影矩阵 Wq/Wk/Wv
    Wq = np.random.randn(d_model, d_k).astype(np.float32)
    Wk = np.random.randn(d_model, d_k).astype(np.float32)
    Wv = np.random.randn(d_model, d_k).astype(np.float32)

    # （可选）构造一个简单 mask：允许全部位置 attend（这里不传 mask）
    # 如果你要展示 mask 的效果，可手动构造 attn_mask
    attn_mask = None

    # 运行注意力
    output, cache = scaled_dot_product_attention_single_head_numpy(
        x=x,
        Wq=Wq,
        Wk=Wk,
        Wv=Wv,
        attn_mask=attn_mask,
    )

    # 打印 shape：保证学员看到维度如何从输入流到输出
    print("=== 03a 单头注意力（纯 NumPy 手推）===\n")
    print(f"x shape: {tuple(x.shape)}  # [B, T, d_model]")
    print(f"Q shape: {tuple(cache['q'].shape)}  # [B, T, d_k]")
    print(f"K shape: {tuple(cache['k'].shape)}  # [B, T, d_k]")
    print(f"V shape: {tuple(cache['v'].shape)}  # [B, T, d_k]")
    print(f"scores shape: {tuple(cache['scores'].shape)}  # [B, T, T]")
    print(f"attn_weights shape: {tuple(cache['attn_weights'].shape)}  # [B, T, T]")
    print(f"output shape: {tuple(output.shape)}  # [B, T, d_k]")

    # 打印数值示例：attention 权重
    # 解释：attn_weights[b, i, j] 是“位置 i 的 query 看向位置 j 的权重”
    b = 0
    i = 0
    print("\n注意力权重数值示例（batch0，query 位置 i=0，关注所有 key j 的分布）：")
    print(np.round(cache["attn_weights"][b, i], 4))
    print("直觉：softmax 后每行和约等于 1，表示一个 query 对所有 key 的概率分布。")

    # 输出数值示例：output 的前 token 向量截断展示
    print("\n输出 output 数值示例（batch0，token0 的前 5 维）：")
    print(np.round(output[b, 0, :5], 4))


if __name__ == "__main__":
    main()

