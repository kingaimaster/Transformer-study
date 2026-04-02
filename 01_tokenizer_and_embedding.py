# -*- coding: utf-8 -*-
"""
模块说明：分词（Tokenization）的简易模拟与词嵌入（Word Embedding）演示。

本脚本不依赖外部分词库，使用手工定义的小词汇表将文本转为整数索引，
再通过 torch.nn.Embedding 将每个索引映射为可学习的密集向量。
初学者可对照打印的 Shape 理解：句子 -> token 索引序列 -> [batch, seq_len, d_model] 嵌入。
"""

# 本文件逻辑概览（便于快速抓住脉络）：
# 1）用手工小词表把句子分词后映射为 token id 序列
# 2）把 token id 作为索引喂给 nn.Embedding，得到密集向量嵌入
# 3）打印输入索引与嵌入张量的 shape，并给出嵌入数值示例

from __future__ import annotations

import torch
import torch.nn as nn


def build_simple_vocab() -> tuple[dict[str, int], dict[int, str]]:
    """
    构造一个极简词汇表（类 BPE/词表的思想，此处为教学用手写表）。

    返回:
        stoi: 字符串 token -> 整数索引（string to index）
        itos: 整数索引 -> 字符串 token（index to string），便于打印还原
    """
    # 特殊符号：填充与未知词，索引通常单独保留
    special_tokens = ["<pad>", "<unk>"]
    # 若干示例词，覆盖本 demo 句子会用到的子词（教学用极简集合）
    words = [
        "hello",
        "world",
        "transformer",
        "is",
        "a",
        "model",
    ]
    # 合并列表：先特殊符号，再普通词
    all_tokens = special_tokens + words
    # 为每个 token 分配从 0 开始的唯一整数 id
    stoi = {tok: i for i, tok in enumerate(all_tokens)}
    itos = {i: tok for tok, i in stoi.items()}
    return stoi, itos


def tokenize_sentence(sentence: str, stoi: dict[str, int]) -> list[int]:
    """
    将一句英文（小写、按空格分词）转为索引序列。

    参数:
        sentence: 输入句子，例如 "hello world"
        stoi: 词汇表 string -> index；若词不在表中则用 <unk> 的索引

    返回:
        整数列表，长度等于分词后的 token 数
    """
    # 统一小写，与词汇表键一致
    sentence_lower = sentence.lower().strip()
    # 按空格切分得到 token 列表（真实 NLP 中会用更复杂的分词器）
    raw_tokens = sentence_lower.split()
    unk_id = stoi["<unk>"]
    indices: list[int] = []
    for tok in raw_tokens:
        # 若词在表中则取其 id，否则用未知词 id
        idx = stoi.get(tok, unk_id)
        indices.append(idx)
    return indices


class DemoEmbedding(nn.Module):
    """
    演示用嵌入层：封装 nn.Embedding，并在前向中返回形状信息便于学习。

    属性:
        embedding: PyTorch 的嵌入表，形状为 [vocab_size, d_model]
    """

    def __init__(self, vocab_size: int, d_model: int) -> None:
        """
        参数:
            vocab_size: 词汇表大小（不同 token 的种类数）
            d_model: 每个 token 映射到的向量维度（模型宽度）
        """
        super().__init__()
        # nn.Embedding 内部是一个 [vocab_size, d_model] 的可学习矩阵
        # 前向时根据索引查表，得到对应行向量
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

    def forward(self, token_indices: torch.Tensor) -> torch.Tensor:
        """
        将索引张量映射为嵌入向量。

        参数:
            token_indices: 形状 [batch_size, seq_len] 的长整型张量，元素为 token id

        返回:
            形状 [batch_size, seq_len, d_model] 的浮点张量
        """
        # 对每个位置的整数 id，在嵌入表中查找一行，得到 d_model 维向量
        return self.embedding(token_indices)


def main() -> None:
    """主入口：演示从句子到嵌入的完整流程，并打印 Shape 与数值示例。"""
    # 固定随机种子，便于复现相同输出（教学演示）
    torch.manual_seed(42)

    # 构建词汇表
    stoi, itos = build_simple_vocab()
    vocab_size = len(stoi)
    # 模型维度，与后续 Transformer 模块中 d_model 含义一致
    d_model = 16

    # 示例句子：两个词均在词表中
    sentence = "hello world"
    # 得到一维索引序列（尚未加 batch 维）
    index_list = tokenize_sentence(sentence, stoi)

    # 转为 PyTorch 张量，并增加 batch 维：形状 [1, seq_len]
    # unsqueeze(0) 表示在第 0 维插入大小为 1 的维度，即 batch_size=1
    token_indices = torch.tensor([index_list], dtype=torch.long)
    print("=== 分词与索引 ===")
    print(f"输入句子: {sentence}")
    print(f"token 列表（词面）: {sentence.lower().split()}")
    print(f"索引序列（每个位置一个 id）: {index_list}")
    print(f"索引张量 shape: {tuple(token_indices.shape)}  # [batch_size, seq_len]")

    # 构建嵌入层并前向计算
    embed_layer = DemoEmbedding(vocab_size=vocab_size, d_model=d_model)
    embedded = embed_layer(token_indices)

    print("\n=== 词嵌入输出 ===")
    print(f"嵌入张量 shape: {tuple(embedded.shape)}  # [batch_size, seq_len, d_model]")
    print(f"即: batch={embedded.size(0)}, 序列长度={embedded.size(1)}, 向量维度={embedded.size(2)}")
    # 打印第一个 batch、前两个位置、前 5 维，便于观察数值尺度
    sample = embedded[0, :2, :5].detach()
    print(f"嵌入数值示例（batch0，前两 token，前 5 维）:\n{sample}")


if __name__ == "__main__":
    main()
