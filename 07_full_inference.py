# -*- coding: utf-8 -*-
"""
模块说明：07 端到端 Transformer 推理（Inference）演示（简化版）。

本文件把 Transformer 推理流程串起来，目标是让学员看到“从源句到生成目标句”的数据流动与形状变化：
1. 文本 -> token_ids（简易词表）
2. src token_ids -> src embeddings + 位置编码 -> Encoder -> memory
3. decoder 端使用 greedy decoding：
   - 从 <bos> 开始
   - 每一步把“已生成的前缀”送入 Decoder（通过 causal mask 防止看未来）
   - 计算 logits 并选取 argmax 作为下一 token
   - 直到生成 <eos> 或达到最大长度

注意：
- 本演示不包含训练过程。模型权重随机初始化，因此生成结果可能是“看起来不通顺”的 token。
- 但所有形状与 mask 的作用会被清晰打印出来，满足学习与调试需求。

运行后会打印：
- src embeddings/memory shape
- 每步 decoder 输入与输出 shape
- logits shape 与选择的 next token id / token
"""

# 本文件逻辑概览（便于把握推理流程）：
# 1）tokenize：把输入句子转为 src_ids，并把它喂给 Encoder 得到 memory
# 2）greedy decoding：从 <bos> 开始循环，构造 causal mask -> Decoder -> logits -> argmax 选 token
# 3）每一步打印 tgt_ids/dec_out/logits 的 shape，让学员直观看到“序列长度如何增长”

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_simple_vocab() -> tuple[dict[str, int], dict[int, str]]:
    """
    构造一个和前面示例风格一致的极简词表，用于端到端演示。

    为了让解码时更像真实生成任务，我们额外加入：
    - <pad>：padding id（用于 mask）
    - <unk>：未知词 id
    - <bos>：序列起始
    - <eos>：序列结束
    """
    specials = ["<pad>", "<unk>", "<bos>", "<eos>"]
    words = [
        "hello",
        "world",
        "transformer",
        "is",
        "a",
        "model",
        "goodbye",
        "i",
        "am",
    ]
    all_tokens = specials + words
    stoi = {tok: i for i, tok in enumerate(all_tokens)}
    itos = {i: tok for tok, i in stoi.items()}
    return stoi, itos


def tokenize(sentence: str, stoi: dict[str, int]) -> list[int]:
    """
    简易分词：按空格分割并转小写；未知词映射为 <unk>。
    """
    sentence_lower = sentence.lower().strip()
    raw_tokens = sentence_lower.split()
    unk_id = stoi["<unk>"]
    ids: list[int] = []
    for tok in raw_tokens:
        ids.append(stoi.get(tok, unk_id))
    return ids


def add_special_tokens_for_decoder(prefix_ids: list[int], bos_id: int) -> list[int]:
    """
    生成 decoder 初始输入：以 <bos> 开头，然后追加前缀（此处 prefix 初始为空）。
    """
    return [bos_id] + prefix_ids


class SinusoidalPositionalEncoding(nn.Module):
    """
    正余弦位置编码（与前面 02a 类似，这里复用并为端到端文件独立实现）。
    """

    def __init__(self, d_model: int, max_len: int = 256, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # [max_len, 1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float) * (-math.log(10000.0) / d_model)
        )  # [d_model/2]
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        参数 x: [B, T, d_model]
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return self.dropout(x)


def make_causal_mask(tgt_len: int, device: torch.device) -> torch.Tensor:
    """
    构造因果（下三角）mask：
    - 允许 attend 的位置为 1
    - 禁止位置为 0
    返回：
        [tgt_len, tgt_len]
    """
    return torch.tril(torch.ones(tgt_len, tgt_len, device=device, dtype=torch.int32))


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    缩放点积注意力：
    scores = (q @ k^T) / sqrt(d_k)
    scores 在 mask==0 的位置置为 -inf
    softmax 得到 attn_weights
    output = attn_weights @ v
    """
    d_k = q.size(-1)
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)  # [B,H,T,S]
    if attn_mask is not None:
        scores = scores.masked_fill(attn_mask == 0, float("-inf"))
    attn_weights = F.softmax(scores, dim=-1)
    out = torch.matmul(attn_weights, v)
    return out, attn_weights


class MultiHeadAttention(nn.Module):
    """
    多头注意力（简化版）：支持自注意力与交叉注意力。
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
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q_src: torch.Tensor,
        k_src: torch.Tensor,
        v_src: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        q_src: [B, Tq, d_model]
        k_src: [B, Ts, d_model]
        v_src: [B, Ts, d_model]
        attn_mask: 可广播到 [B,H,Tq,Ts]，mask==0 禁止 attend
        """
        b, tq, _ = q_src.shape
        _, ts, _ = k_src.shape

        # 线性投影得到 [B, T, d_model]
        q = self.w_q(q_src)
        k = self.w_k(k_src)
        v = self.w_v(v_src)

        # 拆 head：reshape -> transpose
        def split_heads(z: torch.Tensor) -> torch.Tensor:
            # [B, T, d_model] -> [B, T, H, head_dim] -> [B,H,T,head_dim]
            z = z.view(b, -1, self.num_heads, self.head_dim)
            return z.transpose(1, 2).contiguous()

        qh = split_heads(q)
        kh = split_heads(k)
        vh = split_heads(v)

        # 注意力
        out_h, attn_weights = scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
        # 拼接： [B,H,T,head_dim] -> [B,T,d_model]
        out = out_h.transpose(1, 2).contiguous().view(b, tq, self.d_model)
        out = self.w_o(out)
        return out, attn_weights


class FeedForwardNetwork(nn.Module):
    """与 05_ffn 类似的 FFN 结构（两层线性 + 激活）。"""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class EncoderLayer(nn.Module):
    """单层编码器：自注意力 + FFN，Pre-LN + 残差。"""

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.ffn = FeedForwardNetwork(d_model, dim_feedforward, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 先归一化再注意力（Pre-LN）
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, attn_mask=None)
        x = x + self.dropout(attn_out)
        # 再做 FFN
        h2 = self.norm2(x)
        ffn_out = self.ffn(h2)
        x = x + self.dropout(ffn_out)
        return x


class DecoderLayer(nn.Module):
    """单层解码器：掩码自注意力 + 交叉注意力 + FFN。"""

    def __init__(self, d_model: int, num_heads: int, dim_feedforward: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.ffn = FeedForwardNetwork(d_model, dim_feedforward, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        # 1）掩码自注意力：Q/K/V 均来自 decoder 当前序列 x
        h = self.norm1(x)
        # 将 causal_mask 从 [T,T] 扩展到 [B,H,T,T] 可广播：mask==0 禁止 attend
        b, t, _ = x.shape
        attn_mask = causal_mask.unsqueeze(0).unsqueeze(0).expand(b, self.self_attn.num_heads, t, t)
        sa_out, _ = self.self_attn(h, h, h, attn_mask=attn_mask)
        x = x + self.dropout(sa_out)

        # 2）交叉注意力：Q 来自 decoder，K/V 来自 encoder memory
        h2 = self.norm2(x)
        ca_out, _ = self.cross_attn(h2, memory, memory, attn_mask=None)
        x = x + self.dropout(ca_out)

        # 3）FFN
        h3 = self.norm3(x)
        ffn_out = self.ffn(h3)
        x = x + self.dropout(ffn_out)
        return x


class TinyTransformer(nn.Module):
    """
    极小 Transformer（用于推理演示）：
    - Encoder：1 层
    - Decoder：1 层
    - 输出头：Linear 到 vocab_size
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        dim_feedforward: int = 64,
        max_len: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads

        self.src_embed = nn.Embedding(vocab_size, d_model)
        self.tgt_embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model, max_len=max_len, dropout=dropout)

        self.encoder = EncoderLayer(d_model, num_heads, dim_feedforward, dropout=dropout)
        self.decoder = DecoderLayer(d_model, num_heads, dim_feedforward, dropout=dropout)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def encode(self, src_ids: torch.Tensor) -> torch.Tensor:
        """
        src_ids: [B, src_len]
        返回 memory: [B, src_len, d_model]
        """
        # 嵌入：将 token id 查表为向量
        src_emb = self.src_embed(src_ids) * math.sqrt(self.d_model)
        # 加位置编码：注入序列位置信息
        src_emb = self.pos_enc(src_emb)
        # 过编码器
        memory = self.encoder(src_emb)
        return memory

    def decode_step(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        bos_causal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        tgt_ids: [B, cur_len]
        memory:  [B, src_len, d_model]
        bos_causal_mask: [cur_len, cur_len]

        返回：
            dec_out: [B, cur_len, d_model]
            logits:  [B, vocab_size]（只取最后一个时间步的 logits）
        """
        # 1）decoder 输入嵌入 + 位置编码
        tgt_emb = self.tgt_embed(tgt_ids) * math.sqrt(self.d_model)
        tgt_emb = self.pos_enc(tgt_emb)

        # 2）过 decoder layer（内部会用 causal mask 防未来）
        dec_out = self.decoder(tgt_emb, memory=memory, causal_mask=bos_causal_mask)

        # 3）语言建模头：对每个位置输出 logits，这里只取最后一步用于生成下一 token
        last_hidden = dec_out[:, -1, :]  # [B, d_model]
        logits = self.lm_head(last_hidden)  # [B, vocab_size]
        return dec_out, logits


def main() -> None:
    """
    主入口：构造一个输入句子，运行端到端 greedy decoding，并打印每一步 shape。
    """
    torch.manual_seed(2026)

    stoi, itos = build_simple_vocab()
    vocab_size = len(stoi)

    pad_id = stoi["<pad>"]
    bos_id = stoi["<bos>"]
    eos_id = stoi["<eos>"]

    # 源句（encoder 输入）
    src_sentence = "hello world"
    src_token_ids = tokenize(src_sentence, stoi)

    # batch 维包装：这里 batch=1
    src_ids = torch.tensor([src_token_ids], dtype=torch.long)

    device = torch.device("cpu")
    src_ids = src_ids.to(device)

    # 构造 tiny transformer 并设置 eval（dropout=0 但更规范）
    model = TinyTransformer(
        vocab_size=vocab_size,
        d_model=32,
        num_heads=4,
        dim_feedforward=64,
        max_len=64,
        dropout=0.0,
    ).to(device)
    model.eval()

    print("=== 07_full_inference：端到端推理演示（简化版）===\n")
    print(f"src_sentence: {src_sentence}")
    print(f"src_ids shape: {tuple(src_ids.shape)}  # [B, src_len]")
    print(f"src_ids values: {src_ids[0].tolist()}\n")

    with torch.no_grad():
        # 1）Encoder
        memory = model.encode(src_ids)
        print(f"Encoder memory shape: {tuple(memory.shape)}  # [B, src_len, d_model]")
        print(f"memory 数值示例（batch0, pos0, 前 6 维）：{memory[0, 0, :6].detach().cpu().round(decimals=4).tolist()}\n")

        # 2）Greedy decoding
        max_new_tokens = 8
        generated: list[int] = []

        # decoder 初始输入是 [<bos>]
        tgt_ids = torch.tensor([[bos_id]], dtype=torch.long, device=device)

        for step in range(max_new_tokens):
            cur_len = tgt_ids.size(1)
            # 每一步都根据当前长度构造 causal mask
            causal_mask = make_causal_mask(cur_len, device=device)  # [cur_len, cur_len]

            # decode_step 会返回 dec_out（所有位置）与 logits（只取最后）
            dec_out, logits = model.decode_step(
                tgt_ids=tgt_ids,
                memory=memory,
                bos_causal_mask=causal_mask,
            )

            # 打印形状信息
            print(f"--- 解码步 step={step} ---")
            print(f"tgt_ids shape: {tuple(tgt_ids.shape)}  # [B, cur_len]")
            print(f"dec_out shape: {tuple(dec_out.shape)}  # [B, cur_len, d_model]")
            print(f"logits shape: {tuple(logits.shape)}  # [B, vocab_size]")

            # argmax 选择下一 token
            next_id = int(torch.argmax(logits, dim=-1).item())
            next_token = itos[next_id]
            print(f"选择 next_id={next_id}, next_token={next_token}")

            generated.append(next_id)
            # 更新 tgt_ids：把 next token 追加到 decoder 输入末尾
            tgt_ids = torch.cat([tgt_ids, torch.tensor([[next_id]], device=device)], dim=1)

            # 若生成了 <eos> 则停止
            if next_id == eos_id:
                print("生成到 <eos>，停止解码。")
                break

        # 输出最终生成结果
        decoded_tokens = [itos[i] for i in generated]
        print("\n=== 生成结果（随机权重，主要看流程与 shape）===\n")
        print(f"generated token ids: {generated}")
        print(f"decoded tokens: {decoded_tokens}")


if __name__ == "__main__":
    main()

