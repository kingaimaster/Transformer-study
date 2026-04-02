# Transformer 架构拆解（教学项目）

## 项目简介

本项目面向初学者，用纯 Python 与 PyTorch 从零搭建 Transformer 的核心组件。每个脚本对应一个独立主题，运行后会打印关键张量的形状（Shape）与简短数值示例，便于直观理解数据在模块间的流转与维度变化。

## 环境要求

- Python 3.9 或更高版本
- 已安装 PyTorch、NumPy（见 `requirements.txt`）

## 安装步骤

### 使用 Conda（示例：环境名 `pytorch`）

```bash
conda activate pytorch
cd /path/to/Transformer-study
pip install -r requirements.txt
```

### 使用 venv

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 推荐学习顺序

建议按下面的顺序阅读与运行（便于概念先后衔接）。说明：
- `03_attention_mechanisms.py` 是“合并版示例”，如果学员已完成拆分版（`03a`+`03b`），可跳过它，仅当复习参考。
- 每个脚本均独立可运行，运行后会打印核心张量的 shape 与少量数值。

1. **00_motivation.py**
   为什么需要 Transformer，以及自注意力直觉（用可解释的 attention 矩阵建立直觉）

2. **01_tokenizer_and_embedding.py**
   词汇表、将句子转为索引、`nn.Embedding` 得到密集向量。理解「离散 token」到「连续向量」的第一步。

3. **02a_positional_encoding_sinusoidal.py**
   正余弦绝对位置编码，与词嵌入相加。理解「位置信息如何注入序列」的经典做法。

4. **02b_positional_encoding_rope.py**
   旋转位置编码（RoPE），在特征空间施加旋转。对比其与正余弦编码在「绝对/相对位置」上的差异。

5. **03a_attention_single.py**
   拆分版：纯 NumPy 手推单头 Scaled Dot-Product Attention（逐步计算 Q/K/V、scores、softmax、加权输出）

6. **03b_attention_multi.py**
   拆分版：多头注意力（PyTorch 实现），重点理解头的拆分 reshape/transpose 与拼接回去

7. **04_normalization_and_residual.py**
   归一化（LayerNorm）、残差连接（Add & Norm）以及为何 Transformer 通常用 LayerNorm

8. **05_ffn.py**
   拆分版：前馈网络（FFN）结构与维度变化（d_model -> dim_feedforward -> d_model）

9. **05_encoder.py**
   编码器层（自注意力 + 前馈 + 残差与归一化）与多层堆叠

10. **06_mask.py**
   拆分版：Padding Mask + Causal Mask（演示 mask 对 attention 权重的影响）

11. **06_decoder.py**
   解码器：带掩码的自注意力、交叉注意力（关注编码器输出）、前馈网络与生成时的形状变化

（可选参考）
- `03_attention_mechanisms.py`：单头与多头注意力的“合并版”实现（若你希望快速对照拆分版，可以运行它）

12. **07_full_inference.py**
    端到端推理演示（Greedy decoding：从输入句子生成输出 token，打印每步形状）

## 如何运行

在项目根目录下，对每个脚本执行：

```bash
python 00_motivation.py
python 01_tokenizer_and_embedding.py
python 02a_positional_encoding_sinusoidal.py
python 02b_positional_encoding_rope.py
python 03a_attention_single.py
python 03b_attention_multi.py
# 可选：合并版注意力实现，用于快速对照拆分版
# python 03_attention_mechanisms.py
python 04_normalization_and_residual.py
python 05_ffn.py
python 05_encoder.py
python 06_mask.py
python 06_decoder.py
python 07_full_inference.py
```

每个脚本均包含 `if __name__ == "__main__":` 演示入口，无需额外参数即可运行。

## 说明

- 教学目的下部分实现做了简化（如极小词表、短序列），重点在于形状与数据流清晰。
- 若需对照论文，请以 Vaswani 等《Attention Is All You Need》及 RoPE 相关文献为准。
