# CS336 作业 1（基础）：从零构建 Transformer 语言模型

版本：1.0.6  
CS336 助教组  
2025 年春季

> 说明：这是对 `cs336_spring2025_assignment1_basics.pdf` 的中文手工翻译版（Markdown）。为便于阅读，公式与代码片段尽量保持原意与原符号。

## 1. 作业概览

在这份作业中，你将从零实现训练标准 Transformer 语言模型（LM）所需的核心组件，并完成一系列训练与实验。

### 1.1 你将实现什么

1. Byte-Pair Encoding（BPE）分词器（见第 2 节）
2. Transformer 语言模型（见第 3 节）
3. 交叉熵损失函数与 AdamW 优化器（见第 4 节）
4. 训练循环（含模型与优化器状态保存/恢复，见第 5 节）

### 1.2 你将运行什么

1. 在 TinyStories 上训练 BPE 分词器
2. 用训练好的分词器将数据集编码为整数 token 序列
3. 在 TinyStories 上训练 Transformer LM
4. 用训练好的模型生成文本并评估困惑度（perplexity）
5. 在 OpenWebText 上训练并向排行榜提交结果

### 1.3 允许使用什么

本作业强调“从零构建”。`torch.nn`、`torch.nn.functional`、`torch.optim` 中除以下内容外**不得**直接使用：

- `torch.nn.Parameter`
- `torch.nn` 的容器类（如 `Module`、`ModuleList`、`Sequential` 等）
- `torch.optim.Optimizer` 基类

其余 PyTorch 定义可用。如不确定某函数/类是否可用，可在课程 Slack 询问。原则是：不要破坏“从零实现”的作业目标。

### 1.4 关于 AI 工具

允许使用 ChatGPT 等 LLM 询问低层编程问题或高层概念问题，但**禁止**直接让其代做作业。

建议在完成作业时关闭 IDE 的 AI 自动补全（例如 Cursor Tab、GitHub Copilot）；普通非 AI 补全（如函数名补全）可以使用。

### 1.5 代码结构

代码与讲义仓库：`github.com/stanford-cs336/assignment1-basics`

请先 `git clone`；课程如有更新请 `git pull`。

1. `cs336_basics/*`：你编写核心实现的目录（从零写）
2. `adapters.py`：测试适配层。每个功能点通过 adapter 调用你的代码。注意这里应是胶水代码，不应放实质逻辑
3. `test_*.py`：必须通过的测试，请不要修改

### 1.6 提交方式

提交到 Gradescope：

- `writeup.pdf`：书面题答案（建议排版）
- `code.zip`：你编写的代码

排行榜提交：向 `github.com/stanford-cs336/assignment1-basics-leaderboard` 提 PR（细节见该仓库 `README.md`）。

### 1.7 数据集来源

本作业使用两个预处理数据集：TinyStories 与 OpenWebText。两者均为大型纯文本文件。

- 课程机器：可在非 head 节点的 `/data` 找到
- 本地环境：按仓库 `README.md` 命令下载

### 1.8 低资源提示（通用）

讲义中蓝色框“Low-Resource/Downscaling Tip”会给出在低算力下的建议（如缩小数据、缩小模型、CPU/Mac GPU 运行）。

### 1.9 Apple Silicon / CPU 提示

课程参考实现在 Apple M3 Max（36GB RAM）上：

- MPS（Metal GPU）下约 5 分钟可训练出较流畅小模型
- CPU 下约 30 分钟

后文会继续说明 CPU/MPS 需要改哪些设置。

---

## 2. Byte-Pair Encoding（BPE）分词器

本部分实现**字节级** BPE 分词器：把任意 Unicode 字符串表示为字节序列，在字节序列上训练 BPE；后续把文本编码成整数 token 供语言模型使用。

### 2.1 Unicode 标准

Unicode 将字符映射到整数码点。Unicode 16.0（2024 年 9 月）定义了 154,998 个字符，覆盖 168 个书写系统。

Python 中：

- `ord(char)`：字符 -> 码点
- `chr(codepoint)`：码点 -> 字符

#### Problem `unicode1`（1 分）

(a) `chr(0)` 返回哪个 Unicode 字符？  
Deliverable：一句话。

(b) 该字符的字符串表示（`__repr__()`）与打印表示有何区别？  
Deliverable：一句话。

(c) 当该字符出现在文本中会发生什么？建议在解释器试验：

```python
chr(0)
print(chr(0))
"this is a test" + chr(0) + "string"
print("this is a test" + chr(0) + "string")
```

Deliverable：一句话。

### 2.2 Unicode 编码

直接在 Unicode 码点上训练分词器并不现实：词表过大（约 15 万）且稀疏。更实际做法是先将字符编码为字节序列（UTF-8 / UTF-16 / UTF-32）。互联网中 UTF-8 占主导（>98% 网页）。

Python 常用：

- `s.encode("utf-8")`：字符串 -> UTF-8 字节串
- `list(bytes_obj)`：查看每个字节（0~255）
- `bytes_obj.decode("utf-8")`：字节串 -> 字符串

将码点序列映射为 0~255 的字节序列后，词表固定为 256 个字节，处理更简单，也避免 OOV（任意文本都可表示为字节）。

#### Problem `unicode2`（3 分）

(a) 为什么分词器更倾向在 UTF-8 字节上训练，而不是 UTF-16/UTF-32？可比较不同输入下三种编码输出。  
Deliverable：1~2 句话。

(b) 下列函数意图把 UTF-8 字节串还原为字符串，但它是错误的。为什么？给出会出错的输入样例。

```python
def decode_utf8_bytes_to_str_wrong(bytestring: bytes):
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
```

Deliverable：给出一个导致错误输出的输入字节串，并用一句话解释原因。

(c) 给出一个**两字节**序列，它不能解码为任何 Unicode 字符。  
Deliverable：样例 + 一句话解释。

### 2.3 子词分词（Subword Tokenization）

字节级分词虽无 OOV，但序列会很长，训练更慢，长期依赖更难学。子词分词是词级与字节级之间的折中：用更大词表换更短序列。

BPE（Gage, 1994；Sennrich et al., 2016）通过反复合并最高频字节对来构建子词词表。出现足够频繁的词/片段会被压缩为单 token。

本作业实现**字节级 BPE**：词表项是单字节或多字节合并结果，兼顾 OOV 处理与序列长度。

### 2.4 BPE 训练流程

BPE 训练主要三步：

1. **词表初始化**：字节到 ID 的一一映射，初始词表大小 256
2. **预分词（pre-tokenization）**：先把语料粗粒度切分，再统计局部相邻字节对频率
3. **计算 merge**：迭代选择最高频字节对合并，并加入词表

#### 2.4.1 预分词细节

- 直接在全语料跨边界合并代价高，且易产生只在标点上有差异的重复 token
- 本作业采用 GPT-2 同款 regex 预分词（而非仅按空格切分）
- 实现中建议 `re.finditer`，避免一次性存下所有 pre-token

预分词正则（原文）：

```python
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
```

#### 2.4.2 merge 规则

- 统计 pre-token 内部相邻字节对频次（不跨 pre-token 边界）
- 选最高频 pair `(A, B)` 合并成新 token `AB`
- 若频次并列，按**字典序更大** pair 打破平局（确定性）

#### 2.4.3 特殊 token

像 `<|endoftext|>` 这种边界标记应始终作为单 token，不可被拆分。它们必须加入词表并分配固定 ID。

#### Example `bpe_example`（BPE 训练示例）

给定语料：

```text
low low low low low
lower lower widest widest widest
newest newest newest newest newest newest
```

并包含特殊 token `<|endoftext|>`。

- 初始词表：`<|endoftext|>` + 256 字节
- 预分词（简化为空格切分）计数：`{low: 5, lower: 2, widest: 3, newest: 6}`
- 反复 merge（示例中给出完整序列）
- 若只取前 6 次 merge，`newest` 可编码为 `[ne, west]`

### 2.5 BPE 训练实验

在 TinyStories 上训练字节级 BPE。

#### 工程建议

- **并行预分词**：可用 `multiprocessing`，按特殊 token 边界切 chunk
- 可直接使用：`cs336_basics/pretokenization_example.py` 中给的切分思路
- 预分词前先按特殊 token 拆分文本，确保 merge 不跨文档边界
- merge 阶段可缓存并增量更新 pair 计数，避免每轮全量重扫

#### 低资源提示

- 用 `cProfile` / `scalene` 找瓶颈
- 先在小“debug 数据集”上优化再扩展到全量

#### Problem `train_bpe`（15 分）

实现函数：输入文本路径，训练字节级 BPE。

输入参数（至少）：

- `input_path: str`
- `vocab_size: int`
- `special_tokens: list[str]`

返回：

- `vocab: dict[int, bytes]`
- `merges: list[tuple[bytes, bytes]]`（按创建顺序）

测试：先实现 `adapters.run_train_bpe`，再跑：

```bash
uv run pytest tests/test_train_bpe.py
```

可选高阶：关键路径用 C++/Rust 加速（注意构建与内存拷贝开销、regex 支持与性能）。

#### Problem `train_bpe_tinystories`（2 分）

(a) 在 TinyStories 上训练 `vocab_size=10_000`，加入 `<|endoftext|>`。序列化词表与 merge，报告训练时长、内存、最长 token 及合理性。  
资源要求：`<=30` 分钟（无 GPU），`<=30GB RAM`。  
Deliverable：1~2 句话。

(b) 对训练代码做 profile，哪里最耗时？  
Deliverable：1~2 句话。

#### Problem `train_bpe_expts_owt`（2 分）

(a) 在 OpenWebText 上训练 `vocab_size=32_000`，序列化结果，报告最长 token 及合理性。  
资源要求：`<=12` 小时（无 GPU），`<=100GB RAM`。  
Deliverable：1~2 句话。

(b) 比较 TinyStories 与 OWT 上训练出来的 tokenizer。  
Deliverable：1~2 句话。

### 2.6 BPE 编码与解码

你在上一节拿到了 `vocab + merges`，本节实现可加载这些对象的 Tokenizer。

#### 2.6.1 编码

步骤：

1. 预分词，并将每个 pre-token 转为 UTF-8 字节序列
2. 按训练时 merge 创建顺序依次应用合并
3. 将最终字节 token 映射为 ID

要求：

- 支持用户定义特殊 token（编码时应整体保留）
- 支持内存友好的流式编码，避免大文件一次性载入

#### Example `bpe_encoding`

原文给出 `'the cat ate'` 的完整编码演示：先预分词成 `['the', ' cat', ' ate']`，再按 merge 逐步压缩并映射 ID，最终得到整数序列。

#### 2.6.2 解码

解码流程：ID -> 字节串 -> 拼接 -> UTF-8 解码。

若输入 ID 序列无法构成合法 Unicode，则用替换字符 `U+FFFD`（`bytes.decode(errors='replace')`）处理坏字节。

#### Problem `tokenizer`（15 分）

实现 `Tokenizer` 类，支持：

- `__init__(vocab, merges, special_tokens=None)`
- `from_files(vocab_filepath, merges_filepath, special_tokens=None)`
- `encode(text: str) -> list[int]`
- `encode_iterable(iterable: Iterable[str]) -> Iterator[int]`（懒加载，面向大文件）
- `decode(ids: list[int]) -> str`

测试：实现 `adapters.get_tokenizer`，运行：

```bash
uv run pytest tests/test_tokenizer.py
```

### 2.7 分词实验

#### Problem `tokenizer_experiments`（4 分）

(a) 从 TinyStories 与 OWT 各采样 10 篇文档，用已训练 tokenizer（10K 与 32K）编码并比较压缩率（bytes/token）。  
Deliverable：1~2 句话。

(b) 用 TinyStories tokenizer 编码 OWT 样本会怎样？比较压缩率或做定性分析。  
Deliverable：1~2 句话。

(c) 估计 tokenizer 吞吐（如 bytes/s），估算分词 Pile（825GB）要多久。  
Deliverable：1~2 句话。

(d) 用对应 tokenizer 编码训练集与验证集，建议存为 `np.uint16`。为什么 `uint16` 合适？  
Deliverable：1~2 句话。
---

## 3. Transformer 语言模型架构

语言模型输入为 token ID 张量 `shape=(batch_size, sequence_length)`，输出为对“下一个 token”的分布 `shape=(batch_size, sequence_length, vocab_size)`。

训练时，用这些 next-token 分布与真实下一个 token 计算交叉熵损失。推理/生成时，取最后一个时间步的分布采样下一个 token，再拼回输入继续迭代。

### 3.1 Transformer LM 总体结构

给定 token ID 序列：

1. 先经过输入 embedding 得到稠密向量
2. 通过 `num_layers` 个 Transformer block
3. 经输出线性层（LM head）得到 next-token logits

#### 3.1.1 Token Embedding

embedding 层输入整数张量 `(B, T)`，输出 `(B, T, d_model)`。

#### 3.1.2 Pre-norm Transformer Block

每个 block 输入/输出均为 `(B, T, d_model)`，包含：

- 自注意力聚合序列信息
- 前馈网络做非线性变换

### 3.2 输出归一化与输出层

本作业采用 pre-norm 结构（详见 3.5），因此在最后一个 block 后需再做一次层归一化，再经过线性层映射到词表 logits。

### 3.3 备注：Batching、Einsum 与高效计算

在 Transformer 中，很多计算本质上是“同一种算子在多个 batch-like 维度上重复应用”。典型场景包括：

- batch 内每个样本执行同样的前向计算
- 序列维上逐位置执行同样操作（如 RMSNorm、FFN）
- 多头注意力中每个 head 独立执行注意力

工程上我们希望写法既高效又可读。PyTorch 对前导 batch-like 维的广播/批处理支持很强，但如果只用 `view/reshape/transpose` 组织张量，代码会很快变得难读且容易出错。作业推荐使用 `einsum`（如 `einops.einsum` 或 `einx.dot`）与 `rearrange` 表达“维度重排 + 张量收缩”，可读性通常更好。

下面是讲义中的三个例子（保留原意并翻译注释）。

**Example `einstein_example1`：用 `einops.einsum` 做批量矩阵乘法**

```python
import torch
from einops import rearrange, einsum

# 基础写法
Y = D @ A.T

# Einsum 写法（更自解释）
Y = einsum(D, A, "batch sequence d_in, d_out d_in -> batch sequence d_out")

# 支持 D 有任意前导 batch-like 维
Y = einsum(D, A, "... d_in, d_out d_in -> ... d_out")
```

**Example `einstein_example2`：用 `rearrange` / `einsum` 表达广播**

```python
images = torch.randn(64, 128, 128, 3)   # (batch, height, width, channel)
dim_by = torch.linspace(start=0.0, end=1.0, steps=10)

# 分步写法
dim_value = rearrange(dim_by, "dim_value -> 1 dim_value 1 1 1")
images_rearr = rearrange(images, "b height width channel -> b 1 height width channel")
dimmed_images = images_rearr * dim_value

# 一步 einsum
dimmed_images = einsum(
    images, dim_by,
    "batch height width channel, dim_value -> batch dim_value height width channel",
)
```

**Example `einstein_example3`：像素维线性混合**

```python
channels_last = torch.randn(64, 32, 32, 3)  # (batch, height, width, channel)
B = torch.randn(32 * 32, 32 * 32)

# 传统写法：view + transpose
channels_last_flat = channels_last.view(
    -1, channels_last.size(1) * channels_last.size(2), channels_last.size(3)
)
channels_first_flat = channels_last_flat.transpose(1, 2)
channels_first_flat_transformed = channels_first_flat @ B.T
channels_last_flat_transformed = channels_first_flat_transformed.transpose(1, 2)
channels_last_transformed = channels_last_flat_transformed.view(*channels_last.shape)

# einops 写法
height = width = 32
channels_first = rearrange(
    channels_last, "batch height width channel -> batch channel (height width)"
)
channels_first_transformed = einsum(
    channels_first, B,
    "batch channel pixel_in, pixel_out pixel_in -> batch channel pixel_out"
)
channels_last_transformed = rearrange(
    channels_first_transformed,
    "batch channel (height width) -> batch height width channel",
    height=height, width=width
)
```

核心结论：`einsum` 不仅表达能力强，也能把“文档”写进代码本身（输入/输出维度关系直接出现在字符串里），后续调试和维护成本明显更低。

### 3.3.1 数学记号与内存布局

很多 ML 论文采用行向量记号，与 NumPy/PyTorch 的 row-major 内存布局较贴合。行向量写法下线性变换常写作：

\[
y = xW^\top
\]

其中 `W in R^{d_out x d_in}`、`x in R^{1 x d_in}`。

而线性代数课本更常见列向量记号：

\[
y = Wx
\]

其中 `x in R^{d_in}`。本作业推导层面使用列向量记号（更方便跟公式），但工程实现若使用普通矩阵乘法要注意与 PyTorch 的张量布局和转置方向对齐。若使用 `einsum`，这类“记号/实现不一致”问题会少很多。

### 3.4 基础模块：Linear 与 Embedding

#### 3.4.1 参数初始化

本作业建议（近似）初始化：

- Linear 权重：截断正态，`N(0, 2/(d_in+d_out))`，截断区间 `[-3σ, 3σ]`
- Embedding：截断正态，`N(0, 1)`，截断区间 `[-3, 3]`
- RMSNorm 缩放参数：初始化为 `1`

建议使用 `torch.nn.init.trunc_normal_`。

#### 3.4.2 Linear 模块

实现无 bias 线性层（遵循现代 LLM 常见做法）：

\[
y = W x
\]

##### Problem `linear`（1 分）

实现继承 `torch.nn.Module` 的 `Linear`：

- `__init__(in_features, out_features, device=None, dtype=None)`
- `forward(x)`

要求：

- 正确继承并调用父类构造
- 参数以 `W`（非 `W^T`）存储，置于 `nn.Parameter`
- 不使用 `nn.Linear` / `nn.functional.linear`
- 使用给定初始化策略

测试：实现 `adapters.run_linear` 后运行：

```bash
uv run pytest -k test_linear
```

#### 3.4.3 Embedding 模块

实现自定义 `Embedding`（不使用 `nn.Embedding`）：

- embedding 矩阵 shape `(vocab_size, d_model)`
- 输入 token IDs `shape=(B, T)`，输出 `shape=(B, T, d_model)`

##### Problem `embedding`（1 分）

实现接口：

- `__init__(num_embeddings, embedding_dim, device=None, dtype=None)`
- `forward(token_ids)`

要求：

- 继承 `nn.Module`
- 参数放入 `nn.Parameter`
- `d_model` 作为最后一维
- 不使用 `nn.Embedding` / `nn.functional.embedding`
- 使用给定初始化策略

测试：实现 `adapters.run_embedding` 后运行：

```bash
uv run pytest -k test_embedding
```

### 3.5 Pre-norm Transformer Block

每个 block 有两个子层：

1. 多头自注意力
2. 逐位置前馈网络

与原始 post-norm 不同，pre-norm 把归一化放在每个子层输入端，并在整体末端再加一次归一化。该结构在现代 LLM 中更常见，训练更稳定。

### 3.5.1 RMSNorm

采用 RMSNorm（非标准 LayerNorm）：

\[
\mathrm{RMSNorm}(a_i)=\frac{a_i}{\mathrm{RMS}(a)}g_i,
\quad
\mathrm{RMS}(a)=\sqrt{\frac{1}{d_{model}}\sum_i a_i^2 + \epsilon}
\]

实现时建议先上转到 `float32` 再计算，最后转回原 dtype。

##### Problem `rmsnorm`（1 分）

实现 `RMSNorm` 模块：

- `__init__(d_model, eps=1e-5, device=None, dtype=None)`
- `forward(x)`，输入/输出 shape 均 `(B, T, d_model)`

测试：实现 `adapters.run_rmsnorm` 后运行：

```bash
uv run pytest -k test_rmsnorm
```

### 3.5.2 Position-wise Feed-Forward（SwiGLU）

原始 Transformer 使用 ReLU 两层 MLP；现代 LLM 常用带门控的 SwiGLU：

- `SiLU(x)=x·sigmoid(x)`
- `FFN(x)=W2(SiLU(W1x) ⊙ W3x)`

其中常用 `d_ff≈8/3·d_model`（并取 64 的倍数以更好利用硬件）。

##### Problem `positionwise_feedforward`（2 分）

实现 SwiGLU 前馈网络；可直接使用 `torch.sigmoid`（数值稳定）。

要求：

- `d_ff ≈ 8/3 * d_model`
- `d_ff` 为 64 的倍数

测试：实现 `adapters.run_swiglu` 后运行：

```bash
uv run pytest -k test_swiglu
```

### 3.5.3 相对位置编码 RoPE

实现 Rotary Position Embedding（RoPE）：对 query/key 的二维子块按位置相关角度旋转。

- 只对 `q/k` 应用，不对 `v` 应用
- 可预计算 `sin/cos` 并缓存为 buffer（`register_buffer(persistent=False)`）
- 无可学习参数

##### Problem `rope`（2 分）

实现 `RotaryPositionalEmbedding`：

- `__init__(theta, d_k, max_seq_len, device=None)`
- `forward(x, token_positions)`

要求：

- 支持任意数量 batch-like 前导维
- `x` 形状 `(..., seq_len, d_k)`
- `token_positions` 形状 `(..., seq_len)`

测试：实现 `adapters.run_rope` 后运行：

```bash
uv run pytest -k test_rope
```

### 3.5.4 Scaled Dot-Product Attention

先实现稳定 softmax：

\[
\mathrm{softmax}(v)_i = \frac{e^{v_i}}{\sum_j e^{v_j}}
\]

为防溢出，应先减去该维最大值。

Attention 定义：

\[
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{Q^\top K}{\sqrt{d_k}}\right)V
\]

支持 mask：`True` 表示可见，`False` 表示不可见（对应 pre-softmax 位置加 `-inf`）。

##### Problem `softmax`（1 分）

实现指定维度 softmax，输出同 shape，且该维归一化。必须做“减最大值”稳定化。

测试：实现 `adapters.run_softmax` 后运行：

```bash
uv run pytest -k test_softmax_matches_pytorch
```

##### Problem `scaled_dot_product_attention`（5 分）

实现 scaled dot-product attention：

- `q/k` 形状：`(batch_size, ..., seq_len, d_k)`
- `v` 形状：`(batch_size, ..., seq_len, d_v)`
- 支持可选 mask：`shape=(seq_len, seq_len)`
- `False` 位置注意力概率必须为 0，`True` 位置归一化和为 1

测试：实现 `adapters.run_scaled_dot_product_attention` 后运行：

```bash
uv run pytest -k test_scaled_dot_product_attention
uv run pytest -k test_4d_scaled_dot_product_attention
```

### 3.5.5 因果多头自注意力

实现 Vaswani 多头注意力并用于 self-attention：

\[
\mathrm{MultiHeadSelfAttention}(x)=W_O\,\mathrm{MultiHead}(W_Qx, W_Kx, W_Vx)
\]

要求：

- `d_k=d_v=d_model/num_heads`
- 使用**因果 mask**，禁止看未来 token
- RoPE 作用于 `q/k`，且 head 维可视为 batch-like 维度独立处理

##### Problem `multihead_self_attention`（5 分）

实现 `torch.nn.Module` 版本因果多头自注意力。

测试：实现 `adapters.run_multihead_self_attention` 后运行：

```bash
uv run pytest -k test_multihead_self_attention
```

### 3.6 完整 Transformer LM

先拼 block，再拼完整 LM。

block 的第一子层应实现：

\[
y = x + \mathrm{MultiHeadSelfAttention}(\mathrm{RMSNorm}(x))
\]

#### Problem `transformer_block`（3 分）

实现 pre-norm Transformer block，至少包含参数：

- `d_model`
- `num_heads`
- `d_ff`

测试：实现 `adapters.run_transformer_block` 后运行：

```bash
uv run pytest -k test_transformer_block
```

Deliverable：通过测试的 block 代码。

#### Problem `transformer_lm`（3 分）

实现完整 Transformer LM，至少还需参数：

- `vocab_size`
- `context_length`
- `num_layers`

测试：实现 `adapters.run_transformer_lm` 后运行：

```bash
uv run pytest -k test_transformer_lm
```

Deliverable：通过测试的 Transformer LM 模块。

#### Problem `transformer_accounting`（5 分）

做参数量、显存、FLOPs 核算：

(a) GPT-2 XL 配置下（给定 `vocab_size/context_length/num_layers/d_model/num_heads/d_ff`），求可训练参数总数及 float32 存储所需内存。  
Deliverable：1~2 句话。

(b) 列出一次前向传播中所有关键矩阵乘法及总 FLOPs（输入长度为 `context_length`）。  
Deliverable：矩阵乘列表 + 总 FLOPs。

(c) 哪些模块最耗 FLOPs？  
Deliverable：1~2 句话。

(d) 对 GPT-2 small / medium / large 重复分析。随模型变大，各组件 FLOPs 占比如何变化？  
Deliverable：各模型分解比例 + 1~2 句说明。

(e) GPT-2 XL 的 context length 增大到 16384 后，总 FLOPs 与各组件相对贡献如何变化？  
Deliverable：1~2 句话。

---

## 4. 训练 Transformer LM

你已经有了数据预处理（tokenizer）和模型（Transformer），现在需要补齐训练基础设施：

- 损失函数（cross-entropy）
- 优化器（AdamW）
- 训练循环（数据加载、checkpoint、调度等）

### 4.1 交叉熵损失

对长度 `m+1` 的序列，定义标准负对数似然：

\[
\ell(\theta;D)=\frac{1}{|D|m}\sum_{x\in D}\sum_{i=1}^m -\log p_\theta(x_{i+1}|x_{1:i})
\]

logits `o_i` 对应的 next-token 概率：

\[
p(x_{i+1}|x_{1:i})=\mathrm{softmax}(o_i)[x_{i+1}]
\]

实现时同样要注意数值稳定。

#### Problem `cross_entropy`

实现函数计算交叉熵：

- 输入 logits 与 targets
- 做“减最大值”稳定化
- 尽量约掉 `log/exp`
- 支持额外 batch-like 维并返回 batch 平均

测试：实现 `adapters.run_cross_entropy` 后运行：

```bash
uv run pytest -k test_cross_entropy
```

#### Perplexity

若某序列每步损失为 `ℓ1...ℓm`，则：

\[
\mathrm{perplexity}=\exp\left(\frac{1}{m}\sum_{i=1}^m \ell_i\right)
\]

### 4.2 SGD 优化器

SGD 更新：

\[
\theta_{t+1}=\theta_t-\alpha_t \nabla L(\theta_t;B_t)
\]

其中 `B_t` 是从训练集采样的 mini-batch，`alpha_t` 是学习率。随后讲义先用 SGD 讲清楚 PyTorch 优化器 API，再引入 AdamW。

#### 4.2.1 在 PyTorch 中实现 SGD（讲义示例解读）

自定义优化器通常继承 `torch.optim.Optimizer`，并实现两个核心方法：

- `__init__(self, params, ...)`：接收参数或参数组，记录默认超参
- `step(self, closure=None)`：读取参数梯度并原地更新参数

讲义示例实现的是“学习率随步数衰减”的 SGD：

\[
\theta_{t+1} = \theta_t - \frac{\alpha}{\sqrt{t+1}}\nabla L(\theta_t; B_t)
\]

对应代码（保留原意）：

```python
from collections.abc import Callable, Iterable
from typing import Optional
import math
import torch

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                t = state.get("t", 0)
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad
                state["t"] = t + 1
        return loss
```

讲义强调的 API 细节：

- `self.param_groups` 支持不同参数组设置不同超参
- `self.state[p]` 是每个参数 `p` 对应的状态字典（可放动量、步数等）
- `closure` 是可选回调；本作业优化器一般不依赖它，但按 API 兼容可保留

一个最小训练循环示例（讲义给出的 toy case）：

```python
weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
opt = SGD([weights], lr=1)
for t in range(100):
    opt.zero_grad()
    loss = (weights**2).mean()
    print(loss.cpu().item())
    loss.backward()
    opt.step()
```

这也对应了后面完整训练脚本的通用模式：`zero_grad -> forward/loss -> backward -> step`。

#### Problem `learning_rate_tuning`（1 分）

在示例 SGD toy case 中把学习率改为 `1e1 / 1e2 / 1e3` 各跑 10 步，观察 loss：更快下降、变慢还是发散。

Deliverable：1~2 句话。

### 4.3 AdamW

实现 Loshchilov & Hutter (2019) 的 AdamW（与梯度更新解耦的 weight decay）。

特点：

- 为每个参数维护一阶/二阶矩状态
- 更稳定，但需要额外状态内存
- 常见超参：`(β1, β2)=(0.9, 0.999)`；大模型也常见 `(0.9, 0.95)`

#### Problem `adamw`（2 分）

实现 `torch.optim.Optimizer` 子类版本 AdamW，`__init__` 接收 `α, β, ϵ, λ`，并用 `self.state` 管理参数状态。

测试：实现 `adapters.get_adamw_cls` 后运行：

```bash
uv run pytest -k test_adamw
```

#### Problem `adamwAccounting`（2 分）

假设全部 tensor 用 float32：

(a) 推导 AdamW 训练峰值内存，分解为参数、激活、梯度、优化器状态（以模型超参和 `batch_size` 表示）。`d_ff=4*d_model`。  
Deliverable：各项代数表达式 + 总和。

(b) 代入 GPT-2 XL，写成 `a*batch_size + b` 并给出 80GB 内可容纳的最大 batch size。  
Deliverable：`a,b` 数值 + 最大 batch。

(c) 一步 AdamW 需要多少 FLOPs？  
Deliverable：代数表达式 + 简要说明。

(d) MFU 定义：实际吞吐相对硬件峰值 FLOPs 吞吐。A100 float32 峰值约 19.5 TFLOP/s。若 MFU=50%，单卡 A100、batch=1024 训练 GPT-2 XL 共 400K 步需多久？（假设反向 FLOPs 为前向 2 倍）  
Deliverable：训练天数 + 简要说明。

### 4.4 学习率调度

Transformer 常用先 warmup、再衰减。作业要求实现 LLaMA 风格 cosine annealing。

输入参数：

- 当前步 `t`
- `α_max`
- `α_min`
- warmup 步数 `T_w`
- cosine 衰减结束步 `T_c`

分段定义：

1. `t < T_w`：线性 warmup
2. `T_w <= t <= T_c`：cosine 衰减
3. `t > T_c`：保持 `α_min`

#### Problem `learning_rate_schedule`

实现该调度函数，并实现 `adapters.get_lr_cosine_schedule`。测试：

```bash
uv run pytest -k test_get_lr_cosine_schedule
```

### 4.5 梯度裁剪（Gradient Clipping）

若全局梯度 `g` 的 L2 范数大于阈值 `M`，按比例缩小：

\[
g \leftarrow g \cdot \frac{M}{\|g\|_2 + \epsilon},\quad \epsilon=10^{-6}
\]

#### Problem `gradient_clipping`（1 分）

实现就地裁剪函数（输入参数列表 + 最大 L2 范数）。

测试：实现 `adapters.run_gradient_clipping` 后运行：

```bash
uv run pytest -k test_gradient_clipping
```
---

## 5. 训练循环

现在把已实现组件（分词数据、模型、优化器）整合起来。

### 5.1 数据加载（Data Loader）

将 token 化后的一维序列 `x=(x1,...,xn)` 视为训练源。常见做法是把多个文档拼接为一个长序列，并在文档间插入 `<|endoftext|>`。

Data loader 需输出批次：

- 输入 `shape=(B, m)`
- 目标 next-token `shape=(B, m)`

例如 `B=1,m=3` 时，一种样本可为 `([x2,x3,x4], [x3,x4,x5])`。

优势：

- 任意起点都可采样（简单）
- 固定长度不需 padding（更高效）
- 可结合 mmap 支持超大数据

#### Problem `data_loading`（2 分）

实现函数：输入 `numpy` token 数组、`batch_size`、`context_length`、设备字符串（如 `cpu` / `cuda:0`），返回输入与目标两个张量，均为 `(batch_size, context_length)` 并放在指定设备上。

测试：实现 `adapters.run_get_batch` 后运行：

```bash
uv run pytest -k test_get_batch
```

#### 低资源提示（CPU / Apple Silicon）

- CPU 设备字符串：`cpu`
- Apple Silicon：`mps`

大数据建议：

- 用 `np.memmap` 或 `np.load(..., mmap_mode='r')` 按需加载
- 指定正确 dtype
- 抽样前可先检查数据是否在合理词表范围内

### 5.2 Checkpoint

checkpoint 应至少包含：

- 模型参数状态
- 优化器状态（如 AdamW 一二阶矩）
- 当前迭代步数（用于恢复学习率调度与训练位置）

PyTorch 接口：

- `state_dict()` / `load_state_dict()`
- `torch.save` / `torch.load`

#### Problem `checkpointing`（1 分）

实现：

- `save_checkpoint(model, optimizer, iteration, out)`
- `load_checkpoint(src, model, optimizer) -> iteration`

测试：实现 `adapters.run_save_checkpoint` / `adapters.run_load_checkpoint` 后运行：

```bash
uv run pytest -k test_checkpointing
```

### 5.3 主训练脚本

#### Problem `training_together`（4 分）

编写可训练主脚本，建议至少支持：

- 模型/优化器超参可配置
- `np.memmap` 内存友好加载训练/验证集
- checkpoint 定期保存到指定路径
- 定期记录训练与验证指标（控制台和/或 W&B）

---

## 6. 文本生成（Decoding）

训练完成后，需要把模型输出变成可读文本。

### 6.1 基本解码流程

给定前缀 `x1...t`：

1. 前向得到第 `t` 位置的 next-token logits `v`
2. softmax 得到分布
3. 采样出 `x_{t+1}`
4. 拼接后继续迭代

直到遇到 `<|endoftext|>` 或达到最大生成长度。

### 6.2 温度与 Top-p

#### 温度缩放

\[
\mathrm{softmax}(v,\tau)_i=\frac{e^{v_i/\tau}}{\sum_j e^{v_j/\tau}}
\]

- `τ -> 0`：更接近贪心（更尖锐）
- `τ` 大：更随机

#### Nucleus / Top-p 采样

从概率分布 `q` 中取最小索引集合 `V(p)`，使其累计概率达到阈值 `p`，然后只在该集合上重归一化采样：

\[
P(x_{t+1}=i \mid q)=
\begin{cases}
\frac{q_i}{\sum_{j \in V(p)} q_j}, & i \in V(p) \\
0, & \text{otherwise}
\end{cases}
\]

实现上通常做法是先把 `q` 从大到小排序，再累加直到首次达到阈值 `p`。

#### Problem `decoding`（3 分）

实现解码函数，建议支持：

- 从用户 prompt 生成补全
- 控制最大生成 token 数
- 温度采样
- Top-p（nucleus）采样

---

## 7. 实验

本节目标是系统训练与消融，理解 Transformer 组件的作用。

### 7.1 如何做实验与提交内容

关键原则：

- 快速迭代（小模型、小数据）
- 一致对比（系统消融）
- 完整记录（曲线 + 日志）

建议定期记录：

- 验证损失
- 训练步数
- 墙钟时间（wallclock）

#### Problem `experiment_log`（3 分）

为训练/评估代码搭建实验跟踪基础设施，并提交实验日志（你尝试过什么 + 每次曲线）。

Deliverable：

- 实验日志基础设施代码
- 本节后续题目的实验日志文档

### 7.2 TinyStories 实验

先在 TinyStories 上跑通。原文给出一个样本文本供直观感受。

**Example `tinystories_example`（原文样例意译）**

```text
从前有个小男孩叫 Ben，他喜欢探索周围世界。
有一天他在商店里看见一个特别漂亮的花瓶，非常惊喜，问店主能不能买下它。
店主答应后，Ben 把花瓶带回家，叫来朋友们一起看。
大家都觉得这个花瓶很漂亮，也替 Ben 开心。
```

#### 推荐初始超参

- `vocab_size=10000`
- `context_length=256`
- `d_model=512`
- `d_ff=1344`（约 `8/3*d_model` 且是 64 倍数）
- `RoPE theta=10000`
- `layers=4`, `heads=16`
- 总处理 token 数约 `327,680,000`

还需自行调优：

- 学习率
- warmup
- AdamW 的 `β1/β2/ϵ`
- weight decay

正确且高效实现下，以上配置在 1 张 H100 上约 30~40 分钟。

#### 调试建议

- 先尝试 overfit 单个 minibatch（应快速把 train loss 压到接近 0）
- 用调试器查看中间张量 shape
- 监控激活/权重/梯度范数，避免爆炸或消失

#### Problem `learning_rate`（3 分，约 4 H100 小时）

(a) 对学习率做 sweep，报告最终损失或发散情况。  
Deliverable：多条学习率曲线 + 搜索策略说明。  
Deliverable：在 TinyStories 上达到验证损失（per-token）`<=1.45` 的模型。

(b) 检验“最佳学习率在稳定边缘附近”这一经验：展示随学习率升高直至发散的曲线，并分析与收敛速度关系。  
Deliverable：包含至少一次发散运行的学习率曲线 + 分析。

#### 低资源提示（CPU / MPS）

若用 CPU/MPS，可将总 token 降到 `40,000,000`，目标验证损失放宽到 `2.00`。原文给出 M3 Max 参考：

- `32 * 5000 * 256 = 40,960,000` tokens
- CPU 约 1h22m，MPS 约 36m
- step 5000 时验证损失约 1.80

附加建议：

- 若总训练步为 `X`，cosine 衰减可在步 `X` 刚好降到最小学习率
- MPS 下不要启用 TF32 matmul 高精度开关
- 可尝试 `torch.compile`（CPU 与 MPS backend 配置见原文）

#### Problem `batch_size_experiment`（1 分，约 2 H100 小时）

batch size 从 1 一直到显存上限（至少测试几个中间值，如 64、128），必要时重调学习率。

Deliverable：不同 batch size 的学习曲线 + 若干句分析。

**Example `ts_generate_example`（讲义给出的 TinyStories 生成风格）**

```text
从前有个叫 Lily 的小女孩，她喜欢和妈妈一起做饭。
晚饭后她一边夸汤好喝，一边继续帮妈妈准备食物，故事自然收尾。
```

讲义给出的参考输出大意是：能生成语法基本正确、故事结构完整的儿童故事文本；如果模型训练较充分，角色和事件可以维持较长上下文一致性。

#### Problem `generate`（1 分）

用训练好的 checkpoint + 解码器生成文本；可调温度、top-p 等参数以获得更流畅输出。

Deliverable：

- 至少 256 token（或直到首个 `<|endoftext|>`）的生成文本
- 对流畅度的简评
- 至少两个影响生成质量的因素

### 7.3 消融与架构修改

#### Ablation 1：去掉 RMSNorm

##### Problem `layer_norm_ablation`（1 分，约 1 H100 小时）

移除所有 RMSNorm 后训练：

- 在此前最佳学习率下会怎样？
- 降低学习率能否恢复稳定？

Deliverable：

- 去 RMSNorm 训练曲线
- 最佳学习率对应曲线
- 数句分析 RMSNorm 影响

#### Ablation 1.5：Pre-norm vs Post-norm

将 pre-norm：

```text
z = x + MHA(RMSNorm(x))
y = z + FFN(RMSNorm(z))
```

改为 post-norm：

```text
z = RMSNorm(x + MHA(x))
y = RMSNorm(z + FFN(z))
```

##### Problem `pre_norm_ablation`（1 分，约 1 H100 小时）

实现 post-norm 并训练，比较 pre/post-norm 曲线。

Deliverable：post-norm 与 pre-norm 的对比学习曲线。

#### Ablation 2：位置编码（RoPE vs NoPE）

##### Problem `no_pos_emb`（1 分，约 1 H100 小时）

移除位置编码（NoPE），与 RoPE 对比。

Deliverable：RoPE 与 NoPE 的性能曲线对比。

#### Ablation 3：SwiGLU vs SiLU（无门控）

对比：

\[
\mathrm{FFN}_{SiLU}(x)=W_2\,SiLU(W_1x)
\]

为参数量大致匹配：

- SwiGLU 用 `d_ff≈8/3*d_model`
- SiLU 无门控版本用 `d_ff=4*d_model`

##### Problem `swiglu_ablation`（1 分，约 1 H100 小时）

Deliverable：

- SwiGLU 与 SiLU（近似同参数量）的学习曲线
- 数句结果分析

#### 低资源提示

后续 OWT 成本高；若 GPU 受限，可继续在 TinyStories 上验证修改（用验证损失评估）。

### 7.4 OpenWebText 实验

转到更真实、更噪声的数据（网页抓取语料 OWT）。原文给了 OWT 样例，展示其复杂度明显高于 TinyStories。

**Example `owt_example`（原文样例摘要）**

```text
样例是一段关于棒球数据分析的报道，涉及统计指标、行业背景和人物引用。
与 TinyStories 相比，文本句式更复杂、实体更多、信息密度更高。
```

注意：该实验通常需要重调学习率、batch size 等超参。

#### Problem `main_experiment`（2 分，约 3 H100 小时）

使用与 TinyStories 相同模型结构和总训练迭代，在 OWT 上训练。

Deliverable：

- OWT 学习曲线
- 与 TinyStories 损失差异及解释
- OWT 模型生成样例（同 TinyStories 格式）
- 流畅度分析：为何同等算力预算下输出质量可能更差

### 7.5 自定义修改 + 排行榜

你可以自由尝试改进架构/训练策略，并与同学结果比较。

#### 排行榜规则

仅有以下硬约束：

- **时长**：单次提交最多 1.5 小时 H100（例如 Slurm 可设 `--time=01:30:00`）
- **数据**：只能用课程提供的 OpenWebText 训练集

其余做法自由。可参考：

- 开源 LLM（如 Llama 3、Qwen 2.5）
- `modded-nanogpt` speedrun 仓库中的小规模预训练技巧

先在 TinyStories 或 OWT 子集验证再跑完整 1.5 小时更稳妥。

#### Problem `leaderboard`（6 分，约 10 H100 小时）

在上述规则下训练，目标是在 1.5 H100-hour 内尽可能降低验证损失。

Deliverable：

- 最终验证损失
- 清晰展示 wallclock x 轴（<1.5 小时）的学习曲线
- 你做了哪些改动的说明

期望至少优于 naive baseline（loss 5.0）。提交地址：
`https://github.com/stanford-cs336/assignment1-basics-leaderboard`

---

## 参考文献

- 参考文献列表很长，主要为论文引用与作者名单。作者姓名通常不做翻译，题名与出版信息建议直接保留原文。
- 如你需要，我可以再给你一份“参考文献中文题名版”（保留原作者与链接）。
