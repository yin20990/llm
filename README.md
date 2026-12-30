# 手写 Decoder-only 语言模型

用 PyTorch 实现一个小型 Dense Transformer，再把最后一层的 FFN 换成 Top-K MoE。

## 目录

| 路径 | 用途 | 编写顺序 |
| --- | --- | --- |
| `data.py` | 接入 tokenizer、训练样本切片和 batch 组装 | 第 1 步 |
| `tokenizer/tokenizer.json` | MiniMind 词表和分词规则 | 第 1 步 |
| `datasets/` | 放下载的语料或自己准备的文本 | 完成张量练习后使用 |
| `model/attention.py` | 因果 GQA、RoPE 和模型共用的 RMSNorm | 第 2、3 步 |
| `model/config.py` | 模型结构的默认配置 | 第 3 步 |
| `model/ffn.py` | SwiGLU、Top-2 专家路由和专家计算 | 第 3、5、6 步 |
| `model/minimodel.py` | Transformer Block、嵌入、层堆叠和语言模型输出 | 第 3、6 步 |
| `train.py` | Dense 和 MoE 的训练、验证和保存权重 | 第 4、6 步 |
| `generate.py` | 用 Dense 或 MoE 模型逐 token 生成文本 | 第 4、6 步 |
| `checkpoints/` | 保存训练生成的权重 | 开始保存权重时使用 |

模型结构参数集中在 `model/config.py`，Block 和完整模型在 `model/minimodel.py` 组装。训练把结构配置存为 checkpoint 中的 `model_config` 字典，推理读取它来重建模型。

配置与模型定义的分工参考 Qwen3 MoE。注意力组件负责 Q/K RMSNorm、RoPE 和 GQA，Decoder Block 负责组合注意力与前馈层。 [Qwen3 MoE 配置](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/configuration_qwen3_moe.py) · [Qwen3 MoE 模型](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)

Dense 与 MoE 共用 Decoder Block，模型根据层号选择该层的 FFN。当前小模型开启 MoE 时只在最后一层启用四专家 Top-2 路由。 [DeepSeek-V3 的 Block 和 MoE](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)

## 第 1 步

```bash
cd /test/llm-decoder-only
source /root/miniconda3/etc/profile.d/conda.sh
conda activate test
python data.py
```

1. 先看 `make_batch` 的两行切片。输入从 `start` 开始，标签从 `start + 1` 开始，长度都是 `seq_len`。每个起点因此需要 `seq_len + 1` 个可用 token。
2. 再看 `load_token_ids`。它逐行读取 JSONL 的 `text` 字段，用项目里的 MiniMind tokenizer 编码，并在每篇故事末尾追加结束标记。训练集和验证集各生成一条独立的 token ID 序列。
3. 运行 `python data.py`。程序先用固定张量核对两次切片，再从训练语料取两段长度为 64 的序列，打印 `x`、`y` 的形状和第一条的前 8 个 ID。检查通过时会打印 `第 1 步通过`。

这些 `y` 已经是下一个 token 的标签。第 4 步训练时，直接把各位置的 logits 与对应的 `y` 交给交叉熵。

## 小型 Dense 模型配置

第一版直接实现 MiniMind 风格的 decoder-only Transformer。保留因果 GQA、Q/K RMSNorm、RoPE、Pre-Norm 残差块、SwiGLU 和末尾 RMSNorm，输入嵌入与输出投影共用权重。

| 配置 | 值 |
| --- | --- |
| 词表大小 | 6,400，沿用项目里的 MiniMind tokenizer |
| Transformer Block 数 | 4 |
| 隐藏维度 | 128 |
| Query 头数 | 4 |
| Key/Value 头数 | 2 |
| 每头维度 | 32 |
| SwiGLU 中间维度 | 256 |
| 训练上下文长度 | 64 token |

沿用无 bias 的线性投影和上述权重共享方式，这组配置约 **141 万个可训练参数**。

## 六步源码索引

下面的链接固定到具体提交和行号，可以在写到对应步骤时打开对照。

### 1. 读语料并切出训练批次

- [MiniMind `PretrainDataset`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/dataset/lm_dataset.py#L40) 展示如何从 JSONL 读取 `text` 字段，并编码、添加结束标记。
- [Karpathy `get_batch`](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/bigram.py#L37) 对应本项目的 `make_batch`。看 `x`、`y` 的切片起点怎样相差一位，以及怎样用 `torch.stack` 得到两个 `[B, T]` 张量。

**标签只移位一次。** MiniMind 把这一步放在[模型计算 loss 的位置](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L250)。本项目在 `make_batch` 里已经移好 `y`，训练时把每个位置的 logits 与对应的 `y` 直接交给交叉熵。

### 2. 手写因果注意力

从 `model/attention.py` 的 `CausalSelfAttention` 开始。这个文件把 Q/K 的 RoPE 应用和因果注意力放在一起。

- [MiniMind `Attention.forward`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L111) 展示 Q、K、V 的投影、拆头、Q/K RMSNorm、RoPE 和 GQA。
- [手算 attention 的分支](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L127) 展示缩放分数、因果掩码、softmax 和对 V 的加权。输入 `[B, T, 128]` 时，Q 拆成 4 个头，K 和 V 各拆成 2 个头，输出回到 `[B, T, 128]`。
- 验收时在评估模式下修改最后一个 token，检查前面位置的输出保持一致。

### 3. 拼出 Dense Transformer

- [MiniMind RMSNorm 和 RoPE](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L50) 展示归一化与位置旋转。
- [MiniMind `FeedForward`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L136) 展示 SwiGLU 前馈层的三次投影。
- [MiniMind `MiniMindBlock`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L183) 展示两个残差分支的顺序。再看 [`MiniMindModel`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L201) 堆叠 Block 和 [`MiniMindForCausalLM`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L239) 生成词表 logits 的方式。
- 验收时用第 1 步的 `[2, 64]` 输入，确认模型返回 `[2, 64, 6400]` 的 logits。

### 4. 训练 Dense 模型并生成文本

- [MiniMind `train_epoch`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/trainer/train_pretrain.py#L24) 展示前向、反向传播和参数更新。初次训练先让固定小 batch 的交叉熵明显下降，然后用各自的 token 流计算训练和验证损失。
- [MiniMind `generate`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L269) 展示怎样从最后一个位置取得 logits、采样并把新 token 拼回输入。第一版可以在每次生成时直接对上下文窗口做完整前向。

### 5. 手写一个 MoE 层

可直接实例化 `model.ffn.MOEFeedForward(128, 256)` 检查这层。输入 `[2, 8, 128]`，输出形状相同，专家分配总数为 32。前向返回 `(output, expert_ids, routing_probs)`；后两项分别为 `[2, 8, 2]` 和 `[2, 8, 4]`。反向检查路由器和收到 token 的专家是否有梯度。

`model/ffn.py` 中的 `FeedForward` 实现单个 SwiGLU 前馈层。`MOEFeedForward` 用它构建专家，负责把 token 分发给选中的专家，并将结果加权汇总。 [Megatron Core 的路由与分发设计](https://docs.nvidia.com/megatron/moe)

- [MiniMind `MOEFeedForward.forward`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L156) 展示展平 token、路由打分、Top-K、分发和加权汇总。重点看 `token_idx` 怎样选出送往某个专家的 token，以及 `index_add_` 怎样把结果累加回原位置。
- 练习时用 4 个专家，每个 token 选 2 个。检查输出形状，并确认专家接收计数之和等于 `B × T × 2`。

### 6. 把 MoE 接回模型并训练

- [Block 选择 FFN 的位置](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L189) 展示 MiniMind 如何在 Dense FFN 和 MoE 之间切换。本项目按层号只把最后一个 Block 的 FFN 换成 MoE。
- [负载均衡辅助损失](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L176) 展示如何用专家选择频率和路由概率算辅助项。
- [预训练循环合并 loss 的位置](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/trainer/train_pretrain.py#L33) 展示如何把语言模型损失与辅助损失相加。先验证前向和反向，再接入辅助项。


用 `--moe` 让最后一个 Transformer Block 的 FFN 使用四专家 Top-2 MoE。训练时根据 `y != -100` 选出真实 token，计算每个专家的分配占比 `f_i` 和 Top-2 前平均路由概率 `p_i`。辅助损失为 `4 * sum(f_i * p_i)`。训练目标使用 `交叉熵 + 0.01 * 辅助损失`，验证只统计交叉熵，方便与 Dense 对照。

开启 MoE 后，`model(x)` 返回 `(logits, expert_ids, routing_probs)`。`train.py` 构造一次 `valid = y.ne(IGNORE_INDEX)`，交叉熵、专家计数和平均路由概率都用它筛选有效位置。验证只计算交叉熵，生成只使用返回的 logits。

```bash
python train.py --moe --epochs 1 --moe-aux-weight 0.01
python generate.py --checkpoint checkpoints/moe.pt
```

运行生成脚本后，在 `Prompt>` 输入要续写的文本并回车。

每轮日志会列出四个专家的分配次数。它们的总和应等于这一轮的有效训练 token 数乘以 2。MoE 默认保存到 `checkpoints/moe.pt`，生成时从 checkpoint 的 `model_config` 读取模型类型。

## 第 7 步：用 SFT 让模型对话

SFT（监督微调）从已经预训练的 checkpoint 开始，把「用户提问」放进上下文，监督模型生成「助手回答」。第一版做单轮对话，沿用当前 tokenizer、decoder-only 模型和 next-token 预测。可以先用 Dense checkpoint 跑通，再用同一套流程微调 MoE。下面列出的新文件和命令对应各阶段要实现的内容。

| 文件 | 这一步要写的内容 |
| --- | --- |
| `chat_template.py` | 训练和生成共用的角色格式、提示词编码 |
| `sft_data.py` | 读取对话 JSONL，构造标签，组装 batch |
| `train_sft.py` | 加载预训练权重，训练并保存 SFT checkpoint |
| `chat.py` | 接收用户问题，调用现有的 `generate()`，显示助手回答 |

### 7.1 准备少量单轮对话

创建 `datasets/sft_train.jsonl` 和 `datasets/sft_validation.jsonl`。每行是一段对话，第一版固定一个 `user` 接一个 `assistant`。先准备几条简短的训练对话和若干套独立验证问题。沿用目前 TinyStories 的英文预训练权重时，可以先用简短英文问答。

```jsonl
{"messages":[{"role":"user","content":"Tell me a tiny story."},{"role":"assistant","content":"A little fox shared its lunch with a lost bird."}]}
{"messages":[{"role":"user","content":"What did the rabbit find?"},{"role":"assistant","content":"The rabbit found a red leaf."}]}
```

验收时先读出一行，检查角色顺序和非空内容。后面用完整的训练、验证文件分别跑数据加载。

### 7.2 用同一个模板构造训练和生成的提示词

在 `chat_template.py` 写 `encode_chat_prompt(tokenizer, question)`，按下面的格式生成提示词。最后一行是助手的开头，行末有一个换行。

```text
<|im_start|>user
Tell me a tiny story.<|im_end|>
<|im_start|>assistant
```

- 用 `tokenizer.encode(prompt, add_special_tokens=False).ids` 得到 `prompt_ids`。训练和生成都调用这一函数，角色标记与换行保持一致。
- 训练时，再把助手正文单独编码成 `answer_ids`，并用 `tokenizer.token_to_id("<|im_end|>")` 查出结束标记。助手回复的 token 序列是 `answer_ids + [eos_id]`。
- 验收时打印或解码一条提示词，确认已有 tokenizer 把两个角色标记识别成独立的特殊 token。上述故事例子在当前上下文长度 64 内放得下。

### 7.3 构造只监督助手回复的标签

在 `sft_data.py` 让每行对话产生一对 `x, y`。先给完整序列标出监督位置，再沿用预训练时的下一 token 移位。

```python
reply_ids = answer_ids + [eos_id]
ids = prompt_ids + reply_ids
labels = [IGNORE_INDEX] * len(prompt_ids) + reply_ids

x = torch.tensor(ids[:-1], dtype=torch.long)
y = torch.tensor(labels[1:], dtype=torch.long)
```

这里 `IGNORE_INDEX = -100`。用户问题和角色头仍留在 `x` 中，供模型阅读。交叉熵监督助手正文和结束标记。最容易弄错的是第一个答案 token：它的预测位置在助手角色头的最后一个 token 上，所以 `y[len(prompt_ids) - 1]` 应该等于 `answer_ids[0]`。第一版可以跳过超过 `seq_len` 的完整样本并打印跳过数，以保留完整回答和结束标记。

用 `DataLoader` 右侧补齐一个 batch。沿用 `train.py` 的补齐规则：`x` 尾部填 `0`，`y` 尾部填 `-100`。SFT 的 collate 要从补齐前的样本长度额外返回 `input_valid`，形状为 `[B, T]`。

| 掩码 | 如何得到 | 用途 |
| --- | --- | --- |
| `loss_valid` | `y.ne(IGNORE_INDEX)` | 筛出助手回答及结束标记的预测位置，计算交叉熵 |
| `input_valid` | `torch.arange(T)[None, :] < lengths[:, None]` | 筛出实际输入位置，计算 MoE 路由统计和辅助损失 |

这里的 `lengths` 是每条 `x` 补齐前的长度。用户问题、角色标记等真实输入会占用专家算力，因此 MoE 用 `input_valid` 统计。两个掩码应跟随 `x`、`y` 移到相同设备。

验收时拿两条长度不同的对话。检查补齐后 `x.shape == y.shape == input_valid.shape`。过滤掉 `y` 中的 `-100` 后，剩下的 ID 应等于助手正文加结束标记。再确认真实提示词位置的 `input_valid` 为真，尾部 padding 为假。

### 7.4 加载预训练权重，跑一次 SFT

在 `train_sft.py` 复用 `train.py` 的 `token_cross_entropy`、`moe_load_balancing_loss` 和 `save_checkpoint`。新增 `--init-checkpoint` 指定预训练权重，`--checkpoint` 指定微调后的输出。模型类型、层数等从预训练 checkpoint 的 `model_config` 读取，用 `model/minimodel.py` 里的 `minimodel(**model_config)` 重建模型。旧 Dense checkpoint 缺少 `use_moe` 时沿用 `generate.py` 的 `False` 默认值。用 `load_state_dict` 加载 `model_state_dict`，再创建 SFT 的优化器。

- Dense 用 `token_cross_entropy(logits, y, loss_valid)` 反传。
- MoE 从 `model(x)` 取出 `(logits, expert_ids, routing_probs)`。交叉熵用 `loss_valid`，负载均衡损失和专家计数用 `moe_load_balancing_loss(expert_ids, routing_probs, input_valid)`，用 `loss = lm_loss + moe_aux_weight * aux_loss` 反传，系数可以沿用预训练的 `0.01`。
- 验证只汇报助手 token 的交叉熵，用该指标选择 checkpoint。用 `loss_valid.sum()` 对各 batch 的平均交叉熵做加权。

实现入口后，可以先用 `--lr 1e-4` 做短跑，沿用预训练的上下文长度 64。预训练和 SFT 使用不同的 checkpoint 文件名。

```bash
python train_sft.py --init-checkpoint checkpoints/dense.pt --checkpoint checkpoints/dense_sft.pt --epochs 1 --lr 1e-4
```

验收时先挑两三条对话反复训练，确认助手交叉熵能下降，且 `dense_sft.pt` 能重新加载。再换回独立的训练集和验证集。测试 MoE 时，专家分配数之和应等于 `2 * input_valid.sum()`，也就是每个真实输入 token 分配到两个专家。

### 7.5 复用生成循环来回答问题

在 `chat.py` 读取 SFT checkpoint，用第 7.2 步的 `encode_chat_prompt` 编码用户提问。此时输入只到助手角色头。复用 `generate.py` 的 `generate()`，传入 tokenizer 的 `<|im_end|>` ID 作为停止条件。现有生成函数返回提示词和生成内容的完整 ID 序列，因此解码 `output_ids[len(prompt_ids):]` 就只显示助手回复。

实现入口后，先用贪心解码方便复查：

```bash
python chat.py --checkpoint checkpoints/dense_sft.pt --prompt "Tell me a tiny story." --temperature 0
```

验收先用训练中见过的短问题，检查模型能生成助手正文并遇到结束标记。再试独立验证问题，检查它能否给出与问题相关的回复。小样本主要用于验证标签、格式和停止逻辑。单轮跑通后，再把对话历史放进同一个模板，并在每条助手回答的位置生成监督标签。

可以对照 [MiniMind 的 SFT 数据集代码](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/dataset/lm_dataset.py#L61)，重点看它如何为对话角色构造标签。
