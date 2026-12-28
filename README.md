# 手写 Decoder-only 语言模型

用 PyTorch 实现一个小型 Dense Transformer，再把最后一层的 FFN 换成 Top-K MoE。

## 目录

| 路径 | 用途 | 编写顺序 |
| --- | --- | --- |
| `data.py` | 接入 tokenizer、训练样本切片和 batch 组装 | 第 1 步 |
| `datasets/` | 放下载的语料或自己准备的文本 | 完成张量练习后使用 |
| `train.py` | 训练循环、验证损失和保存权重 | 第 2 步，先训练 bigram |
| `generate.py` | 用模型逐 token 生成文本 | 第 2 步，先练习采样 |
| `model/attention.py` | 因果多头注意力 | 第 3 步 |
| `model/transformer.py` | RMSNorm、RoPE、SwiGLU、Transformer Block 和语言模型 | 第 4 步 |
| `model/moe.py` | Top-K 路由、专家分发、输出汇总和负载均衡损失 | 第 5 步 |
| `checkpoints/` | 保存训练生成的权重 | 开始保存权重时使用 |

表中列出了后续要写的文件。当前从 `data.py` 开始。

## 第 1 步

```bash
cd /root/code/llm-decoder-only
source /root/miniconda3/etc/profile.d/conda.sh
conda activate llm
python data.py
```

1. 打开 `data.py`，填完 `make_batch`。先用文件里的固定张量核对输入和标签。标签比输入向右移一个 token。
2. 再运行 `python data.py`。三个断言通过时，会打印 `第 1 步通过`。
3. 接入现成的小词表 tokenizer，将一小份语料编码成 token ID，再交给 `make_batch`。训练和生成使用同一份 tokenizer，模型词表大小按它的配置设置。

`make_batch` 目前是填空练习，补完前会抛出 `NotImplementedError`。

手写字符级 tokenizer 可以留作选做。使用较大的现成词表时，第 2 步的 bigram 可以用小维度的 Embedding 接线性输出层，避免分配词表大小平方的参数。

## 六步源码索引

下面的链接固定到具体提交和行号，可以在写到对应步骤时打开对照。

### 1. 读语料并切出训练批次

- [MiniMind `PretrainDataset`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/dataset/lm_dataset.py#L40) 展示如何从 JSONL 读取 `text` 字段，并编码、添加结束标记。
- [Karpathy `get_batch`](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/bigram.py#L37) 对应本项目的 `make_batch`。看 `x`、`y` 的切片起点怎样相差一位，以及怎样用 `torch.stack` 得到两个 `[B, T]` 张量。

**标签只移位一次。** MiniMind 把这一步放在[模型计算 loss 的位置](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L250)。本项目在 `make_batch` 里已经移好 `y`，训练时把每个位置的 logits 与对应的 `y` 直接交给交叉熵。

### 2. 写最小模型、训练和生成

- [Karpathy `BigramLanguageModel`](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/bigram.py#L61) 展示如何计算 logits 和交叉熵。
- [Karpathy 训练循环](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/bigram.py#L104) 展示如何清空梯度、反向传播和更新参数。
- [Karpathy `generate`](https://github.com/karpathy/ng-video-lecture/blob/52201428ed7b46804849dea0b3ccf0de9df1a5c3/bigram.py#L83) 展示如何从最后一个位置采样，再把新 token 拼回输入。

### 3. 手写因果注意力

- [MiniMind `Attention.forward`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L111) 展示 Q、K、V 的投影和拆头。
- [手算 attention 的分支](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L127) 展示如何计算缩放分数、加因果掩码、做 softmax，再乘 V。可以用修改最后一个 token 的方式检查前面位置的输出。

### 4. 拼出 Dense Transformer

- [MiniMind RMSNorm 和 RoPE](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L50) 展示归一化与位置旋转。
- [MiniMind `FeedForward`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L136) 展示 SwiGLU 前馈层的三次投影。
- [MiniMind `MiniMindBlock`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L183) 展示两个残差分支的执行顺序。接着看 [`MiniMindModel`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L201) 如何堆叠 Block。

### 5. 手写一个 MoE 层

- [MiniMind `MOEFeedForward.forward`](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L156) 展示展平 token、路由打分、Top-K、分发和加权汇总。重点看 `token_idx` 怎样选出送往某个专家的 token，以及 `index_add_` 怎样把结果累加回原位置。
- 练习时用 4 个专家，每个 token 选 2 个。检查输出形状，并确认专家接收计数之和等于 `B × T × 2`。

### 6. 把 MoE 接回模型并训练

- [Block 选择 FFN 的位置](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L189) 展示 MiniMind 如何在 Dense FFN 和 MoE 之间切换。本项目按层号只把最后一个 Block 的 FFN 换成 MoE。
- [负载均衡辅助损失](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/model/model_minimind.py#L176) 展示如何用专家选择频率和路由概率算辅助项。
- [预训练循环合并 loss 的位置](https://github.com/jingyaogong/minimind/blob/6c774d858ac7069e89c45c9968420438df8d0bb8/trainer/train_pretrain.py#L33) 展示如何把语言模型损失与辅助损失相加。先验证前向和反向，再接入辅助项。
