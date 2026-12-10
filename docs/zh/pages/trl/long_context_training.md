<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 训练超过 1M 代币

代理能够花几个小时处理一项任务：读取文件、运行命令以及推进会话的每一步。累积的会话运行了数十万个令牌，这就是为什么前沿模型现在广告百万个令牌上下文窗口。

让一个模型能够适应如此多的上下文意味着在这么长的序列上训练它，这就是困难所在：一百万个令牌的序列不适合 GPU，也不适合其中的八个，除非没有帮助。

本指南中的示例在单个 8-GPU 节点上每步仅训练一个此类序列。

## 运行它

您需要一个具有 8 个 H100（或更好）的节点，以及 `transformers>=5.23.0`：该示例使用激活检查点的 `offload`，其名称为发布版本提供的名称。

```sh
torchrun --nproc_per_node 8 examples/sft_qwen3_8b_1m_context/sft_qwen3_8b_1m_context.py
```

该脚本在 [PG-19](https://huggingface.co/datasets/emozilla/pg19) 的书籍上对 Qwen3-8B 进行微调，首尾相连，直到每本书长度约为一百万个令牌。经过十分钟左右的加载和标记化后，第一步落地：

```
{'loss': 4.311, 'grad_norm': 29.25, 'num_tokens': 1049000.0, 'epoch': 0.25}
  8%|▊ | 1/12 [06:20<1:09:41, 380.10s/it]
```

三个数字值得一读：- **`num_tokens` 是 1.049e6。** 这是一个序列，而不是一批短序列。每个代币都涉及到每一个早期的代币，跨越一百万个代币。
- **损失从 4.3** 开始，这是正常的起始损失。长上下文的巧妙配置错误的运行会在 10 左右开始，我们将回到原因。
- **每步 380 秒。** 一个步骤就是一个序列，因此每个序列需要六分钟多一点的时间。

简单来说，这个序列每个 GPU 需要 288 GB。本指南的其余部分将讲述如何将这个数字归结为 56。

## 刚刚发生了什么

下面的所有内容都是根据我们已知的设置构建的：一个 GPU，每个序列几千个令牌。随着序列的增长，事情开始中断，并且它们以固定的顺序中断。

### 损失是首先要打破的

在单个 80 GB 卡上使用 Qwen3-4B 并增长序列。第一个耗尽内存的不是模型。这就是损失。检查内存配置文件。

![Memory through one training step, with a large block of memory between the forward and backward passes](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_profile_plain.png)

峰值位于前向传递和后向传递之间，这是计算损失的地方。为了理解为什么会出现峰值，我们需要看看解码的最后阶段做了什么，以及损失是如何从它们中产生的。

![Hidden states times the lm_head weights giving a logits matrix of sequence by vocabulary, then the per-token loss](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_plain_loss.png)解码器的最后一层输出形状为 \\( L \times H \\) 的隐藏状态，其中 \\( L \\) 是序列长度， \\( H \\) 是隐藏大小。然后将该隐藏状态乘以语言建模头权重，生成形状为 \\( L \times V \\) 的 logits 矩阵，其中 \\(V \\) 是词汇量大小。这个矩阵很大，因为序列很长，词汇量很大（超过十万个条目）。然后使用该矩阵和目标标签的交叉熵函数计算损失，并将其具体化为峰值。

我们可以在不具体化整个 Logits 矩阵的情况下计算损失吗？是的，我们可以分批进行。

### 庞大的逻辑矩阵：将其分块

我们不是一次性计算整个序列的逻辑，而是一次获取几百行，计算这些损失，并对各部分求和。整个 Logits 矩阵永远不会立即保存在内存中。行是干净分割的维度：损失是行的总和，其中的 softmax 沿着一行的词汇运行，因此一大块行承载了其自身损失所需的一切。

![The same computation one chunk of rows at a time, each chunk freed before the next, summing into the same loss](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_chunked_loss.png)一个大的乘法变成了几个较小的乘法，并且节省的内存足够大，以至于损失再也不会达到峰值。 TRL 每个块使用 256 行，这使每个乘法足够大以充分利用 GPU。

新的个人资料如下所示。

![The same step with the chunked loss, where the memory stays flat throughout](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_profile_chunked.png)

巅峰已经过去了。

如何在 TRL 中启用此功能？无需执行任何操作：分块损失是默认值。如果您想选择普通损失，请在 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 中设置 `loss_type="nll"`。

这能让我们将序列推到什么程度？就内存而言，仅这一变化就使我们从 32k 代币增加到 160k 代币。

![Peak memory against sequence length, the plain loss running out of memory far earlier than the chunked loss](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_scaling.png)

### 该模型从未见过位置 100,000：使用 YaRN 重新调整位置

我们现在可以在内存中容纳 160k 个令牌。但模型真的能读取它们吗？

Qwen3-4B 接受了 40,960 个 token 序列的训练。配置是这样说的：

```python
>>> from transformers import AutoConfig
>>> AutoConfig.from_pretrained("Qwen/Qwen3-4B").max_position_embeddings
40960
```

除此之外的每个位置都是模型从未遇到过的位置。没有任何崩溃，但运行只是在模型无法放置的令牌上进行训练。以下是 160k 令牌序列中每个令牌的损失：

![Per-token loss along a 160k-token sequence, flat for most of it then climbing steeply near the end](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_rope_pertoken_plain.png)该模型不会在 40,960 处跌倒。它持续了一段时间，只有超过 70k 左右才开始丢失线程。从那里开始，它稳步攀升，最终高于同一文本的一元熵 (6.45)：比完全忽略上下文并仅根据标记频率进行预测的模型更糟糕。

![The trained range of positions, the much longer range we ask for, and the same range rescaled to fit inside the trained one](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_rope_scaling.png)

每个标记都有其位置，模型了解 0 到 40,960 之间的位置意味着什么。向它询问位置 100,000，它没有任何进展。

出路是永远不要把它交给它不知道的位置。我们重新调整：位置 100,000 变为位置 25,000，并且序列中的每个位置都回到模型已知的范围内。令牌不会改变，只是给出了每个令牌的位置。这就是 [YaRN](https://huggingface.co/papers/2309.00071) 所做的，因素就是我们要走多远：训练了 40,960 人，需要 163,840 人，所以是 4。

如何在 TRL 中启用此功能？模型加载时传递RoPE配置：

```python
training_args = SFTConfig(
    ...,
    model_init_kwargs={
        "rope_parameters": {
            "rope_type": "yarn",
            "rope_theta": 1_000_000,  # has to match what the model ships with
            "factor": 4.0,
            "original_max_position_embeddings": 40960,
        },
    },
)
```

相同的测量，重新调整后的运行在顶部：

![The same per-token loss with a second run using rescaled positions, which stays flat where the first one climbs](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_rope_pertoken.png)

重新调整后的运行一直保持平稳，直到 160k。在过去 20k 个代币中，平均损失为 2.8，而没有重新缩放时为 7.3。

### 剩下的就是激活：卸载它们随着损失分块和位置重新调整，一个 GPU 可以让我们处理 160k 代币。然后它又耗尽了。这次充什么卡？

![Memory through one step at 96k tokens, with one red band per layer stacking up through the forward and draining through the backward](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/profile_layers_plain.png)

无论序列长度如何，模型及其优化器都会占用固定的 22 GB。在此之上，每个红色条带是一层保存的激活，每个 0.47 GB。当前向写入它们时，它们堆积起来，坐在那里，当后向消耗它们时，一次一个地脱落。顶部的灰色是在几毫秒内重新计算并丢弃的所有内容。

TRL 已经为您减少了它们，并且默认情况下处于启用状态。激活检查点仅保留进入每一层的内容，并丢弃该层在其内部计算的所有内容：注意力分数、宽 MLP 中间值、规范。当向后传递需要它们时，它会再次运行该层以将它们取回。幸存下来的是每层一个保存的张量，每个`sequence x hidden`，并且在长序列长度下，这仍然是卡上最大的东西。有用的观察结果是，在前向传播过程中根本不需要这些张量。它们被写下来，被搁置，很久以后才被阅读。因此，它们不必同时位于 GPU 上：它们可以移至 CPU 内存，并在向后传递到达它们时将其带回。

```python
training_args = SFTConfig(..., activation_checkpointing_kwargs={"offload": True})
```

![The same step with the activations offloaded, where almost no red bands remain resident](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/profile_layers_offload.png)

相同的步骤，相同的长度：不是堆叠 38 个带，而是同时只有 4 个带驻留，峰值从 59.9 GB 下降到 48.8 GB。其中购买序列长度：

![Peak memory against sequence length with and without activation offload, the offload line running lower and reaching further](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_offload.png)

在 48k 以下，两者是相同的，因为在这个长度下几乎没有任何东西可以移动。超过它后，卸载运行保持较低水平，并且序列过去在 160k 处停止，现在在同一张卡上达到 256k。

这个不是免费的。每个保存的激活都会穿过主机并返回，并且该流量必须适合其旁边的计算之间的情况。

### 一个 GPU 是不够的：将序列分割成多个

分块损失、卸载激活：一张卡现在可以使用 256k 代币进行训练。如何达到一百万？要查看阻碍的因素，请在向后传递过程中查看单个层的内部（上述轮廓中的灰色峰值）。激活检查点意味着前向几乎不保留任何内容：每一层存储其输入并丢弃其余的。当向后到达该层时，该层会被重新计算，那就是一切都同时存在的时刻。在 MLP（模型的一行）中，

```python
down_proj(act_fn(gate_proj(x)) * up_proj(x))
```

四个张量以完整的中间宽度构建，标准实现保留所有四个张量，直到后退经过它们。对于一百万个令牌，在 MLP 将每个令牌从 2560 扩大到 9728 的模型上：

```
gate_proj(x)                             19 GB = 1,048,576 x 9728 x 2 bytes
act_fn(gate_proj(x))                     19 GB
up_proj(x)                               19 GB
act_fn(gate_proj(x)) * up_proj(x)        19 GB
                                  total  76 GB
```

76 GB，在一层内，在一张有 80 GB 的卡上，并且已经为模型及其优化器提供了 30 GB。
此时的答案不是更巧妙地存储序列。就是给每个GPU更少的。

![A sequence of tokens overflowing a single GPU and running out of memory, then the same sequence cut into four slices that each fit on one GPU](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_cp.png)

为每个 GPU 提供序列的一个切片。有了四个 GPU，每个 GPU 就拥有 262,144 个令牌，而不是 1,048,576 个。四个张量随之缩小：19 GB 而不是 76 GB，与该模型的 30 GB 一起适合卡上。

**明显的反对意见是注意力**。每个令牌都必须关注每个较早的令牌，并且没有 GPU 拥有较早的令牌。因此，GPU 会交换它们所缺少的内容，而得出的结果正是一个巨大的 GPU 可以计算的结果。有两种方法可以运行该交换：上下文并行性 (CP) 和 Ulysses 序列并行性 (SP)。

| | CP | SP |
| --- | --- | --- |
| FSDP2 | ✅ | ❌ |
|深速| ❌ | ✅ |
|设置| `cp_size` | `sp_size` |
|什么会被分割|代币|关注头|
|它能扩展多远？任意数量的 GPU |最多 KV 头数，此处为 8 |
|注意| SDPA，仅因果 | SDPA 或 FlashAttention |

**在 FSDP2 上，使用 CP。** 每个 GPU 保留自己的切片，其他切片依次来到它，因此每个令牌最终都会看到每个较早的令牌。

```python
from accelerate import ParallelismConfig

training_args = SFTConfig(..., fsdp=True, parallelism_config=ParallelismConfig(cp_size=4))
```

**在 DeepSpeed 上，使用 SP。** 它不是四处移动切片，而是在注意力之前重新洗牌批次，因此每个 GPU 保留每个标记，但仅保留四分之一的注意力头，然后再洗牌回来。

```python
training_args = SFTConfig(
    ..., deepspeed="examples/deepspeed_configs/zero3.json", parallelism_config=ParallelismConfig(sp_size=4, sp_backend="deepspeed")
)
```

现在，这两个旋钮不再交叉：`cp_size` 需要 FSDP2，而 `sp_size` 仅在 DeepSpeed 下运行。选择后端，方法如下。本节的其余部分遵循 FSDP2 路径，这就是本指南顶部示例所使用的路径：其 GPU 不是单独批次上的独立工作器，而是共享单个序列的一组。

一旦开启，有两件事会发生变化：1. 序列必​​须填充为 `cp_size * 2` 的倍数，因此四个 GPU 需要 `pad_to_multiple_of=8`（在 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 中）。
2. 因果 SDPA 要求排除了打包，打包依赖于块对角掩码来防止文档相互读取，如果您同时要求两者，则 TRL 会引发。它还排除了那些层使用滑动窗口或分块注意力的模型，这些模型会加速拒绝：OpenAI GPT-OSS、Gemma 3 和 4、Qwen3.5 及更高版本。 Qwen3和Qwen3-MoE自始至终都受到了充分的关注，这就是为什么它们是这里的模型。

传递切片的成本低于您的预期。在一个节点上有 131k 个令牌时，一个步骤在两个 GPU 上需要 34.6 秒，在四个 GPU 上需要 17.8 秒，在八个 GPU 上需要 9.5 秒。每增加一倍，步数几乎减半，从 2 步增加到 8 步，可恢复 4 倍的 3.7 倍。

这是四个杠杆中的最后一个：

![Peak memory against sequence length on one GPU and on four with context parallelism, the four-GPU line reaching a million tokens where the single GPU stops just past 256k](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/long_context_cp_scaling.png)

一张卡刚过256k就停止了。其中 4 个占用了整整 100 万！，内存达到 63.6 GB，还有剩余空间。本指南开头的顺序很合适。> [!提示]
> 设置`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。在 100 万个令牌的情况下，上面的运行需要 80 GB 卡上的 63.6 GB，如果没有它，仍然会失败：它要求的张量很大且连续，并且分配器无法在它已经拥有的块中找到它们的空间。

## 进一步阅读

- [Context parallelism](https://huggingface.co/docs/accelerate/concept_guides/context_parallelism)，`cp_size` 及其构建的设备网格的加速指南。
- [Ulysses and ring attention](https://huggingface.co/blog/exploding-gradients/ulysses-ring-attention)，关于两种交换的不同之处以及每种交换的通信成本。
- [YaRN](https://huggingface.co/papers/2309.00071)，RoPE 部分使用的位置重新缩放。

### 使用经过训练的模型
https://huggingface.co/docs/trl/v1.20.0/use_model.md

# 训练后使用模型

使用 SFTTrainer 或 DPOTrainer 训练模型后，您将拥有一个可用于文本生成的微调模型。在本节中，我们将逐步介绍加载微调模型和生成文本的过程。如果您需要使用经过训练的模型运行推理服务器，您可以探索诸如[⟦T26⟧](https://github.com/huggingface/text-generation-inference)之类的库。

## 加载并生成

如果您已经完全微调了模型，这意味着无需使用 PEFT，您就可以像 Transformer 中的任何其他语言模型一样简单地加载它：

```python
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name_or_path = "Qwen/Qwen3-0.6B" #path/to/your/model/or/name/on/hub
device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(model_name_or_path).to(device)
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

inputs = tokenizer.encode("This movie was really", return_tensors="pt").to(device)
outputs = model.generate(inputs)
print(tokenizer.decode(outputs[0]))
```

或者，您也可以使用管道：

```python
from transformers import pipeline

model_name_or_path = "Qwen/Qwen3-0.6B" #path/to/your/model/or/name/on/hub
pipe = pipeline("text-generation", model=model_name_or_path)
print(pipe("This movie was really")[0]["generated_text"])
```

## 使用适配器 PEFT

```python
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model_name = "Qwen/Qwen3-0.6B" #path/to/your/model/or/name/on/hub
adapter_model_name = "path/to/my/adapter"

model = AutoModelForCausalLM.from_pretrained(base_model_name)
model = PeftModel.from_pretrained(model, adapter_model_name)

tokenizer = AutoTokenizer.from_pretrained(base_model_name)
```您还可以将适配器合并到基础模型中，这样您就可以像普通 Transformer 模型一样使用该模型，但检查点会明显更大：

```python
model = AutoModelForCausalLM.from_pretrained(base_model_name)
model = PeftModel.from_pretrained(model, adapter_model_name)

model = model.merge_and_unload()
model.save_pretrained("merged_adapters")
```

加载模型并合并适配器或将它们单独保留在顶部后，您可以像上面概述的正常模型一样运行生成。

### 深速
https://huggingface.co/docs/trl/v1.20.0/deepspeed_integration.md