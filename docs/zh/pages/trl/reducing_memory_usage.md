<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 减少内存使用

通常可以优化训练工作流程以**减少内存消耗**，TRL 提供了多种内置功能来帮助实现这一目标。

下面，我们概述了这些技术，并建议尝试不同的组合，以确定哪种配置最适合您的特定设置。

每种方法都包含支持的培训师的示例。如果您不确定某项技术是否与您的培训师兼容，请查看相应的培训师文档。

有关其他策略，例如所有训练器都支持的 **激活检查点**，请参阅 [⟦T18⟧ optimization guide](https://huggingface.co/docs/transformers/optimization_overview)。

## 截断

数据集中的序列长度可能差异很大。对数据进行批处理时，会填充序列以匹配批次中最长的序列，这可能会导致内存使用量较高，即使大多数序列相对较短。

![Truncation prompt-completion](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/why_you_should_truncate.png)

为了减少内存使用，将序列截断到合理的长度非常重要。虽然 TRL 训练器默认截断序列，但您可能需要调整默认截断长度以更好地与您的特定用例保持一致。

**选项：DPO**DPO 截断是通过 `max_length` 控制的，它会截断组合的提示+完成序列。

![DPO truncation](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/truncation_prompt_completion.png)

要设置截断参数，请使用以下代码片段：

```python
from trl import DPOConfig

training_args = DPOConfig(..., max_length=...)
```

> [!警告]
> 旧版`max_prompt_length`和`max_completion_length`参数现已删除；相反，在训练之前过滤或预截断数据集中的过长提示/完成。

**选项：SFT**

SFT 截断通过 `max_length` 参数应用于输入序列。

![Truncation input ids](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/truncation_input_ids.png)

要设置截断参数，请使用以下代码片段：

```python
from trl import SFTConfig

training_args = SFTConfig(..., max_length=...)
```

### 如何选择`max_length`值？

如果 `max_length` 太小，则很大一部分令牌将被丢弃，并且不会对训练做出贡献。如果太大，内存使用量可能会激增，可能会导致内存不足 (OOM) 错误。如果没有打包或无填充，大的`max_length`也可能导致训练效率低下，因为许多令牌将被填充。

为了帮助您选择合适的值，我们提供了一个实用程序来可视化数据集中的序列长度分布。

[https://trl-lib-dataset-length-profiler.hf.space](https://trl-lib-dataset-length-profiler.hf.space)

## 包装

> [!提示]
> 此技术仅适用于使用 **FlashAttention**（或其变体）的 **SFT** 训练和设置。

[Truncation](#truncation)有几个缺点：1. **信息丢失**：序列末尾的重要标记可能会被丢弃。
2. **选择截断长度**：太短会丢失数据；太长会降低效率。

打包通过将多个序列分组到同一训练行中，将每行填充到`max_length`来缓解这些问题。

![Packing](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/packing_3.png)

TRL 使用 **最佳拟合递减 (BFD)** 装箱来实现打包，它可以有效地对序列进行分组，同时最大限度地减少填充。当序列超过`max_length`时，不同的策略决定如何处理溢出令牌。

TRL 支持三种策略：

- `"bfd"`（默认）：使用**最佳拟合递减填充**。如果序列超过`max_length`，则溢出的令牌将被丢弃。

- `"bfd_split"`：使用**最佳拟合递减打包**，但长序列在打包之前会被分割成 ≤ `max_length` 的块。这保留了所有令牌并遵循[Fewer Truncations Improve Language Modeling](https://huggingface.co/papers/2404.10830)中提出的方法。- `"wrapped"`：所有令牌都连接成一个流并分割成固定长度的块。这可以最大限度地减少填充，但可能会混合不相关的示例。该策略对应于文献中描述的*连接然后拆分*预处理（例如，[Fewer Truncations Improve Language Modeling](https://huggingface.co/papers/2404.10830)）。正如 [Qwen3-Coder-Next Technical Report](https://huggingface.co/papers/2603.00729) 中所讨论的，它的缺点是破坏了大部分数据集的序列连续性，从而损害了性能。

> [!注意]
> 如果所有序列都短于 `max_length`，则 **`bfd` 和 `bfd_split` 的行为相同**，因为不需要截断或拆分。

```python
from trl import SFTConfig

training_args = SFTConfig(
    ...,
    packing=True,
    packing_strategy="bfd",
    max_length=512,
)
```

## PEFT 用于参数高效的微调

LoRA 等参数高效微调 (PEFT) 方法是减少训练期间内存使用的最有效技术之一。 PEFT 方法不是训练所有模型参数，而是仅训练少量适配器参数，从而显着降低内存需求并能够在有限的硬件上对较大模型进行微调。

有关将 PEFT 与 TRL 结合使用的全面详细信息，包括各种适配器方法、量化选项和高级配置，请参阅[PEFT Integration](peft_integration)。

要使用 PEFT 减少内存使用量：

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTTrainer

dataset = load_dataset("trl-lib/Capybara", split="train")

peft_config = LoraConfig()

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B",
    train_dataset=dataset,
    peft_config=peft_config,
)
```PEFT 可以与其他内存减少技术（例如量化（4 位或 8 位））结合使用，以进一步节省内存。有关量化示例，请参阅[PEFT Integration](peft_integration)。

## 无填充

无填充批处理是减少内存使用的另一种方法。在此方法中，首先对批次进行采样，然后将其展平为单个序列，从而避免填充。与打包不同，打包可能会通过组合不同样本的部分而导致序列不完整，而无填充批处理可确保所有序列保持完整且完整。

![Padding-free](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/padding-free.png)

**选项：DPO**

> [!警告]
> 无填充在 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 中暂时不可用：由于 DPO 重构，设置 `padding_free=True` 会发出警告并回退到标准填充。计划在未来的更新中回归。

```python
from trl import DPOConfig

training_args = DPOConfig(..., padding_free=True, model_init_kwargs={"attn_implementation": "kernels-community/flash-attn2"})
```

**选项：SFT**

```python
from trl import SFTConfig

training_args = SFTConfig(..., padding_free=True, model_init_kwargs={"attn_implementation": "kernels-community/flash-attn2"})
```

## 激活卸载

激活卸载是一种内存效率技术，通过在前向传递过程中临时将激活张量移至 CPU RAM，并仅在后向传递需要时将其返回，从而减少 GPU VRAM 使用。这显着降低了峰值内存使用量，但代价是训练时间略有增加。

要在 SFT 训练配置中启用激活卸载：```python
from trl import SFTConfig

training_args = SFTConfig(..., activation_offloading=True)
```

在幕后，激活卸载实现了 PyTorch 的 [⟦T37⟧](https://pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html#hooks-for-autograd-saved-tensors) 以在前向传播期间拦截激活。它根据大小和上下文智能地管理要卸载的张量，避免卸载效率低下的输出张量。为了性能优化，它可以通过一个标志（默认情况下为 true），使用 CUDA 流将计算与 CPU-GPU 传输重叠。

## 将序列填充为倍数

> [!提示]
> **SFT**、**DPO**、**KTO**、**Reward**、**GRPO**、**RLOO** 和 **Distillation** 训练员支持此技术。

启用后，此选项可确保所有序列都**填充到指定值的倍数**。  
通过将序列长度与内存友好的边界对齐，可以提高某些硬件上的计算效率。
默认值 `"auto"` 在 Neuron (AWS Trainium) 上填充为 128 的倍数，并且在 H100 和 B200 GPU 上具有 SDPA 关注，并且在其他地方不填充。

**选项：SFT**

```python
from trl import SFTConfig

training_args = SFTConfig(..., pad_to_multiple_of=2048)
```

**选项：奖励**

```python
from trl import RewardConfig

training_args = RewardConfig(..., pad_to_multiple_of=2048)
```

## PyTorch 缓存分配器在长时间运行中，尤其是在线强化学习（GRPO、RLOO、在线 DPO）中，GPU 内存可能会出现碎片。设置 [⟦T39⟧](https://docs.pytorch.org/docs/stable/notes/cuda.html) 让 PyTorch 的缓存分配器增加现有段，从而减少分配内存和保留内存之间的差距：

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True  # canonical name since PyTorch 2.10
```

> [!警告]
> 使用 vLLM 睡眠模式 (`vllm_enable_sleep_mode=True`)，vLLM 仅读取 `PYTORCH_CUDA_ALLOC_CONF` 来解决此设置，因此不要仅设置 `PYTORCH_ALLOC_CONF`。

## H100 和 B200 GPU 上的 cuDNN 注意力

在计算能力为 9.x 或 10.x（H100、H200、B200、B300）的 GPU 上，PyTorch 默认使用 cuDNN 运行 `attn_implementation="sdpa"`。 cuDNN 为每个新的序列长度保留几兆字节的主机内存，并且从不释放它们 ([pytorch/pytorch#202607](https://github.com/pytorch/pytorch/issues/202607))，因此当序列长度变化时主机内存会不断增长。在训练中，默认的 [⟦T44⟧](#padding-sequences-to-a-multiple) 在这些 GPU 上填充为 128 的倍数，这限制了长度的数量。使用 Transformer 生成的每一步仍然会看到新的长度：使 PyTorch 更喜欢另一个注意力后端：

```bash
export TORCH_CUDNN_SDPA_DEPRIORITIZED=1
```

## 禁用在线方法中生成模型的收集使用 DeepSpeed ZeRO-3 时，模型权重会跨多个 GPU 分片。在线方法涉及从模型生成补全作为训练过程的一部分。在此步骤中，模型权重暂时收集在单个 GPU 上进行生成。对于非常大的模型，这种聚集可能会导致 OOM 错误，如本期所述：[#2250](https://github.com/huggingface/trl/issues/2250#issue-2598304204)。

如果遇到此问题，您可以通过设置以下参数来禁用生成模型权重的收集：

**选项：GRPO**

```python
from trl import GRPOConfig

training_args = GRPOConfig(..., ds3_gather_for_generation=False)
```

**选项：在线 DPO**

```python
from trl.experimental.online_dpo import OnlineDPOConfig

training_args = OnlineDPOConfig(..., ds3_gather_for_generation=False)
```

**选项：RLOO**

```python
from trl import RLOOConfig

training_args = RLOOConfig(..., ds3_gather_for_generation=False)
```

这种调整可以防止收集模型权重，从而避免 OOM 错误，但可能会导致生成速度变慢。

## vLLM 睡眠模式

当使用**vLLM**作为在线训练方法的生成后端时，您可以启用_睡眠模式_以在优化步骤期间卸载vLLM参数并缓存到CPU RAM，并在需要权重同步和生成时将它们重新加载回GPU VRAM。

**选项：GRPO**

```python
from trl import GRPOConfig

training_args = GRPOConfig(..., vllm_enable_sleep_mode=True)
```

**选项：RLOO**

```python
from trl import RLOOConfig

training_args = RLOOConfig(..., vllm_enable_sleep_mode=True)
```卸载 vLLM 权重和缓存有助于保持较低的 GPU 内存使用率，这在训练大型模型或使用有限的 GPU 资源时特别有用。然而，将 vLLM 引擎从睡眠模式唤醒会引入一些主机-设备传输延迟，这可能会稍微影响训练速度。

## 激活检查点

激活检查点交易通过在前向传递期间不存储所有中间激活，而是在后向传递期间重新计算它们来计算内存。

```python
from trl import SFTConfig

training_args = SFTConfig(..., activation_checkpointing=True)
```

> [!注意]
> 所有训练器默认启用激活检查点以优化内存使用。如果需要，您可以通过设置 `activation_checkpointing=False` 来禁用它。

### 选择性激活检查点

使用[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)，您可以在前向传递过程中保存注意力输出，而不是在后向传递中重新计算它。这可以恢复长上下文中的大部分检查点减速，每层有一个额外的隐藏状态大小的张量。它强制执行不可重入检查点。

```python
from trl import SFTConfig

training_args = SFTConfig(
    ...,
    activation_checkpointing=True,
    activation_checkpointing_kwargs={"selective": True},
)
```

更多内存优化技巧，请参见[Transformers Performance Guide](https://huggingface.co/docs/transformers/perf_train_gpu_one#gradient-checkpointing)。

### 加速训练
https://huggingface.co/docs/trl/v1.20.0/speeding_up_training.md