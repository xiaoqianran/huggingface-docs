<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 用于消除张量并行 LoRA 服务中的通信开销的块对角 LoRA

块对角 LoRA (BD-LoRA) 是一种 LoRA 变体，其中一些 LoRA 因子被限制为块对角。这样可以消除通信开销，从而实现更快的服务
在多个 GPU 上运行推理时。尽管存在块对角线限制，BD-LoRA 在参数数量相似的情况下与普通 LoRA 的性能相似。

BD-LoRA 设计用于张量并行，这意味着将模型的权重分片到多个 GPU 上。一种流行的分片策略是[Megatron Sharding Strategy](https://arxiv.org/abs/1909.08053)。对于两个相互跟随的线性层 $W_1$、$W_2$（例如 Transformer MLP 模块中的上下投影），我们将以列并行方式分片第一层（这要求 LoRA B 是块对角线），以行并行方式分片第二层（这要求 LoRA A 是块对角线）。对于注意力模块，这可以通过将 Q、K 和 V 投影一起作为 $W_1$ 并将输出投影作为 $W_2$ 来实现，并相应地进行分片。这种分片允许兼容的推理引擎将每个块对角分片分布在不同的 GPU 上，从而减少他需要在 GPU 之间传递部分结果。在下图中，您可以看到确切的分片策略以及它如何节省计算量。

论文：https://hf.co/papers/2510.23346

### 性能、排名和参数计数
BD-LoRA 在相同的参数数量下实现了与 LoRA 相似的性能（见下图，或 peft 存储库根目录中的`method_comparison`文件夹）。然而，由于 BD-LoRA 中的所有其他因素都是块对角的，因此 BD-LoRA 适配器的参数将少于同一等级的 LoRA 适配器。只有当等级相应提高时，BD-LoRA的性能才具有竞争力。我们在此示例笔记本的末尾提供了用于排名匹配的示例代码。

# API

## BdLoraConfig[[peft.BdLoraConfig]]

#### peft.BdLoraConfig[[peft.BdLoraConfig]]

```python
peft.BdLoraConfig(target_modules_bd_a: Optional[list[str]] = None, target_modules_bd_b: Optional[list[str]] = None, nblocks: int = 1, match_strict: bool = True)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/config.py#L189)

**参数：**

target_modules_bd_a ：LoRA-A 为块对角线的模块。通过 `pattern is in target_name` 将列表中的每个模式与模块名称进行匹配。示例：['up_proj'、'q_proj'、'v_proj'、'k_proj']

target_modules_bd_b ：LoRA-B 为块对角线的模块。通过 `pattern is in target_name` 将列表中的每个模式与模块名称进行匹配。示例：['out_proj', 'down_proj']nblocks ：块对角矩阵中的块数

match_strict ：如果设置为 true，则要求每个 target_module 具有块对角 LoRA-A 或 LoRA-B，否则会引发错误。您可以将其设置为 False 以混合 LoRA 和 BD-LoRA 训练，例如如果模块中的某些层无法从 BD-LoRA 中受益。

BD-LoRA（块对角 LoRA）配置。 BD-LoRA 是 LoRA 的变体，可用于高效
推理引擎中的多 LoRA 服务。通过设置减少 GPU 间通信可实现加速
某些 LoRA 模块是块对角的。

要确定应将哪些 LoRA 因子设置为块对角线，请遵循以下准则：
- 为了引起注意，设置
  - Q、K、V 投影为 LoRA-B 块对角线
  - 输出投影为 LoRA-A 块对角线
- 对于 MLP，设置
  - 向上，Gate 投影为 LoRA-B 块对角线
  - 下投影为 LoRA-A 块对角线

对于其他模块和/或架构，请查看目标推理引擎的代码。模块是
行分片应具有 LoRA-A 块对角线，列分片的模块应具有 LoRA-B 块对角线。### 影子PEFT
https://huggingface.co/docs/peft/v0.22.0/package_reference/shadow.md