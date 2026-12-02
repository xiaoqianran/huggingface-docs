<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 情境感知提示调整：利用对抗性方法推进情境学习

    

CPT 仅优化特定的标记嵌入，同时保持模型的其余部分冻结（图像源）。

[Context-Aware Prompt Tuning (CPT)](https://huggingface.co/papers/2410.17222) 旨在通过仅细化上下文嵌入来增强小样本分类。
这种方法结合了上下文学习（ICL）、[Prompt Tuning](../package_reference/prompt_tuning)（PT）和对抗性优化的思想，重点是使模型适应参数高效且有效。
在 CPT 中，仅优化特定的上下文标记嵌入，而模型的其余部分保持冻结。
为了防止过度拟合并保持稳定性，CPT 使用受控扰动来将上下文嵌入允许的更改限制在定义的范围内。
此外，为了解决新近度偏差现象（即上下文末尾附近的示例往往优先于较早的示例），CPT 应用了衰减损失因子。

论文摘要是：> 大型语言模型 (LLM) 可以使用基于优化的方法或上下文学习 (ICL) 执行少量学习。基于优化的方法经常会出现过度拟合的情况，因为它们需要用有限的数据更新大量参数。相比之下，ICL 避免了过度拟合，但与基于优化的方法相比通常表现不佳，并且对演示示例的选择、顺序和格式高度敏感。为了克服这些挑战，我们引入了上下文感知提示调整（CPT），这是一种受 ICL、提示调整（PT）和对抗性攻击启发的方法。 CPT 建立在 ICL 策略的基础上，即在输入之前连接示例，并通过合并类似 PT 的学习来扩展该策略，通过迭代优化来细化上下文嵌入，从训练示例中提取更深入的见解。考虑到上下文中示例的独特结构，我们的方法仔细修改了特定的上下文标记。除了通过类似 PT 的优化来更新上下文之外，CPT 还从对抗性攻击中汲取灵感，根据上下文中存在的标签调整输入，同时保留用户提供的固有价值。数据。为了确保优化过程中的鲁棒性和稳定性，我们采用了投影梯度下降算法，限制令牌嵌入保持接近其原始值并保障上下文的质量。我们的方法使用各种 LLM 模型在多个分类任务中展示了卓越的准确性，优于现有基线，并有效解决了少样本学习中的过度拟合挑战。

请查看 [Example](https://github.com/huggingface/peft/blob/main/examples/cpt_finetuning/README.md)，获取有关如何使用 CPT 训练模型的分步指南。

## 工作原理

上下文感知提示调整类似于[Prompt Tuning](./prompt_tuning)，您可以获取您的文本提示
选择但使该提示的标记，并且只有该提示可以凭借第二个标记进行训练
仅嵌入提示标记。每当您查询 CPT 模型时，您的“软”提示将被添加到
嵌入您的正常输入。 CPT 与提示调优的不同之处在于，您的软提示现在可以通过以下方式进行上下文化：
标记特定部件不接受培训。 CPT 特定的 token 嵌入矩阵由静态嵌入组成
从基础模型的嵌入矩阵和可学习的特定于代币的增量值进行初始化。当您收到带有示例和事实/标签的说明提示时，CPT 非常有用。说明可以是
次优，因此受益于训练期间的优化（如提示调整），但示例/标签
提示中包含的内容不应更改。这可以通过明确定义提示结束的位置来强制执行
并开始举例。 CPT 还将令牌损失添加到模型的标准下一个令牌预测损失中
提示中的示例可以最佳地利用给定的示例。

CPT 使用五个不同类型的 id 来标记提示中的不同部分：

* 0：分隔符：将被完全忽略，对于句子开始/结束标记有用
* 1：输入标记：描述标记整个输入端模板的提示的标记，包括附加信息
* 2：输入查询：描述示例的用户输入的标记
* 3：输出标记：描述示例预期输出开始的标记
* 4: label: 属于示例标签的标记

这是非常抽象的，因此这里有一个 CPT 提示符和相应类型标识符的示例。
为简单起见，我们假设每个单词 = 1 个标记：

```
prompt_text = "Example 1: Input: 1+1 Answer: 2 Example 2: 1+3 Answer: 4"

token_ids = [15,  2,      11, 9, 1,    9, 11, 3, 11, 8,     9, 4, 2,       4, 9, 11, 3, 6, 8,     9,  10]
#            BOS, Example 1   :  Input :  1   +  1   Answer :  2  Example  2  :  1   +  3  Answer :   4
type_ids  = [0,   1,      1,  1, 1,    1, 2,  2, 2,  3,     3, 4, 5,       5, 5, 6,  6, 6, 7,     7,  8]
                                                                # 1,       1, 1, 2,  2, 2, 3,     3,  4
````token_ids` 是由基本模型的标记生成器编码的提示，对应于 `~CPTConfig.cpt_token_ids`。
`type_ids` 是提示标记类型 ID，定义提示的不同部分并对应
`~CPTConfig.cpt_tokens_type_mask`。

各个 id 对训练过程有不同的影响：

* 0：将被完全忽略，不会造成损失，并且这些令牌没有经过训练，对令牌有用
  只是出于技术原因而存在，否则会无用地扩大参数空间（例如 EOS 代币）
* 1 和 3：这些标记被考虑进行格式化，并且它们的嵌入增量的最大范数由
  `opt_projection_format_epsilon()`。范数控制学习到的增量的最大幅度
  这种类型的嵌入可以指向。更高的规范意味着更高的潜在意义变化。
* 2：这些标记被考虑作为示例的输入，并且它们的嵌入增量的最大范数受到控制
  由`opt_projection_epsilon()`。范数控制学习到的增量的最大幅度
  这种类型的嵌入可以指向。更高的规范意味着更高的潜在意义变化。
* 4：提示的标签标记将作为额外的下一个标记预测目标添加到训练的标准损失中数据;所有其他软提示标记都被掩盖了损失。标签标记增量嵌入永远不会改变
  保持标签语义完整。

您可能已经注意到，第二个示例的`type_ids`中的数字移动了4。CPT具有指数
对提示中提供的示例的损失进行加权，最后一个示例是衰减最少的，第一个示例是
例子的损失是最腐朽的。这为更接近实际输入查询的示例赋予了更多权重，并且
当`opt_weighted_loss_type()`设置为`"decay"`时，由`opt_loss_decay_factor()`控制。由
将示例移动 4，我们可以枚举不同的示例，以便损失可以给出不同的衰减
每个例子的权重。请注意，`cpt_tokens_type_mask`仅描述软提示本身。训练时，另外通过
`input_type_mask` 张量与每个批次一起，将类型 id 分配给实际输入的标记（使用 ids 0-4 作为
上面，填充或句末标记标记为 0）。 CPT 自动将这些 id 移位
提示中的示例，因此您无需自行更改它们。这与在末尾添加输入相同
提示中的示例列表。请记住，id 被解释为模 4：将它们移动多个
4 是无害的，但任何其他抵消都会默默地改变哪些代币会造成损失。  如果没有`input_type_mask`
通过后，CPT 会回退到计算整个输入序列的损失，即假设所有输入标记为类型 4。

## 基准概述

这种方法还没有基准。欢迎贡献一个实验
配置，但确保首先创建一个问题
[here](https://github.com/huggingface/peft/issues)。

# API

## CPTConfig[[peft.CPTConfig]]

#### peft.CPTConfig[[peft.CPTConfig]]

```python
peft.CPTConfig(task_type: Optional[Union[str, TaskType]] = None, peft_type: Optional[Union[str, PeftType]] = None, auto_mapping: Optional[dict] = None, peft_version: Optional[str] = None, base_model_name_or_path: Optional[str] = None, revision: Optional[str] = None, inference_mode: bool = False, num_virtual_tokens: int = None, token_dim: int = None, num_transformer_submodules: Optional[int] = None, num_attention_heads: Optional[int] = None, num_layers: Optional[int] = None, modules_to_save: Optional[list[str]] = None, cpt_token_ids: list[int] | None = None, cpt_mask: list[int] | None = None, cpt_tokens_type_mask: list[int] | None = None, opt_weighted_loss_type: typing.Literal['none', 'decay'] | None = 'none', opt_loss_decay_factor: float | None = 1.0, opt_projection_epsilon: float | None = 0.1, opt_projection_format_epsilon: float | None = 0.1, tokenizer_name_or_path: str | None = None)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/cpt/config.py#L23)

CPT 配置类扩展了 PeftConfig，用于上下文感知提示调整 (CPT)。该类引入了CPT所需的附加参数，例如：
- 令牌类型掩码
- 提示调整初始化
- 损失加权
- 投影设置

有关更多详细信息，请参阅论文：https://huggingface.co/papers/2410.17222

## CPTEmbedding[[peft.CPTEmbedding]]

#### peft.CPTEmbedding[[peft.CPTEmbedding]]

```python
peft.CPTEmbedding(config, word_embeddings)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/cpt/model.py#L24)

CPTEmbedding 是一个自定义嵌入层，专为 PEFT 中的上下文感知提示调整 (CPT) 而设计。它初始化
嵌入，应用特定于提示的投影，并使用标签掩码计算损失。

####计算损失[[peft.CPTMedding.calculate_loss]]

```python
calculate_loss(base_model_output, labels, cpt_type_mask, config)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/cpt/model.py#L144)

**参数：**

base_model_output (ModelOutput) ：包含 logits 的基本模型的输出。

labels (torch.Tensor) ：输入标记的真实标签。

cpt_type_mask (torch.Tensor) ：用于过滤有效损失项的令牌类型掩码。

config（命名空间）：包含与丢失相关的超参数的配置对象。

**返回：** `ModelOutput`

具有计算损失的基本模型输出。

计算具有可选指数衰减的 CPT 模型的损失。该函数不是计算整个序列的均匀平均交叉熵损失，而是隔离
使用`cpt_type_mask`中编码的模4命名空间为每个不同的演示添加标签标记。与
`config.opt_weighted_loss_type="decay"`，它应用指数衰减加权
(`config.opt_loss_decay_factor`) 跨演示，优先考虑后面的示例（以及最终查询
预测）相对于早期的演示。

演示分组逻辑：
* 标记，其中 `(cpt_type_mask > 0) & (cpt_type_mask % 4 == 0)` 代表真实标签。
* 演示索引`k`是其标签类型ID在之后出现的不同标签ID中的排名
  下一个标记移位，按升序排列（0 索引）。
* 为每个有效标签标记计算交叉熵损失。
* 给定 `K` 不同的标签 ID 和衰减因子 `gamma` (`opt_loss_decay_factor`)，权重
  演示`k`（其中`0 <= k < K`）由下式给出：
  `weight_k = gamma ** (K - 1 - k)`
  最终的损失是加权令牌损失的总和除以有效标签的数量。示例：
假设一个序列包含 2 个提示演示，后跟 1 个用户查询 (K = 3)，每个查询都有一个有效的查询
下一个令牌移位后的标签：
- 演示 1（前缀演示 1）：标签标记的类型为 4 -> 交叉熵 L_0 = 2.0
- 演示 2（前缀演示 2）：标签标记的类型为 8 -> 交叉熵 L_1 = 1.6
- 演示 3（目标查询）：标签标记的类型为 12 -> 交叉熵 L_2 = 1.0

对于 `opt_weighted_loss_type="decay"` 和 `opt_loss_decay_factor = 0.5`：
- 演示 1 权重：0.5 ** (3 - 1 - 0) = 0.5 ** 2 = 0.25
- 演示 2 权重：0.5 ** (3 - 1 - 1) = 0.5 ** 1 = 0.50
- 演示 3 权重：0.5 ** (3 - 1 - 2) = 0.5 ** 0 = 1.00

加权损失：
损失 = (0.25 * 2.0 + 0.50 * 1.6 + 1.00 * 1.0) / 3
= (0.5 + 0.8 + 1.0) / 3 = 2.3 / 3 = 0.7666...

#### 转发[[peft.CPTEmbedding.forward]]

```python
forward(indices)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/cpt/model.py#L66)

**参数：**

indexs (torch.Tensor) ：要嵌入的令牌的索引。

**返回：** `torch.Tensor`

提示嵌入和增量嵌入的总和。

计算提示嵌入并应用增量调整。

#### get_projection[[peft.CPTMedding.get_projection]]

```python
get_projection()
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/cpt/model.py#L126)

将基于 epsilon 的投影应用于 delta 嵌入以控制其范数。

#### set_updated_tokens[[peft.CPTEmbedding.set_updated_tokens]]

```python
set_updated_tokens()
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/cpt/model.py#L87)设置向后钩子以根据 CPT 令牌类型掩码有选择地更新令牌梯度。

### 权重分解低阶适应（DoRA）
https://huggingface.co/docs/peft/v0.22.0/package_reference/lora_variant_dora.md