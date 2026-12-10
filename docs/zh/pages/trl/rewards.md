<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 奖励函数

该模块包含一些有用的奖励功能，主要用于[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)和[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)。

## precision_reward[[trl.rewards.accuracy_reward]]

#### trl.rewards.accuracy_reward[[trl.rewards.accuracy_reward]]

```python
trl.rewards.accuracy_reward(completions: list[list[dict[str, str]]], solution: list[str], log_extra: collections.abc.Callable[[str, list], None] | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/accuracy_rewards.py#L127)

**参数：**

完成 (`list[list[dict[str, str]]]`) ：要评估的完成列表。每个补全必须是一条消息的列表，即包含键 `"content"` 且值为补全文本的字典。

解决方案（`list[str]`）：问题/问题/提示的原始文本解决方案列表。

log_extra (`callable`, *可选*) ：可调用以将额外的列记录到完成表中，由训练器自动提供。默认为 `None` 以允许直接在训练器外部调用该函数（例如，用于测试）。

- ****kwargs** ：附加关键字参数。该函数不使用它们，但函数签名中需要它们，以确保与[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)等训练器的兼容性。

奖励函数检查完成情况是否与真实情况相符。
- 如果黄金和预测都是可解析的 → 使用数学验证。
- 如果 gold 不可解析 → 返回 `None` 跳过该示例。

示例：
```python
>>> from trl.rewards import accuracy_reward

>>> solutions = [r"\frac{1}{3}", r"\frac{1}{3}"]
>>> completions = [
...     [{"role": "assistant", "content": r"My answer is \boxed{\frac{1}{3}}"}],
...     [{"role": "assistant", "content": r"My answer is \boxed{\frac{1}{2}}"}],
... ]
>>> accuracy_reward(completions, solutions)
[1.0, 0.0]
```## Reasoning_accuracy_reward[[trl.rewards.reasoning_accuracy_reward]]

#### trl.rewards.reasoning_accuracy_reward[[trl.rewards.reasoning_accuracy_reward]]

```python
trl.rewards.reasoning_accuracy_reward(completions: list[list[dict[str, str]]], solution: list[str], reasoning_delimiters: list[str] | None = None, log_extra: collections.abc.Callable[[str, list], None] | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/accuracy_rewards.py#L290)

**参数：**

完成 (`list[list[dict[str, str]]]`) ：要评估的完成列表。每个补全必须是一条消息的列表，即包含键 `"content"` 且值为补全文本的字典。

解决方案（`list[str]`）：问题/问题/提示的原始文本解决方案列表。

Reasoning_delimiters (`list[str]]`, *可选*) ：指示推理内容结束位置的字符串列表。假定最终答案是在最后一次出现这些分隔符之后。如果`None`，则默认为`["</think>"]`。

log_extra (`callable`, *可选*) ：可调用以将额外的列记录到完成表中，由训练器自动提供。默认为 `None` 以允许直接在训练器外部调用该函数（例如，用于测试）。

- ****kwargs** ：附加关键字参数。该函数不使用它们，但函数签名中需要它们，以确保与[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)等训练器的兼容性。奖励函数删除推理内容并检查最终答案是否与事实相符。
- 如果黄金和预测都是可解析的 → 使用数学验证。
- 如果 gold 不可解析 → 返回 `None` 跳过该示例。

示例：
```python
>>> from trl.rewards import reasoning_accuracy_reward

>>> reasoning_delimiters = ["</think>"]
>>> solutions = [r"\frac{1}{3}", r"\frac{1}{3}", r"\frac{1}{3}"]
>>> completions = [
...     [
...         {
...             "role": "assistant",
...             "content": r"<think> Reasoning content </think> The final answer is \boxed{\frac{1}{3}}",
...         }
...     ],
...     [
...         {
...             "role": "assistant",
...             "content": r"<think> Reasoning content </think> The final answer is \boxed{\frac{1}{2}}",
...         }
...     ],
...     [
...         {
...             "role": "assistant",
...             "content": r"<think> Reasoning content with partial answers \boxed{\frac{1}{3}} but no final answer",
...         }
...     ],
... ]
>>> reasoning_accuracy_reward(completions, solutions, reasoning_delimiters=reasoning_delimiters)
[1.0, 0.0, 0.0]
```

## get_cosine_scaled_reward[[trl.rewards.get_cosine_scaled_reward]]

#### trl.rewards.get_cosine_scaled_reward[[trl.rewards.get_cosine_scaled_reward]]

```python
trl.rewards.get_cosine_scaled_reward(max_len: int, min_value_wrong: float = -1.0, max_value_wrong: float = -0.5, min_value_correct: float = 0.5, max_value_correct: float = 1.0)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/accuracy_rewards.py#L185)

**参数：**

max_len (`int`) ：用于标准化余弦计划的最大完成长度（以标记为单位），$L_{\max}$。

min_value_wrong (`float`，*可选*，默认为`-1.0`) ：在最短长度内错误完成的奖励。

max_value_wrong (`float`，*可选*，默认为`-0.5`)：最长长度错误完成的奖励。

min_value_ Correct (`float`，*可选*，默认为`0.5`)：最长长度正确完成的奖励。

max_value_ Correct (`float`，*可选*，默认为`1.0`)：在最短长度内正确完成的奖励。

**返回：** `Callable`

奖励函数，获取完成情况、解决方案和代币 ID，并返回奖励列表
（`None` 对于不可解析的金解的示例）。奖励函数，通过遵循余弦时间表的完成长度来缩放正确性奖励，以支持
简洁的推理。参考：《Demystifying Long Chain-of-Thought Reasoning》论文的附录C.1
（https://huggingface.co/papers/2502.03373）。

正确性由数学验证确定（如[accuracy_reward()](/docs/trl/v1.20.0/en/rewards#trl.rewards.accuracy_reward)），长度为数字
完成令牌。奖励沿着余弦时间表在短期完成和完成之间进行插值
长完成界限：

$$
R_{\text{余弦}}(y) = v_{\min} + \frac{1}{2}(v_{\max} - v_{\min})\left(1 + \cos\left(\frac{|y|}{L_{\max}}\pi\right)\right)
$$

对于 **正确** 完成，$(v_{\min}, v_{\max}) = (\texttt{min\_value\_ Correct}, \texttt{max\_value\_ Correct})$,
因此，较短的完成时间会获得更多的奖励。对于 **错误** 完成，边界被交换为
$(v_{\min}, v_{\max}) = (\texttt{max\_value\_wrong}, \texttt{min\_value\_wrong})$，所以较短的完成是
惩罚更多（更长的错误完成惩罚更少，保留探索）。当金溶液不
可解析，该示例将被跳过（奖励`None`），如[accuracy_reward()](/docs/trl/v1.20.0/en/rewards#trl.rewards.accuracy_reward)。

示例：
```python
>>> from trl.rewards import get_cosine_scaled_reward

>>> cosine_scaled_reward = get_cosine_scaled_reward(max_len=100)
>>> completions = [[{"content": r"\boxed{\frac{1}{3}}"}], [{"content": r"\boxed{\frac{1}{2}}"}]]
>>> solution = [r"\frac{1}{3}", r"\frac{1}{3}"]
>>> completion_ids = [[1] * 50, [1] * 50]  # both completions are 50 tokens, half of max_len
>>> cosine_scaled_reward(completions, solution, completion_ids)
[0.75, -0.75]
```

## think_format_reward[[trl.rewards.think_format_reward]]#### trl.rewards.think_format_reward[[trl.rewards.think_format_reward]]

```python
trl.rewards.think_format_reward(completions: list[list[dict[str, str]]], **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/format_rewards.py#L18)

**参数：**

完成 (`list[list[dict[str, str]]]`) ：要评估的完成列表。每个补全必须是一条消息的列表，即包含键 `"content"` 且值为补全文本的字典。

- ****kwargs** ：附加关键字参数。该函数不使用它们，但函数签名中需要它们，以确保与[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)等训练器的兼容性。

**返回：** `list[float]`

奖励列表，如果完成情况符合预期格式，则每个奖励为 1.0，否则为 0.0。

奖励函数，检查推理过程是否包含在`"<think>"`和`"</think>"`标签内。的
如果格式正确，函数返回奖励 1.0，否则返回 0.0。

示例：
```python
>>> from trl.rewards import think_format_reward

>>> completions = [
...     [{"content": "<think>\nThis is my reasoning.\n</think>\nThis is my answer."}],
...     [{"content": "<think>\nThis is my reasoning.\nThis is my answer."}],
... ]
>>> think_format_reward(completions)
[1.0, 0.0]
```

## get_repetition_penalty_reward[[trl.rewards.get_repetition_penalty_reward]]

#### trl.rewards.get_repetition_penalty_reward[[trl.rewards.get_repetition_penalty_reward]]

```python
trl.rewards.get_repetition_penalty_reward(ngram_size: int = 3, max_penalty: float = -1.0)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/other_rewards.py#L18)

**参数：**

ngram_size (`int`，*可选*，默认为`3`)：要考虑的 token n-gram 的大小。max_penalty（`float`，*可选*，默认为`-1.0`）：最负惩罚，应用于完全重复的完成。必须是非正数。

**返回：** `Callable`

一个奖励函数，它获取完成令牌 ID 列表并返回惩罚列表（每个惩罚都在
`[max_penalty, 0.0]`）。

惩罚完成中重复的 n 元语法的奖励函数，用于阻止退化、重复的文本
（使用长度或格式塑造奖励时常见的失败模式和奖励黑客策略）。参考：
“揭秘长链思维推理”论文 (https://huggingface.co/papers/2502.03373) 的附录 C.2。

惩罚与完成中重复的 n 元语法的比例成正比：

$$
R_{\text{重复}}(y) = \left(1 - \frac{\#\,\text{unique } n\text{-grams}}{\#\,\text{total } n\text{-grams}}\right) \times p
$$

其中 $p$ 是 `max_penalty`。没有重复的 n-gram 的完成会获得`0.0`的奖励，而完全重复的 n-gram 的完成会获得`0.0`的奖励
一个接近`max_penalty`。 n 元语法是根据完成标记 id 计算的（论文应用了惩罚
重复的标记），因此奖励是标记器定义的并且与语言无关。完成数量少于
`ngram_size`代币获得`0.0`奖励。示例：
```python
>>> from trl.rewards import get_repetition_penalty_reward

>>> repetition_penalty = get_repetition_penalty_reward(ngram_size=2, max_penalty=-1.0)
>>> completion_ids = [[1, 2, 3, 4], [5, 5, 5, 5, 5]]
>>> repetition_penalty(completion_ids)
[0.0, -0.75]
```

## get_soft_overlong_punishment[[trl.rewards.get_soft_overlong_punishment]]

#### trl.rewards.get_soft_overlong_punishment[[trl.rewards.get_soft_overlong_punishment]]

```python
trl.rewards.get_soft_overlong_punishment(max_completion_len: int, soft_punish_cache: int)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/rewards/other_rewards.py#L83)

**参数：**

max_completion_len (`int`) : 完成的最大长度，\( L_{\max} \)。

soft_punish_cache (`int`) : 完成的最小长度，\( L_{\text{cache}} \)。如果设置为 `0`，则不应用最小长度。

惩罚过长时间完成的奖励功能。它用于惩罚过长时间的完成，但不用于奖励
较短的完成时间。参考：等式。 (13) 来自 DAPO 论文 (https://huggingface.co/papers/2503.14476)

$$
R_{\text{长度}}(y) = \begin{案例}
0, & |y| \le L_{\max} - L_{\text{缓存}} \\
\dfrac{(L_{\max} - L_{\text{缓存}}) - |y|}{L_{\text{缓存}}}, & L_{\max} - L_{\text{缓存}} < |y| \le L_{\max} \\
-1, & L_{\max} < |y|
\结束{案例}
$$

示例：
```python
>>> from trl.rewards import get_soft_overlong_punishment

>>> soft_overlong_punishment = get_soft_overlong_punishment(max_completion_len=100, soft_punish_cache=20)
>>> completion_ids = [[1] * 90]  # simulating a completion with 90 tokens. 90 is between 80 and 100.
>>> soft_overlong_punishment(completion_ids)
>>> [-0.5]
```

### 聊天模板实用程序
https://huggingface.co/docs/trl/v1.20.0/chat_template_utils.md

# 聊天模板实用程序

有关与 TRL 捆绑在一起的聊天模板的概述以及训练补丁背后的基本原理，请参阅[Chat Templates](chat_templates)。

## 克隆聊天模板[[trl.克隆聊天模板]]#### trl.clone_chat_template[[trl.clone_chat_template]]

```python
trl.clone_chat_template(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, source_tokenizer_path: str, resize_to_multiple_of: int | None = 64)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/chat_template_utils.py#L53)

**参数：**

model ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)) ：要更新的模型。

tokenizer ([PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)) ：要更新的Tokenizer。

source_tokenizer_path (`str`) ：要从中克隆的预训练分词器的路径或标识符。

resize_to_multiple_of（`int`或`None`，*可选*，默认为`64`）：嵌入层将调整为新的词汇大小。如果这不是`None`，它将把新的词汇量大小四舍五入到该值的最接近的倍数。

**退货：** 型号 ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel))

更新了模型，调整了令牌嵌入的大小并配置了 EOS 令牌。
分词器（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)）：
使用聊天模板和应用的特殊令牌更新了令牌生成器。
添加的令牌（`list[int]`）：
从源标记生成器添加到标记生成器的标记列表。

将聊天模板从源标记生成器克隆到目标标记生成器并相应地更新模型。这个功能：
- 将聊天模板从源标记生成器复制到目标标记生成器。
- 将任何新标记从源标记生成器添加到目标标记生成器。
- 在令牌生成器和模型中设置和同步 EOS 令牌。
- 调整模型的标记嵌入大小以匹配新的词汇量大小，可以选择将其四舍五入为
  指定值。在这种情况下，虚拟标记会添加到标记生成器中，以确保词汇量大小匹配
  嵌入尺寸。

示例：
```python
>>> from transformers import AutoModelForCausalLM, AutoTokenizer
>>> from trl import clone_chat_template

>>> model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
>>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
>>> model, tokenizer, added_tokens = clone_chat_template(model, tokenizer, "Qwen/Qwen3-0.6B")
```

## is_chat_template_prefix_preserving[[trl.chat_template_utils.is_chat_template_prefix_preserving]]

#### trl.chat_template_utils.is_chat_template_prefix_preserving[[trl.chat_template_utils.is_chat_template_prefix_preserving]]

```python
trl.chat_template_utils.is_chat_template_prefix_preserving(processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/chat_template_utils.py#L1254)

**参数：**

处理类（`PreTrainedTokenizerBase`或`ProcessorMixin`）：要检查的分词器或处理器实例。

**返回：** `bool`

如果聊天模板保留前缀，则为 `True`，否则为 `False`。

检查聊天模板在应用时是否保留前缀。无论后面的消息是什么，保留前缀的聊天模板都会以相同的方式呈现较早的消息。这个
属性是 `_get_tool_suffix_ids` 所必需的，它通过比较来提取工具响应格式化标记
附加和不附加工具消息的标记化。

## get_training_chat_template[[trl.get_training_chat_template]]

#### trl.get_training_chat_template[[trl.get_training_chat_template]]

```python
trl.get_training_chat_template(processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, tokenizer: transformers.tokenization_utils_base.PreTrainedTokenizerBase | None = None, require_prefix_preservation: bool = True)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/chat_template_utils.py#L1675)

**参数：**

处理类（`PreTrainedTokenizerBase`或`ProcessorMixin`）：要检查的分词器或处理器实例。

require_prefix_preservation (`bool`，*可选*，默认为`True`)：没有存储训练模板的模板是否也必须保留前缀才能按原样返回。 Assistant-only loss只需要标记，因此`SFTTrainer`将其设置为`False`。

**返回：** `str` 或 `None`

与训练兼容的聊天模板，或`None`（如果不需要修补）。

如果需要，获取与培训兼容的聊天模板。返回一个修补后的聊天模板，该模板保留前缀并包含 `{%% generation %%}` / `{%% end Generation
%%}` 标记用于仅限助手的损失掩蔽。具有存储的训练模板的模板始终能够获取它，即使在
它有自己的标记。如果任何其他模板已经满足要求，则返回`None`。支持的
模板列在[Training templates](chat_templates#training-templates)中。

示例：

```python
>>> from trl.chat_template_utils import get_training_chat_template
>>> from transformers import AutoTokenizer

>>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
>>> messages1 = [
...     {"role": "user", "content": "What is 2 * 3?"},
...     {
...         "role": "assistant",
...         "content": "",
...         "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 2, "b": 3}}}],
...     },
... ]
>>> messages2 = messages1 + [
...     {"role": "tool", "name": "multiply", "content": "6"},
... ]
>>> tokenizer.apply_chat_template(messages1, tokenize=False)
'<|im_start|>user\nWhat is 2 * 3?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{"name": "multiply", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>\n'

>>> tokenizer.apply_chat_template(messages2, tokenize=False, add_generation_prompt=True)
'<|im_start|>user\nWhat is 2 * 3?<|im_end|>\n<|im_start|>assistant\n<tool_call>\n{"name": "multiply", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n6\n</tool_response><|im_end|>\n<|im_start|>assistant\n'

>>> #                                                        ^ think tags missing
>>> chat_template = get_training_chat_template(tokenizer)
>>> tokenizer.apply_chat_template(messages1, tokenize=False, chat_template=chat_template)
'<|im_start|>user\nWhat is 2 * 3?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{"name": "multiply", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>\n'

>>> tokenizer.apply_chat_template(
...     messages2, tokenize=False, add_generation_prompt=True, chat_template=chat_template
... )
'<|im_start|>user\nWhat is 2 * 3?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>\n{"name": "multiply", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\n6\n</tool_response><|im_end|>\n<|im_start|>assistant\n'
```

### 数据实用程序
https://huggingface.co/docs/trl/v1.20.0/data_utils.md