<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 聊天模板

[chat template](https://huggingface.co/docs/transformers/en/chat_templating) 是 Jinja2 片段，它将消息格式化为模型训练所用的字符串。例如：

```python
>>> from transformers import AutoTokenizer
>>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
>>> tokenizer.chat_template
"{% for message in messages %}{% if loop.first and messages[0]['role'] != 'system' %}{{ '<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n' }}{% endif %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
>>> tokenizer.apply_chat_template([{"role": "user", "content": "Hi!"}], tokenize=False)
'<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi!<|im_end|>\n'
```

在大多数情况下，您无需担心聊天模板：模型随标记生成器一起提供模板，TRL 会为您应用它。整个事情都是透明的。但某些 TRL 配方依赖于大多数已发布模板不包含的功能：

- **具有 `assistant_only_loss=True`** 的 SFT 需要在辅助输出周围有 `{% generation %}` / `{% endgeneration %}` 标记，因此损失掩码只能针对辅助标记。
- **带有工具调用的 GRPO** 需要模板“保留前缀”：附加工具消息不得更改较早消息的呈现方式。

TRL 在 [⟦T66⟧](https://github.com/huggingface/trl/tree/main/trl/chat_templates) 下为常见系列（Qwen、Llama、DeepSeek-V3、GPT-OSS 等）提供修补模板，并自动将它们交换为支持的模型。对于任何其他模型，您需要自己修补其模板。本页的其余部分列出了捆绑的内容。

## 支持的模型系列TRL 存储原始模板的参考副本，以便它可以在初始化时识别受支持的模型，并在需要时交换训练模板。已识别以下系列：Cohere、Cohere2、DeepSeek-V3（包括 DeepSeek-R1、DeepSeek-R1-0528、DeepSeek-V3-0324、DeepSeek-V3.1 和 DeepSeek-V3.2-Exp）、DeepSeek-V4.1-Flash（包括 DeepSeek-V4.1-Flash-1017）、DeepSeek-R1-Distill、 DiffusionGemma、Gemma、Gemma3、Gemma4（包括 Gemma-4-12B、Gemma-4-26B-A4B 和 Gemma-4-31B）、GLM-4-MoE（4.5、4.6、4.7）、GLM-5、GLM-5.1、GLM-5.2、GLM-5.3、GLM-5.3-Flash、GPT-OSS、 Idefics2、Idefics3、Inkling（包括 Inkling-Small）、Laguna（XS.2、M.1、XS-2.1、S-2.1）、LFM2、LFM2.5（包括 LFM2.5-1.2B-Instruct、LFM2.5-2.6B 和 LFM2.5-24B-A2B）、LFM2.5-VL（包括LFM2.5-VL-450M)、Llama 3 / 3.1 / 3.2、Llava-Next、Mistral（7B v0.1 和 v0.2、Mixtral 8x7B）、Mistral Large 4、Mistral Medium 3.5、Muse Glimmer、Muse Spark Open、Nemotron 3（Nano、Super、Ultra）、Nemotron 3.5 Lightning、OLMo 3 Instruct（包括 SFT、DPO 和 3.1 检查点）、OLMo 3 Think（包括 SFT、DPO 和 32B 检查点）、Phi-3、Phi-3.5、Phi-4、Phi-4-mini（包括 Phi-4-mini-flash-reasoning）、Phi-4-mini-reasoning、Qwen2（包括 Qwen1.5 和基本检查点）、Qwen2-VL、Qwen2.5（包括基本检查点）、Qwen2.5-VL、Qwen3（包括 Instruct-2507 和 Thinking-2507 变体）、Qwen3-Coder（包括 Qwen3-Coder-Next）、Qwen3-VL、Qwen3.5、Qwen3.6、Qwen3.8、SmolLM2、 SmolVLM（包括 SmolVLM2）。

## Qwen4

Qwen4 检查点（例如 `Qwen/Qwen4-35B-A3B`）提供了需要 `trust_remote_code=True` 并且没有聊天模板的分词器和处理器。 [⟦T69⟧](https://huggingface.co/huggingface/Qwen4-35B-A3B-processor) 具有相同的处理器，但没有远程代码，及其聊天模板，因此将其作为处理类传递：

```python
from transformers import AutoProcessor

processor = AutoProcessor.from_pretrained("huggingface/Qwen4-35B-A3B-processor")
```

## 培训模板

修复了特定于训练的问题的修补模板。当启用工具 (GRPO) 或 `assistant_only_loss=True` (SFT) 时，在初始化时交换。

### `cohere_training.jinja`

修补了 Cohere 模板。与 `cohere.jinja` 的差异：

用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `cohere2_training.jinja`

修补了 Cohere2 模板。与 `cohere2.jinja` 的差异：

将角色分派 `{% endif %}` 之后的尾随 `<|END_OF_TURN_TOKEN|>` 移至每个角色分支，并用 `{% generation %}` / `{% endgeneration %}` 包装辅助分支 (`<|START_RESPONSE|>...<|END_RESPONSE|><|END_OF_TURN_TOKEN|>`)，以便 `return_assistant_tokens_mask=True` 为 SFT 仅辅助损失生成正确的掩码。

### `deepseek_r1_distill_training.jinja`

修补了 DeepSeek-R1-Distill 模板。与 `deepseek_r1_distill.jinja` 的差异：- 删除了助手内容上的 `'</think>'` 分割。原始版本删除了`</think>`之前的所有内容，这会默默地从训练目标中删除推理。
- 使用 `{% generation %}` / `{% endgeneration %}` 标记包装助手消息输出，以实现仅 SFT 助手丢失。打开助手轮的`<｜Assistant｜>`和`<｜tool▁outputs▁end｜>`，以及生成提示在`<｜Assistant｜>`之后预填充的`<think>\n`，留在标记之外，因为提示已经以它们结束。

### `deepseek_r1_distill_v2_training.jinja`

修补了原始 DeepSeek-R1-Distill 模板（由 distill 检查点首次发布，其生成提示不会预填充 `<think>\n`）。与`deepseek_r1_distill_training.jinja`相同的差异应用于`deepseek_r1_distill_v2.jinja`，但`<think>\n`保留在标记内，因为模型生成了它。

### `deepseekv3_training.jinja`

修补了 DeepSeek-V3 模板。与 `deepseekv3.jinja` 的差异：- 在`tool['function']['arguments']`上使用`| tojson`，以便`arguments`可以作为`dict`传递（每个[transformers docs](https://huggingface.co/docs/transformers/en/chat_extras#tool-calling-example)的记录格式）。原始模板使用原始字符串连接，这会在字典输入上崩溃。
- 删除助手内容上的 `'</think>'` 分割，因此始终呈现推理块。原始版本删除了`</think>`（包括`</think>`）的所有内容，这会默默地从训练目标中删除推理。
- 使用 `{% generation %}` / `{% endgeneration %}` 标记包装助手消息输出，以实现仅 SFT 助手丢失。打开助手轮的`<｜Assistant｜>`和`<｜tool▁outputs▁end｜>`，以及生成提示在`<｜Assistant｜>`之后预填充的`<think>\n`，留在标记之外，因为提示已经以它们结束。

### `deepseekv3_v2_training.jinja`

修补了 DeepSeek-R1-0528 模板。与 `deepseekv3_v2.jinja` 的差异：- 在`tool['function']['arguments']`上使用`| tojson`，以便`arguments`可以作为`dict`传递，如`deepseekv3_training.jinja`。
- 删除助手内容上的 `'</think>'` 分割，因此始终呈现推理块。原始版本删除了`</think>`之前的所有内容，这会默默地从训练目标中删除推理。
- 使用 `{% generation %}` / `{% endgeneration %}` 标记包装助手消息输出，以实现仅 SFT 助手丢失。在工具输出后打开辅助转弯的`<｜tool▁outputs▁end｜>`停留在标记之外，因为提示已经以其结束。

### `deepseekv3_v3_training.jinja`

修补了 DeepSeek-V3 模板（由 `deepseek-ai/DeepSeek-V3` 使用）。与 `deepseek_r1_distill_training.jinja` 相同的差异，应用于 `deepseekv3_v3.jinja`：`{% generation %}` / `{% endgeneration %}` 围绕 SFT 仅助理丢失的助理消息输出标记，其中 `<｜Assistant｜>` 和 `<｜tool▁outputs▁end｜>` 打开助理在其外部左转。

### `deepseekv3_v4_training.jinja`

修补了 DeepSeek-V3-0324 模板（由 `deepseek-ai/DeepSeek-V3-0324` 使用）。与 `deepseekv3_v2_training.jinja` 相同的差异，应用于工具调用参数上的 `deepseekv3_v4.jinja`：`| tojson`，以及助手输出周围的 `{% generation %}` / `{% endgeneration %}` 标记。

### `deepseekv3_v5_training.jinja`修补了 DeepSeek-V3.1 模板（由 `deepseek-ai/DeepSeek-V3.1` 和 `deepseek-ai/DeepSeek-V3.1-Terminus` 使用）。与 `deepseekv3_v2_training.jinja` 相同的差异，应用于 `deepseekv3_v5.jinja`：工具调用参数上的 `| tojson`，删除了 `'</think>'` 分割，以及助手输出周围的 `{% generation %}` / `{% endgeneration %}` 标记。每当`thinking=True`时，它也会用`<think>`打开辅助回合，就像生成提示一样。

### `deepseekv3_v6_training.jinja`

修补了 DeepSeek-V3.2-Exp 模板（由 `deepseek-ai/DeepSeek-V3.2-Exp` 和 `deepseek-ai/DeepSeek-V3.2-Exp-Base` 使用）。与`deepseekv3_v5_training.jinja`相同的差异，应用于`deepseekv3_v6.jinja`。

### `deepseekv4_1_flash_training.jinja`

修补了 DeepSeek-V4.1-Flash 模板（由 `deepseek-ai/DeepSeek-V4.1-Flash` 使用）。 Diff vs `deepseekv4_1_flash.jinja`：用 `{% generation %}` / `{% endgeneration %}` 包装助手输出（推理和 `</think>`、内容、工具调用和 `<｜end▁of▁sentence｜>`），并且像 `deepseekv4_1_flash_1017.jinja` 一样，不要将仅包含工具结果的用户消息算作新用户回合：在原始版本中，附加当 `drop_thinking` 开启时，工具结果会重新渲染之前的辅助回合，而不会产生思维障碍，这会破坏前缀保留。

### `deepseekv4_1_flash_1017_training.jinja`

修补了 DeepSeek-V4.1-Flash-1017 模板（由 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 使用）。 Diff vs `deepseekv4_1_flash_1017.jinja`：用 `{% generation %}` / `{% endgeneration %}` 包装助手输出（推理和 `</think>`、内容、工具调用和 `<｜end▁of▁sentence｜>`）。

### `diffusion_gemma_training.jinja`

修补了 DiffusionGemma 模板。与 `diffusion_gemma.jinja` 的差异：用 `{% generation %}` / `{% endgeneration %}` 包裹模型发出的模型回合的部分（思维通道、工具调用（后面带有 `<|tool_response>`、内容和结束`<turn|>`）），以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。回合中嵌入的工具响应来自环境并位于生成块之外。

### `gemma_training.jinja`

修补了 Gemma 模板（由 Gemma 和 Gemma2 共享，它们提供相同的聊天模板）。与 `gemma.jinja` 的差异：

拆分统一的助手输出，以便 `<start_of_turn>model\n` 标头（提示提示，不是由模型生成）位于生成块之外，并使用 `{% generation %}` / `{% endgeneration %}` 标记包装助手内容，以实现仅 SFT 助手损失。

### `gemma3_training.jinja`

修补了 Gemma 3 模板。与 `gemma_training.jinja` 相同的差异（将统一输出行拆分为特定于角色的分支，因此 `<start_of_turn>model\n` 提示提示位于生成块之外，并使用 `{% generation %}` / `{% endgeneration %}` 包装助手内容），应用于支持系统消息和多模式内容块的 Gemma 3 基本模板。

### `gemma4_training.jinja`修补了 Gemma 4 模板。 Diff 与 `gemma4.jinja`：使用 `{% generation %}` / `{% endgeneration %}` 标记包装模型输出，用于仅 SFT 助手损失：思维通道、工具调用模型在它们之后发出的 `<|tool_response>`、内容和回合终止符。模板在模型转弯内呈现的工具响应保留在标记之外。

### `gemma4_v3_training.jinja`

修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v3.jinja`。

### `gemma4_v4_training.jinja`

修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v4.jinja`。

### `gemma4_v5_training.jinja`

修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v5.jinja`。启用思考后，工具响应后的生成提示会预先填充`<|channel>thought\n`，该提示位于标记之外。

### `gemma4_v7_training.jinja`

修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v7.jinja`。在禁用思考的情况下，生成提示会预先填充一个空的思维通道（`<|channel>thought\n<channel|>`），而原始内容不会在对话中呈现：训练模板在最后一条没有思考的用户消息之后将其呈现在模型轮次的标记之外，因此对话会继续生成提示。

### `gemma4_v8_training.jinja`修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v8.jinja`。在禁用思维的情况下，生成提示会预先填充一个空的思维通道 (`<|channel>thought\n<channel|>`)，原始内容不会在对话中呈现：训练模板在最后一条没有思维的用户消息之后将其呈现在模型轮次中的标记之外，因此对话会继续生成提示。

### `gemma4_v9_training.jinja`

修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v9.jinja`。在禁用思维的情况下，生成提示会预先填充一个空的思维通道 (`<|channel>thought\n<channel|>`)，原始内容不会在对话中呈现：训练模板在最后一条没有思维的用户消息之后将其呈现在模型轮次的标记之外，因此对话会继续生成提示。

### `gemma4_v10_training.jinja`修补了 Gemma 4 模板。与`gemma4_training.jinja`相同的差异，应用于`gemma4_v10.jinja`。在禁用思维的情况下，生成提示会预先填充一个空的思维通道 (`<|channel>thought\n<channel|>`)，原始内容不会在对话中呈现：训练模板在最后一条没有思维的用户消息之后将其呈现在模型轮次中的标记之外，因此对话会继续生成提示。启用思考后，工具响应后的生成提示会预先填充`<|channel>thought\n`，该提示位于标记之外。

### `glm4moe_training.jinja`

修补了 GLM-4-MoE 模板。与 `glm4moe.jinja` 的差异：

使用打开下一个回合的角色标记关闭生成块内的每个辅助回合（工具调用后`<|observation|>`，否则`<|user|>`或`<|system|>`）。 GLM 的原始模板没有回合结束标记：回合由下一条消息的角色标记结束，并且 GLM 声明 `<|user|>` 和 `<|observation|>` 作为序列结束标记，因此训练模板将标记附加到辅助回合以将停止标记保留在损失掩码中，并且后续消息不再渲染自己的标记。使用 `{% generation %}` / `{% endgeneration %}` 标记包裹助手消息输出（包括思维块和工具调用），以实现仅 SFT 助手损失。使用`enable_thinking=False`，思维块停留在标记之外，因为生成提示已经以空的`\n<think></think>`结束。

将 `None` 内容（例如使用 `content: None` 的辅助工具调用回合）渲染为空文本，就像 Transformers >= 5.23 所做的那样，而不是文本 `None`。

### `glm4_7_training.jinja` / `glm5_training.jinja` / `glm5_1_training.jinja` / `glm5_2_training.jinja` / `glm5_3_training.jinja` / `glm5_3_flash_training.jinja`

修补了 GLM-4.7、GLM-5、GLM-5.1、GLM-5.2、GLM-5.3 和 GLM-5.3-Flash 模板。与`glm4moe_training.jinja`相同的差异，应用于`glm4_7.jinja`、`glm5.jinja`、`glm5_1.jinja`、`glm5_2.jinja`、`glm5_3.jinja`和`glm5_3_flash.jinja`：每个辅助回合都在生成块内封闭，并带有打开下一个回合的角色标记，辅助输出用`{% generation %}` / `{% endgeneration %}`。这些模板的生成提示总是预先填充思维块的开头（`<think>`，或禁用思维的`</think>`直至GLM-5.1和`<think></think>`从GLM-5.2），因此渲染的思维块的一部分保留在标记之外。如果思维被禁用（GLM-4.7 到 GLM-5.2），整个思维块就会留在它们之外，就像`glm4moe_training.jinja`一样，因为生成提示在`</think>`之后就已经结束了。 GLM-4.7 吨o GLM-5.2 训练模板还将 `None` 内容呈现为空文本，如 `glm4moe_training.jinja`（GLM-5.3 模板已经这样做）。

### `glm5_3_v2_training.jinja` / `glm5_3_flash_v2_training.jinja` / `glm5_3_flash_v3_training.jinja`

修补了早期的 GLM-5.3 和 GLM-5.3-Flash 模板。与`glm5_3_training.jinja`和`glm5_3_flash_training.jinja`相同的差异，应用于`glm5_3_v2.jinja`、`glm5_3_flash_v2.jinja`和`glm5_3_flash_v3.jinja`。 `glm5_3_flash_v2_training.jinja` 还将 `None` 内容渲染为空文本，就像当前的 GLM-5.3 模板一样。

### `qwen3_training.jinja`

修补了 Qwen3 模板。与 `qwen3.jinja` 的差异：

无论消息的位置如何，始终包含思维块。原始版本基于`loop.last`有条件地省略它，这会在附加工具消息时更改辅助渲染，从而破坏前缀保留：

```diff
- {%- if loop.index0 > ns.last_query_index %}
-     {%- if loop.last or (not loop.last and reasoning_content) %}
-         {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
-     {%- else %}
-         {{- '<|im_start|>' + message.role + '\n' + content }}
-     {%- endif %}
- {%- else %}
-     {{- '<|im_start|>' + message.role + '\n' + content }}
- {%- endif %}
+ {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
```

用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。生成提示预先填充的思维块部分（`<think>\n\n</think>\n\n` 和 `enable_thinking=False`）保留在标记之外，因为提示已经以此结束。其他 Qwen3 训练模板的做法与它们自己的生成提示预填充的内容相同，例如`<think>\n`。

### `qwen3_v2_training.jinja`修补了原始 Qwen3 模板（2025 年 5 月之前由 Qwen3 检查点发送，并且仍然由 Qwen3 基础检查点发送）。与`qwen3_training.jinja`相同的差异，应用于`qwen3_v2.jinja`。

### `qwen3_vl_training.jinja`

修补了 Qwen3-VL 模板。与 `qwen3_vl.jinja` 的差异：

用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出（`content` 和 `tool_calls`），以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `gptoss_training.jinja`

修补了 GPT-OSS 模板。与 `gptoss.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。打开回合的`<|start|>assistant`停留在标记之外，因为生成提示已经以其结束。

### `idefics2_training.jinja`

修补了 Idefics2 模板。与 `idefics2.jinja` 的差异：

将助手消息拆分到其自己的分支中，以便 `{% generation %}` / `{% endgeneration %}` 标记包装助手内容。这使得 `return_assistant_tokens_mask=True` 能够为 SFT 辅助损失生成正确的掩模。

### `idefics3_training.jinja`

修补了 Idefics3 模板。与 `idefics3.jinja` 的差异：

将助手消息拆分到其自己的分支中，以便 `{% generation %}` / `{% endgeneration %}` 标记包装助手内容。这使得 `return_assistant_tokens_mask=True` 能够为仅 SFT 助手损失生成正确的掩模。

### `inkling_training.jinja`

修补 Inkling 模板。与 `inkling.jinja` 的差异：捕获每个辅助回合并用 `{% generation %}` / `{% endgeneration %}` 包裹它，以便 `return_assistant_tokens_mask=True` 为仅 SFT 辅助损失生成正确的掩模。该回合的第一个`<|message_model|>`停留在标记之外，因为生成提示已经随之结束；后面的（在推理、文本和工具调用之间）和结束`<|content_model_end_sampling|>`是由模型生成的，所以它们留在里面。

### `laguna_training.jinja`

修补了拉古纳模板。 Diff vs `laguna.jinja`：捕获每个助手回合并发出`<assistant>\n`以及生成提示在`{% generation %}`之前预填充的思维块的开始（`<think>`），并且随着思维禁用整个思维块，因为提示在`</think>`之后已经结束。原始版本在`<assistant>`之前打开其标记，因此仅助理损失训练生成提示。

### `laguna_v2_training.jinja`

修补了拉古纳模板。与`laguna_training.jinja`相同的差异，应用于`laguna_v2.jinja`。

### `laguna_v3_training.jinja`

修补了拉古纳模板。与`laguna_training.jinja`相同的差异，应用于`laguna_v3.jinja`（其生成提示以`<assistant>`开头，没有换行符）。

### `laguna_v4_training.jinja`

修补了拉古纳模板。与`laguna_training.jinja`相同的差异，应用于`laguna_v4.jinja`。

### `lfm2_training.jinja`

修补了 LFM2 模板。与 `lfm2.jinja` 的差异：将统一消息输出线拆分为特定于角色的分支，因此`<|im_start|>assistant\n`提示提示位于生成块外部（它不是由模型生成），而助手的内容和`<|im_end|>\n`（模型必须学习生成并停止）位于内部。用 `{% generation %}` / `{% endgeneration %}` 包裹助手内容，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `lfm2_v2_training.jinja`

修补了 LFM2 模板，稍后修订。与 `lfm2_v2.jinja` 的差异：

在渲染 `tool_calls` 的分支和纯内容分支中，使用 `{% generation %}` / `{% endgeneration %}` 包裹助手输出，以便 `return_assistant_tokens_mask=True` 为 SFT 仅助手损失生成正确的掩码。 `<|im_start|>assistant\n`提示提示位于生成块之外，而内容、工具调用和`<|im_end|>\n`位于生成块内部。

### `lfm2_v3_training.jinja`

修补了 LFM2-24B-A2B 模板，早期版本。与`lfm2_training.jinja`相同的差异，应用于`lfm2_v3.jinja`。

### `llama3_training.jinja`

修补了 Llama 3 模板。与 `llama3.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `llama3_1_training.jinja`修补了 Llama 3.1 模板。 Diff 与 `llama3_1.jinja`：在纯内容分支和工具调用分支中使用 `{% generation %}` / `{% endgeneration %}` 包装助手输出，以便 `return_assistant_tokens_mask=True` 为 SFT 仅助手损失生成正确的掩码。 `<|start_header_id|>assistant<|end_header_id|>\n\n` 提示提示位于生成块外部，而内容或工具调用及其 `<|eot_id|>` / `<|eom_id|>` 位于生成块内部。渲染的文本没有变化。

### `llama3_1_v2_training.jinja`

修补了 Llama 3.1 启动模板。与`llama3_training.jinja`相同的差异，应用于`llama3_1_v2.jinja`。它始终附加的生成提示位于生成块之外。

### `llama3_2_training.jinja`

修补了 Llama 3.2 模板。与`llama3_1_training.jinja`相同的差异，应用于`llama3_2.jinja`。

### `llava_next_training.jinja`

修补了 Llava-Next 模板。与 `llava_next.jinja` 的差异：

- 使用 `{% generation %}` / `{% endgeneration %}` 标记包装助手消息输出，以实现仅 SFT 助手丢失。
- 将`</s>`后面的空间保留在生成块之外。分词器将其合并到下一回合的第一个标记 (`▁[`) 中，否则该标记将被屏蔽为辅助输出，并隐藏屏蔽范围末尾的 `</s>` 停止标记。

### `mistral_training.jinja`修补了米斯特拉尔模板。 Diff vs `mistral.jinja`：用 `{% generation %}` / `{% endgeneration %}` 包裹辅助轮（`[/INST]`、内容和 `</s>` 之后的空格），以便 `return_assistant_tokens_mask=True` 为仅 SFT 辅助损失生成正确的掩码。

### `mistral_v3_training.jinja`

修补了早期的米斯特拉尔模板。 Diff vs `mistral_v3.jinja`：用 `{% generation %}` / `{% endgeneration %}` 包装辅助轮（内容和 `</s>`），以便 `return_assistant_tokens_mask=True` 为仅 SFT 辅助损失生成正确的掩码。

### `mistral_large_4_training.jinja`

修补了 Mistral Large 4 模板。 Diff vs `mistral_large_4.jinja`：与 `mistral_medium_3_5_training.jinja` 相同的更改，用 `{% generation %}` / `{% endgeneration %}` 包装辅助轮（内容、工具调用和轮结束标记），以便 `return_assistant_tokens_mask=True` 为 SFT 仅辅助损失生成正确的掩码。

### `mistral_medium_3_5_training.jinja`

修补了 Mistral Medium 3.5 模板。与 `mistral_medium_3_5.jinja` 的差异：原始版本已经保留了前缀，因此唯一的变化是用 `{% generation %}` / `{% endgeneration %}` 包装辅助轮（内容、工具调用和轮结束标记），以便 `return_assistant_tokens_mask=True` 为 SFT 仅辅助损失生成正确的掩码。

### `muse_glimmer_training.jinja`修补了 Muse Glimmer 模板。 Diff vs `muse_glimmer.jinja`：用 `{% generation %}` / `{% endgeneration %}` 包裹整个辅助分支（回合中的每个 ATEM 通道），以便 `return_assistant_tokens_mask=True` 为仅 SFT 辅助损失生成正确的掩模。打开回合的`<|start|>assistant`停留在标记之外，因为生成提示已经以其结束。

### `muse_glimmer_v2_training.jinja`

修补了 Muse Glimmer 模板。与`muse_glimmer_training.jinja`相同的差异，应用于`muse_glimmer_v2.jinja`。

### `muse_spark_training.jinja`

修补了 Muse Spark Open 模板。差异与`muse_spark.jinja`：原版的`{% generation %}`标记还覆盖了打开回合的`<|start|>assistant`，生成提示已经以该回合结束。训练模板在标记之前发出它，因此 `return_assistant_tokens_mask=True` 不会训练它。渲染的文本没有变化。也用于 `muse_spark_v2.jinja`，Hub 仓库自从采用此模板后就发布了它。

### `muse_spark_v3_training.jinja`

修补了 Muse Spark Open 模板。与 `muse_spark_v3.jinja` 相同，标题注释为 `muse_spark_training.jinja`：Hub 模板已将 `<|start|>assistant` 保留在其 `{% generation %}` 标记之外。

### `nemotron_3_nano_training.jinja`修补 Nemotron Nano 模板。与 `nemotron_3_nano.jinja` 的差异：原始版本已经保留前缀，因此更改是使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手丢失生成正确的掩码。生成提示预先填充的思维块部分（`<think>\n`，或 `<think></think>` 与 `enable_thinking=False`）保留在标记之外，因为提示已以此结束。

### `nemotron_3_super_training.jinja`

修补了 Nemotron 超级模板。差异与`nemotron_3_super.jinja`：与`nemotron_3_nano_training.jinja`相同 - 原始版本已经保留前缀，因此更改是用`{% generation %}`/`{% endgeneration %}`包装助手消息输出，以便`return_assistant_tokens_mask=True`为仅SFT助手丢失生成正确的掩码。生成提示预先填充的思维块部分（`<think>\n`，或 `<think></think>` 与 `enable_thinking=False`）保留在标记之外，因为提示已以此结束。

### `nemotron_3_ultra_training.jinja`已修补 Nemotron Ultra 模板。差异与`nemotron_3_ultra.jinja`：与`nemotron_3_nano_training.jinja`相同 - 原始版本已经保留前缀，因此更改是使用`{% generation %}`/`{% endgeneration %}`包装助手消息输出，以便`return_assistant_tokens_mask=True`为仅SFT助手丢失生成正确的掩码。生成提示预先填充的思维块部分（`<think>\n`，或 `<think></think>` 与 `enable_thinking=False`）保留在标记之外，因为提示已经以此结束。

### `nemotron_3_5_lightning_training.jinja`

修补了 Nemotron 3.5 Lightning 模板。差异与`nemotron_3_5_lightning.jinja`：与`nemotron_3_nano_training.jinja`相同 - 原始版本已经保留前缀，因此更改是使用`{% generation %}` / `{% endgeneration %}`包装助手消息输出，以便`return_assistant_tokens_mask=True`为仅SFT助手丢失生成正确的掩码。生成提示预先填充的思维块部分（`<think>\n`，或 `<think></think>` 与 `enable_thinking=False`）保留在标记之外，因为提示已以此结束。

### `olmo3_instruct_training.jinja`

修补了 OLMo 3 指令模板。 Diff vs `olmo3_instruct.jinja`：用 `<|im_end|>\n` 关闭每个助手回合，原始版本用 EOS 代币关闭最后一个回合（这会破坏前缀保留），并用 `{% generation %}` / `{% endgeneration %}` 包装助手输出。

### `olmo3_instruct_v2_training.jinja`

修补了 OLMo 3 指令模板。与`olmo3_instruct_training.jinja`相同的差异，应用于`olmo3_instruct_v2.jinja`。

### `olmo3_instruct_v3_training.jinja`修补了 OLMo 3 指令模板。与`olmo3_instruct_training.jinja`相同的差异，应用于`olmo3_instruct_v3.jinja`。

### `olmo3_think_training.jinja`

修补了 OLMo 3 Think 模板。 Diff 与 `olmo3_think.jinja`：用 `{% generation %}` / `{% endgeneration %}` 包装助手输出，并将生成提示预填充的 `<think>` 留在它们之外。

### `olmo3_think_v2_training.jinja`

修补了 OLMo 3 Think 模板。与`olmo3_think_training.jinja`相同的差异，应用于`olmo3_think_v2.jinja`。

### `olmo3_think_v3_training.jinja`

修补了 OLMo 3 Think 模板。与`olmo3_think_training.jinja`相同的差异，应用于`olmo3_think_v3.jinja`。

### `phi3_training.jinja`

修补了 Phi-3 模板。与 `phi3.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `phi3_5_training.jinja`

修补了 Phi-3.5 模板。与 `phi3_5.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `phi4_training.jinja`

修补了 Phi-4 模板。与 `phi4.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `phi4_mini_training.jinja`

修补了 Phi-4-mini 模板。与 `phi4_mini.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `phi4_mini_reasoning_training.jinja`

修补了 Phi-4-迷你推理模板。与 `phi4_mini_reasoning.jinja` 的差异：使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `qwen2_training.jinja`

修补了 Qwen2 模板（也用于 Qwen1.5，它附带相同的模板）。 Diff vs `qwen2.jinja`：将助手消息拆分为自己的分支，并将其内容和 `<|im_end|>` 与 `{% generation %}` / `{% endgeneration %}` 包装在一起，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。 `<|im_start|>assistant` 之后的 `\n` 留在标记之外，因为生成提示已经以其结束。

### `qwen2_base_training.jinja`

修补了Qwen2基本模板（由基本检查点使用，例如`Qwen2-7B`和`Qwen1.5-7B`，其模板仅与默认系统提示中的指令不同）。与`qwen2_training.jinja`相同的差异，应用于`qwen2_base.jinja`。

### `qwen2_5_training.jinja`

修补了 Qwen2.5 模板。与 `qwen2_5.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。 `<|im_start|>assistant` 之后的 `\n` 留在标记之外，因为生成提示已经以其结束。

### `qwen2_5_v2_training.jinja`修补了发布日的 Qwen2.5 模板（由 Qwen2.5 指令检查点（例如 `Qwen2.5-Coder-7B-Instruct`）在第一天发布，并且仍然由他们的一些重新上传）。与`qwen2_5_training.jinja`相同的差异，应用于`qwen2_5_v2.jinja`。

### `qwen2_5_base_training.jinja`

修补了 Qwen2.5 基本模板（用于基本检查点，例如`Qwen2.5-0.5B`，其模板仅与默认系统提示中的指示模板不同）。与`qwen2_5_training.jinja`相同的差异，应用于`qwen2_5_base.jinja`。

### `qwen2_5_vl_training.jinja`

修补了 Qwen2.5-VL 模板（也用于 Qwen2-VL，它提供了字节相同的模板）。与 `qwen2_5_vl.jinja` 的差异：

将助手消息拆分到其自己的分支中，以便 `{% generation %}` / `{% endgeneration %}` 标记包装助手内容。  这使得 `return_assistant_tokens_mask=True` 能够为仅 SFT 助手损失生成正确的掩模。

### `qwen3_instruct_2507_training.jinja`

修补了 Qwen3-Instruct-2507 模板（由 `Qwen3-4B-Instruct-2507` 等模型使用，该模型提供了更简单的 Qwen3 变体，没有 `reasoning_content` / `<think>` 解析、`multi_step_tool` 跟踪或 `enable_thinking` 标志）。与 `qwen3_instruct_2507.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。

### `qwen3_instruct_2507_v2_training.jinja`修补了原始 Qwen3-Instruct-2507 模板（2025 年 9 月之前由 Qwen3-Instruct-2507 检查点发送）。与 `qwen3_training.jinja` 相同的差异，应用于 `qwen3_instruct_2507_v2.jinja`，没有 `enable_thinking` 预填充处理，因为该模板没有 `enable_thinking` 标志。

### `qwen3_thinking_2507_training.jinja`

修补了 Qwen3-Thinking-2507 模板（由`Qwen3-4B-Thinking-2507`等模型使用，它在生成提示中预先填充`<think>\n`）。 Diff vs `qwen3_thinking_2507.jinja`：与 `qwen3_training.jinja` 相同的一组更改，它删除了 `loop.index0 > ns.last_query_index` 条件，因此思维块始终被发出（前缀保留），并使用 `{% generation %}` / `{% endgeneration %}` 标记包装辅助输出，以实现仅 SFT 辅助损失。

### `qwen3_5_think_training.jinja` / `qwen3_5_nothink_training.jinja`

修补了 Qwen3.5 模板，使其在两种风格之间具有共享逻辑（它们仅在 `enable_thinking` 标志的默认值上有所不同）：

- `qwen3_5_think_training.jinja` 默认启用思考，由 Qwen3.5-4B 及更大版本使用。
- `qwen3_5_nothink_training.jinja` 默认为禁用思考，由 Qwen3.5-2B 及更小版本使用。

Diff vs `qwen3_5_think.jinja` / `qwen3_5_nothink.jinja`：与 `qwen3_training.jinja` 相同（删除 `loop.index0 > ns.last_query_index` 条件，以便始终发出思维块，将助手输出包装在 `{% generation %}` / `{% endgeneration %}` 中）。

### `qwen3_6_training.jinja`修补了 Qwen3.6 模板。 Diff vs `qwen3_6.jinja`：与 `qwen3_training.jinja` 相同（删除 `loop.index0 > ns.last_query_index` 条件，以便始终发出思维块，将助手输出包装在 `{% generation %}` / `{% endgeneration %}` 中）。

### `qwen3_8_training.jinja`

修补了 Qwen3.8 模板。 Diff 与 `qwen3_8.jinja`：删除 `preserve_thinking` / `loop.index0 > ns.last_query_index` 条件，以便始终发出思维块 — 即使调用者传递 `preserve_thinking=False`，前缀保留也保持不变 — 并用 `{% generation %}` / `{% endgeneration %}` 标记包装助手输出，以实现仅 SFT 助手损失，其中部分为生成提示预先填充了他们之外的思维障碍。

### `qwen3_coder_training.jinja`

修补了 Qwen3-Coder 模板。与 `qwen3_coder.jinja` 的差异：

使用 `{% generation %}` / `{% endgeneration %}` 包装助手消息输出，包括工具调用，以便 `return_assistant_tokens_mask=True` 为仅 SFT 助手损失生成正确的掩码。 `<|im_start|>assistant` 之后的 `\n` 留在标记之外，因为生成提示已经以其结束。

### `qwen3_coder_v2_training.jinja`

修补了原始 Qwen3-Coder 模板。与`qwen3_coder_training.jinja`相同的差异，应用于`qwen3_coder_v2.jinja`。

### `qwen3_coder_next_training.jinja`

修补了 Qwen3-Coder-Next 模板。与`qwen3_coder_training.jinja`相同的差异，应用于`qwen3_coder_next.jinja`。

### `smollm2_training.jinja`

修补了 SmolLM2 模板。与 `smollm2.jinja` 的差异：将助手消息拆分到其自己的分支中，以便 `{% generation %}` / `{% endgeneration %}` 标记包装助手内容。这使得 `return_assistant_tokens_mask=True` 能够为仅 SFT 助手损失生成正确的掩模。

### `smolvlm_training.jinja`

修补了 SmolVLM 模板（也用于 [be92141](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/commit/be92141c8d) 之前的 SmolVLM2-2.2B-Instruct 和 [4cde9d2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/commit/4cde9d208e) 之前的 SmolVLM2-500M-Video-Instruct，它们提供了字节相同的模板）。与 `smolvlm.jinja` 的差异：

将助手消息拆分到其自己的分支中，以便 `{% generation %}` / `{% endgeneration %}` 标记包装助手内容。这使得 `return_assistant_tokens_mask=True` 能够为仅 SFT 助手损失生成正确的掩模。

### `smolvlm_v2_training.jinja`

修补了 SmolVLM2 模板。与`smolvlm_training.jinja`相同的差异，应用于`smolvlm_v2.jinja`。

## 相关实用程序

请参阅 [Chat Template Utilities](chat_template_utils) 了解在这些模板上运行的辅助函数（[clone_chat_template()](/docs/trl/v1.20.0/en/chat_template_utils#trl.clone_chat_template)、`is_chat_template_prefix_preserving`、[get_training_chat_template()](/docs/trl/v1.20.0/en/chat_template_utils#trl.get_training_chat_template)）。

### 数据集格式
https://huggingface.co/docs/trl/v1.20.0/dataset_formats.md

# 数据集格式和类型

本指南概述了 TRL 中每个训练器支持的数据集格式和类型。

## 数据集格式和类型概述- 数据集的*格式*是指数据的结构方式，通常分为*标准*或*会话*。
- *类型*与数据集设计的特定任务相关联，例如*仅提示*或*偏好*。每种类型都以其列为特征，这些列根据任务而变化，如表中所示。

|类型\格式|标准|对话 |
| --- | --- | --- |
|语言建模| ``` {"text": "The sky is blue."} ``` | ``` {"messages": [{"role": "user", "content": "What color is the sky?"},               {"role": "assistant", "content": "It is blue."}]} ``` |
|仅提示 | ``` {"prompt": "The sky is"} ``` | ``` {"prompt": [{"role": "user", "content": "What color is the sky?"}]} ``` |
|快速完成 | ``` {"prompt": "The sky is",  "completion": " blue."} ``` | ``` {"prompt": [{"role": "user", "content": "What color is the sky?"}],  "completion": [{"role": "assistant", "content": "It is blue."}]} ``` |
|偏好 | ``` {"prompt": "The sky is",  "chosen": " blue.",  "rejected": " green."} ``` 或者，带有隐式提示：``` {"chosen": "The sky is blue.",  "rejected": "The sky is green."} ``` | ``` {"prompt": [{"role": "user", "content": "What color is the sky?"}],  "chosen": [{"role": "assistant", "content": "It is blue."}],  "rejected": [{"role": "assistant", "content": "It is green."}]} ``` 或者，带有隐式提示：``` {"chosen": [{"role": "user", "content": "What color is the sky?"},               {"role": "assistant", "content": "It is blue."}],  "rejected": [{"role": "user", "content": "What color is the sky?"},                 {"role": "assistant", "content": "It is green."}]} ``` |

### 格式

#### 标准

标准数据集格式通常由纯文本字符串组成。数据集中的列因任务而异。这是 TRL 培训师所期望的格式。以下是不同任务的标准数据集格式的示例：

```python
# Language modeling
language_modeling_example = {"text": "The sky is blue."}
# Preference
preference_example = {"prompt": "The sky is", "chosen": " blue.", "rejected": " green."}
# Unpaired preference
unpaired_preference_example = {"prompt": "The sky is", "completion": " blue.", "label": True}
```

#### 对话

会话数据集用于涉及用户和助手之间的对话或聊天交互的任务。与标准数据集格式不同，它们包含消息序列，其中每条消息都有一个`role`（例如`"user"`或`"assistant"`）和`content`（消息文本）。

```python
messages = [
    {"role": "user", "content": "Hello, how are you?"},
    {"role": "assistant", "content": "I'm doing great. How can I help you today?"},
    {"role": "user", "content": "I'd like to show off how chat templating works!"},
]
```就像标准数据集一样，会话数据集中的列因任务而异。以下是针对不同任务的会话数据集格式的示例：

```python
# Prompt-completion
prompt_completion_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}],
                             "completion": [{"role": "assistant", "content": "It is blue."}]}
# Preference
preference_example = {
    "prompt": [{"role": "user", "content": "What color is the sky?"}],
    "chosen": [{"role": "assistant", "content": "It is blue."}],
    "rejected": [{"role": "assistant", "content": "It is green."}],
}
```

#### 工具调用

一些聊天模板支持*工具调用*，这允许模型在生成过程中与外部函数（称为**工具**）进行交互。这扩展了模型的对话功能，使其能够在决定调用工具时输出 `"tool_calls"` 字段而不是标准 `"content"` 消息。

助手发起工具调用后，工具执行并返回其输出。然后，助理可以处理该输出并相应地继续对话。

这是工具调用交互的一个简单示例：

```python
messages = [
    {"role": "user", "content": "Turn on the living room lights."},
    {"role": "assistant", "tool_calls": [
        {"type": "function", "function": {
            "name": "control_light",
            "arguments": {"room": "living room", "state": "on"}
        }}]
    },
    {"role": "tool", "name": "control_light", "content": "The lights in the living room are now on."},
    {"role": "assistant", "content": "Done!"}
]
```

在通过工具调用准备用于监督微调 (SFT) 的数据集时，数据集包含名为 `tools` 的附加列非常重要。此列包含模型可用工具的列表，聊天模板通常使用该工具来构建系统提示。这些工具必须以编码的 JSON 模式格式指定。您可以使用 `get_json_schema` 实用程序从 Python 函数签名自动生成此架构：

```python
import json
from transformers.utils import get_json_schema

def control_light(room: str, state: str) -> str:
    """
    Controls the lights in a room.

    Args:
        room: The name of the room.
        state: The desired state of the light ("on" or "off").

    Returns:
        str: A message indicating the new state of the lights.
    """
    return f"The lights in {room} are now {state}."

# Generate JSON schema
json_schema = get_json_schema(control_light)
```

生成的模式如下所示：

```python
{"type": "function", "function": {"name": "control_light", "description": "Controls the lights in a room.", "parameters": {"type": "object", "properties": {"room": {"type": "string", "description": "The name of the room."}, "state": {"type": "string", "description": "The desired state of the light (\"on\" or \"off\")."}}, "required": ["room", "state"]}, "return": {"type": "string", "description": "str: A message indicating the new state of the lights."}}}
```

SFT 的完整数据集条目可能如下所示：

```python
{"messages": messages, "tools": [json_schema]}
```

要获得 `Dataset`，您需要使用 `Json()` 类型作为工具参数，因为它们是任意 JSON 对象，而不是具有固定字段和类型的字典：

```python
from datasets import Dataset

data = [
    {"messages": messages1, "tools": [json_schema1]},
    {"messages": messages2, "tools": [json_schema2]},
]
# auto-apply the Json() type
dataset = Dataset.from_list(data, on_mixed_types="use_json")

# or specify the features manually
from datasets import Features, Json, List, Value

features = Features(
    {
        "messages": List({"role": Value("string"), "content": Value("string"), "tool_calls": List(Json())}),
        "tools": List(Json()),
    }
)
dataset = Dataset.from_list(data, features=features)
```

在旧版本的 `datasets` (<4.7.0) that don't have the ⟦T614⟧ type, you should store ⟦T615⟧ as a JSON ⟦T616⟧ (with ⟦T617⟧):

⟦T21⟧

For more detailed information on tool calling, refer to the ⟦T680⟧ and the blog post ⟦T681⟧.

### Harmony

The ⟦T682⟧ was introduced with the ⟦T683⟧. It extends the conversational format by adding richer structure for reasoning, function calls, and metadata about the model’s behavior. Key features include:

- **Developer role** – Provides high level instructions (similar to a system prompt) and lists available tools.
- **Channels** – Separate types of assistant output into distinct streams:

  - ⟦T619⟧ – for internal reasoning, from the key ⟦T620⟧
  - ⟦T621⟧ – for the user-facing answer, from the key ⟦T622⟧
  - ⟦T623⟧ – for tool calls or meta notes

- **Reasoning effort** – Signals how much thinking the model should show (e.g., ⟦T624⟧, ⟦T625⟧, ⟦T626⟧).
- **Model identity** – Explicitly defines the assistant’s persona.

⟦T22⟧

This produces:

⟦T23⟧

For full details on message structure, supported fields, and advanced usage, see the ⟦T684⟧.

### Types

#### Language modeling

A language modeling dataset consists of a column ⟦T627⟧ (or ⟦T628⟧ for conversational datasets) containing a full sequence of text.

⟦T24⟧

#### Prompt-only

In a prompt-only dataset, only the initial prompt (the question or partial sentence) is provided under the key ⟦T629⟧. The training typically involves generating completion based on this prompt, where the model learns to continue or complete the given input.

⟦T25⟧

For examples of prompt-only datasets, refer to the ⟦T685⟧.

> [!TIP]
> 虽然仅提示和语言建模类型相似，但它们在处理输入的方式上有所不同。在仅提示类型中，提示表示期望模型完成或继续的部分输入，而在语言建模类型中，输入被视为完整的句子或序列。 TRL 对这两种类型的处理方式不同。下面的示例显示了每种类型的 `apply_chat_template` 函数的输出差异：
>
> ```python
> from transformers import AutoTokenizer
> from trl import apply_chat_template
>
> tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-128k-instruct")
>
> # Example for prompt-only type
> prompt_only_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}]}
> apply_chat_template(prompt_only_example, tokenizer)
> # Output: {'prompt': '<|user|>\nWhat color is the sky?<|end|>\n<|assistant|>\n'}
>
> # Example for language modeling type
> lm_example = {"messages": [{"role": "user", "content": "What color is the sky?"}]}
> apply_chat_template(lm_example, tokenizer)
> # Output: {'text': '<|user|>\nWhat color is the sky?<|end|>\n<|endoftext|>'}
> ```
>
> - 仅提示输出包括 `'<|assistant|>\n'`，表示助手的回合开始并期望模型生成完成。> - 相反，语言建模输出将输入视为完整序列并以 `'<|endoftext|>'` 终止，表示文本结束并且不期望任何其他内容。

#### 快速完成

提示完成数据集包括`"prompt"`和`"completion"`。

```python
# Standard format
prompt_completion_example = {"prompt": "The sky is", "completion": " blue."}
# Conversational format
prompt_completion_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}],
                             "completion": [{"role": "assistant", "content": "It is blue."}]}
```

有关提示完成数据集的示例，请参阅[Prompt-completion datasets collection](https://huggingface.co/collections/trl-lib/prompt-completion-datasets-677ea2bb20bbb6bdccada216)。

#### 偏好

偏好数据集用于训练模型在同一提示的两个或多个可能完成之间进行选择的任务。该数据集包括一个`"prompt"`、一个`"chosen"`补全和一个`"rejected"`补全。该模型经过训练，可以选择 `"chosen"` 响应而不是 `"rejected"` 响应。
某些数据集可能不包含 `"prompt"` 列，在这种情况下，提示是隐式的并直接包含在 `"chosen"` 和 `"rejected"` 补全中。我们建议尽可能使用明确的提示。

```python
# Standard format
## Explicit prompt (recommended)
preference_example = {"prompt": "The sky is", "chosen": " blue.", "rejected": " green."}
# Implicit prompt
preference_example = {"chosen": "The sky is blue.", "rejected": "The sky is green."}

# Conversational format
## Explicit prompt (recommended)
preference_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}],
                      "chosen": [{"role": "assistant", "content": "It is blue."}],
                      "rejected": [{"role": "assistant", "content": "It is green."}]}
## Implicit prompt
preference_example = {"chosen": [{"role": "user", "content": "What color is the sky?"},
                                 {"role": "assistant", "content": "It is blue."}],
                      "rejected": [{"role": "user", "content": "What color is the sky?"},
                                   {"role": "assistant", "content": "It is green."}]}
```

有关偏好数据集的示例，请参阅[Preference datasets collection](https://huggingface.co/collections/trl-lib/preference-datasets-677e99b581018fcad9abd82c)。

一些偏好数据集可以通过[the tag ⟦T643⟧ on Hugging Face Hub](https://huggingface.co/datasets?other=dpo)找到。您还可以探索 [librarian-bots' DPO Collections](https://huggingface.co/collections/librarian-bots/direct-preference-optimization-datasets-66964b12835f46289b6ef2fc) 来识别偏好数据集。

#### 未配对的偏好未配对的偏好数据集与偏好数据集类似，但它不是为同一提示提供 `"chosen"` 和 `"rejected"` 补全，而是包含单个 `"completion"` 和 `"label"` 指示补全是否是首选。

```python
# Standard format
unpaired_preference_example = {"prompt": "The sky is", "completion": " blue.", "label": True}
# Conversational format
unpaired_preference_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}],
                               "completion": [{"role": "assistant", "content": "It is blue."}],
                               "label": True}
```

有关未配对偏好数据集的示例，请参阅[Unpaired preference datasets collection](https://huggingface.co/collections/trl-lib/unpaired-preference-datasets-677ea22bf5f528c125b0bcdf)。

## 使用哪种数据集类型？

选择正确的数据集类型取决于您正在执行的任务以及您正在使用的 TRL 训练器的具体要求。以下是每个 TRL 训练器支持的数据集类型的简要概述。

|培训师|预期数据集类型 |
| --- | --- |
| [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) | [Prompt-only](#prompt-only) |
| [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) | [Prompt-only](#prompt-only) |
| [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) | [Preference (explicit prompt recommended)](#preference) |
| [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) | [Prompt-only](#prompt-only) |
| [KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer) | [Unpaired preference](#unpaired-preference) 或 [Preference (explicit prompt recommended)](#preference) |
| [RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer) | [Preference (implicit prompt recommended)](#preference) |
| [RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer) | [Prompt-only](#prompt-only) |
| [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) | [Language modeling](#language-modeling) 或 [Prompt-completion](#prompt-completion) |
| [experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer) | [Preference (explicit prompt recommended)](#preference) |
| [experimental.gkd.GKDTrainer](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDTrainer) | [Prompt-completion](#prompt-completion) |
| [experimental.online_dpo.OnlineDPOTrainer](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOTrainer) | [Prompt-only](#prompt-only) |
| [experimental.orpo.ORPOTrainer](/docs/trl/v1.20.0/en/orpo_trainer#trl.experimental.orpo.ORPOTrainer) | [Preference (explicit prompt recommended)](#preference) |

## 使用任何具有 TRL 的数据集：预处理和转换

许多数据集采用针对特定任务定制的格式，这些格式可能与 TRL 不直接兼容。要将此类数据集与 TRL 一起使用，您可能需要对其进行预处理并将其转换为所需的格式。为了使这更容易，我们提供了一组涵盖常见数据集转换的[example scripts](https://github.com/huggingface/trl/tree/main/examples/datasets)。

### 示例：UltraFeedback 数据集

我们以[UltraFeedback dataset](https://huggingface.co/datasets/openbmb/UltraFeedback)为例。这是数据集的预览：

[https://huggingface.co/datasets/openbmb/UltraFeedback/embed/viewer/default/train](https://huggingface.co/datasets/openbmb/UltraFeedback/embed/viewer/default/train)

如上所示，数据集格式与预期结构不匹配。它不是对话格式，列名称不同，结果涉及不同的模型（例如，Bard、GPT-4）和方面（例如，“乐于助人”、“诚实”）。

通过使用提供的转换脚本[⟦T648⟧](https://github.com/huggingface/trl/tree/main/examples/datasets/ultrafeedback.py)，您可以将此数据集转换为不配对的偏好类型，并将其推送到Hub：

```sh
python examples/datasets/ultrafeedback.py --push_to_hub --repo_id trl-lib/ultrafeedback-gpt-3.5-turbo-helpfulness
```

转换后，数据集将如下所示：

[https://huggingface.co/datasets/trl-lib/ultrafeedback-gpt-3.5-turbo-helpfulness/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/ultrafeedback-gpt-3.5-turbo-helpfulness/embed/viewer/default/train?row=0)

现在，您可以将此数据集与 TRL 一起使用！

通过调整提供的脚本或创建您自己的脚本，您可以将任何数据集转换为与 TRL 兼容的格式。

## 转换数据集类型的实用程序

本部分提供示例代码来帮助您在不同数据集类型之间进行转换。虽然可以在应用聊天模板（即标准格式）后执行一些转换，但我们建议在应用聊天模板之前执行转换，以确保其一致工作。为简单起见，下面的一些示例不遵循此建议并使用标准格式。但是，转换可以直接应用于会话格式而无需修改。

|从 \ 到 |语言建模|快速完成 |仅提示 |带有隐式提示的偏好|偏好 |未配对的偏好 |
| --- | --- | --- | --- | --- | --- | --- |
|语言建模|不适用 |不适用 |不适用 |不适用 |不适用 |不适用 |
|快速完成 | [🔗](#from-prompt-completion-to-language-modeling-dataset) |不适用 | [🔗](#from-prompt-completion-to-prompt-only-dataset) |不适用 |不适用 |不适用 |
|仅提示 |不适用 |不适用 |不适用 |不适用 |不适用 |不适用 |
|带有隐式提示的偏好| [🔗](#from-preference-with-implicit-prompt-to-language-modeling-dataset) | [🔗](#from-preference-with-implicit-prompt-to-prompt-completion-dataset) | [🔗](#from-preference-with-implicit-prompt-to-prompt-only-dataset) |不适用 | [🔗](#from-implicit-to-explicit-prompt-preference-dataset) | [🔗](#from-preference-with-implicit-prompt-to-unpaired-preference-dataset) |
|偏好 | [🔗](#from-preference-to-language-modeling-dataset) | [🔗](#from-preference-to-prompt-completion-dataset) | [🔗](#from-preference-to-prompt-only-dataset) | [🔗](#from-explicit-to-implicit-prompt-preference-dataset) |不适用 | [🔗](#from-preference-to-unpaired-preference-dataset) |
|未配对的偏好 | [🔗](#from-unpaired-preference-to-language-modeling-dataset) | [🔗](#from-unpaired-preference-to-prompt-completion-dataset) | [🔗](#from-unpaired-preference-to-prompt-only-dataset) |不适用 |不适用 |不适用 |

### 从提示完成到语言建模数据集

要将提示完成数据集转换为语言建模数据集，请连接提示和完成。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is"],
    "completion": [" blue.", " in the sky."],
})

def concat_prompt_completion(example):
    return {"text": example["prompt"] + example["completion"]}

dataset = dataset.map(concat_prompt_completion, remove_columns=["prompt", "completion"])
```

```python
>>> dataset[0]
{'text': 'The sky is blue.'}
```

### 从提示完成到仅提示数据集

要将提示完成数据集转换为仅提示数据集，请删除完成。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is"],
    "completion": [" blue.", " in the sky."],
})

dataset = dataset.remove_columns("completion")
```

```python
>>> dataset[0]
{'prompt': 'The sky is'}
```

### 从带有隐式提示的偏好到语言建模数据集要将具有隐式提示数据集的首选项转换为语言建模数据集，请删除拒绝的列，并将列 `"chosen"` 重命名为 `"text"`。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "chosen": ["The sky is blue.", "The sun is in the sky."],
    "rejected": ["The sky is green.", "The sun is in the sea."],
})

dataset = dataset.rename_column("chosen", "text").remove_columns("rejected")
```

```python
>>> dataset[0]
{'text': 'The sky is blue.'}
```

### 从带有隐式提示的偏好到提示完成数据集

要将带有隐式提示的首选项数据集转换为提示完成数据集，请提取带有 [extract_prompt()](/docs/trl/v1.20.0/en/data_utils#trl.extract_prompt) 的提示，删除拒绝的，并将列 `"chosen"` 重命名为 `"completion"`。

```python
from datasets import Dataset
from trl import extract_prompt

dataset = Dataset.from_dict({
    "chosen": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is blue."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sky."}],
    ],
    "rejected": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is green."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sea."}],
    ],
})
dataset = dataset.map(extract_prompt).remove_columns("rejected").rename_column("chosen", "completion")
```

```python
>>> dataset[0]
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}], 'completion': [{'role': 'assistant', 'content': 'It is blue.'}]}
```

### 从带有隐式提示的偏好到仅提示的数据集

要将带有隐式提示的偏好数据集转换为仅提示数据集，请使用 [extract_prompt()](/docs/trl/v1.20.0/en/data_utils#trl.extract_prompt) 提取提示，并删除拒绝的和选择的。

```python
from datasets import Dataset
from trl import extract_prompt

dataset = Dataset.from_dict({
    "chosen": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is blue."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sky."}],
    ],
    "rejected": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is green."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sea."}],
    ],
})
dataset = dataset.map(extract_prompt).remove_columns(["chosen", "rejected"])
```

```python
>>> dataset[0]
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}]}
```

### 从隐式到显式的提示偏好数据集

要将具有隐式提示的偏好数据集转换为具有显式提示的偏好数据集，请使用 [extract_prompt()](/docs/trl/v1.20.0/en/data_utils#trl.extract_prompt) 提取提示。

```python
from datasets import Dataset
from trl import extract_prompt

dataset = Dataset.from_dict({
    "chosen": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is blue."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sky."}],
    ],
    "rejected": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is green."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sea."}],
    ],
})

dataset = dataset.map(extract_prompt)
```

```python
>>> dataset[0]
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
 'chosen': [{'role': 'assistant', 'content': 'It is blue.'}],
 'rejected': [{'role': 'assistant', 'content': 'It is green.'}]}
```

### 从带有隐式提示的偏好到不配对的偏好数据集

要将带有隐式提示的偏好数据集转换为未配对的偏好数据集，请使用 [extract_prompt()](/docs/trl/v1.20.0/en/data_utils#trl.extract_prompt) 提取提示，并使用 [unpair_preference_dataset()](/docs/trl/v1.20.0/en/data_utils#trl.unpair_preference_dataset) 取消数据集配对。

```python
from datasets import Dataset
from trl import extract_prompt, unpair_preference_dataset

dataset = Dataset.from_dict({
    "chosen": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is blue."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sky."}],
    ],
    "rejected": [
        [{"role": "user", "content": "What color is the sky?"}, {"role": "assistant", "content": "It is green."}],
        [{"role": "user", "content": "Where is the sun?"}, {"role": "assistant", "content": "In the sea."}],
    ],
})

dataset = dataset.map(extract_prompt)
dataset = unpair_preference_dataset(dataset)
```

```python
>>> dataset[0]
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
 'completion': [{'role': 'assistant', 'content': 'It is blue.'}],
 'label': True}
```> [!警告]
> 请记住，偏好数据集中的 `"chosen"` 和 `"rejected"` 完成度可能好也可能坏。
> 在申请[unpair_preference_dataset()](/docs/trl/v1.20.0/en/data_utils#trl.unpair_preference_dataset)之前，请确保所有`"chosen"`完成情况都可以标记为良好，所有`"rejected"`完成情况可以标记为不好。
> 这可以通过检查每个完成的绝对评级来确保，例如来自奖励模型。

### 从偏好到语言建模数据集

要将偏好数据集转换为语言建模数据集，请删除拒绝的数据集，将提示和选择的数据集连接到 `"text"` 列中。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is"],
    "chosen": [" blue.", " in the sky."],
    "rejected": [" green.", " in the sea."],
})

def concat_prompt_chosen(example):
    return {"text": example["prompt"] + example["chosen"]}

dataset = dataset.map(concat_prompt_chosen, remove_columns=["prompt", "chosen", "rejected"])
```

```python
>>> dataset[0]
{'text': 'The sky is blue.'}
```

### 从偏好到提示完成数据集

要将首选项数据集转换为提示完成数据集，请删除拒绝的数据集，并将列 `"chosen"` 重命名为 `"completion"`。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is"],
    "chosen": [" blue.", " in the sky."],
    "rejected": [" green.", " in the sea."],
})

dataset = dataset.remove_columns("rejected").rename_column("chosen", "completion")
```

```python
>>> dataset[0]
{'prompt': 'The sky is', 'completion': ' blue.'}
```

### 从偏好到仅提示数据集

要将首选项数据集转换为仅提示数据集，请删除拒绝的数据集和选择的数据集。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is"],
    "chosen": [" blue.", " in the sky."],
    "rejected": [" green.", " in the sea."],
})

dataset = dataset.remove_columns(["chosen", "rejected"])
```

```python
>>> dataset[0]
{'prompt': 'The sky is'}
```

### 从显式到隐式提示偏好数据集

要将具有显式提示的首选项数据集转换为具有隐式提示的首选项数据集，请将提示连接到已选择和已拒绝，然后删除提示。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": [
        [{"role": "user", "content": "What color is the sky?"}],
        [{"role": "user", "content": "Where is the sun?"}],
    ],
    "chosen": [
        [{"role": "assistant", "content": "It is blue."}],
        [{"role": "assistant", "content": "In the sky."}],
    ],
    "rejected": [
        [{"role": "assistant", "content": "It is green."}],
        [{"role": "assistant", "content": "In the sea."}],
    ],
})

def concat_prompt_to_completions(example):
    return {"chosen": example["prompt"] + example["chosen"], "rejected": example["prompt"] + example["rejected"]}

dataset = dataset.map(concat_prompt_to_completions, remove_columns="prompt")
```

```python
>>> dataset[0]
{'chosen': [{'role': 'user', 'content': 'What color is the sky?'}, {'role': 'assistant', 'content': 'It is blue.'}],
 'rejected': [{'role': 'user', 'content': 'What color is the sky?'}, {'role': 'assistant', 'content': 'It is green.'}]}
```

### 从偏好到不配对的偏好数据集要将数据集转换为未配对的偏好数据集，请取消数据集与 [unpair_preference_dataset()](/docs/trl/v1.20.0/en/data_utils#trl.unpair_preference_dataset) 的配对。

```python
from datasets import Dataset
from trl import unpair_preference_dataset

dataset = Dataset.from_dict({
    "prompt": [
        [{"role": "user", "content": "What color is the sky?"}],
        [{"role": "user", "content": "Where is the sun?"}],
    ],
    "chosen": [
        [{"role": "assistant", "content": "It is blue."}],
        [{"role": "assistant", "content": "In the sky."}],
    ],
    "rejected": [
        [{"role": "assistant", "content": "It is green."}],
        [{"role": "assistant", "content": "In the sea."}],
    ],
})

dataset = unpair_preference_dataset(dataset)
```

```python
>>> dataset[0]
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
 'completion': [{'role': 'assistant', 'content': 'It is blue.'}],
 'label': True}
```

> [!警告]
> 请记住，偏好数据集中的 `"chosen"` 和 `"rejected"` 完成度可能好也可能坏。
> 在申请[unpair_preference_dataset()](/docs/trl/v1.20.0/en/data_utils#trl.unpair_preference_dataset)之前，请确保所有`"chosen"`完成情况都可以标记为良好，所有`"rejected"`完成情况可以标记为不好。
> 这可以通过检查每个完成的绝对评级来确保，例如来自奖励模型。

### 从不成对的偏好到语言建模数据集

要将不成对的偏好数据集转换为语言建模数据集，请将具有良好完成的提示连接到 `"text"` 列，并删除提示、完成和标签列。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is", "The sky is", "The sun is"],
    "completion": [" blue.", " in the sky.", " green.", " in the sea."],
    "label": [True, True, False, False],
})

def concatenate_prompt_completion(example):
    return {"text": example["prompt"] + example["completion"]}

dataset = dataset.filter(lambda x: x["label"]).map(concatenate_prompt_completion).remove_columns(["prompt", "completion", "label"])
```

```python
>>> dataset[0]
{'text': 'The sky is blue.'}
```

### 从不配对偏好到提示完成数据集

要将未配对的首选项数据集转换为提示完成数据集，请筛选好的标签，然后删除标签列。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is", "The sky is", "The sun is"],
    "completion": [" blue.", " in the sky.", " green.", " in the sea."],
    "label": [True, True, False, False],
})

dataset = dataset.filter(lambda x: x["label"]).remove_columns(["label"])
```

```python
>>> dataset[0]
{'prompt': 'The sky is', 'completion': ' blue.'}
```

### 从不配对的偏好到仅提示的数据集

要将未配对的首选项数据集转换为仅提示数据集，请删除完成列和标签列。

```python
from datasets import Dataset

dataset = Dataset.from_dict({
    "prompt": ["The sky is", "The sun is", "The sky is", "The sun is"],
    "completion": [" blue.", " in the sky.", " green.", " in the sea."],
    "label": [True, True, False, False],
})

dataset = dataset.remove_columns(["completion", "label"])
```

```python
>>> dataset[0]
{'prompt': 'The sky is'}
```

## 视觉数据集一些训练器还支持使用图像文本对微调视觉语言模型（VLM）。在这种情况下，建议使用会话格式，因为每个模型以不同的方式处理文本中的图像占位符。

会话视觉数据集与标准会话数据集在两个关键方面有所不同：

1. 数据集必须包含带有图像数据（作为 PIL 图像列表）的密钥 `images` 或带有单个 PIL 图像的 `image`。
2. 消息中的`"content"`字段必须是字典列表，其中每个字典指定数据类型：`"image"`或`"text"`。

示例：

```python
# Textual dataset:
"content": "What color is the sky?"

# Vision dataset:
"content": [
    {"type": "image"},
    {"type": "text", "text": "What color is the sky in the image?"}
]
```

对话视觉数据集的一个示例是[openbmb/RLAIF-V-Dataset](https://huggingface.co/datasets/openbmb/RLAIF-V-Dataset)。下面是数据集训练数据的嵌入视图，允许您直接探索它：

[https://huggingface.co/datasets/trl-lib/rlaif-v/embed/viewer/default/train](https://huggingface.co/datasets/trl-lib/rlaif-v/embed/viewer/default/train)

> [!注意]
> 可以在数据集中混合纯文本和视觉语言数据，但需要 `transformers` 4.57.0 或更高版本。示例：
>
> ```python
> dataset = Dataset.from_dict({
>     "prompt": [
>         [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "What color is the sky in the image?"}]}],
>         [{"role": "user", "content": [{"type": "text", "text": "What is the capital of France?"}]}],
>     ],
>     "completion": [
>         [{"role": "assistant", "content": [{"type": "text", "text": "It is blue."}]}],
>         [{"role": "assistant", "content": [{"type": "text", "text": "Paris."}]}],
>     ],
>     "images": [
>         [PIL.Image.open("path/to/sky_image1.png")],
>         [],
>     ],
> })
> ```

### 论文索引
https://huggingface.co/docs/trl/v1.20.0/paper_index.md