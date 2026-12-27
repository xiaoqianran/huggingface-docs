<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 蒸馏训练器

[⟦T718⟧](https://huggingface.co/models?other=distillation,trl)

## 概述

Distillation Trainer 实现按策略知识蒸馏，如 [Rishabh Agarwal](https://huggingface.co/agarwl)、Nino Vieillard、Yongchao Zhou、[Piotr Stanczyk](https://huggingface.co/PiotrStanczyk)、Sabela Ramos、[Matthieu Geist](https://huggingface.co/matthieu-geist) 和 [Olivier Bachem](https://huggingface.co/bachem) 在 [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://huggingface.co/papers/2306.13649) 中所述。

论文摘要如下：

> 知识蒸馏 (KD) 广泛用于压缩教师模型，通过训练较小的学生模型来减少其推理成本和内存占用。然而，当前用于自回归序列模型的 KD 方法存在训练期间看到的输出序列与学生在推理期间生成的输出序列之间分布不匹配的问题。为了解决这个问题，我们引入了广义知识蒸馏（GKD）。 GKD 不是仅仅依赖于一组固定的输出序列，而是通过利用教师对此类序列的反馈来训练学生自行生成的输出序列。与监督 KD 方法不同，GKD 还提供了在学生和教师之间采用替代损失函数的灵活性，这在学生缺乏模仿教师分布的表达能力时非常有用。`DistillationTrainer` 训练一个较小的学生模型，以匹配教师在学生自己的策略生成上的下一个令牌分布。它按策略生成学生的完成情况（可选地由 vLLM 驱动），并将教师的完整下一个令牌分布与内存高效的分块 Jensen-Shannon 散度损失相匹配，因此教师的密集分布永远不会完全实现。

该训练器由[Carlos Miguel Patiño](https://huggingface.co/cmpatino)贡献。

对于通过 HTTP（而不是本地前向传递）服务的教师，将生成与训练和评分分离的异步对应物，请参阅[⟦T47⟧](async_distillation_trainer)。

## 快速开始

此示例演示如何使用蒸馏方法训练模型。我们根据 [UltraFeedback prompt dataset](https://huggingface.co/datasets/trl-lib/ultrafeedback-prompt) 的提示从 [Qwen 2.5 1.5B Instruct teacher](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 中提取出 [Qwen 2.5 0.5B Instruct model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/ultrafeedback-prompt/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/ultrafeedback-prompt/embed/viewer/default/train?row=0)

下面是训练模型的脚本。

```python
# train_distillation.py
from datasets import load_dataset
from trl import DistillationTrainer

dataset = load_dataset("trl-lib/ultrafeedback-prompt", split="train")

trainer = DistillationTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    train_dataset=dataset,
)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_distillation.py
```

## 深入研究蒸馏方法在策略知识蒸馏训练学生在学生自己生成的完成结果上重现教师的下一个令牌分布，而不是在一组固定的教师输出上。向自己的一代人学习可以让学生纠正自己的错误，这通常优于脱离政策的蒸馏。本节详细介绍了它在实践中的工作原理，涵盖两个关键步骤：**生成补全**和**计算损失**。

### 生成补全

在每个训练步骤中，学生都会为采样的提示生成一批完成结果。

### 计算损失

损失是生成的完成标记上学生分布 \\( p_S \\) 和教师分布 \\( p_T \\) 之间的 **广义 Jensen-Shannon 散度 (JSD)**，由 `beta` 插值并定义为：

$$
\mathcal{L}_\beta = \beta \, \mathbb{D}_{\mathrm{KL}}\!\left[ p_T \| p_M \right] + (1 - \beta) \, \mathbb{D}_{\mathrm{KL}}\!\left[ p_S \| p_M \right], \qquad p_M = (1 - \beta) \, p_S + \beta \, p_T,
$$其中 \\( p_M \\) 是两个分布的 \\( \beta \\) 混合。端点简化为纯散度： `beta=0.0` 给出正向 KL \\( \mathbb{D}_{\mathrm{KL}}\!\left[ p_T \| p_S \right] \\) 和 `beta=1.0` 反向 KL \\( \mathbb{D}_{\mathrm{KL}}\!\left[ p_S \| p_T \right] \\）。

在实践中，词汇 logits 的投影和散度是按块计算的，因此峰值激活记忆不会随完整词汇 × 序列长度 logits 张量缩放。参见[Reducing Memory Usage](reducing_memory_usage)。

### 预期的数据集类型

数据集应该是[prompt-only](dataset_formats#prompt-only)数据集，采用[standard](dataset_formats#standard)或[conversational](dataset_formats#conversational)格式。学生根据策略生成自己的完成内容，因此只需要提示：

```python
{"prompt": [{"role": "user", "content": "What color is the sky?"}]}
```

## 记录的指标

在培训和评估时，我们记录以下指标：- `num_tokens`：迄今为止处理的令牌总数，包括提示和完成。使用工具时，仅计算非工具令牌。
- `step_time`：每个训练步骤（包括生成）所花费的平均时间（以秒为单位）。
- `completions/mean_length`：生成的补全的平均长度。使用工具时，仅计算非工具令牌。
- `completions/min_length`：生成的补全的最小长度。使用工具时，仅计算非工具令牌。
- `completions/max_length`：生成的补全的最大长度。使用工具时，仅计算非工具令牌。
- `completions/mean_terminated_length`：以 EOS 终止的生成完成的平均长度。使用工具时，仅计算非工具令牌。
- `completions/min_terminated_length`：以 EOS 终止的生成完成的最小长度。使用工具时，仅计算非工具令牌。
- `completions/max_terminated_length`：以 EOS 终止的生成完成的最大长度。使用工具时，仅计算非工具令牌。
- `completions/clipped_ratio`：截断（剪辑）完成的比率。
- `tools/call_frequency`：生成批次中每次完成的平均工具调用次数。仅当提供 `tools` 时才记录。- `tools/failure_frequency`：失败的工具调用比例（未找到工具、引发异常或不支持调用类型）。没有调用任何工具时是`0.0`。仅当提供 `tools` 时才记录。
- `rewards/{EnvironmentClass}/mean`：环境的 `get_reward` 在绑定到该环境类的卷展上返回的平均值。仅当 `environment_factory` 定义 `get_reward` 时才记录，并且从未在损失中使用。
- `rewards/{EnvironmentClass}/std`：在相同的推出过程中，`get_reward` 返回的值的标准偏差。
- `entropy`：生成的完成中令牌预测的平均熵（以 nats 为单位）。
- `teacher/<id>/jsd`：相对于教师 `<id>` 的平均每个令牌分歧，或者当没有示例路由到它时为 NaN。仅当多名教师通过时才记录。
- `teacher/<id>/token_frac`：老师`<id>`得分的完成标记分数。仅当多名教师通过时才记录。

## 定制

### 利用 vLLM 驱动的生成加速训练

使用同策略方法进行训练时，生成通常是主要瓶颈。为了加速生成，您可以使用[vLLM](https://github.com/vllm-project/vllm)，这是一种适用于法学硕士的高吞吐量、低延迟推理引擎。要启用它，首先使用以下命令安装软件包

```shell
pip install trl[vllm]
```我们支持在训练期间使用 vLLM 的两种方式：**并置模式**和**服务器模式**。

#### 选项 1：共置模式

在此模式下，vLLM 在训练器进程内运行并与训练模型共享 GPU 内存。这避免了启动单独的服务器，并且可以提高 GPU 利用率，但可能会导致训练 GPU 上的内存争用。这是默认模式。

```python
from trl import DistillationConfig

training_args = DistillationConfig(
    ...,
    use_vllm=True,  # vllm_mode="colocate" by default
)
```

#### 选项 2：服务器模式

在此模式下，vLLM 在单独的进程中运行（并使用单独的 GPU），并通过 HTTP 与训练器通信。如果您有用于推理的专用 GPU，那么这是理想的选择。

1. **启动 vLLM 服务器**：

   ```bash
   VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
       --weight-transfer-config '{"backend": "nccl"}' \
       --logprobs-mode processed_logprobs \
       --max-logprobs 100
   ```

2. **在训练脚本中启用服务器模式**：

   ```python
   from trl import DistillationConfig

   training_args = DistillationConfig(
       ...,
       use_vllm=True,
       vllm_mode="server",
   )
   ```

> [!警告]
> 确保服务器使用与训练器不同的 GPU，否则可能会遇到 NCCL 错误。您可以通过 `CUDA_VISIBLE_DEVICES` 环境变量指定要使用的 GPU。

> [!提示]
> 根据模型大小和训练的总体 GPU 内存要求，您可能需要调整 [DistillationConfig](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationConfig) 中的 `vllm_gpu_memory_utilization` 参数，以避免利用率不足或内存不足错误。

欲了解更多信息，请参阅[Speeding up training with vLLM](speeding_up_training#vllm-for-fast-generation-in-online-methods)。

### 使用 PEFT 训练适配器我们支持与 🤗 PEFT 库紧密集成，让您训练适配器并在 Hub 上共享它们，而不是训练整个学生。

```python
from datasets import load_dataset
from trl import DistillationTrainer
from peft import LoraConfig

dataset = load_dataset("trl-lib/ultrafeedback-prompt", split="train")

trainer = DistillationTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    train_dataset=dataset,
    peft_config=LoraConfig(),
)
trainer.train()
```

> [!警告]
> 蒸馏损失直接读取`lm_head.weight`，运行学生主干网，无需经过`PeftModel.forward()`。因此，`lm_head`（通过`target_modules`）和提示学习方法（PromptTuning、PrefixTuning、P-Tuning）上的适配器被拒绝，因为它们会被默默地忽略。要训​​练头部，请使用`modules_to_save=["lm_head"]`。

### 多名教师

要将多个冻结领域专家（例如数学专家和代码专家）提炼为单个学生，如[MOPD](https://huggingface.co/papers/2606.30406)所示，请将将教师 ID 映射到教师而不是单个教师的字典传递。每个示例都通过`teacher_id`列选择其老师，并且其完成情况仅由该老师评分。每个教师都必须共享学生的词汇，并且像单个教师一样做好准备，因此 DeepSpeed ZeRO-3 对每个教师进行分片（并可选择卸载）。教师映射不支持 FSDP。

```python
from datasets import Dataset
from trl import DistillationConfig, DistillationTrainer

dataset = Dataset.from_dict(
    {
        "prompt": [
            [{"role": "user", "content": "What is the derivative of x^2?"}],
            [{"role": "user", "content": "Write a function that reverses a string."}],
        ],
        "teacher_id": ["math", "code"],
    }
)

trainer = DistillationTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model={
        "math": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "code": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    },
    args=DistillationConfig(output_dir="mopd-student", teacher_model_init_kwargs={"code": {"dtype": "bfloat16"}}),
    train_dataset=dataset,
)
trainer.train()
```

## 代理培训[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) 支持**代理训练**：学生在生成过程中调用工具并根据生成的轨迹进行蒸馏。工具结果标记被隐藏在损失之外，因此学生仅接受其自身生成的标记的训练。

### 工具

`tools` 参数需要一个 Python 函数列表，这些函数定义代理可用的工具：

```python
from trl import DistillationTrainer

trainer = DistillationTrainer(
    tools=[tool1, tool2],
    ...,
)
```

每个工具必须是一个标准的 Python 函数，具有 **类型提示的参数和返回类型**，以及描述其用途、参数和返回值的 **Google 风格的文档字符串**。
欲了解更多详情，请参阅[Passing tools guide](https://huggingface.co/docs/transformers/en/chat_extras#passing-tools)。

> [!提示]
> 工具调用循环要求聊天模板“保留前缀”（附加工具消息不得更改早期消息的呈现方式）。对于已知的模型系列（例如 Qwen3、DeepSeek-V3），启用工具后，TRL 会自动交换已修补的训练模板。完整列表请参见[Chat Templates](chat_templates#training-templates)。使用[DistillationConfig](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationConfig)中的`max_tool_calling_iterations`来限制刀具调用次数。默认情况下没有限制，当学生产生没有工具调用的响应回合、完成（所有回合和工具结果）达到 `max_completion_length` 令牌时，或者当完整序列达到模型的最大长度（`vllm_max_model_length` 和 `vllm_mode="colocate"`，否则模型的 `max_position_embeddings`）时，生成将停止。

示例：

```python
from trl import DistillationTrainer

def multiply(a: int, b: int) -> int:
    """
    Multiplies two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The product of the two integers.
    """
    return a * b

trainer = DistillationTrainer(
    tools=[multiply],
    ...,
)
```

> [!警告]
> 尚不支持异步工具——传递同步函数。

### 环境

您还可以通过`environment_factory`提供工具。在此模式下，[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) 每次部署都会创建一个环境实例，并将环境的公共方法公开为工具。学生针对自己的实例运行多轮情节，教师对学生以整个情节（包括工具结果）作为上下文生成的每个标记进行评分，并且工具结果标记被掩盖在损失之外。

> [!重要]
> `environment_factory` 需要 `transformers>=5.2.0`。> [!注意]
> 训练器在生成批次中的每次部署中保留一个环境实例，因此 `per_device_train_batch_size × gradient_accumulation_steps × num_processes` 实例同时存在于各个进程中（如果 `per_device_eval_batch_size` 较大，则更多），并在批次之间重复使用。如果每个实例在远程环境服务器上打开一个会话（如[OpenEnv](openenv)），则该服务器必须接受那么多并发会话。参见[Server concurrency](openenv#server-concurrency)。

每次推出时，训练器都会对 `train_dataset` 的一行进行采样，使用其 `"prompt"` 列作为提示，并将该行的其他列作为关键字参数传递给 `reset()`，以便环境从数据集中读取任务。

```python
from datasets import Dataset
from trl import DistillationConfig, DistillationTrainer

# Each row carries the prompt and the task data (here, the counter target to reach).
targets = [i % 6 + 1 for i in range(64)]
dataset = Dataset.from_dict(
    {
        "prompt": [[{"role": "user", "content": f"Increment the counter to {t}."}] for t in targets],
        "target": targets,
    }
)

class IncrementEnv:
    # Reserved methods
    def reset(self, target, **kwargs) -> str | None:  # required; the row's `target` column arrives as a keyword argument
        self.counter = 0
        self.target = target
        return None  # a returned string is appended to the last user message

    def get_reward(self) -> float:  # optional: logged, never used in the loss
        return float(self.counter == self.target)

    # Public methods (exposed as tools)
    def increment(self, step: int) -> int:
        """
        Increment the internal counter.

        Args:
            step: Value to add to the counter.

        Returns:
            The updated counter value.
        """
        self.counter += step
        return self.counter

trainer = DistillationTrainer(
    model="Qwen/Qwen3-0.6B",
    teacher_model="Qwen/Qwen3-4B",
    args=DistillationConfig(max_tool_calling_iterations=4, chat_template_kwargs={"enable_thinking": False}),
    train_dataset=dataset,
    environment_factory=IncrementEnv,
)
trainer.train()
```

计数器任务通过一次工具调用即可解决，因此它仅显示 API。对于后面的回合很重要的任务，请参阅 [⟦T98⟧](https://github.com/huggingface/trl/tree/main/examples/distillation_data_analysis_env) 示例及其整个剧集与第一回合的比较。

环境类有两个保留方法：`reset`和`get_reward`。与任何其他公共方法不同，这些方法不会作为工具暴露给模型。- `reset`（必需）在推出开始时调用。它可以返回 `None` 或字符串。在蒸馏中，当它返回一个字符串时，该字符串将附加到最后一条用户消息中。
- `get_reward`（可选）不带参数并返回`float`。 Distillation has no reward, so it is called once per completed rollout only to log the episode's score as `rewards/{EnvironmentClass}/mean`, which is handy to follow task success while the loss goes down.它还允许环境释放每集资源。它在每次部署时都会运行，因此昂贵的`get_reward`（例如运行测试套件的）会增加每个步骤的时间。

> [!重要]
> 对于工具，`max_completion_length` 是**整个剧集**的预算：每个模型转动加上每个工具结果。 Tool results are masked out of the loss but still count toward it, and they can take most of it, for example when tools return tables or tracebacks, as in the [⟦T108⟧](https://github.com/huggingface/trl/tree/main/examples/distillation_data_analysis_env) example.根据情节而不是单个答案来调整大小。超出预算的工具结果被丢弃，事件就此结束。要在一次运行中混合多个环境，请将映射环境名称的字典传递给工厂，并向数据集添加`environment`列，对于[⟦T110⟧](grpo_trainer#multiple-environments)：每次部署只能看到自己环境的工具，`environment`字段不会转发到`reset`，`teacher_id`字段也不会转发到`reset`， [multiple teachers](#multiple-teachers)。实例可以跨步骤重复使用（在剧集之间重置），因此只需支付一次昂贵的`__init__`。 [⟦T115⟧](https://github.com/huggingface/trl/tree/main/examples/distillation_data_analysis_env) 示例在 OpenEnv 的数据分析环境中提取了数据分析代理。

> [!警告]
> 尚不支持异步环境方法（工具或`get_reward`），并且需要`train_dataset`：环境无法像[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)那样拥有数据。

### 多模式工具响应

工具可以通过返回内容块列表来返回图像和文本。这对于 VLM 代理培训非常有用，其中该工具提供视觉反馈（例如屏幕截图、绘图、相机捕获）。

```python
from PIL import Image

def take_screenshot() -> list:
    """
    Takes a screenshot of the current screen.

    Returns:
        The screenshot image with a description.
    """
    img = Image.open("screenshot.png")
    return [{"type": "image", "image": img}, {"type": "text", "text": "Here is the screenshot."}]
```

返回的图像会自动注入对话中并传递到 VLM 以进行后续生成。

## 训练视觉语言模型[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) 支持在包含文本和图像的多模态数据集上提取视觉语言模型 (VLM)。作为学生和教师传递 VLM，并提供仅提示的数据集，其中包含 `image` 列（每个样本单个图像）或 `images` 列（每个样本图像列表）。有关预期数据集结构的更多信息，请参阅 [Dataset Format — Vision datasets](dataset_formats#vision-datasets) 部分。

测试用：

- **杰玛 3** — 例如，`google/gemma-3-4b-it`
- **LLaVA-NeXT** — 例如，`llava-hf/llava-v1.6-mistral-7b-hf`
- **Qwen2-VL** — 例如，`Qwen/Qwen2-VL-2B-Instruct`
- **Qwen2.5-VL** — 例如，`Qwen/Qwen2.5-VL-3B-Instruct`

> [!提示]
> 不保证与所有 VLM 的兼容性。如果您认为应该支持某个模型，请随时在 GitHub 上提出问题 - 或者更好的是，提交包含所需更改的拉取请求。

## 命令行界面

使用[⟦T124⟧ CLI](clis)从命令行启动蒸馏训练。它通过标准 `ModelConfig` 标志支持完整的训练和 LoRA。

```bash
# Full training:
trl distillation \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --teacher_model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
    --dataset_name trl-lib/ultrafeedback-prompt \
    --learning_rate 2e-5 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --output_dir distilled-model \
    --num_train_epochs 1
```

```bash
# LoRA:
trl distillation \
    --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct \
    --teacher_model_name_or_path Qwen/Qwen2.5-1.5B-Instruct \
    --dataset_name trl-lib/ultrafeedback-prompt \
    --learning_rate 2e-4 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --output_dir distilled-model \
    --num_train_epochs 1 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 16
```

## DistillationTrainer[[trl.DistillationTrainer]]

#### trl.DistillationTrainer[[trl.DistillationTrainer]]

```python
trl.DistillationTrainer(model: str | PreTrainedModel | PeftModel, teacher_model: str | transformers.modeling_utils.PreTrainedModel | dict[str, str | transformers.modeling_utils.PreTrainedModel] | None = None, args: trl.trainer.distillation_config.DistillationConfig | None = None, train_dataset: datasets.arrow_dataset.Dataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | dict[str, datasets.arrow_dataset.Dataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None, tools: list[collections.abc.Callable] | None = None, environment_factory: collections.abc.Callable[[], trl.trainer.distillation_trainer._SupportsReset] | dict[str, collections.abc.Callable[[], trl.trainer.distillation_trainer._SupportsReset]] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/distillation_trainer.py#L235)

**参数：**model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel) or [PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) ：要训练的模型。可以是： - 一个字符串，是在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用`<ModelArchitecture>.from_pretrained`（其中`<ModelArchitecture>`源自模型配置）以及`args.model_init_kwargs`中的关键字参数加载模型。如果`args.model_init_kwargs`中未指定`dtype`，则默认为`float32`。这与 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel.from_pretrained) 不同，其中（自 Transformers v5 起）dtype 是从模型配置推断的。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel)对象。仅支持因果语言模型。 - 一个[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)对象。仅支持因果语言模型。

Teacher_model（`str`，[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel)或`dict[str, str | PreTrainedModel]`，*可选*）：训练学生匹配其下一个令牌分布的教师模型。可以是 *模型 id* / 路径（像 `model` 一样加载，使用 `args.teacher_model_init_kwargs`）、实例化的 [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel) 或从教师 ID 到其中任何一个的映射，在这种情况下，每行的 `teacher_id` 列选择其教师。每个老师都必须分享学生的词汇。可能会被为教师提供另一种方式（例如远程服务器）的子类省略。args（[DistillationConfig](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。它必须包含一列`"prompt"`。数据集中的任何其他列都将被忽略。示例的格式可以是： - [Standard](dataset_formats#standard)：每个示例都包含纯文本。 - [Conversational](dataset_formats#conversational)：每个样本都包含结构化消息（例如角色和内容）。  当`train_dataset`是[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)（例如流数据集）时，`max_steps`必须在训练参数中设置，因为它的长度无法推断，并且需要训练步骤的总数来限制训练循环并配置学习率调度器。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset), [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict), [IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 或 `dict[str, Dataset | IterableDataset]`, *可选*) ：用于评估的数据集。它必须满足与`train_dataset`相同的要求。

处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.1/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。填充边必须设置为“左”。如果`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)的模型名称加载处理类。必须设置填充令牌`tokenizer.pad_token`。如果处理类没有设置填充标记，则`tokenizer.eos_token`将用作默认值。回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。

优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的`AdamW`实例以及由[get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup)给出的由`args`控制的调度程序。

quantization_config（[BitsAndBytesConfig](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/quantization#transformers.BitsAndBytesConfig)，*可选*）：从模型标识符加载模型时使用的量化配置。与`peft_config`结合进行QLoRA训练。如果模型已实例化，则忽略。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。工具（`Callable`列表，*可选*）：模型在生成过程中可以调用的可调用工具函数列表。每个工具都应该是一个标准的 Python 函数，具有正确类型提示的参数和返回值，以及描述其用途、参数和返回值的 Google 风格的文档字符串。有关更多详细信息，请参阅：https://huggingface.co/docs/transformers/en/chat_extras#passing-tools。该模型使用函数的名称、类型提示和文档字符串来确定如何调用它。确保模型的聊天模板支持工具使用，并且已针对工具调用进行了微调。environment_factory（`EnvironmentFactory`或`dict[str, EnvironmentFactory]`，*可选*）：创建并返回环境实例的可调用对象，或将环境名称映射到此类可调用对象的字典。环境类应该定义可以在生成过程中作为工具调用的方法。每种方法应符合上述`tools`相同的要求。环境还必须实现一个可调用的 `reset` 方法，可用于重置各代之间的状态。 `reset` 方法应返回 `None` 或字符串：当它返回字符串时，该字符串会在生成之前附加到最后一条用户消息中。工具结果代币不计入损失，但它们计入`max_completion_length`，这是整个剧集的预算。如果环境定义了不带参数并返回 `float` 的 `get_reward` 方法，则每次推出时都会调用一次该方法，并且仅记录日志，而不会在损失中使用，因此昂贵的 `get_reward` 会增加每个步骤的时间。  通过单个可调用，每个示例都使用相同的环境，每个部署都有一个实例，因此它们的交互保持隔离。使用字典，每个示例都必须带有一个 `environment` 字段，通过名称选择其环境，并且仅选择该环境ment 的工具在其提示中公开 - 让单个运行混合任务（例如编码环境和游戏）。此功能是实验性的，可能随时更改或删除，恕不另行通知。

知识蒸馏培训师。学生接受政策培训——它自己生成完成结果——以
匹配广义 Jensen-Shannon 散度下教师的下一个标记分布（向前插值
KL、反向 KL 和 JSD（通过`beta`），如[On-Policy Distillation of Language
Models](https://huggingface.co/papers/2306.13649) 中介绍。

示例：

```python
>>> from trl import DistillationTrainer
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/tldr", split="train")

>>> trainer = DistillationTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
...     train_dataset=dataset,
... )
>>> trainer.train()
```

#### 训练[[trl.DistillationTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.DistillationTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4133)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.DistillationTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4393)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## DistillationConfig[[trl.DistillationConfig]]

#### trl.DistillationConfig[[trl.DistillationConfig]]

```python
trl.DistillationConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool | None = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, teacher_model_name_or_path: dict[str, str] | str | None = None, teacher_model_revision: str | None = None, teacher_model_init_kwargs: dict[str, typing.Any] | str | None = None, disable_dropout: bool = False, max_completion_length: int | None = 512, ds3_gather_for_generation: bool = True, shuffle_dataset: bool | None = True, pad_to_multiple_of: int | str | None = 'auto', temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, generation_kwargs: dict | str | None = None, chat_template_kwargs: dict | str | None = None, repetition_penalty: float = 1.0, cache_implementation: str | None = None, use_vllm: bool = False, vllm_mode: str = 'colocate', vllm_model_impl: str = 'vllm', vllm_enable_sleep_mode: bool = False, vllm_structured_outputs_regex: str | None = None, vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8000, vllm_server_timeout: float = 240.0, vllm_group_port: int = 51216, vllm_gpu_memory_utilization: float = 0.3, vllm_max_model_length: int | None = None, vllm_tensor_parallel_size: int = 1, beta: float = 1.0, max_tool_calling_iterations: int | None = None, log_completions: bool = False, num_completions_to_print: int | None = None, log_unique_prompts: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/distillation_config.py#L24)

**控制模型和教师模型的参数：**

model_init_kwargs（`str`或`dict[str, Any]`，*可选*）：`AutoModelForCausalLM.from_pretrained`的关键字参数，当训练器的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)，供学生和老师使用。

Teacher_model_name_or_path（`str`或`dict[str, str]`，*可选*）：教师模型的模型名称或路径。当教师在本地加载时使用。从教师 ID 到模型名称或路径的映射使用多个教师，其中每行的 `teacher_id` 列选择其教师。Teacher_model_revision (`str`, *可选*) ：教师模型的模型修订版（例如，分支名称、标签或提交哈希）。

Teacher_model_init_kwargs（`str`或`dict[str, Any]`，*可选*）：从字符串实例化教师模型时传递给`AutoModelForCausalLM.from_pretrained`的关键字参数。当 `teacher_model_name_or_path` 是映射时，提供从教师 ID 到加载 kwargs 的映射，例如`{"math": {"dtype": "bfloat16"}, "code": {"revision": "main"}}`。省略的老师使用默认的加载kwargs。

disable_dropout (`bool`, *可选*, 默认为`False`) : 是否在训练期间禁用学生模型中的dropout。

**控制数据预处理的参数：**

remove_unused_columns (`bool`, *可选*, 默认为`False`) : 是否删除`"prompt"`、`"image"`、`"images"`、`"teacher_id"`和`"environment"`以外的数据集列。

max_completion_length（`int`或`None`，*可选*，默认为`512`）：在策略生成期间每次完成生成的最大令牌数。使用`tools`或`environment_factory`，它会在提示后限制整个多转完成（所有模型转数加上刀具结果）。ds3_gather_for_ Generation（`bool`，*可选*，默认为 `True`）：此设置适用于 DeepSpeed ZeRO-3。如果启用，则会收集策略模型权重以进行生成，从而提高生成速度。然而，禁用此选项允许训练模型超过单个 GPU 的 VRAM 容量，尽管代价是生成速度较慢。禁用此选项与 vLLM 生成不兼容。

shuffle_dataset (`bool`，*可选*，默认为`True`)：是否对训练数据集进行混洗。

pad_to_multiple_of（`int`或`str`，*可选*，默认为`"auto"`）：如果设置，提示ID和完成ID将被填充到该值的倍数。在 Neuron (AWS Trainium) 上，`"auto"` 填充为 128 的倍数，每个输入形状编译一次，并在计算能力 9.x 或 10.x（H100、B200）的 NVIDIA GPU 上进行 SDPA 关注，其中 cuDNN 在主机内存中保留每个输入形状的图形。它不会填充到其他地方。

**控制生成的参数：**

温度（`float`，*可选*，默认为`1.0`）：生成过程中采样和计算蒸馏损失的温度。值越高，概率分布越柔和。top_p（`float`，*可选*，默认为`1.0`）：用于策略生成的Top-p（核心）采样参数。

top_k (`int`，*可选*，默认为`0`)：用于策略生成的 Top-k 采样参数。 `0` 禁用 top-k 过滤。

min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 `0.0` 和 `1.0` 之间的值。典型值在`0.01-0.2`范围内。

Generation_kwargs (`dict[str, Any]`, *可选*) ：在采样完成时传递给[GenerationConfig](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/text_generation#transformers.GenerationConfig)（如果使用变压器）或`SamplingParams`（如果使用vLLM）的附加关键字参数。这可以用于进一步自定义生成行为，例如设置`suppress_tokens`、`num_beams`等。如果它包含与其他生成参数（如`min_p`、`top_p`等）冲突的键，它们将覆盖它们。

chat_template_kwargs (`dict[str, Any]`, *可选*) ：生成补全时传递给 `apply_chat_template` 函数的附加关键字参数。repetition_penalty (`float`，*可选*，默认为 `1.0`) ：根据新标记是否出现在提示和到目前为止生成的文本中来惩罚新标记的浮点数。值 > `1.0` 鼓励模型使用新代币，而值 < ⟦T257⟧ encourage the model to repeat tokens.

cache_implementation (⟦T258⟧, *optional*) : Implementation of the cache method for faster generation when ⟦T259⟧ is set to ⟦T260⟧.

**Parameters that control generation acceleration powered by vLLM:**

use_vllm (⟦T261⟧, *optional*, defaults to ⟦T262⟧) : Whether to use vLLM for generating on-policy completions from the student model.

vllm_mode (⟦T263⟧, *optional*, defaults to ⟦T264⟧) : Mode for student vLLM integration. Either ⟦T265⟧ or ⟦T266⟧.

vllm_model_impl (⟦T267⟧, *optional*, defaults to ⟦T268⟧) : Model implementation backend for vLLM. Use ⟦T269⟧ or ⟦T270⟧.

vllm_enable_sleep_mode (⟦T271⟧, *optional*, defaults to ⟦T272⟧) : Enable vLLM sleep mode to offload student weights during the optimizer step.

vllm_structured_outputs_regex (⟦T273⟧, *optional*) : Regex pattern for vLLM structured outputs.

**Parameters that control the vLLM server (only used when ⟦T274⟧ is ⟦T275⟧):**

vllm_server_base_url (⟦T276⟧, *optional*) : Base URL for the student vLLM server. If provided, ⟦T277⟧ and ⟦T278⟧ are ignored.

vllm_server_host (⟦T279⟧, *optional*, defaults to ⟦T280⟧) : Host of the student vLLM server.

vllm_server_port (⟦T281⟧, *optional*, defaults to ⟦T282⟧) : Port of the student vLLM server.

vllm_server_timeout (⟦T283⟧, *optional*, defaults to ⟦T284⟧) : Timeout for connecting to the student vLLM server.

vllm_group_port (⟦T285⟧, *optional*, defaults to ⟦T286⟧) : Port for the vLLM weight-update group (NCCL communicator).

**Parameters that control colocated vLLM execution (only used when ⟦T287⟧ is ⟦T288⟧):**

vllm_gpu_memory_utilization (⟦T289⟧, *optional*, defaults to ⟦T290⟧) : GPU memory utilization for the colocated student vLLM engine.

vllm_max_model_length (⟦T291⟧, *optional*) : Maximum model sequence length for the colocated vLLM engine.

vllm_tensor_parallel_size (⟦T292⟧, *optional*, defaults to ⟦T293⟧) : Tensor parallel size for the colocated student vLLM engine.

**Parameters that control the training:**

beta (⟦T294⟧, *optional*, defaults to ⟦T295⟧) : Interpolation coefficient for the Generalized Jensen-Shannon Divergence loss. When ⟦T296⟧, the loss is the forward KL divergence. When ⟦T297⟧, the loss is the reverse KL divergence. When ⟦T298⟧, it is the standard JSD. Unlike GRPO's ⟦T299⟧ (a KL-penalty coefficient against a reference model), here it selects the divergence itself; there is no reference-model KL penalty.

max_tool_calling_iterations (⟦T300⟧, *optional*) : Maximum number of tool-calling turns when training an agent. If ⟦T301⟧, there is no limit and generation stops when the model generates a response turn with no tool calls, when the completion (all turns and tool results) reaches ⟦T302⟧ tokens, or when the full sequence reaches the model's maximum length (⟦T303⟧ with ⟦T304⟧, the model's ⟦T305⟧ otherwise). When the limit is reached, the tool calls of the last generated turn are not executed and the completion ends with that turn, so a final tool call (for example one that submits an answer) is never executed.

**Parameters that control the logging:**

log_completions (⟦T306⟧, *optional*, defaults to ⟦T307⟧) : Whether to log a sample of (prompt, completion) pairs every ⟦T308⟧ steps. If ⟦T309⟧ is installed, it prints the sample. If ⟦T310⟧ and/or ⟦T311⟧ logging is enabled, it logs it to ⟦T312⟧ and/or ⟦T313⟧.

num_completions_to_print (⟦T314⟧, *optional*) : Number of completions to print with ⟦T315⟧. If ⟦T316⟧, all completions are logged.

log_unique_prompts (⟦T317⟧, *optional*, defaults to ⟦T318⟧) : Whether to log unique prompts. If ⟦T319⟧, only unique prompts are logged. If ⟦T320⟧, all prompts are logged.

Configuration class for the ⟦T797⟧.

Extends ⟦T798⟧ with parameters specific to knowledge distillation. All necessary
fields are declared here.

Using ⟦T799⟧ we can turn this class into
⟦T800⟧ arguments that can be specified on the
command line.

> [!NOTE]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。

### 数据保护官
https://huggingface.co/docs/trl/v1.20.0/dpo_trainer.md

#DPO 培训师

[⟦T719⟧](https://huggingface.co/models?other=dpo,trl)[⟦T720⟧](https://huggingface.co/learn/smol-course/unit2/1)

## 概述

TRL 支持直接偏好优化 (DPO) Trainer 来训练语言模型，如 [Rafael Rafailov](https://huggingface.co/rmrafailov)、Archit Sharma、Eric Mitchell、[Stefano Ermon](https://huggingface.co/ermonste)、[Christopher D. Manning](https://huggingface.co/manning)、[Chelsea Finn](https://huggingface.co/cbfinn) 的论文 [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://huggingface.co/papers/2305.18290) 中所述。

论文摘要如下：> 虽然大规模无监督语言模型 (LM) 学习广泛的世界知识和一些推理技能，但由于其训练的完全无监督性质，实现对其行为的精确控制很困难。获得这种可操纵性的现有方法收集模型生成相对质量的人类标签，并微调无监督的 LM 以符合这些偏好，通常通过人类反馈（RLHF）进行强化学习。然而，RLHF 是一个复杂且通常不稳定的过程，首先拟合反映人类偏好的奖励模型，然后使用强化学习对大型无监督 LM 进行微调，以最大化估计的奖励，而不会偏离原始模型太远。在本文中，我们引入了 RLHF 奖励模型的新参数化，它能够以封闭形式提取相应的最优策略，使我们能够仅用简单的分类损失来解决标准 RLHF 问题。由此产生的算法，我们称之为直接偏好优化 (DPO)，稳定、高性能且计算量轻，无需在微调或每次调整期间从 LM 进行采样。形成显着的超参数调整。我们的实验表明，DPO 可以微调 LM 以符合人类偏好，并且比现有方法更好。值得注意的是，使用 DPO 进行微调在控制各代情绪的能力方面超过了基于 PPO 的 RLHF，并且匹配或提高了摘要和单轮对话中的响应质量，同时大大简化了实施和训练。

这个训练后的方法是由[Kashif Rasul](https://huggingface.co/kashif)贡献的，后来由[Quentin Gallouédec](https://huggingface.co/qgallouedec)重构。

## 快速开始

此示例演示如何使用 TRL 的 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 训练语言模型。我们在 [UltraFeedback dataset](https://huggingface.co/datasets/openbmb/UltraFeedback) 上训练 [Qwen 3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 模型。

```python
from trl import DPOTrainer
from datasets import load_dataset

trainer = DPOTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"),
)
trainer.train()
```

[https://trl-lib-trackio.hf.space/?project=trl-documentation&metrics=train*&sidebar=hidden&runs=dpo_qwen3-0.6B_ultrafeedback](https://trl-lib-trackio.hf.space/?project=trl-documentation&metrics=train*&sidebar=hidden&runs=dpo_qwen3-0.6B_ultrafeedback)

## 预期的数据集类型和格式

DPO 需要[preference](dataset_formats#preference) 数据集。 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 与[standard](dataset_formats#standard) 和[conversational](dataset_formats#conversational) 数据集格式兼容。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。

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

如果您的数据集不是这些格式之一，您可以对其进行预处理以将其转换为预期格式。以下是 [Vezora/Code-Preference-Pairs](https://huggingface.co/datasets/Vezora/Code-Preference-Pairs) 数据集的示例：

```python
from datasets import load_dataset

dataset = load_dataset("Vezora/Code-Preference-Pairs")


def preprocess_function(example):
    return {
        "prompt": [{"role": "user", "content": example["input"]}],
        "chosen": [{"role": "assistant", "content": example["accepted"]}],
        "rejected": [{"role": "assistant", "content": example["rejected"]}],
    }


dataset = dataset.map(preprocess_function, remove_columns=["instruction", "input", "accepted", "ID"])
print(next(iter(dataset["train"])))
```

```json
{
    "prompt": [{"role": "user", "content": "Create a nested loop to print every combination of numbers [...]"}],
    "chosen": [{"role": "assistant", "content": "Here is an example of a nested loop in Python [...]"}],
    "rejected": [{"role": "assistant", "content": "Here is an example of a nested loop in Python [...]"}],
}
```

## 深入研究 DPO 方法直接偏好优化 (DPO) 是一种旨在使语言模型与偏好数据保持一致的训练方法。该模型不是受监督的输入输出对，而是根据同一提示的成对完成进行训练，其中一个完成比另一个更受青睐。该目标直接优化模型，以相对于参考模型扩大首选和不首选完成的对数似然之间的差距，而不需要明确的奖励模型。在实践中，这通常是通过抑制非首选完成的可能性而不是增加首选完成的可能性来实现的。

本节详细介绍了 DPO 在实践中的工作原理，涵盖关键步骤：**预处理**和**损失计算**。

### 预处理和标记化

在训练期间，每个示例都应包含提示以及首选 (`chosen`) 和不首选 (`rejected`) 完成。有关预期格式的更多详细信息，请参阅[Dataset formats](dataset_formats)。
[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 使用模型的分词器对每个输入进行分词。

### 计算损失

![dpo_figure](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/dpo_figure.png)DPO中使用的损失定义如下：
$$
\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x,y^{+},y^{-})}\!\left[\log \sigma\!\left(\beta\Big(\log\frac{\pi_{\theta}(y^{+}\!\mid) x)}{\pi_{\mathrm{ref}}(y^{+}\!\mid x)}-\log \frac{\pi_{\theta}(y^{-}\!\mid x)}{\pi_{\mathrm{ref}}(y^{-}\!\mid x)}\Big)\right)\right]
$$

其中 \\( x \\) 是提示符，\\( y^+ \\) 是首选补全，而 \\( y^- \\) 是不首选补全。  \\( \pi_{\theta} \\) 是正在训练的策略模型， \\( \pi_{\mathrm{ref}} \\) 是参考模型， \\( \sigma \\) 是 sigmoid 函数， \\( \beta > 0 \\) 是控制偏好信号强度的超参数。

#### 损失类型

文献中已经提出了几种目标表述。最初，DPO 的目标定义如上所述。| `loss_type=` |描述 |
| ---| ---|
| `"sigmoid"`（默认）|给定偏好数据，我们可以根据 Bradley-Terry 模型拟合二元分类器，事实上，[DPO](https://huggingface.co/papers/2305.18290) 作者提出了通过 `logsigmoid` 归一化似然的 sigmoid 损失来拟合逻辑回归。 |
| `"hinge"` | [RSO](https://huggingface.co/papers/2309.06657) 作者建议在 [SLiC](https://huggingface.co/papers/2305.10425) 论文中的归一化似然上使用铰链损失。在这种情况下，`beta`是边距的倒数。 |
| `"ipo"` | [IPO](https://huggingface.co/papers/2310.12036) 作者认为 logit 变换可能会过度拟合，并提出恒等变换来直接优化偏好； TRL 将其公开为 `loss_type="ipo"`。 |
| `"exo_pair"` | [EXO](https://huggingface.co/papers/2402.00856) 作者提出了反向 KL 偏好优化。 `label_smoothing`必须严格大于`0.0`；推荐值为`1e-3`（有关简化的成对变体，请参见方程 16）。完整的方法使用 `K>2` SFT 补全，并随着 `K` 的增长而接近 PPO。 |
| `"nca_pair"` | [NCA](https://huggingface.co/papers/2402.05369) 作者表明，NCA 优化了每个响应的绝对可能性，而不是相对可能性。 || `"robust"` | [Robust DPO](https://huggingface.co/papers/2403.00409) 作者提出了噪声偏好下的无偏 DPO 损失。使用[DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)中的`label_smoothing`来建模标签翻转概率；有效值在`[0.0, 0.5)`范围内。 |
| `"bco_pair"` | [BCO](https://huggingface.co/papers/2404.04656) 作者训练一个二元分类器，其 logit 作为奖励，以便分类器将 {提示，选择的完成} 对映射到 1，将 {提示，拒绝的完成} 对映射到 0。
| `"sppo_hard"` | [SPPO](https://huggingface.co/papers/2405.00675)的作者声称，SPPO能够通过将所选奖励推至大至1/2、将拒绝奖励推至小至-1/2来迭代解决纳什均衡，并且可以缓解数据稀疏问题。该实现通过使用硬标签概率来近似该算法，将 1 分配给获胜者，将 0 分配给失败者。 |
| `"aot"` 或 `loss_type="aot_unpaired"` | [AOT](https://huggingface.co/papers/2406.05882) 作者提出通过最优传输进行分布偏好对齐。 `loss_type="aot"`用于配对数据； `loss_type="aot_unpaired"` 适用于未配对的数据。两者都通过排序分位数强制随机支配；更大的每 GPU 批量大小会有所帮助。 || `"apo_zero"` 或 `loss_type="apo_down"` | [APO](https://huggingface.co/papers/2408.06266) 方法引入了锚定目标。 `apo_zero` 提高获胜者的权重并降低失败者的权重（当模型表现低于获胜者时很有用）。 `apo_down` 降低了两者的权重，对失败者施加更大的压力（当模型已经优于获胜者时有用）。 |
| `"discopop"` | [DiscoPOP](https://huggingface.co/papers/2406.08414) 论文使用 LLM 来发现更有效的离线偏好优化损失。在论文中，提出的 DiscoPOP 损失（一种对数比调制损失）在不同任务（IMDb 正文本生成、Reddit TLDR 摘要和 Alpaca Eval 2.0）上优于其他优化损失。 |
| `"sft"` | SFT（监督微调）损失是负对数似然损失，用于训练模型生成首选响应。 |
| `"sigmoid_norm"` | [SimPO](https://huggingface.co/papers/2405.14734) 作者通过非掩码标记的数量标准化来解决原始 sigmoid 损失中的长度偏差； TRL 将其公开为 `loss_type="sigmoid_norm"`。 |
| `"udpo"` | [UDPO](https://huggingface.co/papers/2607.03248) 作者提出了一种在噪声偏好下的无偏 DPO 损失，与 `"robust"` 不同，当翻转概率被高估时，它保持无偏。使用[DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)中的`label_smoothing`设置翻转概率ε；有效值在`[0.0, 0.5)`范围内。 |

## 记录的指标在培训和评估时，我们记录以下指标：

- `global_step`：迄今为止采取的优化器步骤总数。
- `epoch`：当前纪元数，基于数据集迭代。
- `num_tokens`：迄今为止处理的令牌总数。
- `loss`：当前记录间隔内的平均 DPO 丢失。
- `entropy`：模型预测的令牌分布在非屏蔽令牌上的平均熵。
- `aux_loss`：混合专家模型的负载平衡辅助损失，在按`router_aux_loss_coef`缩放并添加到损失之前。仅当模型是 MoE 模型且 `router_aux_loss_coef` 非零时才记录。
- `mean_token_accuracy`：模型的 top-1 预测与所选完成中的标记匹配的非屏蔽标记的比例。
- `learning_rate`：当前学习率，如果使用调度器，则可能会动态变化。
- `grad_norm`：梯度的 L2 范数，在梯度裁剪之前计算。
- `logits/chosen`：模型为所选完成中的标记分配的平均 logit 值。
- `logits/rejected`：模型为被拒绝的完成中的标记分配的平均 logit 值。
- `logps/chosen`：模型分配给所选完成中的标记的平均对数概率。- `logps/rejected`：模型分配给被拒绝完成中的标记的平均对数概率。
- `rewards/chosen`：为所选完成计算的平均隐式奖励，计算公式为 \\( \beta \log \frac{\pi_{\theta}(y^{+}\!\mid x)}{\pi_{\mathrm{ref}}(y^{+}\!\mid x)} \\)。
- `rewards/rejected`：针对被拒绝的完成计算的平均隐式奖励，计算公式为 \\( \beta \log \frac{\pi_{\theta}(y^{-}\!\mid x)}{\pi_{\mathrm{ref}}(y^{-}\!\mid x)} \\)。
- `rewards/margins`：选择和拒绝完成之间的平均隐性奖励差额。
- `rewards/accuracies`：所选完成的隐含奖励高于拒绝完成的隐含奖励的示例比例。

## 定制

### 兼容性和约束

当前 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 实现中有意限制了一些参数组合：

- `use_weighting=True` 不支持`loss_type="aot"` 或`loss_type="aot_unpaired"`。
- 不支持针对 `lm_head` 的 PEFT 适配器（请改用 `modules_to_save=["lm_head"]`）。
- 使用不保留独立 `ref_model` 的 PEFT 模型进行训练时，不支持`sync_ref_model=True`。
- `sync_ref_model=True` 不能与`precompute_ref_log_probs=True` 组合使用。
- `IterableDataset`​​ 不支持`precompute_ref_log_probs=True`（训练或评估）。

### 多损失组合DPO 训练器支持将多个损失函数与不同的权重相结合，从而实现更复杂的优化策略。这对于实现 MPO（混合偏好优化）等算法特别有用。 MPO 是一种结合了多个优化目标的训练方法，如论文[Enhancing the Reasoning Ability of Multimodal Large Language Models via Mixed Preference Optimization](https://huggingface.co/papers/2411.10442) 中所述。

要组合多个损失，请以列表形式指定损失类型和相应的权重：

```python
# MPO: Combines DPO (sigmoid) for preference and BCO (bco_pair) for quality
training_args = DPOConfig(
    loss_type=["sigmoid", "bco_pair", "sft"],  # loss types to combine
    loss_weights=[0.8, 0.2, 1.0]  # corresponding weights, as used in the MPO paper
)
```

### 模型初始化

您可以直接将`from_pretrained()`方法的kwargs传递给[DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)。例如，如果您想以不同的精度加载模型，类似于

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
```

您可以通过将 `model_init_kwargs={"dtype": torch.bfloat16}` 参数传递给 [DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig) 来实现。

```python
from trl import DPOConfig

training_args = DPOConfig(
    model_init_kwargs={"dtype": torch.bfloat16},
)
```

请注意，支持 `from_pretrained()` 的所有关键字参数。

### 使用 PEFT 训练适配器

我们支持与🤗 PEFT 库紧密集成，允许任何用户方便地训练适配器并在 Hub 上共享它们，而不是训练整个模型。

```python
from datasets import load_dataset
from trl import DPOTrainer
from peft import LoraConfig

dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

trainer = DPOTrainer(
    "Qwen/Qwen3-0.6B",
    train_dataset=dataset,
    peft_config=LoraConfig(),
)

trainer.train()
```

您还可以继续训练您的[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)。为此，首先在 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 外部加载一个 `PeftModel` 并将其直接传递给训练器，而不传递 `peft_config` 参数。

```python
from datasets import load_dataset
from trl import DPOTrainer
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained("trl-lib/Qwen3-4B-LoRA", is_trainable=True)
dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

trainer = DPOTrainer(
    model=model,
    train_dataset=dataset,
)

trainer.train()
```> [!提示]
> 在训练适配器时，您通常使用比完全微调更高的学习率 (≈1e-5)，因为只学习新参数。
>
> ```python
> DPOConfig(learning_rate=1e-5, ...)
> ```

### DPO 快速实验

RapidFire AI 是一个开源实验引擎，位于 TRL 之上，让您可以一次启动多个 DPO 配置，甚至在单个 GPU 上也是如此。 RapidFire 无需按顺序尝试配置，而是让您**更早地查看所有学习曲线，停止表现不佳的运行，并在飞行中使用新设置克隆有前途的运行**，而无需重新启动。欲了解更多信息，请参阅[RapidFire AI Integration](rapidfire_integration)。

### 不懒惰地训练

Unsloth 是一个用于微调和强化学习的开源框架，其训练 LLM（如 Llama、Mistral、Gemma、DeepSeek 等）的速度提高了 2 倍，VRAM 减少了 70%，同时为训练、评估和部署提供了简化的、与 Hugging Face 兼容的工作流程。欲了解更多信息，请参阅[Unsloth Integration](unsloth_integration)。

## 使用 DPO 调用工具

[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)完全支持具有_工具调用_功能的微调模型。在这种情况下，每个数据集示例应包括：- 对话消息（提示、选择和拒绝），包括任何工具调用（`tool_calls`）和工具响应（`tool`角色消息）
- `tools` 列中的可用工具列表，通常以 JSON 模式提供

有关预期数据集结构的详细信息，请参阅 [Dataset Format — Tool Calling](dataset_formats#tool-calling) 部分。

## 训练视觉语言模型

[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)完全支持训练视觉语言模型（VLM）。要训​​练 VLM，请提供具有 `image` 列（每个样本单个图像）或 `images` 列（每个样本图像列表）的数据集。有关预期数据集结构的更多信息，请参阅 [Dataset Format — Vision Dataset](dataset_formats#vision-dataset) 部分。
此类数据集的一个示例是 [RLAIF-V Dataset](https://huggingface.co/datasets/HuggingFaceH4/rlaif-v_formatted) 数据集。

```python
from trl import DPOConfig, DPOTrainer
from datasets import load_dataset

trainer = DPOTrainer(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    args=DPOConfig(max_length=None),
    train_dataset=load_dataset("HuggingFaceH4/rlaif-v_formatted", split="train"),
)
trainer.train()
```

> [!提示]
> 对于 VLM，截断可能会删除图像标记，从而导致训练期间出现错误。为了避免这种情况，请在[DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)中设置`max_length=None`。这使得模型能够处理完整的序列长度，而无需截断图像标记。
>
> ```python
> DPOConfig(max_length=None, ...)
> ```
>
> 仅当您已验证截断不会删除整个数据集的图像标记时，才使用`max_length`。

## DPOTrainer[[trl.DPOTrainer]]

#### trl.DPOTrainer[[trl.DPOTrainer]]

```python
trl.DPOTrainer(model: str | PreTrainedModel | PeftModel, ref_model: transformers.modeling_utils.PreTrainedModel | None = None, args: trl.trainer.dpo_config.DPOConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | datasets.dataset_dict.DatasetDict | datasets.dataset_dict.IterableDatasetDict | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_trainer.py#L438)

**参数：**model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel) or [PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) ：要训练的模型。可以是： - 字符串，即在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用`<ModelArchitecture>.from_pretrained`（其中`<ModelArchitecture>`源自模型配置）以及`args.model_init_kwargs`中的关键字参数加载模型。如果`args.model_init_kwargs`中未指定`dtype`，则默认为`float32`。这与 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel.from_pretrained) 不同，其中（自 Transformers v5 起）dtype 是从模型配置推断的。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel)对象。仅支持因果语言模型。 - 一个[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)对象。仅支持因果语言模型。

ref_model ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel), *可选*) ：用于计算参考日志概率的参考模型。  - 如果提供，则直接使用该模型作为参考策略。它不可能是[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)。 - 如果`None`，训练器将自动使用`model`对应的初始策略，即DPO训练开始前的模型状态。

args（[DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。data_collat​​or (`DataCollator`, *可选*) ：用于从已处理的`train_dataset`或`eval_dataset`的元素列表中形成批次的函数。如果模型是语言模型，则默认为 `DataCollatorForPreference`；如果模型是视觉语言模型，则默认为 `DataCollatorForVisionPreference`。自定义整理器必须在填充之前截断序列；训练器不应用整理后截断。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。本训练器支持[language modeling](#language-modeling)类型和[prompt-completion](#prompt-completion)类型。示例的格式可以是： - [Standard](dataset_formats#standard)：每个示例都包含纯文本。 - [Conversational](dataset_formats#conversational)：每个样本都包含结构化消息（例如角色和内容）。  当`train_dataset`是[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)（例如流数据集）时，`max_steps`必须在训练参数中设置，因为它的长度无法推断，并且需要训练步骤的总数来限制训练循环并配置学习率调度器。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset), [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict), [IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 或 `dict[str, Dataset | IterableDataset]`, *可选*) ：用于评估的数据集。它必须满足与`train_dataset`相同的要求。处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.1/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。填充边必须设置为“左”。如果`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)的模型名称加载处理类。必须设置填充令牌`tokenizer.pad_token`。如果处理类没有设置填充标记，则将使用`tokenizer.eos_token`作为默认值。

compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：将用于在评估时计算指标的函数。必须采用 [EvalPrediction](https://huggingface.co/docs/transformers/v5.27.1/en/internal/trainer_utils#transformers.EvalPrediction) 并返回度量值的字典字符串。当传递 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 并将 `batch_eval_metrics` 设置为 `True` 时，您的 `compute_metrics` 函数必须采用布尔值 `compute_result` 参数。这将在最后一个 eval 批次之后触发，以表明该函数需要计算并返回全局汇总统计信息，而不是累积批次级别的统计信息。它收到的 logits 通过额外的前向传递重新计算。这已被弃用，并将在 v2.0.0 中删除。

回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的 `AdamW` 实例以及由 [get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup) 给出的由 `args` 控制的调度程序。

quantization_config（[BitsAndBytesConfig](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/quantization#transformers.BitsAndBytesConfig)，*可选*）：从模型标识符加载模型时使用的量化配置。与 `peft_config` 结合进行 QLoRA 训练。如果模型已实例化，则忽略。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。

直接偏好优化 (DPO) 方法的培训师。该算法最初在论文[Direct
Preference Optimization: Your Language Model is Secretly a Reward Model](https://huggingface.co/papers/2305.18290)中提出。
该类是 [Trainer](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.Trainer) 类的包装器，并继承其所有属性和方法。

示例：

```python
>>> from trl import DPOTrainer
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

>>> trainer = DPOTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     train_dataset=dataset,
... )
>>> trainer.train()
```

#### 火车[[trl.DPOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**退货：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.DPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4133)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.DPOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4393)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## DPOConfig[[trl.DPOConfig]]

#### trl.DPOConfig[[trl.DPOConfig]]

```python
trl.DPOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, disable_dropout: bool = True, dataset_num_proc: int | None = None, max_length: int | None = 1024, truncation_mode: str = 'keep_start', padding_free: bool = False, pad_to_multiple_of: int | str | None = 'auto', precompute_ref_log_probs: bool = False, precompute_ref_batch_size: int | None = None, loss_type: list[str] = <factory>, loss_weights: list[float] | None = None, ld_alpha: float | None = None, f_divergence_type: str = 'reverse_kl', f_alpha_divergence_coef: float = 0.5, label_smoothing: float = 0.0, beta: float = 0.1, use_weighting: bool = False, discopop_tau: float = 0.05, activation_offloading: bool = False, sync_ref_model: bool = False, ref_model_mixup_alpha: float = 0.6, ref_model_sync_steps: int = 512, pad_token: str | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_config.py#L25)

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，当[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)。router_aux_loss_coef（`float`，*可选*）：混合专家（MoE）模型的负载平衡辅助损失系数，添加到具有此权重的训练损失中。如果未设置，则使用模型配置声明的值。设置为`0.0`以禁用它。与非 MoE 型号一起使用时失败。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型和参考模型中的dropout。

**控制数据预处理的参数：**

dataset_num_proc (`int`, *可选*) ：用于处理数据集的进程数。

max_length（`int`或`None`，*可选*，默认为`1024`）：标记化序列的最大长度。长度超过`max_length`的序列将根据`truncation_mode`从左或右截断。如果`None`，则不应用截断。

truncation_mode (`str`，*可选*，默认为`"keep_start"`)：当序列超过`max_length`时使用的截断模式。唯一支持的值是 `"keep_start"`。 `"keep_end"` 值已弃用，并将在 v2.0.0 中删除。padding_free (`bool`，*可选*，默认为`False`)：是否通过将批处理中的所有序列展平为单个连续序列来执行无填充的前向传递。这通过消除填充开销来减少内存使用。目前，仅 FlashAttention 2 或 3 支持此功能，它们可以有效处理扁平化批处理结构。暂时不可用：由于 DPO 重构，将其设置为 `True` 会发出警告并回退到标准填充。计划在未来的更新中回归。

pad_to_multiple_of（`int`或`str`，*可选*，默认为`"auto"`）：如果设置，序列将被填充到该值的倍数。在 Neuron (AWS Trainium) 上，`"auto"` 填充为 128 的倍数，每个输入形状编译一次，并在计算能力 9.x 或 10.x（H100、B200）的 NVIDIA GPU 上进行 SDPA 关注，其中 cuDNN 在主机内存中为每个输入形状保存一个图形。它不会填充到其他地方。precompute_ref_log_probs (`bool`，*可选*，默认为`False`)：是否在训练前预先计算整个训练数据集的参考模型对数概率。这可以在训练期间节省内存，因为参考模型不需要保存在内存中。

precompute_ref_batch_size (`int`, *可选*) ：预计算参考模型日志概率时使用的批量大小。可以将其设置为高于训练批量大小以加快预处理速度。如果`None`，则默认使用`per_device_train_batch_size`进行训练，使用`per_device_eval_batch_size`进行评估。

**控制训练的参数：**

loss_type (`list[str]`，*可选*，默认为`["sigmoid"]`)：要使用的损失类型。可能的值为：`'sigmoid'`、`'hinge'`、`'ipo'`、`'exo_pair'`、`'nca_pair'`、`'robust'`、`'bco_pair'`、`'sppo_hard'`、`'aot'`、 `'aot_unpaired'`、`'apo_zero'`、`'apo_down'`、`'discopop'`、`'sft'`、`'sigmoid_norm'`、`'udpo'`。如果提供了多种损失类型，它们将使用`loss_weights`中指定的权重进行组合。

loss_weights (`list[float]`, *可选*) ：多损失组合的损失权重列表。组合多种损失类型时使用。示例：MPO 为`[0.8, 0.2, 1.0]`。如果未提供，则默认所有损失类型的权重相等 (`1.0`)。ld_alpha (`float`, *可选*)：来自 LD-DPO 论文的 α 参数，它控制响应中详细标记对数概率的权重。如果`None`，则不对详细部分应用加权，并且损失相当于标准DPO损失。必须在 [0.0, 1.0] 范围内：`ld_alpha=1.0` 不应用权重，`ld_alpha=0.0` 屏蔽超出共享长度的标记。

f_divergence_type（`str`，*可选*，默认为`"reverse_kl"`）：策略和参考之间的f-散度正则化器（f-DPO论文）。可能的值为：`reverse_kl`（默认）、`forward_kl`、`js_divergence`、`alpha_divergence`。仅基于所选-拒绝奖励差异构建的损失类型支持非默认值：`'sigmoid'`、`'sigmoid_norm'`、`'hinge'`、`'ipo'`、`'exo_pair'`、`'robust'`、`'discopop'`、`'sft'`、 `'udpo'`。其他损失类型没有有效的 f 散度泛化，并以非默认值拒绝。

f_alpha_divergence_coef (`float`，*可选*，默认为`0.5`)：α-散度u^-α正则化器的α系数，仅在`f_divergence_type='alpha_divergence'`时使用。label_smoothing (`float`，*可选*，默认为`0.0`)：Robust DPO、UDPO 和 EXO 中使用的标签平滑参数。在 Robust DPO 和 UDPO 中，它被解释为偏好标签被翻转的概率 ε，并且必须位于 [0.0, 0.5); a typical value recommended by the Robust DPO paper is 0.1. UDPO uses it to set a = ε / (1 - ε), and the UDPO paper recommends a = 0.8, that is ε = 4/9. In EXO, it corresponds to the ε label smoothing parameter, for which the paper recommends a typical value of 1e-3.

beta (⟦T557⟧, *optional*, defaults to ⟦T558⟧) : Parameter controlling the deviation from the reference model. Higher β means less deviation from the reference model. For the IPO loss (⟦T559⟧), this value is the regularization parameter denoted by τ in the [paper](https://huggingface.co/papers/2310.12036) 中。

use_weighting（`bool`，*可选*，默认为`False`）：是否使用策略的长度归一化序列概率将[WPO](https://huggingface.co/papers/2406.11827)样式加权应用于偏好对。

discopop_tau (`float`，*可选*，默认为`0.05`)：DiscoPOP论文中的τ/温度参数，它控制使用`loss_type='discopop'`时对数比调制损耗的形状。论文推荐默认值`discopop_tau=0.05`。

activation_offloading (`bool`，*可选*，默认为`False`)：是否将激活卸载到CPU。

sync_ref_model（`bool`，*可选*，默认为`False`）：是否每隔`ref_model_sync_steps`步将参考模型与活动模型同步，使用`ref_model_mixup_alpha`参数。这种同步源自[TR-DPO](https://huggingface.co/papers/2404.09656)论文。 `sync_ref_model=True` 尚不兼容 PEFT 或 `precompute_ref_log_probs=True`。ref_model_mixup_alpha (`float`，*可选*，默认为`0.6`)：TR-DPO论文中的α参数，它控制更新期间当前策略和先前参考策略之间的混合。参考策略根据等式更新：`π_ref = α * π_θ + (1 - α) * π_ref_prev`。要使用此参数，必须设置`sync_ref_model=True`。

ref_model_sync_steps（`int`，*可选*，默认为`512`）：[TR-DPO](https://huggingface.co/papers/2404.09656)论文中的τ参数，决定当前策略与参考策略同步的频率。要使用此参数，必须设置`sync_ref_model=True`。

**不推荐使用的参数：**

pad_token ：参数 `pad_token` 已弃用，并将在 v2.0.0 中删除。直接设置`tokenizer.pad_token`并将其作为`processing_class`传递给训练器。  

[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 的配置类。

此类仅包含特定于 DPO 培训的参数。有关训练参数的完整列表，
请参阅[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)文档。请注意，此类中的默认值可能
与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)中的不同。

使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.1/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以把这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在
命令行。> [!注意]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。

### GRPO
https://huggingface.co/docs/trl/v1.20.0/grpo_trainer.md

#GRPO 培训师

[⟦T722⟧](https://huggingface.co/models?other=grpo,trl)

## 概述

TRL 支持 GRPO Trainer 来训练语言模型，如 [Zhihong Shao](https://huggingface.co/syhia)、[Peiyi Wang](https://huggingface.co/peiyiwang89)、[Qihao Zhu](https://huggingface.co/zqh11)、Runxin Xu、[Junxiao Song](https://huggingface.co/haha-point)、Mingchuan Zhu、Y.K. Li、Y. Wu、[Daya Guo](https://huggingface.co/guoday) 的论文 [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300) 中所述。

论文摘要如下：> 由于其复杂性和结构化性质，数学推理对语言模型提出了重大挑战。在本文中，我们介绍了 DeepSeekMath 7B，它继续使用来自 Common Crawl 的 120B 数学相关标记以及自然语言和代码数据来预训练 DeepSeek-Coder-Base-v1.5 7B。 DeepSeekMath 7B 在不依赖外部工具包和投票技术的情况下，在竞赛级 MATH 基准测试中取得了 51.7% 的骄人成绩，接近 Gemini-Ultra 和 GPT-4 的性能水平。 DeepSeekMath 7B 的 64 个样本的自一致性在 MATH 上达到 60.9%。 DeepSeekMath 的数学推理能力归因于两个关键因素：首先，我们通过精心设计的数据选择管道来利用公开可用的网络数据的巨大潜力。其次，我们介绍组相对策略优化（GRPO），它是邻近策略优化（PPO）的一种变体，它可以增强数学推理能力，同时优化 PPO 的内存使用。

这个训练后的方法是[Quentin Gallouédec](https://huggingface.co/qgallouedec)贡献的。

## 快速开始此示例演示如何使用 GRPO 方法训练模型。我们根据 [DeepMath-103K dataset](https://huggingface.co/datasets/trl-lib/DeepMath-103K) 的提示训练[Qwen2.5 0.5B Instruct model](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/DeepMath-103K/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/DeepMath-103K/embed/viewer/default/train?row=0)

下面是训练模型的脚本。 `accuracy_reward` 需要 math-verify，您可以使用 `pip install trl[math_verify]` 安装它。

```python
# train_grpo.py
from datasets import load_dataset
from trl import GRPOTrainer
from trl.rewards import accuracy_reward

dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_grpo.py
```

分布在 8 个 GPU 上，训练大约需要 1 天。

![GRPO curves](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/grpo_curves.png)

> **注：** 上面的奖励曲线是用`Qwen/Qwen2-0.5B-Instruct`生成的。 `Qwen/Qwen2.5-0.5B-Instruct` 的结果在质量上是相似的。

## 深入研究 GRPO 方法

GRPO 是一种在线学习算法，这意味着它通过使用训练模型本身在训练过程中生成的数据来迭代改进。 GRPO 目标背后的直觉是最大化生成的完井优势，同时确保模型保持接近参考政策。要了解 GRPO 的工作原理，可以将其分为四个主要步骤：**生成补全**、**计算优势**、**估计 KL 散度**和**计算损失**。

![GRPO visual](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/grpo_visual.png)

### 生成补全在每个训练步骤中，我们对一批提示进行采样，并为每个提示生成一组 \\( G \\) 补全（表示为 \\( o_i \\)）。

### 计算优势

对于每个 \\( G \\) 序列，我们使用奖励模型或奖励函数计算奖励。为了与奖励模型的比较性质保持一致（通常在同一问题的输出之间的比较数据集上进行训练），计算优势以反映这些相对比较。其标准化如下：

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$$

这种方法的名称为：**组相对策略优化 (GRPO)**。

> [!提示]
> 论文[Understanding R1-Zero-Like Training: A Critical Perspective](https://huggingface.co/papers/2503.20783)表明，按 \\( \text{std}(\mathbf{r}) \\) 进行缩放可能会导致问题级别的难度偏差。您可以通过在[GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig)中设置`scale_rewards=False`来禁用此缩放。
> 请注意，关闭基于标准的缩放也会消除方差归一化，因此更新幅度直接取决于原始奖励规模和批次组成。> [!提示]
> 如[Part I: Tricks or Traps? A Deep Dive into RL for LLM Reasoning (Lite PPO)](https://huggingface.co/papers/2508.08221)所示，计算本地（组）级别的平均值和全局（批次）级别的标准差可以实现更稳健的奖励塑造。您可以通过在[GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig)中设置`scale_rewards="batch"`来使用此缩放策略。

### 估计 KL 散度

KL 散度是使用[Schulman et al. (2020)](http://joschu.net/blog/kl-approx.html)引入的近似器来估计的。近似器定义如下：

$$\mathbb{D}_{\text{KL}}\left[\pi_\theta \|\pi_{\text{ref}}\right] = \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - \log \frac{\pi_{\text{ref}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} - 1,
$$

### Computing the loss

The objective is to maximize the advantage while ensuring that the model remains close to the reference policy. Consequently, the loss is defined as follows:

$$
\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \left[ \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\left[\pi_\theta(o_{i,t} \mid q, o_{i,< t})\right]_{\text{no grad}}} \hat{A}_{i,t} - \beta \mathbb{D}_{\text{KL}}\left[\pi_\theta \| \pi_{\text{ref}}\right] \right],
$$

where the first term represents the scaled advantage and the second term penalizes deviations from the reference policy through KL divergence.

> [!提示]
> 请注意，与 [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300) 中的原始公式相比，我们不按 \\( \frac{1}{|o_i|} \\) 进行缩放，因为论文 [Understanding R1-Zero-Like Training: A Critical Perspective](https://huggingface.co/papers/2503.20783) 中表明这会引入响应级别长度偏差。更多详情参见[loss types](#loss-types)。> [!提示]
> 请注意，与 [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://huggingface.co/papers/2402.03300) 中的原始公式相比，我们默认使用 \\( \beta = 0.0 \\)，这意味着不使用 KL 散度项。这一选择是由最近的几项研究（例如，[Open-Reasoner-Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model](https://huggingface.co/papers/2503.24290)）推动的，这些研究表明 KL 散度项对于 GRPO 训练来说并不是必需的。因此，排除它已成为常见做法（例如[Understanding R1-Zero-Like Training: A Critical Perspective](https://huggingface.co/papers/2503.20783)、[DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://huggingface.co/papers/2503.14476)）。如果您希望包含 KL 散度项，可以将 [GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig) 中的 `beta` 设置为非零值。

在原始论文中，该公式被推广为通过利用**裁剪代理目标**来解释每次生成后的多次更新（表示为 \\( \mu \\)，可以使用 [GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig) 中的 `num_iterations` 设置）：

$$
\mathcal{L}_{\text{GRPO}}(\theta) = - \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} \left[ \min \left( \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,< t})} \hat{A}_{i,t}, \, \text{clip}\left( \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,< t})}, 1 - \epsilon, 1 + \epsilon \right) \hat{A}_{i,t} \right) - \beta \mathbb{D}_{\text{KL}}\left[\pi_\theta \| \pi_{\text{ref}}\right] \right],
$$

where  \\(\text{clip}(\cdot, 1 - \epsilon, 1 + \epsilon) \\) ensures that updates do not deviate excessively from the reference policy by bounding the policy ratio between  \\( 1 - \epsilon \\) and  \\( 1 + \epsilon \\).
When  \\( \mu = 1 \\) (default in TRL), the clipped surrogate objective simplifies to the original objective.

#### Loss types

Several formulations of the objective have been proposed in the literature. Initially, the objective of GRPO was defined as follows:

$$
\mathcal{L}_{\text{GRPO}}(\theta) = - \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} l_{i,t},
$$

where

$$
l_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\left[\pi_\theta(o_{i,t} \mid q, o_{i,< t})\right]_{\text{no grad}}} \hat{A}_{i,t} - \beta \mathbb{D}_{\text{KL}}\left[\pi_\theta \| \pi_{\text{ref}}\right].
$$

The ⟦T929⟧ highlights the limitations of the GRPO algorithm’s sample-level loss in long-CoT scenarios, where longer responses are under-penalized, leading to poorer quality outputs. The proposed solution is a token-level normalization, which better handles longer sequences by assigning more balanced rewards to individual tokens, regardless of response length:

$$
\mathcal{L}_{\text{DAPO}}(\theta) = - \frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^G \sum_{t=1}^{|o_i|} l_{i,t},
$$

To use this formulation, set ⟦T605⟧ in ⟦T930⟧.

Furthermore, it was demonstrated in the paper ⟦T931⟧ that the initial GRPO formulation introduces a response length bias. They show that while the DAPO formulation reduces this bias, it does not eliminate it completely. To fully remove this bias, they propose dividing by a constant instead of the sequence length, resulting in the following formulation:

$$
\mathcal{L}_{\text{Dr. GRPO}}(\theta) = - \frac{1}{LG} \sum_{i=1}^G \sum_{t=1}^{|o_i|} l_{i,t},
$$

This constant is recommended to be the maximum completion length. To use this formulation, set ⟦T606⟧ in the ⟦T932⟧.

Alternatively, in the ⟦T933⟧, the Qwen team proposes replacing the "hard" clipping mechanism of GRPO with a smooth, temperature-controlled soft gating mechanism. While GRPO zeroes out gradients when the policy deviates too far from the reference, SAPO uses a soft trust region that smoothly decays the gradient weight. This allows the model to retain useful learning signals from "near-on-policy" tokens while suppressing noise from extreme deviations.

The loss function is defined as:

$$
\mathcal{L}_{\text{SAPO}}(\theta) = - \frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} f_{i,t} \left( \frac{\pi_\theta(o_{i,t} | q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t} | q, o_{i,<t})} \right) \hat{A}_{i,t}
$$

The soft-gating function  \\( f_{i,t} \\) is defined using the sigmoid function  \\( \sigma \\) as:

$$
f_{i,t}(x) = \sigma \left( \tau_{i,t} (x - 1) \right) \cdot \frac{4}{\tau_{i,t}}
$$

The temperature  \\( \tau_{i,t} \\) is chosen based on the sign of the advantage  \\( \hat{A}_{i,t} \\):

$$
\tau_{i,t} = \begin{cases}
\tau_{\text{pos}}, & \text{if } \hat{A}_{i,t} > 0 \\
\tau_{\text{否定}}, & \text{否则}
\结束{案例}
$$他们建议使用不对称温度 \\( \tau_{\text{neg}} > \tau_{\text{pos}} \\) （默认值为 \\( \tau_{\text{pos}}=1.0, \tau_{\text{neg}}=1.05 \\) ）。这确保了模型对“坏”行为受到更严格的惩罚，以防止不稳定，同时对“好”行为更加宽容。

要使用此公式，请在 [GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig) 中设置 `loss_type="sapo"`。

## 记录的指标

在培训和评估时，我们记录以下指标：

- `num_tokens`：迄今为止处理的令牌总数，包括提示和完成。使用工具时，仅计算非工具令牌。
- `step_time`：每个训练步骤（包括生成）所花费的平均时间（以秒为单位）。
- `completions/mean_length`：生成的补全的平均长度。使用工具时，仅计算非工具令牌。
- `completions/min_length`：生成的补全的最小长度。使用工具时，仅计算非工具令牌。
- `completions/max_length`：生成的补全的最大长度。使用工具时，仅计算非工具令牌。
- `completions/mean_terminated_length`：以 EOS 终止的生成完成的平均长度。使用工具时，仅计算非工具令牌。- `completions/min_terminated_length`：以 EOS 终止的生成完成的最小长度。使用工具时，仅计算非工具令牌。
- `completions/max_terminated_length`：以 EOS 终止的生成完成的最大长度。使用工具时，仅计算非工具令牌。
- `completions/clipped_ratio`：截断（剪辑）完成的比率。
- `tools/call_frequency`：生成批次中每次完成的平均工具调用次数。仅当提供 `tools` 时才记录。
- `tools/failure_frequency`：失败的工具调用比例（未找到工具、引发异常或不支持调用类型）。没有调用任何工具时是`0.0`。仅当提供 `tools` 时才记录。
- `rewards/{reward_func_name}/mean`：特定奖励函数的平均奖励。当环境通过 `get_reward` 拥有奖励时，`{reward_func_name}` 是环境的类名称。
- `rewards/{reward_func_name}/std`：奖励与特定奖励函数的标准差。
- `reward`：各功能奖励相加后的总体平均奖励（按`reward_weights`加权）。
- `reward_std`：跨函数总奖励的标准差（按`reward_weights`加权），在整个批次上计算。- `frac_reward_zero_std`：生成批次中奖励标准为零的样本比例，这意味着该提示几乎没有多样性（所有答案都正确或不正确）。
- `sampling/sampling_logp_difference/mean`：采样器 (vLLM) 返回的对数概率与训练模型重新计算的对数概率之间的平均绝对差（超过完成标记）。不断增长的值表明训练推理不匹配的扩大。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/sampling_logp_difference/max`：最大的绝对差值。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/importance_sampling_ratio/min`：应用`vllm_importance_sampling_mode`选择的约束后，用于纠正训练推理不匹配的最小重要性采样率（对于`*_truncate`模式，剪裁为`[C_min, C_max]`，对于`*_mask`模式，设置为零）。通过完成标记或 `sequence_*` 模式的序列进行计算。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/importance_sampling_ratio/mean`：平均约束重要性采样率。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/importance_sampling_ratio/max`：最大约束重要性采样比例。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。- `sampling/raw_importance_sampling_ratio/min`：应用`vllm_importance_sampling_mode` 选择的约束之前**最小的重要性采样率。通过完成标记或 `sequence_*` 模式的序列进行计算。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/raw_importance_sampling_ratio/mean`：平均无约束重要性采样率。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/raw_importance_sampling_ratio/max`：最大无约束重要性采样比。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `sampling/frac_modified_importance_sampling_ratio`：由`vllm_importance_sampling_mode`选择的约束修改的重要性采样率的分数，即`[C_min, C_max]`之外的那些（对于`*_truncate`模式进行裁剪，对于`*_mask`模式设置为零）。通过完成标记或 `sequence_*` 模式的序列进行计算。仅在`use_vllm=True`和`vllm_importance_sampling_correction=True`时记录。
- `policy_loss`：策略梯度损失值（在任何熵奖励之前）。当`entropy_coef`非零或`use_adaptive_entropy=True`时记录。
- `entropy`：生成的完成中标记预测的平均熵。 （如果`mask_truncated_completions=True`，则排除屏蔽序列标记。）
- `entropy_coef`：当前熵正则化系数。当`entropy_coef`非零或`use_adaptive_entropy=True`时记录。当 `use_adaptive_entropy=True` 时，每个优化器步骤更新一次。- `aux_loss`：混合专家模型的负载平衡辅助损失，在按`router_aux_loss_coef`缩放并添加到损失之前。仅当模型是 MoE 模型且 `router_aux_loss_coef` 非零时才记录。
- `kl`：模型和参考模型之间的平均 KL 散度，根据生成的补全计算得出。仅当 `beta` 非零时才记录。
- `clip_ratio/region_mean`：GRPO 目标被剪切以保持在信任区域内的标记（或序列，如果`importance_sampling_level="sequence"`）概率的比率： \\( \text{clip}\left( r_{i,t}(\theta), 1 - \epsilon_\mathrm{low}, 1 + \epsilon_\mathrm{high} \right)\,, \quad r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,< t})} \\). A higher value means more tokens are clipped, which constrains how much the policy $\pi_\theta$ can change.
- ⟦T686⟧: The average ratio of token (or sequence, if ⟦T687⟧) probabilities that were clipped on the lower bound of the trust region:  \\(r_{i,t}(\theta) < 1 - \epsilon_\mathrm{low}\\).
- ⟦T688⟧: The smallest per-completion fraction of tokens (or the sequence itself, if ⟦T689⟧) clipped on the lower bound of the trust region:  \\(r_{i,t}(\theta) < 1 - \epsilon_\mathrm{low}\\).
- ⟦T690⟧: The average ratio of token (or sequence, if ⟦T691⟧) probabilities that were clipped on the upper bound of the trust region:  \\(r_{i,t}(\theta) > 1 + \epsilon_\mathrm{high}\\)。
- `clip_ratio/high_max`：在信任区域的上限上剪切的标记的最大每次完成分数（或序列本身，如果`importance_sampling_level="sequence"`）：\\(r_{i,t}(\theta) > 1 + \epsilon_\mathrm{high}\\)。
- `cispo_clip_ratio`：标记（或序列，如果`importance_sampling_level="sequence"`）重要性采样权重的比率，在`epsilon_high`处被剪辑，同时具有正优势：\\(r_{i,t}(\theta) > \epsilon_\mathrm{high}\\)。仅在`loss_type="cispo"`时记录。- `vespo/phi_seq_mean`：应用于序列级重要性权重的 VESPO Gamma 权重 \\(\varphi(w)\\) 的平均值。低于`1.0`的值意味着序列的权重正在降低。仅在`loss_type="vespo"`时记录。

## 定制

### 利用 vLLM 驱动的生成加速训练

使用在线方法进行训练时，生成通常是主要瓶颈。为了加速生成，您可以使用[vLLM](https://github.com/vllm-project/vllm)，这是一种适用于法学硕士的高吞吐量、低延迟推理引擎。要启用它，首先使用以下命令安装软件包

```shell
pip install trl[vllm]
```

我们支持在训练期间使用 vLLM 的两种方式：**服务器模式**和**共置模式**。

> [!提示]
> 默认情况下，为 vLLM 生成激活序列级屏蔽重要性采样 (`vllm_importance_sampling_mode="sequence_mask"`)，以解决使用不同框架时出现的生成训练不匹配问题。可以通过设置`vllm_importance_sampling_correction=False`关闭此功能。欲了解更多信息，请参阅[Masked Importance Sampling](paper_index#masked-importance-sampling)和[Sequence-level Importance Sampling](paper_index#sequence-level-importance-sampling)

#### 选项 1：共置模式

在此模式下，vLLM 在训练器进程内运行并与训练模型共享 GPU 内存。这避免了启动单独的服务器，并且可以提高 GPU 利用率，但可能会导致训练 GPU 上的内存争用。这是默认模式。

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    ...,
    use_vllm=True,  # vllm_mode="colocate" by default
)
```#### 选项 2：服务器模式

在此模式下，vLLM 在单独的进程中运行（并使用单独的 GPU），并通过 HTTP 与训练器通信。如果您有用于推理的专用 GPU，那么这是理想的选择。

1. **启动 vLLM 服务器**：

   ```bash
   VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
       --weight-transfer-config '{"backend": "nccl"}' \
       --logprobs-mode processed_logprobs
   ```

2. **在训练脚本中启用服务器模式**：

   ```python
   from trl import GRPOConfig

   training_args = GRPOConfig(
       ...,
       use_vllm=True,
       vllm_mode="server",
   )
   ```

> [!警告]
> 确保服务器使用与训练器不同的 GPU，否则可能会遇到 NCCL 错误。您可以通过 `CUDA_VISIBLE_DEVICES` 环境变量指定要使用的 GPU。> [!提示]
> 根据模型大小和训练的总体 GPU 内存要求，您可能需要调整 [GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig) 中的 `vllm_gpu_memory_utilization` 参数，以避免利用率不足或内存不足错误。
>
> 我们提供 [HF Space](https://huggingface.co/spaces/trl-lib/recommend-vllm-memory) 来帮助根据您的模型配置和实验设置估计建议的 GPU 内存利用率。只需如下使用即可获得`vllm_gpu_memory_utilization`推荐：
>
> 
>
> 如果推荐值在您的环境中不起作用，我们建议在推荐值的基础上添加一个小的缓冲区（例如+0.05或+0.1）以确保稳定性。
>
> 如果您仍然发现出现内存不足错误，请将 `vllm_enable_sleep_mode` 设置为 True，并且 vllm 参数和缓存将在优化步骤期间卸载。欲了解更多信息，请参阅[Reducing Memory Usage with vLLM Sleep Mode](reducing_memory_usage#vllm-sleep-mode)。

> [!提示]
> 默认情况下，GRPO 对 vLLM 使用 `MASTER_ADDR=localhost` 和 `MASTER_PORT=12345`，但您可以通过相应设置环境变量来覆盖这些值。

欲了解更多信息，请参阅[Speeding up training with vLLM](speeding_up_training#vllm-for-fast-generation-in-online-methods)。#### 处理训练-推理不匹配
虽然 vLLM 极大地加速了推理，但它也将推理引擎与训练引擎解耦。理论上，这些引擎在数学上是相同的，但实际上，由于精度效应和硬件特定的优化，它们可以产生不同的输出。这种差异反映了两个系统的不同优化目标。推理引擎旨在最大化采样吞吐量（通常以每秒令牌数来衡量），同时保持可接受的采样保真度。相反，训练框架关注梯度计算的数值稳定性和精度，通常使用更高精度的格式（例如 FP32）作为主权重和优化器状态。这些不同的优先级和限制导致训练和推理之间不可避免地出现微妙的不匹配。这种不匹配会导致梯度更新出现偏差，据观察，这种更新会破坏训练的稳定性([[1]](https://fengyao.notion.site/off-policy-rl)[[2]](https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15e dda）[[3]]（https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/#true-on-policy-rl）[[4]]（https://huggingface.co/papers/2510.26788）[[5]]（https://huggingface.co/papers/2510.18855））。为简单起见，考虑 REINFORCE 策略梯度：

$$
\nabla_\theta \mathcal{J}(x,\theta)
= \mathbb{E}_{y \sim \pi^\text{train}(\cdot \mid x,\theta)}
\left[ \nabla_\theta \log \pi^\text{train}(y \mid x,\theta) \cdot R(x,y) \right]
$$

这里 \\( x \\) 表示从某些数据分布中采样的提示， \\( \pi^\text{train} \\) 是训练引擎实现的策略。通过循环中的 vLLM，我们获得单独的推理策略 \\( \pi^\text{inference} \\)，因此有效策略梯度变为$$
\nabla_\theta \mathcal{J}_{\text{有偏差}}(x,\theta)
= \mathbb{E}_{y \sim \pi^\text{推理}(\cdot \mid x,\theta)}
\left[ \nabla_\theta \log \pi^\text{train}(y \mid x,\theta) \cdot R(x,y) \right]。
$$

这将原本基于策略的强化学习问题变成了基于非策略的问题。

纠正这种分布变化的标准方法是**重要性抽样（IS）**。我们提供两种 IS 变体：[Truncated Importance Sampling (TIS)](paper_index#truncated-importance-sampling) 和 [Masked Importance Sampling (MIS)](paper_index#masked-importance-sampling)。两种变体都可以应用于令牌级别或序列级别。让 \\( \rho \\) 表示重要性权重，例如每个标记 \\( \rho_t \\) 或每个序列 \\( \rho_{\text{seq}} \\) 。在 TIS 下，超出范围 `[vllm_importance_sampling_clip_min, vllm_importance_sampling_clip_max]` 的比率将被剪裁，

$$
\rho \leftarrow \text{clip}(\rho, C_{\min}, C_{\max})。
$$

最初的[TIS paper](https://huggingface.co/papers/1606.02647)提出了单一上限裁剪机制，即\\(\min(\rho, C_{\max})\\)。 TRL 中的实现通过引入下界来概括这一点，产生上面所示的双边公式，其灵感来自于 [IcePop](paper_index#masked-importance-sampling) 方法。  
请注意，在 IcePop 中，边界标记为 \\( \alpha \\) 和 \\( \beta \\)，而在 TRL 中我们使用 \\( C_{\min} \\) 和 \\( C_{\max} \\)。在 MIS 下，超出此范围的比率将设置为零，因此这些样本对梯度没有贡献。换句话说，在 TIS 下，离群样本的权重会降低，在 MIS 下会被丢弃。配置标志`vllm_importance_sampling_mode`选择IS变体（屏蔽或截断）和粒度（令牌级别或序列级别）。

重要性采样是对训练-推理不匹配的原则性算法响应。然而，还有更直接的方法试图减少两个发动机本身之间的不匹配。其中大部分是工程解决方案。例如，推理机中的[MiniMax M1 uses an FP32 language model head](https://huggingface.co/papers/2506.13585)。 Thinking Machines 已经探索了[deterministic inference kernels](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)，尽管这会带来显着的效率成本。 vLLM 通过在 Thinking Machines 的批量不变确定性内核上构建，已经展示了[bitwise consistent policies](https://blog.vllm.ai/2025/11/10/bitwise-consistent-train-inference.html)，但截至 2025 年 11 月，相对于标准 vLLM 推理，仍然存在相当大的吞吐量损失。

### 使用 Transformer 连续批处理加速训练作为 vLLM 的替代方案，您可以使用 Transformer 的内置连续批处理引擎来加快生成速度。连续批处理会立即从批次中删除已完成的序列，而不是等待最慢的序列完成。对于具有可变完成长度的任务（例如，数学推理），在大批量大小（N≥32）下，与默认`generate()`相比，这会产生更快的生成速度和更低的 VRAM 使用率。

> [!提示]
> 连续批处理是一种直接升级，无需服务器设置或重量同步。它在进程内运行，非常适合单 GPU 训练或内存受限的环境。为了获得大规模的最大生成吞吐量，请改用 vLLM。

```python
from trl import GRPOConfig

training_args = GRPOConfig(
    ...,
    use_transformers_continuous_batching=True,
    transformers_continuous_batching_config={
        "use_cuda_graph": False,
        "max_memory_percent": 0.4,  # lower values leave more VRAM for the training backward pass
    },
)
```

> [!提示]
> TRL 默认 `max_memory_percent` 为 `0.5`（而不是 Transformer 的 `0.9`），以便为训练后向传递留下足够的 VRAM。对于大型生成批次 (N≥32) 或者如果您看到内存不足错误，请将其调低至 `0.3`–`0.4`。

有关完整的训练示例，请参阅[⟦T717⟧](https://github.com/huggingface/trl/blob/main/examples/grpo_continuous_batching/grpo_continuous_batching.py)。

### GRPO 大规模：在多个节点上训练 70B+ 模型

在训练像 **Qwen2.5-72B** 这样的大型模型时，您需要进行多项关键优化，以使训练高效且可跨多个 GPU 和节点进行扩展。这些包括：- **DeepSpeed ZeRO 第 3 阶段**：ZeRO 利用数据并行性在多个 GPU 和 CPU 之间分配模型状态（权重、梯度、优化器状态），从而减少每个设备上的内存和计算需求。由于大型模型无法适应单个 GPU，因此需要使用 ZeRO Stage 3 来训练此类模型。欲了解更多详情，请参阅[DeepSpeed Integration](deepspeed_integration)。
- **torchrun**：PyTorch 的启动器在每个节点上为每个 GPU 启动一个进程，并通过公共集合点连接它们。欲了解更多详情，请参阅[Distributing Training](distributing_training)。
- **vLLM**：请参阅上一节，了解如何使用 vLLM 来加速生成。

下面是一个示例 SLURM 脚本，用于在多个节点上使用 GRPO 训练 70B 模型。该脚本在 4 个节点上训练模型，并使用第 5 个节点进行 vLLM 驱动的生成。

````嘘
#!/bin/bash
#SBATCH --节点=5
#SBATCH --gres=gpu:8

# 获取已分配节点列表
NODELIST=($(scontrol 显示主机名 $SLURM_JOB_NODELIST))