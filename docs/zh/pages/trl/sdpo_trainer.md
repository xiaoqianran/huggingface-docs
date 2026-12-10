<!-- huggingface-docs: machine-translated zh-CN from English source -->

#SDPO

自蒸馏策略优化 (SDPO) 在 [Reinforcement Learning via Self-Distillation](https://huggingface.co/papers/2601.20802) 中由 [Jonas Hübotter](https://huggingface.co/jonhue)、Frederike Lübeck、Lejs Behric、[Anton Baumann](https://huggingface.co/antonbaumann)、Marco Bagatella、Daniel Marta、Ido Hakimi、Idan Shenfeld、Thomas Kleine Buening、Carlos Guestrin 和 Andreas Krause 引入。

> 大型语言模型越来越多地通过代码和数学等可验证领域的强化学习进行后训练。然而，当前具有可验证奖励的强化学习方法（RLVR）仅从每次尝试的标量结果奖励中学习，从而造成了严重的信用分配瓶颈。许多可验证的环境实际上提供了丰富的文本反馈，例如运行时错误或判断评估，以解释尝试失败的原因。我们将这种设置形式化为具有丰富反馈的强化学习，并引入自蒸馏策略优化（SDPO），它将标记化反馈转换为密集学习信号，无需任何外部教师或显式奖励模型。 SDPO 将当前以反馈为条件的模型视为自学模型，并将其基于反馈的下一个代币预测提炼回策略中。通过这种方式，SDPO 利用模型的能力来回顾性地识别自己的错误-语境。在 LiveCodeBench v6 上的科学推理、工具使用和竞争性编程方面，SDPO 在强大的 RLVR 基线上提高了样本效率和最终准确性。值得注意的是，SDPO 的性能还优于标准 RLVR 环境中的基线，后者仅通过使用成功的推出作为失败尝试的隐式反馈来返回标量反馈。最后，在测试时将 SDPO 应用于单个问题可以加速发现困难的二元奖励任务，以 3 倍的尝试次数实现与 best-of-k 采样或多轮对话相同的发现概率。

## 它是如何工作的

SDPO 的目标是具有可验证奖励 (RLVR) 的强化学习，其中每次尝试仅产生稀疏标量奖励。它将其转变为密集的令牌级信号：对于每个提示，策略样本 `num_generations` 完成得分为 `reward_funcs`，成功的推出（加上可选的 `privileged_context` 反馈）成为教师重新提示，并且教师对完成情况的反馈通知分布被提炼回策略中。教师和学生是同一个网络，因此除了验证者之外不需要外部教师或奖励模型。

## 损失模式和老师`distillation_weight` 控制两个信号如何组合为凸组合：损失为 `(1 - distillation_weight) * policy_loss + distillation_weight * distillation_loss`。 `1.0`（默认）纯粹基于自蒸馏损失进行训练，`0.0`回落到标准 GRPO 式策略梯度，并且中间值将两者混合。蒸馏目标本身由`distillation_mode`设置 - `"sampled_token"`（默认）使用令牌级反向KL并需要`distillation_alpha=1.0`，而`"full_logits"`和`"topk_logits"`蒸馏完整或顶级`distillation_topk`词汇。

`teacher_model_kind` 选择教师权重：`"ema"`（默认）使用指数移动平均线跟踪学生，该指数移动平均线每 `teacher_sync_steps` 步以 `teacher_update_rate` 同步同步，`"live"` 直接重用当前学生，`"base"` 冻结初始权重。重新提示由 `use_successful_as_teacher`、`success_reward_threshold`、`dont_reprompt_on_self_success` 和 `reprompt_template` / `solution_template` / `feedback_template` 字符串控制。默认情况下，生成通过变压器运行，或者当`use_vllm=True`时通过vLLM（并置或服务器模式）运行。

## 预期的数据集列

每个示例必须提供：

- `prompt`：面向学生的提示
- `privileged_context`：可选的特权文本，例如环境反馈，在`include_environment_feedback=True`时使用

## 用法

```python
from datasets import Dataset

from trl.experimental.sdpo import SDPOConfig, SDPOTrainer

dataset = Dataset.from_dict(
    {
        "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
        "privileged_context": ["Your earlier answer used the wrong format."],
    }
)

training_args = SDPOConfig(
    output_dir="sdpo-model",
    distillation_mode="topk_logits",       # Explicitly select top-K logit distillation
    distillation_topk=100,                 # Required when using top-K logit distillation
    include_environment_feedback=True,     # Use dataset privileged_context for teacher reprompts
)

trainer = SDPOTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    reward_funcs=reward_func,
    args=training_args,
    train_dataset=dataset,
)
trainer.train()
```SDPO 始终需要`prompt` 色谱柱。要使用环境反馈，还需包含 `privileged_context` 列并设置 `include_environment_feedback=True`。 SDPO 将使用成功的部署，并且在启用后，该文本将用于构建教师自我提炼的重新提示。

## 从 vLLM 服务器为教师提供服务

对于 `teacher_model_kind="live"`，教师是当前的学生，其权重 vLLM **服务器** 已保存（它们在每个步骤的生成中都是同步的）。设置 `use_teacher_server=True` 对同一服务器上的教师对数概率进行评分，而不是运行单独的本地教师转发，从而将教师完全从训练步骤中删除：

```python
training_args = SDPOConfig(
    output_dir="sdpo-model",
    use_vllm=True,
    vllm_mode="server",
    teacher_model_kind="live",
    use_teacher_server=True,
    distillation_weight=1.0,
    distillation_mode="sampled_token",
)
```

使用教师服务器时：

- 需要`use_vllm=True`和`vllm_mode="server"`
- `teacher_model_kind`必须是`"live"`（服务器保存当前学生体重）
- `distillation_weight` 必须是 `1.0` （纯蒸馏；与策略损失的凸混合需要全词汇表 logits）
- `distillation_mode`必须是`"sampled_token"`（已实现代币上的反向KL）或`"topk_logits"`。服务器返回教师自己的 top-k log-probs，因此 `topk_logits` 提取了教师的 top-k 支持（与本地目标不同，它不能使用学生的支持）；有了`"live"`老师，这两个支持几乎重合。 `full_logits` 不可用。

## 回调训练器发出一小组回调挂钩，这些回调挂钩对于调试、可观察性和测试很有用。这些挂钩旨在作为实验自蒸馏工作流程的实用集成点。

共享自蒸馏挂钩：

- `on_self_distillation_batch_prepared`：当自蒸馏批次准备就绪时触发。当重要性采样裁剪输入可用时，有效负载包括`prompt_ids`、`completion_ids`和`old_per_token_logps`。
- `on_generation_batch_built`：创建新的缓冲生成批次时触发。有效负载包括`generate_every`和`steps_per_generation`。

SDPO 特定的钩子：

- `on_teacher_context_built`：SDPO 构建教师条件输入后触发。负载包括`teacher_input_ids`、`teacher_attention_mask`、`completion_mask`和`self_distillation_mask`。

## 示例脚本

使用 [⟦T66⟧](https://github.com/huggingface/trl/blob/main/examples/sdpo_math/sdpo_math.py) 从命令行启动 SDPO 训练。该脚本支持可验证的数学奖励、通过 `--feedback_column` 的环境反馈，以及通过标准 `ModelConfig` 标志的 PEFT/LoRA。

```bash
python examples/sdpo_math/sdpo_math.py \
    --model_name_or_path Qwen/Qwen2.5-Math-1.5B-Instruct \
    --dataset_name openai/gsm8k \
    --dataset_config main \
    --output_dir outputs/sdpo-qwen35-2b-gsm8k \
    --learning_rate 5e-5 \
    --dtype bfloat16 \
    --bf16 true \
    --max_completion_length 128 \
    --use_peft \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --num_generations 8 \
    --generation_batch_size 32 \
    --distillation_alpha 1.0 \
    --distillation_mode sampled_token \
    --distillation_weight 0.5 \
    --report_to none \
    --eval_strategy steps \
    --eval_steps 1000 \
    --save_strategy no
```

## SDPOConfig[[trl.experimental.sdpo.SDPOConfig]]

#### trl.experimental.sdpo.SDPOConfig[[trl.experimental.sdpo.SDPOConfig]]

```python
trl.experimental.sdpo.SDPOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 5e-05, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | None = None, trust_remote_code: bool = False, disable_dropout: bool = True, max_prompt_length: int | None = 512, num_generations: int = 8, num_generations_eval: int | None = None, max_completion_length: int | None = 256, ds3_gather_for_generation: bool = True, shuffle_dataset: bool = True, generation_batch_size: int | None = None, steps_per_generation: int | None = None, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, generation_kwargs: dict[str, typing.Any] | None = None, chat_template_kwargs: dict[str, typing.Any] | None = None, repetition_penalty: float = 1.0, cache_implementation: str | None = None, use_vllm: bool = False, use_teacher_server: bool = False, vllm_mode: str = 'colocate', vllm_model_impl: str = 'vllm', vllm_enable_sleep_mode: bool = False, vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8000, vllm_group_port: int = 51216, vllm_server_timeout: float = 240.0, vllm_tensor_parallel_size: int = 1, vllm_gpu_memory_utilization: float = 0.3, vllm_max_model_length: int | None = None, num_iterations: int = 1, loss_type: str = 'dapo', mask_truncated_completions: bool = False, dont_reprompt_on_self_success: bool = True, beta: float = 0.0, epsilon: float = 0.2, epsilon_high: float | None = None, importance_sampling_level: str = 'token', reward_weights: list[float] | None = None, scale_rewards: str = 'group', distillation_alpha: float = 1.0, distillation_mode: typing.Literal['sampled_token', 'full_logits', 'topk_logits'] = 'sampled_token', distillation_topk: int | None = None, distillation_is_clip: float | None = 2.0, distillation_add_tail: bool = False, distillation_weight: float = 1.0, teacher_model_kind: str = 'ema', teacher_update_rate: float = 0.05, teacher_sync_steps: int = 1, max_reprompt_len: int = 10240, use_successful_as_teacher: bool = True, success_reward_threshold: float = 1.0, reprompt_template: str = '{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n', solution_template: str = '\nCorrect solution:\n\n{successful_previous_attempt}\n\n', feedback_template: str = '\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}\n\n', include_environment_feedback: bool = False, environment_feedback_only_without_solution: bool = False, remove_thinking_from_demonstration: bool = False, diagnostics_warning_interval: int = 10, diagnostics_flat_tolerance: float = 1e-08)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/sdpo/sdpo_config.py#L24)

**控制在线政策目标的参数：**beta (`float`，*可选*，默认为`0.0`)：KL系数。如果`0.0`（默认），则不加载参考模型，减少内存使用，提高训练速度。 [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://huggingface.co/papers/2501.12948) 使用值`0.001`。

epsilon (`float`，*可选*，默认为`0.2`)：用于裁剪的 Epsilon 值。

epsilon_high (`float`, *可选*) ：用于裁剪的上限 epsilon 值。如果未指定，则默认为与参数`epsilon`中指定的下限相同的值。论文DAPO推荐`0.28`。

important_sampling_level（`str`，*可选*，默认为`"token"`）：控制是否在`'token'`或`'sequence'`级别计算重要性采样率。 `'token'` 保留原始的每个令牌对数概率比（每个令牌一个权重）。 `'sequence'` 对有效标记的对数概率比进行平均，以生成每个序列的单个比率。 GSPO 论文表明，序列级采样通常会产生更稳定的训练，并与序列级奖励更好地保持一致。

reward_weights (`list[float]`, *可选*) ：每个奖励函数的权重。必须与奖励函数的数量相匹配。如果`None`，则所有奖励的权重与权重`1.0`相等。scale_rewards（`str`或`bool`，*可选*，默认为`"group"`）：指定奖励的缩放策略。支持的值为： `True` 或 `'group'`（默认）：奖励按每个组内的标准差进行缩放，确保组内的单位方差。 `'batch'`：按照 PPO Lite 论文中的建议，奖励按整个批次的标准差进行缩放。 `False` 或 `'none'`：不应用缩放。 GRPO 博士的论文建议不要缩放奖励，因为按标准差缩放会引入问题级别的难度偏差。

**控制SDPO损失的参数：**

蒸馏_权重（`float`，*可选*，默认为`1.0`）：策略和自蒸馏目标之间的凸组合权重。损失为`(1 - distillation_weight) * policy_loss + distillation_weight * distillation_loss`。必须在`[0, 1]`。 `1.0`（默认）纯粹基于自蒸馏进行训练，`0.0`则回落到标准的 GRPO 式策略梯度，并且中间值将两者混合。

蒸馏_alpha（`float`，*可选*，默认为`1.0`）：散度插值系数。采样令牌 SDPO 需要官方反向 KL 设置`distillation_alpha=1.0`。蒸馏模式（`Literal["sampled_token", "full_logits", "topk_logits"]`，*可选*，默认为`"sampled_token"`）：蒸馏目标模式。 `sampled_token` 是默认的 SDPO 模式，需要`distillation_alpha=1.0`。

蒸馏_topk（`int`，*可选*）：logit级SDPO的Top-k近似。必须在 `distillation_mode=topk_logits` 时设置，否则未设置。

蒸馏_is_clip（`float`，*可选*，默认为`2.0`）：自蒸馏中重要性采样的裁剪系数。 `None` 禁用剪辑。

蒸馏_add_tail (`bool`, *可选*, 默认为`False`) : 是否为非top-k概率质量添加尾桶。

**控制老师的参数：**

Teacher_model_kind (`str`，*可选*，默认为`"ema"`)：语义教师选择。 `base` 使用初始学生，`live` 使用当前学生，`ema` 使用指数平均教师。

Teacher_update_rate（`float`，*可选*，默认为`0.05`）：用于 EMA 教师同步的教师更新率。

Teacher_sync_steps（`int`，*可选*，默认为`1`）：同步 EMA 教师模型的频率。

**控制重新提示的参数：**use_successful_as_teacher（`bool`，*可选*，默认为`True`）：使用成功的推出作为自我蒸馏的隐式反馈。

success_reward_threshold（`float`，*可选*，默认为`1.0`）：部署被视为成功演示的最低奖励。

dont_reprompt_on_self_success (`bool`，*可选*，默认为`True`)：当模型生成正确响应时跳过重新提示。

max_reprompt_len（`int`，*可选*，默认为`10240`）：自蒸馏中重新提示的最大长度。

reprompt_template (`str`，*可选*，默认为`"{prompt}{solution}{feedback}\n\nCorrectly solve the original question.\n"`)：用于重新提示老师成功演示的模板。

Solution_template（`str`，*可选*，默认为`"\nCorrect solution : \n\n{successful_previous_attempt}\n\n"`）：用于格式化成功演示文本的模板。

Feedback_template（`str`，*可选*，默认为`"\nThe following is feedback from your unsuccessful earlier attempt : \n\n{feedback_raw}\n\n"`）：用于格式化环境反馈以进行重新提示的模板。

include_environment_feedback（`bool`，*可选*，默认为`False`）：是否在教师提示中包含环境反馈（如果可用）。environment_feedback_only_without_solution (`bool`，*可选*，默认为`False`)：是否仅在没有成功的解决方案可用时使用反馈。

remove_thinking_from_demonstration (`bool`，*可选*，默认为`False`)：是否从演示文本中删除<think>...</think>块。

**控制诊断的参数：**

Diagnostics_warning_interval（`int`，*可选*，默认为`10`）：每 N 个连续的退化步骤发出重复的训练器诊断。设置为 0 以禁用。

Diagnostics_flat_tolerance（`float`，*可选*，默认为`1e-8`）：用于决定奖励方差或重新提示活动是否实际上为零的容差。

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：`transformers.AutoModelForCausalLM.from_pretrained`的关键字参数，当`SDPOTrainer`的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)。也适用于奖励模型和奖励标记器负载。disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型中的dropout。这对于使用参考模型进行训练非常有用，因为它可以防止模型为同一输入生成不同的对数概率。

**控制数据预处理的参数：**

remove_unused_columns (`bool`，*可选*，默认为`False`)：是否仅在数据集中保留“提示”列。如果您使用的自定义奖励函数需要除“提示”和“完成”之外的任何列，则应将其保留为 `False`。

max_prompt_length（`int`，*可选*，默认为`512`）：最大提示长度。较长的提示从左侧被截断。

shuffle_dataset (`bool`，*可选*，默认为`True`)：是否对训练数据集进行混洗。

**控制生成的参数：**

num_ Generations (`int`，*可选*，默认为`8`)：采样的代数。有效批量大小 (num_processes * per_device_batch_size *gradient_accumulation_steps) 必须能被该值整除。num_ Generations_eval (`int`, *可选*) ：评估期间采样的代数。这允许在评估期间使用更少的代数以节省计算。如果`None`，则使用`num_generations`的值。

max_completion_length (`int`，*可选*，默认为`256`)：生成的补全的最大长度。

温度（`float`，*可选*，默认为`1.0`）：采样温度。温度越高，完成的随机性越大。

top_p（`float`，*可选*，默认为`1.0`）：控制要考虑的顶部标记的累积概率的浮点。必须在 (0, 1] 范围内。设置为 1.0 以考虑所有标记。

top_k（`int`，*可选*，默认为`0`）：为 top-k 过滤保留的最高概率词汇标记的数量。如果`0`，则禁用top-k-过滤并考虑所有标记。

min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 0.0 到 1.0 之间的值。典型值在 0.01-0.2 范围内。repetition_penalty（`float`，*可选*，默认为`1.0`）：根据新标记是否出现在提示和到目前为止生成的文本中来惩罚新标记的浮点数。值 > 1.0 鼓励模型使用新令牌，而值 < 1.0 鼓励模型重复令牌。

cache_implementation (`str`, *可选*) ：当 use_vllm 设置为 False 时，实现缓存方法以加快生成速度。

Generation_kwargs (`dict[str, Any]`, *可选*) ：采样完成时传递给`GenerationConfig`（如果使用变压器）或`SamplingParams`（如果使用vLLM）的附加关键字参数。这可以用于进一步自定义生成行为，例如设置`suppress_tokens`、`num_beams`等。如果它包含与其他生成参数冲突的键（如`min_p`、`top_p`等），它们将覆盖它们。

chat_template_kwargs (`dict[str, Any]`, *可选*) ：生成补全时传递给 `apply_chat_template` 函数的附加关键字参数。ds3_gather_for_ Generation（`bool`，*可选*，默认为`True`）：此设置适用于 DeepSpeed ZeRO-3。如果启用，则会收集策略模型权重以进行生成，从而提高生成速度。然而，禁用此选项允许训练模型超过单个 GPU 的 VRAM 容量，尽管代价是生成速度较慢。禁用此选项与 vLLM 生成不兼容。

**由 vLLM 提供支持的控制发电加速的参数：**

use_vllm (`bool`，*可选*，默认为`False`) ：是否使用 vLLM 生成补全。如果设置为`True`，训练器将使用 vLLM 进行生成，而不是默认的 model.generate()。需要安装`vllm`。

use_teacher_server（`bool`，*可选*，默认为`False`）：从正在运行的 vLLM 生成服务器而不是本地教师转发计算教师日志概率。仅支持 {'sampled_token', 'topk_logits'} 中的 `teacher_model_kind='live'` 和 `use_vllm=True`、`vllm_mode='server'`、`distillation_weight=1.0`（纯蒸馏）和 `distillation_mode`（服务器返回教师的 top-k logprobs，而不是完整词汇表； `topk_logits` 是老师自己的top-k 支持的精华）。vllm_mode（`str`，*可选*，默认为`"colocate"`）：当`use_vllm`设置为`True`时用于vLLM集成的模式。必须是 `'server'` 或 `'colocate'` 之一。 `'server'`：训练器将生成请求发送到单独的 vLLM 服务器。确保 vLLM 服务器正在运行（以 `vllm serve` 开头）。 `'colocate'`：vLLM 将在同一进程中运行并共享训练 GPU。这避免了对单独服务器的需要，但可能会导致训练资源争用。

vllm_model_impl（`str`，*可选*，默认为`"vllm"`）：用于 vLLM 的模型实现。必须是 `transformers` 或 `vllm` 之一。 `transformers`：使用`transformers`后端进行模型实现。 `vllm`：使用`vllm`库进行模型实现。

vllm_enable_sleep_mode（`bool`，*可选*，默认为`False`）：启用 vLLM 睡眠模式以在优化器步骤期间卸载权重/缓存。保持 GPU 内存使用率较低，但唤醒引擎会增加主机到设备的传输延迟。

vllm_server_base_url（`str`，*可选*）：vLLM 服务器的基本 URL（例如“http://localhost:8000”）。如果提供，则忽略`vllm_server_host`和`vllm_server_port`。vllm_server_host（`str`，*可选*，默认为`"0.0.0.0"`）：要连接的 vLLM 服务器的主机。如果提供了 vllm_server_base_url，则忽略。

vllm_server_port（`int`，*可选*，默认为`8000`）：要连接的 vLLM 服务器的端口。如果提供了 vllm_server_base_url，则忽略。

vllm_group_port（`int`，*可选*，默认为`51216`）：权重更新组的端口号。这用于与 vLLM 服务器通信。除非端口被占用，否则无需更改。

vllm_server_timeout（`float`，*可选*，默认为`240.0`）：等待 vLLM 服务器启动的总超时持续时间（以秒为单位）。如果服务器在超时后未启动，则会引发 `ConnectionError`。

vllm_tensor_parallel_size（`int`，*可选*，默认为`1`）：控制vLLM的张量并行大小。此设置仅在 `vllm_mode` 设置为 `'colocate'` 时适用。如果您使用 `vllm_mode='server'`，则在通过 `--vllm_tensor_parallel_size` 标志启动 vLLM 服务器时必须单独传递此参数。vllm_gpu_memory_utilization（`float`，*可选*，默认为`0.3`）：控制 vLLM 的 GPU 内存利用率。此设置仅在 `vllm_mode` 设置为 `'colocate'` 时适用。如果您使用 `vllm_mode='server'`，则在通过 `--vllm_gpu_memory_utilization` 标志启动 vLLM 服务器时必须单独传递此参数。

vllm_max_model_length（`int`，*可选*）：vLLM 的上下文窗口。将其设置为至少数据集中的最大提示长度加上`max_completion_length`；如果省略，则从模型配置中推断。

**控制训练的参数：**loss_type（`str`，*可选*，默认为`"dapo"`）：指定要使用的损失公式。支持的值为“grpo”、“bnpo”、“dr_grpo”和“dapo”。 'grpo'：通过对序列长度进行标准化来聚合令牌级别的损失。由于长度偏差，不推荐 - 这种方法倾向于更喜欢具有积极优势的较短完成和具有消极优势的较长完成。 'dapo'（默认）：通过使用全局累积批次中的活动代币数量进行标准化来聚合代币级别的损失。 DAPO论文中引入了该方法，以消除长度偏差。 'dr_grpo'：通过使用全局常量标准化来聚合代币级别的损失。 Dr.GRPO论文中介绍了这种方法，以消除长度偏差。常数的值对应于`max_completion_length`。 'bnpo'：通过使用本地批次中的活动代币数量进行标准化来聚合代币级别的损失。请注意，标准化仅在本地批次上执行，因此尽管有效批次大小恒定，但结果可能会因本地批次大小而略有不同。当使用`per_device_train_batch_size==1`时，损失相当于GRPO损失。num_iterations (`int`，*可选*，默认为`1`)：每批的迭代次数（在算法中表示为μ）。

Generation_batch_size (`int`, *可选*) ：用于生成的批次大小。如果`None`，则默认为有效训练批量大小：`per_device_train_batch_size * num_processes * steps_per_generation`。

steps_per_ Generation (`int`, *可选*) ：每代的步数。如果`None`，则默认为`gradient_accumulation_steps`。

mask_truncated_completions（`bool`，*可选*，默认为`False`）：启用后，截断的完成将被排除在损失计算之外，防止它们在训练期间受到错误的惩罚并引入噪声。根据 DAPO 论文，这是训练稳定性的一个很好的实践。

[experimental.sdpo.SDPOTrainer](/docs/trl/v1.20.0/en/sdpo_trainer#trl.experimental.sdpo.SDPOTrainer) 的配置类。

## SDPOTrainer[[trl.experimental.sdpo.SDPOTrainer]]

#### trl.experimental.sdpo.SDPOTrainer[[trl.experimental.sdpo.SDPOTrainer]]

```python
trl.experimental.sdpo.SDPOTrainer(model: typing.Union[str, transformers.modeling_utils.PreTrainedModel, torch.nn.Module], reward_funcs: typing.Any | list[typing.Any] | None = None, args: trl.experimental.sdpo.sdpo_config.SDPOConfig | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, reward_processing_classes: transformers.tokenization_utils_base.PreTrainedTokenizerBase | list[transformers.tokenization_utils_base.PreTrainedTokenizerBase] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), peft_config = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/sdpo/sdpo_trainer.py#L323)

自蒸馏策略优化 (SDPO) 培训师。SDPO 通过从模型自身的高回报轨迹中进行自我蒸馏来增强策略优化。它
将标记化反馈转换为密集学习信号，无需任何外部教师或明确的奖励模型。
SDPO 将当前以反馈为条件的模型视为自学模型，并提炼出其反馈信息
下一个代币预测返回到策略中。

#### 训练[[trl.experimental.sdpo.SDPOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.experimental.sdpo.SDPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.sdpo.SDPOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是 `blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。