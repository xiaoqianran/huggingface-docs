<!-- huggingface-docs: machine-translated zh-CN from English source -->

#SDFT

Idan Shenfeld、Mehul Damani、Jonas Hübotter 和 Pulkit Agrawal 在论文[Self-Distillation Enables Continual Learning](https://huggingface.co/papers/2601.19897) 中描述了自蒸馏微调 (SDFT)。

> 持续学习，使模型能够在不降低现有能力的情况下获得新的技能和知识，仍然是基础模型面临的基本挑战。虽然策略强化学习可以减少遗忘，但它需要通常不可用的显式奖励函数。从专家演示中学习是主要的替代方案，它以监督微调（SFT）为主，这本质上是脱离策略的。我们引入了自蒸馏微调（SDFT），这是一种简单的方法，可以直接从演示中进行在策略学习。 SDFT 通过使用演示条件模型作为自己的老师来利用情境学习，生成符合策略的训练信号，在获取新技能的同时保留先前的能力。在技​​能学习和知识获取任务中，SDFT 始终优于 SFT，实现了更高的新任务准确性，同时大幅减少了灾难性遗忘。在顺序学习实验中，SDFT 使单个模型能够随着时间的推移积累多种技能，而无需 p性能回归，将在政策蒸馏建立为从演示中持续学习的实用路径。

## 它是如何工作的

对演示文本进行非策略的普通监督微调训练，这往往会覆盖先前的功能。 SDFT 改为按策略学习：学生从普通的 `prompt` 中生成，教师（显示 `prompt` 的相同模型加上示例的 `privileged_context`）对这些标记重新评分，并将其演示条件分布提炼回学生。教师和学生是一个网络，仅在他们所看到的方面有所不同，从而创建了一个“自我蒸馏”循环。

## 选择老师`teacher_model_kind` 选择模型的哪个副本充当教师。 `"base"`（默认）将初始权重冻结为固定参考，与论文相匹配； `"live"`重用当前学生作为零滞后自教师； `"ema"` 维持指数移动平均线，每 `teacher_sync_steps` 步以速率 `teacher_update_rate` 重新同步。在 PEFT 下，`"base"` 是通过在教师转发期间禁用适配器来恢复基本权重而获得的，而带有纯 LoRA 训练的`"ema"` 将移动平均值保存在专用的 `"teacher"` 适配器中，而不是第二个模型副本中。不支持具有非纯 LoRA PEFT 模型（例如 `modules_to_save` 或 `bias`）的 `"ema"`，因为单独的 EMA 副本无法与学生进行参数匹配。

默认情况下，学生根据简单的提示生成；将 `generate_from_teacher=True` 设置为从演示条件提示中采样，以策略保真度换取更高质量的推出。蒸馏目标由`distillation_mode`（默认为`"topk_logits"`，也有`"full_logits"`和`"sampled_token"`替代）、`distillation_alpha`和`distillation_topk`设置； `num_loss_tokens_to_skip` 从损失中删除领先的完成代币。培训仅限文字；默认情况下，生成通过变压器运行，或者当`use_vllm=True`时通过vLLM（并置或服务器模式）运行。

## 用法

```python
from datasets import Dataset

from trl.experimental.sdft import SDFTConfig, SDFTTrainer

dataset = Dataset.from_dict(
    {
        "prompt": [[{"role": "user", "content": "Solve 2+2."}]],
        "privileged_context": ["Example answer: 4."],
    }
)

training_args = SDFTConfig(
    output_dir="sdft-model",
    distillation_alpha=0.5,
    distillation_mode="topk_logits",
    distillation_topk=5,
    max_completion_length=64,
)

trainer = SDFTTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    args=training_args,
    train_dataset=dataset,
)
trainer.train()
```要从教师条件提示而不是学生提示生成，请设置 `generate_from_teacher=True`。
要自定义教师提示的构建方式，请在 [experimental.sdft.SDFTConfig](/docs/trl/v1.20.0/en/sdft_trainer#trl.experimental.sdft.SDFTConfig) 上设置 `teacher_prompt_template`。

## 从 vLLM 服务器为教师提供服务

对于 `teacher_model_kind="live"`，教师是当前的学生，其权重 vLLM **服务器** 已经保存（它们在每个步骤的生成中都是同步的）。设置 `use_teacher_server=True` 对同一服务器上的教师对数概率进行评分，而不是运行单独的本地教师转发，从而将教师完全从训练步骤中删除：

```python
training_args = SDFTConfig(
    output_dir="sdft-model",
    use_vllm=True,
    vllm_mode="server",
    teacher_model_kind="live",
    use_teacher_server=True,
    distillation_mode="sampled_token",
)
```

使用教师服务器时：

- 需要`use_vllm=True`和`vllm_mode="server"`
- `teacher_model_kind`必须是`"live"`（服务器保存当前学生体重）
- `distillation_mode`必须是`"sampled_token"`（已实现代币上的反向KL）或`"topk_logits"`。服务器返回教师自己的 top-k log-probs，因此 `topk_logits` 提取了教师的 top-k 支持（与本地目标不同，它不能使用学生的支持）；对于`"live"`老师来说，这两个支持几乎是一致的。 `full_logits` 不可用。

## 预期的数据集列

每个示例必须提供：

- `prompt`：面向学生的提示
- `privileged_context`：仅额外的教师专用信息，例如演示、提示或特权反馈培训师提示处理支持标准文本提示和对话提示。

## 回调

训练器发出一小组回调挂钩，这些回调挂钩对于调试、可观察性和测试很有用。这些挂钩旨在作为实验自蒸馏工作流程的实用集成点。

共享自蒸馏挂钩：

- `on_self_distillation_batch_prepared`：当自蒸馏批次准备就绪时触发。当重要性采样裁剪输入可用时，有效负载包括`prompt_ids`、`completion_ids`和`old_per_token_logps`。
- `on_generation_batch_built`：创建新的缓冲生成批次时触发。有效负载包括`generate_every`和`steps_per_generation`。

SDFT 特定的钩子：

- `on_generation_prompts_selected`：当 SDFT 选择在策略生成的提示源时触发。负载包括所选的`generation_prompts`和对应的`generation_prompt_text`。

## 示例脚本

使用[⟦T58⟧](https://github.com/huggingface/trl/blob/main/examples/sdft_privileged_context/sdft_privileged_context.py)从命令行启动SDFT训练。该脚本支持来自 Hub 的任何因果 LM、通过 `--dataset_path` 的自定义本地数据集以及通过标准 `ModelConfig` 标志的 PEFT/LoRA。

```bash
python examples/sdft_privileged_context/sdft_privileged_context.py \
    --model_name_or_path Qwen/Qwen3.5-0.8B \
    --dataset_name your-org/your-dataset \
    --output_dir outputs/sdft-qwen3.5-0.8b \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 2e-5 \
    --max_prompt_length 1024 \
    --max_completion_length 512 \
    --generate_from_teacher \
    --teacher_model_kind ema \
    --teacher_sync_steps 1 \
    --teacher_update_rate 0.05 \
    --eval_strategy steps \
    --eval_steps 50 \
    --report_to wandb
```

原始实现可在[idanshen/Self-Distillation](https://github.com/idanshen/Self-Distillation)获得。

## SDFTConfig[[trl.experimental.sdft.SDFTConfig]]

#### trl.experimental.sdft.SDFTConfig[[trl.experimental.sdft.SDFTConfig]]

```python
trl.experimental.sdft.SDFTConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 5e-05, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | None = None, trust_remote_code: bool = False, disable_dropout: bool = True, max_prompt_length: int | None = 512, num_generations: int = 8, num_generations_eval: int | None = None, max_completion_length: int | None = 256, ds3_gather_for_generation: bool = True, shuffle_dataset: bool = True, generation_batch_size: int | None = None, steps_per_generation: int | None = None, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, generation_kwargs: dict[str, typing.Any] | None = None, chat_template_kwargs: dict[str, typing.Any] | None = None, repetition_penalty: float = 1.0, cache_implementation: str | None = None, use_vllm: bool = False, use_teacher_server: bool = False, vllm_mode: str = 'colocate', vllm_model_impl: str = 'vllm', vllm_enable_sleep_mode: bool = False, vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8000, vllm_group_port: int = 51216, vllm_server_timeout: float = 240.0, vllm_tensor_parallel_size: int = 1, vllm_gpu_memory_utilization: float = 0.3, vllm_max_model_length: int | None = None, num_iterations: int = 1, teacher_model_kind: str = 'base', teacher_update_rate: float = 0.05, teacher_sync_steps: int = 1, distillation_alpha: float = 0.5, distillation_mode: typing.Literal['sampled_token', 'full_logits', 'topk_logits'] = 'topk_logits', distillation_topk: int | None = 100, distillation_is_clip: float | None = 2.0, distillation_add_tail: bool = False, generate_from_teacher: bool = False, teacher_prompt_template: str = '{prompt}\n\n{privileged_context}', num_loss_tokens_to_skip: int = 0)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/sdft/sdft_config.py#L24)**控制SDFT损失的参数：**

蒸馏_alpha（`float`，*可选*，默认为`0.5`）：SDFT top-k logit蒸馏的散度插值系数。

蒸馏模式（`Literal["sampled_token", "full_logits", "topk_logits"]`，*可选*，默认为`"topk_logits"`）：蒸馏目标模式。 SDFT 默认采用 top-k logit 蒸馏。

蒸馏_topk（`int`，*可选*，默认为`100`）：默认SDFT top-k logit目标使用的顶级令牌数量。

蒸馏_is_clip（`float`，*可选*，默认为`2.0`）：自蒸馏中重要性采样的裁剪系数。 `None` 禁用剪辑。

蒸馏_add_tail (`bool`, *可选*, 默认为`False`) : 是否为非top-k概率质量添加尾桶。

num_loss_tokens_to_skip（`int`，*可选*，默认为`0`）：要从蒸馏损失中排除的初始完成令牌的数量。

**控制老师的参数：**

Teacher_model_kind（`str`，*可选*，默认为`"base"`）：SDFT 的语义教师选择。 `base` 使用初始学生，`live` 使用当前学生，`ema` 使用指数平均教师。Teacher_update_rate (`float`，*可选*，默认为`0.05`)：`teacher_model_kind="ema"`时使用的EMA更新率。值 `1.0` 将更新减少为硬覆盖，定期将教师重新同步到当前学生权重。

Teacher_sync_steps（`int`，*可选*，默认为`1`）：教师更新之间的优化器步骤数。

**控制教师条件生成的参数：**

generate_from_teacher (`bool`，*可选*，默认为`False`)：策略生成是否应使用教师条件提示而不是学生提示。

Teacher_prompt_template（`str`，*可选*，默认为`"{prompt}\n\n{privileged_context}"`）：用于将学生提示和特权上下文组合到教师提示中的模板。

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：`transformers.AutoModelForCausalLM.from_pretrained`的关键字参数，当`SDFTTrainer`的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)，供学生和老师使用。disable_dropout (`bool`, *可选*, 默认为`True`) : 是否在学生和教师模型中禁用 dropout。

**控制数据预处理的参数：**

remove_unused_columns (`bool`，*可选*，默认为`False`)：是否只保留数据集中训练器所需的列。如果您提供培训师需要的额外列（例如 `privileged_context`），请将其保留为 `False`。

max_prompt_length（`int`，*可选*，默认为`512`）：最大提示长度。较长的提示从左侧被截断。

shuffle_dataset (`bool`，*可选*，默认为`True`)：是否对训练数据集进行混洗。

**控制生成的参数：**

num_ Generations (`int`，*可选*，默认为`8`)：采样的代数。有效批量大小 (num_processes * per_device_batch_size *gradient_accumulation_steps) 必须能被该值整除。

num_ Generations_eval (`int`, *可选*) ：评估期间采样的代数。这允许在评估期间使用更少的代数以节省计算。如果`None`，则使用`num_generations`的值。max_completion_length (`int`，*可选*，默认为`256`)：生成的补全的最大长度。

温度（`float`，*可选*，默认为`1.0`）：采样温度。温度越高，完成的随机性越大。

top_p（`float`，*可选*，默认为`1.0`）：控制要考虑的顶部令牌的累积概率的浮点。必须在 (0, 1] 范围内。设置为 1.0 以考虑所有标记。

top_k（`int`，*可选*，默认为`0`）：为 top-k 过滤保留的最高概率词汇标记的数量。如果`0`，则禁用top-k-过滤并考虑所有标记。

min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 0.0 到 1.0 之间的值。典型值在 0.01-0.2 范围内。

repetition_penalty (`float`，*可选*，默认为`1.0`)：根据新标记是否出现在提示和迄今为止生成的文本中来惩罚新标记的浮点数。值 > 1.0 鼓励模型使用新令牌，而值 < 1.0 鼓励模型重复令牌。cache_implementation (`str`, *可选*) ：当 use_vllm 设置为 False 时，实现缓存方法以加快生成速度。

Generation_kwargs (`dict[str, Any]`, *可选*) ：采样完成时传递给`GenerationConfig`（如果使用变压器）或`SamplingParams`（如果使用vLLM）的附加关键字参数。这可以用于进一步自定义生成行为，例如设置`suppress_tokens`、`num_beams`等。如果它包含与其他生成参数冲突的键（如`min_p`、`top_p`等），它们将覆盖它们。

chat_template_kwargs (`dict[str, Any]`, *可选*) ：生成补全时传递给 `apply_chat_template` 函数的附加关键字参数。

ds3_gather_for_ Generation（`bool`，*可选*，默认为 `True`）：此设置适用于 DeepSpeed ZeRO-3。如果启用，则会收集策略模型权重以进行生成，从而提高生成速度。然而，禁用此选项允许训练模型超过单个 GPU 的 VRAM 容量，尽管代价是生成速度较慢。禁用此选项与 vLLM 生成不兼容。

**由 vLLM 提供支持的控制发电加速的参数：**use_vllm (`bool`，*可选*，默认为`False`) ：是否使用 vLLM 生成补全。如果设置为`True`，训练器将使用 vLLM 进行生成，而不是默认的 model.generate()。需要安装`vllm`。

use_teacher_server（`bool`，*可选*，默认为`False`）：从正在运行的 vLLM 生成服务器而不是本地教师转发计算教师日志概率。仅支持 {'sampled_token', 'topk_logits'} 中的 `teacher_model_kind='live'` 以及 `use_vllm=True` 和 `vllm_mode='server'` 以及 `distillation_mode`（服务器返回教师的 top-k logprobs，而不是完整词汇表；`topk_logits` 提炼出教师自己的 top-k 支持）。

vllm_mode（`str`，*可选*，默认为`"colocate"`）：当`use_vllm`设置为`True`时用于vLLM集成的模式。必须是 `'server'` 或 `'colocate'` 之一。 `'server'`：训练器将生成请求发送到单独的 vLLM 服务器。确保 vLLM 服务器正在运行（以 `vllm serve` 开头）。 `'colocate'`：vLLM 将在同一进程中运行并共享训练 GPU。这避免了对单独服务器的需要，但可能会导致训练资源争用。vllm_model_impl（`str`，*可选*，默认为`"vllm"`）：用于 vLLM 的模型实现。必须是 `transformers` 或 `vllm` 之一。 `transformers`：使用`transformers`后端进行模型实现。 `vllm`：使用`vllm`库进行模型实现。

vllm_enable_sleep_mode（`bool`，*可选*，默认为`False`）：启用 vLLM 睡眠模式以在优化器步骤期间卸载权重/缓存。保持 GPU 内存使用率较低，但唤醒引擎会增加主机到设备的传输延迟。

vllm_server_base_url（`str`，*可选*）：vLLM 服务器的基本 URL（例如“http://localhost:8000”）。如果提供，则忽略 `vllm_server_host` 和 `vllm_server_port`。

vllm_server_host（`str`，*可选*，默认为`"0.0.0.0"`）：要连接的 vLLM 服务器的主机。如果提供了 vllm_server_base_url，则忽略。

vllm_server_port（`int`，*可选*，默认为`8000`）：要连接的 vLLM 服务器的端口。如果提供了 vllm_server_base_url，则忽略。

vllm_group_port（`int`，*可选*，默认为`51216`）：权重更新组的端口号。这用于与 vLLM 服务器通信。除非端口被占用，否则无需更改。vllm_server_timeout（`float`，*可选*，默认为`240.0`）：等待 vLLM 服务器启动的总超时持续时间（以秒为单位）。如果服务器在超时后未启动，则会引发 `ConnectionError`。

vllm_tensor_parallel_size（`int`，*可选*，默认为`1`）：控制vLLM的张量并行大小。此设置仅在 `vllm_mode` 设置为 `'colocate'` 时适用。如果您使用 `vllm_mode='server'`，则在通过 `--vllm_tensor_parallel_size` 标志启动 vLLM 服务器时必须单独传递此参数。

vllm_gpu_memory_utilization（`float`，*可选*，默认为`0.3`）：控制 vLLM 的 GPU 内存利用率。此设置仅在 `vllm_mode` 设置为 `'colocate'` 时适用。如果您使用 `vllm_mode='server'`，则在通过 `--vllm_gpu_memory_utilization` 标志启动 vLLM 服务器时必须单独传递此参数。

vllm_max_model_length（`int`，*可选*）：vLLM 的上下文窗口。将其设置为至少数据集中的最大提示长度加上`max_completion_length`；如果省略，则从模型配置中推断。

**控制训练的参数：**

num_iterations (`int`，*可选*，默认为`1`)：每批的迭代次数（在算法中表示为μ）。Generation_batch_size (`int`, *可选*) ：用于生成的批次大小。如果`None`，则默认为有效训练批量大小：`per_device_train_batch_size * num_processes * steps_per_generation`。

steps_per_ Generation (`int`, *可选*) ：每代的步数。如果`None`，则默认为`gradient_accumulation_steps`。

[experimental.sdft.SDFTTrainer](/docs/trl/v1.20.0/en/sdft_trainer#trl.experimental.sdft.SDFTTrainer) 的配置类。

## SDFTTrainer[[trl.experimental.sdft.SDFTTrainer]]

#### trl.experimental.sdft.SDFTTrainer[[trl.experimental.sdft.SDFTTrainer]]

```python
trl.experimental.sdft.SDFTTrainer(model: typing.Union[str, transformers.modeling_utils.PreTrainedModel, torch.nn.Module], args: trl.experimental.sdft.sdft_config.SDFTConfig | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/sdft/sdft_trainer.py#L207)

用于 SDFT 式策略自我蒸馏的培训器，具有明确的教师提示。

#### 火车[[trl.experimental.sdft.SDFTTrainer.train]]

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

#### save_model[[trl.experimental.sdft.SDFTTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4133)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.sdft.SDFTTrainer.push_to_hub]]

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

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

### SDPO
https://huggingface.co/docs/trl/v1.20.0/sdpo_trainer.md