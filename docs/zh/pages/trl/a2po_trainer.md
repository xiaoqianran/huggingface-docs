<!-- huggingface-docs: machine-translated zh-CN from English source -->

# A2PO

[⟦T89⟧](https://huggingface.co/models?other=a2po,trl)

TRL 支持 A\*-PO（最优优势回归），如 Kianté Brantley、Mingyu Chen、Zhaolin Gau、Jason D. Lee、Wen Sun、Wenhao Zhan 和 Xu Zhou Zhu 的论文 [Accelerating RL for LLM Reasoning with Optimal Advantage Regression](https://huggingface.co/papers/2505.20686) 中所述。

论文摘要如下：

> 强化学习 (RL) 已成为微调大型语言模型 (LLM) 以提高复杂推理能力的强大工具。然而，最先进的策略优化方法通常会遭受高计算开销和内存消耗，这主要是由于每个提示需要多代以及对批评者网络或当前策略的优势估计的依赖。在本文中，我们提出了 A\*-PO，一种新颖的两阶段策略优化框架，它直接逼近最优优势函数，并能够有效训练 LLM 的推理任务。在第一阶段，我们利用参考策略的离线采样来估计最优价值函数 V\*，从而消除了昂贵的在线价值估计的需要。在第二阶段，我们使用简单的最小二乘回归损失来执行策略更新，每个提示仅生成一次。理论上，我们建立性能保证并证明 KL 正则化 RL 目标可以在不需要复杂的探索策略的情况下进行优化。根据经验，与 PPO、GRPO 和 REBEL 相比，A\*-PO 在各种数学推理基准测试中实现了具有竞争力的性能，同时将训练时间缩短了 2 倍，峰值内存使用量降低了 30% 以上。

## 用法

A\*-PO 假设一个**二元的、可验证的奖励** (`r ∈ {0, 1}`) 并分两个阶段运行：

1. **离线价值估计。** 在训练之前，从每个提示的参考策略中采样`num_value_samples`完成情况，并使用`reward_funcs`进行评分。根据提示估计并缓存最佳值 `V*(x) = β₁·log(mean_i exp(r(x, yᵢ)/β₁))`。
2. **在策略回归。** 在训练期间，根据当前策略的每个提示生成一个完成。损失是隐性奖励`β₂·log(π(y|x)/π_ref(y|x))`和最优优势`r(x, y) − V*(x)`之间的平方误差。

```python
from trl.experimental.a2po import A2POConfig, A2POTrainer

# A*-PO assumes a binary, verifiable reward in {0, 1}.
def reward_correct(completions, ground_truth, **kwargs):
    return [float(completion.strip() == truth) for completion, truth in zip(completions, ground_truth)]

training_args = A2POConfig(
    output_dir="Qwen2.5-0.5B-A2PO",
    num_value_samples=8,  # Stage 1: samples per prompt from the reference policy to estimate V*
    beta1=0.5,  # Stage 1: KL temperature for the V* estimate
    beta2=1e-3,  # Stage 2: KL temperature for the regression target
)
trainer = A2POTrainer(
    model="Qwen/Qwen2.5-0.5B",
    reward_funcs=reward_correct,
    args=training_args,
    train_dataset=...,
)
trainer.train()
```

由于 `V*` 完全根据参考策略样本估计，因此 A\*-PO 不能超过参考策略的 Pass@K。官方实现可以在[ZhaolinGao/A-PO](https://github.com/ZhaolinGao/A-PO)找到。

## A2POTrainer[[trl.experimental.a2po.A2POTrainer]]

#### trl.experimental.a2po.A2POTrainer[[trl.experimental.a2po.A2POTrainer]]

```python
trl.experimental.a2po.A2POTrainer(model: transformers.modeling_utils.PreTrainedModel | str, reward_funcs: collections.abc.Callable[..., list[float]] | list[collections.abc.Callable[..., list[float]]], args: trl.experimental.a2po.a2po_config.A2POConfig | None = None, train_dataset = None, eval_dataset = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | None = None, callbacks = None, optimizers = (None, None))
```

[Source](https://github.com/huggingface/trl/blob/v1.19.0/trl/experimental/a2po/a2po_trainer.py#L48)

**参数：**model (`PreTrainedModel` 或 `str`) ：要训练的模型，或传递给[from_pretrained](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的模型标识符（字符串）。

reward_funcs（`Callable`或`list[Callable]`）：奖励函数。每个都采用 `prompts` 和 `completions`（加上数据集列作为关键字参数）并返回浮动奖励列表。当提供多个时，它们的加权和（参见`A2POConfig.reward_weights`）是标量奖励`r`，A*-PO 假设它是二进制的（在`{0, 1}`中）。

args（[experimental.a2po.A2POConfig](/docs/trl/v1.19.0/en/a2po_trainer#trl.experimental.a2po.A2POConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)，*可选*）：训练数据集。必须包含 `"prompt"` 列。

eval_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)，*可选*）：评估数据集。

processing_class ([PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.24.1/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase), *可选*) ：用于处理数据的处理类。如果是`None`，则从带有[from_pretrained](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)的模型名称加载。

回调（`list[~transformers.TrainerCallback]`，*可选*）：用于自定义训练循环的回调列表。

优化器（`tuple[~torch.optim.Optimizer, ~torch.optim.lr_scheduler.LambdaLR]`，*可选*，默认为`(None, None)`）：包含优化器和学习率调度器的元组。

A*-PO（最优优势回归）方法的训练器，在[Accelerating RL for LLM Reasoning with
Optimal Advantage Regression](https://huggingface.co/papers/2505.20686)中引入。

A*-PO 分两个阶段运行：1. **离线值估计。** 在训练之前，从参考中采样`num_value_samples`完成值
   每个训练提示的策略并得分`reward_funcs`。最优值估计为`V*(x) =
   beta1 * log(mean_i exp(r(x, y_i) / beta1))` 并根据提示进行缓存。
2. **在策略回归。** 在训练期间，根据当前策略的每个提示生成一个完成。
   损失是隐性奖励`beta2 * log(pi(y|x) / pi_ref(y|x))`与最优奖励之间的平方误差
   优势估计`r(x, y) - V*(x)`。

#### 训练[[trl.experimental.a2po.A2POTrainer.train]]

```python
train(*args, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.19.0/trl/experimental/a2po/a2po_trainer.py#L371)

#### save_model[[trl.experimental.a2po.A2POTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.19.0/transformers/trainer.py#L4085)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.a2po.A2POTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.19.0/transformers/trainer.py#L4345)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## A2POConfig[[trl.experimental.a2po.A2POConfig]]

#### trl.experimental.a2po.A2POConfig[[trl.experimental.a2po.A2POConfig]]

```python
trl.experimental.a2po.A2POConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 5e-05, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict | None = None, trust_remote_code: bool = False, max_prompt_length: int | None = 512, max_completion_length: int | None = 256, temperature: float = 1.0, top_p: float = 1.0, top_k: int | None = None, num_value_samples: int = 8, beta1: float = 0.5, filter_all_incorrect: bool = True, beta2: float = 0.001, reward_weights: list[float] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.19.0/trl/experimental/a2po/a2po_config.py#L21)

**控制模型和参考模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：[from_pretrained](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，当[experimental.a2po.A2POTrainer](/docs/trl/v1.19.0/en/a2po_trainer#trl.experimental.a2po.A2POTrainer)的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.24.1/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)。

**控制数据预处理的参数：**remove_unused_columns (`bool`, *可选*, 默认为`False`) : 是否只保留数据集中的`"prompt"`列。如果您使用的自定义奖励函数需要`"prompts"`和`"completions"`以外的任何列，则应将其保留为`False`。

**控制生成的参数：**

max_prompt_length（`int`或`None`，*可选*，默认为`512`）：提示的最大长度。如果提示长度超过此长度，则会向左截断。

max_completion_length（`int`或`None`，*可选*，默认为`256`）：生成的补全的最大长度。

温度（`float`，*可选*，默认为`1.0`）：采样温度，用于阶段1和阶段2生成。

top_p（`float`，*可选*，默认为`1.0`）：控制要考虑的顶部令牌的累积概率的浮点。必须在 (0, 1] 中。设置为 `1.0` 以考虑所有标记。

top_k（`int`或`None`，*可选*）：要保留的最高概率词汇标记的数量。如果`None`，则禁用top-k过滤。

**控制阶段 1 的参数（离线最优值估计）：**num_value_samples（`int`，*可选*，默认为`8`）：根据提示从参考策略中抽取的样本数以估计`V*`。

beta1（`float`，*可选*，默认为`0.5`）：用于在第 1 阶段估计 `V*` 的 KL 温度。

filter_all_in Correct (`bool`，*可选*，默认为`True`)：是否删除所有参考样本都不正确的提示。

**控制第 2 阶段（策略回归）的参数：**

beta2（`float`，*可选*，默认为`1e-3`）：第 2 阶段回归目标中使用的 KL 温度。

reward_weights (`list[float]`, *可选*) ：每个奖励函数的权重。必须与奖励函数的数量相匹配。如果`None`，则所有奖励的权重与权重`1.0`相等。

[experimental.a2po.A2POTrainer](/docs/trl/v1.19.0/en/a2po_trainer#trl.experimental.a2po.A2POTrainer) 的配置类。

该类仅包含特定于 A2PO 训练的参数。有关训练参数的完整列表，
请参阅[TrainingArguments](https://huggingface.co/docs/transformers/v5.24.1/en/main_classes/trainer#transformers.TrainingArguments)文档。请注意，此类中的默认值可能
与[TrainingArguments](https://huggingface.co/docs/transformers/v5.24.1/en/main_classes/trainer#transformers.TrainingArguments)中的不同。

### GRPO 培训师
https://huggingface.co/docs/trl/v1.19.0/grpo_trainer.md