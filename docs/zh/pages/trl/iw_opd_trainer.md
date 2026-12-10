<!-- huggingface-docs: machine-translated zh-CN from English source -->

# IW-OPD

在论文[On the Position Bias of On-Policy Distillation](https://huggingface.co/papers/2606.22600)中，作者介绍了重要性加权按策略蒸馏（IW-OPD）。 IW-OPD 通过根据累积的师生前缀差异重新加权采样令牌更新来解决策略蒸馏中的位置偏差。早期的令牌保持较大的权重，而高漂移后的后期令牌则被降低权重。

要使用IW-OPD，可以使用`trl.experimental.iw_opd`中的[experimental.iw_opd.IWOPDTrainer](/docs/trl/v1.20.0/en/iw_opd_trainer#trl.experimental.iw_opd.IWOPDTrainer)类。

> [!注意]
> IW-OPD 目前是 `trl.experimental` 命名空间的一部分。当功能迭代时，API 可能会发生更改，恕不另行通知。

## 用法

```python
from trl.experimental.iw_opd import IWOPDConfig, IWOPDTrainer

training_args = IWOPDConfig(
    distillation_objective="iw_opd",
    iw_opd_gamma=0.5,
)
trainer = IWOPDTrainer(
    model="Qwen/Qwen3-0.6B",
    teacher_model="...",
    train_dataset=...,
    args=training_args,
)
trainer.train()
```

IW-OPD 是一个政策目标：`distillation_objective="iw_opd"` 需要 `lmbda=1.0`（默认）。 `iw_opd_gamma`是论文算法1的重要性权重放大。

## IWOPDTrainer[[trl.experimental.iw_opd.IWOPDTrainer]]

#### trl.experimental.iw_opd.IWOPDTrainer[[trl.experimental.iw_opd.IWOPDTrainer]]

```python
trl.experimental.iw_opd.IWOPDTrainer(model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str, NoneType] = None, teacher_model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str] = None, args: trl.experimental.iw_opd.iw_opd_config.IWOPDConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | dict[str, datasets.arrow_dataset.Dataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.image_processing_utils.BaseImageProcessor | transformers.feature_extraction_utils.FeatureExtractionMixin | transformers.processing_utils.ProcessorMixin | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None), preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/iw_opd/iw_opd_trainer.py#L356)

重要性加权按策略蒸馏 (IW-OPD) 培训师。

IW-OPD ([On the Position Bias of On-Policy Distillation](https://huggingface.co/papers/2606.22600)) 重新加权
通过积累的师生前缀差异来采样令牌蒸馏信号，降低后面令牌的权重
其监督已经脱离了分布。使用 *distillation_objective="iw_opd"* 选择它。> [!提示]
> 该训练器是重构前 `DistillationTrainer` 的冻结快照，作为 IW-OPD 的家（a
> 教师指导的策略梯度方法不适合稳定的、完整的词汇`DistillationTrainer`)。
> 它没有得到积极维护，也不会跟踪该培训师的后续改进。

支持：
- 广义 JSD 损失（正向 KL、反向 KL 或通过 *beta* 插值的 JSD）
- 采样令牌 IW-OPD 目标 (*distillation_objective="iw_opd"*)
- 通过 *lmbda* 进行在策略/离策略混合（跨梯度累积进行缓冲）
- 本地教师模型或通过 vLLM 服务器的外部教师
- 通过 vLLM 或 model.generate() 生成学生政策

#### 训练[[trl.experimental.iw_opd.IWOPDTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

Trial（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.experimental.iw_opd.IWOPDTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.iw_opd.IWOPDrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为 `args.hub_private_repo`。如果存储库已存在，则无效。kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## IWOPDConfig[[trl.experimental.iw_opd.IWOPDConfig]]

#### trl.experimental.iw_opd.IWOPDConfig[[trl.experimental.iw_opd.IWOPDConfig]]

```python
trl.experimental.iw_opd.IWOPDConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, max_length: int | None = 1024, temperature: float = 1.0, lmbda: float = 1.0, beta: float = 1.0, distillation_objective: str = 'iw_opd', iw_opd_gamma: float = 0.5, iw_opd_epsilon: float = 1e-08, reverse_kl_top_1_mode: str = 'sampled', max_completion_length: int = 512, max_prompt_length: int | None = None, disable_dropout: bool = True, teacher_model_name_or_path: str | None = None, teacher_model_revision: str | None = None, teacher_model_init_kwargs: dict[str, typing.Any] | str | None = None, use_teacher_server: bool = False, teacher_model_server_url: str | None = None, loss_top_k: int = 1, loss_add_tail: bool = True, num_generations: int = 1, generation_batch_size: int | None = None, top_p: float = 0.95, top_k: int = 0, use_vllm: bool = False, vllm_mode: str = 'colocate', vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8001, vllm_server_timeout: float = 240.0, vllm_group_port: int = 51216, vllm_gpu_memory_utilization: float = 0.3, vllm_tensor_parallel_size: int = 1, vllm_max_model_length: int | None = None, vllm_model_impl: str = 'vllm', vllm_structured_outputs_regex: str | None = None, vllm_sync_frequency: int = 1, vllm_enable_sleep_mode: bool = False, log_completions: bool = False, log_completions_steps: int = 100, num_completions_to_print: int | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/iw_opd/iw_opd_config.py#L23)

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：`AutoModelForCausalLM.from_pretrained`的关键字参数，当训练器的`model`参数以字符串形式提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)，供学生和老师使用。

max_length（`int`或`None`，*可选*，默认为`1024`）：标记化和截断的最大总序列长度（提示+完成）。

**控制蒸馏的参数：**温度（`float`，*可选*，默认为`1.0`）：生成过程中采样和计算蒸馏损失的温度。值越高，概率分布越柔和。

lmbda (`float`，*可选*，默认为`1.0`)：每个梯度累积切片使用on-policy（学生生成）数据的概率。值 `0.0` 表示完全脱离策略（仅数据集完成），`1.0` 表示完全符合策略。

beta（`float`，*可选*，默认为 `1.0`）：广义 Jensen-Shannon 散度损失的插值系数。当`0.0`时，损失就是前向KL散度。当`1.0`时，损失是反向KL散度。当`0.5`时，为标准JSD。

蒸馏目标（`str`，*可选*，默认为`"iw_opd"`）：要优化的目标。 `"iw_opd"` 使用采样令牌重要性加权的策略蒸馏目标。 `"jsd"` 保持广义 JSD/KL 目标。

iw_opd_gamma（`float`，*可选*，默认为`0.5`）：`distillation_objective="iw_opd"`的重要性权重放大。

iw_opd_epsilon (`float`，*可选*，默认为`1e-8`)：标准化 IW-OPD 前缀权重时使用的稳定器。verse_kl_top_1_mode (`str`，*可选*，默认为`"sampled"`)：当`beta > 0`和`loss_top_k == 1`时，reverse-KL top-1 token的选择规则。 `"sampled"` 使用批次中的实际完成令牌。 `"argmax"` 使用学生概率最高的令牌。此设置不会影响前向 KL 支持，该支持始终使用教师的 top-1 令牌。当`beta == 0`或`loss_top_k != 1`时被忽略。

max_completion_length (`int`，*可选*，默认为`512`)：在策略生成期间每次完成生成的最大令牌数。

max_prompt_length（`int`或`None`，*可选*）：提示的最大标记数。如果`None`，则自动计算为`max_length - max_completion_length`。根据分词器的 `truncation_side` 设置截断提示。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否在训练期间禁用学生模型中的dropout。

**控制教师模型的参数：**

Teacher_model_name_or_path（`str`或`None`，*可选*）：教师模型的模型名称或路径。当教师在本地加载时使用。

Teacher_model_revision（`str`或`None`，*可选*）：教师模型的模型修订版（例如，分支名称、标签或提交哈希）。Teacher_model_init_kwargs（`dict[str, Any]`或`None`，*可选*）：从字符串实例化教师模型时传递给`AutoModelForCausalLM.from_pretrained`的关键字参数。

use_teacher_server（`bool`，*可选*，默认为`False`）：是否使用外部 vLLM 教师服务器而不是本地教师模型。

Teacher_model_server_url（`str`或`None`，*可选*）：托管教师模型的vLLM服务器的基本URL（例如，`"http://localhost:8000"`）。设置后，当 `use_teacher_server=True` 时，将从服务器获取教师日志概率，而不是运行本地前向传递。loss_top_k (`int`，*可选*，默认为`1`)：计算 JSD/KL 损失时使用的顶级代币数量。学生和教师分布都仅限于这些 K 个标记，并在计算散度之前重新归一化。如果为 0，则使用完整词汇表。对于本地教师来说，一般的支持规则是前向KL的教师top-k，反向KL的学生top-k，混合JSD的联合。当`beta > 0`和`loss_top_k == 1`时，前向支持仍然使用老师的top-1代币，而反向top-1代币由`reverse_kl_top_1_mode`控制。当`use_teacher_server=True`时，纯前向路径（`beta=0`）要求其为正，并使用教师的前k个对数概率作为前向项。当`beta > 0`时，服务器支持的蒸馏需要`loss_top_k == 1`并且仅支持`"sampled"`反向top-1令牌。

loss_add_tail (`bool`，*可选*，默认为`True`)：计算损失时是否附加表示所选 top-k 支持之外的剩余概率质量的尾部桶。

**控制在策略生成的参数：**

num_ Generations (`int`，*可选*，默认为`1`)：在策略生成期间每个提示生成的完成数。Generation_batch_size（`int`或`None`，*可选*）：每个优化器步骤每个工作人员的唯一提示数。如果`None`，则根据`(per_device_train_batch_size * gradient_accumulation_steps) // num_generations`计算。

top_p（`float`，*可选*，默认为`0.95`）：用于策略生成的Top-p（核心）采样参数。

top_k (`int`，*可选*，默认为`0`)：用于策略生成的 Top-k 采样参数。 `0` 禁用 top-k 过滤。

**控制学生生成 vLLM 的参数：**

use_vllm (`bool`，*可选*，默认为 `False`) ：是否使用 vLLM 从学生模型生成 on-policy 补全。

vllm_mode（`str`，*可选*，默认为`"colocate"`）：学生 vLLM 集成模式。 `"server"` 或`"colocate"`。

vllm_server_base_url（`str` 或 `None`，*可选*）：学生 vLLM 服务器的基本 URL。如果提供，则忽略 `vllm_server_host` 和 `vllm_server_port`。

vllm_server_host（`str`，*可选*，默认为`"0.0.0.0"`）：学生 vLLM 服务器的主机。

vllm_server_port（`int`，*可选*，默认为`8001`）：学生 vLLM 服务器的端口。

vllm_server_timeout（`float`，*可选*，默认为`240.0`）：连接到学生 vLLM 服务器的超时。vllm_group_port（`int`，*可选*，默认为`51216`）：vLLM 权重更新组（NCCL 通信器）的端口。

vllm_gpu_memory_utilization（`float`，*可选*，默认为`0.3`）：并置学生 vLLM 引擎的 GPU 内存利用率。

vllm_tensor_parallel_size（`int`，*可选*，默认为`1`）：同地学生 vLLM 引擎的张量并行大小。

vllm_max_model_length（`int` 或 `None`，*可选*）：并置 vLLM 引擎的最大模型序列长度。

vllm_model_impl（`str`，*可选*，默认为`"vllm"`）：vLLM 的模型实现后端。使用`"vllm"`或`"transformers"`。

vllm_structed_outputs_regex（`str`或`None`，*可选*）：vLLM结构化输出的正则表达式模式。

vllm_sync_Frequency（`int`，*可选*，默认为`1`）：将学生模型权重同步到 vLLM 引擎的频率（在训练步骤中）。

vllm_enable_sleep_mode（`bool`，*可选*，默认为`False`）：启用 vLLM 睡眠模式以在优化器步骤期间减轻学生的体重。

**控制日志记录的参数：**log_completions (`bool`，*可选*，默认为`False`)：是否每`log_completions_steps`步骤记录（提示，完成）对的样本。如果安装了`rich`，则会打印样本。如果启用了`wandb`和/或`trackio`日志记录，则会将其记录到`wandb`和/或`trackio`。

log_completions_steps（`int`，*可选*，默认为`100`）：记录完成之间的步骤数。仅当 `log_completions` 为 `True` 时使用。

num_completions_to_print（`int`或`None`，*可选*）：要打印的完成数。如果`None`，则记录所有完成情况。

[experimental.iw_opd.IWOPDTrainer](/docs/trl/v1.20.0/en/iw_opd_trainer#trl.experimental.iw_opd.IWOPDTrainer) 的配置类。

使用特定于知识蒸馏的参数扩展[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)。这个配置是
独立于[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)——所有必需的字段都在这里声明。

使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以把这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在
命令行。

### 合并模型回调
https://huggingface.co/docs/trl/v1.20.0/merge_model_callback.md