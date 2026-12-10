<!-- huggingface-docs: machine-translated zh-CN from English source -->

# ORPO 训练师

[⟦T96⟧](https://huggingface.co/models?other=orpo,trl)

## 概述

比值比偏好优化 (ORPO) 在 [ORPO: Monolithic Preference Optimization without Reference Model](https://huggingface.co/papers/2403.07691) 中由 [Jiwoo Hong](https://huggingface.co/JW17)、[Noah Lee](https://huggingface.co/nlee-208) 和 [James Thorne](https://huggingface.co/j6mes) 引入。

论文摘要如下：

> 虽然最近的语言模型偏好对齐算法已经证明了有希望的结果，但监督微调 (SFT) 仍然是实现成功收敛的必要条件。在本文中，我们研究了 SFT 在偏好对齐背景下的关键作用，强调对不受欢迎的生成方式进行较小的惩罚对于偏好对齐的 SFT 来说就足够了。在此基础上，我们引入了一种简单且创新的无参考模型的整体比值比偏好优化算法 ORPO，消除了额外的偏好调整阶段的必要性。我们从经验和理论上证明，优势比是在 SFT 期间对比从 125M 到 7B 的不同大小的受欢迎和不受欢迎风格的明智选择。具体来说，仅在 UltraFeedback 上使用 ORPO 微调 Phi-2 (2.7B)、Llama-2 (7B) 和 Mistral (7B) 就超越了具有超过 7B 和 13B 参数的最先进语言模型的性能读者：在 AlpacaEval_{2.0} 上实现高达 12.20%（图 1），在 IFEval（指令级松散，表 6）上实现高达 66.19%，在 MT-Bench 上实现 7.32（图 12）。我们发布了 Mistral-ORPO-alpha (7B) 和 Mistral-ORPO-beta (7B) 的代码和模型检查点。

它研究了 SFT 在偏好调整背景下的关键作用。使用偏好数据，该方法假设对不受欢迎的一代的轻微惩罚以及通过附加到 NLL 损失的简单对数优势比项对所选响应的强适应信号足以实现偏好对齐的 SFT。

因此，ORPO 是一种无参考模型的偏好优化算法，无需额外的偏好对齐阶段，从而节省了计算和内存。

官方代码可以在[xfactlab/orpo](https://github.com/xfactlab/orpo)找到。

这种后训练方法是由[Kashif Rasul](https://huggingface.co/kashif)、[Lewis Tunstall](https://huggingface.co/lewtun)和[Alvaro Bartolome](https://huggingface.co/alvarobartt)贡献的。

## 快速开始

此示例演示如何使用 ORPO 方法训练模型。我们使用[Qwen 0.5B model](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)作为基础模型。我们使用来自[UltraFeedback dataset](https://huggingface.co/datasets/openbmb/UltraFeedback)的偏好数据。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized/embed/viewer/default/train?row=0)

以下是训练模型的脚本：

```python
# train_orpo.py
from datasets import load_dataset
from trl.experimental.orpo import ORPOConfig, ORPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
train_dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

training_args = ORPOConfig(output_dir="Qwen2-0.5B-ORPO")
trainer = ORPOTrainer(model=model, args=training_args, processing_class=tokenizer, train_dataset=train_dataset)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_orpo.py
```训练分布在 8 个 GPU 上，大约需要 30 分钟。您可以通过查看奖励图来验证训练进度。奖励幅度的增加趋势表明模型正在改进并随着时间的推移产生更好的响应。

![orpo qwen2 reward margin](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/orpo-qwen2-reward-margin.png)

要查看 [trained model](https://huggingface.co/trl-lib/Qwen2-0.5B-ORPO) 的性能，您可以使用 [Transformers Chat CLI](https://huggingface.co/docs/transformers/quicktour#chat-with-text-generation-models)。

```
$ transformers chat trl-lib/Qwen2-0.5B-ORPO
&lt;quentin_gallouedec&gt;:
What is the best programming language?
```

**<trl-lib/Qwen2-0.5B-ORPO>：**
确定最好的编程语言具有挑战性，因为没有一种语言是完美的，任务的复杂性和项目的类型是重要因素。一些流行的语言包括 Java、Python、JavaScript 和
C++。如果您对特定项目有特定需求或要求，那么选择最适合这些需求的语言非常重要。

为项目选择编程语言时需要考虑以下一些其他因素：**• 语言熟练程度：** 好的编程语言更容易理解和使用，并且允许开发人员更有效地协作进行项目。 **• 易于使用：** 有一些工具和库可以使编程变得更容易，因此开发人员应该选择一种可以帮助他们更轻松入门的语言。 **• 代码可读性：** 清晰简洁的代码库应该易于阅读和理解，尤其是在处理大型项目时。 **• 工具和框架支持：** 有许多可用于Python、Java 和JavaScript 的库，以及IDE 和静态代码分析工具等工具。 **• 辅助功能：** 某些语言和工具具有使残疾开发人员更容易使用的功能，例如对屏幕阅读器的支持。 **• 版本控制：** 随着项目的增长和复杂性的增加，版本控制工具有助于跟踪更改。

## 预期的数据集类型

ORPO 需要[preference dataset](dataset_formats#preference)。 [experimental.orpo.ORPOTrainer](/docs/trl/v1.20.0/en/orpo_trainer#trl.experimental.orpo.ORPOTrainer)同时支持[conversational](dataset_formats#conversational)和[standard](dataset_formats#standard)数据集格式。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。虽然[experimental.orpo.ORPOTrainer](/docs/trl/v1.20.0/en/orpo_trainer#trl.experimental.orpo.ORPOTrainer)支持显式和隐式提示，但我们建议使用显式提示。如果提供隐式提示数据集，训练器将自动从 `"chosen"` 和 `"rejected"` 列中提取提示。有关更多信息，请参阅[preference style](dataset_formats#preference)部分。

## 使用技巧

### 对于混合专家模型：启用辅助损失

如果负载在专家之间平均分配，MOE 的效率最高。  
为了确保我们在偏好调整期间以类似的方式训练 MOE，将负载均衡器的辅助损失添加到最终损失中是有益的。

通过在模型配置中设置`output_router_logits=True`（例如[MixtralConfig](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/mixtral#transformers.MixtralConfig)）来启用此选项。  
要缩放辅助损失对总损失的贡献程度，请在模型配置中使用超参数`router_aux_loss_coef=...`（默认值：`0.001`）。

## 记录的指标

在培训和评估时，我们记录以下指标：- `rewards/chosen`：所选响应的策略模型的平均对数概率按 beta 缩放
- `rewards/rejected`：被拒绝响应的策略模型的平均对数概率按 beta 缩放
- `rewards/accuracies`：所选奖励大于相应拒绝奖励的频率的平均值
- `rewards/margins`：所选奖励与相应拒绝奖励之间的平均差
- `log_odds_chosen`：所选响应与拒绝响应的平均对数优势比
- `log_odds_ratio`：`log(sigmoid(log_odds_chosen))`的平均值
- `nll_loss`：所选响应损失的 SFT 部分的平均负对数似然损失

## ORPOTrainer[[trl.experimental.orpo.ORPOTrainer]]

#### trl.experimental.orpo.ORPOTrainer[[trl.experimental.orpo.ORPOTrainer]]

```python
trl.experimental.orpo.ORPOTrainer(model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str, NoneType] = None, args: trl.experimental.orpo.orpo_config.ORPOConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | dict[str, datasets.arrow_dataset.Dataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.image_processing_utils.BaseImageProcessor | transformers.feature_extraction_utils.FeatureExtractionMixin | transformers.processing_utils.ProcessorMixin | None = None, model_init: collections.abc.Callable[[], transformers.modeling_utils.PreTrainedModel] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None), preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, peft_config: PeftConfig | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalLoopOutput], dict] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/orpo/orpo_trainer.py#L94)

**参数：**

model ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)) ：要训练的模型，最好是[AutoModelForSequenceClassification](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForSequenceClassification)。

args ([experimental.orpo.ORPOConfig](/docs/trl/v1.20.0/en/orpo_trainer#trl.experimental.orpo.ORPOConfig)) ：用于训练的 ORPO 配置参数。

data_collat​​or (`DataCollator`, *可选*) ：用于训练的数据整理器。如果未指定 None，则将使用默认数据整理器 (`experimental.utils.DPODataCollatorWithPadding`)，在给定配对序列的数据集的情况下，它将序列填充到批次中序列的最大长度。

train_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)) ：用于训练的数据集。eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), *可选*) ：用于评估的数据集。

处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)，[BaseImageProcessor](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/image_processor#transformers.BaseImageProcessor)，[FeatureExtractionMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/feature_extractor#transformers.FeatureExtractionMixin)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。如果提供，将用于自动处理模型的输入，并将与模型一起保存，以便更轻松地重新运行中断的训练或重用微调后的模型。

model_init (`Callable[[], transformers.PreTrainedModel]`, *可选*) ：用于训练的模型初始值设定项。如果未指定 None，则将使用默认模型初始值设定项。

回调（`list[transformers.TrainerCallback]`，*可选*）：用于训练的回调。

优化器（`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`，*可选*，默认为`(None, None)`）：用于训练的优化器和调度器。

preprocess_logits_for_metrics (`Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`, *可选*) ：在计算指标之前用于预处理 logits 的函数。

peft_config（[PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig)，*可选*）：用于训练的 PEFT 配置。如果您传递 PEFT 配置，该模型将包装在 PEFT 模型中。

compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：用于计算指标的函数。必须采用 `EvalPrediction` 并返回度量值的字典字符串。

初始化 ORPOTrainer。#### 训练[[trl.experimental.orpo.ORPOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

Trial（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.experimental.orpo.ORPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.orpo.ORPOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## ORPOConfig[[trl.experimental.orpo.ORPOConfig]]

#### trl.experimental.orpo.ORPOConfig[[trl.experimental.orpo.ORPOConfig]]

```python
trl.experimental.orpo.ORPOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, max_length: int | None = 1024, max_completion_length: int | None = None, beta: float = 0.1, disable_dropout: bool = True, padding_value: int | None = None, generate_during_eval: bool = False, is_encoder_decoder: bool | None = None, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, dataset_num_proc: int | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/orpo/orpo_config.py#L22)

**参数：**max_length（`int`或`None`，*可选*，默认为`1024`）：批次中序列的最大长度（提示+完成）。如果您想使用默认数据整理器，则需要此参数。

max_completion_length (`int`, *可选*) : 完成的最大长度。如果您想使用默认数据整理器并且您的模型是编码器-解码器，则需要此参数。

beta（`float`，*可选*，默认为`0.1`）：控制ORPO损失中相对比例损失权重的参数。在[paper](https://huggingface.co/papers/2403.07691)中，用λ表示。在[code](https://github.com/xfactlab/orpo)中，用`alpha`表示。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型中的dropout。

padding_value (`int`, *可选*) ：要使用的填充值。如果`None`，则使用分词器的填充值。

generate_during_eval（`bool`，*可选*，默认为`False`）：如果`True`，则在评估期间生成模型的完成情况并将其记录到 W&B 或 Comet。

is_encoder_decoder (`bool`, *可选*) ：当使用`model_init`参数（可调用）而不是`model`参数实例化模型时，需要指定可调用返回的模型是否是编码器-解码器模型。model_init_kwargs (`dict[str, Any]`, *可选*) ：从字符串实例化模型时传递给`AutoModelForCausalLM.from_pretrained`的关键字参数。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)。

dataset_num_proc (`int`, *可选*) ：用于处理数据集的进程数。

[experimental.orpo.ORPOTrainer](/docs/trl/v1.20.0/en/orpo_trainer#trl.experimental.orpo.ORPOTrainer) 的配置类。

此类仅包含特定于 ORPO 训练的参数。有关训练参数的完整列表，
请参阅[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)文档。请注意，此类中的默认值可能
与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)中的不同。

使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以把这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在
命令行。

> [!注意]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。

### SDFT
https://huggingface.co/docs/trl/v1.20.0/sdft_trainer.md