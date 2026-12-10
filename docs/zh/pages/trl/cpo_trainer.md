<!-- huggingface-docs: machine-translated zh-CN from English source -->

#首席采购官培训师

[⟦T235⟧](https://huggingface.co/models?other=cpo,trl)

## 概述

对比偏好优化 (CPO)，如 [Haoran Xu](https://huggingface.co/haoranxu)、[Amr Sharaf](https://huggingface.co/amrsharaf)、[Yunmo Chen](https://huggingface.co/yunmochen)、Weiting Tan、Lingfeng Shen、Benjamin Van Durme、[Kenton Murray](https://huggingface.co/Kenton) 和 [Young Jin Kim](https://huggingface.co/ykim362) 在论文 [Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation](https://huggingface.co/papers/2401.08417) 中介绍的。在较高层面上，CPO 训练模型以避免在机器翻译 (MT) 任务中生成足够但不完美的翻译。然而，CPO 是 DPO 损失的一般近似值，可以应用于其他领域，例如聊天。

CPO 旨在减轻 SFT 的两个基本缺点。首先，SFT 最小化预测输出和黄金标准参考之间差异的方法本质上限制了训练数据质量水平的模型性能。其次，SFT 缺乏防止模型拒绝翻译错误的机制。 CPO 目标源自 DPO 目标。

## 快速开始

此示例演示如何使用 CPO 方法训练模型。我们使用[Qwen 0.5B model](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)作为基础模型。我们使用来自[UltraFeedback dataset](https://huggingface.co/datasets/openbmb/UltraFeedback)的偏好数据。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized/embed/viewer/default/train?row=0)

以下是训练模型的脚本：

```python
# train_cpo.py
from datasets import load_dataset
from trl.experimental.cpo import CPOConfig, CPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
train_dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

training_args = CPOConfig(output_dir="Qwen2-0.5B-CPO")
trainer = CPOTrainer(model=model, args=training_args, processing_class=tokenizer, train_dataset=train_dataset)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_cpo.py
```

## 预期的数据集类型CPO 需要[preference dataset](dataset_formats#preference)。 [experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer)支持[conversational](dataset_formats#conversational)和[standard](dataset_formats#standard)数据集格式。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。

## 记录的指标

在培训和评估时，我们记录以下指标：

* `rewards/chosen`：所选响应的策略模型的平均对数概率按 beta 缩放
* `rewards/rejected`：被拒绝响应的策略模型的平均对数概率按 beta 缩放
* `rewards/accuracies`：所选奖励大于相应拒绝奖励的频率的平均值
* `rewards/margins`：选择的奖励与相应拒绝的奖励之间的平均差
* `nll_loss`：所选响应的策略模型的平均负对数似然损失

## CPO 变体

### 简单偏好优化 (SimPO)

[Yu Meng](https://huggingface.co/yumeng5)、[Mengzhou Xia](https://huggingface.co/mengzhouxia)和[Danqi Chen](https://huggingface.co/cdq10131)提出的[Simple Preference Optimization](https://huggingface.co/papers/2405.14734) (SimPO) 提出了一种比 DPO 更简单、更有效的偏好优化算法，无需使用参考模型。 SimPO 的关键设计是 (1) 使用长度归一化对数似然作为隐式奖励，以及 (2) 在 Bradley-Terry 排名目标中纳入目标奖励裕度。官方代码可以在[princeton-nlp/SimPO](https://github.com/princeton-nlp/SimPO)找到。论文摘要如下：

> 直接偏好优化 (DPO) 是一种广泛使用的离线偏好优化算法，可根据人类反馈 (RLHF) 重新参数化强化学习中的奖励函数，以增强简单性和训练稳定性。在这项工作中，我们提出了 SimPO，这是一种更简单但更有效的方法。 SimPO 的有效性归功于一个关键设计：使用序列的平均对数概率作为隐式奖励。这种奖励公式可以更好地与模型生成保持一致，并且无需参考模型，从而提高计算和内存效率。此外，我们在 Bradley-Terry 目标中引入了目标奖励裕度，以鼓励获胜和失败响应之间存在更大的裕度，从而进一步提高算法的性能。我们将 SimPO 与 DPO 及其在各种最先进的训练设置中的最新变体进行比较，包括基础模型和指令调整模型，例如 Mistral 和 Llama3。我们评估了广泛的指令跟踪基准测试，包括 AlpacaEval 2、MT-Bench 和最近具有挑战性的 Arena-Hard 基准测试。我们的结果表明 SimPO 始终如一d 显着优于现有方法，而无需大幅增加响应长度。具体来说，SimPO 在 AlpacaEval 2 上的表现比 DPO 高出 6.4 分，在 Arena-Hard 上高出 7.5 分。我们基于 Llama3-8B-Instruct 构建的性能最佳模型，在 AlpacaEval 2 上实现了 44.7 的长度控制胜率，超越了排行榜上的 Claude 3 Opus，在 Arena-Hard 上实现了 33.8 的胜率，使其成为最强的 8B 开源模型。

SimPO 损失集成在[experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer) 中，因为它是一种替代损失，增加了奖励裕度，允许长度标准化，并且不使用 BC 正则化。要使用此损失，只需打开[experimental.cpo.CPOConfig](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOConfig)中的`loss_type="simpo"`和`cpo_alpha=0.0`并将`simpo_gamma`设置为推荐值即可。

### CPO-SimPO

我们还提供 CPO 和 SimPO 的组合使用，从而实现更稳定的训练并提高性能。了解更多详情请访问[CPO-SimPO GitHub](https://github.com/fe1ixxu/CPO_SIMPO)。要使用此方法，只需在 [experimental.cpo.CPOConfig](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOConfig) 中设置 `loss_type="simpo"` 和非零 `cpo_alpha` 即可启用 SimPO。

### 阿尔法POAman Gupta、Shao Tang、Qingquan Song、Sirou Zhu、[Jiwoo Hong](https://huggingface.co/JW17)、Ankan Saha、Viral Gupta、Noah Lee、Eunki Kim、Jason Zhu、Natesh Pillai 和 S. Sathiya Keerthi 的[AlphaPO -- Reward shape matters for LLM alignment](https://huggingface.co/papers/2501.03884) (AlphaPO) 方法也在[experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer) 中实现。 AlphaPO 是一种替代方法，它在 SimPO 损失的情况下对奖励函数形状进行变换。论文摘要如下：

> 人类反馈强化学习 (RLHF) 及其变体在有效协调大型语言模型 (LLM) 以遵循指令并反映人类价值观方面取得了巨大进步。最近，出现了直接对齐算法 (DAA)，其中通过将奖励直接表征为所学习策略的函数来跳过 RLHF 的奖励建模阶段。 DAA 的一些流行示例包括直接偏好优化 (DPO) 和简单偏好优化 (SimPO)。这些方法经常遭受似然位移的影响，这种现象导致首选响应的概率经常被不期望地降低。在本文中，我们认为，对于 DAA 来说，奖励（功能）形状很重要。我们介绍 AlphaPO，一种利用 α-para 的新 DAA 方法仪表以帮助改变奖励函数的形状，使其超出标准对数奖励。 AlphaPO 有助于维持对可能性位移和过度优化的细粒度控制。与性能最好的 DAA 之一 SimPO 相比，AlphaPO 使 Mistral-7B 和 Llama3-8B 的指令版本的对准性能相对提高约 7% 至 10%，同时在相同模型上比 DPO 实现 15% 至 50% 的相对提高。所提供的分析和结果强调了奖励形状的重要性，以及如何系统地改变它以影响训练动态并提高对齐性能。

要按照论文中所述使用此损失，我们可以设置`loss_type="alphapo"`，它会自动将`loss_type="simpo"`和`cpo_alpha=0.0`以及`alpha`和`simpo_gamma`设置为[experimental.cpo.CPOConfig](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOConfig)中的推荐值。或者，您可以手动将`loss_type="simpo"`、`cpo_alpha=0.0`以及`alpha`和`simpo_gamma`设置为推荐值。此方法的其他变体也是可能的，例如将`loss_type="ipo"`和`alpha`设置为任何非零值。

## 损失函数CPO 算法支持多种损失函数。损失函数可以使用[experimental.cpo.CPOConfig](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOConfig)中的`loss_type`参数进行设置。支持以下损失函数：

| `loss_type=` |描述 |
| --- | --- |
| `"sigmoid"`（默认）|给定偏好数据，我们可以根据 Bradley-Terry 模型拟合二元分类器，事实上，[DPO](https://huggingface.co/papers/2305.18290) 作者提出了通过 `logsigmoid` 归一化似然的 sigmoid 损失来拟合逻辑回归。 |
| `"hinge"` | [RSO](https://huggingface.co/papers/2309.06657) 作者建议在 [SLiC](https://huggingface.co/papers/2305.10425) 论文中的归一化似然上使用铰链损失。在这种情况下，`beta`是边距的倒数。 |
| `"ipo"` | [IPO](https://huggingface.co/papers/2310.12036) 作者提供了对 DPO 算法更深入的理论理解，并识别了过度拟合的问题并提出了替代损失。在这种情况下，`beta`是所选完成对与拒绝完成对的对数似然比之间差距的倒数，因此`beta`越小，该差距就越大。根据论文，损失是对完成的对数似然进行平均的（与仅求和的 DPO 不同）。 || `"simpo"` | [SimPO](https://huggingface.co/papers/2405.14734)方法也在[experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer)中实现。 SimPO 是一种替代损失，它增加了奖励裕度，允许长度标准化，并且不使用 BC 正则化。要使用此损失，只需将[experimental.cpo.CPOConfig](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOConfig)和`simpo_gamma`中的`loss_type="simpo"`和`cpo_alpha=0.0`设置为推荐值即可。 |
| `"alphapo"` | [AlphaPO](https://huggingface.co/papers/2501.03884)方法也在[experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer)中实现。这是自动设置`loss_type="simpo"`和`cpo_alpha=0.0`的语法糖。当 `alpha` 参数非零时，AlphaPO 在 SimPO 损失的背景下对奖励函数形状进行变换。 |

### 对于混合专家模型：启用辅助损失

如果负载在专家之间平均分配，MOE 的效率最高。  
为了确保我们在偏好调整期间以类似的方式训练 MOE，将负载均衡器的辅助损失添加到最终损失中是有益的。

通过在模型配置中设置`output_router_logits=True`（例如[MixtralConfig](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/mixtral#transformers.MixtralConfig)）来启用此选项。  
要缩放辅助损失对总损失的贡献程度，请在模型配置中使用超参数`router_aux_loss_coef=...`（默认值：`0.001`）。

## CPOTrainer[[trl.experimental.cpo.CPOTrainer]]

#### trl.experimental.cpo.CPOTrainer[[trl.experimental.cpo.CPOTrainer]]

```python
trl.experimental.cpo.CPOTrainer(model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str, NoneType] = None, args: trl.experimental.cpo.cpo_config.CPOConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | dict[str, datasets.arrow_dataset.Dataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.image_processing_utils.BaseImageProcessor | transformers.feature_extraction_utils.FeatureExtractionMixin | transformers.processing_utils.ProcessorMixin | None = None, model_init: collections.abc.Callable[[], transformers.modeling_utils.PreTrainedModel] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None), preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, peft_config: PeftConfig | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalLoopOutput], dict] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/cpo/cpo_trainer.py#L82)**参数：**

model ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)) ：要训练的模型，最好是[AutoModelForSequenceClassification](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForSequenceClassification)。

args ([experimental.cpo.CPOConfig](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOConfig)) ：用于训练的 CPO 配置参数。

data_collat​​or (`DataCollator`, *可选*) ：用于训练的数据整理器。如果指定 None ，则将使用默认数据整理器 (`experimental.utils.DPODataCollatorWithPadding`)，在给定配对序列的数据集的情况下，它将序列填充到批次中序列的最大长度。

train_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)) ：用于训练的数据集。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), *可选*) ：用于评估的数据集。

处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)，[BaseImageProcessor](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/image_processor#transformers.BaseImageProcessor)，[FeatureExtractionMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/feature_extractor#transformers.FeatureExtractionMixin)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。如果提供，将用于自动处理模型的输入，并将与模型一起保存，以便更轻松地重新运行中断的训练或重用微调后的模型。

model_init (`Callable[[], transformers.PreTrainedModel]`, *可选*) ：用于训练的模型初始值设定项。如果未指定 None，则将使用默认模型初始值设定项。

回调（`list[transformers.TrainerCallback]`，*可选*）：用于训练的回调。

优化器（`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`，*可选*，默认为`(None, None)`）：用于训练的优化器和调度器。preprocess_logits_for_metrics (`Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`, *可选*) ：用于在计算指标之前预处理 logits 的函数。

peft_config（[PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig)，*可选*）：用于训练的 PEFT 配置。如果您传递 PEFT 配置，该模型将包装在 PEFT 模型中。

compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：用于计算指标的函数。必须采用 `EvalPrediction` 并返回度量值的字典字符串。

初始化 CPOTrainer。

#### 训练[[trl.experimental.cpo.CPOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

Trial（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.experimental.cpo.CPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.cpo.CPOTrainer.push_to_hub]]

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

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## CPOConfig[[trl.experimental.cpo.CPOConfig]]

#### trl.experimental.cpo.CPOConfig[[trl.experimental.cpo.CPOConfig]]

```python
trl.experimental.cpo.CPOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, max_length: int | None = 1024, max_completion_length: int | None = None, beta: float = 0.1, label_smoothing: float = 0.0, loss_type: str = 'sigmoid', disable_dropout: bool = True, cpo_alpha: float = 1.0, simpo_gamma: float = 0.5, alpha: float = 0.0, generate_during_eval: bool = False, is_encoder_decoder: bool | None = None, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, dataset_num_proc: int | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/cpo/cpo_config.py#L22)

**参数：**

max_length（`int`或`None`，*可选*，默认为`1024`）：批次中序列的最大长度（提示+完成）。如果您想使用默认数据整理器，则需要此参数。

max_completion_length (`int`, *可选*) : 完成的最大长度。如果您想使用默认数据整理器并且您的模型是编码器-解码器，则需要此参数。

beta（`float`，*可选*，默认为`0.1`）：控制与参考模型的偏差的参数。 β 越高意味着与参考模型的偏差越小。对于IPO损失（`loss_type="ipo"`），β是[paper](https://huggingface.co/papers/2310.12036)中用τ表示的正则化参数。

label_smoothing (`float`，*可选*，默认为`0.0`)：标签平滑因子。如果您想使用默认数据整理器，则需要此参数。loss_type (`str`，*可选*，默认为`"sigmoid"`)：要使用的损失类型。可能的值有： - `"sigmoid"`：来自原始[DPO](https://huggingface.co/papers/2305.18290)论文的 sigmoid 损失。 - `"hinge"`：损失取决于[SLiC](https://huggingface.co/papers/2305.10425)论文中的归一化可能性。 - `"ipo"`：[IPO](https://huggingface.co/papers/2310.12036)论文的IPO损失。 - `"simpo"`：[SimPO](https://huggingface.co/papers/2405.14734) 论文中的 SimPO 损失。 - `"alphapo"`：[AlphaPO](https://huggingface.co/papers/2501.03884) 论文中的 AlphaPO 损失。这会自动设置 `loss_type="simpo"` 和 `cpo_alpha=0.0`。 

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型中的dropout。

cpo_alpha (`float`，*可选*，默认为`1.0`)：CPO 训练中 BC 正则化器的权重。

simpo_gamma（`float`，*可选*，默认为`0.5`）：SimPO 损失的目标奖励保证金，仅在 `loss_type="simpo"` 时使用。

alpha (`float`，*可选*，默认为`0.0`)：控制所有损失类型的奖励函数形状的 Alpha 参数。当 alpha=0（默认）时，使用标准对数概率奖励。当`alpha != 0`时，应用AlphaPO变换：来自[AlphaPO paper](https://huggingface.co/papers/2501.03884)的`r = (1 - p^(-alpha)) / alpha`。该参数适用于所有损失类型。

generate_during_eval（`bool`，*可选*，默认为`False`）：如果`True`，则在评估期间生成模型的完成情况并将其记录到 W&B 或 Comet。is_encoder_decoder (`bool`, *可选*) ：当使用`model_init`参数（可调用）而不是`model`参数来实例化模型时，需要指定可调用返回的模型是否是编码器-解码器模型。

model_init_kwargs (`dict[str, Any]`, *可选*) ：从字符串实例化模型时传递给`AutoModelForCausalLM.from_pretrained`的关键字参数。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)。

dataset_num_proc (`int`, *可选*) ：用于处理数据集的进程数。

[experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer) 的配置类。

此类仅包含特定于 CPO 培训的参数。有关训练参数的完整列表，
请参阅[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)文档。请注意，此类中的默认值可能
与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)中的不同。

使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以把这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在上指定的参数
命令行。> [!注意]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。

### GKD
https://huggingface.co/docs/trl/v1.20.0/gkd_trainer.md

# 广义知识蒸馏训练器

[⟦T236⟧](https://huggingface.co/models?other=gkd,trl)

## 概述

广义知识蒸馏（GKD）由 Rishabh Agarwal、Nino Vieillard、Yongchao Zhou、Piotr Stanczyk、Sabela Ramos、Matthieu Geist 和 Olivier Bachem 在[On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://huggingface.co/papers/2306.13649)中提出。

论文摘要如下：> 知识蒸馏 (KD) 广泛用于压缩教师模型，通过训练较小的学生模型来减少其推理成本和内存占用。然而，当前用于自回归序列模型的 KD 方法存在训练期间看到的输出序列与学生在推理期间生成的输出序列之间分布不匹配的问题。为了解决这个问题，我们引入了广义知识蒸馏（GKD）。 GKD 不是仅仅依赖于一组固定的输出序列，而是通过利用教师对此类序列的反馈来训练学生自行生成的输出序列。与监督 KD 方法不同，GKD 还提供了在学生和教师之间采用替代损失函数的灵活性，这在学生缺乏模仿教师分布的表达能力时非常有用。此外，GKD 促进了蒸馏与 RL 微调 (RLHF) 的无缝集成。我们展示了 GKD 在摘要、翻译和算术推理任务上提炼自回归语言模型以及用于指令调整的任务无关提炼的功效。

GKD 的关键方面是：1. 它通过在其自生成的输出序列上训练学生模型来解决自回归序列模型中的训练推理分布不匹配问题。
2. GKD 允许通过广义詹森-香农散度 (JSD) 灵活地选择学生和教师模型之间的不同散度度量，这在学生缺乏完全模仿教师的能力时非常有用。

这种后训练方法是由[Kashif Rasul](https://huggingface.co/kashif)和[Lewis Tunstall](https://huggingface.co/lewtun)贡献的。

## 使用技巧

[experimental.gkd.GKDTrainer](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDTrainer) 是 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 类的包装，它接受教师模型参数。需要通过[experimental.gkd.GKDConfig](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDConfig)设置三个参数，即：* `lmbda`：控制学生数据比例，即符合政策的学生生成输出的比例。当 `lmbda=0.0` 时，损失减少到有监督的 JSD，其中学生使用教师的 token 级概率进行训练。当`lmbda=1.0`时，损失减少为同策略JSD，其中学生生成输出序列以及教师对这些序列的特定于令牌的反馈。对于 [0, 1] 之间的值，根据每个批次的 `lmbda` 值，两者之间是随机的。
* `seq_kd`：控制是否执行Sequence-Level KD（可以看作是教师生成输出上的监督FT）。当`seq_kd=True`和`lmbda=0.0`时，损失减少到有监督的JSD，其中教师生成输出序列，学生从教师那里接收关于这些序列的特定于标记的反馈。
* `beta`：控制广义 Jensen-Shannon 散度中的插值。  当`beta=0.0`时，损失近似于正向KL散度，而对于`beta=1.0`，损失近似于反向KL散度。对于 [0, 1] 之间的值，它会在两者之间进行插值。作者发现，在政策数据（高`lmbda`）表现更好，并且最佳`beta`根据任务和评估方法而变化。

> [!警告]
> 训练[Gemma models](https://huggingface.co/models?other=gemma2)时确保`attn_implementation="kernels-community/flash-attn2"`。否则，由于该架构采用的[soft capping technique](https://huggingface.co/blog/gemma2#soft-capping-and-attention-implementations)，您将在 logits 中遇到 NaN。

基本API如下：

```python
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl.experimental.gkd import GKDConfig, GKDTrainer

NUM_DUMMY_SAMPLES = 100

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
# The model to optimise
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
# The teacher model to calculate the KL divergence against
teacher_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-1.5B-Instruct")

train_dataset = Dataset.from_dict(
    {
        "messages": [
            [
                {"role": "user", "content": "Hi, how are you?"},
                {"role": "assistant", "content": "I'm great thanks"},
            ]
        ]
        * NUM_DUMMY_SAMPLES
    }
)
eval_dataset = Dataset.from_dict(
    {
        "messages": [
            [
                {"role": "user", "content": "What colour is the sky?"},
                {"role": "assistant", "content": "The sky is blue"},
            ]
        ]
        * NUM_DUMMY_SAMPLES
    }
)

training_args = GKDConfig(output_dir="gkd-model", per_device_train_batch_size=1)
trainer = GKDTrainer(
    model=model,
    teacher_model=teacher_model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
)
trainer.train()
```

### 预期的数据集类型

数据集应格式化为“消息”列表，其中每条消息都是具有以下键的字典列表：

* `role`：`system`、`assistant` 或 `user`
* `content`：消息内容

## GKDTrainer[[trl.experimental.gkd.GKDTrainer]]

#### trl.experimental.gkd.GKDTrainer[[trl.experimental.gkd.GKDTrainer]]

```python
trl.experimental.gkd.GKDTrainer(model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str, NoneType] = None, teacher_model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str] = None, args: trl.experimental.gkd.gkd_config.GKDConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | dict[str, datasets.arrow_dataset.Dataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.image_processing_utils.BaseImageProcessor | transformers.feature_extraction_utils.FeatureExtractionMixin | transformers.processing_utils.ProcessorMixin | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None), preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, peft_config: PeftConfig | None = None, formatting_func: collections.abc.Callable | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/gkd/gkd_trainer.py#L54)

**参数：**

model ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel) 或 `torch.nn.Module` 或 `str`, *可选*) ：要训练的模型，或要从预训练模型实例化的模型的字符串标识符。

Teacher_model（[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)或`torch.nn.Module`或`str`，*可选*）：用于知识蒸馏的教师模型，或从预训练模型实例化的模型的字符串标识符。

args ([experimental.gkd.GKDConfig](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDConfig), *可选*) ：训练参数。data_collat​​or (`DataCollator`，*可选*)：用于对数据集中的样本进行批处理的数据整理器。它默认为使用 `processing_class` 的 `experimental.utils.DataCollatorForChatML`。

train_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), *可选*) ：用于训练的数据集。

eval_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)的`dict`，*可选*）：用于评估的数据集。

处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)，[BaseImageProcessor](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/image_processor#transformers.BaseImageProcessor)，[FeatureExtractionMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/feature_extractor#transformers.FeatureExtractionMixin)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：处理数据的类。

compute_metrics (`Callable`, *可选*) ：计算评估指标的函数。必须接受一个 [EvalPrediction](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.EvalPrediction) 并返回一个浮动字典字符串。

回调（`list` of [TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)，*可选*）：训练期间使用的回调。

优化器（`torch.optim.Optimizer`和`torch.optim.lr_scheduler.LambdaLR`的`tuple`，*可选*，默认为`(None, None)`）：包含用于训练的优化器和学习率调度器的元组。

preprocess_logits_for_metrics (`Callable`, *可选*) ：在计算指标之前预处理 logits 的函数。必须接受 `logits` 和 `labels` 并返回用于指标计算的 logits。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：使用 PEFT 进行训练的 PEFT 配置。如果`None`，则不使用PEFT。如果提供，`model` 将用指定的 PEFT 适配器包裹。formatting_func (`Callable`, *可选*) ：格式化数据集的函数。必须接受一个示例并返回一个示例。

语言模型的广义知识蒸馏 (GKD) 训练器。

有关 GKD 的详细信息，请参阅论文：[On-Policy Distillation of Language Models: Learning from Self-Generated
Mistakes](https://huggingface.co/papers/2306.13649)。

#### 火车[[trl.experimental.gkd.GKDTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**退货：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.experimental.gkd.GKDTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.gkd.GKDTrainer.push_to_hub]]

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
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的 🤗 模型中心。

## GKDConfig[[trl.experimental.gkd.GKDConfig]]

#### trl.experimental.gkd.GKDConfig[[trl.experimental.gkd.GKDConfig]]```python
trl.experimental.gkd.GKDConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 2e-05, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, chat_template_path: str | None = None, dataset_text_field: str = 'text', dataset_kwargs: dict[str, typing.Any] | str | None = None, dataset_num_proc: int | None = None, eos_token: str | None = None, max_length: int | None = 1024, truncation_mode: str = 'keep_start', shuffle_dataset: bool = False, packing: bool = False, packing_strategy: str = 'bfd', padding_free: bool = False, pad_to_multiple_of: int | str | None = 'auto', eval_packing: bool | None = None, completion_only_loss: bool | None = None, assistant_only_loss: bool = False, loss_type: str = 'nll', activation_offloading: bool = False, pad_token: str | None = None, temperature: float = 0.9, lmbda: float = 0.5, beta: float = 0.5, max_new_tokens: int = 128, teacher_model_name_or_path: str | None = None, teacher_model_init_kwargs: dict[str, typing.Any] | str | None = None, disable_dropout: bool = True, seq_kd: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/gkd/gkd_config.py#L22)

**参数：**

温度（`float`，*可选*，默认为`0.9`）：采样温度。温度越高，完成的随机性越大。

lmbda（`float`，*可选*，默认为`0.5`）：控制学生数据比例（即符合策略的学生生成输出的比例）的 Lambda 参数。

beta（`float`，*可选*，默认为`0.5`）：广义 Jensen-Shannon 散度损失的 `0.0` 和 `1.0` 之间的插值系数。当 beta 为 `0.0` 时，损失就是 KL 散度。当 beta 为 `1.0` 时，损失就是逆 KL 散度。

max_new_tokens（`int`，*可选*，默认为`128`）：每次完成生成的最大令牌数。

Teacher_model_name_or_path (`str`, *可选*) ：教师模型的模型名称或路径。如果`None`，教师模型将与正在训练的模型相同。

Teacher_model_init_kwargs (`dict[str, Any]`, *可选*) ：从字符串实例化教师模型时传递给`AutoModelForCausalLM.from_pretrained`的关键字参数。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型中的dropout。seq_kd (`bool`，*可选*，默认为`False`)：控制是否执行序列级 KD 的 Seq_kd 参数（可以视为教师生成的输出上的监督 FT）。

[experimental.gkd.GKDTrainer](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDTrainer)的配置类。

该类仅包含特定于 GKD 训练的参数。有关训练参数的完整列表，
请参阅[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)和[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)文档。

### GMPO
https://huggingface.co/docs/trl/v1.20.0/gmpo.md