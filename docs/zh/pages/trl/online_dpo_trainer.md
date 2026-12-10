<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 在线 DPO 培训师

[⟦T209⟧](https://huggingface.co/models?other=online-dpo,trl)

## 概述

在线DPO由ShangminGuo、BiaoZhang、TianlinLiu、TianqiLiu、MishaKhalman、FelipeLlinares、AlexandreRame、ThomasMesnard、YaoZhao、BilalPiot、JohanFerret和MathieuBlondel在[Direct Language Model Alignment from Online AI Feedback](https://huggingface.co/papers/2402.04792)中提出。

论文摘要如下：

> 偏好直接调整 (DAP) 方法（例如 DPO）最近已成为人类反馈强化学习 (RLHF) 的有效替代方法，不需要单独的奖励模型。然而，DAP 方法中使用的偏好数据集通常是在训练之前收集的，并且从未更新，因此反馈纯粹是离线的。此外，这些数据集中的响应通常是从与正在对齐的语言模型不同的语言模型中采样的，并且由于模型在训练中不断发展，因此对齐阶段不可避免地会偏离策略。在这项研究中，我们认为在线反馈是关键并改进了 DAP 方法。我们的方法，在线人工智能反馈（OAIF），使用 LLM 作为注释器：在每次训练迭代中，我们从当前模型中采样两个响应，并提示 LLM 注释器选择首选哪一个，从而提供在线反馈。尽管它很简单，我们通过多项任务中的人工评估证明 OAIF 优于离线 DAP 和 RLHF 方法。我们进一步表明，通过 LLM 注释器的指令提示，OAIF 中利用的反馈很容易控制。

这种后训练方法是由[Michael Noukhovitch](https://huggingface.co/mnoukhov)、[Shengyi Costa Huang](https://huggingface.co/vwxyzjn)、[Quentin Gallouédec](https://huggingface.co/qgallouedec)、[Edward Beeching](https://huggingface.co/edbeeching)贡献的。

## 快速开始

此示例演示如何使用在线 DPO 方法训练模型。我们使用[Qwen 0.5B model](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)作为基础模型和[trl-lib/Qwen2-0.5B-Reward](https://huggingface.co/trl-lib/Qwen2-0.5B-Reward)奖励模型。我们使用[UltraFeedback dataset](https://huggingface.co/datasets/openbmb/UltraFeedback)的提示。您可以在此处查看数据集中的提示：

[https://huggingface.co/datasets/trl-lib/ultrafeedback-prompt/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/ultrafeedback-prompt/embed/viewer/default/train?row=0)

以下是训练模型的脚本：

```python
# train_online_dpo.py
from datasets import load_dataset
from trl.experimental.online_dpo import OnlineDPOConfig, OnlineDPOTrainer
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
reward_model = AutoModelForSequenceClassification.from_pretrained("trl-lib/Qwen2-0.5B-Reward", num_labels=1)
train_dataset = load_dataset("trl-lib/ultrafeedback-prompt", split="train")

training_args = OnlineDPOConfig(output_dir="Qwen2-0.5B-OnlineDPO")
trainer = OnlineDPOTrainer(
    model=model, reward_funcs=reward_model, args=training_args, processing_class=tokenizer, train_dataset=train_dataset
)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_online_dpo.py
```

分布在 8 个 GPU 上，训练大约需要 1 小时。您可以通过检查记录的 `rewards/chosen` 和 `rewards/rejected` 指标来验证训练进度：两者的增加趋势表明模型正在改进并随着时间的推移产生更好的响应。

要查看[trained model](https://huggingface.co/trl-lib/Qwen2-0.5B-OnlineDPO)的性能，您可以使用[Transformers Chat CLI](https://huggingface.co/docs/transformers/quicktour#chat-with-text-generation-models)。

```
$ transformers chat trl-lib/Qwen2-0.5B-OnlineDPO
&lt;quentin_gallouedec&gt;:
What is the best programming language?
```**<trl-lib/Qwen2-0.5B-OnlineDPO>：**
最好的编程语言取决于您的具体需求和优先级。有些人喜欢命令式编程语言（如 Haskell 或 Lisp），而另一些人则喜欢函数式编程语言（如 Scala 或 Python）。选择编程语言时，考虑您的工作方式、编程环境和项目要求非常重要。

## 预期的数据集类型

在线 DPO 仅需要 [prompt-only dataset](dataset_formats#prompt-only)（与离线 DPO 不同，离线 DPO 需要 [preference dataset](dataset_formats#preference)）。 [experimental.online_dpo.OnlineDPOTrainer](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOTrainer)支持[conversational](dataset_formats#conversational)和[standard](dataset_formats#standard)数据集格式。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。

## 使用技巧

### 鼓励 EOS 代币生成

当使用奖励模型时，我们可能希望模型在给定长度内生成完成。在训练期间，模型将生成最多达到 [experimental.online_dpo.OnlineDPOConfig](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOConfig) 的 `max_new_tokens` 参数中指定的最大长度的补全。如果你想惩罚模型在达到最大长度之前没有生成 EOS 代币，你可以使用 [experimental.online_dpo.OnlineDPOConfig](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOConfig) 的 `missing_eos_penalty` 参数：

```python
training_args = OnlineDPOConfig(..., max_new_tokens=128, missing_eos_penalty=1.0)
```

### 记录完成情况为了更好地了解模型在训练期间的行为，您可以使用 [LogCompletionsCallback](/docs/trl/v1.20.0/en/callbacks#trl.LogCompletionsCallback) 定期记录样本完成情况。

```python
trainer = OnlineDPOTrainer(..., eval_dataset=eval_dataset)
completions_callback = LogCompletionsCallback(trainer, num_prompts=8)
trainer.add_callback(completions_callback)
```

此回调将模型生成的完成直接记录到权重和偏差。

![Logged Completions](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/wandb_completions.png)

## 记录的指标

在培训和评估时，我们记录以下指标。这是一个例子[tracked run at Weights and Biases](https://wandb.ai/huggingface/trl/runs/w4apmsi9)

* `objective/kl`：当前模型与参考模型之间的平均 Kullback-Leibler (KL) 散度。
* `objective/entropy`：模型的平均熵，表示模型选择的动作的随机性。
* `objective/non_score_reward`：来自非分数相关来源的平均奖励，基本上是`beta * kl.sum(1)`，其中`beta`是KL惩罚系数，`kl`是每个代币的KL散度。
* `objective/rlhf_reward`：平均RLHF奖励，即`scores - non_score_reward`。 `rlhf_reward`是在线DPO培训的最终目标。如果培训按预期进行，该指标应该会继续上升。
* `objective/scores`：奖励模型返回的平均分数。
* `objective/scores_margin`：选择和拒绝的完成之间的平均分数差（根据外部奖励模型）。
* `rewards/chosen`：所选完成的平均奖励（根据在线 DPO 的隐式奖励模型）。* `rewards/rejected`：被拒绝的完成的平均奖励（根据在线DPO的隐式奖励模型）。
* `rewards/accuracies`：在线DPO隐性奖励模型的准确性。
* `rewards/margins`：选择和拒绝的完成之间的平均奖励幅度（根据在线 DPO 的隐式奖励模型）。
* `logps/chosen`：所选完成的平均对数概率。
* `logps/rejected`：被拒绝完成的平均对数概率。
* `val/contain_eos_token`：包含 EOS 代币的完成部分。
* `beta`：控制代表与参考模型偏差的损失项权重的参数。通常是固定的，但可以通过将列表传递给 [experimental.online_dpo.OnlineDPOConfig](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOConfig) 来使其动态化。

## 基准实验

为了验证在线 DPO 实施的效果，我们在 8 个 H100 的单个节点上使用 Pythia 1B、2.8B 和 6.9B 模型进行了实验。以下是我们用于运行实验的命令，以及当时存在的在线 DPO 示例脚本（[⟦T34⟧](https://github.com/huggingface/trl/blob/v1.10.0/examples/scripts/online_dpo.py)，已删除）——要重现它们，请从 v1.10.0 签出 (`git checkout v1.10.0`) 运行。我们直接从[The N+ Implementation Details of RLHF with PPO: A Case Study on TL;DR Summarization](https://huggingface.co/papers/2403.17031)获取SFT / RM模型。

```shell
# 1B Online DPO experiment
accelerate launch --config_file examples/accelerate_configs/multi_gpu.yaml \
    examples/scripts/online_dpo.py \
    --model_name_or_path trl-lib/pythia-1b-deduped-tldr-sft  \
    --reward_model_path trl-lib/pythia-1b-deduped-tldr-rm \
    --dataset_name trl-lib/tldr \
    --learning_rate 5.0e-7 \
    --output_dir pythia-1b-deduped-tldr-online-dpo \
    --beta 0.1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 3 \
    --max_new_tokens 53 \
    --warmup_steps 0.1 \
    --missing_eos_penalty 1.0 \
    --save_steps 0.1 \
    --push_to_hub

# 2.8B Online DPO experiment
accelerate launch --config_file examples/accelerate_configs/deepspeed_zero2.yaml \
    examples/scripts/online_dpo.py \
    --model_name_or_path trl-lib/pythia-2.8b-deduped-tldr-sft  \
    --reward_model_path trl-lib/pythia-2.8b-deduped-tldr-rm \
    --dataset_name trl-lib/tldr \
    --learning_rate 5.0e-7 \
    --output_dir pythia-2.8b-deduped-tldr-online-dpo \
    --beta 0.1 \
    --per_device_train_batch_size 8 \
    --gradient_accumulation_steps 2 \
    --num_train_epochs 3 \
    --max_new_tokens 53 \
    --warmup_steps 0.1 \
    --missing_eos_penalty 1.0 \
    --save_steps 0.1 \
    --push_to_hub

# 6.9B Online DPO experiment
accelerate launch --config_file examples/accelerate_configs/deepspeed_zero2.yaml \
    examples/scripts/online_dpo.py \
    --model_name_or_path trl-lib/pythia-6.9b-deduped-tldr-sft  \
    --reward_model_path trl-lib/pythia-6.9b-deduped-tldr-rm \
    --dataset_name trl-lib/tldr \
    --learning_rate 5.0e-7 \
    --output_dir pythia-6.9b-deduped-tldr-online-dpo \
    --beta 0.1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --num_train_epochs 3 \
    --max_new_tokens 53 \
    --warmup_steps 0.1 \
    --missing_eos_penalty 1.0 \
    --save_steps 0.1 \
    --push_to_hub
```

该实验在[🐝 W&B report](https://wandb.ai/huggingface/trl/reports/Online-DPO-experiments-for-TL-DR-summarisation--Vmlldzo5MTczMDU0)中进行了跟踪。随着我们扩大模型大小，在线 DPO 检查点的胜率越来越高。这是一个好兆头，表明在线 DPO 实施正在按预期进行。

## OnlineDPOTrainer[[trl.experimental.online_dpo.OnlineDPOTrainer]]

#### trl.experimental.online_dpo.OnlineDPOTrainer[[trl.experimental.online_dpo.OnlineDPOTrainer]]

```python
trl.experimental.online_dpo.OnlineDPOTrainer(model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str], ref_model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, NoneType] = None, reward_funcs: str | transformers.modeling_utils.PreTrainedModel | collections.abc.Callable[..., list[float | None]] | list[str | transformers.modeling_utils.PreTrainedModel | collections.abc.Callable[..., list[float | None]]] | None = None, args: trl.experimental.online_dpo.online_dpo_config.OnlineDPOConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: typing.Union[datasets.arrow_dataset.Dataset, torch.utils.data.IterableDataset, NoneType] = None, eval_dataset: typing.Union[datasets.arrow_dataset.Dataset, torch.utils.data.IterableDataset, dict[str, typing.Union[datasets.arrow_dataset.Dataset, torch.utils.data.IterableDataset]], NoneType] = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, reward_processing_classes: transformers.tokenization_utils_base.PreTrainedTokenizerBase | list[transformers.tokenization_utils_base.PreTrainedTokenizerBase] | None = None, peft_config: PeftConfig | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None), preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/online_dpo/online_dpo_trainer.py#L130)

**参数：**

model (`str | nn.Module | PreTrainedModel`) ：要训练的模型。可以是： - 一个字符串，是在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained) 以及 `args.model_init_kwargs` 中的关键字参数加载模型。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象。仅支持因果语言模型。

ref_model（[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)或`torch.nn.Module`，*可选*）：用于训练的参考模型。如果未指定 None，则将从模型创建参考模型。reward_funcs (`RewardFunc | list[RewardFunc]`) ：用于计算奖励的奖励函数。为了计算奖励，我们使用提示和完成来调用所有奖励函数，并对奖励进行求和。可以是： - 单个奖励函数：可以是字符串（模型路径）、[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel) 或自定义可调用函数。 - 奖励函数列表：必须全部是兼容类型。

args ([experimental.online_dpo.OnlineDPOConfig](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOConfig)) ：用于训练的在线 DPO 配置参数。

data_collat​​or (`DataCollator`, *可选*) ：用于训练的数据整理器。如果未指定 None，则将使用默认数据整理器 (`experimental.utils.DPODataCollatorWithPadding`)，在给定配对序列的数据集的情况下，它将序列填充到批次中序列的最大长度。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。

eval_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)，[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)或`dict[str, Dataset | IterableDataset]`，*可选*）：用于评估的数据集。处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。如果提供，将用于自动处理模型的输入，并将与模型一起保存，以便更轻松地重新运行中断的训练或重用微调后的模型。如果是`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)的模型名称加载处理类。

奖励_处理_类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或`list[PreTrainedTokenizerBase]`，*可选*）：与`reward_funcs`中指定的奖励函数对应的处理类。可以是： - 单个处理类：当 `reward_funcs` 仅包含一个奖励函数时使用。 - 处理类列表：必须与`reward_funcs`中奖励函数的顺序和长度相匹配。  如果设置为`None`，每个基于模型的奖励函数的标记器将使用[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)自动加载。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。

compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：用于计算指标的函数。必须采用 `EvalPrediction` 并返回度量值的字典字符串。

回调（`list[transformers.TrainerCallback]`，*可选*）：用于训练的回调。优化器（`tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR]`，*可选*，默认为`(None, None)`）：用于训练的优化器和调度器。

preprocess_logits_for_metrics (`Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`, *可选*) ：在计算指标之前用于预处理 logits 的函数。

初始化 OnlineDPOTrainer。

#### 训练[[trl.experimental.online_dpo.OnlineDPOTrainer.train]]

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

主要培训切入点。#### save_model[[trl.experimental.online_dpo.OnlineDPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.online_dpo.OnlineDPOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为 `args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。## OnlineDPOConfig[[trl.experimental.online_dpo.OnlineDPOConfig]]

#### trl.experimental.online_dpo.OnlineDPOConfig[[trl.experimental.online_dpo.OnlineDPOConfig]]

```python
trl.experimental.online_dpo.OnlineDPOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 5e-07, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, reward_model_path: str | None = None, max_new_tokens: int = 64, max_length: int = 512, temperature: float = 0.9, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, repetition_penalty: float = 1.0, generation_kwargs: dict | None = None, cache_implementation: str | None = None, missing_eos_penalty: float | None = None, beta: list[float] = <factory>, loss_type: str = 'sigmoid', disable_dropout: bool = True, use_vllm: bool = False, vllm_model_impl: str = 'vllm', vllm_structured_outputs_regex: str | None = None, vllm_gpu_memory_utilization: float | None = 0.55, vllm_mode: str = 'colocate', vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8000, vllm_server_timeout: float = 240.0, vllm_group_port: int = 51216, vllm_tensor_parallel_size: int = 1, vllm_enable_sleep_mode: bool = False, ds3_gather_for_generation: bool = True, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, reward_weights: list[float] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/online_dpo/online_dpo_config.py#L23)

**参数：**

reward_model_path (`str`, *可选*) ：奖励模型的路径。

max_new_tokens（`int`，*可选*，默认为`64`）：每次完成生成的最大令牌数。

max_length (`int`，*可选*，默认为`512`)：用于计算对数概率的序列的最大总长度（提示+完成）。如果序列超过此限制，最左边的标记将被截断以保留尽可能多的完成内容。当输入包含图像时不应用，因为截断会丢弃图像标记。

温度（`float`，*可选*，默认为`0.9`）：采样温度。温度越高，完成的随机性越大。

missing_eos_penalty (`float`, *可选*) ：当模型无法生成 EOS 代币时，对分数施加惩罚。这对于鼓励生成短于最大长度 (`max_new_tokens`) 的补全很有用。惩罚值必须是正值。beta（`float`或`list[float]`，*可选*，默认为`0.1`）：控制与参考模型的偏差的参数。 β 越高意味着与参考模型的偏差越小。对于IPO损失（`loss_type="ipo"`），β是[paper](https://huggingface.co/papers/2310.12036)中用τ表示的正则化参数。如果提供了浮点数列表，则为每个新纪元选择 β，并将最后一个 β 用于其余纪元。

loss_type (`str`，*可选*，默认为`"sigmoid"`)：要使用的损失类型。可能的值有： - `"sigmoid"`：来自原始[DPO](https://huggingface.co/papers/2305.18290)论文的 sigmoid 损失。 - `"ipo"`：[IPO](https://huggingface.co/papers/2310.12036)论文的IPO损失。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型和参考模型中的dropout。

**控制生成的参数：**

top_p（`float`，*可选*，默认为`1.0`）：控制要考虑的顶部令牌的累积概率的浮点。必须在 (0, 1] 中。设置为 `1.0` 以考虑所有标记。

top_k（`int`，*可选*，默认为`0`）：为 top-k 过滤保留的最高概率词汇标记的数量。如果`0`，则禁用top-k-过滤并考虑所有标记。min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 `0.0` 和 `1.0` 之间的值。典型值在`0.01-0.2`范围内。

repetition_penalty (`float`，*可选*，默认为 `1.0`) ：根据新标记是否出现在提示和到目前为止生成的文本中来惩罚新标记的浮点数。值 > `1.0` 鼓励模型使用新代币，而值 < ⟦T119⟧ encourage the model to repeat tokens.

cache_implementation (⟦T120⟧, *optional*) : Implementation of the cache method for faster generation when ⟦T121⟧ is set to ⟦T122⟧.

generation_kwargs (⟦T123⟧, *optional*) : Additional keyword arguments to pass to ⟦T260⟧ (if using transformers) or ⟦T124⟧ (if using vLLM) when sampling completions. This can be used to further customize the generation behavior, such as setting ⟦T125⟧, ⟦T126⟧, etc. If it contains keys that conflict with the other generation parameters (like ⟦T127⟧, ⟦T128⟧, etc.), they will override them.

**Parameters that control generation acceleration powered by vLLM:**

use_vllm (⟦T129⟧, *optional*, defaults to ⟦T130⟧) : Whether to use vLLM for generating completions. If set to ⟦T131⟧, the trainer will use vLLM for generation instead of the default model.generate(). Requires ⟦T132⟧ to be installed.

vllm_model_impl (⟦T133⟧, *optional*, defaults to ⟦T134⟧) : Model implementation to use for vLLM. Must be one of ⟦T135⟧ or ⟦T136⟧. ⟦T137⟧: Use the ⟦T138⟧ backend for model implementation. ⟦T139⟧: Use the ⟦T140⟧ library for model implementation.

vllm_mode (⟦T141⟧, *optional*, defaults to ⟦T142⟧) : Mode to use for vLLM integration when ⟦T143⟧ is set to ⟦T144⟧. Must be one of ⟦T145⟧ or ⟦T146⟧.  - ⟦T147⟧: The trainer will send generation requests to a separate vLLM server. Make sure a vLLM server is running (start with ⟦T148⟧). - ⟦T149⟧: vLLM will run in the same process and share the training GPUs. This avoids the need for a separate server but may cause resource contention with training.

vllm_structured_outputs_regex (⟦T150⟧, *optional*) : Regex for vLLM structured outputs. If ⟦T151⟧ (default), structured outputs is disabled.

**Parameters that control the vLLM server (only used when ⟦T152⟧ is ⟦T153⟧):**

vllm_server_base_url (⟦T154⟧, *optional*) : Base URL for the vLLM server (e.g., ⟦T155⟧). If provided, ⟦T156⟧ and ⟦T157⟧ are ignored.

vllm_server_host (⟦T158⟧, *optional*, defaults to ⟦T159⟧) : Host of the vLLM server to connect to. Ignored if ⟦T160⟧ is provided.

vllm_server_port (⟦T161⟧, *optional*, defaults to ⟦T162⟧) : Port of the vLLM server to connect to. Ignored if ⟦T163⟧ is provided.

vllm_server_timeout (⟦T164⟧, *optional*, defaults to ⟦T165⟧) : Total timeout duration in seconds to wait for the vLLM server to be up. If the server is not up after the timeout, a ⟦T166⟧ is raised.

vllm_group_port (⟦T167⟧, *optional*, defaults to ⟦T168⟧) : Port number for the weight update group. This is used to communicate with the vLLM server. Unless the port is occupied, there is no need to change it.

**Parameters that control colocated vLLM execution (only used when ⟦T169⟧ is ⟦T170⟧):**

vllm_gpu_memory_utilization (⟦T171⟧, *optional*, defaults to ⟦T172⟧) : Control the GPU memory utilization for vLLM. This setting only applies when ⟦T173⟧ is set to ⟦T174⟧. If you are using ⟦T175⟧, this parameter must be passed separately when launching the vLLM server via the ⟦T176⟧ flag.

vllm_tensor_parallel_size (⟦T177⟧, *optional*, defaults to ⟦T178⟧) : Control the tensor parallel size for vLLM. This setting only applies when ⟦T179⟧ is set to ⟦T180⟧. If you are using ⟦T181⟧, this parameter must be passed separately when launching the vLLM server via the ⟦T182⟧ flag.

vllm_enable_sleep_mode (⟦T183⟧, *optional*, defaults to ⟦T184⟧) : Enable vLLM sleep mode to offload weights/cache during the optimizer step. Keeps GPU memory usage low, but waking the engine adds host–device transfer latency.

**Other parameters:**

ds3_gather_for_generation (⟦T185⟧, *optional*, defaults to ⟦T186⟧) : This setting applies to DeepSpeed ZeRO-3. If enabled, the policy model weights are gathered for generation, improving generation speed. However, disabling this option allows training models that exceed the VRAM capacity of a single GPU, albeit at the cost of slower generation. Disabling this option is not compatible with vLLM generation.

model_init_kwargs (⟦T187⟧, *optional*) : Keyword arguments to pass to ⟦T188⟧ when instantiating the model from a string.

trust_remote_code (⟦T189⟧, *optional*, defaults to ⟦T190⟧) : Whether to allow loading models that ship custom Python code from the Hub. Forwarded to ⟦T261⟧. Also applied to reward-model and reward-tokenizer loads.

reward_weights (⟦T191⟧, *optional*) : Weights for combining multiple reward functions. Must match the number of reward functions. If ⟦T192⟧, all reward functions are equally weighted.

Configuration class for the ⟦T262⟧.

This class includes only the parameters that are specific to Online DPO training. For a full list of training
arguments, please refer to the ⟦T263⟧ documentation. Note that default values in this
class may differ from those in ⟦T264⟧.

Using ⟦T265⟧ we can turn this class into
⟦T266⟧ arguments that can be specified on the
command line.

> [!NOTE]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`5e-7`，而不是`5e-5`。
> - `remove_unused_columns`：默认为`False`，而不是`True`。

### 奥尔波
https://huggingface.co/docs/trl/v1.20.0/orpo_trainer.md