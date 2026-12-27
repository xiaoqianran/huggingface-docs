<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 通用在线 Logit 蒸馏 (GOLD) 培训师

[⟦T274⟧](https://huggingface.co/models?other=sft,gold)

## 概述

通用在线 Logit 蒸馏 (GOLD) 是通用 Logit 蒸馏 (ULD) 的扩展，支持具有不同分词器的学生/教师对。它对齐两个标记生成器生成的文本范围并合并关联的逻辑，因此不会丢失完成标记。这使得跨分词器知识蒸馏成为可能，包括混合模型系列（例如，LLaMA 学生与 Qwen 教师）。

关键能力：1. **Cross-tokenizer alignment** – GOLD incrementally decodes the student and teacher tokens, groups passages with the same visible text, and merges probabilities inside each group.这保证了即使令牌边界不同，损失项也会在完全完成时计算。
2. **Hybrid ULD loss** – when `uld_use_hybrid_loss` is enabled, GOLD compares exact vocabulary matches directly and falls back to the original sorted-probability ULD loss for unmatched tokens.这提高了词汇量仅与老师部分重叠的学生的稳定性。
3. **Seamless integration with GKD** – GOLD inherits the on-policy vs. off-policy scheduling from the [experimental.gkd.GKDTrainer](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDTrainer), so you can combine sequence-level KD, generalized JSD, and cross-tokenizer distillation in a single training run.

> [!注意]
> GOLD 目前是 `trl.experimental` 命名空间的一部分。当功能迭代时，API 可能会发生更改，恕不另行通知。

## 使用技巧

[experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer) 是 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 的子类，并接受与其他 TRL 训练器相同的数据集（ChatML 样式消息列表）。 [experimental.gold.GOLDConfig](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDConfig) 上的重要配置标志包括：* `use_uld_loss` – 切换通用 Logit 蒸馏。将其设置为 `True` 以进行交叉标记器设置。
* `teacher_tokenizer_name_or_path` – `use_uld_loss=True` 时需要； GOLD 使用教师标记器来对齐标记。
* `uld_use_hybrid_loss`、`uld_hybrid_matched_weight`、`uld_hybrid_unmatched_weight` – 启用混合匹配/不匹配损失并对其进行加权。
* `beta`、`lmbda`、`seq_kd` – 继承自[experimental.gkd.GKDConfig](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDConfig)，控制广义JSD插值和同策略采样率。
* `use_privileged_context`、`teacher_prompt_template`、`privileged_context_column` – 让老师看到额外的内容
  每个示例的上下文，而学生提示保持不变。目前仅限于文本、非策略、
  标准 JSD 培训。
* `num_generations`、`generation_batch_size` – 控制跨梯度累积窗口的缓冲推出生成。
  `generation_batch_size` 是每个优化器步骤中每个工作线程的唯一提示数。

一个最小的端到端示例：

```python
from datasets import load_dataset
from trl.experimental.gold import GOLDConfig, GOLDTrainer

train_dataset = load_dataset(
    "HuggingFaceTB/OpenR1-Math-220k-default-verified",
    "all",
    split="train[:1024]",
)

trainer = GOLDTrainer(
    model="meta-llama/Llama-3.2-1B-Instruct",
    teacher_model="Qwen/Qwen2.5-0.5B-Instruct",
    args=GOLDConfig(output_dir="gold-model", use_uld_loss=True, teacher_tokenizer_name_or_path="Qwen/Qwen2.5-0.5B-Instruct"),
    train_dataset=train_dataset,
)
trainer.train()
```

对于快速启动工作流程，您可以依赖如上所示的字符串标识符 - 训练器将为您加载模型和标记生成器。仅对于需要对初始化进行细粒度控制的高级用例，建议显式实例化 `AutoModelForCausalLM`、`AutoTokenizer` 或填充 `GOLDConfig`。

当您需要自定义模型加载、分词器设置或训练参数时，更明确的设置可能如下所示：

```python
from datasets import load_dataset
from trl.experimental.gold import GOLDConfig, GOLDTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

student_name = "meta-llama/Llama-3.2-1B-Instruct"
teacher_name = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(student_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(student_name)
teacher_model = AutoModelForCausalLM.from_pretrained(teacher_name)

train_dataset = load_dataset(
    "HuggingFaceTB/Countdown-Task-GOLD",
    "verified_Qwen2.5-0.5B-Instruct",
    split="train",
)

training_args = GOLDConfig(
    output_dir="gold-model",
    per_device_train_batch_size=1,
    teacher_model_name_or_path=teacher_name,
    teacher_tokenizer_name_or_path=teacher_name,
    use_uld_loss=True,
    uld_use_hybrid_loss=True,
)

trainer = GOLDTrainer(
    model=model,
    teacher_model=teacher_model,
    args=training_args,
    processing_class=tokenizer,
    train_dataset=train_dataset,
)
trainer.train()
```> [!注意]
> GOLD 缓冲一个完整的优化器窗口生成批次 (`per_device_train_batch_size * gradient_accumulation_steps`) 并在累积步骤中重复使用它。如果最终批次尺寸过小，GOLD 会发出警告并丢弃最后一批 (`Dropping last batch due to unexpected batch size`)。设置 `dataloader_drop_last=True` 以避免此警告。

### 预期的数据集类型

GOLD 需要 [conversational](dataset_formats#conversational) [language modeling](dataset_formats#language-modeling) 数据集，例如：

```python
{"messages": [{"role": "user", "content": "What color is the sky?"},
              {"role": "assistant", "content": "It is blue."}]}
```

`GOLDTrainer` 保留原始消息，以便 ChatML 整理器可以构建具有正确边界的提示和补全。

## 特权上下文

特权上下文蒸馏为教师提供了学生推理时无法获得的额外信息
时间。将上下文列添加到正常提示/完成数据集，然后显式启用该功能：

```python
from datasets import Dataset

dataset = Dataset.from_list(
    [
        {
            "prompt": [{"role": "user", "content": "What caused the outage?"}],
            "completion": [{"role": "assistant", "content": "A timeout change caused the outage."}],
            "privileged_context": "The deployment changed the timeout immediately before errors began.",
        }
    ]
)

args = GOLDConfig(
    output_dir="gold-model",
    lmbda=0.0,
    use_privileged_context=True,
)
```

学生接受原始提示和完成的培训。教师收到一个单独的提示，该提示由
默认情况下`"{prompt}\n\n{privileged_context}"`，则获得完全相同的完成度。对于对话数据，
GOLD 在重新应用聊天模板之前仅重写最终用户回合；系统、工具和助手轮流仍然存在
不变。设置 `teacher_prompt_template` 自定义此提示，设置 `privileged_context_column` 使用列
`"privileged_context"` 除外。教师提示永远不会被截断，因此请确保它适合教师模型的上下文窗口。这个初始的
支持有意限制为文本，非策略标准 JSD 蒸馏：`lmbda` 必须是 `0`，并且
`seq_kd=True`、`use_uld_loss=True`、X-Token KD（`xtoken_loss_type` `"none"` 除外）、包装、VLM、
和 Liger Kernel 不支持特权上下文。

## 代币合并如何运作

当学生和老师使用不同的分词器时，相同的文本可能会被不同地分割：

- **学生**：`"Hugging Face"` → 1 个代币
- **老师**：`"Hugging"`、`" Face"` → 2 个代币

GOLD 对齐这些序列，并将教师的多标记概率合并为单个分布，可以与学生的单标记分布进行比较。

### 概率合并

对于映射到单个学生标记的教师标记序列`[token₀, token₁, ..., tokenₖ]`，GOLD 计算：

```
P_merged(y) = P(y | context) × P(token₁ | token₀, context) × ... × P(tokenₖ | ..., context)
```

其中：
- `P(y | context)` 是第一个位置上所有词汇标记的边际概率分布
- `P(tokenᵢ | ..., context)` 是生成的实际令牌的**标量**条件概率**关键见解**：仅将**实际延续标记**的条件概率提取为标量。然后通过乘以这些标量概率来缩放第一个位置的完整边际分布。

这可以确保：
1. **实际生成序列的正确联合概率**（通过链式法则）
2. **反事实标记的合理近似**（按相同的连续可能性缩放）
3. **非标准化分布**，为 ULD 损失计算保留正确的相对概率

### 示例

鉴于：
```
P(x₀):         ["HF": 0.6,  "is": 0.3,  "cool": 0.1]
P(x₁ | "HF"):  ["HF": 0.05, "is": 0.9,  "cool": 0.05]
```

如果将标记 0 和 1 合并，实际序列为`["HF", "is"]`：
```
P_merged("HF")   = 0.6 × 0.9 = 0.54  ✓ (correct joint probability)
P_merged("is")   = 0.3 × 0.9 = 0.27
P_merged("cool") = 0.1 × 0.9 = 0.09
```

合并的分布是非标准化的（总和为 0.81），但这对于使用排序和 L1 距离的 ULD 损失计算来说是有意且正确的。

## 示例脚本

使用 [⟦T59⟧](https://github.com/huggingface/trl/blob/main/examples/gold_chatbot_arena/gold_chatbot_arena.py) 从命令行启动 GOLD 训练。该脚本通过标准 `ModelConfig` 标志支持完整的训练和 LoRA。

```bash
python examples/gold_chatbot_arena/gold_chatbot_arena.py \
    --model_name_or_path meta-llama/Llama-3.2-1B-Instruct \
    --teacher_model_name_or_path Qwen/Qwen2-1.5B-Instruct \
    --dataset_name trl-lib/chatbot_arena_completions \
    --learning_rate 2e-5 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 8 \
    --output_dir gold-model \
    --num_train_epochs 1 \
    --push_to_hub
```

## 训练视觉语言模型[experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer) 支持VLM 到VLM 蒸馏。学生和老师都必须是视觉语言模型。要训​​练 VLM，请提供具有 `image` 列（每个样本单个图像）或 `images` 列（每个样本图像列表）的数据集。有关预期数据集结构的更多信息，请参阅 [Dataset Format — Vision datasets](dataset_formats#vision-datasets) 部分。

当学生和教师共享相同的架构和分词器（例如 Qwen3-VL-8B 到 Qwen3-VL-2B）时，标准广义 JSD 损失直接适用。当它们具有不同的`model_type`（例如Qwen3-VL到LFM2.5-VL）时，设置`use_uld_loss=True`以通过Universal Logit Distillation启用跨分词器对齐。图像通过每个模型的处理器单独处理。

```python
from datasets import load_dataset
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from trl.experimental.gold import GOLDConfig, GOLDTrainer

student_name = "Qwen/Qwen3-VL-2B-Instruct"
teacher_name = "Qwen/Qwen3-VL-8B-Instruct"

processor = AutoProcessor.from_pretrained(student_name, padding_side="left")
student_model = AutoModelForImageTextToText.from_pretrained(student_name, dtype=torch.bfloat16)
teacher_model = AutoModelForImageTextToText.from_pretrained(teacher_name, dtype=torch.bfloat16)

train_dataset = load_dataset("trl-lib/llava-instruct-mix", split="train")

trainer = GOLDTrainer(
    model=student_model,
    teacher_model=teacher_model,
    args=GOLDConfig(
        output_dir="gold-vlm-model",
        max_length=None,
        teacher_model_name_or_path=teacher_name,
        use_uld_loss=False,
    ),
    train_dataset=train_dataset,
    processing_class=processor,
)
trainer.train()
```

对于跨系列蒸馏，将`use_uld_loss=True`和`teacher_tokenizer_name_or_path`设置为教师模型名称。

使用 [⟦T67⟧](https://github.com/huggingface/trl/blob/main/examples/gold_qwen3_vl/gold_qwen3_vl.py) 从命令行启动 GOLD VLM 训练：

```bash
# Same-family distillation (JSD loss, vLLM enabled)
torchrun --nproc_per_node 8 examples/gold_qwen3_vl/gold_qwen3_vl.py \
    --student_model_name Qwen/Qwen3-VL-2B-Instruct \
    --teacher_model_name Qwen/Qwen3-VL-8B-Instruct

# Cross-family distillation (ULD loss, local generation)
torchrun --nproc_per_node 8 examples/gold_qwen3_vl/gold_qwen3_vl.py \
    --student_model_name LiquidAI/LFM2.5-VL-1.6B \
    --teacher_model_name Qwen/Qwen3-VL-8B-Instruct \
    --use_uld_loss \
    --no-use_vllm
```> [!提示]
> 对于 VLM，不支持 `truncation_mode='keep_end'`，因为图像标记驻留在序列的提示部分，并且可能会被静默删除。使用`truncation_mode='keep_start'`（默认）或在[experimental.gold.GOLDConfig](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDConfig)中设置`max_length=None`。这使得模型能够处理完整的序列长度，而无需截断图像标记。
>
> ```python
> GOLDConfig(max_length=None, ...)
> ```
>
> 仅当您已验证截断不会删除整个数据集的图像标记时，才使用`max_length`。

> [!注意]
> 跨架构 VLM 蒸馏需要 `use_uld_loss=True`。如果您尝试跨架构蒸馏而不损失 ULD，训练器将引发错误。

## GOLDTrainer[[trl.experimental.gold.GOLDTrainer]]

#### trl.experimental.gold.GOLDTrainer[[trl.experimental.gold.GOLDTrainer]]

```python
trl.experimental.gold.GOLDTrainer(model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str, NoneType] = None, teacher_model: typing.Union[transformers.modeling_utils.PreTrainedModel, torch.nn.Module, str] = None, args: trl.experimental.gold.gold_config.GOLDConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | dict[str, datasets.arrow_dataset.Dataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.image_processing_utils.BaseImageProcessor | transformers.feature_extraction_utils.FeatureExtractionMixin | transformers.processing_utils.ProcessorMixin | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None), preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/gold/gold_trainer.py#L1241)

#### 火车[[trl.experimental.gold.GOLDTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。Trial（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

####generate_on_policy_outputs[[trl.experimental.gold.GOLDTrainer.generate_on_policy_outputs]]

```python
generate_on_policy_outputs(model, inputs, generation_config)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/gold/gold_trainer.py#L3385)

#### save_model[[trl.experimental.gold.GOLDTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4133)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.experimental.gold.GOLDTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4393)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的 🤗 模型中心。

## GOLDConfig[[trl.experimental.gold.GOLDConfig]]

#### trl.experimental.gold.GOLDConfig[[trl.experimental.gold.GOLDConfig]]

```python
trl.experimental.gold.GOLDConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-07, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, chat_template_path: str | None = None, dataset_text_field: str = 'text', dataset_kwargs: dict[str, typing.Any] | str | None = None, dataset_num_proc: int | None = None, eos_token: str | None = None, max_length: int | None = 1024, truncation_mode: str = 'keep_start', shuffle_dataset: bool = False, packing: bool = False, packing_strategy: str = 'bfd', padding_free: bool = False, pad_to_multiple_of: int | str | None = 'auto', eval_packing: bool | None = None, completion_only_loss: bool | None = None, assistant_only_loss: bool = False, loss_type: str = 'nll', activation_offloading: bool = False, pad_token: str | None = None, temperature: float = 0.9, top_p: float = 0.95, top_k: int = 0, lmbda: float = 0.5, beta: float = 0.5, max_completion_length: int = 128, teacher_model_name_or_path: str | None = None, teacher_model_revision: str | None = None, teacher_model_init_kwargs: dict[str, typing.Any] | str | None = None, teacher_tokenizer_name_or_path: str | None = None, disable_dropout: bool = True, seq_kd: bool = False, use_privileged_context: bool = False, teacher_prompt_template: str | None = None, privileged_context_column: str = 'privileged_context', num_generations: int = 1, generation_batch_size: int | None = None, use_uld_loss: bool = False, uld_token_merge_strategy: str = 'observed', use_extended_uld: bool = True, uld_use_hybrid_loss: bool = False, uld_hybrid_matched_weight: float | None = None, uld_hybrid_unmatched_weight: float | None = None, uld_crossentropy_weight: float = 0.0, uld_distillation_weight: float = 1.0, uld_student_temperature: float = 1.0, uld_teacher_temperature: float = 1.0, uld_skip_student_eos: bool = True, uld_skip_teacher_eos: bool = True, xtoken_loss_type: str = 'none', xtoken_projection_matrix_path: str | None = None, xtoken_temperature: float = 1.0, xtoken_dynamic_scaling: bool = True, xtoken_uncommon_topk: int = 8192, xtoken_vocab_topk: int = 8192, xtoken_kl_weight: float = 1.0, xtoken_ce_scale: float = 0.1, use_vllm: bool = False, vllm_mode: str = 'colocate', vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8001, vllm_server_timeout: float = 240.0, vllm_group_port: int = 51216, vllm_gpu_memory_utilization: float = 0.9, vllm_tensor_parallel_size: int = 1, vllm_max_model_length: int | None = None, vllm_model_impl: str = 'vllm', vllm_structured_outputs_regex: str | None = None, vllm_sync_frequency: int = 1, vllm_enable_sleep_mode: bool = False, log_completions: bool = False, log_completions_steps: int = 100, num_completions_to_print: int | None = None, wandb_log_unique_prompts: bool = True, callbacks: list[str] = <factory>)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/gold/gold_config.py#L23)

**控制生成和训练循环的参数：**

温度（`float`，*可选*，默认为`0.9`）：采样温度。温度越高，完成的随机性越大。

top_p (`float`，*可选*，默认为 `0.95`) ：如果设置为 float < 1, only the smallest set of most probable tokens with probabilities that add up to ⟦T107⟧ or higher are kept for generation.

top_k (⟦T108⟧, *optional*, defaults to ⟦T109⟧) : Number of highest probability vocabulary tokens to keep for top-k-filtering. If ⟦T110⟧, top-k-filtering is disabled and all tokens are considered.

lmbda (⟦T111⟧, *optional*, defaults to ⟦T112⟧) : Lambda parameter that controls the student data fraction (i.e., the proportion of on-policy student-generated outputs).

beta (⟦T113⟧, *optional*, defaults to ⟦T114⟧) : Interpolation coefficient between ⟦T115⟧ and ⟦T116⟧ of the Generalized Jensen-Shannon Divergence loss. When beta is ⟦T117⟧, the loss is the KL divergence. When beta is ⟦T118⟧, the loss is the Inverse KL Divergence.

max_completion_length (⟦T119⟧, *optional*, defaults to ⟦T120⟧) : Maximum number of tokens to generate per completion.

teacher_model_name_or_path (⟦T121⟧, *optional*) : Model name or path of the teacher model. If ⟦T122⟧, the teacher model will be the same as the model being trained.

teacher_model_revision (⟦T123⟧, *optional*) : Model revision of the teacher model (e.g., branch name, tag, or commit hash). If ⟦T124⟧, the default revision is used.

teacher_model_init_kwargs (⟦T125⟧, *optional*) : Keyword arguments to pass to ⟦T126⟧ when instantiating the teacher model from a string. The ⟦T127⟧ value is also used when loading the teacher processing class.

teacher_tokenizer_name_or_path (⟦T128⟧, *optional*) : Tokenizer name or path for the teacher model. If None when using ULD loss, will use the same tokenizer as the student model (not recommended for cross-tokenizer distillation).

disable_dropout (⟦T129⟧, *optional*, defaults to ⟦T130⟧) : Whether to disable dropout in the model.

seq_kd (⟦T131⟧, *optional*, defaults to ⟦T132⟧) : Seq_kd parameter that controls whether to perform Sequence-Level KD (can be viewed as supervised FT on teacher-generated output).

use_privileged_context (⟦T133⟧, *optional*, defaults to ⟦T134⟧) : Whether to condition the teacher on per-example privileged context while leaving the student prompt unchanged. This is supported only for text, off-policy standard JSD distillation.

teacher_prompt_template (⟦T135⟧, *optional*) : Template used to construct the teacher prompt. It must contain ⟦T136⟧ and may contain ⟦T137⟧. When ⟦T138⟧, defaults to ⟦T139⟧.

privileged_context_column (⟦T140⟧, *optional*, defaults to ⟦T141⟧) : Dataset column containing the per-example privileged context used to construct the teacher prompt.

num_generations (⟦T142⟧, *optional*, defaults to ⟦T143⟧) : Number of generations per prompt. Each prompt is repeated this many times in the generation batch.

generation_batch_size (⟦T144⟧, *optional*) : Number of unique prompts per worker per optimizer step. If ⟦T145⟧, it is computed from ⟦T146⟧.

**Parameters that control the ULD loss:**

use_uld_loss (⟦T147⟧, *optional*, defaults to ⟦T148⟧) : Whether to use Universal Logit Distillation (ULD) loss instead of Generalized Jensen-Shannon Divergence loss.

use_extended_uld (⟦T149⟧, *optional*, defaults to ⟦T150⟧) : Whether to enable extended ULD alignment that uses tokenizers to align and merge token probabilities across student and teacher tokenizations. When ⟦T151⟧, the trainer will compute token mappings and merge probabilities for split tokens; when ⟦T152⟧, ULD will use simple positional truncation like in the original ULD paper. Set to ⟦T153⟧ for tokenizers that are neither ByteLevel nor byte-fallback BPE (e.g. Llama 2).

uld_token_merge_strategy (⟦T154⟧, *optional*, defaults to ⟦T155⟧) : Strategy used to align answer logits and merge token probabilities in the ULD loss. With ⟦T156⟧, the answer logits are sliced at the answer positions and split tokens (when ⟦T157⟧) are merged by multiplying the marginal distribution at the first position by the scalar conditional probabilities of the actual later tokens. With ⟦T158⟧, the answer-logit slice is shifted one position earlier so that ⟦T159⟧ predicts ⟦T160⟧ (chain rule), and split tokens are merged using the last position's full distribution, conditioned on the actual prefix tokens, multiplied by the scalar probabilities of the earlier tokens. The logit-alignment shift applies whether or not ⟦T161⟧ is enabled.

uld_use_hybrid_loss (⟦T162⟧, *optional*, defaults to ⟦T163⟧) : Whether to use a hybrid loss that combines ULD loss and JSD loss. When ⟦T164⟧, the final loss is a combination of JSD for known token mappings and ULD for unknown token mappings.

uld_hybrid_matched_weight (⟦T165⟧ or ⟦T166⟧, *optional*) : Weight for the matched token loss component when using hybrid ULD + JSD loss. This weight scales the JSD loss computed over tokens that have a direct mapping between student and teacher tokenizations. If ⟦T167⟧, uses adaptive weighting based on vocabulary overlap. Must be set together with ⟦T168⟧ (both ⟦T169⟧ or both ⟦T170⟧).

uld_hybrid_unmatched_weight (⟦T171⟧ or ⟦T172⟧, *optional*) : Weight for the unmatched token loss component when using hybrid ULD + JSD loss. This weight scales the ULD loss computed over tokens that do not have a direct mapping between student and teacher tokenizations. If ⟦T173⟧, uses adaptive weighting based on vocabulary overlap. Must be set together with ⟦T174⟧ (both ⟦T175⟧ or both ⟦T176⟧).

uld_crossentropy_weight (⟦T177⟧, *optional*, defaults to ⟦T178⟧) : Weight for the cross-entropy loss component in ULD loss. If 0, only ULD distillation loss is used.

uld_distillation_weight (⟦T179⟧, *optional*, defaults to ⟦T180⟧) : Weight for the distillation loss component in ULD loss.

uld_student_temperature (⟦T181⟧, *optional*, defaults to ⟦T182⟧) : Temperature for student logits in ULD loss computation.

uld_teacher_temperature (⟦T183⟧, *optional*, defaults to ⟦T184⟧) : Temperature for teacher logits in ULD loss computation.

uld_skip_student_eos (⟦T185⟧, *optional*, defaults to ⟦T186⟧) : Whether to skip EOS token for student in ULD loss computation.

uld_skip_teacher_eos (⟦T187⟧, *optional*, defaults to ⟦T188⟧) : Whether to skip EOS token for teacher in ULD loss computation.

**Parameters for X-Token cross-tokenizer KD (https:**

xtoken_loss_type (⟦T189⟧, *optional*, defaults to ⟦T190⟧) : Cross-tokenizer KD variant: ⟦T191⟧ (disabled), ⟦T192⟧ (projection KL), or ⟦T193⟧ (hybrid KL with relaxed common set). Requires ⟦T194⟧ and ⟦T195⟧.

xtoken_projection_matrix_path (⟦T196⟧, *optional*) : Path to a precomputed projection matrix file. Required when ⟦T197⟧.

xtoken_temperature (⟦T198⟧, *optional*, defaults to ⟦T199⟧) : Temperature T for X-Token KD loss; the loss is multiplied by T² (Hinton 2015).

xtoken_dynamic_scaling (⟦T200⟧, *optional*, defaults to ⟦T201⟧) : Scale KD by ⟦T202⟧ per microbatch to balance loss magnitudes (paper Eq. 7).

xtoken_uncommon_topk (⟦T203⟧, *optional*, defaults to ⟦T204⟧) : H-KL: cap sorted-L1 uncommon comparison to the top-k tokens per side.

xtoken_vocab_topk (⟦T205⟧, *optional*, defaults to ⟦T206⟧) : P-KL: restrict KL to the global top-k teacher tokens by max logit. Interacts with the projection matrix ⟦T207⟧: teacher tokens outside the matrix's reach get near-zero projected student mass and dominate the KL, so smaller values concentrate the loss on tokens the student can match.

xtoken_kl_weight (⟦T208⟧, *optional*, defaults to ⟦T209⟧) : Weight for the X-Token KD term when ⟦T210⟧.

xtoken_ce_scale (⟦T211⟧, *optional*, defaults to ⟦T212⟧) : Scale factor for the CE term in the X-Token loss when ⟦T213⟧.

**Parameters that control vLLM integration:**

use_vllm (⟦T214⟧, *optional*, defaults to ⟦T215⟧) : Whether to use vLLM for generating completions from the student model. Requires ⟦T216⟧ to be installed.

vllm_mode (⟦T217⟧, *optional*, defaults to ⟦T218⟧) : Mode for student vLLM integration. Either ⟦T219⟧ (connect to a running vLLM server) or ⟦T220⟧ (run vLLM in the same process).

vllm_server_host (⟦T221⟧, *optional*, defaults to ⟦T222⟧) : Host of the vLLM server for the student model (if ⟦T223⟧).

vllm_server_port (⟦T224⟧, *optional*, defaults to ⟦T225⟧) : Port of the vLLM server for the student model (if ⟦T226⟧).

vllm_server_timeout (⟦T227⟧, *optional*, defaults to ⟦T228⟧) : Timeout for connecting to the student vLLM server (if ⟦T229⟧).

vllm_gpu_memory_utilization (⟦T230⟧, *optional*, defaults to ⟦T231⟧) : GPU memory utilization for the colocated student vLLM engine (if ⟦T232⟧). It is recommended to set this to a low value if the student and teacher models share the same GPU.

vllm_tensor_parallel_size (⟦T233⟧, *optional*, defaults to ⟦T234⟧) : Tensor parallel size for the colocated student vLLM engine (if ⟦T235⟧).

vllm_structured_outputs_regex (⟦T236⟧, *optional*) : Regex for vLLM structured outputs for the student model.

vllm_server_base_url (⟦T237⟧, *optional*) : Base URL for the vLLM server (e.g., ⟦T238⟧). If provided, ⟦T239⟧ and ⟦T240⟧ are ignored.

vllm_group_port (⟦T241⟧, *optional*, defaults to ⟦T242⟧) : Port for the vLLM weight-update group (NCCL communicator). Unless the port is occupied, there is no need to change it.

vllm_max_model_length (⟦T243⟧, *optional*) : Maximum model sequence length for the colocated vLLM engine when ⟦T244⟧. Defaults to the model's maximum context length.

vllm_model_impl (⟦T245⟧, *optional*, defaults to ⟦T246⟧) : Model implementation backend to use in vLLM. Use ⟦T247⟧ (default) or ⟦T248⟧.

vllm_sync_frequency (⟦T249⟧, *optional*, defaults to ⟦T250⟧) : Frequency (in training steps) to synchronize student model weights to vLLM engine. Set to 1 to sync after every step.

vllm_enable_sleep_mode (⟦T251⟧, *optional*, defaults to ⟦T252⟧) : Enable vLLM sleep mode to offload student weights/cache during the optimizer step. Keeps GPU memory usage low, but waking the engine adds host–device transfer latency.

**Parameters that control logging:**

log_completions (⟦T253⟧, *optional*, defaults to ⟦T254⟧) : Whether to log a sample of (prompt, completion) pairs every ⟦T255⟧ steps. If ⟦T256⟧ is installed, it prints the sample. If ⟦T257⟧ logging is enabled, it logs it to ⟦T258⟧.

log_completions_steps (⟦T259⟧, *optional*, defaults to ⟦T260⟧) : Number of steps between logging (prompt, completion) pairs. Only used if ⟦T261⟧ is set to ⟦T262⟧.

num_completions_to_print (⟦T263⟧ or ⟦T264⟧, *optional*) : Number of completions to print with ⟦T265⟧. If ⟦T266⟧, all completions are logged.

wandb_log_unique_prompts (⟦T267⟧, *optional*, defaults to ⟦T268⟧) : Whether to log the unique prompts to wandb. This will create a new run for each unique prompt.

callbacks (⟦T269⟧, *optional*, defaults to ⟦T270⟧) : The callbacks to run during training.

Configuration class for ⟦T294⟧.

This class includes only the parameters that are specific to GOLD training. For a full list of training arguments,
please refer to the ⟦T295⟧ and ⟦T296⟧ documentation.

> [!NOTE]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `learning_rate`：默认为`1e-7`，而不是`5e-5`。

### IW-OPD
https://huggingface.co/docs/trl/v1.20.0/iw_opd_trainer.md