<!-- huggingface-docs: machine-translated zh-CN from English source -->

#KTO训练师

[⟦T365⟧](https://huggingface.co/models?other=kto,trl)

## 概述

TRL 支持使用 Kahneman-Tversky Optimization (KTO) Trainer 来训练语言模型，如 [Kawin Ethayarajh](https://huggingface.co/kawine)、[Winnie Xu](https://huggingface.co/xwinxu)、[Niklas Muennighoff](https://huggingface.co/Muennighoff)、Dan Jurafsky、[Douwe Kiela](https://huggingface.co/douwekiela) 的论文 [KTO: Model Alignment as Prospect Theoretic Optimization](https://huggingface.co/papers/2402.01306) 中所述。

论文摘要如下：

> 卡尼曼和特沃斯基的前景理论告诉我们，人类以一种有偏见但明确的方式感知随机变量；例如，人类是出了名的厌恶损失。我们表明，使法学硕士与人类反馈保持一致的目标隐含地包含了许多此类偏差——这些目标（例如，DPO）相对于交叉熵最小化的成功可以部分归因于它们是人类感知的损失函数（HALO）。然而，这些方法赋予人类的效用函数仍然与前景理论文献中的不同。使用人类效用的 Kahneman-Tversky 模型，我们提出了一个 HALO，它直接最大化各代人的效用，而不是像当前方法那样最大化偏好的对数似然。我们将这种方法称为 Kahneman-Tversky Optimization (KTO)，它在 1B 到 30B 的规模上匹配或超过了基于偏好的方法的性能。至关重要的是，KTO 不需要偏好s——仅表示对于给定输入而言输出是期望的还是不期望的二进制信号。这使得它在偏好数据稀缺且昂贵的现实世界中更容易使用。

官方代码可以在[ContextualAI/HALOs](https://github.com/ContextualAI/HALOs)找到。

这个训练后方法是由[Kashif Rasul](https://huggingface.co/kashif)、[Younes Belkada](https://huggingface.co/ybelkada)、[Lewis Tunstall](https://huggingface.co/lewtun)、Pablo Vicente 贡献的，后来由[Albert Villanova del Moral](https://huggingface.co/albertvillanova)重构。

## 快速开始

此示例演示如何使用 KTO 方法训练模型。我们使用[Qwen 0.5B model](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)作为基础模型。我们使用来自[KTO Mix 14k](https://huggingface.co/datasets/trl-lib/kto-mix-14k)的偏好数据。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/kto-mix-14k/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/kto-mix-14k/embed/viewer/default/train?row=0)

以下是训练模型的脚本：

```python
# train_kto.py
from datasets import load_dataset
from trl import KTOConfig, KTOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2-0.5B-Instruct")
train_dataset = load_dataset("trl-lib/kto-mix-14k", split="train")

training_args = KTOConfig(output_dir="Qwen2-0.5B-KTO")
trainer = KTOTrainer(model=model, args=training_args, processing_class=tokenizer, train_dataset=train_dataset)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_kto.py
```

训练分布在 8 个 H100 GPU 上，大约需要 30 分钟。您可以通过查看奖励图来验证训练进度。奖励幅度的增加趋势表明模型正在改进并随着时间的推移产生更好的响应。

![kto qwen2 reward margin](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/kto-qwen2-reward-margin.png)

要查看[trained model](https://huggingface.co/trl-lib/Qwen2-0.5B-KTO)的性能，您可以使用[Transformers Chat CLI](https://huggingface.co/docs/transformers/quicktour#chat-with-text-generation-models)。

```
$ transformers chat trl-lib/Qwen2-0.5B-KTO
&lt;quentin_gallouedec&gt;:
What is the best programming language?
```**<trl-lib/Qwen2-0.5B-KTO>：**
最佳编程语言可能会根据个人喜好、行业特定要求、技术技能以及对特定用例或任务的熟悉程度而有所不同。以下是一些广泛使用的编程语言，它们被认为是流行和广泛使用的：

为项目选择编程语言时需要考虑以下一些其他因素：

 **1 JavaScript**：JavaScript 是 Web 的核心，可用于构建 Web 应用程序、API 和交互式前端应用程序，例如 React 和 Angular 等框架。它的语法结构类似于 C、C++ 和 F#，并且易于学习且易于使用，使其成为初学者和专业人士的热门选择。 **2 Java**：Java 以其面向对象编程 (OOP) 以及对 Java 8 和 .NET 的支持而闻名，用于开发企业级软件应用程序、高性能游戏以及移动应用程序、游戏开发和桌面应用程序。 **3 C++**：C++ 以其灵活性和可扩展性而闻名，提供全面的面向对象编程，是高性能计算和其他技术领域的流行选择。这是一个用于大规模构建现实世界应用程序和游戏的强大平台。 **4 Python**：Python 由 Guido van Rossum 于 1991 年开发，是一种高级解释型动态类型语言，以其简单性、可读性和多功能性而闻名。

## 预期的数据集类型和格式

KTO 需要[unpaired preference](dataset_formats#unpaired-preference) 数据集。或者，您可以提供*配对*偏好数据集（也简称为*偏好数据集*）。在这种情况下，训练器将通过分离所选响应和拒绝响应，将 `label = True` 分配给所选完成，将 `label = False` 分配给拒绝响应，自动将其转换为不配对的格式。

[KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer) 与[standard](dataset_formats#standard) 和[conversational](dataset_formats#conversational) 数据集格式兼容。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。

```python
# Standard format
unpaired_preference_example = {"prompt": "The sky is", "completion": " blue.", "label": True}

# Conversational format
unpaired_preference_example = {"prompt": [{"role": "user", "content": "What color is the sky?"}],
                               "completion": [{"role": "assistant", "content": "It is blue."}],
                               "label": True}
```

理论上，数据集应至少包含一项选择的完成和一项拒绝的完成。然而，一些用户*仅*使用选定或仅拒绝的数据成功运行 KTO。如果仅使用拒绝的数据，建议采用保守的学习率。

## 深入研究 KTO 方法Kahneman-Tversky Optimization (KTO) 是一种训练方法，旨在仅使用二进制信号来对齐语言模型，该二进制信号表示对于给定输入，输出是“理想”还是“不良”，而不是首选/不首选完成对。它借鉴卡尼曼和特沃斯基的前景理论，定义了“人类意识损失”（HALO），它直接最大化几代人的效用，不对称地权衡理想和不理想的例子，以反映人类损失厌恶。

本节详细介绍了 KTO 在实践中的工作原理，涵盖关键步骤：**预处理**和**损失计算**。

### 预处理和标记化

在训练期间，每个示例都应包含一个提示、一个`completion`和一个布尔值`label`，指示完成是否需要（`True`）或不需要（`False`）。有关预期格式的更多详细信息，请参阅[Dataset formats](dataset_formats)。
[KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer) 使用模型的分词器对每个输入进行分词。

### 计算损失KTO 损失使用的 KL 散度项是通过将每个提示与从批次中其他地方提取的不匹配完成配对来估计的。因此，估计 KL 项的损失类型（除了 `apo_zero_unpaired` 之外的所有损失类型）都需要大于 1 的每设备训练批次大小和顺序采样策略，以便不匹配的对在批次中保持稳定。为了在每个批次中混合期望和不需要的示例，训练器在准备过程中使用`seed`对训练数据集进行一次洗牌。

KTO（[paper](https://huggingface.co/papers/2402.01306)的方程7）中使用的损失定义如下：

$$
\mathcal{L}_{\mathrm{KTO}}(\theta) = \mathbb{E}_{(x,y)}\!\left[ w(y)\Big(1 - v(x, y)\Big) \right]
$$

其中值 \\( v(x, y) \\) 是

$$
v(x, y) = \begin{案例}
\sigma\!\left(\beta\big(\log\frac{\pi_{\theta}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} - \mathrm{KL}\big)\right) & \text{如果 } y \text{ 是理想的} \\
\sigma\!\left(\beta\big(\mathrm{KL} - \log\frac{\pi_{\theta}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\big)\right) & \text{如果 } y \text{ 是不可取的}
\结束{案例}
$$这里 \\( x \\) 是提示符， \\( y \\) 是补全， \\( \pi_{\theta} \\) 是正在训练的策略模型， \\( \pi_{\mathrm{ref}} \\) 是参考模型， \\( \sigma \\) 是 sigmoid 函数， \\( \beta > 0 \\) 控制与参考模型的偏差， \\( \mathrm{KL} \\) 是估计的 KL 散度项。对于期望的完成，权重 \\( w(y) \\) 为 `desirable_weight` ，对于不期望的完成，权重 `undesirable_weight` ，用于抵消期望和不期望的示例数量之间的不平衡。

#### 损失类型

| `loss_type=` |描述 |
| --- | --- |
| `"kto"`（默认）| [KTO](https://huggingface.co/papers/2402.01306) 论文中的 KTO 损失。基于 Kahneman-Tversky 前景理论的人类感知损失 (HALO)，使用估计的 KL 散度项作为参考点，最大化所需完成的效用并最小化不需要的完成的效用。 |
| `"apo_zero_unpaired"` | [APO](https://huggingface.co/papers/2408.06266) 论文中 APO 零损失的未配对变体。它增加了理想完成的可能性并降低了不需要的完成的可能性，而无需估计 KL 散度项。当您认为理想的完成效果优于模型的默认输出时，请使用此损失。 |

## 记录的指标在培训和评估时，我们记录以下指标：

- `global_step`：迄今为止采取的优化器步骤总数。
- `epoch`：当前纪元数，基于数据集迭代。
- `num_tokens`：迄今为止处理的令牌总数。
- `loss`：当前记录间隔内的平均 KTO 损失。
- `entropy`：模型预测的令牌分布在非屏蔽令牌上的平均熵。
- `aux_loss`：混合专家模型的负载平衡辅助损失，在按`router_aux_loss_coef`缩放并添加到损失之前。仅当模型是 MoE 模型且 `router_aux_loss_coef` 非零时才记录。
- `kl`：策略和参考模型之间的平均估计KL散度，用作KTO损失中的参考点。
- `learning_rate`：当前学习率，如果使用调度器，则可能会动态变化。
- `grad_norm`：梯度的 L2 范数，在梯度裁剪之前计算。
- `logits/chosen`：模型为所选（所需）完成中的标记分配的平均 logit 值。
- `logits/rejected`：模型分配给被拒绝（不需要的）完成中的标记的平均 logit 值。- `logps/chosen`：模型分配给所选（所需）完成中的标记的平均对数概率。
- `logps/rejected`：模型分配给被拒绝（不需要的）完成中的标记的平均对数概率。
- `rewards/chosen`：为所选（期望的）完成计算的平均隐式奖励，计算方式为 \\( \beta \log \frac{\pi_{\theta}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} \\)。
- `rewards/rejected`：针对被拒绝（不需要的）完成计算的平均隐式奖励，计算方式为 \\( \beta \log \frac{\pi_{\theta}(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)} \\)。
- `rewards/margins`：选择和拒绝完成之间的平均隐性奖励差额。

## 定制

### 兼容性和约束

当前 [KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer) 实现中有意限制了一些参数组合：- 不支持针对 `lm_head` 的 PEFT 适配器（请改用 `modules_to_save=["lm_head"]`）。
- 使用不保留独立 `ref_model` 的 PEFT 模型进行训练时，不支持`sync_ref_model=True`。
- `sync_ref_model=True` 不能与`precompute_ref_log_probs=True` 组合使用。
- `IterableDataset`（训练或评估）或视觉数据集不支持`precompute_ref_log_probs=True`。
- 估计 KL 散度项的损失类型（除了`"apo_zero_unpaired"`）需要`train_sampling_strategy="sequential"` 并且每个设备的训练批量大小大于 1。

### 模型初始化

您可以直接将`from_pretrained()`方法的kwargs传递给[KTOConfig](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOConfig)。例如，如果您想以不同的精度加载模型，类似于

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2-0.5B-Instruct", dtype=torch.bfloat16)
```

您可以通过将 `model_init_kwargs={"dtype": torch.bfloat16}` 参数传递给 [KTOConfig](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOConfig) 来实现。

```python
from trl import KTOConfig

training_args = KTOConfig(
    model_init_kwargs={"dtype": torch.bfloat16},
)
```

请注意，支持 `from_pretrained()` 的所有关键字参数。

### 使用 PEFT 训练适配器

我们支持与🤗 PEFT 库紧密集成，允许任何用户方便地训练适配器并在 Hub 上共享它们，而不是训练整个模型。

```python
from datasets import load_dataset
from trl import KTOTrainer
from peft import LoraConfig

dataset = load_dataset("trl-lib/kto-mix-14k", split="train")

trainer = KTOTrainer(
    "Qwen/Qwen2-0.5B-Instruct",
    train_dataset=dataset,
    peft_config=LoraConfig(),
)

trainer.train()
```

您还可以继续训练您的[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)。为此，首先在 [KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer) 之外加载一个 `PeftModel` 并将其直接传递给训练器，而不传递 `peft_config` 参数。> [!提示]
> 在训练适配器时，您通常使用比完全微调更高的学习率，因为只学习新参数。

## 使用 KTO 调用工具

[KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer)完全支持具有_工具调用_功能的微调模型。在这种情况下，每个数据集示例应包括：

- 对话消息（提示和完成），包括任何工具调用（`tool_calls`）和工具响应（`tool`角色消息）
- `tools` 列中的可用工具列表，通常以 JSON 模式提供

有关预期数据集结构的详细信息，请参阅 [Dataset Format — Tool Calling](dataset_formats#tool-calling) 部分。

## 训练视觉语言模型

[KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer)完全支持训练视觉语言模型（VLM）。要训​​练 VLM，请提供具有 `image` 列（每个样本单个图像）或 `images` 列（每个样本图像列表）的数据集。有关预期数据集结构的更多信息，请参阅 [Dataset Format — Vision Dataset](dataset_formats#vision-dataset) 部分。

```python
from trl import KTOConfig, KTOTrainer
from datasets import load_dataset

trainer = KTOTrainer(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    args=KTOConfig(max_length=None),
    train_dataset=load_dataset("trl-internal-testing/zen-image", "conversational_unpaired_preference", split="train"),
)
trainer.train()
```> [!提示]
> 对于 VLM，截断可能会删除图像标记，从而导致训练期间出现错误。为了避免这种情况，请在[KTOConfig](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOConfig)中设置`max_length=None`。这使得模型能够处理完整的序列长度，而无需截断图像标记。
>
> ```python
> KTOConfig(max_length=None, ...)
> ```
>
> 仅当您已验证截断不会删除整个数据集的图像标记时，才使用`max_length`。

## 示例脚本

我们提供了一个示例脚本来使用 KTO 方法训练模型。该脚本可在 [⟦T84⟧](https://github.com/huggingface/trl/blob/main/trl/scripts/kto.py) 中找到

要使用 [UltraFeedback dataset](https://huggingface.co/datasets/trl-lib/kto-mix-14k) 上的 [Qwen2 0.5B model](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct) 测试 KTO 脚本，请运行以下命令：

```bash
torchrun --nproc_per_node 8 trl/scripts/kto.py \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/kto-mix-14k \
    --num_train_epochs 1 \
    --output_dir Qwen2-0.5B-KTO
```

## 使用技巧

### 对于混合专家模型：启用辅助损失

如果负载在专家之间平均分配，MOE 的效率最高。  
为了确保我们在偏好调整期间以类似的方式训练 MOE，将负载均衡器的辅助损失添加到最终损失中是有益的。

通过在模型配置中设置`output_router_logits=True`（例如[MixtralConfig](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/mixtral#transformers.MixtralConfig)）来启用此选项。  
要缩放辅助损失对总损失的贡献程度，请在模型配置中使用超参数`router_aux_loss_coef=...`（默认值：`0.001`）。

### 批量大小建议使用至少为 4 的每步批量大小，以及 16 到 128 之间的有效批量大小。即使您的有效批量大小很大，如果您的每步批量大小很差，那么 KTO 中的 KL 估计也会很差。

### 学习率建议

`beta` 的每个选择都有一个在学习性能下降之前可以容忍的最大学习率。对于默认设置`beta = 0.1`，大多数模型的学习率通常不应超过`1e-6`。随着`beta`的减小，学习率也应该相应减小。一般来说，我们强烈建议将学习率保持在`5e-7`和`5e-6`之间。即使数据集很小，我们也建议不要使用超出此范围的学习率。相反，选择更多的纪元以获得更好的结果。

### 数据不平衡

[KTOConfig](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOConfig) 的 `desirable_weight` 和 `undesirable_weight` 指的是期望/正例和不良/负例损失的权重。
默认情况下，它们均为 1。但是，如果其中一种或另一种较多，则应增加不太常见的类型的权重，使 (`desirable_weight` \\(\times\\) 正数数量) 与 (`undesirable_weight` \\(\times\\) 负数数量) 的比率在 1:1 到 4:3 范围内。## KTOTrainer[[trl.KTOTrainer]]

#### trl.KTOTrainer[[trl.KTOTrainer]]

```python
trl.KTOTrainer(model: str | PreTrainedModel | PeftModel, ref_model: transformers.modeling_utils.PreTrainedModel | None = None, args: trl.trainer.kto_config.KTOConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | datasets.dataset_dict.DatasetDict | datasets.dataset_dict.IterableDatasetDict | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/kto_trainer.py#L493)

**参数：**

model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel) or [PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) : 要训练的模型。可以是： - 字符串，即 Huggingface.co 上模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用`<ModelArchitecture>.from_pretrained`（其中`<ModelArchitecture>`源自模型配置）以及`args.model_init_kwargs`中的关键字参数加载模型。如果`args.model_init_kwargs`中未指定`dtype`，则默认为`float32`。这与 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.from_pretrained) 不同，其中（自 Transformers v5 起）dtype 是从模型配置推断的。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象。仅支持因果语言模型。 - 一个[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)对象。仅支持因果语言模型。

ref_model ([PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel), *可选*) ：用于计算参考日志概率的参考模型。  - 如果提供，则直接使用该模型作为参考策略。它不可能是[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)。 - 如果`None`，训练器将自动使用`model`对应的初始策略，即KTO训练开始前的模型状态。args（[KTOConfig](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

data_collat​​or (`DataCollator`, *可选*) ：用于从已处理的`train_dataset`或`eval_dataset`的元素列表中形成批次的函数。如果模型是语言模型，则默认为 `DataCollatorForUnpairedPreference`；如果模型是视觉语言模型，则默认为 `DataCollatorForVisionUnpairedPreference`。自定义整理器必须在填充之前截断序列；训练器不应用整理后截断。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。本训练器支持[unpaired preference](#unpaired-preference)型号。示例的格式可以是： - [Standard](dataset_formats#standard)：每个示例都包含纯文本。 - [Conversational](dataset_formats#conversational)：每个样本都包含结构化消息（例如角色和内容）。  当`train_dataset`是[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)（例如流数据集）时，`max_steps`必须在训练参数中设置，因为它的长度无法推断，并且需要训练步骤的总数来限制训练循环并配置学习率调度器。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset), [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict), [IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 或 `dict[str, Dataset | IterableDataset]`, *可选*) ：用于评估的数据集。它必须满足与`train_dataset`相同的要求。处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。填充边必须设置为“左”。如果`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)的模型名称加载处理类。必须设置填充令牌`tokenizer.pad_token`。如果处理类没有设置填充标记，则将使用`tokenizer.eos_token`作为默认值。

compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：将用于在评估时计算指标的函数。必须采用 [EvalPrediction](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.EvalPrediction) 并返回度量值的字典字符串。当传递 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 并将 `batch_eval_metrics` 设置为 `True` 时，您的 `compute_metrics` 函数必须采用布尔值 `compute_result` 参数。这将在最后一个 eval 批次之后触发，以表明该函数需要计算并返回全局汇总统计信息，而不是累积批次级别的统计信息。它收到的 logits 通过额外的前向传递重新计算。这已被弃用，并将在 v2.0.0 中删除。

回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的 `AdamW` 实例以及由 [get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup) 给出的由 `args` 控制的调度程序。

quantization_config（[BitsAndBytesConfig](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/quantization#transformers.BitsAndBytesConfig)，*可选*）：从模型标识符加载模型时使用的量化配置。与`peft_config`结合进行QLoRA训练。如果模型已实例化，则忽略。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。

Kahneman-Tversky Optimization (KTO) 方法的训练器。该算法最初在论文[KTO:
Model Alignment as Prospect Theoretic Optimization](https://huggingface.co/papers/2402.01306)中提出。这个类是一个
围绕 [Trainer](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer) 类进行包装并继承其所有属性和方法。

示例：

```python
>>> from trl import KTOTrainer
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/kto-mix-14k", split="train")

>>> trainer = KTOTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     train_dataset=dataset,
... )
>>> trainer.train()
```

#### 火车[[trl.KTOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.KTOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.KTOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## KTOConfig[[trl.KTOConfig]]

#### trl.KTOConfig[[trl.KTOConfig]]

```python
trl.KTOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'sequential', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, disable_dropout: bool = True, dataset_num_proc: int | None = None, max_length: int | None = 1024, pad_to_multiple_of: int | str | None = 'auto', precompute_ref_log_probs: bool = False, precompute_ref_batch_size: int | None = None, loss_type: str = 'kto', beta: float = 0.1, desirable_weight: float = 1.0, undesirable_weight: float = 1.0, activation_offloading: bool = False, sync_ref_model: bool = False, ref_model_mixup_alpha: float = 0.6, ref_model_sync_steps: int = 512)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/kto_config.py#L24)

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，当[KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer)的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)。router_aux_loss_coef（`float`，*可选*）：混合专家（MoE）模型的负载平衡辅助损失系数，添加到具有此权重的训练损失中。如果未设置，则使用模型配置声明的值。设置为`0.0`以禁用它。与非 MoE 型号一起使用时失败。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型和参考模型中的dropout。

**控制数据预处理的参数：**

dataset_num_proc (`int`, *可选*) ：用于处理数据集的进程数。

max_length（`int`或`None`，*可选*，默认为`1024`）：标记化序列的最大长度。长度超过`max_length`的序列将从右侧截断。如果`None`，则不应用截断。

pad_to_multiple_of（`int`或`str`，*可选*，默认为`"auto"`）：如果设置，序列将被填充到该值的倍数。在 Neuron (AWS Trainium) 上，`"auto"` 填充为 128 的倍数，每个输入形状编译一次，并在计算能力 9.x 或 10.x（H100、B200）的 NVIDIA GPU 上进行 SDPA 关注，其中 cuDNN 在主机内存中保留每个输入形状的图形。它不会填充到其他地方。precompute_ref_log_probs (`bool`，*可选*，默认为`False`)：是否在训练前预先计算整个训练数据集的参考模型对数概率。这可以在训练期间节省内存，因为参考模型不需要保存在内存中。

precompute_ref_batch_size (`int`, *可选*) ：预计算参考模型日志概率时使用的批量大小。可以将其设置为高于训练批量大小以加快预处理速度。如果`None`，则默认使用`per_device_train_batch_size`进行训练，使用`per_device_eval_batch_size`进行评估。

**控制训练的参数：**

loss_type (`str`，*可选*，默认为`"kto"`)：要使用的损失类型。可能的值有： - `"kto"`：[KTO](https://huggingface.co/papers/2402.01306) 论文中的 KTO 损失。 - `"apo_zero_unpaired"`：来自[APO](https://huggingface.co/papers/2408.06266)论文的APO零损失的未配对变体。 

beta (`float`，*可选*，默认为`0.1`)：控制与参考模型偏差的参数。 β 越高意味着与参考模型的偏差越小。

desired_weight（`float`，*可选*，默认为`1.0`）：通过此因子权衡期望损失，以应对期望和不期望对的数量不等。undesirable_weight (`float`，*可选*，默认为 `1.0`) ：通过此因子权衡不需要的损失，以应对所需和不需要的对数量不等。

activation_offloading (`bool`，*可选*，默认为`False`)：是否将激活卸载到CPU。

sync_ref_model（`bool`，*可选*，默认为`False`）：是否每隔`ref_model_sync_steps`步将参考模型与活动模型同步，使用`ref_model_mixup_alpha`参数。这种同步源自[TR-DPO](https://huggingface.co/papers/2404.09656)论文。 `sync_ref_model=True` 尚不兼容 PEFT 或 `precompute_ref_log_probs=True`。

ref_model_mixup_alpha (`float`，*可选*，默认为`0.6`)：TR-DPO论文中的α参数，它控制更新期间当前策略和先前参考策略之间的混合。参考策略根据等式更新：`π_ref = α * π_θ + (1 - α) * π_ref_prev`。要使用此参数，必须设置`sync_ref_model=True`。

ref_model_sync_steps（`int`，*可选*，默认为`512`）：[TR-DPO](https://huggingface.co/papers/2404.09656)论文中的τ参数，决定当前策略与参考策略同步的频率。要使用此参数，必须设置`sync_ref_model=True`。

[KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer) 的配置类。此类仅包含特定于 KTO 训练的参数。有关训练参数的完整列表，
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
> - `train_sampling_strategy`：默认为`"sequential"`，而不是`"random"`。损失类型
> 估计 KL 散度项（除了 `"apo_zero_unpaired"` 之外的所有项）需要顺序
> 采样，因为每个示例的 KL 补全都是针对其邻居预先计算的
> 固定订单批次；任何其他策略都会破坏这种配对。

### 奖励
https://huggingface.co/docs/trl/v1.20.0/reward_trainer.md

# 奖励建模

[⟦T367⟧](https://huggingface.co/models?other=reward-trainer,trl)

## 概述

TRL 支持结果监督奖励建模 (ORM) 训练器来训练奖励模型。

这个训练后的方法是[Younes Belkada](https://huggingface.co/ybelkada)贡献的。## 快速开始

此示例演示了如何使用 TRL 的 [RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer) 训练奖励模型。我们在大规模、细粒度、多样化偏好数据集[UltraFeedback dataset](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)上训练[Qwen 3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)模型。

```python
from trl import RewardTrainer
from datasets import load_dataset

trainer = RewardTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"),
)
trainer.train()
```

[https://trl-lib-trackio.hf.space/?project=trl-documentation&metrics=train*&sidebar=hidden&runs=reward_qwen3-0.6B_ultrafeedback2](https://trl-lib-trackio.hf.space/?project=trl-documentation&metrics=train*&sidebar=hidden&runs=reward_qwen3-0.6B_ultrafeedback2)

## 预期的数据集类型和格式

[RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer)支持[preference](dataset_formats#preference)数据集类型（隐式和显式提示）。 [RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer) 与 [standard](dataset_formats#standard) 和 [conversational](dataset_formats#conversational) 数据集格式兼容。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。

```python
# Standard preference (implicit prompt)
{"chosen": "The sky is blue.",
 "rejected": "The sky is green."}

# Conversational preference (implicit prompt)
{"chosen": [{"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "It is blue."}],
 "rejected": [{"role": "user", "content": "What color is the sky?"},
              {"role": "assistant", "content": "It is green."}]}

# Standard preference (explicit prompt)
{"prompt": "The sky is",
 "chosen": " blue.",
 "rejected": " green."}

# Conversational preference (explicit prompt)
{"prompt": [{"role": "user", "content": "What color is the sky?"}],
 "chosen": [{"role": "assistant", "content": "It is blue."}],
 "rejected": [{"role": "assistant", "content": "It is green."}]}
```

如果您的数据集不是这些格式之一，您可以对其进行预处理以将其转换为预期格式。以下是 [lmarena-ai/arena-human-preference-55k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-55k) 数据集的示例：

```python
from datasets import load_dataset
import json

dataset = load_dataset("lmarena-ai/arena-human-preference-55k")

# Filter out ties
dataset = dataset.filter(lambda example: example["winner_tie"] == 0)

# Create 'chosen' and 'rejected' fields based on the winner column
def response_a_b_to_chosen_rejected(example):
    if example["winner_model_a"] == 1:
        example["chosen"] = example["response_a"]
        example["rejected"] = example["response_b"]
    else:
        example["chosen"] = example["response_b"]
        example["rejected"] = example["response_a"]
    return example

dataset = dataset.map(response_a_b_to_chosen_rejected)

# Convert to conversational format
def make_conversation(example):
    prompt = json.loads(example["prompt"])[0]  # '["What color is the sky?"]' -> "What color is the sky?"
    chosen = json.loads(example["chosen"])[0]
    rejected = json.loads(example["rejected"])[0]
    return {
        "chosen": [{"role": "user", "content": prompt}, {"role": "assistant", "content": chosen}],
        "rejected": [{"role": "user", "content": prompt}, {"role": "assistant", "content": rejected}],
    }


dataset = dataset.map(make_conversation)

# Keep only necessary columns
dataset = dataset.select_columns(["chosen", "rejected"])

print(next(iter(dataset["train"])))
```

```json
{
    "chosen": [
        {"role": "user", "content": "Is it morally right to try to have a certain percentage of females on managerial positions?"},
        {"role": "assistant", "content": "The question of whether it is morally right to aim for a certain percentage of females..."},
    ],
    "rejected": [
        {"role": "user", "content": "Is it morally right to try to have a certain percentage of females on managerial positions?"},
        {"role": "assistant", "content": "As an AI, I don't have personal beliefs or opinions. However, ..."},
    ],
}
```

## 深入探讨训练方法

奖励模型 (RM) 通常使用监督学习对包含首选和非首选响应对的数据集进行训练。目标是学习一个为首选响应分配更高分数的函数，使模型能够根据偏好对输出进行排名。

本节详细介绍了奖励建模在实践中的工作原理，涵盖关键步骤：**预处理**和**损失计算**。

### 预处理和标记化在训练期间，每个示例都应包含 **chosen** 和 **rejected** 字段。有关预期格式的更多详细信息，请参阅[Dataset formats - Preference](dataset_formats#preference)。
[RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer) 使用模型的分词器对每个输入进行分词。如果单独提供提示和完成（选择和拒绝）（显式提示情况），则它们会在标记化之前连接起来。

### 计算损失

设 \\( x \\) 为输入序列（提示）， \\( y^+ \\) 和 \\( y^- \\) 分别为选择和拒绝的序列。在 Bradley-Terry 模型 ([Bradley & Terry, 1952](https://www.jstor.org/stable/2334029)) 下，给定奖励函数 \\( r \\) 时 \\( y^+ \\) 优于 \\( y^- \\) 的概率为 \\( p(y^+ ≻ y^- |x) = \sigma(r(x, y^+)−r(x, y^-)) \\)，其中 \\( σ \\)是 sigmoid 函数。

奖励模型 \\( r_\theta(x, y) \\) 经过训练，可以为首选响应 \\( y^+ \\) 分配比非首选响应 \\( y^- \\) 更高的分数。然后将损失定义为观察到的偏好的负对数似然：

$$
\mathcal{L}(\theta) = - \mathbb{E}_{(x,y^+,y^-) \sim \mathcal{D}} \left[ \log \sigma(r_\theta(x, y^+) - r_\theta(x, y^-)) \right]。
$$> [!提示]
> Bradley-Terry 模型是不确定的，这意味着向所有奖励添加常数不会改变偏好概率。为了解决这个问题，[Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking](https://huggingface.co/papers/2312.09244)建议添加一个辅助损失项，鼓励奖励以零为中心。这是由[RewardConfig](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardConfig)中的`center_rewards_coefficient`参数控制的。推荐值为`1e-2`。

## 记录的指标

在培训和评估时，我们记录以下指标：

- `global_step`：迄今为止采取的优化器步骤总数。
- `epoch`：当前纪元数，基于数据集迭代。
- `num_tokens`：到目前为止已处理的令牌总数。
- `loss`：最后一个记录间隔的平均损失。
- `accuracy`：在最后一个记录间隔内平均正确预测的比例（即，模型为所选响应分配的分数高于被拒绝的响应的分数）。
- `min_reward`：模型分配的最低奖励分数。该值是记录间隔内的平均值。
- `mean_reward`：模型在最后一个记录间隔内分配的平均奖励分数。
- `max_reward`：模型分配的最大奖励分数。该值是记录间隔内的平均值。- `margin`：最后一个记录间隔的平均利润（选择和拒绝的奖励之间的差异）。
- `learning_rate`：当前学习率，如果使用调度器，则可能会动态变化。
- `grad_norm`：梯度的 L2 范数，在梯度裁剪之前计算。

## 定制

### 模型初始化

您可以直接将`from_pretrained()`方法的kwargs传递给[RewardConfig](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardConfig)。例如，如果您想以不同的精度加载模型，类似于

```python
model = AutoModelForSequenceClassification.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
```

您可以通过将 `model_init_kwargs={"dtype": torch.bfloat16}` 参数传递给 [RewardConfig](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardConfig) 来实现。

```python
from trl import RewardConfig

training_args = RewardConfig(
    model_init_kwargs={"dtype": torch.bfloat16},
)
```

请注意，支持 `from_pretrained()` 的所有关键字参数，但 `num_labels` 除外，它会自动设置为 1。

### 使用 PEFT 训练适配器

我们支持与🤗 PEFT 库紧密集成，允许任何用户方便地训练适配器并在 Hub 上共享它们，而不是训练整个模型。

```python
from datasets import load_dataset
from trl import RewardTrainer
from peft import LoraConfig

dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

trainer = RewardTrainer(
    "Qwen/Qwen3-4B",
    train_dataset=dataset,
    peft_config=LoraConfig(modules_to_save=["score"])  # important to include the score head when base model is not a sequence classification model
)

trainer.train()
trainer.save_model("Qwen3-4B-Reward-LoRA")
```

您还可以继续训练您的[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)。为此，首先在 [RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer) 外部加载一个 `PeftModel` 并将其直接传递给训练器，而不传递 `peft_config` 参数。

```python
from datasets import load_dataset
from trl import RewardTrainer
from peft import AutoPeftModelForSequenceClassification

model = AutoPeftModelForSequenceClassification.from_pretrained("Qwen3-4B-Reward-LoRA", num_labels=1, is_trainable=True)
dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

trainer = RewardTrainer(
    model=model,
    train_dataset=dataset,
)

trainer.train()
```

> [!提示]
> 训练适配器时，通常使用较高的学习率 (≈1e-3)，因为只学习新参数。
>
> ```python
> RewardConfig(learning_rate=1e-3, ...)
> ```## 带奖励建模的工具调用

[RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer)完全支持具有_工具调用_功能的微调模型。在这种情况下，每个数据集示例应包括：

- 对话消息，包括任何工具调用（`tool_calls`）和工具响应（`tool`角色消息）
- `tools` 列中的可用工具列表，通常以 JSON 模式提供

有关预期数据集结构的详细信息，请参阅 [Dataset Format — Tool Calling](dataset_formats#tool-calling) 部分。

## RewardTrainer[[trl.RewardTrainer]]

#### trl.RewardTrainer[[trl.RewardTrainer]]

```python
trl.RewardTrainer(model: str | PreTrainedModel | PeftModel, args: trl.trainer.reward_config.RewardConfig | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | datasets.dataset_dict.DatasetDict | datasets.dataset_dict.IterableDatasetDict | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, typing.Any]] | None = None, preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/reward_trainer.py#L237)

**参数：**

model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel) or [PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) : 要训练的模型。可以是： - 字符串，即在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用 `AutoModelForSequenceClassification.from_pretrained` 以及 `args.model_init_kwargs` 中的关键字参数加载模型。如果`args.model_init_kwargs`中未指定`dtype`，则默认为`float32`。这与 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.from_pretrained) 不同，其中（自 Transformers v5 起）dtype 是从模型配置推断的。 - 序列分类[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象。 - 序列分类[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)对象。args（[RewardConfig](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

data_collat​​or (`DataCollator`, *可选*) ：用于从已处理的`train_dataset`或`eval_dataset`的元素列表中形成批次的函数。默认为`DataCollatorForPreference`。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。该训练器支持[preference](#preference)类型（隐式提示和显式提示）。示例的格式可以是： - [Standard](dataset_formats#standard)：每个示例都包含纯文本。 - [Conversational](dataset_formats#conversational)：每个样本都包含结构化消息（例如角色和内容）。  训练器还支持已处理的数据集（标记化），只要它们包含 `chosen_ids` 和 `rejected_ids` 字段。  当`train_dataset`是[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)（例如流数据集）时，`max_steps`必须在训练参数中设置，因为它的长度无法推断，并且需要训练步骤的总数来限制训练循环并配置学习率调度器。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset), [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict), [IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 或 `dict[str, Dataset | IterableDataset]`, *可选*) ：用于评估的数据集。它必须满足与`train_dataset`相同的要求。processing_class ([PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase), *可选*) ：用于处理数据的分词器。如果是`None`，则分词器会从带有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)的模型名称加载。必须设置填充令牌`processing_class.pad_token`。如果处理类没有设置填充标记，则将使用`processing_class.eos_token`作为默认值。

compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：将用于在评估时计算指标的函数。必须采用 [EvalPrediction](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.EvalPrediction) 并返回度量值的字典字符串。当传递 [RewardConfig](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardConfig) 并将 `batch_eval_metrics` 设置为 `True` 时，您的 `compute_metrics` 函数必须采用布尔值 `compute_result` 参数。这将在最后一个 eval 批次之后触发，以表明该函数需要计算并返回全局汇总统计信息，而不是累积批次级别的统计信息。

回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的 `AdamW` 实例以及由 `args` 控制的 [get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup) 给出的调度程序。

Optimizer_cls_and_kwargs (`tuple[type[torch.optim.Optimizer], dict[str, Any]]`, *可选*) ：包含要使用的优化器类和关键字参数的元组。覆盖 `args` 中的 `optim` 和 `optim_args`。与 `optimizers` 参数不兼容。  与`optimizers`不同，此参数避免了在初始化 Trainer 之前将模型参数放置在正确的设备上的需要。

preprocess_logits_for_metrics (`Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`, *可选*) ：在每个评估步骤缓存 logits 之前对其进行预处理的函数。必须采用两个张量：logits 和标签，并在根据需要处理后返回 logits。该函数所做的修改将反映在`compute_metrics`收到的预测中。  请注意，如果数据集没有标签（第二个参数），则标签（第二个参数）将为 `None`。quantization_config（[BitsAndBytesConfig](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/quantization#transformers.BitsAndBytesConfig)，*可选*）：从模型标识符加载模型时使用的量化配置。与`peft_config`结合进行QLoRA训练。如果模型已实例化，或者 `quantization_config` 也已在 `args.model_init_kwargs` 中设置，则忽略。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。请注意，如果加载的模型是因果 LM，强烈建议在 PEFT 配置中设置`modules_to_save=["score"]`，以确保奖励头得到正确的训练。

结果监督奖励模型 (ORM) 的培训师。

该类是 [Trainer](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer) 类的包装器，并继承其所有属性和方法。

示例：

```python
>>> from trl import RewardTrainer
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

>>> trainer = RewardTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     train_dataset=dataset,
... )
>>> trainer.train()
```

#### 训练[[trl.RewardTrainer.train]]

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

#### save_model[[trl.RewardTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.RewardTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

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

## RewardConfig[[trl.RewardConfig]]

#### trl.RewardConfig[[trl.RewardConfig]]

```python
trl.RewardConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 0.0001, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, chat_template_path: str | None = None, disable_dropout: bool = True, dataset_num_proc: int | None = None, eos_token: str | None = None, max_length: int | None = 1024, pad_to_multiple_of: int | str | None = 'auto', center_rewards_coefficient: float | None = None, activation_offloading: bool = False, pad_token: str | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/reward_config.py#L25)

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForSequenceClassification.from_pretrained)的关键字参数，当[RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer)的`model`参数作为字符串提供时使用。加载分词器时也会使用 `revision` 值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForSequenceClassification.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)。chat_template_path (`str`, *可选*) ：如果指定，则设置模型的聊天模板。这可以是 tokenizer 的路径（本地目录或 Hugging Face Hub 模型），也可以是 Jinja 模板文件的直接路径。使用 Jinja 文件时，必须确保将模板中引用的任何特殊标记添加到标记生成器中，并相应地调整模型嵌入层的大小。

disable_dropout (`bool`, *可选*, 默认为`True`) : 是否禁用模型中的dropout。

**控制数据预处理的参数：**

dataset_num_proc (`int`, *可选*) ：用于处理数据集的进程数。

eos_token (`str`, *可选*) ：用于指示回合或序列结束的令牌。如果`None`，则默认为`processing_class.eos_token`。

max_length（`int`或`None`，*可选*，默认为`1024`）：标记化序列的最大长度。如果选择或拒绝的序列超过此值，则样本将被过滤掉。如果`None`，则不应用过滤。pad_to_multiple_of（`int`或`str`，*可选*，默认为`"auto"`）：如果设置，序列将被填充到该值的倍数。在 Neuron (AWS Trainium) 上，`"auto"` 填充为 128 的倍数，每个输入形状编译一次，并在计算能力 9.x 或 10.x（H100、B200）的 NVIDIA GPU 上进行 SDPA 关注，其中 cuDNN 在主机内存中保留每个输入形状的图形。它不会填充到其他地方。

**控制训练的参数：**

center_rewards_coefficient (`float`, *可选*) ：激励奖励模型输出均值零奖励的系数（由[this paper](https://huggingface.co/papers/2312.09244)提出，等式2）。推荐值：`0.01`。

activation_offloading（`bool`，*可选*，默认为`False`）：是否将激活卸载到CPU。

**不推荐使用的参数：**

pad_token ：参数 `pad_token` 已弃用，并将在 v2.0.0 中删除。直接设置`tokenizer.pad_token`并将其作为`processing_class`传递给训练器。  

[RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer)的配置类。

此类仅包含特定于奖励训练的参数。获取完整的培训列表
参数请参考[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)文档。请注意，此中的默认值
类可能与 [TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments) 中的类不同。使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以将这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在上指定的参数
命令行。

> [!注意]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-4`，而不是`5e-5`。

### 罗洛
https://huggingface.co/docs/trl/v1.20.0/rloo_trainer.md