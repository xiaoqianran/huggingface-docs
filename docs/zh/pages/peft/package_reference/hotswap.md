<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 热插拔适配器

热插拔适配器的想法如下：我们已经可以加载多个适配器，例如同时使用两个 LoRA。但有时，我们希望加载一个 LoRA，然后将其权重替换为另一个适配器的 LoRA 权重。现在可以使用 `hotswap_adapter` 功能。

一般来说，这应该比删除一个适配器并将适配器加载到其位置更快，这将是如何在不进行热插拔的情况下实现相同的最终结果。热交换的另一个优点是，如果 PEFT 模型已经使用 `torch.compile` 编译，它可以防止重新编译。这可以节省很多时间。

## 没有 `torch.compile` 的示例

```python
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
from peft.utils.hotswap import hotswap_adapter

model_id = ...
inputs = ...
device = ...
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

# load lora 0
model = PeftModel.from_pretrained(model, <path-adapter-0>)
with torch.inference_mode():
    output_adapter_0 = model(inputs)

# replace the "default" lora adapter with the new one
hotswap_adapter(model, <path-adapter-1>, adapter_name="default", torch_device=device)
with torch.inference_mode():
    output_adapter_1 = model(inputs).logits
```

## `torch.compile` 的示例

```python
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel
from peft.utils.hotswap import hotswap_adapter, prepare_model_for_compiled_hotswap

model_id = ...
inputs = ...
device = ...
max_rank = ...  # maximum rank among all LoRA adapters that will be used
model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

# load lora 0
model = PeftModel.from_pretrained(model, <path-adapter-0>)
# Prepare the model to allow hotswapping even if ranks/scalings of 2nd adapter differ.
# You can skip this step if all ranks and scalings are identical.
prepare_model_for_compiled_hotswap(model, target_rank=max_rank)
model = torch.compile(model)
with torch.inference_mode():
    output_adapter_0 = model(inputs)

# replace the "default" lora adapter with the new one
hotswap_adapter(model, <path-adapter-1>, adapter_name="default", torch_device=device)
with torch.inference_mode():
    output_adapter_1 = model(inputs).logits
```

请注意，如果您想热交换通过`target_parameters`添加的权重，即直接针对`nn.Parameter`，则无法防止重新编译和/或图形中断。因此，建议避免将`target_parameters`与编译模型和热插拔一起使用。

## 从虚拟适配器开始如果您的适配器没有针对其他适配器所需的每个层，请使用 [helpers.create_dummy_lora_config()](/docs/peft/v0.22.0/en/package_reference/helpers#peft.helpers.create_dummy_lora_config) 准备一个虚拟适配器。它的初始贡献为零，因此您可以在加载经过训练的适配器权重之前提供基本模型行为。助手仅检查配置；它不加载基本模型或适配器重量。

```python
import torch
from transformers import AutoModelForCausalLM
from peft import PeftConfig, get_peft_model
from peft.helpers import create_dummy_lora_config
from peft.utils.hotswap import hotswap_adapter, prepare_model_for_compiled_hotswap

adapter_paths = ["path-to-adapter0", "path-to-adapter1"]
configs = [PeftConfig.from_pretrained(path) for path in adapter_paths]
dummy_config = create_dummy_lora_config(configs)
print("New combined LoraConfig:")
print(dummy_config.to_dict())

base_model = AutoModelForCausalLM.from_pretrained(model_id).to(device)
model = get_peft_model(base_model, dummy_config).eval()
# Ranks are already large enough; preparation also makes scalings safe to change after compilation.
prepare_model_for_compiled_hotswap(model)
model = torch.compile(model)

with torch.inference_mode():
    base_output = model(**inputs)

for path in adapter_paths:
    hotswap_adapter(model, path, adapter_name="default", torch_device=device)
    with torch.inference_mode():
        adapted_output = model(**inputs)
```

虚拟配置采用 `target_modules` 与所有 `r` 和 `rank_pattern` 值的最大值的并集。它删除了 `exclude_modules`、`layers_to_transform` 和 `layers_pattern` 以覆盖所有适配器。这可以比目标层的精确联合保留更多的适配器内存。热插拔期间，传入适配器中缺少的模块将被清零。在初始推理期间保持虚拟适配器处于活动状态；禁用它会更改转发路径，并可能在再次启用时触发重新编译。帮助器需要非空的、显式的目标模块列表或集。不支持字符串目标，包括正则表达式和`"all-linear"`，以及自动推断的目标。它支持标准 LoRA 和 rsLoRA，并具有兼容的热插拔设置（包括匹配 dropout、rsLoRA 和 alpha 模式设置）。变体、额外保存的模块、经过训练的偏差/令牌、直接参数目标和基础权重更改初始化都被拒绝。所有适配器必须使用相同的基本重量。配置检查无法验证模型的实际图层类型；编译热插拔的现有限制仍然适用。对于分组卷积，在创建模型之前可能需要将最大等级增加到所有目标组计数的倍数。

从 PEFT 结账中，您还可以使用以下命令保存配置：

```bash
python scripts/create-dummy-lora-for-hotswap.py path-to-adapter0 path-to-adapter1 --output-dir dummy-lora
```

适配器参数接受本地目录或 Hugging Face Hub 存储库 ID。默认输出目录是`dummy-lora`。该脚本仅写入`adapter_config.json`，而不是适配器检查点。使用`LoraConfig.from_pretrained("dummy-lora")`加载它，将其传递给`get_peft_model`，并按上述方法准备模型。 `PeftModel.from_pretrained` 无法加载此目录，因为它没有适配器权重。如果您还需要假重，请致电`model.save_pretrained`。

## 注意事项热插拔适用于变压器模型和扩散器模型。但是，有一些注意事项：

- 目前，仅正确支持 LoRA。
- 它仅适用于相同的 PEFT 方法，因此不能交换 LoRA 和 LoHa 等。
- 正在换入的适配器必须面向与前一个适配器相同的层或这些层的子集。它无法定位新层。因此，如果可能，请从针对大多数层的适配器开始。
- 创建虚拟 LoRA 配置需要 `target_parameters` 为字符串列表，不支持正则表达式。 `LoraConfig`的一些其他参数也不支持；如果找到它们，则会引发错误。当仅针对具有`layers_to_transform`和`layers_pattern`的某些层索引时，不会尝试找到最小可能的重叠，相反，虚拟LoRA将被过度配置。对于通过`exclude_modules`排除的模块也是如此。

## API[[peft.utils.hotswap.hotswap_adapter]]

#### peft.utils.hotswap.hotswap_adapter[[peft.utils.hotswap.hotswap_adapter]]

```python
peft.utils.hotswap.hotswap_adapter(model: torch.nn.Module, model_name_or_path: str, adapter_name: str, torch_device: Optional[str] = None, **kwargs)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/hotswap.py#L632)

**参数：**

model ([~PeftModel](/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) ：带有加载适配器的 PEFT 模型。

model_name_or_path (`str`) ：从中加载新适配器的模型的名称或路径。adapter_name (`str`) ：要交换的适配器的名称，例如`"default"`。交换后名称将保持不变。

torch_device ：（`str`，*可选*，默认为 None）：要加载新适配器的设备。

- ****kwargs** (`optional`) ：用于加载配置和权重的附加关键字参数。

用新适配器数据替换旧适配器数据，保持其余部分不变。

目前仅支持 LoRA。

当您想要用新适配器替换已加载的适配器时，此功能非常有用。适配器名称将
保持不变，但权重和其他参数将被交换。

如果适配器不兼容，例如针对不同的图层或具有不同的 alpha 值，将会出现错误
被提高。

示例：

```py
>>> import torch
>>> from transformers import AutoModelForCausalLM
>>> from peft import PeftModel
>>> from peft.utils.hotswap import hotswap_adapter

>>> model_id = ...
>>> inputs = ...
>>> device = ...
>>> model = AutoModelForCausalLM.from_pretrained(model_id).to(device)

>>> # load lora 0
>>> model = PeftModel.from_pretrained(model, "path-adapter-0")
>>> model = torch.compile(model)  # optionally compile the model
>>> with torch.inference_mode():
...     output_adapter_0 = model(inputs)

>>> # replace the "default" lora adapter with the new one
>>> hotswap_adapter(model, "path-adapter-1", adapter_name="default", torch_device=device)
>>> with torch.inference_mode():
...     output_adapter_1 = model(inputs).logits
```

#### peft.utils.hotswap.hotswap_adapter_from_state_dict[[peft.utils.hotswap.hotswap_adapter_from_state_dict]]

```python
peft.utils.hotswap.hotswap_adapter_from_state_dict(model: torch.nn.Module, state_dict: dict[str, torch.Tensor], adapter_name: str, config: LoraConfig, parameter_prefix: str = 'lora_')
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/utils/hotswap.py#L426)

**参数：**

model (`nn.Module`) ：已加载适配器的模型。

state_dict (`dict[str, torch.Tensor]`) ：新适配器的状态字典，需要兼容（针对相同的模块等）。

adapter_name (`str`) ：应该热插拔的适配器的名称，例如`"default"`。交换后名称将保持不变。config (`LoraConfig`) ：LoRA 适配器的配置。这用于确定适配器的缩放和等级。

parameter_prefix（`str`，*可选*，默认为`"lora_"`）：用于标识状态字典中适配器键的前缀。对于 LoRA，这将是 `"lora_"` （默认值）。

**加薪：** ``RuntimeError``

- ``RuntimeError`` -- 
  如果新旧适配器不兼容，则会引发运行时错误。

将模型中的适配器权重替换为 state_dict 中的权重。

目前仅支持 LoRA。

这是一个低级函数，假设已检查适配器的兼容性并且
state_dict 已正确映射以与 PEFT 一起使用。对于为您执行此工作的高级功能，
使用 `hotswap_adapter` 代替。

### 卡萨
https://huggingface.co/docs/peft/v0.22.0/package_reference/lora_variant_kasa.md

### 卡萨

> [!注意]
> 这是 LoRA 的一个变体，因此，除非本页另有说明，LoRA 的所有可能功能都适用于此方法。[KaSA](https://huggingface.co/papers/2412.06071)（知识感知奇异值适应）是一种 LoRA 变体，它使用基本权重的奇异值分解来过滤掉与任务无关的知识，并用可学习的奇异值参数化更新。它以两种方式改变了普通 LoRA：

1. **基于知识的 SVD 截断冻结基础权重。** 在初始化时，基础权重 `W` 进行 SVD 因子分解，并且其 `r` 最小（“噪声”/长尾）奇异分量被丢弃，留下秩 `(k - r)` 近似值作为新的冻结基础 (`k = min(in_features, out_features)`)。然后，可训练分支在丢弃的残差子空间中重新学习。
2. **知识感知奇异值适应。** 可训练更新以 SVD 形式参数化，在 LoRA 因子之间插入可学习的奇异值对角线：`ΔW = scaling * B @ diag(ΔΣ) @ A`，其中 `ΔΣ` (`lora_diag`) 是可学习的 `r` 向量，也是每层唯一的新参数。

在 PEFT 中，KaSA 通过 [LoraConfig](/docs/peft/v0.22.0/en/package_reference/lora#peft.LoraConfig) 上的 `kasa_config` 参数配置为 LoRA 变体：

```py
from peft import KasaConfig, LoraConfig

config = LoraConfig(
    target_modules=["q_proj", "v_proj"],
    kasa_config=KasaConfig(beta=1e-4, gamma=1e-3),
)
```该论文还使用两个辅助正则化器进行训练：可学习奇异值的 L2 惩罚（由 `beta` 加权）和适配器因子的正交正则化（由 `gamma` 加权），它软性地强制了 SVD 参数化假设的半正交性。这些不能由 PEFT 自动注入，因此在训练期间，您必须通过在底层 `LoraModel` 上调用 `LoraModel._get_kasa_loss()` 将它们添加到任务损失中：

```py
task_loss = ...  # standard loss returned by your model
kasa_loss = model._get_kasa_loss()  # 0.0 if KaSA is not used
total_loss = task_loss + kasa_loss
```

详细使用方法请参见[these instructions](https://github.com/huggingface/peft/tree/main/examples/kasa_finetuning)。

#### 注意事项- KaSA 目前仅支持标准 LoRA 线性层，不支持 `fan_in_fan_out=True` 层（例如 Transformer `Conv1D`）。
- KaSA 适配器不能与同一型号上的非 KaSA 适配器组合使用，因为基重截断会改变其他适配器脚下的基重。允许使用多个 KaSA 适配器。
- 不支持`convert_to_lora`：KaSA 更新依赖于`lora_diag` 和截断的基本权重，这两者都无法在普通 LoRA 适配器中表示。
- 基础权重的 SVD 截断具有**破坏性**：添加 KaSA 适配器会永久改变图层的冻结权重。禁用或卸载适配器不会恢复原始基本权重，并且 `merge` 随后的 `unmerge` 会往返至截断的权重，而不是原始权重。这是该方法固有的。如果需要恢复未修改的基础模型，请保留原始检查点。
- 使用`PeftModel.from_pretrained`加载经过训练的KaSA适配器会对新加载的基本重量重新应用相同的截断，因此保存和重新加载是一致的。

### RandLora：大型模型的全秩参数高效微调
https://huggingface.co/docs/peft/v0.22.0/package_reference/randlora.md