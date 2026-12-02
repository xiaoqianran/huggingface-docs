<!-- huggingface-docs: machine-translated zh-CN from English source -->

# MonteCLoRA（蒙特卡罗低阶适应）

> [!注意]
> 这是 LoRA 的一个变体，因此，除非本页另有说明，LoRA 的所有可能功能都适用于此方法。

MonteCLoRA 将标准 LoRA 适配器与一个小型变分模块包装在一起，该模块在训练期间在 LoRA `A` 矩阵之上绘制随机扰动的蒙特卡罗样本。具体来说，它学习变分参数（基于 Wishart 的协方差、每个样本的多元正态噪声项和样本的狄利克雷加权），并在每次前向传递时将所得的平均扰动添加到 `lora_A`。将 KL 散度 + 熵项添加到训练损失中，以将这些变分参数锚定到合理的先验。在推理时，采样器被禁用，MonteCLoRA 的行为与常规 LoRA 适配器完全相同，因此**没有额外的推理成本或需要合并的额外参数**。有关完整方法，请参阅 https://huggingface.co/papers/2411.04358。

在以下情况下您可能需要考虑 MonteCLoRA：- 您正在对小型或嘈杂的数据集进行微调，并且需要比普通 LoRA 更强的正则化。蒙特卡罗平均和 KL 项一起充当贝叶斯式正则化器。
- 您希望适配器具有更好的不确定性校准/稳健性，而无需在推理时支付额外成本（变分机制仅用于训练）。
- Vanilla LoRA 过度拟合，降低 `r` 或增加 `lora_dropout` 是不够的。

当您拥有一个大型、干净的数据集并且普通 LoRA 已经稳定地训练时，您可能“不需要”MonteCLoRA - 在这种情况下，额外的变分参数主要会增加训练开销，而没有太多好处。

要启用 MonteCLoRA，请将 `MontecloraConfig` 传递给 `LoraConfig`：

```py
from peft import LoraConfig, MontecloraConfig

monteclora_config = MontecloraConfig(
    num_samples=8,         # number of Monte Carlo samples per forward pass
    sample_scaler=1e-4,    # magnitude of the variational perturbation
    kl_loss_weight=1e-5,   # weight of the KL term added to the training loss
)
config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    monteclora_config=monteclora_config,
)
```

在训练期间，您必须将变分正则化损失添加到任务损失中。最简单的方法是在底层`LoraModel`上调用`LoraModel._get_monteclora_loss()`：

```py
task_loss = ...  # standard loss returned by your model
monteclora_loss = model._get_monteclora_loss()  # 0.0 if MonteCLoRA is not used
total_loss = task_loss + monteclora_loss
total_loss.backward()
```

如果您使用 HF `Trainer` 进行训练，您可以简单地混入 `peft.helpers.MontecloraTrainerMixin`，它会在 `compute_loss` 中为您完成此操作：

```py
from transformers import Trainer
from peft.helpers import MontecloraTrainerMixin

class MontecloraTrainer(MontecloraTrainerMixin, Trainer):
    pass
```

完整的工作示例可在 [⟦T15⟧](https://github.com/huggingface/peft/tree/main/examples/monteclora_finetuning) 获得。

# API

## MonteCloraConfig[[peft.MontecloraConfig]]

#### peft.MontecloraConfig[[peft.MontecloraConfig]]

```python
peft.MontecloraConfig(num_samples: int = 8, use_entropy: bool = False, dirichlet_prior: float = 0.1, sample_scaler: float = 0.0001, kl_loss_weight: float = 1e-05, buffer_size: int = 150)
```

[Source](https://github.com/huggingface/peft/blob/v0.22.0/src/peft/tuners/lora/config.py#L1283)

**参数：**num_samples (`int`) ：每次前向传递要绘制的蒙特卡洛样本数。较高的值通常会提供更平滑的训练和更好的不确定性估计，但会增加计算和内存使用量。如果训练太慢或内存受限，则降低此值；如果训练稳定并且您想要更强的蒙特卡罗平均，请增加它。

use_entropy (`bool`) ：是否添加熵正则化项，以防止蒙特卡洛权重崩溃为单个样本。如果您观察到采样器变得非常尖峰或想要更强的正则化，请打开此选项；将其保留以更接近地模仿标准 LoRA。

dirichlet_prior (`float`)：狄利克雷先验相对于样本/专家权重的浓度参数。较大的值会促使权重更加均匀（正则化更强，稀疏性更少），而较小的正值会鼓励更稀疏、更峰值的权重。如果采样器过拟合则增加；如果过于保守，则减少（但保持 > 0）。Sample_scaler (`float`)：应用于 LoRA 权重的采样扰动的总体缩放因子。增加这个使得蒙特卡罗噪声更强（更多的正则化和探索，但也更多的训练不稳定）；减少它会使行为更接近标准的确定性 LoRA。将其设置为非常接近 0 会很大程度上禁用 Monteclora 的效果。

kl_loss_weight (`float`) ：变分分布与其先验分布之间的 KL 散度项的权重。较大的值更强调匹配先验（更强的正则化，可能欠拟合）；较小的值更多地依赖于数据可能性（正则化较弱，可能过度拟合）。如果您发现 Monteclora 过度或未规范化适配器，请调整此项。

buffer_size (`int`) ：蒙特卡洛采样器使用的内部缓冲区的大小（例如用于存储最近的统计数据）。较大的值可以稳定估计的变分参数，但需要额外的内存；如果您的内存有限，请减少此值。这是存储 Monteclora（蒙特卡罗低阶适应）配置的子配置类。
Monteclora 通过将蒙特卡洛采样添加到适配器权重中，将变分推理引入 LoRA。

在实践中，您可以将 Monteclora 视为在 LoRA 权重之上添加随机的、习得的扰动
获得更好校准和更好规范化的适配器。下面的论点让你权衡稳定性，
正则化强度和计算成本。

### 热插拔适配器
https://huggingface.co/docs/peft/v0.22.0/package_reference/hotswap.md