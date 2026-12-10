<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 参考模型的 BEMA

此功能实现了 BEMA 算法，以在 DPO 训练期间更新参考模型。

## 用法

```python
from trl.experimental.bema_for_ref_model import BEMACallback, DPOTrainer
from datasets import load_dataset

dataset = load_dataset("trl-internal-testing/zen", "standard_preference", split="train")

bema_callback = BEMACallback(update_ref_model=True)

trainer = DPOTrainer(
    model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
    train_dataset=dataset,
    callbacks=[bema_callback],
)
trainer.train()
```

## DPOTrainer[[trl.DPOTrainer]]

#### trl.DPOTrainer[[trl.DPOTrainer]]

```python
trl.DPOTrainer(*args, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/bema_for_ref_model/dpo_trainer.py#L19)

#### 火车[[trl.DPOTrainer.train]]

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

#### save_model[[trl.DPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。只会从主进程中保存。

####push_to_hub[[trl.DPOTrainer.push_to_hub]]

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
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## BEMACallback[[trl.BEMACallback]]

#### trl.BEMACallback[[trl.BEMACallback]]

```python
trl.BEMACallback(update_freq: int = 400, ema_power: float = 0.5, bias_power: float = 0.2, lag: int = 10, update_after: int = 0, multiplier: float = 1.0, min_ema_multiplier: float = 0.0, device: str = 'cpu', update_ref_model: bool = False, ref_model_update_freq: int = 400, ref_model_update_after: int = 0)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/bema_for_ref_model/callback.py#L59)

**参数：**update_freq（`int`，*可选*，默认为`400`）：每X步更新BEMA权重。在论文中将其表示为 \\( \phi \\) 。

ema_power（`float`，*可选*，默认为`0.5`）：EMA 衰减因子的功率。论文中记为 \\( \kappa \\) 。要禁用 EMA，请将其设置为 `0.0`。

bias_power（`float`，*可选*，默认为`0.2`）：BEMA 缩放因子的功率。论文中记为 \\( \eta \\) 。大值（例如 `8.0`）会使 \\( \alpha_t \\) 衰减到 `0`，近似禁用偏差校正； `0.0` 而是将 \\( \alpha_t \\) 固定在 `1` 处（最大、未衰减校正）。

lag（`int`，*可选*，默认为`10`）：权重衰减时间表中的初始偏移量，通过充当更新的虚拟起始年龄来控制早期平滑度。论文中记为 \\( \rho \\) 。

update_after (`int`，*可选*，默认为`0`)：开始更新 BEMA 权重之前的老化时间。论文中记为 \\( \tau \\) 。

乘数（`float`，*可选*，默认为`1.0`）：EMA 衰减因子的初始值。论文中记为\\(\gamma \\)。min_ema_multiplier（`float`，*可选*，默认为`0.0`）：EMA 衰减因子的最小值。

device（`str`，*可选*，默认为`"cpu"`）：用于 BEMA 缓冲区的设备，例如`"cpu"` 或 `"cuda"`。请注意，在大多数情况下，该设备应该与用于训练的设备不同，以避免 OOM。

update_ref_model (`bool`, *可选*, 默认为`False`) : 是否用BEMA权重更新参考模型。这将创建主模型的滞后、平滑版本作为参考模型。

ref_model_update_freq（`int`，*可选*，默认为`400`）：每隔这么多步用 BEMA 权重更新参考模型。

ref_model_update_after (`int`，*可选*，默认为`0`)：开始更新参考模型之前等待的步骤数。

实现 [BEMA](https://huggingface.co/papers/2508.00180) 的 [TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)
（偏差校正指数移动平均线）由 [Adam Block](https://huggingface.co/abblock) 和 [Cyril
Zhang](https://huggingface.co/cyrilzhang) 计算。代码来自 https://github.com/abblock/bema，并获得 MIT 许可。

BEMA 计算模型权重，其比例如下：

$$
\theta_t' = \alpha_t \cdot (\theta_t - \theta_0) + \text{EMA}_t
$$其中 \\( \theta_t \\) 是当前模型权重， \\( \theta_0 \\) 是模型权重的快照
第一个 `update_after` 步骤，\\( \text{EMA}_t \\) 是模型权重的指数移动平均值，并且
\\( \alpha_t \\) 是一个缩放因子，随着步数 \\( t \\) 的变化而衰减：

$$
\alpha_t = (\rho + \gamma \cdot t)^{-\eta}。
$$

EMA 计算如下：

$$
\text{EMA}_t = (1 - \beta_t) \cdot \text{EMA}_{t-1} + \beta_t \cdot \theta_t
$$

其中 \\( \beta_t \\) 是一个衰减因子，随着步数 \\( t \\) 衰减为

$$
\beta_t = (\rho + \gamma \cdot t)^{-\kappa}。
$$

示例：

```python
>>> from trl import BEMACallback

>>> trainer = Trainer(..., callbacks=[BEMACallback()])
```

### 首席采购官
https://huggingface.co/docs/trl/v1.20.0/cpo_trainer.md