<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 在 AWS Trainium 上进行培训

[AWS Trainium](https://aws.amazon.com/ai/machine-learning/trainium/) 通过 `torch-neuronx` 包本地运行 PyTorch，该包注册 `neuron` 设备。 TRL 训练器无需更改代码即可在其上运行。 Neuron 为其看到的每个输入形状编译一个图形，每个编译大约需要一分钟，因此本页的大部分内容都是关于保持形状静态。有关安装和变压器侧，请参阅[Transformers AWS Trainium guide](https://huggingface.co/docs/transformers/main/en/aws_trainium)。

## 安装

按照[AWS Neuron setup guide](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/setup/pytorch/index.html)安装`torch-neuronx`，然后在同一环境中安装TRL。

```bash
pip install trl
```

## 监督微调

[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 快速启动运行如下：

```python
from datasets import load_dataset
from trl import SFTTrainer

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

在 Neuron 上，`pad_to_multiple_of` 默认为 128（其 `"auto"` 值），因此序列将填充为 128 的倍数。这将形状的数量以及编译的数量限制为 `max_length / 128`。如果没有它，每个新的序列长度都会触发编译。在一个具有 `per_device_train_batch_size=4` 的 NeuronCore 上，上例中的 20 个步骤默认需要 130 秒，而使用 `pad_to_multiple_of=None` 则需要 260 秒。

这同样适用于每个具有 `pad_to_multiple_of` 选项的培训师：DPO、KTO、奖励、GRPO、RLOO 和蒸馏。

## 编译模型

设置 `torch_compile=True` 以使用 `neuron` 后端编译模型。 Dynamo 的自动动态形状生成 Neuron 后端尚无法编译的图表 ([#7660](https://github.com/huggingface/trl/issues/7660))，因此将其关闭：

```python
import torch
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer

torch._dynamo.config.automatic_dynamic_shapes = False

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    args=SFTConfig(torch_compile=True),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```第一步编译大约需要2分钟。之后，使用 `per_device_train_batch_size=4`，Qwen3-0.6B 在一个 NeuronCore 上以 1.15 秒/步的速度进行训练，而没有编译时则为 1.71 秒/步。

## 网上方法

vLLM 不在 Neuron 上运行，因此 GRPO 和 RLOO 使用 Transformers 生成。使用默认的动态缓存，每个生成的令牌都有一个新的形状，并且一个步骤需要几分钟的时间。使用静态缓存，它可以保持解码形状固定：

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer


# Reward completions close to 200 characters
def reward_len(completions, **kwargs):
    return [-abs(200 - len(completion)) / 100 for completion in completions]


trainer = GRPOTrainer(
    model="Qwen/Qwen3-0.6B",
    reward_funcs=reward_len,
    args=GRPOConfig(
        per_device_train_batch_size=4,
        num_generations=4,
        max_completion_length=128,
        cache_implementation="static",
        model_init_kwargs={"dtype": "bfloat16"},
    ),
    train_dataset=load_dataset("trl-lib/tldr", split="train"),
)
trainer.train()
```

提示在生成之前也被填充到`pad_to_multiple_of`，因此静态缓存只需要几个大小。每个新尺寸在一个 NeuronCore 上仍然需要大约 12 分钟的编译时间；一旦编译了尺寸，此示例的一个步骤大约需要 25 秒。

> [!注意]
> 静态缓存目前需要 bf16 模型：使用默认的 fp32 模型，键和值最终会采用不同的 dtypes ([#7664](https://github.com/huggingface/trl/issues/7664))。

## 数据并行

在包含一个 Trainium2 芯片的 `trn2.3xlarge` 实例上，默认的 [Logical NeuronCore configuration](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-features/logical-neuroncore-config.html) (`LNC=2`) 将芯片的 8 个物理 NeuronCore 配对为 4 个逻辑 NeuronCore。

要对所有四个进行训练，请使用 [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) 为每个 NeuronCore 启动一个进程：

```bash
torchrun --nproc_per_node 4 train.py
```

在此设置中，SFT 在 4 个 NeuronCore 上的运行速度比在 1 个 NeuronCore 上快 3.6 倍。要将运行限制为 NeuronCore 的子集，请将 `NEURON_RT_VISIBLE_CORES` 设置为 `0,1`、`2,3` 或 `0-3`。不支持其他组合，例如 `1,2`：Neuron 运行时无法在它们之间建立集合。

### AMD GPU 上的训练
https://huggingface.co/docs/trl/v1.20.0/amd_gpus.md