<!-- huggingface-docs: machine-translated zh-CN from English source -->

# DeepSpeed 集成

TRL 支持使用 DeepSpeed 进行训练，DeepSpeed 是一个实现高级训练优化技术的库。其中包括优化器状态分区、卸载、梯度分区等。

DeepSpeed 集成了[Zero Redundancy Optimizer (ZeRO)](https://huggingface.co/papers/1910.02054)，使您能够根据设备数量按比例缩放模型大小，并保持持续的高效率。

![ZeRO Stages](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/zero_stages.png)

## 安装

要将 DeepSpeed 与 TRL 结合使用，请使用以下命令进行安装：

```bash
pip install deepspeed
```

## 使用 DeepSpeed 运行训练脚本

无需修改您的训练脚本。 DeepSpeed 通过训练参数启用，就像任何 [Trainer](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer) 一样：将 `deepspeed` 设置为 DeepSpeed 配置文件的路径，并使用 torchrun 启动。

```python
training_args = SFTConfig(..., deepspeed="<DEEPSPEED_CONFIG_FILE.json>")
```

```bash
torchrun --nproc_per_node 8 train.py
```

使用 [TrlParser](/docs/trl/v1.20.0/en/script_utils#trl.TrlParser) 解析参数的脚本（例如 `trl` CLI 背后的脚本）从命令行获取：

```bash
trl sft ... --deepspeed <DEEPSPEED_CONFIG_FILE.json>
```

我们在 [⟦T7⟧](https://github.com/huggingface/trl/tree/main/examples/deepspeed_configs) 目录中提供了即用型 DeepSpeed 配置文件。例如，要使用 ZeRO Stage 2 运行训练：

```bash
trl sft ... --deepspeed examples/deepspeed_configs/zero2.json
```

这些文件中设置为 `"auto"` 的值（批量大小、梯度累积、精度等）是从训练参数中填充的。

## 其他资源有关 DeepSpeed 集成的更多信息，请参阅 🤗 Transformers [DeepSpeed documentation](https://huggingface.co/docs/transformers/deepspeed)。

### 内核中心
https://huggingface.co/docs/trl/v1.20.0/kernels_hub.md