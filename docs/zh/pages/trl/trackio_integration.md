<!-- huggingface-docs: machine-translated zh-CN from English source -->

# Trackio 集成

[Trackio](https://huggingface.co/docs/trackio) 是一个轻量级、免费的实验跟踪库，构建在 **🤗 数据集** 和 **🤗 空间** 之上。它是 **TRL 推荐的跟踪解决方案**，并且与所有培训师原生集成。

要启用日志记录，只需在训练配置中设置`report_to="trackio"`：

```python
from trl import SFTConfig  # works with any trainer config (e.g. DPOConfig, GRPOConfig, etc.)

training_args = SFTConfig(
    ...,
    report_to="trackio",  # enable Trackio logging
)
```

## 使用运行名称和项目组织您的实验

默认情况下，Trackio 将生成一个名称来标识每次跑步。但是，我们强烈建议设置描述性的`run_name`，以便更轻松地组织实验。例如：

```python
from trl import SFTConfig

training_args = SFTConfig(
    ...,
    report_to="trackio",
    run_name="sft_qwen3-4b_lr2e-5_bs128",  # descriptive run name
)
```

您还可以通过设置以下环境变量按项目对相关实验进行分组：

```bash
export TRACKIO_PROJECT="my_project"
```

## 在 🤗 Spaces 上托管您的日志

Trackio 具有本地优先的设计，这意味着您的日志保留在您的计算机上。如果您想托管它们并在 **🤗 Spaces** 上部署仪表板，请设置：

```bash
export TRACKIO_SPACE_ID="username/space_id"
```

运行以下示例：

```python
import os
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

os.environ["TRACKIO_SPACE_ID"] = "trl-lib/trackio"
os.environ["TRACKIO_PROJECT"] = "trl-documentation"

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
    args=SFTConfig(
        report_to="trackio",
        run_name="sft_qwen3-0.6b_capybara",
    ),
)
trainer.train()
```

将为您提供一个托管仪表板，网址为 https://huggingface.co/spaces/trl-lib/trackio。

[https://trl-lib-trackio.hf.space/?project=trl-documentation&sidebar=hidden&runs=sft_qwen3-0.6B_capybara](https://trl-lib-trackio.hf.space/?project=trl-documentation&sidebar=hidden&runs=sft_qwen3-0.6B_capybara)

### 不懒惰
https://huggingface.co/docs/trl/v1.20.0/unsloth_integration.md