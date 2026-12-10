<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 快速入门

TRL 是一个用于训练后基础模型的综合库，使用监督微调 (SFT)、组相对策略优化 (GRPO)、直接偏好优化 (DPO) 等技术。

## 简单示例

立即开始使用 TRL 最受欢迎的运动鞋。每个示例都使用紧凑模型来进行快速实验。

### 监督微调

```python
from trl import SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B",
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

### 组相关策略优化

`accuracy_reward` 需要 math-verify，您可以与 `pip install trl[math_verify]` 一起安装。

```python
from trl import GRPOTrainer
from datasets import load_dataset
from trl.rewards import accuracy_reward

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=load_dataset("trl-lib/DeepMath-103K", split="train"),
    reward_funcs=accuracy_reward,
)
trainer.train()
```

### 直接偏好优化

```python
from trl import DPOTrainer
from datasets import load_dataset

trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"),
)
trainer.train()
```

### 奖励建模

```python
from trl import RewardTrainer
from datasets import load_dataset

dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")

trainer = RewardTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=dataset,
)
trainer.train()
```

## 命令行界面

完全跳过代码 - 直接从您的终端进行训练：

````bash