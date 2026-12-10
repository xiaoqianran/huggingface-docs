<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 论文索引

> [!提示]
> 下面的每篇论文都链接到其 Hugging Face 论文页面。您还可以使用 `hf` CLI 从终端读取其中任何一个，例如`hf papers read 2402.03300` — 对于编码代理来说特别方便。

## 群组相关策略优化

与[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)相关的论文。

### DeepSeekMath：突破开放语言模型中数学推理的极限

**📜论文**：https://huggingface.co/papers/2402.03300

引入组相对策略优化 (GRPO)，并通过以数学为中心的预训练加上组相对 PPO 式优化显示出强大的数学推理收益。通过 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) 在 TRL 中使用。

```python
from trl import GRPOConfig, GRPOTrainer

# The paper doesn't specify its hyperparameters, so here we provide hyperparameters from "DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning" instead.
training_args = GRPOConfig(
    loss_type="grpo",
    beta=0.001,  # "the KL coefficient to 0.001"
    epsilon=10.0, # "the GRPO clip ratio ϵ to 10"
    num_generations=16,  # "For each question, we sample 16 outputs..."
    max_completion_length=32_768,  # "...with a maximum length of 32,768"
    steps_per_generation=16,  # "To accelerate training, each rollout generates 8,192 outputs, which are randomly split into 16 minibatches"
    # "resulting in a training batch size of 512". One way to achieve this setting with 1 device is per_device_train_batch_size=4, gradient_accumulation_steps=128
    per_device_train_batch_size=4,
    gradient_accumulation_steps=128,  
)
trainer = GRPOTrainer(
    ...,
    args=training_args,
)
```

### DeepSeek-R1：通过强化学习激励法学硕士的推理能力

**📜论文**：https://huggingface.co/papers/2501.12948DeepSeek-R1 通过多级管道实现了与 OpenAI-o1 相当的推理性能，该管道从纯粹的强化学习 (RL) 过渡到精致的、符合人类需求的模型。与其前身 DeepSeek-R1-Zero 在基本模型上使用纯强化学习不同，R1 遵循结构化的四阶段演变：
1. 冷启动：基础模型根据一小组高质量、长思想链 (CoT) 数据进行微调，以提供稳定的起点。
2. 面向推理的强化学习：大规模强化学习用于提高数学、编码和逻辑的性能，使用基于规则的奖励和语言一致性奖励来减少语言混合。
3.拒绝采样和SFT：RL检查点通过拒绝采样生成60万个推理样本，与20万个非推理（一般）样本相结合，为第二轮监督微调创建新的数据集。
4. 适用于所有场景的强化学习：最后的强化学习阶段使模型与所有领域的人类偏好（有益和无害）保持一致，同时保持推理强度。

蒸馏：赋予小模型力量该论文的一个关键贡献是证明推理模式可以从大型模型（DeepSeek-R1）中提炼成更小的密集模型（例如 Qwen 和 Llama 系列）。人们发现，对于小型模型来说，蒸馏比从头开始使用纯强化学习进行训练更有效。

您可以使用 GRPOTrainer 来复制此管道的推理繁重阶段。
````蟒蛇
从 trl 导入 GRPOConfig、GRPOTrainer