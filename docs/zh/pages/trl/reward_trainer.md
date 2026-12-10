<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 奖励：训练奖励模型
trl 奖励 --model_name_or_path Qwen/Qwen2.5-0.5B-指示 \
    --dataset_name trl-lib/ultrafeedback_binarized
```

## What's next?

### 📚 Learn more

- [SFT Trainer](sft_trainer) - Complete SFT guide
- [DPO Trainer](dpo_trainer) - Preference alignment
- [GRPO Trainer](grpo_trainer) - Group relative policy optimization

### 🚀 Scale up

- [Distributed Training](distributing_training) - Multi-GPU setups
- [Memory Optimization](reducing_memory_usage) - Efficient training
- [PEFT Integration](peft_integration) - LoRA and QLoRA

### 💡 Examples

- [Example Scripts](https://github.com/huggingface/trl/tree/main/examples) - Production-ready code
- [Community Tutorials](community_tutorials) - External guides

## Troubleshooting

### Out of memory?

Reduce batch size and enable optimizations:

**Option: SFT**

```python
训练参数 = SFTConfig(
    per_device_train_batch_size=1, # 从小处开始
    gradient_accumulation_steps=8, # 保持有效批量大小
）
```

**Option: DPO**

```python
训练参数 = DPOConfig(
    per_device_train_batch_size=1, # 从小处开始
    gradient_accumulation_steps=8, # 保持有效批量大小
）
```

**Option: GRPO**

```python
训练参数 = GRPOConfig(
    per_device_train_batch_size=1, # 从小处开始
    gradient_accumulation_steps=8, # 保持有效批量大小
    num_ Generations=4, # 从默认值 8 减少（GRPO 每个提示生成 num_ Generations 完成）
    max_completion_length=512, # 根据任务进行调整；较长的序列会消耗更多的内存
）
```

### Loss not decreasing?

Try adjusting the learning rate:

```python
Training_args = SFTConfig(learning_rate=2e-5) # 好的起点
````

如需更多帮助，请打开[issue on GitHub](https://github.com/huggingface/trl/issues)。

### 使用统计数据收集
https://huggingface.co/docs/trl/v1.20.0/usage_stats.md