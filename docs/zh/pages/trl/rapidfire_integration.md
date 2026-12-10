<!-- huggingface-docs: machine-translated zh-CN from English source -->

# RapidFire 人工智能集成

RapidFire AI 是一个开源实验执行框架，它与 TRL 集成，将“一次训练一个配置”转变为**同一 GPU 上许多配置的实时并排比较**，因此您可以迭代超参数、LoRA 设置、提示方案和消融 **速度提高 16–24 倍，无需额外硬件**。

链接：[GitHub](https://github.com/RapidFireAI/rapidfireai)·[Docs](https://oss-docs.rapidfire.ai)·[Try in Colab](http://tinyurl.com/rapidfireai-colab)

## 为什么将 RapidFire AI 与 TRL 结合使用？

使用 TRL 进行微调或训练后时，您通常需要：

- 尝试不同的超参数配置
- 比较不同的 LoRA 设置
- 测试不同的提示方案
- 进行消融研究

|场景：在相同 GPU 上比较 N 个训练配置 |单独TRL | TRL + RapidFire AI |
| --- | --- | --- |
|培训策略|依次运行 N 个配置 |同时运行 N 个配置 |
|什么时候可以比较配置？ |所有运行完成后 |直播，从第一块开始 |
|训练中停止失败者/克隆成功者|没有 |是（交互式控制操作）|

### 它是如何工作的

RapidFire AI 采用**基于块的自适应调度**：

```
GPU Timeline (Single GPU):
Chunk 1: [Config A] → [Config B] → [Config C] → [Config D]
Chunk 2: [Config A] → [Config B] → [Config C] → [Config D]
Chunk 3: [Config A] → [Config B] → [Config C] → [Config D]
```

这使得：- 早期增量比较相同数据子集的配置
- 高效的 GPU 利用率并最大限度地减少空闲时间
- 实时和自动化的实验指标跟踪
- 对飞行中的运行进行动态控制，以激励更多的实验

## 主要特点

- **与顺序训练相比，实验吞吐量提高 16-24 倍**。
- **几乎没有代码更改** - 简单的嵌入式配置 API，仅封装现有的 TRL 和 PEFT 配置 API。
- **交互式控制操作** - 实时控制飞行中的停止、恢复和克隆修改（有或没有热启动）训练运行。
- **与完全分片数据并行 (FSDP) 集成**，通过跨多个 GPU 分片参数、梯度和优化器状态来训练不适合单个 GPU 的大型模型。
- **与变压器、PEFT、SFTTrainer、DPOTrainer 和 GRPOTrainer 完全兼容**。
- **可插入实验跟踪**：MLflow（默认）、TensorBoard 和 Trackio，单独或组合启用。
- **零设置 Google Colab 支持**：免费 T4 GPU 上的 SFT、DPO 和 GRPO 一键式教程笔记本。- **生产就绪**：已在生产环境中使用并具有完整的工作示例。

## 安装

### 先决条件

-Python 3.12.x
- 具有计算能力 7.x 或 8.x 的 NVIDIA GPU（FSDP 需要多个 GPU）
- CUDA 工具包 11.8+
- PyTorch 2.8+

### 点安装

```bash
pip install rapidfireai
```

安装后，使用 Hugging Face 进行身份验证并初始化 RapidFire AI：

```bash
# Authenticate with Hugging Face
hf auth login --token YOUR_TOKEN

# Workaround for current issue: https://github.com/huggingface/xet-core/issues/527
pip uninstall -y hf-xet

# Initialize RapidFire AI
rapidfireai init

# Start the RapidFire AI server
rapidfireai start
```

仪表板将在 `http://localhost:8853` 可用，您可以在其中实时监视和控制实验。

## 快速入门：使用多个配置进行 SFT 训练

下面是一个完整的示例，展示了如何同时训练多个 SFT 配置：

```python
from rapidfireai import Experiment
from rapidfireai.automl import List, RFGridSearch, RFModelConfig, RFLoraConfig, RFSFTConfig
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load dataset
dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
train_dataset = dataset["train"].select(range(128)).shuffle(seed=42)
eval_dataset = dataset["train"].select(range(100, 124)).shuffle(seed=42)

# Define data formatting function
def formatting_function(row):
    return {
        "prompt": [
            {"role": "system", "content": "You are a helpful customer support assistant."},
            {"role": "user", "content": row["instruction"]},
        ],
        "completion": [
            {"role": "assistant", "content": row["response"]}
        ]
    }

# Initialize experiment
experiment = Experiment(experiment_name="sft-customer-support")

# Define multiple LoRA configurations to compare
peft_configs = List([
    RFLoraConfig(r=8, lora_alpha=16, lora_dropout=0.1,
                 target_modules=["q_proj", "v_proj"], bias="none"),
    RFLoraConfig(r=32, lora_alpha=64, lora_dropout=0.1,
                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none")
])

# Define multiple training configurations
# 2 base configs × 2 PEFT configs = 4 total training runs
config_set = List([
    RFModelConfig(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        peft_config=peft_configs,
        training_args=RFSFTConfig(  # Wraps TRL's SFTConfig
            learning_rate=1e-3,
            per_device_train_batch_size=4,
            max_steps=128,
            fp16=True,
        ),
        model_type="causal_lm",
        model_kwargs={"device_map": "auto", "dtype": "auto", "use_cache": False},
        formatting_func=formatting_function,
    ),
    RFModelConfig(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        peft_config=peft_configs,
        training_args=RFSFTConfig(
            learning_rate=1e-4,  # Different learning rate
            per_device_train_batch_size=4,
            max_steps=128,
            fp16=True,
        ),
        model_type="causal_lm",
        model_kwargs={"device_map": "auto", "dtype": "auto", "use_cache": False},
        formatting_func=formatting_function,
    )
])

# Define model creation function
def create_model(model_config):
    model = AutoModelForCausalLM.from_pretrained(
        model_config["model_name"],
        **model_config["model_kwargs"]
    )
    tokenizer = AutoTokenizer.from_pretrained(model_config["model_name"])
    return (model, tokenizer)

# Create grid search over all configurations
config_group = RFGridSearch(configs=config_set, trainer_type="SFT")

# Run all 4 configurations concurrently with chunk-based scheduling
experiment.run_fit(config_group, create_model, train_dataset, eval_dataset,
                   num_chunks=4, seed=42)

# End experiment
experiment.end()
```

### 执行期间会发生什么

当您运行此示例时：

1. **配置扩展**：2 个基本配置 × 2 个 PEFT 配置 = 4 次总训练运行
2. **基于块的调度**：训练数据被分成块，所有 4 个配置同时训练
3. **GPU交换**：模型根据块边界换入/换出GPU内存
4. **实时跟踪**：`http://localhost:8853`仪表板中可见的所有指标
5. **交互式控制**：从仪表板停止、恢复或克隆修改任何配置与按顺序训练每个配置相比，这可提供 **16-24 倍的高吞吐量**！

## 支持的 TRL 训练师

### SFT训练器

使用 `RFSFTConfig` 作为 `SFTConfig` 的直接替代品：

```python
from rapidfireai.automl import RFSFTConfig

training_args = RFSFTConfig(
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    num_train_epochs=3,
    max_length = 512,
    # ... all other SFTConfig parameters supported
)
```

**示例笔记本**：[SFT for Customer Support](https://github.com/RapidFireAI/rapidfireai/blob/main/tutorial_notebooks/fine-tuning/rf-tutorial-sft-chatqa-lite.ipynb)

### DPO训练师

使用 `RFDPOConfig` 作为 `DPOConfig` 的直接替代品：

```python
from rapidfireai.automl import RFDPOConfig

training_args = RFDPOConfig(
    beta=0.1,
    loss_type="sigmoid",
    max_length=1024,
    learning_rate=5e-4,
    # ... all other DPOConfig parameters supported
)
```

**示例笔记本**：[DPO for Preference Alignment](https://github.com/RapidFireAI/rapidfireai/blob/main/tutorial_notebooks/post-training/rf-tutorial-dpo-alignment-lite.ipynb)

### GRPO训练器

使用 `RFGRPOConfig` 作为 `GRPOConfig` 的直接替代品：

```python
from rapidfireai.automl import RFGRPOConfig

training_args = RFGRPOConfig(
    learning_rate=5e-6,
    num_generations=8,
    max_completion_length=256,
    # ... all other GRPOConfig parameters supported
)
```

**示例笔记本**：[GRPO for Math Reasoning](https://github.com/RapidFireAI/rapidfireai/blob/main/tutorial_notebooks/post-training/rf-tutorial-grpo-mathreasoning-lite.ipynb)

## 核心概念

### 基于块的并发训练

RapidFire AI 将训练数据分为多个块并在配置之间交替：

```
GPU Timeline (Single GPU):
Chunk 1: [Config A] → [Config B] → [Config C] → [Config D]
Chunk 2: [Config A] → [Config B] → [Config C] → [Config D]
Chunk 3: [Config A] → [Config B] → [Config C] → [Config D]
...
```

这种方法最大限度地提高了 GPU 利用率，并能够尽早比较配置，同时通过自动检查点保持训练稳定性。

### 交互式控制操作（IC Ops）

通过RapidFire AI仪表板，您可以动态控制运行实验：

- **停止**：暂停配置（自动设置检查点）
- **恢复**：从上一个检查点继续
- **克隆修改**：通过修改复制配置（新运行从头开始）
- **通过热启动进行克隆修改**：克隆修改并根据父级的权重进行初始化
- **删除**：删除失败或不需要的运行这使得自适应实验成为可能，您可以尽早停止表现不佳的配置，并通过调整的超参数克隆有前途的配置。

### 多配置实验

使用`RFGridSearch`或`RFRandomSearch`自动生成配置组合：

```python
# Grid search: tests all combinations
config_group = RFGridSearch(configs=config_list, trainer_type="SFT")

# Random search: samples N configurations
config_group = RFRandomSearch(configs=config_list, trainer_type="DPO", num_samples=10)
```

## 高级功能

### PEFT/LoRA 集成

完全支持参数高效的微调：

```python
from rapidfireai.automl import RFLoraConfig
from peft import TaskType

lora_config = RFLoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=64,
    lora_alpha=64,
    lora_dropout=0.1,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    bias="none"
)
```

### 自定义奖励函数（GRPO）

为 GRPO 训练定义多个奖励函数：

```python
def correctness_reward(prompts, completions, answer, **kwargs):
    """Reward for correct answers"""
    responses = [completion[0]['content'] for completion in completions]
    extracted = [extract_answer(r) for r in responses]
    return [2.0 if r == a else 0.0 for r, a in zip(extracted, answer)]

def format_reward(completions, **kwargs):
    """Reward for proper formatting"""
    import re
    pattern = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
    responses = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, r) for r in responses]
    return [0.5 if match else 0.0 for match in matches]

# Use in model config
config = RFModelConfig(
    reward_funcs=[correctness_reward, format_reward],
    # ... other parameters
)
```

### 多 GPU 支持

RapidFire AI 自动检测并利用所有可用的 GPU。默认情况下，调度程序在 GPU 之间分配独立配置（跨配置数据并行），因此无需特殊设置即可在 `N` GPU 上同时运行 `N` 配置。

对于不适合单个 GPU 的模型，RapidFire AI 还支持 **完全分片数据并行 (FSDP)** 以跨多个 GPU 分片单个配置 - 请参阅下一节。

### 使用 FSDP 进行多 GPU 训练

当模型对于单个 GPU 来说太大时，直接通过 `RFSFTConfig` 或 `RFDPOConfig` 的训练参数启用 FSDP — Hugging Face `TrainingArguments` 公开的相同 `fsdp` 和 `fsdp_config` 字段：

```python
from rapidfireai.automl import RFModelConfig, RFSFTConfig, RFLoraConfig

model_config = RFModelConfig(
    model_name="meta-llama/Llama-3.1-8B-Instruct",
    peft_config=RFLoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    ),
    training_args=RFSFTConfig(
        learning_rate=2e-4,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "sharding_strategy": "FULL_SHARD",
            "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
            "backward_prefetch": "backward_pre",
            "forward_prefetch": True,
            "use_orig_params": False,
            "cpu_ram_efficient_loading": True,
            "offload_params": True,
            "sync_module_states": True,
            "limit_all_gathers": True,
        },
    ),
    model_type="causal_lm",
    model_kwargs={"dtype": "auto"},
)
```

要点：- FSDP 与 RapidFire AI 基于块的调度、IC Ops（停止/恢复/克隆修改，带或不带热启动）以及所有支持的指标跟踪后端透明地配合工作。
- FSDP 与 PEFT / LoRA 完全兼容 — 在保存检查点时，可以跨分片有效地收集 LoRA 适配器权重。
- FSDP 由网格搜索和随机搜索组成：每个扩展配置都有自己的分片训练运行。

**笔记本示例**：
- [SFT with FSDP (lite, small model)](https://github.com/RapidFireAI/rapidfireai/blob/main/tutorial_notebooks/fine-tuning/rf-tutorial-sft-chatqa-fsdp-lite.ipynb)
- [SFT with FSDP (large model)](https://github.com/RapidFireAI/rapidfireai/blob/main/tutorial_notebooks/fine-tuning/rf-tutorial-sft-chatqa-fsdp-large.ipynb)
- [DPO with FSDP](https://github.com/RapidFireAI/rapidfireai/blob/main/tutorial_notebooks/post-training/rf-tutorial-dpo-alignment-fsdp-lite.ipynb)

### 实验跟踪后端

RapidFire AI 支持三个可单独或一起使用的指标记录后端：**MLflow**（本地安装的默认设置）、**TensorBoard**（Google Colab 中的默认设置）和 **Trackio**。

在服务器启动时使用 `--tracking-backends` 标志选择一个或多个后端：

```bash
# MLflow only (default on local installs)
rapidfireai start --tracking-backends mlflow

# TensorBoard only
rapidfireai start --tracking-backends tensorboard

# Any combination
rapidfireai start --tracking-backends mlflow tensorboard trackio
```

等效的环境变量也可用：

- `RF_MLFLOW_ENABLED`（Colab 中默认为 `true` 或 `false`）
- `RF_TENSORBOARD_ENABLED`（Colab 中默认为 `false` 或 `true`）
- `RF_TRACKIO_ENABLED`（默认`false`）

所有三个后端都接收相同的指标（损失、评估分数、学习率等）并尊重 IC Ops 运行生命周期事件，因此您可以使用 Trackio 等轻量级共享以及 MLflow 来构建完整的本地仪表板。### 在 Google Colab 中运行

RapidFire AI 在免费的 Google Colab T4 GPU 上运行，并带有用于 SFT、DPO、GRPO 和 RAG/上下文工程工作流程的教程笔记本。在 Colab 中，TensorBoard 是默认的跟踪后端（为简单起见，禁用了 MLflow），通常的 `rapidfireai init` / `rapidfireai start` 命令直接从笔记本单元运行 - 无需终端访问。

开始吧：[RapidFire AI in Google Colab](http://tinyurl.com/rapidfireai-colab)。

## 最佳实践

### 调整块粒度

`num_chunks`参数控制交换频率：

```python
# Fewer chunks = less overhead, less frequent comparison
experiment.run_fit(..., num_chunks=2)

# More chunks = more overhead, more frequent comparison
experiment.run_fit(..., num_chunks=16)
```

**经验法则**：从`num_chunks=4`开始，并根据数据集大小和配置数量进行调整。

### 内存管理

对于大型模型，使用量化：

```python
from transformers import BitsAndBytesConfig
import torch

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
)

model_kwargs = {
    "quantization_config": bnb_config,
    "device_map": "auto",
}
```

## 性能基准

基于比较顺序训练与 RapidFire AI 并发训练的内部基准：

|场景|连续时间 | RapidFire AI 时间 |加速|
|----------|----------------|--------------------|---------|
| 4 个配置，1 个 GPU | 120 分钟 | 7.5 分钟 | 16× |
| 8 个配置，1 个 GPU | 240 分钟 | 12 分钟 | 20× |
| 4 个配置，2 个 GPU | 60 分钟 | 4 分钟 | 15× |
| 8 个配置，4 个 GPU | 60 分钟 | 3 分钟 | 20× |

*在 NVIDIA A100 40GB 上使用 TinyLlama-1.1B 和 Llama-3.2-1B 型号执行的基准测试*

## 故障排除有关故障排除指南，请参阅[RapidFire AI Troubleshooting Guide](https://oss-docs.rapidfire.ai/en/latest/troubleshooting.html)。

## 其他资源
- **Colab 笔记本**：[RapidFire AI in Google Colab](http://tinyurl.com/rapidfireai-colab)
- **文档**：[oss-docs.rapidfire.ai](https://oss-docs.rapidfire.ai)
- **GitHub**：[RapidFireAI/rapidfireai](https://github.com/RapidFireAI/rapidfireai)
- **PyPI**：[pypi.org/project/rapidfireai](https://pypi.org/project/rapidfireai/)
- **不和谐**：[Join our Discord](https://discord.gg/6vSTtncKNN)
- **教程笔记本**：[GitHub Repository](https://github.com/RapidFireAI/rapidfireai/tree/main/tutorial_notebooks)

在 [official repository](https://github.com/RapidFireAI/rapidfireai) 和 [documentation](https://oss-docs.rapidfire.ai) 中了解有关 RapidFire AI 的更多信息。

### 追踪
https://huggingface.co/docs/trl/v1.20.0/trackio_integration.md