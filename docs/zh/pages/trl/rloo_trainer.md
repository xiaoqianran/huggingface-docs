<!-- huggingface-docs: machine-translated zh-CN from English source -->

# RLOO 训练师

[⟦T856⟧](https://huggingface.co/models?other=rloo,trl)

## 概述

TRL 支持 RLOO Trainer 来训练语言模型，如 [Arash Ahmadian](https://huggingface.co/ArashAhmadian)、Chris Cremer、[Matthias Gallé](https://huggingface.co/mgalle)、[Marzieh Fadaee](https://huggingface.co/MarziehFadaee)、[Julia Kreutzer](https://huggingface.co/JuliaKreutzerCohere)、[Ahmet Üstün](https://huggingface.co/ahmetu) 和 [Sara Hooker](https://huggingface.co/sarahooker) 的论文 [Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://huggingface.co/papers/2402.14740) 中所述。

论文摘要如下：

> 以人类反馈强化学习 (RLHF) 形式进行的人工智能对齐越来越被视为高性能大型语言模型的关键要素。近端策略优化（PPO）已被最近的文献定位为 RLHF RL 部分的规范方法，然而，它涉及高计算成本和敏感的超参数调整。我们认为导致 PPO 发展的大多数激励原则在 RLHF 中不太受实际关注，并主张采用一种计算成本较低的方法来保持甚至提高性能。我们在强化学习的背景下重新审视人类偏好的对齐方式。以简单性为指导原则，我们证明 PPO 的许多组件在 RLHF 环境中是不必要的，并且简单得多的 REINFORCE 式优化变体优于 PPO 和新提出的“无 RL”方法（例如 DPO 和 RAFT）。我们的研究表明，仔细适应法学硕士的对齐特征可以以低成本从在线强化学习优化中受益。

这个训练后的方法是由[Costa Huang](https://github.com/vwxyzjn)贡献的，后来由[Shirin Yamani](https://huggingface.co/ShirinYamani)重构。

## 快速开始

此示例演示如何使用 RLOO 方法训练模型。我们根据 [DeepMath-103K dataset](https://huggingface.co/datasets/trl-lib/DeepMath-103K) 的提示训练[Qwen 0.5B Instruct model](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/DeepMath-103K/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/DeepMath-103K/embed/viewer/default/train?row=0)

下面是训练模型的脚本。 `accuracy_reward` 需要 math-verify，您可以使用 `pip install trl[math_verify]` 安装它。

```python
# train_rloo.py
from datasets import load_dataset
from trl import RLOOTrainer
from trl.rewards import accuracy_reward

dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

trainer = RLOOTrainer(
    model="Qwen/Qwen2-0.5B-Instruct",
    reward_funcs=accuracy_reward,
    train_dataset=dataset,
)
trainer.train()
```

使用以下命令执行脚本：

```bash
torchrun --nproc_per_node 8 train_rloo.py
```

## 深入研究 RLOO 方法

RLOO 是一种在线学习算法，这意味着它通过使用训练模型本身在训练过程中生成的数据来迭代改进。 RLOO 目标背后的直觉是最大化生成的完成的优势，同时确保模型保持接近参考策略。要了解 RLOO 的工作原理，可以将其分为四个主要步骤：**生成补全**、**计算优势**、**估计 KL 散度**和**计算损失**。

![RLOO](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/rloo.png)

### 生成补全在每个训练步骤中，我们对一批提示进行采样，并为每个提示生成一组 \\( G \\) 补全（表示为 \\( o_i \\)）。

### 计算奖励

在 RLOO 中，奖励由两部分组成：奖励模型（或奖励函数）提供的奖励和阻止策略偏离固定参考策略太远的 KL 惩罚

1. 对于每个 \\( G \\) 生成的序列 \\( o_i = (o_{i,1}, \dots, o_{i,T}) \\) 以查询 \\( q \\) 为条件，我们使用奖励模型 \\( R(o_i, q) \\) 计算标量奖励。
2. 同时，我们估计序列上当前策略 \\( \pi_\theta \\) 和固定参考策略 \\( \pi_{\text{ref}} \\) 之间的 KL 散度。序列 \\( o_i \\) 的 KL 估计为：

$$
\mathbb{D}_{\mathrm{KL}}\!\left[\pi_\theta\|\pi_{\mathrm{ref}}\right] = \sum_{t=1}^T \log \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\mathrm{ref}}(o_{i,t} \mid q, o_{i,<t})}.
$$

The final reward assigned to sequence  \\( o_i \\) is then:

$$
r_i = R(o_i, q) - \beta \, \mathbb{D}_{\mathrm{KL}}\!\left[\pi_\theta \|\pi_{\mathrm{ref}}\right],
$$

where  \\( \beta > 0 \\) 控制 KL 惩罚的强度。> [!提示]
> 在纯在线设置中（`num_iterations = 1`，默认），数据由当前策略生成。在这种情况下，KL 惩罚是直接使用当前策略计算的。  
>
> 在更一般的设置中（例如，每批次多个梯度步骤），数据由较早的快照 \\( \pi_{\text{old}} \\) 生成。为了保持惩罚与抽样分布一致，根据该策略定义 KL：
>
> \\( \mathbb{D}_{\mathrm{KL}}\!\left[\pi_{\text{old}} \,\|\, \pi_{\text{ref}}\right]. \\)
>
> 同样，对于采样序列 \\( o \\)，蒙特卡罗估计为：
>
> \\( \mathbb{D}_{\mathrm{KL}}\!\left[\pi_{\text{old}} \|\pi_{\mathrm{ref}}\right] = \sum_{t=1}^T \log \frac{\pi_{\text{old}}(o_{i,t} \mid q, o_{i,<t})}{\pi_{\mathrm{ref}}(o_{i,t} \mid q, o_{i,<t})}. \\)

### Computing the advantage

Once the rewards for each completion have been computed, we calculate a baseline as the average reward of all other samples in the same batch, excluding the current sample. This baseline is used to reduce the variance of the policy gradient estimate. The advantage for each completion is then obtained as the difference between its own reward and this leave-one-out baseline.

Formally, for a batch of G completions, the baseline for completion is:
$$
b_i = \frac{1}{G-1} \sum_{j \neq i} r_j
$$

and then the advantage for each completion is computed as the difference between its reward and the baseline:

$$
A_i = r_i - b_i
$$

### Computing the loss

The REINFORCE loss is simply defined as:

$$
\mathcal{L}_{\text{RLOO}}(\theta) = - \frac{1}{G} \sum_{i=1}^G \hat{A}_i \, \log \pi_\theta(o_i \mid q)
$$

In practice, performing multiple gradient steps on the same batch makes the actions effectively off-policy relative to the current parameters. To correct for this, we introduce the importance sampling ratio. To prevent excessively large updates when the policy changes between sampling and gradient steps, we clip this ratio:

$$
\mathcal{L}_{\text{RLOO}}(\theta) = - \frac{1}{G} \sum_{i=1}^G \min \left( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_\text{old}}(o_i \mid q)} \hat{A}_i, \, \text{clip}\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_\text{old}}(o_i \mid q)}, 1-\epsilon, 1+\epsilon\right) \hat{A}_i \right)
$$

In a fully online, single-step setting (default),  \\( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_\text{old}}(o_i \mid q)} = 1 \\) and this reduces to standard REINFORCE.

> [!注意]
> 与 GRPO 不同，RLOO 不会通过 KL 项反向传播梯度。这里KL纯粹用于奖励塑造：它在`no_grad`下计算并折叠成标量奖励\\(r_i\\)，成为分离优势\\(\hat{A}_i\\)。
>> 换句话说，梯度进入策略的唯一路径是重要性比项 \\( \frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_\text{old}}(o_i \mid q)} \\)，并且 KL 项不会反向传播到策略中。
>
> 相比之下，[GRPO](grpo_trainer) 在其目标中添加了一个显式的、可微分的 KL 项，使用当前策略 \\( \pi_\theta \\) 即时计算，因此其梯度同时流过比率项和 KL 惩罚。

## 记录的指标

在培训和评估时，我们记录以下指标：- `num_tokens`：迄今为止处理的令牌总数，包括提示和完成。
- `step_time`：每个训练步骤（包括生成）所花费的平均时间（以秒为单位）。
- `completions/mean_length`：生成的补全的平均长度。
- `completions/min_length`：生成的补全的最小长度。
- `completions/max_length`：生成的补全的最大长度。
- `completions/mean_terminated_length`：以 EOS 终止的生成完成的平均长度。
- `completions/min_terminated_length`：以 EOS 终止的生成完成的最小长度。
- `completions/max_terminated_length`：以 EOS 终止的生成完成的最大长度。
- `completions/clipped_ratio`：截断（剪辑）完成的比率。
- `rewards/{reward_func_name}/mean`：特定奖励函数的平均奖励。
- `rewards/{reward_func_name}/std`：奖励与特定奖励函数的标准差。
- `reward`：各功能奖励相加后的总体平均奖励（按`reward_weights`加权）。
- `reward_std`：跨函数总奖励的标准差（由`reward_weights`加权），在整个批次上计算。
- `frac_reward_zero_std`：生成批次中奖励标准为零的样本比例，这意味着该提示几乎没有多样性（所有答案都正确或不正确）。- `entropy`：生成的完成中标记预测的平均熵。 （如果`mask_truncated_completions=True`，则排除屏蔽序列标记。）
- `aux_loss`：混合专家模型的负载平衡辅助损失，在按`router_aux_loss_coef`缩放并添加到损失之前。仅当模型是 MoE 模型且 `router_aux_loss_coef` 非零时才记录。
- `kl`：模型和参考模型之间的平均 KL 散度，根据生成的补全计算得出。仅当 `beta` 非零时才记录。
- `clip_ratio/region_mean`：RLOO 目标被剪切以保持在信任区域内的序列概率之比： \\( \text{clip}\left( r_{i}(\theta), 1 - \epsilon_\mathrm{low}, 1 + \epsilon_\mathrm{high} \right)\,, \quad r_{i}(\theta) = \frac{\pi_\theta(o_{i} \mid q)}{\pi_{\theta_{\text{old}}}(o_{i} \mid q)} \\)。较高的值意味着更多的样本被剪裁，这限制了策略 $\pi_\theta$ 可以改变的程度。
- `clip_ratio/low_mean`：在置信域下限上剪切的序列概率的平均比率：\\(r_{i,t}(\theta) < 1 - \epsilon_\mathrm{low}\\).
- ⟦T182⟧: The smallest per-completion clip indicator on the lower bound of the trust region:  \\(r_{i,t}(\theta) < 1 - \epsilon_\mathrm{low}\\).
- ⟦T183⟧: The average ratio of sequence probabilities that were clipped on the upper bound of the trust region:  \\(r_{i,t}(\theta) > 1 + \epsilon_\mathrm{high}\\)。- `clip_ratio/high_max`：信任区域上限的最大每次完成剪辑指示器：\\(r_{i,t}(\theta) > 1 + \epsilon_\mathrm{high}\\)。

## 定制

### 利用 vLLM 驱动的生成加速训练

使用在线方法进行训练时，生成通常是主要瓶颈。为了加速生成，您可以使用[vLLM](https://github.com/vllm-project/vllm)，这是一种适用于法学硕士的高吞吐量、低延迟推理引擎。要启用它，首先使用以下命令安装软件包

```shell
pip install trl[vllm]
```

我们支持在训练期间使用 vLLM 的两种方式：**服务器模式**和**共置模式**。

#### 选项 1：共置模式

在此模式下，vLLM 在训练器进程内运行并与训练模型共享 GPU 内存。这可以避免启动单独的服务器，并且可以提高 GPU 利用率，但可能会导致训练 GPU 上出现内存争用。这是默认模式。

```python
from trl import RLOOConfig

training_args = RLOOConfig(
    ...,
    use_vllm=True,  # vllm_mode="colocate" by default
)
```

#### 选项 2：服务器模式

在此模式下，vLLM 在单独的进程中运行（并使用单独的 GPU），并通过 HTTP 与训练器通信。如果您有用于推理的专用 GPU，那么这是理想的选择。

1. **启动 vLLM 服务器**：

   ```bash
   VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
       --weight-transfer-config '{"backend": "nccl"}' \
       --logprobs-mode processed_logprobs
   ```

2. **在训练脚本中启用服务器模式**：

   ```python
   from trl import RLOOConfig

   training_args = RLOOConfig(
       ...,
       use_vllm=True,
       vllm_mode="server",
   )
   ```> [!警告]
> 确保服务器使用与训练器不同的 GPU，否则您可能会遇到 NCCL 错误。您可以通过 `CUDA_VISIBLE_DEVICES` 环境变量指定要使用的 GPU。

> [!提示]
> 根据模型大小和训练的总体 GPU 内存要求，您可能需要调整 [RLOOConfig](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOConfig) 中的 `vllm_gpu_memory_utilization` 参数，以避免利用率不足或内存不足错误。
>
> 我们提供了[HF Space](https://huggingface.co/spaces/trl-lib/recommend-vllm-memory)来帮助根据您的模型配置和实验设置估计建议的GPU内存利用率。只需如下使用即可获得`vllm_gpu_memory_utilization`推荐：
>
> 
>
> 如果推荐值在您的环境中不起作用，我们建议在推荐值的基础上添加一个小的缓冲区（例如+0.05或+0.1）以确保稳定性。
>
> 如果您仍然发现出现内存不足错误，请将 `vllm_enable_sleep_mode` 设置为 True，并且 vllm 参数和缓存将在优化步骤期间卸载。欲了解更多信息，请参阅[Reducing Memory Usage with vLLM Sleep Mode](reducing_memory_usage#vllm-sleep-mode)。

> [!提示]
> 默认情况下，RLOO 对 vLLM 使用 `MASTER_ADDR=localhost` 和 `MASTER_PORT=12345`，但您可以通过相应设置环境变量来覆盖这些值。

欲了解更多信息，请参阅[Speeding up training with vLLM](speeding_up_training#vllm-for-fast-generation-in-online-methods)。

### RLOO 大规模：在多个节点上训练 70B+ 模型在训练像 **Qwen2.5-72B** 这样的大型模型时，您需要进行多项关键优化，以使训练高效且可跨多个 GPU 和节点进行扩展。这些包括：

- **DeepSpeed ZeRO 第 3 阶段**：ZeRO 利用数据并行性在多个 GPU 和 CPU 之间分配模型状态（权重、梯度、优化器状态），从而减少每个设备上的内存和计算需求。由于大型模型无法适应单个 GPU，因此需要使用 ZeRO Stage 3 来训练此类模型。欲了解更多详情，请参阅[DeepSpeed Integration](deepspeed_integration)。
- **torchrun**：PyTorch 的启动器在每个节点上为每个 GPU 启动一个进程，并通过公共集合点连接它们。欲了解更多详情，请参阅[Distributing Training](distributing_training)。
- **vLLM**：请参阅上一节，了解如何使用 vLLM 来加速生成。

下面是一个示例 SLURM 脚本，用于在多个节点上使用 RLOO 训练 70B 模型。该脚本在 4 个节点上训练模型，并使用第 5 个节点进行 vLLM 驱动的生成。

```sh
#!/bin/bash
#SBATCH --nodes=5
#SBATCH --gres=gpu:8

# Get the list of allocated nodes
NODELIST=($(scontrol show hostnames $SLURM_JOB_NODELIST))

# Assign the first 4 nodes for training and the 5th node for vLLM
TRAIN_NODES="${NODELIST[@]:0:4}"  # Nodes 0, 1, 2, 3 for training
VLLM_NODE="${NODELIST[4]}"  # Node 4 for vLLM

# Run training on the first 4 nodes (Group 1)
srun --nodes=4 --ntasks=4 --nodelist="${NODELIST[@]:0:4}" torchrun \
     --nnodes 4 \
     --nproc_per_node 8 \
     --node_rank $SLURM_PROCID \
     --rdzv_backend c10d \
     --rdzv_endpoint ${NODELIST[0]}:29500 \
     train_rloo.py \
     --server_ip $VLLM_NODE &

# Run vLLM server on the 5th node (Group 2)
srun --nodes=1 --ntasks=1 --nodelist="${NODELIST[4]}" env VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-72B --gpu-memory-utilization 0.9 --tensor-parallel-size 8 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs &

wait
```

```python
import argparse

from datasets import load_dataset
from trl import RLOOTrainer, RLOOConfig

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm_server_host", type=str, default="", help="The server IP")
    args = parser.parse_args()

    # Example dataset from TLDR
    dataset = load_dataset("trl-lib/tldr", split="train")

    # Dummy reward function: count the number of unique characters in the completions
    def reward_num_unique_chars(completions, **kwargs):
        return [len(set(c)) for c in completions]

    training_args = RLOOConfig(
        output_dir="Qwen2.5-72B-RLOO",
        per_device_train_batch_size=4,
        bf16=True,
        deepspeed="examples/deepspeed_configs/zero3.json",
        use_vllm=True,
        vllm_mode="server",
        vllm_server_host=args.vllm_server_host.replace("ip-", "").replace("-", "."),  # from ip-X-X-X-X to X.X.X.X
    )

    trainer = RLOOTrainer(model="Qwen/Qwen2.5-72B", args=training_args, reward_funcs=reward_num_unique_chars, train_dataset=dataset)
    trainer.train()

if __name__=="__main__":
    main()
```

### 使用自定义奖励函数

[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)支持使用自定义奖励函数而不是密集奖励模型。为了确保兼容性，您的奖励函数必须满足以下要求：奖励函数可以是同步 Python 可调用函数，也可以是异步 `async def` 协程。当您提供多个异步奖励函数时，它们会同时等待（通过`asyncio.gather`并行运行），因此它们的延迟会重叠。

1. **输入参数**：
   - 该函数必须接受以下作为关键字参数：
     - `prompts`（包含提示），
     - `completions`（包含生成的补全），
     - `completion_ids`（包含标记化完成），
     - `trainer_state` ([TrainerState](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerState))：训练器的当前状态。这可用于实现动态奖励功能，例如课程学习，其中奖励根据训练进度进行调整。
     - `log_extra`：可调用的`log_extra(column: str, values: list)`，用于向完成表添加额外的列。参见示例 6。
     - `log_metric`：可调用的`log_metric(name: str, value: float)`，用于将标量指标记录为与`kl`、`entropy` 等一起绘制的图。请参阅示例 6。
     - 数据集可能具有的所有列名称（但`prompt`）。例如，如果数据集包含名为 `ground_truth` 的列，则将使用 `ground_truth` 作为关键字参数调用该函数。满足此要求的最简单方法是在函数签名中使用`**kwargs`。
   - 根据数据集格式，输入会有所不同：
     - 对于 [standard format](dataset_formats#standard)、`prompts` 和 `completions` 将是字符串列表。
     - 对于[conversational format](dataset_formats#conversational)，`prompts`和`completions`将是消息字典列表。

2. **返回值**：函数必须返回浮点数列表。每个浮点数代表一次完成对应的奖励。

#### 示例 1：奖励更长的完成时间

以下是奖励较长完成时间的标准格式奖励函数的示例：

```python
def reward_func(completion_ids, **kwargs):
    """Reward function that assigns higher scores to longer completions (in terms of token count)."""
    return [float(len(ids)) for ids in completion_ids]
```

您可以按如下方式测试：

```python
>>> prompts = ["The sky is", "The sun is"]  # not used in the reward function, but the trainer will pass it
>>> completions = [" blue.", " in the sky."]  # not used in the reward function, but the trainer will pass it
>>> completion_ids = [[6303, 13], [304, 279, 12884, 13]]
>>> reward_func(prompts=prompts, completions=completions, completion_ids=completion_ids)
[2.0, 4.0]
```

#### 示例 1.1：奖励更长的完成时间（基于字符数）

与前面的示例相同，但这次奖励函数基于字符数而不是令牌。

```python
def reward_func(completions, **kwargs):
    """Reward function that assigns higher scores to longer completions (in terms of character count)."""
    return [float(len(completion)) for completion in completions]
```

您可以按如下方式测试：

```python
>>> prompts = ["The sky is", "The sun is"]
>>> completions = [" blue.", " in the sky."]
>>> completion_ids = [[6303, 13], [304, 279, 12884, 13]]  # not used in the reward function, but the trainer will pass it
>>> reward_func(prompts=prompts, completions=completions, completion_ids=completion_ids)
[6.0, 12.0]
```

#### 示例 2：以特定格式奖励完成情况下面是一个奖励函数的示例，用于检查完成是否具有特定格式。这个例子的灵感来自于论文[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://huggingface.co/papers/2501.12948)中使用的_formatreward_函数。
它专为对话格式而设计，其中提示和完成由结构化消息组成。

```python
import re

def format_reward_func(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"^<think>.*?</think><answer>.*?</answer>$"
    completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.match(pattern, content) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]
```

您可以按如下方式测试该功能：

```python
>>> prompts = [
...     [{"role": "user", "content": "What is the result of (1 + 2) * 4?"}],
...     [{"role": "user", "content": "What is the result of (3 + 1) * 2?"}],
... ]
>>> completions = [
...     [{"role": "assistant", "content": "<think>The sum of 1 and 2 is 3, which we multiply by 4 to get 12.</think><answer>(1 + 2) * 4 = 12</answer>"}],
...     [{"role": "assistant", "content": "The sum of 3 and 1 is 4, which we multiply by 2 to get 8. So (3 + 1) * 2 = 8."}],
... ]
>>> format_reward_func(prompts=prompts, completions=completions)
[1.0, 0.0]
```

#### 示例 3：根据参考奖励完成情况

下面是一个奖励函数的示例，用于检查完成是否正确。这个例子的灵感来自于论文[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://huggingface.co/papers/2501.12948)中使用的_准确度奖励_函数。
此示例是针对 [standard format](dataset_formats#standard) 设计的，其中数据集包含名为 `ground_truth` 的列。

```python
import re

def reward_func(completions, ground_truth, **kwargs):
    # Regular expression to capture content inside \boxed{}
    matches = [re.search(r"\\boxed\{(.*?)\}", completion) for completion in completions]
    contents = [match.group(1) if match else "" for match in matches]
    # Reward 1 if the content is the same as the ground truth, 0 otherwise
    return [1.0 if c == gt else 0.0 for c, gt in zip(contents, ground_truth)]
```

您可以按如下方式测试该功能：

```python
>>> prompts = ["Problem: Solve the equation $2x + 3 = 7$. Solution:", "Problem: Solve the equation $3x - 5 = 10$."]
>>> completions = [r" The solution is \boxed{2}.", r" The solution is \boxed{6}."]
>>> ground_truth = ["2", "5"]
>>> reward_func(prompts=prompts, completions=completions, ground_truth=ground_truth)
[1.0, 0.0]
```

#### 示例 4：多任务奖励函数

下面是在[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)中使用多个奖励函数的示例。在这个例子中，我们定义了两个特定于任务的奖励函数：`math_reward_func`和`coding_reward_func`。 `math_reward_func` 根据数学问题的正确性来奖励，而 `coding_reward_func` 根据解决方案是否有效来奖励编码问题。

```python
from datasets import Dataset
from trl import RLOOTrainer

# Define a dataset that contains both math and coding problems
dataset = Dataset.from_list(
    [
        {"prompt": "What is 2+2?", "task": "math"},
        {"prompt": "Write a function that returns the sum of two numbers.", "task": "code"},
        {"prompt": "What is 3*4?", "task": "math"},
        {"prompt": "Write a function that returns the product of two numbers.", "task": "code"},
    ]
)

# Math-specific reward function
def math_reward_func(prompts, completions, task, **kwargs):
    rewards = []
    for prompt, completion, t in zip(prompts, completions, task):
        if t == "math":
            # Calculate math-specific reward
            correct = check_math_solution(prompt, completion)
            reward = 1.0 if correct else -1.0
            rewards.append(reward)
        else:
            # Return None for non-math tasks
            rewards.append(None)
    return rewards

# Coding-specific reward function
def coding_reward_func(prompts, completions, task, **kwargs):
    rewards = []
    for prompt, completion, t in zip(prompts, completions, task):
        if t == "code":
            # Calculate coding-specific reward
            works = test_code_solution(prompt, completion)
            reward = 1.0 if works else -1.0
            rewards.append(reward)
        else:
            # Return None for non-coding tasks
            rewards.append(None)
    return rewards

# Use both task-specific reward functions
trainer = RLOOTrainer(
    model="Qwen/Qwen2-0.5B-Instruct",
    reward_funcs=[math_reward_func, coding_reward_func],
    train_dataset=dataset,
)

trainer.train()
```在此示例中，`math_reward_func`和`coding_reward_func`设计用于处理包含数学和编码问题的混合数据集。数据集中的`task`列用于确定对每个问题应用哪个奖励函数。如果数据集中的样本没有相关的奖励函数，则奖励函数将返回`None`，[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)将继续执行有效的函数和任务。这使得[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)能够处理具有不同适用性的多种奖励功能。

请注意，[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)将忽略奖励函数返回的`None`奖励，仅考虑相关函数返回的奖励。这确保了模型针对相关任务进行训练，并忽略没有相关奖励函数的任务。

#### 示例 5：异步奖励函数

自定义奖励函数也可以定义为 `async def` 协程。如果您的奖励取决于缓慢的 I/O（例如，调用远程服务），这非常有用。当您传递多个异步奖励函数时，[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)会同时执行它们，因此它们的延迟会重叠。

下面是模拟 I/O 绑定操作的异步奖励函数的最小示例：

```python
import asyncio

async def async_reward_func(prompts, completions, **kwargs):
    # Simulate an I/O-bound call (e.g., HTTP request, database lookup)
    await asyncio.sleep(0.01)
    # Simple toy reward: 1.0 if the completion is non-empty, else 0.0
    return [1.0 if completion else 0.0 for completion in completions]
```#### 示例 6：记录额外的列和指标

下面是奖励函数的示例，它将额外的列记录到完成表中，并将标量指标记录为绘图。

```python
import re

def reward_func(completions, ground_truth, log_extra=None, log_metric=None, **kwargs):
    extracted = [re.search(r"\\boxed\{(.*?)\}", c) for c in completions]
    extracted = [m.group(1) if m else None for m in extracted]
    rewards = [1.0 if e == gt else 0.0 for e, gt in zip(extracted, ground_truth)]

    if log_extra:
        log_extra("golden_answer", list(ground_truth))
        log_extra("extracted_answer", [e or "[none]" for e in extracted])

    if log_metric:
        log_metric("accuracy", sum(rewards) / len(rewards))

    return rewards
```

#### 将奖励函数传递给训练器

要使用您的自定义奖励函数，请将其传递给[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)，如下所示：

```python
from trl import RLOOTrainer

trainer = RLOOTrainer(
    reward_funcs=reward_func,
    ...,
)
```

您可以将多个奖励函数作为列表传递；该列表可能包括同步和异步函数：

```python
from trl import RLOOTrainer

trainer = RLOOTrainer(
    reward_funcs=[reward_func, async_reward_func1, async_reward_func2],
    ...,
)
```

奖励将计算为每个函数奖励的总和，或者如果配置中提供了`reward_weights`，则计算为加权总和。

请注意，[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)支持多种不同类型的奖励功能。有关更多详细信息，请参阅参数文档。

## 训练视觉语言模型

RLOO 支持在包含文本和图像的多模态数据集上训练视觉语言模型 (VLM)。

### 支持的型号

测试用：

- **Gemma3** — 例如，`google/gemma-3-4b-it`
- **LLaVA-NeXT** — 例如，`llava-hf/llava-v1.6-mistral-7b-hf`
- **Qwen2-VL** — 例如，`Qwen/Qwen2-VL-2B-Instruct`
- **Qwen2.5-VL** — 例如，`Qwen/Qwen2.5-VL-3B-Instruct`
- **SmolVLM2** — 例如，`HuggingFaceTB/SmolVLM2-2.2B-Instruct`> [!提示]
> 不保证与所有 VLM 的兼容性。如果您认为应该支持某个模型，请随时在 GitHub 上提出问题 - 或者更好的是，提交包含所需更改的拉取请求。

### 快速开始

使用 [rloo\_vlm.py](https://github.com/huggingface/trl/blob/main/examples/rloo_visual_math/rloo_visual_math.py) 微调 VLM。 [⟦T228⟧](https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified) 训练命令示例：

```bash
torchrun --nproc_per_node 8 examples/rloo_visual_math/rloo_visual_math.py \
  --deepspeed examples/deepspeed_configs/zero3.json \
  --model_name_or_path Qwen/Qwen2.5-VL-3B-Instruct \
  --output_dir rloo-Qwen2.5-VL-3B-Instruct \
  --learning_rate 1e-5 \
  --dtype bfloat16 \
  --max_completion_length 1024 \
  --use_vllm \
  --vllm_mode colocate \
  --use_peft \
  --lora_target_modules "q_proj", "v_proj" \
  --log_completions
```

### 配置提示

- 在视觉语言投影层上使用 LoRA
- 启用 4 位量化以减少内存使用
- VLM 是内存密集型的 — 从较小的批量大小开始
- 大多数型号与 vLLM 兼容（`server` 和 `colocate` 模式）

### 数据集格式

每个训练样本应包括：

- `prompt`：通过处理器的聊天模板格式化的文本
- `image`/`images`：PIL 图像或 PIL 图像列表

训练器通过模型的图像处理器自动处理图像到张量的转换。

## RLOOTrainer[[trl.RLOOTrainer]]

#### trl.RLOOTrainer[[trl.RLOOTrainer]]

```python
trl.RLOOTrainer(model: str | PreTrainedModel | PeftModel, reward_funcs: str | transformers.modeling_utils.PreTrainedModel | collections.abc.Callable[..., list[float | None]] | list[str | transformers.modeling_utils.PreTrainedModel | collections.abc.Callable[..., list[float | None]]], args: trl.trainer.rloo_config.RLOOConfig | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | datasets.dataset_dict.DatasetDict | datasets.dataset_dict.IterableDatasetDict | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, reward_processing_classes: transformers.tokenization_utils_base.PreTrainedTokenizerBase | list[transformers.tokenization_utils_base.PreTrainedTokenizerBase] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/rloo_trainer.py#L120)

**参数：**model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel) or [PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) ：要训练的模型。可以是： - 字符串，即在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用`<ModelArchitecture>.from_pretrained`（其中`<ModelArchitecture>`源自模型配置）以及`args.model_init_kwargs`中的关键字参数加载模型。如果`args.model_init_kwargs`中未指定`dtype`，则默认为`float32`。这与 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.from_pretrained) 不同，其中（自 Transformers v5 起）dtype 是从模型配置推断的。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象。仅支持因果语言模型。 - 一个[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)对象。仅支持因果语言模型。reward_funcs (`RewardFunc | list[RewardFunc]`) ：用于计算奖励的奖励函数。为了计算奖励，我们使用提示和完成来调用所有奖励函数，并对奖励进行求和。可以是： - 单个奖励函数，例如： - 字符串：huggingface.co 上模型存储库内托管的预训练模型的 *模型 ID*，或包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForSequenceClassification.from_pretrained) 和 `num_labels=1` 以及 `args.model_init_kwargs` 中的关键字参数加载模型。 - [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象：仅支持序列分类模型。 - 自定义奖励函数：该函数提供提示和生成的完成，以及数据集中的任何其他列。它应该返回奖励列表。自定义奖励函数可以是同步或异步的，并且当奖励不适用于这些样本时也可以返回`None`。这对于多任务训练非常有用，其中不同的奖励函数适用于不同类型的样本。当奖励函数为样本返回 `None` 时，该奖励函数将从该样本的奖励计算中排除。欲了解更多详情，请参阅[Using a custom reward function](#using-a-custom-reward-function)。  训练师的状态也是o 传递给奖励函数。训练器的状态是[TrainerState](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerState)的实例，可以通过访问奖励函数签名的`trainer_state`参数来访问。 - 奖励函数列表，其中每个项目可以独立地是上述任何类型。允许在列表中混合不同类型（例如，字符串模型 ID 和自定义奖励函数）。

args（[RLOOConfig](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。它必须包含一列 `"prompt"`。数据集中的任何其他列都将被忽略。示例的格式可以是： - [Standard](dataset_formats#standard)：每个示例都包含纯文本。 - [Conversational](dataset_formats#conversational)：每个样本都包含结构化消息（例如角色和内容）。  当`train_dataset`是[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)（例如流数据集）时，`max_steps`必须在训练参数中设置，因为它的长度无法推断，并且需要训练步骤的总数来限制训练循环并配置学习率调度器。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset), [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict), [IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 或 `dict[str, Dataset | IterableDataset]`, *可选*) ：用于评估的数据集。必须满足与`train_dataset`相同的要求。处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。填充边必须设置为“左”。如果`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)的模型名称加载处理类。必须设置填充令牌`tokenizer.pad_token`。如果处理类没有设置填充标记，则`tokenizer.eos_token`将用作默认值。

奖励_处理_类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或`list[PreTrainedTokenizerBase]`，*可选*）：与`reward_funcs`中指定的奖励函数对应的处理类。可以是： - 单个处理类：当 `reward_funcs` 仅包含一个奖励函数时使用。 - 处理类列表：必须与`reward_funcs`中奖励函数的顺序和长度相匹配。如果设置为`None`，或者如果对应于[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)的列表元素是`None`，则使用[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)自动加载模型的分词器。对于`reward_funcs`中属​​于自定义奖励函数的元素（不是[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)），`reward_processing_classes`中的相应条目将被忽略。

回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的 `AdamW` 实例以及由 [get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup) 给出的由 `args` 控制的调度程序。

quantization_config（[BitsAndBytesConfig](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/quantization#transformers.BitsAndBytesConfig)，*可选*）：从模型标识符加载模型时使用的量化配置。与`peft_config`结合进行QLoRA训练。如果模型已实例化，则忽略。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。

强化留一法 (RLOO) 方法的培训师。该算法最初在论文[Back to
Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in
LLMs](https://huggingface.co/papers/2402.14740)中提出。

示例：

```python
>>> from trl import RLOOTrainer
>>> from trl.rewards import accuracy_reward
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

>>> trainer = RLOOTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     reward_funcs=accuracy_reward,
...     train_dataset=dataset,
... )
>>> trainer.train()
```

#### 火车[[trl.RLOOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.RLOOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.RLOOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的 🤗 模型中心。

## RLOOConfig[[trl.RLOOConfig]]

#### trl.RLOOConfig[[trl.RLOOConfig]]

```python
trl.RLOOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool | None = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, disable_dropout: bool = False, num_generations: int | None = 2, num_generations_eval: int | None = None, max_completion_length: int | None = 512, ds3_gather_for_generation: bool = True, shuffle_dataset: bool | None = True, pad_to_multiple_of: int | str | None = 'auto', generation_batch_size: int | None = None, steps_per_generation: int | None = None, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, generation_kwargs: dict | str | None = None, chat_template_kwargs: dict | str | None = None, repetition_penalty: float = 1.0, cache_implementation: str | None = None, use_vllm: bool = False, vllm_mode: str = 'colocate', vllm_model_impl: str = 'vllm', vllm_enable_sleep_mode: bool = False, vllm_structured_outputs_regex: str | None = None, vllm_server_base_url: str | None = None, vllm_server_host: str = '0.0.0.0', vllm_server_port: int = 8000, vllm_server_timeout: float = 240.0, vllm_group_port: int = 51216, vllm_gpu_memory_utilization: float = 0.3, vllm_max_model_length: int | None = None, vllm_tensor_parallel_size: int = 1, beta: float = 0.05, num_iterations: int = 1, epsilon: float = 0.2, epsilon_high: float | None = None, reward_weights: list[float] | None = None, normalize_advantages: bool = False, reward_clip_range: tuple[float, float] | None = None, mask_truncated_completions: bool = False, sync_ref_model: bool = False, ref_model_mixup_alpha: float = 0.6, ref_model_sync_steps: int = 512, log_completions: bool = False, log_multimodal: bool = True, num_completions_to_print: int | None = None, log_unique_prompts: bool = False, use_transformers_continuous_batching: bool = False, transformers_continuous_batching_config: dict | str | None = None, use_transformers_paged: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/rloo_config.py#L25)

**控制模型和参考模型的参数：**

model_init_kwargs（`str`或`dict[str, Any]`，*可选*）：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，当[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)。也适用于奖励模型和奖励标记器负载。router_aux_loss_coef（`float`，*可选*）：混合专家（MoE）模型的负载平衡辅助损失系数，添加到具有此权重的训练损失中。如果未设置，则使用模型配置声明的值。设置为`0.0`以禁用它。与非 MoE 型号一起使用时失败。

disable_dropout (`bool`, *可选*, 默认为`False`) : 是否禁用模型中的dropout。这对于使用参考模型进行训练非常有用，因为它可以防止模型为同一输入生成不同的对数概率。

**控制数据预处理的参数：**

remove_unused_columns (`bool`, *可选*, 默认为`False`) : 是否只保留数据集中的`"prompt"`列。如果您使用的自定义奖励函数需要`"prompts"`和`"completions"`以外的任何列，则应将其保留为`False`。

num_ Generations (`int`，*可选*，默认为`2`)：每个提示采样的代数。有效批量大小 (num_processes * per_device_batch_size *gradient_accumulation_steps) 必须能被该值整除。num_ Generations_eval (`int`, *可选*) ：评估期间采样的代数。这允许在评估期间使用更少的代数以节省计算。如果`None`，则使用`num_generations`的值。

max_completion_length（`int`或`None`，*可选*，默认为`512`）：生成的补全的最大长度。

ds3_gather_for_ Generation（`bool`，*可选*，默认为`True`）：此设置适用于 DeepSpeed ZeRO-3。如果启用，则会收集策略模型权重以进行生成，从而提高生成速度。然而，禁用此选项允许训练模型超过单个 GPU 的 VRAM 容量，尽管代价是生成速度较慢。禁用此选项与 vLLM 生成不兼容。

shuffle_dataset (`bool`，*可选*，默认为`True`)：是否对训练数据集进行混洗。pad_to_multiple_of（`int`或`str`，*可选*，默认为`"auto"`）：如果设置，提示ID和完成ID将被填充到该值的倍数。在 Neuron (AWS Trainium) 上，`"auto"` 填充为 128 的倍数，每个输入形状编译一次，并在计算能力 9.x 或 10.x（H100、B200）的 NVIDIA GPU 上进行 SDPA 关注，其中 cuDNN 在主机内存中保留每个输入形状的图形。它不会填充到其他地方。

**控制生成的参数：**

Generation_batch_size (`int`, *可选*) ：用于生成的批次大小。如果`None`，则默认为有效训练批量大小：`per_device_train_batch_size * num_processes * steps_per_generation`。换句话说，每个优化步骤处理一个生成批次。与`steps_per_generation`互斥。

steps_per_ Generation (`int`, *可选*) ：每代的步数。如果`None`，则默认为`gradient_accumulation_steps`。与`generation_batch_size`互斥。

温度（`float`，*可选*，默认为`1.0`）：采样温度。温度越高，完成的随机性越大。top_p (`float`，*可选*，默认为`1.0`)：控制要考虑的顶部标记的累积概率的浮点。必须在 (0, 1] 中。设置为 `1.0` 以考虑所有标记。

top_k（`int`，*可选*，默认为`0`）：为 top-k 过滤保留的最高概率词汇标记的数量。如果`0`，则禁用top-k-过滤并考虑所有标记。

min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 `0.0` 和 `1.0` 之间的值。典型值在`0.01-0.2`范围内。

Generation_kwargs (`dict[str, Any]`, *可选*) ：在采样完成时传递给[GenerationConfig](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/text_generation#transformers.GenerationConfig)（如果使用变压器）或`SamplingParams`（如果使用vLLM）的附加关键字参数。这可以用于进一步自定义生成行为，例如设置`suppress_tokens`、`num_beams`等。如果它包含与其他生成参数冲突的键（如`min_p`、`top_p`等），它们将覆盖它们。

chat_template_kwargs (`dict[str, Any]`, *可选*) ：生成补全时传递给 `apply_chat_template` 函数的附加关键字参数。repetition_penalty (`float`，*可选*，默认为 `1.0`) ：根据新标记是否出现在提示和迄今为止生成的文本中来惩罚新标记的浮点数。值 > `1.0` 鼓励模型使用新代币，而值 < ⟦T365⟧ encourage the model to repeat tokens.

cache_implementation (⟦T366⟧, *optional*) : Implementation of the cache method for faster generation when ⟦T367⟧ is set to ⟦T368⟧.

**Parameters that control generation acceleration powered by vLLM:**

use_vllm (⟦T369⟧, *optional*, defaults to ⟦T370⟧) : Whether to use vLLM for generating completions. If set to ⟦T371⟧, the trainer will use vLLM for generation instead of the default model.generate(). Requires ⟦T372⟧ to be installed.

vllm_mode (⟦T373⟧, *optional*, defaults to ⟦T374⟧) : Mode to use for vLLM integration when ⟦T375⟧ is set to ⟦T376⟧. Must be one of ⟦T377⟧ or ⟦T378⟧.  - ⟦T379⟧: The trainer will send generation requests to a separate vLLM server. Make sure a vLLM server is running (start with ⟦T380⟧). - ⟦T381⟧: vLLM will run in the same process and share the training GPUs. This avoids the need for a separate server but may cause resource contention with training.

vllm_model_impl (⟦T382⟧, *optional*, defaults to ⟦T383⟧) : Model implementation to use for vLLM. Must be one of ⟦T384⟧ or ⟦T385⟧. ⟦T386⟧: Use the ⟦T387⟧ backend for model implementation. ⟦T388⟧: Use the ⟦T389⟧ library for model implementation.

vllm_enable_sleep_mode (⟦T390⟧, *optional*, defaults to ⟦T391⟧) : Enable vLLM sleep mode to offload weights/cache during the optimizer step. Keeps GPU memory usage low, but waking the engine adds host–device transfer latency.

vllm_structured_outputs_regex (⟦T392⟧, *optional*) : Regex for vLLM structured outputs. If ⟦T393⟧ (default), structured outputs is disabled.

**Parameters that control the vLLM server (only used when ⟦T394⟧ is ⟦T395⟧):**

vllm_server_base_url (⟦T396⟧, *optional*) : Base URL for the vLLM server (e.g., ⟦T397⟧). If provided, ⟦T398⟧ and ⟦T399⟧ are ignored.

vllm_server_host (⟦T400⟧, *optional*, defaults to ⟦T401⟧) : Host of the vLLM server to connect to. Ignored if ⟦T402⟧ is provided.

vllm_server_port (⟦T403⟧, *optional*, defaults to ⟦T404⟧) : Port of the vLLM server to connect to. Ignored if ⟦T405⟧ is provided.

vllm_server_timeout (⟦T406⟧, *optional*, defaults to ⟦T407⟧) : Total timeout duration in seconds to wait for the vLLM server to be up. If the server is not up after the timeout, a ⟦T408⟧ is raised.

vllm_group_port (⟦T409⟧, *optional*, defaults to ⟦T410⟧) : Port number for the weight update group. This is used to communicate with the vLLM server. Unless the port is occupied, there is no need to change it.

**Parameters that control colocated vLLM execution (only used when ⟦T411⟧ is ⟦T412⟧):**

vllm_gpu_memory_utilization (⟦T413⟧, *optional*, defaults to ⟦T414⟧) : Control the GPU memory utilization for vLLM. This setting only applies when ⟦T415⟧ is set to ⟦T416⟧. If you are using ⟦T417⟧, this parameter must be passed separately when launching the vLLM server via the ⟦T418⟧ flag.

vllm_max_model_length (⟦T419⟧, *optional*) : Context window for vLLM. Set it to at least the maximum prompt length in the dataset plus ⟦T420⟧; if omitted, it is inferred from the model config.

vllm_tensor_parallel_size (⟦T421⟧, *optional*, defaults to ⟦T422⟧) : Control the tensor parallel size for vLLM. This setting only applies when ⟦T423⟧ is set to ⟦T424⟧. If you are using ⟦T425⟧, this parameter must be passed separately when launching the vLLM server via the ⟦T426⟧ flag.

**Parameters that control the training:**

beta (⟦T427⟧, *optional*, defaults to ⟦T428⟧) : KL coefficient. If ⟦T429⟧, the reference model is not loaded, reducing memory usage and improving training speed.

num_iterations (⟦T430⟧, *optional*, defaults to ⟦T431⟧) : Number of iterations per batch (denoted as μ in the algorithm).

epsilon (⟦T432⟧, *optional*, defaults to ⟦T433⟧) : Epsilon value for clipping.

epsilon_high (⟦T434⟧, *optional*) : Upper-bound epsilon value for clipping. If not specified, it defaults to the same value as the lower-bound specified in argument ⟦T435⟧. Paper ⟦T946⟧ recommends ⟦T436⟧.

reward_weights (⟦T437⟧, *optional*) : Weights for each reward function. Must match the number of reward functions. If ⟦T438⟧, all rewards are weighted equally with weight ⟦T439⟧.

normalize_advantages (⟦T440⟧, *optional*, defaults to ⟦T441⟧) : Whether to normalize advantages. Normalization is done per generation batch to have mean ⟦T442⟧ and standard deviation of ⟦T443⟧.

reward_clip_range (⟦T444⟧, *optional*) : Clip range for rewards as (min, max). If ⟦T445⟧, no clipping is applied.

mask_truncated_completions (⟦T446⟧, *optional*, defaults to ⟦T447⟧) : When enabled, truncated completions are excluded from the loss calculation, preventing them from being incorrectly penalized and introducing noise during training. According to the ⟦T947⟧ paper, this is a good practice for training stability.

sync_ref_model (⟦T448⟧, *optional*, defaults to ⟦T449⟧) : Whether to synchronize the reference model with the active model every ⟦T450⟧ steps, using the ⟦T451⟧ parameter. This synchronization originates from the ⟦T948⟧ paper.

ref_model_mixup_alpha (⟦T452⟧, *optional*, defaults to ⟦T453⟧) : α parameter from the ⟦T949⟧ paper, which controls the mix between the current policy and the previous reference policy during updates. The reference policy is updated according to the equation: ⟦T454⟧. To use this parameter, you must set ⟦T455⟧.

ref_model_sync_steps (⟦T456⟧, *optional*, defaults to ⟦T457⟧) : τ parameter from the ⟦T950⟧ paper, which determines how frequently the current policy is synchronized with the reference policy. To use this parameter, you must set ⟦T458⟧.

**Parameters that control the logging:**

log_completions (⟦T459⟧, *optional*, defaults to ⟦T460⟧) : Whether to log a sample of (prompt, completion) pairs every ⟦T461⟧ steps. If ⟦T462⟧ is installed, it prints the sample. If ⟦T463⟧ and/or ⟦T464⟧ logging is enabled, it logs it to ⟦T465⟧ and/or ⟦T466⟧.

log_multimodal (⟦T467⟧, *optional*, defaults to ⟦T468⟧) : Whether to log multimodal content (images, videos, etc.) together with completions. Disable this to reduce log size when using high-resolution multimodal data.

num_completions_to_print (⟦T469⟧, *optional*) : Number of completions to print with ⟦T470⟧. If ⟦T471⟧, all completions are logged.

log_unique_prompts (⟦T472⟧, *optional*, defaults to ⟦T473⟧) : Whether to log unique prompts. If ⟦T474⟧, only unique prompts are logged. If ⟦T475⟧, all prompts are logged.

**Parameters that control generation acceleration powered by transformers continuous batching:**

use_transformers_continuous_batching (⟦T476⟧, *optional*, defaults to ⟦T477⟧) : Whether to use transformers' continuous batching engine for generating completions. Requires ⟦T478⟧.

transformers_continuous_batching_config (⟦T479⟧, *optional*) : Keyword arguments for ⟦T480⟧.

**Deprecated parameters:**

use_transformers_paged :   Parameter ⟦T481⟧ is deprecated and will be removed in v2.0.0. Use ⟦T482⟧ instead.  

Configuration class for the ⟦T951⟧.

This class includes only the parameters that are specific to RLOO training. For a full list of training arguments,
please refer to the ⟦T952⟧ documentation. Note that default values in this class may
differ from those in ⟦T953⟧.

Using ⟦T954⟧ we can turn this class into
⟦T955⟧ arguments that can be specified on the
command line.

> [!NOTE]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。

## 参考文献

1.[RLOO Paper](https://openreview.net/pdf?id=r1lgTGL5DE)
2.[Paper Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs](https://huggingface.co/papers/2402.14740)
3.[Paper - REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models](https://huggingface.co/papers/2501.03262)
4.[Blog Post - Putting RL back in RLHF](https://huggingface.co/blog/putting_rl_back_in_rlhf_with_rloo)
5.[Blog Post - Unraveling RLHF and Its Variants: Progress and Practical Engineering Insights](https://hijkzzz.notion.site/unraveling-rlhf-and-its-variants-engineering-insights#147d9a33ecc9806090f3d5c749d31f05)
6.[Youtube - RLOO: A Cost-Efficient Optimization for Learning from Human Feedback in LLMs](https://www.youtube.com/watch?v=86asXGPK6RU&ab_channel=BuzzRobot)

## 旧实现的迁移指南（0.21 及以下）

随着版本 0.22.0 的发布，我们对 [RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer) 进行了改进，使其与库中的其他在线培训师（例如 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)）更加一致。这个新的实现对训练器的配置参数和整体结构进行了一些更改。
以下是 [RLOOConfig](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOConfig) 的主要变更摘要：| TRL ≤ 0.21.x | TRL ≥ 0.22.0 |
| --- | --- |
| `rloo_k` |更名为`num_generations` |
| `cliprange` |更名为`epsilon` |
| `kl_coef` |更名为`beta` |
| `exp_name` |更名为`run_name`。使用 `run_name = f"{exp_name}__{seed}__{int(time.time())}"` 复制旧行为 |
| `normalize_reward` |更名为`normalize_advantages`。注意：这始终是标准化的优点（尽管是旧名称）|
| `num_ppo_epochs` |重命名为`num_iterations`（默认：`1`）|
| `token_level_kl` | **删除** – KL 现在仅在序列级别计算 |
| `dataset_num_proc` | **已删除** – 未使用 |
| `num_mini_batches` |更名为`steps_per_generation` |
| `total_episodes` |使用 `max_steps=total_episodes / gradient_accumulation_steps` 代替 |
| `local_rollout_forward_batch_size` | **已删除** – 现在自动设置为 `per_device_train_batch_size` （或在评估过程中设置为 `per_device_eval_batch_size`）|
| `num_sample_generations` | **删除** – 使用`logging_steps`控制发电记录频率 |
| `response_length` |重命名为`max_completion_length`（默认：`512`）|
| `stop_token` | **删除** |
| `stop_token_id` | **删除** – 使用 `processing_class.eos_token_id` 代替 |
| `missing_eos_penalty` | **删除** – 使用自定义奖励函数进行复制，检查 `eos_token_id` 是否在 `completion_ids` |

以下是 [RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer) 的主要变更摘要：| TRL ≤ 0.21.x | TRL ≥ 0.22.0 |
| --- | --- |
| `config` |更名为`args` |
| `reward_model` |更名为`reward_funcs`，现已支持奖励模型和自定义奖励功能 |
| `policy` |更名为`model` |
| `ref_policy` | **删除** – 参考模型现在自动从 `model` | 创建
| `data_collator` | **删除** |

### SFT
https://huggingface.co/docs/trl/v1.20.0/sft_trainer.md

#SFT 训练师

[⟦T858⟧](https://huggingface.co/models?other=sft,trl)[⟦T859⟧](https://huggingface.co/learn/smol-course/unit1/1)

## 概述

TRL 支持监督微调 (SFT) 训练器来训练语言模型。

[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 本身不支持 DiffusionGemma 等扩散模型，但可以轻松扩展以实现此目的，请参阅 [block-diffusion SFT example](https://github.com/huggingface/trl/blob/main/examples/sft_diffusion_gemma/sft_diffusion_gemma.py)。

这个训练后的方法是[Younes Belkada](https://huggingface.co/ybelkada)贡献的。

## 快速开始

此示例演示如何使用 TRL 的 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 训练语言模型。我们在 [Capybara dataset](https://huggingface.co/datasets/trl-lib/Capybara) 上训练了 [Qwen 3 0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 模型，这是一个紧凑、多样化的多轮数据集，用于基准推理和泛化。

```python
from trl import SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

[https://trl-lib-trackio.hf.space/?project=trl-documentation&metrics=train*&sidebar=hidden&runs=sft_qwen3-0.6B_capybara](https://trl-lib-trackio.hf.space/?project=trl-documentation&metrics=train*&sidebar=hidden&runs=sft_qwen3-0.6B_capybara)

## 预期的数据集类型和格式

SFT 支持[language modeling](dataset_formats#language-modeling) 和[prompt-completion](dataset_formats#prompt-completion) 数据集。 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 与[standard](dataset_formats#standard) 和[conversational](dataset_formats#conversational) 数据集格式兼容。当提供对话数据集时，培训师将自动将聊天模板应用到数据集。```python
# Standard language modeling
{"text": "The sky is blue."}

# Conversational language modeling
{"messages": [{"role": "user", "content": "What color is the sky?"},
              {"role": "assistant", "content": "It is blue."}]}

# Standard prompt-completion
{"prompt": "The sky is",
 "completion": " blue."}

# Conversational prompt-completion
{"prompt": [{"role": "user", "content": "What color is the sky?"}],
 "completion": [{"role": "assistant", "content": "It is blue."}]}
```

如果您的数据集不是这些格式之一，您可以对其进行预处理以将其转换为预期格式。以下是 [FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT) 数据集的示例：

```python
from datasets import load_dataset

dataset = load_dataset("FreedomIntelligence/medical-o1-reasoning-SFT", "en")

def preprocess_function(example):
    return {
        "prompt": [{"role": "user", "content": example["Question"]}],
        "completion": [
            {"role": "assistant", "content": f"<think>{example['Complex_CoT']}</think>{example['Response']}"}
        ],
    }

dataset = dataset.map(preprocess_function, remove_columns=["Question", "Response", "Complex_CoT"])
print(next(iter(dataset["train"])))
```

```json
{
    "prompt": [
        {
            "content": "Given the symptoms of sudden weakness in the left arm and leg, recent long-distance travel, and the presence of swollen and tender right lower leg, what specific cardiac abnormality is most likely to be found upon further evaluation that could explain these findings?",
            "role": "user",
        }
    ],
    "completion": [
        {
            "content": "<think>Okay, let's see what's going on here. We've got sudden weakness [...] clicks into place!</think>The specific cardiac abnormality most likely to be found in [...] the presence of a PFO facilitating a paradoxical embolism.",
            "role": "assistant",
        }
    ],
}
```

## 深入研究 SFT 方法

有监督微调（SFT）是使语言模型适应目标数据集的最简单且最常用的方法。该模型使用输入和输出序列对以完全监督的方式进行训练。目标是最小化目标序列的负对数似然 (NLL)，以输入为条件。

本节详细介绍了 SFT 在实践中的工作原理，涵盖关键步骤：**预处理**、**标记化**和**损失计算**。

### 预处理和标记化

在训练期间，每个示例都应包含一个**文本字段**或**（提示，完成）**对，具体取决于数据集格式。有关预期格式的更多详细信息，请参阅[Dataset formats](dataset_formats)。
[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 使用模型的分词器对每个输入进行分词。如果分别提供提示和完成，则它们会在标记化之前连接起来。

### 计算损失

![sft_figure](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/sft_figure.png)

SFT中使用的损失是**代币级别的交叉熵损失**，定义为：$$
\mathcal{L}_{\text{SFT}}(\theta) = - \sum_{t=1}^{T} \log p_\theta(y_t \mid y_{<t}),
$$

where  \\( y_t \\) is the target token at timestep  \\( t \\), and the model is trained to predict the next token given the previous ones. In practice, padding tokens are masked out during loss computation.

> [!TIP]
> 论文[On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification](https://huggingface.co/papers/2508.05629)提出了一种替代损失函数，称为**动态微调（DFT）**，旨在通过纠正奖励信号来提高泛化能力。该方法可以通过在[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)中设置`loss_type="dft"`来启用。欲了解更多详情，请参阅[Paper Index - Dynamic Fine-Tuning](paper_index#on-the-generalization-of-sft-a-reinforcement-learning-perspective-with-reward-rectification)。

### 标签移位和屏蔽

在训练期间，损失是使用 **one-token shift** 计算的：模型被训练为根据所有先前的标记来预测序列中的每个标记。具体来说，将输入序列右移一位以形成目标标签。
通过将忽略索引（默认值：`-100`）应用于相应的位置，在损失计算中忽略填充标记（如果存在）。这确保了损失仅集中在有意义的、非填充的令牌上。

## 记录的指标

在培训和评估时，我们记录以下指标：- `global_step`：迄今为止采取的优化器步骤总数。
- `epoch`：当前纪元数，基于数据集迭代。
- `num_tokens`：迄今为止处理的令牌总数。
- `loss`：在当前记录间隔内对非屏蔽标记计算的平均交叉熵损失。
- `entropy`：模型预测的令牌分布在非屏蔽令牌上的平均熵。
- `aux_loss`：混合专家模型的负载平衡辅助损失，在按`router_aux_loss_coef`缩放并添加到损失之前。仅当模型是 MoE 模型且 `router_aux_loss_coef` 非零时才记录。
- `mean_token_accuracy`：模型的 top-1 预测与真实标记匹配的非屏蔽标记的比例。
- `learning_rate`：当前学习率，如果使用调度器，则可能会动态变化。
- `grad_norm`：梯度的 L2 范数，在梯度裁剪之前计算。

## 定制

### 模型初始化

您可以直接将`from_pretrained()`方法的kwargs传递给[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)。例如，如果您想以不同的精度加载模型，类似于

```python
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
```

您可以通过将 `model_init_kwargs={"dtype": torch.bfloat16}` 参数传递给 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 来实现。

```python
from trl import SFTConfig

training_args = SFTConfig(
    model_init_kwargs={"dtype": torch.bfloat16},
)
```

请注意，支持 `from_pretrained()` 的所有关键字参数。

＃＃＃ 包装[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)支持_示例打包_，将多个示例打包在同一输入序列中以提高训练效率。要启用打包，只需将 `packing=True` 传递给 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 构造函数即可。

```python
training_args = SFTConfig(packing=True)
```

有关包装的更多详细信息，请参阅[Packing](reducing_memory_usage#packing)。

### 仅根据助理消息进行训练

要仅训练辅助消息，请使用[conversational](dataset_formats#conversational)数据集并在[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)中设置`assistant_only_loss=True`。此设置确保仅在助理响应上计算损失，忽略用户或系统消息。

```python
training_args = SFTConfig(assistant_only_loss=True)
```

![train_on_assistant](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/train_on_assistant.png)

> [!警告]
> 此功能要求聊天模板包含`{% generation %}`和`{% endgeneration %}`关键字。对于已知的模型系列（例如 Qwen3），TRL 在 `assistant_only_loss=True` 时自动修补模板。有关捆绑培训模板的完整列表，请参阅[Chat Templates](chat_templates#training-templates)。对于其他型号，请检查您的聊天模板是否包含这些关键字。有关示例，请参阅[HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/main/chat_template.jinja#L76-L82)。

> [!注意]
> 对于 [vision dataset](#training-vision-language-models)，仅助理损失需要 `transformers>=5.18.0` 和会话式 [language modeling](dataset_formats#language-modeling) 数据集。

### 仅在完成后进行训练要仅在完成时进行训练，请使用 [prompt-completion](dataset_formats#prompt-completion) 数据集。默认情况下，训练器仅计算完成标记的损失，忽略提示标记。如果您想训练完整序列，请在[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)中设置`completion_only_loss=False`。

```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

# Load a prompt-completion dataset; loss is computed on the completion only by default
dataset = load_dataset("trl-lib/kto-mix-14k", split="train")

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    args=SFTConfig(completion_only_loss=True),  # True by default for prompt-completion datasets
    train_dataset=dataset,
)
trainer.train()
```

![train_on_completion](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/train_on_completion.png)

> [!提示]
> 仅完成培训与仅针对助理消息的培训兼容。在本例中，使用 [conversational](dataset_formats#conversational) [prompt-completion](dataset_formats#prompt-completion) 数据集并在 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 中设置 `assistant_only_loss=True`。

### 使用 PEFT 训练适配器

我们支持与🤗 PEFT 库紧密集成，允许任何用户方便地训练适配器并在 Hub 上共享它们，而不是训练整个模型。

```python
from datasets import load_dataset
from trl import SFTTrainer
from peft import LoraConfig

dataset = load_dataset("trl-lib/Capybara", split="train")

trainer = SFTTrainer(
    "Qwen/Qwen3-0.6B",
    train_dataset=dataset,
    peft_config=LoraConfig(),
)

trainer.train()
```

您还可以继续训练您的[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)。为此，首先在 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 之外加载一个 `PeftModel` 并将其直接传递给训练器，而不传递 `peft_config` 参数。

```python
from datasets import load_dataset
from trl import SFTTrainer
from peft import AutoPeftModelForCausalLM

model = AutoPeftModelForCausalLM.from_pretrained("trl-lib/Qwen3-4B-LoRA", is_trainable=True)
dataset = load_dataset("trl-lib/Capybara", split="train")

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
)

trainer.train()
```

> [!提示]
> 训练适配器时，通常使用较高的学习率 (≈1e-4)，因为只学习新参数。
>
> ```python
> SFTConfig(learning_rate=1e-4, ...)
> ```

### SFT 快速实验RapidFire AI 是一个开源实验引擎，位于 TRL 之上，让您可以一次启动多个 SFT 配置，甚至在单个 GPU 上也是如此。 RapidFire 无需按顺序尝试配置，而是让您**更早地查看所有学习曲线，停止表现不佳的运行，并在飞行中使用新设置克隆有前途的运行**，而无需重新启动。有关更多信息，请参阅[RapidFire AI Integration](rapidfire_integration)。

### 不懒惰地训练

Unsloth 是一个用于微调和强化学习的开源框架，其训练 LLM（如 Llama、Mistral、Gemma、DeepSeek 等）的速度提高了 2 倍，VRAM 减少了 70%，同时为训练、评估和部署提供了简化的、与 Hugging Face 兼容的工作流程。有关更多信息，请参阅[Unsloth Integration](unsloth_integration)。

## 指令调优示例

**指令调整** 教导基本语言模型遵循用户指令并参与对话。这需要：

1. **聊天模板**：定义如何将对话构建为文本序列，包括角色标记（用户/助理）、特殊标记和回合边界。在 [Chat templates](https://huggingface.co/docs/transformers/chat_templating#templates) 中了解有关聊天模板的更多信息。
2. **对话数据集**：包含指令-响应对此示例演示如何使用 [Capybara dataset](https://huggingface.co/datasets/trl-lib/Capybara) 和 [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) 中的聊天模板将 [Qwen 3 0.6B Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) 模型转换为指令跟踪模型。 SFT Trainer 自动处理标记器更新和特殊标记配置。

```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen3-0.6B-Base",
    args=SFTConfig(
        output_dir="Qwen3-0.6B-Instruct",
        chat_template_path="HuggingFaceTB/SmolLM3-3B",
    ),
    train_dataset=load_dataset("trl-lib/Capybara", split="train"),
)
trainer.train()
```

> [!注意]
> 某些基础模型（例如 Qwen 中的模型）在模型的标记生成器中具有预定义的聊天模板。在这些情况下，没有必要应用`clone_chat_template()`，因为分词器已经处理了格式。训练器将聊天模板的结束标记（Qwen 的`<|im_end|>`）添加到模型生成配置的停止标记中，以便训练后的模型的响应正确终止。

经过训练后，您的模型现在可以遵循说明并使用新的聊天模板进行对话。

```python
>>> from transformers import pipeline
>>> pipe = pipeline("text-generation", model="Qwen3-0.6B-Instruct/checkpoint-5000")
>>> prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\n"
>>> response = pipe(prompt)
>>> response[0]["generated_text"]
'<|im_start|>user\nWhat is the capital of France? Answer in one word.<|im_end|>\n<|im_start|>assistant\nThe capital of France is Paris.'
```

或者，使用结构化对话格式（推荐）：

```python
>>> prompt = [{"role": "user", "content": "What is the capital of France? Answer in one word."}]
>>> response = pipe(prompt)
>>> response[0]["generated_text"]
[{'role': 'user', 'content': 'What is the capital of France? Answer in one word.'}, {'role': 'assistant', 'content': 'The capital of France is Paris.'}]
```

## 使用 SFT 调用工具

[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)完全支持具有_工具调用_功能的微调模型。在这种情况下，每个数据集示例应包括：

- 对话消息，包括任何工具调用（`tool_calls`）和工具响应（`tool`角色消息）
- `tools` 列中的可用工具列表，通常以 JSON 模式提供有关预期数据集结构的详细信息，请参阅 [Dataset Format — Tool Calling](dataset_formats#tool-calling) 部分。

## 训练视觉语言模型

[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 完全支持训练视觉语言模型（VLM）。要训​​练 VLM，请提供具有 `image` 列（每个样本单个图像）或 `images` 列（每个样本图像列表）的数据集。有关预期数据集结构的更多信息，请参阅 [Dataset Format — Vision Dataset](dataset_formats#vision-dataset) 部分。
此类数据集的一个示例是[LLaVA Instruct Mix](https://huggingface.co/datasets/trl-lib/llava-instruct-mix)。

```python
from trl import SFTConfig, SFTTrainer
from datasets import load_dataset

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    args=SFTConfig(max_length=None),
    train_dataset=load_dataset("trl-lib/llava-instruct-mix", split="train"),
)
trainer.train()
```

> [!提示]
> 对于 VLM，截断可能会删除图像标记，从而导致训练期间出现错误。为了避免这种情况，请在[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)中设置`max_length=None`。这使得模型能够处理完整的序列长度，而无需截断图像标记。
>
> ```python
> SFTConfig(max_length=None, ...)
> ```
>
> 仅当您已验证截断不会删除整个数据集的图像标记时，才使用`max_length`。

## SFTTrainer[[trl.SFTTrainer]]

#### trl.SFTTrainer[[trl.SFTTrainer]]

```python
trl.SFTTrainer(model: str | PreTrainedModel | PeftModel, args: trl.trainer.sft_config.SFTConfig | transformers.training_args.TrainingArguments | None = None, data_collator: collections.abc.Callable[[list[typing.Any]], dict[str, typing.Any]] | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, eval_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | datasets.dataset_dict.DatasetDict | datasets.dataset_dict.IterableDatasetDict | dict[str, datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset] | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | transformers.processing_utils.ProcessorMixin | None = None, compute_loss_func: collections.abc.Callable | None = None, compute_metrics: collections.abc.Callable[[transformers.trainer_utils.EvalPrediction], dict] | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, typing.Any]] | None = None, preprocess_logits_for_metrics: collections.abc.Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None, quantization_config: BitsAndBytesConfig | None = None, peft_config: PeftConfig | None = None, formatting_func: collections.abc.Callable[[dict], str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/sft_trainer.py#L558)

**参数：**model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel) or [PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)) ：要训练的模型。可以是： - 字符串，即在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。使用`<ModelArchitecture>.from_pretrained`（其中`<ModelArchitecture>`源自模型配置）以及`args.model_init_kwargs`中的关键字参数加载模型。如果`args.model_init_kwargs`中未指定`dtype`，则默认为`float32`。这与 [from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.from_pretrained) 不同，其中（自 Transformers v5 起）dtype 是从模型配置推断的。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象。仅支持因果语言模型。 - 一个[PeftModel](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/peft_model#peft.PeftModel)对象。仅支持因果语言模型。

args（[SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

data_collat​​or (`DataCollator`, *可选*) ：用于从已处理的`train_dataset`或`eval_dataset`的元素列表中形成批次的函数。默认为`DataCollatorForLanguageModeling`，如果数据集包含图像则默认为`DataCollatorForVisionLanguageModeling`。train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。本训练器支持[language modeling](#language-modeling)类型和[prompt-completion](#prompt-completion)类型。示例的格式可以是： - [Standard](dataset_formats#standard)：每个示例都包含纯文本。 - [Conversational](dataset_formats#conversational)：每个样本都包含结构化消息（例如角色和内容）。  训练器还支持预标记化数据集，由所需的 `input_ids` 列识别。可选的`labels`列（`-100`针对从损失中排除的代币）按原样使用（如果存在）；否则，标签是从可选的 `assistant_masks` / `completion_mask` 列构建的（折叠然后丢弃，仅当 `completion_only_loss=True` 时才使用 `completion_mask`），或者默认为 `input_ids` 的副本。在准备过程中，序列被截断为`max_length`。使用`skip_prepare_dataset=True`，将跳过准备工作，并且整理器应按原样处理数据集。  当`train_dataset`是[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)（例如流数据集）时，`max_steps`必须在训练参数中设置，因为它的长度无法推断，并且需要训练步骤的总数来限制训练循环并配置学习率调度程序。

eval_dataset ([Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset), [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset), [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict), [IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 或 `dict[str, Dataset | IterableDataset]`, *可选*) ：用于评估的数据集。必须满足与`train_dataset`相同的要求。处理类（[PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase)或[ProcessorMixin](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/processors#transformers.ProcessorMixin)，*可选*）：用于处理数据的处理类。如果`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)的模型名称加载处理类。必须设置填充令牌`tokenizer.pad_token`。如果处理类没有设置填充标记，则将使用`tokenizer.eos_token`作为默认值。

compute_loss_func (`Callable`, *可选*) ：接受模型输出、标签和整个累积批次中的项目数 (batch_size *gradient_accumulation_steps) 并返回损失的函数。这已被弃用，并将在 v2.0.0 中删除：子类 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 并覆盖 `compute_loss` 。compute_metrics (`Callable[[EvalPrediction], dict]`, *可选*) ：将用于在评估时计算指标的函数。必须采用 [EvalPrediction](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.EvalPrediction) ​​并返回度量值的字典字符串。当传递 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) 并将 `batch_eval_metrics` 设置为 `True` 时，您的 `compute_metrics` 函数必须采用布尔值 `compute_result` 参数。这将在最后一个 eval 批次之后触发，以表明该函数需要计算并返回全局汇总统计信息，而不是累积批次级别的统计信息。它收到的 logits 通过额外的前向传递重新计算。这已被弃用，并将在 v2.0.0 中删除。

回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。

优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的 `AdamW` 实例以及由 `args` 控制的 [get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup) 给出的调度程序。Optimizer_cls_and_kwargs (`tuple[type[torch.optim.Optimizer], dict[str, Any]]`, *可选*) ：包含要使用的优化器类和关键字参数的元组。覆盖 `args` 中的 `optim` 和 `optim_args`。与 `optimizers` 参数不兼容。  与`optimizers`不同，此参数避免了在初始化 Trainer 之前将模型参数放置在正确的设备上的需要。

preprocess_logits_for_metrics (`Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`, *可选*) ：在每个评估步骤缓存 logits 之前对其进行预处理的函数。必须采用两个张量：logits 和标签，并在根据需要处理后返回 logits。该函数所做的修改将反映在`compute_metrics`收到的预测中。  请注意，如果数据集没有标签（第二个参数），则标签（第二个参数）将为 `None`。

quantization_config（[BitsAndBytesConfig](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/quantization#transformers.BitsAndBytesConfig)，*可选*）：从模型标识符加载模型时使用的量化配置。与`peft_config`结合进行QLoRA训练。如果模型已实例化，则忽略。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。formatting_func (`Callable`, *可选*) ：在标记化之前应用于数据集的格式化函数。应用格式化函数显式地将数据集转换为[language modeling](#language-modeling)类型。

用于监督微调（SFT）方法的训练器。

该类是 [Trainer](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer) 类的包装器，并继承其所有属性和方法。

示例：

```python
>>> from trl import SFTTrainer
>>> from datasets import load_dataset

>>> dataset = load_dataset("roneneldan/TinyStories", split="train[:1%]")

>>> trainer = SFTTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     train_dataset=dataset,
... )
>>> trainer.train()
```

#### 火车[[trl.SFTTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**

resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。主要培训切入点。

#### save_model[[trl.SFTTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4129)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.SFTTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4389)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。

阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为 `args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是 `blocking=False`，则推送模型的存储库的 URL，或者是跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## SFTConfig[[trl.SFTConfig]]#### trl.SFTConfig[[trl.SFTConfig]]

```python
trl.SFTConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 2e-05, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 10, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = False, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, chat_template_path: str | None = None, dataset_text_field: str = 'text', dataset_kwargs: dict[str, typing.Any] | str | None = None, dataset_num_proc: int | None = None, eos_token: str | None = None, max_length: int | None = 1024, truncation_mode: str = 'keep_start', shuffle_dataset: bool = False, packing: bool = False, packing_strategy: str = 'bfd', padding_free: bool = False, pad_to_multiple_of: int | str | None = 'auto', eval_packing: bool | None = None, completion_only_loss: bool | None = None, assistant_only_loss: bool = False, loss_type: str = 'nll', activation_offloading: bool = False, pad_token: str | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/sft_config.py#L25)

**控制模型的参数：**

model_init_kwargs (`dict[str, Any]`, *可选*) ：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，当[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)的`model`参数作为字符串提供时使用。加载处理类时也会使用`revision`值。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoProcessor.from_pretrained)。

router_aux_loss_coef（`float`，*可选*）：混合专家（MoE）模型的负载平衡辅助损失系数，添加到具有此权重的训练损失中。如果未设置，则使用模型配置声明的值。设置为`0.0`以禁用它。与非 MoE 型号一起使用时失败。

chat_template_path (`str`, *可选*) ：如果指定，则设置模型的聊天模板。这可以是 tokenizer 的路径（本地目录或 Hugging Face Hub 模型），也可以是 Jinja 模板文件的直接路径。使用 Jinja 文件时，必须确保将模板中引用的任何特殊标记添加到标记生成器中，并相应地调整模型嵌入层的大小。**控制数据预处理的参数：**

dataset_text_field（`str`，*可选*，默认为`"text"`）：数据集中包含文本数据的列的名称。

dataset_kwargs (`dict[str, Any]`, *可选*)：用于数据集准备的可选关键字参数的字典。唯一支持的密钥是`skip_prepare_dataset`。当数据集包含图像时，无论提供的值如何，`skip_prepare_dataset` 都会自动视为 `True`，因为预处理是动态完成的。

dataset_num_proc (`int`, *可选*) ：用于处理数据集的进程数。

eos_token (`str`, *可选*) ：用于指示回合或序列结束的令牌。如果`None`，则默认为`processing_class.eos_token`。

max_length（`int`或`None`，*可选*，默认为`1024`）：标记化序列的最大长度。长度超过`max_length`的序列将根据`truncation_mode`从左或右截断。如果`None`，则不应用截断。当启用打包时，该值设置序列长度。

truncation_mode (`str`，*可选*，默认为`"keep_start"`)：当序列超过`max_length`时使用的截断模式。唯一支持的值是 `"keep_start"`。 `"keep_end"` 值已弃用，并将在 v2.0.0 中删除。shuffle_dataset (`bool`, *可选*, 默认为`False`) : 是否对数据集进行混洗。

Packing (`bool`，*可选*，默认为`False`) ：是否将多个序列分组为固定长度的块，以提高计算效率并减少填充。使用`max_length`定义序列长度。

Packing_strategy (`str`，*可选*，默认为`"bfd"`)：打包序列的策略。可以是`"bfd"`（最佳拟合递减，截断溢出）、`"bfd_split"`（最佳拟合递减，分割溢出序列）或`"wrapped"`（激进，剪切中间序列）。

padding_free (`bool`，*可选*，默认为`False`) ：是否通过将批处理中的所有序列展平为单个连续序列来执行无填充的前向传递。这通过消除填充开销来减少内存使用。目前，仅 FlashAttention 2 或 3 支持此功能，它们可以有效处理扁平化批处理结构。无论此参数如何，具有循环层或卷积层（例如 Qwen3.5）的 BFD 打包批次模型都会被展平。pad_to_multiple_of（`int`或`str`，*可选*，默认为`"auto"`）：如果设置，序列将被填充到该值的倍数。 `"auto"` 在 Neuron (AWS Trainium) 上填充为 128 的倍数，每个输入形状编译一次，并在计算能力 9.x 或 10.x（H100、B200）的 NVIDIA GPU 上进行 SDPA 关注，其中 cuDNN 在主机内存中保留每个输入形状的图形。它不会填充到其他地方。

eval_packing (`bool`, *可选*) : 是否打包eval数据集。如果`None`，则使用与`packing`相同的值。

**控制训练的参数：**

completion_only_loss (`bool`, *可选*) ：是否仅在序列的完成部分计算损失。如果设置为`True`，则仅在完成时计算损失，仅[prompt-completion](#prompt-completion)数据集支持。如果`False`，则在整个序列上计算损失。如果`None`（默认），则行为取决于数据集：损失是根据[prompt-completion](#prompt-completion)数据集的完成计算的，以及[language modeling](#language-modeling)数据集的完整序列计算的。Assistant_only_loss (`bool`，*可选*，默认为`False`)：是否仅在序列的辅助部分计算损失。如果设置为 `True`，则仅根据助理响应计算损失，这仅适用于 [conversational](#conversational) 数据集。如果`False`，则在整个序列上计算损失。

loss_type (`str`，*可选*，默认为`"nll"`)：要使用的损失类型。可能的值为： - `"nll"`：标准负对数似然。 - `"dft"`：动态微调，如[this paper](https://huggingface.co/papers/2508.05629)所述。 - `"chunked_nll"`：已弃用的`"nll"`别名，它以相同的方式计算损失。它将在 v2.0.0 中删除。 

activation_offloading（`bool`，*可选*，默认为`False`）：是否将激活卸载到CPU。

**不推荐使用的参数：**

pad_token ：参数 `pad_token` 已弃用，并将在 v2.0.0 中删除。直接设置`tokenizer.pad_token`并将其作为`processing_class`传递给训练器。  

[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 的配置类。

此类仅包含特定于 SFT 训练的参数。有关训练参数的完整列表，
请参阅[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)文档。请注意，此类中的默认值可能
与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)中的不同。使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以将这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在
命令行。

> [!注意]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`10`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`2e-5`，而不是`5e-5`。

### 命令行界面 (CLI)
https://huggingface.co/docs/trl/v1.20.0/clis.md

# 命令行界面 (CLI)

TRL 提供了强大的命令行界面 (CLI)，可以使用监督微调 (SFT)、直接偏好优化 (DPO) 等方法来微调大型语言模型 (LLM)。 CLI 抽象了大部分样板文件，让您可以快速且可重复地启动培训作业。

## 命令

目前支持的命令有：

### 训练命令

- `trl distillation`：通过on-policy知识蒸馏将教师模型提炼为学生
- `trl dpo`：通过 DPO 微调 LLM
- `trl grpo`：使用 GRPO 微调法学硕士
- `trl kto`：通过 KTO 微调 LLM
- `trl reward`：训练奖励模型
- `trl rloo`：使用 RLOO 微调法学硕士
- `trl sft`：用 SFT 微调 LLM### 其他命令

- `trl env`：获取系统信息
- `trl vllm-serve`：使用 vLLM 提供模型（已弃用，直接使用`vllm serve`，请参阅[vLLM integration](vllm_integration)）

## 使用 TRL CLI 进行微调

### 基本用法

您可以通过指定所需参数（例如模型和数据集）直接从 CLI 启动训练：

**选项：SFT**

```bash
trl sft \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name stanfordnlp/imdb
```

**选项：DPO**

```bash
trl dpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name anthropic/hh-rlhf
```

**选项：奖励**

```bash
trl reward \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name trl-lib/ultrafeedback_binarized
```

**选项：GRPO**

```bash
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
  --reward_funcs accuracy_reward
```

**选项：RLOO**

```bash
trl rloo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
  --reward_funcs accuracy_reward
```

**选项：KTO**

```bash
trl kto \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name trl-lib/kto-mix-14k
```

### 使用配置文件

为了保持 CLI 命令干净且可重复，您可以在 YAML 配置文件中定义所有训练参数：

**选项：SFT**

```yaml
# sft_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: stanfordnlp/imdb
```

启动：

```bash
trl sft --config sft_config.yaml
```

**选项：DPO**

```yaml
# dpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: anthropic/hh-rlhf
```

启动：

```bash
trl dpo --config dpo_config.yaml
```

**选项：奖励**

```yaml
# reward_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: trl-lib/ultrafeedback_binarized
```

启动：

```bash
trl reward --config reward_config.yaml
```

**选项：GRPO**

```yaml
# grpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: HuggingFaceH4/Polaris-Dataset-53K
reward_funcs:
  - accuracy_reward
```

启动：

```bash
trl grpo --config grpo_config.yaml
```

**选项：RLOO**

```yaml
# rloo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: HuggingFaceH4/Polaris-Dataset-53K
reward_funcs:
  - accuracy_reward
```

启动：

```bash
trl rloo --config rloo_config.yaml
```

**选项：KTO**

```yaml
# kto_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: trl-lib/kto-mix-14k
```

启动：

```bash
trl kto --config kto_config.yaml
```

### 使用 torchrun 进行扩展

TRL CLI 启动使用 [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html) 的训练，每个可用 GPU 一个进程。任何`torchrun`参数都可以直接传递给`trl`，例如`--nproc_per_node`或`--nnodes`。

**选项：SFT**

```bash
trl sft \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name stanfordnlp/imdb \
  --nproc_per_node 4
```

或者，使用配置文件：

```yaml
# sft_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: stanfordnlp/imdb
nproc_per_node: 4
```

启动：

```bash
trl sft --config sft_config.yaml
```

**选项：DPO**

```bash
trl dpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name anthropic/hh-rlhf \
  --nproc_per_node 4
```

或者，使用配置文件：

```yaml
# dpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: anthropic/hh-rlhf
nproc_per_node: 4
```启动：

```bash
trl dpo --config dpo_config.yaml
```

**选项：奖励**

```bash
trl reward \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name trl-lib/ultrafeedback_binarized \
  --nproc_per_node 4
```

或者，使用配置文件：

```yaml
# reward_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: trl-lib/ultrafeedback_binarized
nproc_per_node: 4
```

启动：

```bash
trl reward --config reward_config.yaml
```

**选项：GRPO**

```bash
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
  --reward_funcs accuracy_reward \
  --nproc_per_node 4
```

或者，使用配置文件：

```yaml
# grpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: HuggingFaceH4/Polaris-Dataset-53K
reward_funcs:
  - accuracy_reward
nproc_per_node: 4
```

启动：

```bash
trl grpo --config grpo_config.yaml
```

**选项：RLOO**

```bash
trl rloo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
  --reward_funcs accuracy_reward \
  --nproc_per_node 4
```

或者，使用配置文件：

```yaml
# rloo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: HuggingFaceH4/Polaris-Dataset-53K
reward_funcs:
  - accuracy_reward
nproc_per_node: 4
```

启动：

```bash
trl rloo --config rloo_config.yaml
```

**选项：KTO**

```bash
trl kto \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name trl-lib/kto-mix-14k \
  --nproc_per_node 4
```

或者，使用配置文件：

```yaml
# kto_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: trl-lib/kto-mix-14k
nproc_per_node: 4
```

启动：

```bash
trl kto --config kto_config.yaml
```

### DeepSpeed 和 FSDP

DeepSpeed ZeRO 和 FSDP 通过训练参数进行配置，就像任何 [Trainer](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.Trainer) 一样：`--deepspeed` 采用 DeepSpeed JSON 配置，`--fsdp` 打开 FSDP，并使用 `--fsdp_config` 进行调整。命令行上裸露的`--fsdp`需要变压器5.10或更高版本；对于旧版本，请在配置文件中设置`fsdp: true`。即用型配置位于 [⟦T757⟧](https://github.com/huggingface/trl/tree/main/examples/deepspeed_configs) 和 [⟦T758⟧](https://github.com/huggingface/trl/tree/main/examples/fsdp_configs) 中。如果您使用 pip 安装了 TRL，请将此 ZeRO-2 配置保存为 `zero2.json` 并传递 `--deepspeed zero2.json`：

```json
{
  "bf16": {"enabled": "auto"},
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {"device": "none"}
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": "auto",
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

**选项：SFT**

```bash
trl sft \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name stanfordnlp/imdb \
  --deepspeed examples/deepspeed_configs/zero2.json  # or --fsdp
```

或者，使用配置文件：

```yaml
# sft_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: stanfordnlp/imdb
deepspeed: examples/deepspeed_configs/zero2.json  # or fsdp: true
```

启动：

```bash
trl sft --config sft_config.yaml
```

**选项：DPO**

```bash
trl dpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name anthropic/hh-rlhf \
  --deepspeed examples/deepspeed_configs/zero2.json  # or --fsdp
```

或者，使用配置文件：

```yaml
# dpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: anthropic/hh-rlhf
deepspeed: examples/deepspeed_configs/zero2.json  # or fsdp: true
```

启动：

```bash
trl dpo --config dpo_config.yaml
```

**选项：奖励**

```bash
trl reward \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name trl-lib/ultrafeedback_binarized \
  --deepspeed examples/deepspeed_configs/zero2.json  # or --fsdp
```

或者，使用配置文件：

```yaml
# reward_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: trl-lib/ultrafeedback_binarized
deepspeed: examples/deepspeed_configs/zero2.json  # or fsdp: true
```

启动：

```bash
trl reward --config reward_config.yaml
```

**选项：GRPO**

```bash
trl grpo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
  --reward_funcs accuracy_reward \
  --deepspeed examples/deepspeed_configs/zero2.json  # or --fsdp
```

或者，使用配置文件：

```yaml
# grpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: HuggingFaceH4/Polaris-Dataset-53K
reward_funcs:
  - accuracy_reward
deepspeed: examples/deepspeed_configs/zero2.json  # or fsdp: true
```

启动：

```bash
trl grpo --config grpo_config.yaml
```

**选项：RLOO**

```bash
trl rloo \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name HuggingFaceH4/Polaris-Dataset-53K \
  --reward_funcs accuracy_reward \
  --deepspeed examples/deepspeed_configs/zero2.json  # or --fsdp
```

或者，使用配置文件：

```yaml
# rloo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: HuggingFaceH4/Polaris-Dataset-53K
reward_funcs:
  - accuracy_reward
deepspeed: examples/deepspeed_configs/zero2.json  # or fsdp: true
```

启动：

```bash
trl rloo --config rloo_config.yaml
```**选项：KTO**

```bash
trl kto \
  --model_name_or_path Qwen/Qwen2.5-0.5B \
  --dataset_name trl-lib/kto-mix-14k \
  --deepspeed examples/deepspeed_configs/zero2.json  # or --fsdp
```

或者，使用配置文件：

```yaml
# kto_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
dataset_name: trl-lib/kto-mix-14k
deepspeed: examples/deepspeed_configs/zero2.json  # or fsdp: true
```

启动：

```bash
trl kto --config kto_config.yaml
```

> [!注意]
> 在 TRL v2.0.0 之前，当 `trl` 获取只有 `accelerate launch` 知道的参数（例如 `--num_processes` 或 `--accelerate_config`）时，或者当 `accelerate config` 默认文件存在时，它仍然通过 `accelerate launch` 启动。此路径已弃用并发出警告。

### 使用数据集混合物

您可以使用数据集混合将多个数据集组合成单个训练数据集。这对于对不同数据源进行训练或想要混合不同类型的数据时非常有用。

**选项：SFT**

```yaml
# sft_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
datasets:
  - path: stanfordnlp/imdb
  - path: roneneldan/TinyStories
```

启动：

```bash
trl sft --config sft_config.yaml
```

**选项：DPO**

```yaml
# dpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
datasets:
  - path: BAAI/Infinity-Preference
  - path: argilla/Capybara-Preferences
```

启动：

```bash
trl dpo --config dpo_config.yaml
```

**选项：奖励**

```yaml
# reward_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
datasets:
  - path: trl-lib/tldr-preference
  - path: trl-lib/lm-human-preferences-sentiment
```

启动：

```bash
trl reward --config reward_config.yaml
```

**选项：GRPO**

```yaml
# grpo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
datasets:
  - path: HuggingFaceH4/Polaris-Dataset-53K
  - path: trl-lib/DeepMath-103K
reward_funcs:
  - accuracy_reward
```

启动：

```bash
trl grpo --config grpo_config.yaml
```

**选项：RLOO**

```yaml
# rloo_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
datasets:
  - path: HuggingFaceH4/Polaris-Dataset-53K
  - path: trl-lib/DeepMath-103K
reward_funcs:
  - accuracy_reward
```

启动：

```bash
trl rloo --config rloo_config.yaml
```

**选项：KTO**

```yaml
# kto_config.yaml
model_name_or_path: Qwen/Qwen2.5-0.5B
datasets:
  - path: trl-lib/kto-mix-14k
  - path: argilla/ultrafeedback-binarized-preferences-cleaned
```

启动：

```bash
trl kto --config kto_config.yaml
```

要查看用于定义数据集混合的所有可用关键字，请参阅 [scripts.utils.DatasetConfig](/docs/trl/v1.20.0/en/script_utils#trl.scripts.utils.DatasetConfig) 和 [DatasetMixtureConfig](/docs/trl/v1.20.0/en/script_utils#trl.DatasetMixtureConfig) 类。

## 获取系统信息

您可以通过运行以下命令获取系统信息：

```bash
trl env
```这将打印出系统信息，包括 GPU 信息、CUDA 版本、PyTorch 版本、变压器版本、TRL 版本以及已安装的任何可选依赖项。

```txt
Copy-paste the following information when reporting an issue:

- Platform: Linux-5.15.0-1048-aws-x86_64-with-glibc2.31
- Python version: 3.11.9
- PyTorch version: 2.4.1
- accelerator(s): NVIDIA H100 80GB HBM3
- Transformers version: 4.45.0.dev0
- Accelerate version: 0.34.2
- Accelerate config: 
  - compute_environment: LOCAL_MACHINE
  - distributed_type: DEEPSPEED
  - mixed_precision: no
  - use_cpu: False
  - debug: False
  - num_processes: 4
  - machine_rank: 0
  - num_machines: 1
  - rdzv_backend: static
  - same_network: True
  - main_training_function: main
  - enable_cpu_affinity: False
  - deepspeed_config: {'gradient_accumulation_steps': 4, 'offload_optimizer_device': 'none', 'offload_param_device': 'none', 'zero3_init_flag': False, 'zero_stage': 2}
  - downcast_bf16: no
  - tpu_use_cluster: False
  - tpu_use_sudo: False
  - tpu_env: []
- Datasets version: 3.0.0
- HF Hub version: 0.24.7
- TRL version: 0.12.0.dev0+acb4d70
- bitsandbytes version: 0.41.1
- DeepSpeed version: 0.15.1
- Diffusers version: 0.30.3
- Liger-Kernel version: 0.3.0
- LLM-Blender version: 0.0.2
- OpenAI version: 1.46.0
- PEFT version: 0.12.0
- vLLM version: not installed
```

报告问题时需要此信息。

### 使用作业进行训练
https://huggingface.co/docs/trl/v1.20.0/jobs_training.md

# 工作训练

[⟦T863⟧](https://huggingface.co/models?other=hf_jobs,trl)

[Hugging Face Jobs](https://huggingface.co/docs/hub/jobs) 在 Hugging Face GPU 上运行您的训练。您可以为每次运行选择硬件，并且只需按运行的秒数付费。使用`--push_to_hub`，训练好的模型最后会上传到Hub。

在本指南中，您将学习如何：

- 使用一个命令启动 TRL 训练脚本
- 跟踪跑步并查看其损失曲线
- 运行您自己的脚本，其硬件设置位于文件中
- 保留检查点并恢复中断的运行
- 在多个 GPU 上进行训练

有关乔布斯的一般工作方式（包括硬件和定价），请参阅[Jobs documentation](https://huggingface.co/docs/hub/jobs)。

## 要求

- 一个拥抱脸账户，正面[credit balance](https://huggingface.co/settings/billing)。 Jobs 是按需付费的：您只需为使用的秒数付费。
- 登录抱脸中心(`hf auth login`)

## 第一次运行此命令使用 TRL SFT 脚本在 [Capybara](https://huggingface.co/datasets/trl-lib/Capybara) 聊天数据集上微调 [Qwen2-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2-0.5B-Instruct)，然后将模型推送到您的帐户：

**选项：bash**

```bash
hf jobs uv run \
    --flavor a10g-small \
    --timeout 30m \
    --secrets HF_TOKEN \
    -- \
    https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/Capybara \
    --max_steps 100 \
    --output_dir Qwen2-0.5B-SFT \
    --push_to_hub
```

**选项：Python**

```python
from huggingface_hub import run_uv_job

run_uv_job(
    "https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py",
    flavor="a10g-small",
    timeout="30m",
    secrets={"HF_TOKEN": "hf_..."},
    script_args=[
        "--model_name_or_path", "Qwen/Qwen2-0.5B-Instruct",
        "--dataset_name", "trl-lib/Capybara",
        "--max_steps", "100",
        "--output_dir", "Qwen2-0.5B-SFT",
        "--push_to_hub",
    ],
)
```

在 `a10g-small` 上只需几分钟，费用远低于 1 美元。 `--`之前的选项是针对作业的：硬件、时间限制和用于推送模型的代币。 `--secrets HF_TOKEN` 发送您登录时使用的令牌。在 Python 中，传递令牌本身。脚本 URL 后面的参数转到脚本。 `hf jobs uv run` 使用 [uv](https://docs.astral.sh/uv/guides/scripts/) 运行 Python 脚本。 `sft.py` 在文件顶部的标头中列出了其依赖项，因此乔布斯在脚本启动之前安装 TRL。当脚本退出时，作业停止，计费也随之停止。

`--max_steps 100` 保持第一次运行时间较短。在完整运行中将其删除：三个纪元（脚本的默认值）在 `a10g-small` 上花费几个小时，因此提高 `--timeout` 进行匹配，例如 `--timeout 3h`。当达到超时（默认为 30 分钟）时，作业会停止运行。更大的 GPU（例如 `a100-large`）完成得更快。请参阅[Hardware](https://huggingface.co/docs/hub/jobs-pricing)了解口味及其价格。

## 跟随跑步`hf jobs uv run` 流式传输日志并保留您的终端，直到运行结束。 Ctrl+C 仅停止日志流：作业继续运行。添加 `--detach` 即可立即获取作业 ID，然后：

```bash
hf jobs logs -f <job_id>   # stream the logs
hf jobs ps                 # list your running Jobs
hf jobs inspect <job_id>   # status, and the error message if it failed
hf jobs cancel <job_id>    # stop it
```

更多信息请参见[Manage Jobs](https://huggingface.co/docs/hub/jobs-manage)。

对于损耗曲线，TRL 记录为[Trackio](trackio_integration)。在 `--` 之前添加 `--env TRACKIO_SPACE_ID=<your-username>/trackio` 为仪表板命名空间，并在脚本 URL 之后添加 `--report_to trackio`。 Trackio 创建空间和指标存储桶（如果不存在）。两者默认都是公开的。 Transformers 支持的其他跟踪器也可以工作。对于权重和偏差，在脚本 URL 之前添加 `--with wandb --secrets WANDB_API_KEY` 和 `--report_to wandb`。 `--secrets WANDB_API_KEY` 从本地环境中的`WANDB_API_KEY` 读取值。请参阅[environment variables and secrets](https://huggingface.co/docs/hub/jobs-configuration#user-defined-environment-variables)了解其他通过它们的方法。

## 运行你自己的脚本

将训练代码写入 Python 文件（例如，`train.py`）。在文件顶部以 [script header](https://docs.astral.sh/uv/guides/scripts/#declaring-script-dependencies) 的形式列出其依赖项，与 TRL 脚本的方式相同。乔布斯在脚本启动之前安装它们：

```python
# /// script
# dependencies = [
#     "trl",
#     "peft",
# ]
# ///

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

dataset = load_dataset("trl-lib/Capybara", split="train")

trainer = SFTTrainer(
    model="Qwen/Qwen2.5-0.5B",
    train_dataset=dataset,
    peft_config=LoraConfig(),
    args=SFTConfig(output_dir="Qwen2.5-0.5B-SFT", max_steps=100),
)
trainer.train()
trainer.push_to_hub()
```

然后使用 [⟦T790⟧ CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-jobs) 或 Python API 启动它：

**选项：bash**

```bash
hf jobs uv run \
    --flavor a10g-small \
    --timeout 30m \
    --secrets HF_TOKEN \
    train.py
```

**选项：Python**

```python
from huggingface_hub import run_uv_job

run_uv_job(
    "train.py",
    flavor="a10g-small",
    timeout="30m",
    secrets={"HF_TOKEN": "hf_..."},
)
```对于没有标头的脚本，请在启动时使用 `--with` 列出依赖项，每个包一次：`--with trl --with peft`（Python 中的`dependencies=["trl", "peft"]`）。该脚本也可以是 URL，例如 GitHub 原始链接、Gist 或公共 Hub 存储库中的文件。

启动设置也可以存在于脚本中。标头中的 `[tool.hf-jobs]` 表设置硬件、超时和秘密：

```python
# /// script
# dependencies = [
#     "trl",
#     "peft",
# ]
#
# [tool.hf-jobs]
# flavor = "a10g-small"
# timeout = "30m"
# secrets = ["HF_TOKEN"]
# ///
```

`hf jobs uv run train.py` 不需要任何选项，并且您传递的选项仍然会覆盖脚本。该脚本包含运行所需的所有内容，因此您可以共享它，或稍后返回它，而无需记住它需要哪个 GPU 和超时。 `hf jobs uv run --dry-run train.py` 显示已解析的设置并标记来自脚本的值。该表仅由 `hf` CLI 读取：`run_uv_job()` 忽略它。参见[Define the launch config in the script](https://huggingface.co/docs/hub/jobs-configuration#define-the-launch-config-in-the-script)。

## 运行任意 TRL 脚本

相同的模式运行每个 TRL 训练器脚本（SFT、DPO、GRPO、奖励建模等）以及 [Examples Index](example_overview#index) 中的独立 `.py` 示例。每个都在脚本头中声明其依赖项。读取旁边其他文件的示例需要将其文件夹安装到作业中。请参阅[Local directories](https://huggingface.co/docs/hub/jobs-configuration#local-directories)。仅限笔记本的示例无法以这种方式提交。脚本参数与本地运行脚本时的参数相同。

## 保留检查点当作业结束时，包括当其超时或失败时，作业的磁盘将被删除。从长远来看，请在工作之外保存检查点，以便他们能够生存下来。

最简单的方法是将每个检查点在保存时推送到输出模型存储库：

**选项：bash**

```bash
hf jobs uv run \
    --flavor a10g-small \
    --timeout 3h \
    --secrets HF_TOKEN \
    -- \
    https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/Capybara \
    --output_dir Qwen2-0.5B-SFT \
    --push_to_hub \
    --save_steps 500 \
    --hub_strategy checkpoint
```

**选项：Python**

```python
from huggingface_hub import run_uv_job

run_uv_job(
    "https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py",
    flavor="a10g-small",
    timeout="3h",
    secrets={"HF_TOKEN": "hf_..."},
    script_args=[
        "--model_name_or_path", "Qwen/Qwen2-0.5B-Instruct",
        "--dataset_name", "trl-lib/Capybara",
        "--output_dir", "Qwen2-0.5B-SFT",
        "--push_to_hub",
        "--save_steps", "500",
        "--hub_strategy", "checkpoint",
    ],
)
```

对于 `--hub_strategy checkpoint`，最新的检查点（包括优化器状态）保存在存储库的 `last-checkpoint` 文件夹中。要继续中断的运行，请将存储库装载到新作业中并从该文件夹恢复：在脚本 URL 之前使用 `--volume hf://<your-username>/Qwen2-0.5B-SFT:/previous` 和 `--resume_from_checkpoint /previous/last-checkpoint` 启动相同的命令。

要在模型存储库之外保留多个检查点，请将它们写入[Storage Bucket](https://huggingface.co/docs/hub/storage-buckets)。使用 `hf buckets create <your-username>/checkpoints --private` 创建一个，将其安装到作业中并将 `--output_dir` 指向它：

**选项：bash**

```bash
hf jobs uv run \
    --flavor a10g-small \
    --timeout 3h \
    --secrets HF_TOKEN \
    --volume hf://buckets/<your-username>/checkpoints:/checkpoints \
    -- \
    https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/Capybara \
    --output_dir /checkpoints/Qwen2-0.5B-SFT \
    --save_steps 500
```

**选项：Python**

```python
from huggingface_hub import Volume, run_uv_job

run_uv_job(
    "https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py",
    flavor="a10g-small",
    timeout="3h",
    secrets={"HF_TOKEN": "hf_..."},
    volumes=[Volume(type="bucket", source="<your-username>/checkpoints", mount_path="/checkpoints")],
    script_args=[
        "--model_name_or_path", "Qwen/Qwen2-0.5B-Instruct",
        "--dataset_name", "trl-lib/Capybara",
        "--output_dir", "/checkpoints/Qwen2-0.5B-SFT",
        "--save_steps", "500",
    ],
)
```

要继续中断的运行，请使用 `--resume_from_checkpoint /checkpoints/Qwen2-0.5B-SFT/checkpoint-<step>` 再次启动相同的命令。有关更多信息，请参阅[Write to a bucket as you go](https://huggingface.co/docs/hub/jobs-training#after-it-ends)，有关安装选项，请参阅[Volumes](https://huggingface.co/docs/hub/jobs-configuration#volumes)。

> [!提示]
> 每个检查点保存模型和优化器状态，是模型大小的几倍。添加 `--save_total_limit 2` 仅保留最新的。如果还传递`--push_to_hub`，请设置`--hub_model_id`，或者存储库以输出路径的最后部分命名。

## 多个 GPU具有多个 GPU 的风格可以缩短运行时间。为此，请使用 `hf jobs run`，它在 Docker 映像（而不是脚本）中运行命令，以及安装了 TRL 和 Accelerate 的 [⟦T812⟧](https://hub.docker.com/r/huggingface/trl) 映像。然后为每个 GPU 启动一个进程。这适用于 TRL 脚本和您自己的训练代码。

### 加速 TRL 脚本

SFT 从本指南开始就在四个 GPU 上运行：

**选项：bash**

```bash
hf jobs run \
    --flavor l4x4 \
    --timeout 30m \
    --secrets HF_TOKEN \
    huggingface/trl \
    -- \
    trl sft --nproc_per_node 4 \
    --model_name_or_path Qwen/Qwen2-0.5B-Instruct \
    --dataset_name trl-lib/Capybara \
    --max_steps 100 \
    --output_dir Qwen2-0.5B-SFT \
    --push_to_hub
```

**选项：Python**

```python
from huggingface_hub import run_job

run_job(
    image="huggingface/trl",
    command=[
        "trl", "sft", "--nproc_per_node", "4",
        "--model_name_or_path", "Qwen/Qwen2-0.5B-Instruct",
        "--dataset_name", "trl-lib/Capybara",
        "--max_steps", "100",
        "--output_dir", "Qwen2-0.5B-SFT",
        "--push_to_hub",
    ],
    flavor="l4x4",
    timeout="30m",
    secrets={"HF_TOKEN": "hf_..."},
)
```

[⟦T813⟧ CLI](clis) 将 `--nproc_per_node` 传递到 `torchrun`。将其设置为风味中的 GPU 数量，此处为四个 L4。每个进程都有自己的批次，因此有效批次大小是单 GPU 运行的四倍。此运行需要几分钟。如果没有`--max_steps`，完整的三个纪元大约需要一个小时，因此提高`--timeout`，例如提高到`2h`。

### 你自己的脚本

您不仅限于 TRL 脚本。只要映像具有所需的包，在本地使用 `torchrun` 运行的训练代码在作业上的运行方式相同。例如，将带有您自己的奖励函数的GRPO脚本作为`train_grpo.py`保存在文件夹中，并将该文件夹挂载到作业中。乔布斯将文件夹上传到私有存储桶并将其挂载为只读：

**选项：bash**

```bash
hf jobs run \
    --flavor l4x4 \
    --timeout 30m \
    --secrets HF_TOKEN \
    --volume ./my-project:/code \
    huggingface/trl \
    -- \
    torchrun --nproc_per_node 4 /code/train_grpo.py
```

**选项：Python**

```python
from huggingface_hub import run_job, sync_job_volume

code = sync_job_volume("./my-project", "/code")
run_job(
    image="huggingface/trl",
    command=["torchrun", "--nproc_per_node", "4", "/code/train_grpo.py"],
    flavor="l4x4",
    timeout="30m",
    secrets={"HF_TOKEN": "hf_..."},
    volumes=[code],
)
```该脚本使用映像中安装的 TRL 运行，因此不需要脚本标头。 `GRPOTrainer` 默认情况下使用转换器生成完成，因此它在没有 vLLM 服务器的单个作业中运行。为了更快地生成，请参阅[vLLM Integration](vllm_integration)。下一节将解释`hf jobs run`如何使用图像。

## Docker 镜像

乔布斯使用 `uv` 运行您的脚本，它将在其 `# /// script` 标头中声明的依赖项安装到新的环境中。因此，您的脚本导入的 TRL 来自该标头，而不是来自图像，并且上面的 `hf jobs uv run` 示例根本不需要 `--image`。

预装了 TRL 的 Docker 镜像可在 [huggingface/trl](https://hub.docker.com/r/huggingface/trl) 获取。将其传递给 `hf jobs uv run` 为作业提供映像的系统层，例如其 CUDA 工具链，这对于针对其进行编译的依赖项很重要：

**选项：bash**

```bash
hf jobs uv run \
    --flavor a100-large \
    --secrets HF_TOKEN \
    --image huggingface/trl \
    train.py
```

**选项：Python**

```python
from huggingface_hub import run_uv_job

run_uv_job(
    "train.py",
    flavor="a100-large",
    secrets={"HF_TOKEN": "hf_..."},
    image="huggingface/trl",
)
```

要运行映像中安装的 TRL，请改用 `hf jobs run`。它直接在映像中运行命令，无需解析脚本头，因此执行的是映像自己的 TRL。 `--` 将命令与作业选项分开，每当命令本身采用选项时就需要它：

**选项：bash**

```bash
hf jobs run \
    --flavor a100-large \
    --secrets HF_TOKEN \
    huggingface/trl \
    -- \
    trl sft --model_name_or_path Qwen/Qwen2-0.5B-Instruct --dataset_name trl-lib/Capybara --output_dir Qwen2-0.5B-SFT
```

**选项：Python**

```python
from huggingface_hub import run_job

run_job(
    image="huggingface/trl",
    command=[
        "trl", "sft",
        "--model_name_or_path", "Qwen/Qwen2-0.5B-Instruct",
        "--dataset_name", "trl-lib/Capybara",
        "--output_dir", "Qwen2-0.5B-SFT",
    ],
    flavor="a100-large",
    secrets={"HF_TOKEN": "hf_..."},
)
```该图像以三种标签发布：

|标签 |内容 |
| --- | --- |
| `X.Y.Z` |该版本的 TRL 版本，在该版本发布时构建 |
| `latest` |最新发布|
| `dev` | `main` 分支，在每次合并时重建 |

使用 `dev` 运行开发版本，这对于尝试已登陆 `main` 但尚未发布的修复程序很有用：

**选项：bash**

```bash
hf jobs run \
    --flavor a100-large \
    --secrets HF_TOKEN \
    huggingface/trl:dev \
    -- \
    trl sft --model_name_or_path Qwen/Qwen2-0.5B-Instruct --dataset_name trl-lib/Capybara --output_dir Qwen2-0.5B-SFT
```

**选项：Python**

```python
from huggingface_hub import run_job

run_job(
    image="huggingface/trl:dev",
    command=[
        "trl", "sft",
        "--model_name_or_path", "Qwen/Qwen2-0.5B-Instruct",
        "--dataset_name", "trl-lib/Capybara",
        "--output_dir", "Qwen2-0.5B-SFT",
    ],
    flavor="a100-large",
    secrets={"HF_TOKEN": "hf_..."},
)
```

标签仅选择映像中安装的内容，因此它们对于 `hf jobs run` 很重要。对于 `hf jobs uv run`，版本来自脚本头，并且标签对于导入哪个 TRL 没有影响。

将两者结合起来，以便 `uv` 解析脚本标头，同时某些导入仍然来自图像，需要额外的标志。请参阅 [Reuse the image's packages and add dependencies with UV](https://huggingface.co/docs/hub/jobs-images#reuse-the-images-packages-and-add-dependencies-with-uv) 了解该表格及其所需的路径。

作业在来自 Hugging Face Spaces 或 Docker Hub 的 Docker 映像上运行，因此您还可以指定任何自定义映像：

**选项：bash**

```bash
hf jobs uv run \
    --flavor a100-large \
    --secrets HF_TOKEN \
    --image <docker-image> \
    train.py
```

**选项：Python**

```python
from huggingface_hub import run_uv_job

run_uv_job(
    "train.py",
    flavor="a100-large",
    secrets={"HF_TOKEN": "hf_..."},
    image="<docker-image>",
)
```

> [!注意]
> [TRL Jobs](https://github.com/huggingface/trl-jobs) 包装器在作业上启动 TRL 脚本，并为某些型号提供预设配置，例如 `trl-jobs sft --model_name Qwen/Qwen3-0.6B --dataset_name trl-lib/Capybara`。

### 定制培训
https://huggingface.co/docs/trl/v1.20.0/customization.md# 训练定制

TRL 的设计考虑到了模块化，以便用户能够根据自己的需求高效地定制训练循环。以下是有关如何应用和测试不同技术的示例。

> [!注意]
> 尽管这些示例使用 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)，但这些自定义方法适用于 TRL 中的大多数（如果不是全部）培训师。

## 使用不同的优化器和调度器

默认情况下，[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 创建一个`torch.optim.AdamW` 优化器。您可以创建并定义不同的优化器并将其传递给[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)，如下所示：

```python
from datasets import load_dataset
from torch import optim
from transformers import AutoModelForCausalLM
from trl import DPOTrainer

dataset = load_dataset("trl-lib/ultrafeedback_binarized", split="train")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
optimizer = optim.SGD(model.parameters(), lr=1e-6)

trainer = DPOTrainer(
    model=model,
    train_dataset=dataset,
    optimizers=(optimizer, None),
)
trainer.train()
```

### 添加学习率调度器

您还可以通过传递优化器和调度器来添加学习率调度器：

```python
from torch import optim

optimizer = optim.AdamW(model.parameters(), lr=1e-6)
lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)

trainer = DPOTrainer(..., optimizers=(optimizer, lr_scheduler))
```

## 通过8位参考模型

由于使用 `from_pretrained` 从 `transformers` 加载模型时，`trl` 支持所有关键字参数，因此您还可以利用 `transformers` 中的 `load_in_8bit` 进行更高效的内存微调。

在 `transformers` [Load in 8bit or 4bit](https://huggingface.co/docs/transformers/en/peft) 中了解有关 8 位模型加载的更多信息。

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

quantization_config = BitsAndBytesConfig(load_in_8bit=True)
ref_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", quantization_config=quantization_config)

trainer = DPOTrainer(..., ref_model=ref_model)
```

## 添加自定义回调

您可以通过添加用于日志记录、监控或提前停止的回调来自定义训练循环。回调允许您在训练期间的特定点执行自定义代码。

```python
from transformers import TrainerCallback


class CustomLoggingCallback(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None:
            print(f"Step {state.global_step}: {logs}")


trainer = DPOTrainer(..., callbacks=[CustomLoggingCallback()])
```

## 添加自定义评估指标您可以定义自定义评估指标以在训练期间进行跟踪。这对于监控特定任务的模型性能非常有用。

```python
def compute_metrics(eval_preds):
    logits, labels = eval_preds
    # Add your metric computation here
    return {"custom_metric": 0.0}


training_args = DPOConfig(..., eval_strategy="steps", eval_steps=100)

trainer = DPOTrainer(..., eval_dataset=eval_dataset, compute_metrics=compute_metrics)
```

## 使用混合精度训练

混合精度训练可以显着加快训练速度并减少内存使用。您可以通过在训练配置中设置`bf16=True`或`fp16=True`来启用它。

```python
# Use bfloat16 precision (recommended for modern GPUs)
training_args = DPOConfig(..., bf16=True)
```

注意：对于 Ampere GPU（A100、RTX 30xx）或更新版本使用 `bf16=True`，对于较旧的 GPU 使用 `fp16=True`。

## 使用梯度累积

当使用有限的 GPU 内存进行训练时，梯度累积允许您在更新权重之前通过多个步骤累积梯度来模拟更大的批量大小。

```python
# Simulate a batch size of 32 with per_device_train_batch_size=4 and gradient_accumulation_steps=8
training_args = DPOConfig(
    ...,
    per_device_train_batch_size=4,
    gradient_accumulation_steps=8,
)
```

## 改变训练目标

对训练器进行子类化是定制训练的最简单方法。损失在 `compute_loss` 方法中定义，因此要使用不同的目标进行训练，请对训练器进行子类化并覆盖它。数据准备、生成、日志记录和检查点都是继承的，因此子类只保存实际更改的内容。

```python
import torch

from trl import DPOTrainer
from trl.trainer.utils import selective_log_softmax


class MyDPOTrainer(DPOTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # In this example: the hinge loss from https://huggingface.co/papers/2309.06657
        input_ids, attention_mask = inputs["input_ids"], inputs["attention_mask"]
        shift_labels, shift_completion_mask = input_ids[:, 1:], inputs["completion_mask"][:, 1:]
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        with torch.no_grad():
            ref_logits = self.ref_model(input_ids=input_ids, attention_mask=attention_mask).logits

        # Sum the log-probs over the completion tokens, for the policy and for the reference model
        logps = (selective_log_softmax(logits[:, :-1], shift_labels) * shift_completion_mask).sum(dim=1)
        ref_logps = (selective_log_softmax(ref_logits[:, :-1], shift_labels) * shift_completion_mask).sum(dim=1)

        chosen_logps, rejected_logps = logps.chunk(2, dim=0)  # batch is [chosen, rejected]
        ref_chosen_logps, ref_rejected_logps = ref_logps.chunk(2, dim=0)
        delta = (chosen_logps - ref_chosen_logps) - (rejected_logps - ref_rejected_logps)
        return torch.relu(1 - self.beta * delta).mean()
```

### 将参数添加到配置中

对配置进行子类化以声明您的损失所需的参数：

```python
from dataclasses import dataclass, field

from trl import DPOConfig


@dataclass
class MyDPOConfig(DPOConfig):
    my_coef: float = field(default=0.1, metadata={"help": "Coefficient of the custom term."})
```

### 更改批处理格式当损失需要默认整理器无法生成的输入时，请传递您自己的整理器，并覆盖 `_prepare_dataset` 以在数据集已达到预期格式时保持数据集不变：

```python
class MyDPOTrainer(DPOTrainer):
    def _prepare_dataset(self, dataset, *args, **kwargs):
        return dataset


trainer = MyDPOTrainer(..., data_collator=my_collator)
```

### 完整示例

块扩散 SFT 示例 [⟦T853⟧](https://github.com/huggingface/trl/blob/main/examples/sft_diffusion_gemma/sft_diffusion_gemma.py) 结合了这三个：`DiffusionGemmaSFTConfig` 使用画布和损坏参数扩展了 [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig)，而 `DiffusionGemmaSFTTrainer` 扩展了 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 并用块扩散去噪目标替换了自回归交叉熵。两者都不需要更改库。

[Antidoom](https://github.com/Liquid4All/antidoom)是[Liquid AI](https://huggingface.co/LiquidAI)的开源工具，通过最终令牌偏好优化（[Antislop](https://huggingface.co/papers/2510.15061)）扩展了[DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)，这是对单个令牌位置的偏好损失，可减少推理模型中的重复循环。

### 减少内存使用
https://huggingface.co/docs/trl/v1.20.0/reducing_memory_usage.md