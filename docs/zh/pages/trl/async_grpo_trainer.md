<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 异步 GRPO 训练器

[⟦T736⟧](https://huggingface.co/models?other=async-grpo,trl)

## 概述

[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 实现相同的 [GRPO](grpo_trainer) 算法，但将推出生成与训练分离。后台工作人员不断从 vLLM 服务器流式传输完成数据，同时训练循环消耗它们，因此生成和梯度更新重叠而不是交替。

该训练器由[Amine Dirhoussi](https://huggingface.co/aminediroHF)和[Quentin Gallouédec](https://huggingface.co/qgallouedec)贡献。

## 快速开始

此示例演示如何使用异步 GRPO 方法训练模型。我们根据 [DeepMath-103K dataset](https://huggingface.co/datasets/trl-lib/DeepMath-103K) 的提示训练[Qwen3.5 2B model](https://huggingface.co/Qwen/Qwen3.5-2B)。您可以在此处查看数据集中的数据：

[https://huggingface.co/datasets/trl-lib/DeepMath-103K/embed/viewer/default/train?row=0](https://huggingface.co/datasets/trl-lib/DeepMath-103K/embed/viewer/default/train?row=0)

下面是训练模型的脚本。训练器需要 vLLM 和内核，`accuracy_reward` 需要 math-verify，您可以使用 `pip install trl[vllm,kernels,math_verify]` 安装它。

```python
# train_async_grpo.py
from datasets import load_dataset
from trl import AsyncGRPOTrainer
from trl.rewards import accuracy_reward

if __name__ == "__main__":  # the rollout worker is a spawned process that re-imports this script
    dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

    trainer = AsyncGRPOTrainer(
        model="Qwen/Qwen3.5-2B",
        reward_funcs=accuracy_reward,
        train_dataset=dataset,
    )
    trainer.train()
```

生成在 vLLM 服务器上运行，与训练器在不同的 GPU 上运行。在 GPU 0 上启动：

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 vllm serve Qwen/Qwen3.5-2B --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --api-server-count 8 \
    --max-model-len 4096
```

当`temperature != 1.0`或top-k/top-p过滤处于活动状态时，服务器必须使用`--logprobs-mode processed_logprobs`。原始对数概率描述了温度缩放或过滤之前的策略，因此它们给出了不正确的重要性比率，并且在分数居中时给出了不正确的居中权重。训练器在收集部署之前会检查这一点，如果服务器使用其他模式，则会引发错误。然后使用以下命令在 GPU 1 上执行脚本：

```bash
CUDA_VISIBLE_DEVICES=1 python train_async_grpo.py
```

## 兼容性和约束

当前 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 实现中有意限制了一些参数组合：

- 生成始终在单独的 vLLM 服务器上运行，以 `vllm serve` 开头。没有共置模式。
- 数据集的提示必须采用[conversational](dataset_formats#conversational)格式。对于`environment_factory`，数据集可能没有`prompt`列，而`reset()`提供了它。
- 奖励函数必须是 Python 可调用函数。不支持以模型 ID 或 [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel) 形式给出的奖励模型，请参阅 [Using a custom reward function](#using-a-custom-reward-function)。
- 训练师需要`transformers>=5.2.0`。
- 分片训练使用 FSDP2。不支持 DeepSpeed，也不支持上下文和序列并行（`cp_size > 1` 或 `parallelism_config` 中的 `sp_size > 1`）。
- 不支持`use_liger_kernel=True`。
- 不支持针对 `lm_head` 的 PEFT 适配器。
- 不支持带有注意力接收器的型号。唯一支持的非注意力层是混合模型的门控 DeltaNet 层（Qwen3.5、Qwen3.6、Qwen3-Next 等）和 Nemotron-H 混合模型（Nemotron 3）的 Mamba2 层（需要 `transformers>=5.15.0`），以及 LFM2 的短卷积（需要 `transformers>=5.22.0`）。- 任何注意力层中 head dim 高于 256 的模型（例如 Gemma 4）不受支持：用于训练的 FlashAttention 内核在 256 处停止。
- 不支持图像，请参阅[Training vision language models](#training-vision-language-models)。

训练通过[⟦T60⟧](https://github.com/huggingface/kernels)库从Hub加载其注意力内核：[⟦T61⟧](https://huggingface.co/kernels-community/aiter-flash-attn)在AMD GPU（ROCm）上，[⟦T62⟧](https://huggingface.co/kernels-community/flash-attn4)在NVIDIA Blackwell GPU上以及[⟦T63⟧](https://huggingface.co/kernels-community/flash-attn3)在其他NVIDIA GPU上。 AMD GPU 或 NVIDIA Blackwell GPU 不支持限制注意力逻辑 (`attn_logit_softcapping`) 的模型，例如 Gemma 2。

## 深入研究异步 GRPO 方法

在[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)中，生成和训练是连续的：生成批次，计算损失，更新权重，重复。即使在 [colocate mode](grpo_trainer#option-1-colocate-mode) 中，一个阶段也必须在另一阶段开始之前完成。在[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)中，部署工作人员在后台进程中生成完成情况并对其进行评分，同时训练循环计算损失并更新模型。要理解它是如何工作的，它可以分为三个主要步骤：**生成完成**、**计算优势**和**计算损失**。没有参考模型，因此没有 KL 散度项（GRPO 的默认值，`beta=0.0`）。

### 生成补全部署工作人员最多可向 vLLM 服务器发送 `max_concurrent_rollouts` 请求。对于每个提示，它都会生成一组 \\( G \\) 完成项 (`num_generations`)，并且一旦整个组完成，就对其进行评分并计算其优势。生成的训练样本进入队列，训练循环从中提取。仅当比训练提前`max_staleness`步时，生成才会等待（请参阅[Concurrency](#concurrency)），并且训练步骤仅在队列为空时等待。

每个 `weight_sync_steps` 训练步骤，训练器都会通过 NCCL 将其更新的权重发送到 vLLM 服务器，因此下一个完成结果来自最新的策略。因此，完成可以来自比正在训练的策略早几个步骤的策略：当训练器拉动它时，超过 `max_staleness` 权重更新的样本将被丢弃。

指标和本页的其余部分使用以下术语来表示完成所经历的阶段：- **组** 是一个提示及其 \\( G \\) 卷展栏。优势是在其中计算的。
- **推出**是为提示生成的完整对话，包括每个工具调用。它由一个或多个**回合**组成，每个回合一个 vLLM 请求。
- **样本**是计算损失的依据：推出的代币及其优势。多轮推出可以产生多个样本（请参阅[Multi-turn rollouts](#multi-turn-rollouts)）。
- **行** 是一个进程在一个微批次中转发的内容：多个样本打包在一起（请参阅[Tree packing](#tree-packing)）。 **微批次**每个进程保存一行，并且`gradient_accumulation_steps`微批次构成一个**步骤**，即优化器步骤。

令牌计数分为三种：**生成的**令牌是模型生成的令牌，**转发的**令牌是样本中的每个令牌（包括提示和工具结果），**训练的**令牌是损失被接管的令牌。

### 计算优势

对于组中的每个 \\( G \\) 次完成，奖励是每个奖励函数的奖励之和。优势在组内标准化，如 GRPO 中：

$$\hat{A}_{i,t} = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$$没有 `scale_rewards` 选项：优势始终按群体的标准差来衡量。每个奖励函数返回 `None` 的完成被排除在组的平均值和标准差之外，并且获得的优势为零。

奖励全部相等的组将被丢弃：默认优势在任何地方都为零，因此对其进行训练将花费向前和向后传递并且不会移动任何东西。此类组的分数记录为 `frac_zero_std_groups`。该步骤是从保留的组中填充的，因此许多丢弃的组意味着每一步有更多的生成。掉落的组仍然计入纪元，这会在提示中保留一次。

### 计算损失

vLLM 服务器的对数概率永远不会与训练器的完全匹配：不同的内核、不同的精度以及落后几步的策略（参见[Dealing with the training-inference mismatch](grpo_trainer#dealing-with-the-training-inference-mismatch)）。训练器使用采样器的对数概率作为旧策略，因此单个重要性比涵盖了不匹配和陈旧性：$$
r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\pi_{\text{sampler}}(o_{i,t} \mid q, o_{i,< t})}.
$$

Tokens whose ratio falls outside ⟦T75⟧ are dropped from the loss. For more information, see ⟦T761⟧.

By default (⟦T76⟧), the trainer uses ⟦T762⟧. Importance weights alone do not remove the mismatch: the score  \\( \nabla_\theta \log \pi_\theta \\) of a sampled token does not average to zero under the sampler  \\( \mu \\), so every update also pulls the policy toward the sampler. Score centering subtracts that expectation at every position:

$$
\nabla_\theta \mathcal{L} = - \mathbb{E}_{o \sim \mu} \left[ \hat{A} \left( f(r_t) \nabla_\theta \log \pi_\theta(o_t) - \mathbb{E}_{v \sim \mu} \left[ f(r_v) \nabla_\theta \log \pi_\theta(v) \right] \right) \right], \quad r_v = \frac{\pi_\theta(v)}{\mu(v)},
$$

where  \\( f(r) = r \\) inside  \\( [C_{\min}, C_{\max}] \\) and  \\( 0 \\) outside. The inner expectation is taken over the sampler's ⟦T77⟧ most likely tokens at each position, which the rollout worker requests from the server.

With ⟦T78⟧, the trainer uses GRPO's clipped surrogate objective instead, with the same masked ratio:

$$
\mathcal{L}(\theta) = - \frac{1}{\sum_{i} |o_i|} \sum_{i} \sum_{t=1}^{|o_i|} \mathbb{1}\left[ C_{\min} \le r_{i,t}(\theta) \le C_{\max} \right] \min \left( r_{i,t}(\theta) \hat{A}_{i,t}, \, \text{clip}\left( r_{i,t}(\theta), 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}} \right) \hat{A}_{i,t} \right),
$$

where  \\( \epsilon_{\text{low}} \\) is ⟦T79⟧ and  \\( \epsilon_{\text{high}} \\) is ⟦T80⟧.

In both cases, the loss is normalized by the number of trained tokens in the whole optimizer step, counted across all processes and all its ⟦T81⟧ micro-batches, so every trained token of a step weighs the same.

## Logged metrics

While training, we record the following metrics:

- ⟦T82⟧: The total number of tokens forwarded so far, prompts and completions. With tree packing, a prefix shared by several samples is counted once.
- ⟦T83⟧: The average length of generated completions. When using tools, only non-tool tokens are counted.
- ⟦T84⟧: The minimum length of generated completions. When using tools, only non-tool tokens are counted.
- ⟦T85⟧: The maximum length of generated completions. When using tools, only non-tool tokens are counted.
- ⟦T86⟧: The average length of generated completions that terminate with EOS. When using tools, only non-tool tokens are counted.
- ⟦T87⟧: The minimum length of generated completions that terminate with EOS. When using tools, only non-tool tokens are counted.
- ⟦T88⟧: The maximum length of generated completions that terminate with EOS. When using tools, only non-tool tokens are counted.
- ⟦T89⟧: The ratio of truncated (clipped) completions, whose last turn does not end with an EOS token.
- ⟦T90⟧: The fraction of rollouts that repeat an earlier rollout of their group token for token. See ⟦T763⟧.
- ⟦T91⟧: The average number of tool calls per completion, over every rollout, including the groups that are then dropped. Logged only when the trainer has tools.
- ⟦T92⟧: The fraction of tool calls that failed (the tool was not found or raised an exception), over every tool call, including the groups that are then dropped. It is NaN in a logging window with no tool call, where GRPO logs ⟦T93⟧. Logged only when the trainer has tools.
- ⟦T94⟧: The average reward from a specific reward function, over every completion it scored, including the groups that are then dropped. When an environment owns the reward via ⟦T95⟧, ⟦T96⟧ is the environment's class name.
- ⟦T97⟧: The standard deviation of the reward from a specific reward function, computed within each group and averaged over the trained samples.
- ⟦T98⟧: The overall average reward after summing rewards across functions, over every scored completion, including the groups that are then dropped. It is the policy's reward, so it is the one to track: ⟦T99⟧ leaves out the groups whose rewards are all equal.
- ⟦T100⟧: The standard deviation of summed rewards across functions, computed within each group and averaged over the trained samples. It is what the advantage is divided by, unlike GRPO's ⟦T101⟧, which is taken over the whole batch.
- ⟦T102⟧: The average reward of the samples the trainer trained on. It leaves out the groups whose rewards are all equal and the samples dropped for exceeding ⟦T103⟧.
- ⟦T104⟧: The average reward of the groups whose rewards are all equal, which are dropped: the reward they are stuck at. See ⟦T764⟧ to read it with ⟦T105⟧ and ⟦T106⟧.
- ⟦T107⟧: The fraction of groups with a reward std of zero (all answers are correct or incorrect), or with fewer than two scorable completions. These groups are dropped.
- ⟦T108⟧: The average absolute difference between the log probabilities returned by the sampler (vLLM) and the ones recomputed by the training model, over trained tokens.
- ⟦T109⟧: The largest such absolute difference.
- ⟦T110⟧: The smallest importance sampling ratio  \\( r_{i,t}(\theta) \\) between the model and the sampler, over trained tokens, before the tokens outside ⟦T111⟧ are dropped.
- ⟦T112⟧: The average such importance sampling ratio.
- ⟦T113⟧: The largest such importance sampling ratio.
- ⟦T114⟧: The fraction of trained tokens dropped from the loss because their importance sampling ratio falls outside ⟦T115⟧.
- ⟦T116⟧: The average probability mass the sampler's ⟦T117⟧ most likely tokens cover. Logged only when ⟦T118⟧.
- ⟦T119⟧: Average entropy of token predictions across trained tokens.
- ⟦T120⟧: The load-balancing auxiliary loss of a Mixture-of-Experts model, before it is scaled by ⟦T121⟧ and added to the loss. Logged only when the model is a MoE model and ⟦T122⟧ is nonzero.
- ⟦T123⟧: The ratio of token probabilities where the GRPO objective is clipped to stay within the trust region:  \\( \text{clip}\left( r_{i,t}(\theta), 1 - \epsilon_\mathrm{low}, 1 + \epsilon_\mathrm{high} \right) \\). With ⟦T124⟧ the loss does not clip, so the ⟦T125⟧ metrics count the tokens outside the trust region.
- ⟦T126⟧: The average ratio of token probabilities that were clipped on the lower bound of the trust region:  \\(r_{i,t}(\theta) < 1 - \epsilon_\mathrm{low}\\).
- ⟦T127⟧: The smallest per-completion fraction of tokens clipped on the lower bound of the trust region:  \\(r_{i,t}(\theta) < 1 - \epsilon_\mathrm{low}\\).
- ⟦T128⟧: The average ratio of token probabilities that were clipped on the upper bound of the trust region:  \\(r_{i,t}(\theta) > 1 + \epsilon_\mathrm{high}\\)。
- `clip_ratio/high_max`：在信任区域上限上剪切的令牌的最大每次完成分数：\\(r_{i,t}(\theta) > 1 + \epsilon_\mathrm{high}\\)。

其他指标描述了异步管道。

每个**日志窗口**记录一次指标：自上一个日志以来记录的所有内容，涵盖最后的`logging_steps`优化器步骤。窗户上方：

- 每次推出、样本或调用测量的平均值，例如 `reward`、`rollout/turns_mean` 和 `tools/latency_s`，是窗口中所有推出、样本或调用的平均值。像 `rollout/generated_tokens_per_s` 这样的比率是总代币除以总秒数。
- 否则，对最后部分包含单词 `count` 的名称进行求和： `sample/dropped_stale_count` 是自最后一个日志（而不是自训练开始以来）删除的样本数。
- 最后一部分包含单词 `max` 或 `min` 的名称，如 `sample/staleness_max` 或 `completions/max_length`，保留最大值或最小值。
- 任何其他指标都是窗口中记录的值的平均值。

单位：- `_s`：秒。
- `tokens_per_s`：每秒令牌数。
- `_frac`：0 到 1 之间的分数。
- `_per_step`：一个优化器步骤中的金额，对窗口中的步骤进行平均。

### 推出指标

- `rollout/duration_s`：一次 rollout 的挂起时间，从调度到 rollout 循环收集它。
- `rollout/generated_tokens_per_s`：自上次报告以来的生成吞吐量，以每秒生成的令牌为单位。
- `rollout/concurrency`：正在运行中的 vLLM 服务器的部署数量。
- `rollout/concurrency_cap`：当前飞行中推出的上限，遵循服务器的负载。参见[Concurrency](#concurrency)。
- `rollout/turns_mean`、`rollout/turns_max`：每次推出的平均和最大回合数。
- `rollout/samples_per_rollout`：每次推出的训练样本数量。在`1.0`之上，一些部署被分叉；在`1.0`以下，有些没有产生经过训练的令牌。参见[Multi-turn rollouts](#multi-turn-rollouts)。
- `rollout/fork_frac`：提示不以持有的令牌开始的回合转换的分数，因此回合开始一个新的样本。
- `rollout/drift_tokens_mean`，`rollout/drift_tokens_max`：分叉重新渲染时持有的代币数量，平均翻转转换（不分叉的算作`0`）。新样本共享分歧之前的代币，因此这就是每个分叉添加到前向中的内容。
- `rollout/score_queue_size`：等待评分的已完成组数。- `rollout/queue_size`：在推出队列中等待的评分样本数量，在训练器拉动它们的位置进行测量。参见[The rollout queue](#the-rollout-queue)。
- `rollout/score_s`：为一组评分的时间。
- `rollout/score_wait_s`：完成的小组在评分之前等待的时间。
- `rollout/score_block_s`：由于评分队列已满，时间生成被阻塞。
- `rollout/backpressure_s`：等待开始推出的时间生成，因为它比训练提前了 `max_staleness` 步骤，是记录窗口中等待时​​间的平均值。参见[Concurrency](#concurrency)。
- `rollout/vllm_retry_count`：重试 vLLM 请求的数量。否则，降级的服务器看起来就像无法解释的缓慢。
- `rollout/vllm_kv_cache_usage_frac`：vLLM KV 缓存使用率（引擎上的最大值），对日志记录窗口中的轮询进行平均。
- `rollout/vllm_running_requests`：服务器引擎正在解码的请求数（vLLM 的`num_requests_running`，各个引擎的总和）。与 `rollout/concurrency` 的差距在于 API 服务器进程中构建响应的部分。
- `rollout/vllm_queued_requests`：服务器已接受但尚未安排的请求数（vLLM 的 `num_requests_waiting`，在引擎上求和）。
- `rollout/vllm_preemption_count`：服务器抢占的请求数（vLLM 的`num_preemptions_total`，在引擎上求和）。权重同步会重置服务器的缓存，从而抢占每个正在运行的请求，因此这不是压力信号。

### 工具指标- `tools/latency_s`、`tools/{tool_name}/latency_s`：在所有工具和每个工具上执行工具调用所花费的时间。
- `tools/{tool_name}/call_count`、`tools/{tool_name}/failure_count`：每个工具的调用次数和失败调用次数。
- `tools/unknown_name_count`：调用不存在的工具的次数。与运行并引发的工具不同，这是一个策略错误。
- `tools/parallel_calls_mean`：调用工具的辅助消息中工具调用的平均次数。
- `tools/loop_exhausted_frac`：在每次部署中，在 `max_tool_calling_iterations` 处切断的部署部分，同时仍在调用工具，包括没有调用的部署以及随后被删除的组。仅当培训师拥有工具时才记录。

`HarnessAsyncGRPOTrainer` 将其中大部分记录在相同的名称下。有关差异，请参阅[Training on harnesses](openenv#metrics)。

### 环境指标

- `env/reset_s`：部署开始之前在环境`reset()` 中花费的时间。仅当提供 `environment_factory` 时才记录。
- `env/reward_s`：部署结束后在环境`get_reward()` 中花费的时间。仅当环境定义`get_reward`时记录。

### 指标示例- `sample/forwarded_tokens_mean`、`sample/forwarded_tokens_max`：每个样本转发的令牌的平均和最大数量。
- `sample/trained_tokens_mean`：每个样本训练的令牌的平均数量。
- `sample/time_in_queue_s`：样本在接受训练之前在推出队列中等待的时间。
- `sample/staleness_mean`、`sample/staleness_max`：生成样本的策略与对其进行训练的策略之间的权重更新次数。 `sampling/importance_sampling_ratio/*` 和 `sampling/sampling_logp_difference/*` 指标将这种陈旧性与训练推理不匹配相结合：远离 `1.0` 的比率或远离 `0.0` 零陈旧性的对数概率差异表明不匹配，例如与服务器的 dtype 差异。
- `sample/dropped_stale_count`：超过`max_staleness`而被丢弃的样本数量。

### 批量指标- `batch/forwarded_tokens_per_step`、`batch/trained_tokens_per_step`：所有进程中每步转发和训练的令牌数量。
- `batch/samples_per_step`、`batch/groups_per_step`：每步的样本数和不同组的数量。它们的不同之处在于每组的样本数量。
- `batch/microbatches_per_step`：每个步骤的微批次数量。
- `batch/masked_token_frac`：未训练的转发令牌的比例。
- `batch/samples_per_row`、`batch/row_tokens_mean`、`batch/row_tokens_max`：每行的样本数，以及每行转发的令牌的平均和最大数量。
- `batch/row_fill_frac`：行使用的`token_budget` 的分数。
- `batch/row_imbalance`：最昂贵行的注意力成本与平均关注成本的比率。成本最高的行的进程以梯度全归约方式停止其他进程； `1.0`是完美的平衡。
- `batch/packing_ratio`：每个转发令牌打包之前的令牌数量：打包缩小转发的因子，当没有任何共享时，`1.0`。
- `batch/pad_frac`：为使行长度相同而添加的填充部分。它只需要传输费用，在转发之前将其删除。
- `batch/dropped_oversize_count`：超过`token_budget`而丢弃的样本数。

### 性能指标- `perf/step_s`：一个步骤的wall time，包括优化器、权重同步和等待样本的时间。
- `perf/fwd_bwd_s`、`perf/fwd_s`：一步向前和向后传递以及单独向前传递所花费的时间。
- `perf/optimizer_s`：优化器步骤所花费的时间。
- `perf/rollout_wait_s`：由于推出队列为空而导致训练等待的时间。参见[The rollout queue](#the-rollout-queue)。
- `perf/weight_sync_s`：权重同步的时间，分为`perf/weight_sync_pause_s`（等待vLLM暂停）、`perf/weight_sync_barrier_s`（等待其他进程）和`perf/weight_sync_transfer_s`（发送权重）。
- `perf/fwd_bwd_forwarded_tokens_per_s`、`perf/wall_clock_forwarded_tokens_per_s`：在前向和后向传递或整个步骤中每秒转发的令牌数。
- `perf/wall_clock_trained_tokens_per_s`：整个步骤中每秒训练的令牌数。
- `perf/fwd_bwd_mfu`、`perf/wall_clock_mfu`：模型在前向和后向传递或整个步骤中对训练设备的使用失败。它们排除了 vLLM 服务器。仅当训练设备在训练精度下的峰值计算已知，并且 FLOPs 估计支持模型架构（例如 Llama、Mistral、Gemma 3、GPT-OSS、Qwen3 或 DeepSeek-V3）时才记录。

## 定制

### 配置 vLLM 服务器训练器使用 vLLM 服务器生成，它到达`vllm_server_base_url`（默认为`http://localhost:8000`）：

```bash
VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --api-server-count 8 \
    --max-model-len 4096
```

- `VLLM_SERVER_DEV_MODE=1` 和 `--weight-transfer-config` 公开训练器发送其权重的端点。
- `--logprobs-mode processed_logprobs` 使服务器在温度和 top-k/top-p 之后返回其采样的分布的对数概率，这就是重要性比的比较。
- `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1` 让 API 服务器在处理生成输出时应答新请求，因此启动每个权重同步的暂停不会等待它们（请参阅下面的警告）。
- `--api-server-count 8` 保留得分居中请求便宜的最高对数概率（请参阅下面的警告）。- `--max-model-len` 是您期望的最大总序列长度（提示和完成）。较低的值会减少服务器上的 GPU 内存使用量，从而为 KV 缓存释放更多内存并提高吞吐量。一个好的起点是提示长度加上配置中的`max_completion_length`。使用工具时，每回合加起来就是 `max_completion_length` 代币加上工具结果，因此将其设置为您期望的最长对话。如果回合的提示加上`max_completion_length`长于`--max-model-len`，则服务器拒绝请求，并且运行因服务器错误而停止。使用`top_k`或`top_p`，服务器会在到达`--max-model-len`时停止该回合，并且仅拒绝已经那么长的提示。这也是默认的`token_budget`。

有些模型拥有很大的权重，训练永远不会改变，例如 Qwen4 的 41 GB n-gram 表。使用 `--sleep-preserve-parameter-names '<pattern>'`（vLLM 0.32 或更高版本）启动服务器，它会保留自己的名称匹配的权重副本，然后训练器将其从每个权重同步中删除。 vLLM 将模式与其权重名称进行匹配，并将训练器与检查点的名称进行匹配，因此请选择与两者都匹配的一个，例如 Qwen4 的 `'*.ple_embedding.*'`。在 Qwen4-35B-A3B 上，权重同步时间从 22.6 秒缩短到 1.75 秒。> [!警告]
> 确保服务器使用与训练器不同的 GPU，否则可能会遇到 NCCL 错误。您可以通过 `CUDA_VISIBLE_DEVICES` 环境变量指定要使用的 GPU。

> [!警告]
> 序列化最高日志概率是 vLLM 的 API 服务器中的 CPU 工作，并且使用其默认的单个 API 服务器 `num_sampler_logprobs=8` 将生成吞吐量减半。在 vLLM 0.32 或更高版本上使用 `--api-server-count 8` 启动服务器：在具有 1.5B 至 7B 模型的一台 H100 上测量，前 8 个对数概率的成本低于生成吞吐量的 3%。在 vLLM 0.31 上，相同的标志仍然会留下 20% 到 40% 的损失，由 [vllm-project/vllm#58181](https://github.com/vllm-project/vllm/pull/58181) 修复上游。> [!警告]
> 接收到的日志概率输出多于其处理能力的 API 服务器会在几秒钟内停止应答新请求：vLLM 仅允许其他请求进入 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE` 输出块之间，默认情况下为 128。然后，训练器等待开始每个权重同步（`perf/weight_sync_pause_s`）的暂停，同时服务器继续使用旧权重进行生成。在 1.5B 模型上使用 vLLM 0.34 进行测量，每秒生成 57k 个令牌，具有 8 个 API 服务器和`num_sampler_logprobs=8`：61 个暂停中的 7 个花费了 5 秒以上，最长的花费了 24.5 秒。对于 `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1`，每次暂停的时间都在 0.2 秒以内。 [vllm-project/vllm#69166](https://github.com/vllm-project/vllm/pull/69166) 消除了对上游的需求。一台 API 服务器每秒生成约 7,000 个令牌，因此达到饱和状态，因此当服务器生成的令牌超过每个 API 服务器的令牌时，也要提高 `--api-server-count`。

### 并发

三个限制决定一次运行的部署数量。前两者会自行适应；第三个是你设置的。**陈旧性。** `max_staleness` 设置生成可以在训练器之前运行的训练步骤数。工作人员在令牌中跟踪这一点，因为步骤中的样本数量随着完成时间的延长或缩短而变化。在每个步骤之后，训练器都会计算其使用的令牌，并让工作器保持最多 `max(max_staleness, 1)` 倍的排队或正在进行的令牌数量。在第一步之前，它假设每一行都已满。仅当低于该限制时，工作人员才会开始一组新的部署。一开始它还不知道一次推出会产生多少代币，因此它一次启动一组，直到第一组完成。最终仍超过`max_staleness`步的样本将被丢弃。**vLLM 负载。** 一次发送 vLLM 太多请求会使其变慢：KV 缓存已满，vLLM 必须暂停并重做一些请求。因此，工作人员还对一次运行的部署数量保持实时限制，记录为 `rollout/concurrency_cap`，并每 5 秒检查服务器的 `/metrics` 进行调整。该限制从适合 KV 缓存的全长 (`KV cache tokens / max_model_len`) 的请求数量开始，因此服务器在开始时不会过载。虽然 KV 缓存使用率保持在 60% 以下且没有请求等待，但限制会增加 25%，每次完成的部署最多增加一次。当使用率超过 80% 时，它会下降 30%：正在运行的请求继续运行，新的请求等待。如果服务器没有`/metrics`端点，则限制为`max_concurrent_rollouts`。

**资源。** `max_concurrent_rollouts`（默认为`512`）是一次运行的部署的上限。这是您为自己设定的一个限制，因为培训师无法看到您的环境和工具可以处理什么。每个正在运行的部署都使用一个环境，可以在此大小的线程池上运行同步工具调用，并保持与 vLLM 服务器的连接打开。将其设置为那些可以处理的内容，例如您的环境服务器接受的会话数：

```python
from trl import AsyncGRPOConfig

training_args = AsyncGRPOConfig(
    ...,
    max_concurrent_rollouts=64,
)
```如果太低，生成速度就会减慢。转出在运行工具或在轮次之间等待时（不仅是在 vLLM 生成时）保留其插槽，因此调用许多工具的转出需要更多插槽来保持 vLLM 忙碌。如果它远高于默认值，vLLM 服务器可以开始删除连接。

> [!提示]
> 记录的指标显示哪个限制阻碍了发电：
>
> - `rollout/backpressure_s` 大于零：过时限制。生成领先于训练，当推理速度快于训练时，这是预期的。
> - `rollout/concurrency` 位于 `rollout/concurrency_cap`，低于 `max_concurrent_rollouts`：vLLM 服务器的负载。
> - `rollout/concurrency` `max_concurrent_rollouts`，低 `rollout/vllm_kv_cache_usage_frac` 和高 `perf/rollout_wait_s`：天花板。如果您的环境和工具允许，请提高`max_concurrent_rollouts`。

### 推出队列

工作人员将评分的样本推入队列，训练人员从队列中取出。四个指标描述了该队列：

- `rollout/queue_size`：有多少样本正在等待。
- `sample/time_in_queue_s`：单个样本在接受训练之前等待的时间，其陈旧性的时间部分。
- `perf/rollout_wait_s`：由于队列为空，训练等待了多长时间。
- `rollout/backpressure_s`：一代人等待了多长时间，因为它比训练提前了`max_staleness`步。最后两张是镜像。与队列大小一起阅读，它们会告诉您哪一侧是瓶颈：

- 队列接近空，`perf/rollout_wait_s`高：**世代限制**。训练师正在挨饿；查看 `rollout/generated_tokens_per_s`、`rollout/concurrency` 和 `rollout/score_queue_size`。
- 队列持有大约 `max_staleness` 步的代币，`rollout/backpressure_s` 高：**受训练者限制**。生成受到阻碍，`sample/staleness_mean`位于其边界附近。
- 都高：`max_staleness` 限制本身太紧。在样品到达队列之前，飞行中的部署就将其填满，因此培训师会在生成被阻止的同时等待。提高`max_staleness`。
- 均接近于零：平衡。

### 饱和度和重复项

该策略从一个组的推出之间的差异中学习：每个优势都是针对该组的平均奖励。当一个组的每次推出都获得相同的奖励时，它们都获得零优势，因此该组被丢弃（参见[Logged metrics](#logged-metrics)）并且不会向策略传授任何内容。随着运行的饱和，越来越多的组最终会出现这样的情况，要么是因为每次部署都解决了提示问题，要么因为没有一个解决了问题。四个指标可以区分这些情况，每个指标都回答自己的问题，因此您可以直接从图表中阅读它们：|公制|问题|
| ---| ---|
| `frac_zero_std_groups` |有多少群体没有信号？
| `reward_zero_std_groups` |这些群体陷入困境的地方是：他们的平均奖励。对于 0/1 奖励，它是每次推出通过的奖励所占的份额，因此 0.9 意味着几乎所有奖励都已解决，0.1 意味着几乎所有奖励每次推出都失败 |
| `reward` |该策略对每个评分组（包括掉线组）的效果如何？
| `completions/duplicate_frac` |采样是否仍然为相同的提示提供不同的推出 |

根据您的奖励范围，一起阅读前三部分：| `frac_zero_std_groups` | `reward_zero_std_groups` | `reward` |诊断 |做什么|
| ---| ---| ---| ---| ---|
|低|任何（对少数群体有噪音）|任何| **健康**：大多数群体产生梯度 |什么都没有|
|攀登|接近该范围的顶部|攀登| **在顶部饱和**：对于策略来说，提示变得太容易了，这就是成功运行通常的结束方式 |停止运行，或转向更难的提示 |
|高|接近该范围的底部|低而平坦| **卡在底部**：提示太难，或者奖励功能从来不给积分 |首先检查`completions/clipped_ratio`，因为补全在其答案得分为 0 之前就被切断，然后读取一些补全以检查奖励函数是否解析它们 |
|攀登|坠落|坠落| **回归**：过去通过的小组现在一起失败 |检查 `completions/duplicate_frac` 和 `entropy` 是否塌陷 |
|高|在中间|任何| **混合**：奖励为 0/1，有些提示太简单，有些提示太难。通过部分学分奖励，小组也可以陷入相同的部分分数|阅读发布 |`completions/duplicate_frac` 是在所有轮次中重复早期推出其组代币以代币的推出份额。相同的推出会获得相同的奖励，因此重复也会推高`frac_zero_std_groups`。

| `completions/duplicate_frac` |诊断 |
| ---| ---|
|接近 0，对于完成时间短到足以偶然重复的任务有一个较小的基线 | **健康**：组的推出是独立采样的 |
|跳转至`(num_generations - 1) / num_generations` | **采样不再是随机的**：每个组都作为一次部署的副本返回。例如，温度为 0，或数据并行 vLLM 引擎解码相同的文本，因为它们共享采样种子（工作器在每个请求中发送一个唯一的种子以防止出现这种情况）|
|缓慢爬升，`entropy` 下降 | **崩溃**：该策略正在收敛为每个提示的一个答案 |

这些指标是在工作人员对一组进行评分时记录的，而不是在对其样本进行训练时记录的，因此它们稍微提前于训练运行，并包括后来因超过`max_staleness`而丢弃样本的组。无法对 rollout 进行评分的组，因为每个返回 `None` 的奖励函数都会被丢弃并计入 `frac_zero_std_groups`，但它没有奖励，因此 `reward_zero_std_groups` 将其排除在外。### 树包装

每个进程将微批次的样本打包成一行，无需填充。一行是一个**前缀树**，而不是串联：由多个样本共享的令牌被转发一次，并且注意力仍然准确地显示每个样本自己的历史记录。一个组的 rollout 都会重复其提示，并且多轮 rollout 的每一轮都会重复到目前为止的对话，因此前向会按打包率缩小（`batch/packing_ratio`）。这只是布局更改：每个经过训练的令牌都保留自己的目标、优势和旧的对数概率，并且其对数概率与自行转发样本相匹配。

在一个提示的两次推出中，其中 `p` 是提示，`a`、`b` 是两个完成：

```
1. Rollouts         r0:  p1 p2 p3 a1 a2                10 tokens
                    r1:  p1 p2 p3 b1 b2

2. Trie             S0 [p1 p2] ─┬─ S1 [p3 a1 a2]       p3 is not shared: a position predicts
                                └─ S2 [p3 b1 b2]       one token, and p3 predicts a1 or b1

3. Packed row       index         0  1 |  2  3  4 |  5  6  7
   (depth-first)    input_ids    p1 p2 | p3 a1 a2 | p3 b1 b2    8 tokens: everything but attention
                    position_ids  0  1 |  2  3  4 |  2  3  4    runs on 8 instead of 10
                    segment      S0    | S1       | S2

4. Attention        segment   queries    keys and values: the segment's path in the trie
   (one call)       S0        p1 p2      p1 p2              index 0 1
                    S1        p3 a1 a2   p1 p2 p3 a1 a2     index 0 1 2 3 4
                    S2        p3 b1 b2   p1 p2 p3 b1 b2     index 0 1 5 6 7

5. Loss             r0: a1 a2 predicted at index 2 3   each trained token is predicted at the index
                    r1: b1 b2 predicted at index 5 6   of the token before it in its rollout
```

一些后果：- **任何公共前缀都是共享的**：提示的推出，以及跨提示的公共系统提示或工具架构。示例将转到已保存其组的行，其提示已在该行。当该行已满时，如果进程仍然有空行，或者如果没有提升加载最多的行（这会设置微批次的时间），则样本将转到另一行；否则微批次将关闭。
- **没有共享的内容是普通包装**：每个样本都是其自己的段，这是普通的无填充包装。
- **仅 K/V 被重复**：每个后代片段收集一次共享前缀，这大约是解包训练所容纳的内容，并且具有分组查询注意力的小内容。
- **支持门控 DeltaNet 混合**（Qwen3.5、Qwen3.6、Qwen3-Next，...）：它们的卷积读取每个令牌自己的前辈，并且它们的分块增量规则从其父级的最终状态开始每个段。
- **支持 Mamba2 混合体**（Nemotron-H、Nemotron 3）：与门控 DeltaNet 一样，它们的卷积读取每个标记自己的前身，并且它们的分块扫描从其父级的最终状态开始每个段。- **支持 LFM2**：它的短卷积读取每个标记自己的前身。
- **支持 Inkling 2 和 Inkling 2 Mini**：它们的短卷积和注意力遵循每个样本的路径，整个树在每层一次 FlexAttention 调用中：相对位置偏差是沿每条路径的 `score_mod`，注意力池会重新调整其输出。
- **支持 Qwen3.8-Flash-Next 和 Qwen4**（变压器 >=5.26.0）：它们的 n-gram 移位、PLE 短卷积和索引器选择遵循每个样本的路径，并且它们的注意力在每个查询选择的键上运行 Triton 内核。`token_budget` 限制一行的标记，对共享标记计数一次。默认情况下，它是服务器的`max_model_len`，因此任何样本都不能超过它。在没有任何共享的情况下，树打包的运行速度大约与普通无填充打包的速度相同，并且加速比大致随打包比率而增长（在 Qwen3-0.6B 和 H100 上，比率为 3.4 时，加速比约为 2.8 到 3 倍）。该比率是共享前缀乘以每行样本，因此`batch/samples_per_row`是领先指标：接近1，则无法共享任何内容，杠杆为`token_budget`。当样本很长时，`batch/row_fill_frac`很重要：10k 令牌样本无法很好地平铺 32k 预算（三个适合，四个永远做不到，因此计划者通常会得到两个，并且行运行大约 77％ 满），而 10k 令牌样本则几乎完美地平铺它。

根据吞吐量判断树打包，`batch/trained_tokens_per_step / perf/fwd_bwd_s`。打包的微批次包含更多样本，因此`perf/fwd_bwd_s`上升，而除以转发令牌的`perf/fwd_bwd_mfu`下降：两者都不是回归。每行更多的样本也意味着每步绘制的卷展次数更多，因此世代限制的运行变得更是如此。批量指标组成：一个步骤保存 `gradient_accumulation_steps × num_processes` 行，因此 `batch/samples_per_step` 大约是 `batch/samples_per_row` 的许多倍，对于令牌也是如此。双方仅就步骤的微批次之间的变化达成一致，因为每步指标是总和，每行指标是均值。

> [!提示]
> 任何使行更长或更少的行为都会删除共享。一次从不分叉的多轮对话是一个长样本，`rollout/samples_per_rollout`表示一次对话给出了多少个样本。

### Top-k 和 top-p 采样

Top-k 和 top-p 重新规范化受限候选集而不是整个词汇表上的采样分布。服务器的对数概率反映了这一点（`--logprobs-mode processed_logprobs`），因此训练器必须在同一组上进行归一化，否则每个重要性比都会有偏差：整个词汇表下的标记概率低于其从中提取的候选集下的概率（[DeepSeek-V3.2](https://huggingface.co/papers/2512.02556)，第 3.1 节）。使用`top_p < 1`或`top_k > 0`，工作人员向服务器询问每个采样令牌的候选集，并且训练器重新规范化其对数概率。这还需要两个服务器标志，并且必须设置`top_k`，因为 vLLM 用它来限制候选集的大小：

```bash
VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --api-server-count 8 \
    --max-model-len 4096 \
    --return-sampling-mask \
    --enable-scale-out  # vLLM 0.30.0 and later, drop on earlier versions
```

```python
from trl import AsyncGRPOConfig

training_args = AsyncGRPOConfig(
    ...,
    top_p=0.95,
    top_k=512,
)
````--return-sampling-mask` 使 vLLM 记录候选集（vLLM 0.28 或更高版本，在其 V2 模型运行器上：`VLLM_USE_V2_MODEL_RUNNER=1` 如果服务器拒绝该标志），并且 `--enable-scale-out` 公开返回它的 token-in-token-out 端点（vLLM 0.30 或更高版本：早期版本在没有标志的情况下提供它并拒绝它）。工作线程在服务器启动时检查两者。较旧的 vLLM 无法返回该集合，因此培训师会不断对整个词汇进行标准化，并警告偏差比率。

### 使用 PEFT 训练适配器

我们支持与 🤗 PEFT 库紧密集成，让您训练适配器并在 Hub 上共享它们，而不是训练整个模型。

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import AsyncGRPOTrainer
from trl.rewards import accuracy_reward

if __name__ == "__main__":
    dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

    trainer = AsyncGRPOTrainer(
        model="Qwen/Qwen3.5-2B",
        reward_funcs=accuracy_reward,
        train_dataset=dataset,
        peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear"),
    )
    trainer.train()
```

每次权重同步都必须将更新的策略发送到服务器。默认情况下，训练器将适配器合并到基本模型中，并发送完整的合并权重，对于每次同步的 7B 模型来说，该权重约为 15 GB。使用 `--enable-lora` 启动 vLLM 服务器，它仅发送适配器，在 `r=32` 处大约 160 MB：

```bash
VLLM_SERVER_DEV_MODE=1 VLLM_V1_OUTPUT_PROC_CHUNK_SIZE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs \
    --max-model-len 4096 \
    --enable-lora \
    --max-lora-rank 32 \
    --max-loras 6
```

`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` 公开训练器将每个新适配器发布到的端点。保持`--weight-transfer-config`与`--enable-lora`一致：训练器仅在启动时选择同步模式，此时服务器已经启动，合并同步是后备。当 `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` 与多个 API 服务器结合使用时，vLLM 不会启动，因此请将此命令中的 `--api-server-count 8` 排除在外。使用单个 API 服务器时，分数居中所请求的最高对数概率会使生成吞吐量减半（请参阅[Configuring the vLLM server](#configuring-the-vllm-server)）。为了避免这种情况，请使用`score_centering=False`进行训练或使用与`--api-server-count 8`配合使用的合并同步。

`--max-lora-rank` 必须是 `1, 8, 16, 32, 64, 128, 256, 320, 512` 之一。它设置服务器可以服务的最高等级，而不是它将服务的等级，因此`r=4`适配器在`8`下可以正常工作。 `--max-loras` 必须至少为 `max_staleness + 2`：训练器会注册 `max_staleness + 1` 适配器版本，以便在旧策略下启动的部署可以在其下完成，而不是在生成中期切换策略，并且每次同步都会在卸载最旧的版本之前加载下一个版本。训练器在启动时检查这两个值，并告诉您使用什么来重新启动服务器。

vLLM 从磁盘而不是通过网络加载适配器，因此训练器将每个版本写入 `<output_dir>/.vllm_lora/` 并为服务器提供路径。如果服务器在不同的计算机上运行，​​则该目录必须位于双方都可以看到的文件系统上。> [!警告]
> `<output_dir>/.vllm_lora/` 是一个服务缓存，而不是保存经过训练的适配器的地方。它只保存最新版本，并且每个版本在脱离过时窗口后不久就会被删除。检查点是保护你训练的适配器的东西，所以不要关闭它们：使用`save_strategy="no"`，一个多小时的运行结束后不会留下任何东西。 `output_dir` 还必须能够被服务器读取，并且必须比作业的寿命更长，因此节点本地暂存将不起作用，即使它会保持与慢速共享文件系统的同步。

> [!提示]
> 适配器同步并不总是更快。当 vLLM 为 LoRA 适配器提供服务时，vLLM 生成每个令牌的速度大约比为合并权重提供服务时慢 1.33 到 1.39 倍，并且生成通常是 RL 中挂钟时间的主导因素。您得到的回报是每次同步时的暂停时间短得多，并且同步带宽减少约 1%。如果生成吞吐量是您的瓶颈，合并同步通常仍然是更好的选择。> [!注意]
> 合并同步将合并权重舍入为 bf16，这会丢弃适配器更新的一部分，因此 vLLM 采样的策略与正在训练的适配器略有不同。重要性采样会在训练期间对其进行纠正，但如果您打算在之后单独使用适配器，则更喜欢适配器同步。

### 使用自定义奖励函数

[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)支持使用自定义奖励功能。为了确保兼容性，您的奖励函数必须满足以下要求：

奖励函数可以是同步 Python 可调用函数，也可以是异步 `async def` 协程。当您提供多个奖励函数时，它们会同时运行：异步函数一起等待，同步函数在线程中运行，因此它们的延迟会重叠。

1. **输入参数**：
   - 该函数必须接受以下作为关键字参数：
     - `prompts`（包含提示），
     - `completions`（包含生成的补全），
     - `completion_ids`（包含标记化完成），
     - 数据集可能具有的所有列名称（但`prompt`）。例如，如果数据集包含名为 `ground_truth` 的列，则将使用 `ground_truth` 作为关键字参数调用该函数。满足此要求的最简单方法是在函数签名中使用`**kwargs`。
   - 数据集位于[conversational format](dataset_formats#conversational)，因此`prompts`和`completions`是消息字典列表。

2. **返回值**：函数必须返回浮点数列表。每个浮点数代表一次完成对应的奖励。

> [!警告]
> 奖励函数在 rollout Worker 中运行，这是一个单独的进程，因此传递给它的所有内容都是 **pickled**。每个奖励函数、工具和`environment_factory`（以及它们关闭的任何内容）都必须是可挑选的：使用模块级函数、[⟦T366⟧](https://docs.python.org/3/library/functools.html#functools.partial)或**可调用类实例**。 Lambda 和闭包将 `TypeError` 提高到 `trainer.train()`。这与[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)不同，在[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)中，奖励函数被称为进程内，闭包起作用。
>
> 推出过程也使用`CUDA_VISIBLE_DEVICES=""`运行，因此无法使用GPU。 GPU 支持的奖励模型（例如`AutoModelForSequenceClassification` 记分器）加载时不会出现错误，但会默默地回退到 CPU。保持奖励函数轻量（验证器如`accuracy_reward`、格式或长度检查）。如果您需要 GPU 奖励模型，请在单独的 GPU 上的自己的推理引擎（vLLM、TGI 等）后面提供服务，并让可挑选的奖励函数通过 HTTP 调用它。
>> rollout Worker 是一个守护进程，因此奖励函数、工具和环境无法使用 `multiprocessing` 启动子进程（`Pool` 或 `ProcessPoolExecutor` 因`daemonic processes are not allowed to have children` 失败）。请改用线程、`async`函数或`subprocess`。

#### 示例 1：奖励更长的完成时间

下面是奖励较长完成时间的奖励函数的示例：

```python
def reward_func(completion_ids, **kwargs):
    """Reward function that assigns higher scores to longer completions (in terms of token count)."""
    return [float(len(ids)) for ids in completion_ids]
```

您可以按如下方式测试：

```python
>>> prompts = [[{"role": "user", "content": "The sky is"}], [{"role": "user", "content": "The sun is"}]]  # not used in the reward function, but the trainer will pass it
>>> completions = [[{"role": "assistant", "content": " blue."}], [{"role": "assistant", "content": " in the sky."}]]  # not used in the reward function, but the trainer will pass it
>>> completion_ids = [[6303, 13], [304, 279, 12884, 13]]
>>> reward_func(prompts=prompts, completions=completions, completion_ids=completion_ids)
[2.0, 4.0]
```

#### 示例 2：以特定格式奖励完成情况

下面是一个奖励函数的示例，用于检查完成是否具有特定格式。这个例子的灵感来自于论文[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://huggingface.co/papers/2501.12948)中使用的_formatreward_函数。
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

下面是一个奖励函数的示例，用于检查完成是否正确。这个例子的灵感来自论文[DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://huggingface.co/papers/2501.12948)中使用的_准确度奖励_函数。该数据集包含一个名为 `ground_truth` 的列。

```python
import re

def reward_func(completions, ground_truth, **kwargs):
    # Regular expression to capture content inside \boxed{}
    matches = [re.search(r"\\boxed\{(.*?)\}", completion[0]["content"]) for completion in completions]
    contents = [match.group(1) if match else "" for match in matches]
    # Reward 1 if the content is the same as the ground truth, 0 otherwise
    return [1.0 if c == gt else 0.0 for c, gt in zip(contents, ground_truth)]
```

您可以按如下方式测试该功能：

```python
>>> prompts = [
...     [{"role": "user", "content": "Solve the equation $2x + 3 = 7$."}],
...     [{"role": "user", "content": "Solve the equation $3x - 5 = 10$."}],
... ]
>>> completions = [
...     [{"role": "assistant", "content": r"The solution is \boxed{2}."}],
...     [{"role": "assistant", "content": r"The solution is \boxed{6}."}],
... ]
>>> ground_truth = ["2", "5"]
>>> reward_func(prompts=prompts, completions=completions, ground_truth=ground_truth)
[1.0, 0.0]
```

#### 示例 4：多任务奖励函数下面是在[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)中使用多个奖励函数的示例。在这个例子中，我们定义了两个特定于任务的奖励函数：`math_reward_func`和`coding_reward_func`。 `math_reward_func` 根据数学问题的正确性来奖励，而 `coding_reward_func` 根据解决方案是否有效来奖励编码问题。

```python
from datasets import Dataset
from trl import AsyncGRPOTrainer

# Define a dataset that contains both math and coding problems
dataset = Dataset.from_list(
    [
        {"prompt": [{"role": "user", "content": "What is 2+2?"}], "task": "math"},
        {"prompt": [{"role": "user", "content": "Write a function that returns the sum of two numbers."}], "task": "code"},
        {"prompt": [{"role": "user", "content": "What is 3*4?"}], "task": "math"},
        {"prompt": [{"role": "user", "content": "Write a function that returns the product of two numbers."}], "task": "code"},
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
if __name__ == "__main__":
    trainer = AsyncGRPOTrainer(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        reward_funcs=[math_reward_func, coding_reward_func],
        train_dataset=dataset,
    )

    trainer.train()
```

在此示例中，`math_reward_func`和`coding_reward_func`设计用于处理包含数学和编码问题的混合数据集。数据集中的`task`列用于确定对每个问题应用哪个奖励函数。如果数据集中的样本没有相关的奖励函数，则奖励函数将返回`None`，[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)将继续执行有效的函数和任务。这使得[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)能够处理具有不同适用性的多种奖励功能。

请注意，[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)将忽略奖励函数返回的`None`奖励，仅考虑相关函数返回的奖励。这确保了模型针对相关任务进行训练，并忽略没有相关奖励函数的任务。

#### 示例 5：异步奖励函数自定义奖励函数也可以定义为 `async def` 协程。如果您的奖励取决于缓慢的 I/O（例如，调用远程服务），这非常有用。当您传递多个异步奖励函数时，[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)会同时执行它们，因此它们的延迟会重叠。

下面是模拟 I/O 绑定操作的异步奖励函数的最小示例：

```python
import asyncio

async def async_reward_func(prompts, completions, **kwargs):
    # Simulate an I/O-bound call (e.g., HTTP request, database lookup)
    await asyncio.sleep(0.01)
    # Simple toy reward: 1.0 if the completion is non-empty, else 0.0
    return [1.0 if completion else 0.0 for completion in completions]
```

#### 将奖励函数传递给训练器

要使用您的自定义奖励函数，请将其传递给[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)，如下所示：

```python
from trl import AsyncGRPOTrainer

trainer = AsyncGRPOTrainer(
    reward_funcs=reward_func,
    ...,
)
```

您可以将多个奖励函数作为列表传递；该列表可能包括同步和异步函数：

```python
from trl import AsyncGRPOTrainer

trainer = AsyncGRPOTrainer(
    reward_funcs=[reward_func, async_reward_func1, async_reward_func2],
    ...,
)
```

奖励将计算为每个函数的奖励之和。

### 自定义推出循环

生成、奖励、优势和过滤在[AsyncRolloutLoop](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop)的推出过程中运行。要更改其中之一，请对循环进行子类化，重写该步骤的方法，并将子类设置为训练器子类上的`loop_cls`。训练器的构造函数不会改变。|方法|叫 |默认 |
|---|---|---|
| `filter_prompt(row_index, row, epoch)` |在生成之前，每次提示一次 |接受每一个提示|
| `generate_one(prompt, tools, group_id)` |每次推出一次 |多回转刀具循环|
| `generate_one_turn(prompt_ids)` |每个采样请求一次|一个带有配置采样设置的 vLLM 请求 |
| `compute_advantages(group)` |每组一次，奖励合计为`group.rewards` |集团内奖励标准化|
| `setup()`、`close()` |当循环开始和停止时 |什么都没有|

例如，停止采样的课程会提示策略已解决，其阈值位于配置子类中：

```python
from dataclasses import dataclass

import numpy as np

from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.trainer.async_grpo_trainer import AsyncRolloutLoop


@dataclass
class CurriculumConfig(AsyncGRPOConfig):
    pass_rate_cap: float = 0.9


class CurriculumRolloutLoop(AsyncRolloutLoop):
    def filter_prompt(self, row_index, row, epoch):
        return self.pass_rates.get(row_index, 0.0) < self.config.pass_rate_cap

    async def setup(self):
        self.pass_rates = {}

    def compute_advantages(self, group):
        scored = group.rewards[~np.isnan(group.rewards)]
        if len(scored):
            self.pass_rates[group.row_index] = float(np.mean(scored > 0))
        return super().compute_advantages(group)


class CurriculumTrainer(AsyncGRPOTrainer):
    loop_cls = CurriculumRolloutLoop
```

举一个更大的例子，[⟦T397⟧](https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation)训练一个多智能体团队：它的`generate_one`运行整个团队的episode（多个智能体通过`generate_one_turn`进行采样并互相发送消息）作为一次部署，并且它的`compute_advantages`和`compute_loss`使每个团队在损失中同等计算。奖励在`reward_funcs`、定义`get_reward`的环境以及`reward`（自定义`generate_one`在其[Rollout](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.Rollout)上设置）上求和：与法官评分、通过异步奖励函数或在`generate_one`内评分。 `compute_advantages` 为每个组运行，包括因所有得分奖励相等而被丢弃的组；下降看的是奖励，而不是优势。该循环是在生成的进程中构建的，因此在模块级别定义子类并将训练代码保留在`if __name__ == "__main__":`下。在`setup`中创建客户端，它在循环的事件循环上运行，而不是覆盖`__init__`。 `filter_prompt` 拒绝的提示将在该时期被跳过并计入该时期，就像删除的组一样。如果它拒绝一个纪元的每个提示，则会引发循环。

### 从检查点恢复基础[Trainer](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.Trainer)通过跳过并重播它已经训练过的批次来恢复，这不适用于实时推出队列，因此`ignore_data_skip`始终是`True`。相反，尚未训练的第一个提示的索引会保存到每个检查点旁边的`rollout_state.json`，并在恢复时恢复，因此工作人员快进到该提示而无需重放样本。这是“训练过的”位置，而不是生成器的位置：工作线程按照推出队列深度提前运行，并且在运行结束时这些缓冲的样本会丢失，因此从生成器的位置恢复将跳过已生成但从未训练过的提示。流数据集 ([IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)) 无法重新定位，因此其工作线程会从恢复时的第一个提示重新启动。

## 代理培训

异步 GRPO 支持 **代理训练**：模型在生成过程中调用工具并从结果中学习。- **工具**是暴露给模型的普通 Python 函数（同步或异步）。使用 `tools` 进行无状态调用（计算器、网络搜索）。
- **环境**是更通用的形式：每次部署时新鲜构建的有状态对象，其公共方法作为工具公开，加上一个`reset`生命周期挂钩和一个可选的`get_reward`，让它拥有奖励。当您需要每次部署状态、重置挂钩或环境拥有的奖励时，请使用`environment_factory`。

它们组成 — 您可以将独立的 `tools` 与 `environment_factory` 一起传递。

### 工具

`tools` 参数需要一个 Python 函数列表（同步或异步），用于定义代理可用的工具：

```python
from trl import AsyncGRPOTrainer

trainer = AsyncGRPOTrainer(
    tools=[tool1, tool2],
    ...,
)
```

每个工具必须是一个标准的 Python 函数，具有 **类型提示的参数和返回类型**，以及描述其用途、参数和返回值的 **Google 风格的文档字符串**。
欲了解更多详情，请参阅[Passing tools guide](https://huggingface.co/docs/transformers/en/chat_extras#passing-tools)。该模型通过名称调用工具，因此每个工具都在其 `__name__` 下注册，并且必须是 **模块级函数**，这也使其可供部署工作人员选择。同步工具在大小为 `max_concurrent_rollouts` 的线程池上运行，因此慢速工具永远不会阻塞正在运行的其他部署。在一个助手轮内，工具调用按照模型发出它们的顺序运行。因此，最多`max_concurrent_rollouts`的同步工具可以同时运行，因此读取或写入共享状态的工具必须是线程安全的。

> [!提示]
> 工具调用循环要求聊天模板“保留前缀”（附加工具消息不得更改早期消息的呈现方式）。对于已知的模型系列（例如 Qwen3、DeepSeek-V3），启用工具后，TRL 会自动交换已修补的训练模板。完整列表请参见[Chat Templates](chat_templates#training-templates)。

使用[AsyncGRPOConfig](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOConfig)中的`max_tool_calling_iterations`来限制刀具调用次数。默认情况下没有限制，当模型在没有工具调用的情况下产生响应转弯时，生成就会停止。

示例：

```python
from trl import AsyncGRPOTrainer

def multiply(a: int, b: int) -> int:
    """
    Multiplies two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The product of the two integers.
    """
    return a * b

async def async_add(a: int, b: int) -> int:
    """
    Asynchronously adds two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The sum of the two integers.
    """
    return a + b

trainer = AsyncGRPOTrainer(
    tools=[multiply, async_add],
    ...,
)
```

### 环境

您还可以通过`environment_factory`提供工具。在此模式下，[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 每次部署都会创建一个环境实例，并将环境的公共方法公开为工具。> [!注意]
> 训练器为每次运行的部署保留一个环境实例，并在部署之间重复使用，因此一次最多存在 `max_concurrent_rollouts` 实例。如果每个实例在远程环境服务器上打开一个会话（如[OpenEnv](openenv)），则该服务器必须接受那么多并发会话。参见[Server concurrency](openenv#server-concurrency)。

当您使用`environment_factory`时，环境拥有数据：没有外部`train_dataset`。每次推出时，`reset()`都会生成任务——从环境所拥有的语料库中进行自我采样，或者按程序生成状态——并返回提示。 `max_steps` 设置训练长度。以下是对目标进行自采样并公开 `increment` 方法（作为工具公开）的环境的最小示例。

```python
import random

from trl import AsyncGRPOConfig, AsyncGRPOTrainer

class IncrementEnv:
    # Reserved methods
    def reset(self, **kwargs) -> str | None:  # required; called at the start of each rollout
        self.counter = 0
        self.target = random.randint(1, 6)  # self-sample the task
        return f"Increment the counter by {self.target}."  # returned string becomes the prompt

    def get_reward(self) -> float:  # optional: the environment scores itself from its own state
        return float(self.counter == self.target)

    # Public methods (exposed as tools)
    def increment(self, step: int) -> int:
        """
        Increment the internal counter.

        Args:
            step: Value to add to the counter.

        Returns:
            The updated counter value.
        """
        self.counter += step
        return self.counter

if __name__ == "__main__":
    trainer = AsyncGRPOTrainer(
        model="Qwen/Qwen3-0.6B",
        args=AsyncGRPOConfig(max_steps=1000, chat_template_kwargs={"enable_thinking": False}),
        environment_factory=IncrementEnv,
    )
    trainer.train()
```

环境类有两个保留方法：`reset`和`get_reward`。与任何其他公共方法不同，这些方法不会作为工具暴露给模型。- `reset`（必需）在推出开始时调用。它可以返回 `None` 或字符串。当它返回一个字符串时，该字符串就是用户提示符。
- `get_reward`（可选，同步或异步）不接受任何参数并返回`float`：环境根据其自身的内部状态对刚刚运行的剧集进行评分（游戏以胜利结束吗？这个词被猜到了吗？）。每次完成的部署都会调用一次，并充当奖励来源。

两者都在工作线程的工具线程池上运行，因此缓慢的环境会延迟其自身的推出，但不会延迟其他正在运行的工具。它们的持续时间记录为 `env/reset_s` 和 `env/reward_s`。

> [!注意]
> 由于环境在每个 `reset()` 上进行自采样，GRPO 组的 `G` 成员可能不会共享相同的初始状态，从而使组基线稍微嘈杂。对于组内的相同状态，让`reset()`从共享密钥确定性地导出状态。

#### 提供外部数据集（可选）您可以提供外部`train_dataset`，而不是让环境自行采样。例如，当您的任务已经存在于数据集中，或者在 [multiple environments](#multiple-environments) 之间路由时。每次推出时，训练器都会对一行进行采样，使用其 `"prompt"` 列作为提示，并将该行的列作为关键字参数传递给 `reset()`（以便环境从数据集中读取任务）。

```python
from datasets import Dataset
from trl import AsyncGRPOTrainer

# Each row carries the prompt and the task data (here, the counter target to reach).
dataset = Dataset.from_dict(
    {
        "prompt": [[{"role": "user", "content": f"Increment the counter to {i}."}] for i in range(1, 7)],
        "target": list(range(1, 7)),
    }
)

class IncrementEnv:
    def reset(self, target, **kwargs) -> None:  # the row's `target` column arrives as a keyword argument
        self.counter = 0
        self.target = target

    def get_reward(self) -> float:
        return float(self.counter == self.target)

    def increment(self, step: int) -> int:  # exposed as a tool (see the full docstring above)
        self.counter += step
        return self.counter

if __name__ == "__main__":
    trainer = AsyncGRPOTrainer(
        model="Qwen/Qwen3-0.6B",
        train_dataset=dataset,  # the dataset owns the task; the "target" column reaches reset(target=...)
        environment_factory=IncrementEnv,
    )
    trainer.train()
```

### 奖励

环境拥有的奖励和训练师拥有的奖励并不排斥。通过`reward_funcs`获得从完成中自然计算的奖励（例如对文本的格式检查）_并且_让环境通过`get_reward`返回其与状态相关的奖励。所有来源的总和权重为 1。

```python
def format_reward(completions, **kwargs):  # trainer-owned: scores the completion text
    ...

trainer = AsyncGRPOTrainer(
    model="Qwen/Qwen3-0.6B",
    args=AsyncGRPOConfig(max_steps=1000),
    reward_funcs=format_reward,          # trainer-owned: scores the completion
    environment_factory=IncrementEnv,    # env-owned: scores its internal state via `get_reward`
)
```

### 多个环境要在一次运行中训练混合任务（例如编码任务和游戏），请将映射环境名称的字典传递给工厂，而不是单个可调用的。每个部署都会通过数据集中的 `environment` 字段选择其环境，并且**仅公开该环境的工具**。这可以避免泄漏不相关的工具（游戏的`move`工具到编码示例，反之亦然）。每个环境仍然拥有其数据并从`reset()`返回提示，因此数据集只需要`environment`列在它们之间路由。

```python
import random

from datasets import Dataset
from trl import AsyncGRPOConfig, AsyncGRPOTrainer


class CodingEnv:
    def reset(self, **kwargs) -> str:
        n = random.randint(1, 20)
        return f"Compute the {n}th Fibonacci number."

    def run_code(self, code: str) -> str:  # exposed as a tool only for "coding" examples
        """Run the given Python code and return its stdout.

        Args:
            code: The Python source to execute.

        Returns:
            The captured standard output.
        """
        ...

class GameEnv:
    def reset(self, **kwargs) -> str:
        return "Reach the goal tile."

    def move(self, action: str) -> str:  # exposed as a tool only for "game" examples
        """Apply an action to the game and return the new observation.

        Args:
            action: One of "up", "down", "left", "right".

        Returns:
            The observation after the move.
        """
        ...

# The dataset only routes: each row picks the environment for that rollout
if __name__ == "__main__":
    dataset = Dataset.from_dict({"environment": ["coding", "game"] * 500})

    trainer = AsyncGRPOTrainer(
        model="Qwen/Qwen3-0.6B",
        args=AsyncGRPOConfig(chat_template_kwargs={"enable_thinking": False}),
        train_dataset=dataset,
        reward_funcs=reward_func,
        environment_factory={"coding": CodingEnv, "game": GameEnv},
    )
    trainer.train()
```

环境实例可以跨步骤重用（在情节之间重置），因此昂贵的`__init__`只需支付一次，而不是每个步骤。 `environment` 字段由训练器消耗，并且**不**转发到 `reset`。

### 多回合推出每个回合都会通过聊天模板呈现整个对话并从中生成。聊天模板并不总是以相同的方式呈现不断增长的对话（例如，有些模板会放弃先前回合的推理），因此回合的提示令牌可能与迄今为止持有的令牌不同。在推出结束时，工作人员将各个轮次协调为训练样本：以持有的令牌开始提示的轮次将附加到同一样本中，而任何其他轮次都会开始一个新的轮次。每个生成的令牌都在一个样本中进行训练，因此分叉会消耗前向令牌，但不会产生训练信号。

首次推出的每个样本都会获得该首次推出的优势。 `rollout/fork_frac` 和 `rollout/drift_tokens_*` 显示如何协调转弯。

### 环境集成

要训练在自己的harness内运行的代理，例如Harbor沙箱中的编码代理，请参阅OpenEnv指南中的[Training on harnesses](openenv#training-on-harnesses-training-real-coding-agents-harbor)。

## 训练视觉语言模型

视觉语言模型（Qwen3.5、Qwen3.6、Qwen3-VL...）可以在**纯文本**数据集上进行训练。像往常一样传递模型 ID；其他什么都没有改变。**视觉塔被冻结。**纯文本数据集永远不会生成图像标记，因此该塔永远不会被前向传递所使用。文本模型之外的所有内容（视觉塔、多模式投影仪）都有`requires_grad=False`：它没有梯度，也没有优化器状态，​​但权重同步仍然将其与其他权重一起发送。该塔仍处于负载状态，因此其重量会消耗 GPU 内存。

> [!警告]
> **尚不支持图像。** 包含图像的提示不会传递到 vLLM 服务器或训练前向传递。多模态训练还需要无填充打包路径来从图像网格构建 3D M-RoPE 位置，此处未实现。

## AsyncGRPOTrainer[[trl.AsyncGRPOTrainer]]

#### trl.AsyncGRPOTrainer[[trl.AsyncGRPOTrainer]]

```python
trl.AsyncGRPOTrainer(model: str | PreTrainedModel, reward_funcs: collections.abc.Callable[..., list[float]] | list[collections.abc.Callable[..., list[float]]] | None = None, args: trl.trainer.async_grpo_config.AsyncGRPOConfig | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), peft_config: PeftConfig | None = None, tools: list[collections.abc.Callable] | None = None, environment_factory: collections.abc.Callable[[], trl.trainer.async_grpo_trainer._SupportsReset] | dict[str, collections.abc.Callable[[], trl.trainer.async_grpo_trainer._SupportsReset]] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L3004)

**参数：**model (`str` 或 [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel)) ：要训练的模型。可以是： - 字符串，即在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径，例如 `'./my_model_directory/'`。该模型加载了其配置中声明的架构：[AutoModelForImageTextToText](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForImageTextToText)用于视觉语言检查点（其视觉塔已加载但冻结，请参阅[Training Vision Language Models](async_grpo_trainer#training-vision-language-models)），[AutoModelForCausalLM](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM)否则。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/model#transformers.PreTrainedModel)对象。其注意力实现切换到训练器的树注意力后端进行打包训练。  配置中的模型名称用于标识 vLLM 服务器上用于生成的模型。reward_funcs (`RewardFunc | list[RewardFunc]`, *可选*) ：用于计算奖励的奖励函数。为了计算奖励，我们使用提示和完成来调用所有奖励函数，并对奖励进行求和。当环境通过`environment_factory`提供奖励时可以省略（见下文）。 Can be either:  - A single reward function: The function is provided with the prompts and the generated completions, plus any additional columns in the dataset.它应该返回奖励列表。奖励函数可以是同步的，也可以是异步的，当奖励不适用于这些样本时，也可以返回`None`。这对于多任务训练非常有用，其中不同的奖励函数适用于不同类型的样本。当奖励函数为样本返回 `None` 时，该奖励函数将从该样本的奖励计算中排除。欲了解更多详情，请参阅[Using a custom reward function](#using-a-custom-reward-function)。 - 奖励函数列表，其中每一项都是如上所述的奖励函数。所有功能的奖励相加。  Unlike [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer), rewards are computed in a spawned child process, so each reward function (along with `tools` and `environment_factory`) must be picklable: use a module-level function, `functools.partial`,或者一个可调用的类实例——lambda 和闭包将在启动时失败。工具注册在其`__name__`下，因此它们必须是模块级函数。子进程也使用 `CUDA_VISIBLE_DEVICES=""` 运行，因此 GPU 支持的奖励模型在 CPU 上运行（速度较慢），而不是在训练器的 GPU 上运行。

args（[AsyncGRPOConfig](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)，*可选*）：用于训练的数据集。它必须包含列 `"prompt"`。数据集中的任何其他列都将被忽略。样本必须采用 [conversational](dataset_formats#conversational) 格式：每个样本包含结构化消息（例如角色和内容）。  仅当提供 `environment_factory` 并且环境拥有（或按程序生成）数据时才可以省略，并从其 `reset()` 方法返回提示。在这种情况下，必须设置`max_steps`来定义训练长度。

processing_class ([PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.1/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase), *可选*) ：用于处理数据的处理类。填充边必须设置为“左”。如果`None`，则从具有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)的模型名称加载处理类。必须设置填充令牌`tokenizer.pad_token`。如果处理类没有设置填充标记，则将使用`tokenizer.eos_token`作为默认值。回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表。将它们添加到[here](https://huggingface.co/docs/transformers/main_classes/callback)中详细说明的默认回调列表中。  如果您想删除使用的默认回调之一，请使用 [remove_callback](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.Trainer.remove_callback) 方法。

优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。将默认为模型上的 `AdamW` 实例以及由 `args` 控制的 [get_linear_schedule_with_warmup](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/optimizer_schedules#transformers.get_linear_schedule_with_warmup) 给出的调度程序。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。当 vLLM 服务器使用`--enable-lora`启动时，LoRA 适配器会作为适配器而不是合并权重同步到它；请参阅 AsyncGRPO 文档的 LoRA 部分。工具（`Callable`列表，*可选*）：模型在生成过程中可以调用的可调用工具函数（同步或异步）列表。每个工具都应该是一个标准的 Python 函数，具有正确类型提示的参数和返回值，以及描述其用途、参数和返回值的 Google 风格的文档字符串。有关更多详细信息，请参阅：https://huggingface.co/docs/transformers/en/chat_extras#passing-tools。该模型使用函数的名称、类型提示和文档字符串来确定如何调用它。确保模型的聊天模板支持工具使用，并且已针对工具调用进行了微调。environment_factory (`EnvironmentFactory` 或 `dict[str, EnvironmentFactory]`, *可选*) ：创建并返回环境实例的可调用对象，或将环境名称映射到此类可调用对象的字典。环境类应该定义可以在生成过程中作为工具调用的方法。每种方法应符合上述`tools`相同的要求。环境还必须实现一个可调用的 `reset` 方法，可用于重置各代之间的状态。 `reset` 方法应返回 `None` 或字符串：当它返回字符串时，该字符串会在生成之前附加到最后一条用户消息中。环境还可以定义一个不带参数并返回 `float` 的 `get_reward` 方法：当存在时，环境拥有奖励，并且每次完成的部署都会调用 `get_reward` 来根据环境的内部状态对其进行评分。它与 `reward_funcs` 一起充当额外的奖励源（权重为 1，记录在环境的类名称下），然后变得可选。  通过单个可调用，每个示例都使用相同的环境，每个部署都有一个实例，因此它们的交互保持隔离。对于字典，每个示例必须带有 `environment` 字段选择按名称指定其环境，并且只有该环境的工具会在其提示中公开 - 让单个运行混合任务（例如编码环境和游戏）。此功能是实验性的，可能随时更改或删除，恕不另行通知。

组相对策略优化 (GRPO) 方法的培训师。该算法最初是在
纸[DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language
Models](https://huggingface.co/papers/2402.03300)。该训练器是 GRPO 的异步版本，其中
生成被卸载到外部 vLLM 服务器，该服务器与训练、解耦部署一起异步运行
来自梯度更新循环。

示例：

```python
>>> from trl import AsyncGRPOTrainer
>>> from trl.rewards import accuracy_reward
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

>>> trainer = AsyncGRPOTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     reward_funcs=accuracy_reward,
...     train_dataset=dataset,
... )
>>> trainer.train()
```

要自定义对哪些提示进行采样、如何生成部署或如何计算优势，子类
[AsyncRolloutLoop](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop)并将其设置为训练师的`loop_cls`。 TRL 在中构建循环

推出流程：

```python
>>> class CurriculumTrainer(AsyncGRPOTrainer):
...     loop_cls = CurriculumRolloutLoop
```

#### 火车[[trl.AsyncGRPOTrainer.train]]

```python
train(resume_from_checkpoint: str | bool | None = None, trial: optuna.Trial | dict[str, Any] | None = None, ignore_keys_for_eval: list[str] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L1465)

**参数：**resume_from_checkpoint（`str`或`bool`，*可选*）：如果是`str`，则为由`Trainer`的先前实例保存的已保存检查点的本地路径。如果 `bool` 且等于 `True`，则加载 *args.output_dir* 中由 `Trainer` 的先前实例保存的最后一个检查点。如果存在，训练将从此处加载的模型/优化器/调度器状态恢复。

试验（`optuna.Trial`或`dict[str, Any]`，*可选*）：试运行或用于超参数搜索的超参数字典。

ignore_keys_for_eval (`list[str]`, *可选*) ：模型输出中的键列表（如果它是字典），在训练期间收集评估预测时应忽略这些键。

**返回：** `~trainer_utils.TrainOutput`

包含全局步数、训练损失和指标的对象。

主要培训切入点。

#### save_model[[trl.AsyncGRPOTrainer.save_model]]

```python
save_model(output_dir: str | None = None, _internal_call: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4133)

将保存模型，以便您可以使用`from_pretrained()`重新加载它。

只会从主进程中保存。

####push_to_hub[[trl.AsyncGRPOTrainer.push_to_hub]]

```python
push_to_hub(commit_message: str | None = 'End of training', blocking: bool = True, token: str | None = None, revision: str | None = None, private: bool | None = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/transformers/trainer.py#L4393)

**参数：**

commit_message (`str`，*可选*，默认为`"End of training"`)：推送时提交的消息。阻塞（`bool`，*可选*，默认为`True`）：函数是否仅在`git push`完成时返回。

token（`str`，*可选*，默认为`None`）：具有写入权限的令牌，可以覆盖Trainer的原始参数。

revision (`str`, *可选*) ：要提交的 git 修订版本。默认为“主”分支的头部。

private (`bool`, *可选*) ：创建存储库时是否将其设为私有。默认为`args.hub_private_repo`。如果存储库已存在，则无效。

kwargs (`dict[str, Any]`, *可选*) ：传递给`~Trainer.create_model_card`的附加关键字参数。

**退货：**

如果是`blocking=False`，则推送模型的存储库的 URL，或者跟踪模型的 `Future` 对象
如果`blocking=True`，则提交进度。

将 `self.model` 和 `self.processing_class` 上传到存储库 `self.args.hub_model_id` 上的🤗 模型中心。

## AsyncGRPOConfig[[trl.AsyncGRPOConfig]]

#### trl.AsyncGRPOConfig[[trl.AsyncGRPOConfig]]

```python
trl.AsyncGRPOConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: str = 'constant', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 1, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = True, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = False, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, dtype: str = 'float32', trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, num_generations: int = 8, max_completion_length: int = 2048, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, chat_template_kwargs: dict | str | None = None, max_tool_calling_iterations: int | None = None, vllm_server_base_url: str = 'http://localhost:8000', vllm_server_timeout: float = 1800.0, epsilon: float = 0.2, epsilon_high: float | None = None, score_centering: bool = True, vllm_importance_sampling_clip_min: float = 0.5, vllm_importance_sampling_clip_max: float = 5.0, num_sampler_logprobs: int = 8, token_budget: int | None = None, max_concurrent_rollouts: int = 512, max_staleness: int = 4, weight_sync_steps: int = 1, rollout_worker_timeout: float = 300.0, log_completions: bool = False, num_completions_to_print: int | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_config.py#L22)

**控制模型的参数：**

model_init_kwargs（`dict[str, Any]`或`str`，*可选*）：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，在从路径实例化模型时使用。加载处理类时也会使用`revision`值。dtype (`str`，*可选*，默认为`"float32"`)：加载模型的数据类型，`"auto"`，`"bfloat16"`，`"float16"`或`"float32"`之一。它默认为`"float32"`，因为该训练器测量的训练推理不匹配（[Defeating the Training-Inference Mismatch via FP16](https://huggingface.co/papers/2510.26788)）对训练器自身的精度很敏感。缩小端到端差距还需要以相同的数据类型 (`vllm serve --dtype`) 为 vLLM 服务器提供服务；火车启动时，不匹配会被记录为警告。 `model_init_kwargs` 中的`dtype` 优先。  这仅设置加载权重的数据类型。在具有混合精度的 FSDP 下（`bf16=True` 是默认值），在分片之前将每个可训练参数加速向上转换为 fp32，因此无论`dtype` 所说，主权重和优化器状态都是 fp32，而前向和后向运行在 bf16 或 fp16 中。然后检查点以混合精度数据类型写入，而不是以 fp32 写入。如果没有 FSDP，则不会有任何升级：`dtype="bfloat16"` 和 `bf16=True` 保持 bf16 权重和优化器状态，​​这是纯粹的 bf16 训练。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.1/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)。router_aux_loss_coef（`float`，*可选*）：混合专家（MoE）模型的负载平衡辅助损失系数，添加到具有此权重的训练损失中。如果未设置，则使用模型配置声明的值。设置为`0.0`以禁用它。与非 MoE 型号一起使用时失败。

**控制生成的参数：**

num_ Generations (`int`，*可选*，默认为`8`)：每个提示采样的代数。

max_completion_length（`int`，*可选*，默认为`2048`）：每个 vLLM 请求生成的最大令牌数，因此在多轮部署中每轮。

温度（`float`，*可选*，默认为`1.0`）：采样温度。温度越高，完成的随机性越大。top_p（`float`，*可选*，默认为`1.0`）：控制要考虑的顶部令牌的累积概率的浮点。必须在 (0, 1] 中。设置为 1.0 以考虑所有标记。低于 `1.0`，也必须设置 `top_k`，并且 vLLM 服务器 (>= 0.28) 以 `--return-sampling-mask` 开头（加上来自 vLLM 0.30 的 `--enable-scale-out`）：训练器重新标准化其对候选的对数概率设置每个令牌的采样位置，就像服务器一样，旧的 vLLM 保留整个词汇表。

top_k（`int`，*可选*，默认为`0`）：为 top-k 过滤保留的最高概率词汇标记的数量。如果`0`，则禁用top-k-过滤并考虑所有令牌。任何其他值都需要`top_p`下描述的服务器标志。

min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 0.0 到 1.0 之间的值。典型值在 0.01-0.2 范围内。在`0.0`之上，`top_k`也必须设置，服务器标志在`top_p`下描述。

chat_template_kwargs (`dict[str, Any]`, *可选*) ：生成补全时传递给 `apply_chat_template` 函数的附加关键字参数。max_tool_calling_iterations (`int`, *可选*) ：训练代理时工具调用的最大次数。如果`None`，则没有限制，并且当模型在没有工具调用的情况下生成响应转弯时，生成停止。当达到限制时，最后生成的回合的工具调用不会执行，并且完成会随着该回合结束，因此最终的工具调用（例如提交答案的工具调用）永远不会执行。

**控制 vLLM 服务器的参数：**

vllm_server_base_url（`str`，*可选*，默认为`"http --//localhost:8000"`）：用于生成的 vLLM 服务器的基本 URL（例如，`"http://localhost:8000"`）。

vllm_server_timeout（`float`，*可选*，默认为`1800.0`）：调用 vLLM 服务器的超时（以秒为单位）：等待其在启动、每个生成请求和每个权重同步调用时准备好。等待服务器和权重同步调用在它用完时引发；重试超时的生成请求。

**控制训练的参数：**

epsilon (`float`，*可选*，默认为`0.2`)：用于裁剪的 Epsilon 值。epsilon_high (`float`, *可选*) ：用于裁剪的上限 epsilon 值。如果未指定，则默认为与参数`epsilon`中指定的下限相同的值。论文[DAPO](https://huggingface.co/papers/2503.14476)推荐`0.28`。

Score_centering (`bool`，*可选*，默认为`True`)：是否使用分数居中（[paper](https://huggingface.co/papers/2609.20807)）而不是裁剪目标进行训练：每个采样令牌的重要性加权分数减去其在vLLM采样器下的期望，以便恒定的优势不会将策略拉向采样器。期望取自每个位置最有可能的 `num_sampler_logprobs` 标记，采样器报告其对数概率。

vllm_importance_sampling_clip_min（`float`，*可选*，默认为`0.5`）：策略和vLLM采样器之间的重要性比率的下界C_min。比率超出 [`vllm_importance_sampling_clip_min`, `vllm_importance_sampling_clip_max`] 的代币将从损失中删除（屏蔽重要性采样）。

vllm_importance_sampling_clip_max (`float`，*可选*，默认为`5.0`)：重要性比的上限C_max。num_sampler_logprobs（`int`，*可选*，默认为`8`）：vLLM 采样器为每个生成的标记请求的最高对数概率数，由分数居中使用。更多覆盖采样器的概率质量，但序列化成本更高；服务器的 `--max-logprobs` 对其进行限制。

token_budget (`int`, *可选*) ：单行转发的最大代币数量（一个 DP 级别的转发）。 `TokenBudgetBatcher` 形成注意力成本平衡的微批次，其每行都保持在此预算范围内，从而独立于样本计数限制峰值内存（每行的样本数量变为动态）。预算限制了唯一的令牌而不是原始令牌，因此多个样本共享的令牌计数一次，并且它也限制了行的损失项。如果 `None`（默认），则将其设置为 vLLM 服务器的 `max_model_len`（在训练开始时查询）——提示上限 + 完成长度——因此任何推出样本都不会超出预算。长度超过 `token_budget` 的样本不适合任何行，并会被删除并发出警告。

**控制异步推出管道的参数：**max_concurrent_rollouts（`int`，*可选*，默认为`512`）：一次运行的最大推出数量。每个都拥有一个环境，可以运行同步工具调用，并保持与 vLLM 服务器的连接，因此将其设置为这些资源可以占用的资源。在其下方，正在运行的部署数量遵循 vLLM 服务器的 KV 缓存使用情况和`max_staleness`。

max_staleness (`int`，*可选*，默认为`4`)：rollout 样本在被删除之前可以落后于当前模型版本的最大权重更新步骤数。一代被保留：仅当令牌排队并在飞行中符合训练师在 `max(max_staleness, 1)` 步骤中消耗的内容时，才会开始一组新的部署。

Weight_sync_steps（`int`，*可选*，默认为`1`）：权重同步到 vLLM 服务器之间的训练步骤数。

rollout_worker_timeout（`float`，*可选*，默认为`300.0`）：自 rollout Worker 上次心跳起的秒数，之后训练器将其视为挂起并中止。

**控制日志记录的参数：**log_completions (`bool`，*可选*，默认为`False`)：是否在评分后与`rich`一起打印每组的（提示、完成）对的样本。

num_completions_to_print (`int`, *可选*) ：使用 `rich` 打印的完成数。如果`None`，则记录所有完成情况。

[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 的配置类。

此类仅包含特定于异步 GRPO 训练的参数。完整列表
训练参数请参考[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)文档。注意默认值
该类别中的内容可能与 [TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments) 中的内容不同。

> [!注意]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.1/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`1`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。
> - `lr_scheduler_type`：默认为 `constant` 而不是 `linear`（见下文）。
> - `ignore_data_skip`：默认为`True`，而不是`False`；基本训练器的跳过和重播循环不适用于异步推出队列。
> - `remove_unused_columns`：默认为`False`而不是`True`，并且必须保留`False`：每个数据集列都传递给奖励函数。> [!注意]
> 消息模式协调下的训练时长和学习率：
> 多轮对话可以分叉成可变数量的训练行（对话的重写
> 开始一个新行），因此每个时期的样本数以及优化器步骤数不是
> 预先知道。结果是：
> - `num_train_epochs` 通过对 *prompt* 数据集进行完整遍历来限制训练，计算为
> 实际训练过的不同提示。这与叉子产生的行数无关，因此请求
> N epoch 总是对数据进行 N 次训练。当`max_steps`未设置时，这是停止条件
> 而`max_steps`只是一个安全上限。
> - `max_steps`，如果显式设置 (`> 0`)，则接管作为停止条件（由优化器步骤限制，而不是
> 比按纪元）并禁用基于纪元的停止。
> - `lr_scheduler_type` 默认为 `constant` 因为衰减范围是在优化器步骤中测量的，这
> 当步数取决于分叉速率时，无法预先获知。对于衰减的学习率，设置
> 腐烂的时间表和明确的`max_steps`。

## AsyncRolloutLoop[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop]]#### trl.trainer.async_grpo_trainer.AsyncRolloutLoop[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop]]

```python
trl.trainer.async_grpo_trainer.AsyncRolloutLoop(config: AsyncGRPOConfig, model_name: str, dataset: Dataset, reward_funcs: list[collections.abc.Callable[..., list[float]]], processing_class: PreTrainedTokenizerBase, eos_token_ids: list[int], rollout_buffer: Queue, model_version_value: Synchronized, token_allowance: Synchronized, heartbeat_value: Synchronized, failed_event: Event, exception_info_queue: Queue, metrics_queue: Queue, tools: list[collections.abc.Callable] | None = None, environment_factory: collections.abc.Callable[[], object] | dict[str, collections.abc.Callable[[], object]] | None = None, score_queue_maxsize: int = 16, lora_name: str | None = None, dataset_start_index: int = 0, max_dropped_groups: int | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L904)

在衍生的推出过程中为[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)生成并评分推出。

默认实现GRPO。要自定义运行，请将其子类化，仅覆盖更改的方法，并设置
子类为训练师的`loop_cls`。每个提示都会按顺序执行：

- [filter_prompt()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.filter_prompt)：是否生成提示。
- [generate_one()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.generate_one)：一次全面部署，调用
  [generate_one_turn()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.generate_one_turn) 适用于每个采样请求。
- `num_generations` 部署组进行评分：其奖励是训练师的 `reward_funcs` 的总和，
  定义 `get_reward` 和 [Rollout](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.Rollout)`.reward` 的环境。然后
  [compute_advantages()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.compute_advantages) 每组运行一次。

[setup()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.setup) 和 [close()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.close)
在循环的事件循环上创建和释放资源，就像 HTTP 客户端一样。钩子可以读取`self.config`（a
[AsyncGRPOConfig](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOConfig)的子类可以携带自己的字段）和`self.tokenizer`。由于循环是建立在
生成的进程中，子类必须是可导入的（在模块级别定义）。

#### filter_prompt[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop.filter_prompt]]

```python
filter_prompt(row_index: int, row: dict[str, typing.Any], epoch: int)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L1654)

**参数：**

row_index (`int`) ：训练数据集中的行索引。

row (`dict[str, Any]`) ：数据集行。epoch (`int`) ：在此之前对数据集的完整遍历次数。

**返回：** `bool`

`True` 生成提示的 `num_generations` 卷展栏，`False` 跳过它。

是否生成提示。被拒绝的提示将在该时期被跳过并计为已消耗，就像
掉队了。默认情况下接受每个提示。拒绝整个纪元的每个提示，因为没有批次
之后就可以联系到教练了。

####generate_one[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop.generate_one]]

```python
generate_one(prompt: list[dict[str, str]], tools: list[collections.abc.Callable], group_id: int = 0)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L1700)

**参数：**

提示（`list[dict[str, Any]]`）：提示消息。

工具 (`list[Callable]`) ：此部署可用的工具：训练器的`tools`，加上使用`environment_factory`时环境的公共方法。

group_id (`int`，*可选*，默认为`0`)：卷展栏所属组的标识符。

**退货：** [Rollout](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.Rollout)

完成的推出。

生成一个卷展栏以进行提示。默认情况下，多轮工具循环：每一轮都会使用聊天模板呈现整个对话，并对
回复[generate_one_turn()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.generate_one_turn)并运行工具调用它
包含，直到模型停止调用工具或达到`max_tool_calling_iterations`。将其覆盖为
生成方式不同，例如使用代理框架。返回`Rollout.turns`中的每个采样请求，
因为训练序列是根据它们构建的，并设置 `Rollout.reward` 来对此处的推出进行评分。

####generate_one_turn[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop.generate_one_turn]]

```python
generate_one_turn(prompt_ids: list[int])
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L1817)

**参数：**

Prompt_ids (`list[int]`) ：完整提示的令牌 ID。

**退货：** `TurnRecord`

提示和采样的标记及其对数概率。使用`top_k`或`top_p`，它
还保存每个采样令牌的候选集，并且`num_sampler_logprobs`是采样器的顶部
对数概率。

使用配置的采样设置（`temperature`、`top_p`、`top_k`、
`min_p`、`repetition_penalty` 和 `max_completion_length`）。

#### 计算优势[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop.compute_advantages]]

```python
compute_advantages(group: RolloutGroup)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L1948)

**参数：**

组（[RolloutGroup](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.RolloutGroup)）：`num_generations`推出一个提示，其总奖励为`group.rewards`。

**返回：** `np.ndarray`每次推出都会带来一项优势，顺序为 `group.rewards`。

计算每次推出一组的一个优势。默认情况下，每个奖励在组内标准化；推出
具有 NaN 奖励的优势是`0`，并且被排除在平均值和标准差之外。

它适用于每个组。然后，无论优势如何，得分奖励均等的组将被丢弃
返回。

#### 设置[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop.setup]]

```python
setup()
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L1163)

创建其他钩子所需的资源，例如 HTTP 客户端。在循环的事件循环上运行
第一个提示。默认情况下不执行任何操作。

#### 关闭[[trl.trainer.async_grpo_trainer.AsyncRolloutLoop.close]]

```python
close()
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L1169)

发布[setup()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.setup)创建的内容。当循环停止时运行，
包括失败时。默认情况下不执行任何操作。

## 推出[[trl.trainer.async_grpo_trainer.Rollout]]

#### trl.trainer.async_grpo_trainer.Rollout[[trl.trainer.async_grpo_trainer.Rollout]]

```python
trl.trainer.async_grpo_trainer.Rollout(completion: list[dict[str, str]], completion_ids: list[int], turns: list[trl.trainer.async_grpo_trainer.TurnRecord], tool_call_count: int = 0, tool_failure_count: int = 0, reward: float | None = None, rollout_id: str = <factory>)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L706)

**参数：**

完成（`list[dict[str, Any]]`）：提示后生成的消息，采用对话格式。作为`completions`传递给奖励函数。

completion_ids (`list[int]`) ：生成的完成的令牌 ID。作为`completion_ids`传递给奖励函数。轮次 (`list[TurnRecord]`) ：按顺序生成推出的采样请求。训练序列是根据它们构建的：对采样的标记进行训练，每个提示的其余部分是上下文。

tool_call_count（`int`，*可选*，默认为`0`）：推出期间进行的工具调用次数。

tool_failure_count（`int`，*可选*，默认为`0`）：失败的工具调用数量。

奖励（`float`，*可选*）：在生成时计算的奖励，例如由外部评分者。它被添加到奖励函数和环境的奖励中。如果`None`，则此推出不会从此来源获得任何奖励。

rollout_id (`str`, *可选*) ：标识训练行中的 rollout，用于调试。默认为新的随机十六进制 ID。

一次完成的部署，由 [generate_one()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.generate_one) 返回。

## TurnRecord[[trl.trainer.async_grpo_trainer.TurnRecord]]

#### trl.trainer.async_grpo_trainer.TurnRecord[[trl.trainer.async_grpo_trainer.TurnRecord]]

```python
trl.trainer.async_grpo_trainer.TurnRecord(prompt_ids: list[int], output_ids: list[int], output_log_probs: list[float] = <factory>, output_mask: list[int] | None = None, output_sampling_mask: list[list[int]] | None = None, output_sampler_logprobs: list[dict[int, float]] | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L572)

**参数：**

Prompt_ids (`list[int]`) ：本轮发送的完整提示的令牌 ID，包括对话的每个早期轮次。

output_ids (`list[int]`) ：采样器生成的令牌 ID。output_log_probs（`list[float]`，*可选*，默认为`[]`）：`output_ids`中每个标记的采样器日志概率。当其中任何一个接受培训时需要。

output_mask（`list[int]`，*可选*）：`output_ids`中的每个标记有一个值：`1`用于训练标记，`0`仅将其保留为上下文。如果`None`，则对每个输出标记进行训练。

output_sampling_mask（`list[list[int]]`，*可选*）：`output_ids`中的每个标记一个列表：采样器可以从`top_k`/`top_p`截断中提取的标记ID。如果`None`，完整的词汇。

output_sampler_logprobs (`list[dict[int, float]]`, *可选*) ：`output_ids`中每个标记一个字典：采样器最有可能标记的对数概率，以标记 id 为键。用于分数居中（`num_sampler_logprobs`）。

一次采样请求：发送给采样器的提示及其生成的令牌。

## RolloutGroup[[trl.trainer.async_grpo_trainer.RolloutGroup]]

#### trl.trainer.async_grpo_trainer.RolloutGroup[[trl.trainer.async_grpo_trainer.RolloutGroup]]

```python
trl.trainer.async_grpo_trainer.RolloutGroup(prompts: list[list[dict[str, str]]], reward_kwargs: dict[str, list[typing.Any]], completions: list[list[dict[str, str]]], completions_ids: list[list[int]], completions_sequences: list[list[trl.trainer.async_grpo_trainer.TrainingSequence]], tool_call_counts: list[int], tool_failure_counts: list[int], model_version: int, group_id: int, row_index: int, env_rewards: list[tuple[type, float] | None], rollout_rewards: list[float | None], queued_at: float = 0.0, rewards: numpy.ndarray | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/async_grpo_trainer.py#L740)

**参数：**

提示（`list[list[dict[str, Any]]]`）：每次推出的提示。

reward_kwargs (`dict[str, list[Any]]`) ：提示数据集行的其他列，作为关键字参数传递给奖励函数。完成 (`list[list[dict[str, Any]]]`) ：每次部署的完成消息。

completions_ids (`list[list[int]]`) ：每个 rollout 的完成令牌 id。

Completes_sequences (`list[list[TrainingSequence]]`) ：从每次推出构建的训练序列。重新标记化的历史记录在轮次之间发生变化的推出提供了不止一个。

tool_call_counts (`list[int]`) ：每次部署中的工具调用次数。

tool_failure_counts (`list[int]`) ：每次部署中失败的工具调用数量。

model_version (`int`) ：组首次推出开始时的策略版本。

group_id (`int`) ：组的标识符，在推出过程中从`0`开始计数。

row_index (`int`) ：训练数据集中提示行的索引。

env_rewards (`list[tuple[type, float] or None]`) ：对于环境定义了`get_reward`的部署，环境类别及其奖励；否则`None`。

rollout_rewards (`list[float or None]`) : 每次推出的[Rollout](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.Rollout)`.reward`。

queued_at (`float`，*可选*，默认为`0.0`)：当小组排队等待评分时的`time.monotonic()`。

奖励（`np.ndarray`，*可选*）：每次推出的总奖励，对每个奖励源进行求和，当没有源得分时为 NaN。在调用[compute_advantages()](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.trainer.async_grpo_trainer.AsyncRolloutLoop.compute_advantages)之前设置。

一个提示的 `num_generations` 推出，一起评分。每个列表每次推出都有一个条目。### 蒸馏
https://huggingface.co/docs/trl/v1.20.0/distillation_trainer.md