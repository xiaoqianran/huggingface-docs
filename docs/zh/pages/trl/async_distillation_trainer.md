<!-- huggingface-docs: machine-translated zh-CN from English source -->

# Async Distillation

> [!重要]
> 该训练器需要 `vllm`、`transformers>=5.2.0` 和 `kernels`（训练通过 Hub 从 Hub 加载 FlashAttention）。对于分布式训练，仅支持 FSDP2（不支持 DeepSpeed ZeRO）。
>
> 目前，`vllm` 和 `transformers` 具有冲突的依赖约束。要解决此问题，请先安装 vLLM，然后强制安装变压器，然后通过 TRL 的额外功能添加 `kernels`，该版本变压器接受以下引脚：
>
> ```bash
> pip install vllm
> pip install 'transformers>=5.2.0' --no-deps
> pip install 'trl[kernels]'
> ```

## 概述

[experimental.async_distillation.AsyncDistillationTrainer](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationTrainer) 是[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) 的异步对应物，其架构类似于 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)：后台 rollout 工作人员生成学生自己的策略完成情况，并根据教师对它们进行评分，同时训练同时进行，而不是在生成和梯度更新之间交替进行。与同步训练器不同，教师永远不会在本地加载 - 只需要 vLLM 服务器 URL，因此教师可以在与学生和训练器完全独立的硬件上运行，甚至可以是比与学生一起使用的模型大得多的模型。`compute_loss` 最小化学生和教师的每个位置令牌分布之间的广义 Jensen-Shannon 散度（`beta=0.0` 是正向 KL，`beta=1.0` 是反向 KL，中间的值进行插值），使用相同的目标 [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) 和 `ServerDistillationTrainer`。培训始终遵循政策：学生完成其培训的每一项任务。

### 多教师策略蒸馏（MOPD）

MOPD 不是该培训师核心目标所基于的[2306.13649](https://huggingface.co/papers/2306.13649) 论文的一部分（该论文描述了同步、单教师设置）；这是一个单独的方法，在[MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training]( https://huggingface.co/papers/2606.30406)中描述。在那里，MOPD 是三个阶段中的第三个阶段：一般 SFT，然后每个领域一名专家的独立每个领域 RL 训练，然后 MOPD 将这些冻结的专家融合为单个学生。 `AsyncDistillationTrainer` 仅实现第三个融合阶段：每个领域的专家教师必须已经存在（例如，使用 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)/[RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer) 单独进行培训），并且在您将 `teacher_server_urls` 指向他们之前通过 HTTP 提供服务。论文自己的第3阶段使用反向KL（`beta=1.0`），而不是这个训练器默认的`beta=0.0`（前向KL）。`teacher_server_urls` 接受多于一份参赛作品。通过单个条目，每个样本都由一位老师评分（简单的策略蒸馏）。通过多个条目，每个训练样本的`teacher_id`列选择哪个老师对其进行评分 - 例如，将数学提示发送给数学专家老师，将代码提示发送给代码专家老师，每个提示都是独立服务的。每个样本都会发送给一位匹配的教师，不会在教师之间进行平均或整合。缺少或未映射 `teacher_id` 的样本会引发问题，而不是默默地回到错误的老师那里。请参阅 `examples/async_distillation_mopd/async_distillation_mopd.py` 了解可运行示例，该示例将随 [Open-MOPD](https://huggingface.co/papers/2608.19098) 发布的数学、代码和指令跟踪专家融合到其共享 SFT 检查点中，并使用 `examples/async_distillation_mopd/launcher.py` 使用单个 [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs) 命令在 4 个 GPU 上运行它。> [!警告]
> 每个老师都必须共享学生的分词器。完成结果作为原始令牌 ID 传送给教师，教师报告回来的候选 ID 直接在 `compute_loss` 中索引学生自己的词汇。来自与学生相同模型家庭的教师（如 MOPD 示例中，SmolLM3 学生是由同一检查点训练的 SmolLM3 专家融合而成）满足这一点；拥有不同词汇量的老师会默默地训练学生对抗错误的标记，除非其词汇量比学生的词汇量大。**检查点和恢复**：`ignore_data_skip`默认为`True`；基本训练器的跳过和重播循环不适用于实时推出队列。相反，尚未训练的第一个提示的索引会保存到每个检查点旁边的`rollout_state.json`，并在恢复时恢复，因此工作人员快进到该提示而无需重放样本。这是“训练过的”位置，而不是生成器的位置：工作线程按照推出队列深度提前运行，并且在运行结束时这些缓冲的样本会丢失，因此从生成器的位置恢复将跳过已生成但从未训练过的提示。推出是不按顺序完成的，因此该索引之后的一些提示可能已经被训练：它们的位置也被保存，并且工作人员在恢复时跳过它们而不是再次生成它们。流数据集（`IterableDataset`）无法重新定位；他们的工作人员在恢复时从提示 0 重新启动。在使用 `bf16=True`（默认）或 `fp16=True` 的 FSDP 下，即使主权重是 fp32，`model.safetensors` 也会以该 dtype 写入，因此推送的检查点是所服务模型的大小，而不是其两倍； fp32 主权重和优化器状态仍然会转到简历文件（`pytorch_model_fsdp.bin`、`optimizer.bin`），这是简历读取的内容，因此重新苏明不受影响。如果没有 FSDP，检查点也是恢复文件，因此它保留主数据类型。

## 它与[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer)有何不同

在[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer)中，教师是本地加载的模型：生成、教师前向传递和梯度更新都在同一过程中按顺序发生。 [experimental.async_distillation.AsyncDistillationTrainer](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationTrainer) 分离这些问题的方式与 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 分离 GRPO 的推出和更新的方式相同：

- **Rollout Worker**（后台进程）——从学生的 vLLM 服务器生成补全，将完整序列发送回已解析的教师的 `/v1/completions` 和 `prompt_logprobs` 以进行教师强制评分（教师不会生成新的标记），并将准备好训练的样本推送到队列中。
- **训练循环**（主流程）——从队列中提取样本，计算广义 JSD 损失，并更新学生的权重。

由于教师是通过 HTTP 而不是本地前向传递进行评分，因此仅传输其分布的稀疏 top-k 切片 (`teacher_top_k`)，而不是完整的词汇表 — 请参阅 [experimental.async_distillation.AsyncDistillationConfig](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationConfig) 的 `beta` 和 `teacher_top_k` 文档，了解有线协议在每个 `beta` 机制下保证教师对数概率的确切候选者。在每个 `weight_sync_steps` 训练步骤之后，更新的学生权重都会通过 NCCL 传输到其 vLLM 服务器。与[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)一样，生成在训练之前运行，因此样本可能反映了稍微陈旧的策略； `max_staleness` 控制样本在被丢弃之前可以落后多少次权重更新。

## 快速开始

```python
# train_async_distillation.py
from datasets import load_dataset
from trl.experimental.async_distillation import AsyncDistillationTrainer

if __name__ == "__main__":  # the rollout worker is a spawned process that re-imports this script
    dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

    trainer = AsyncDistillationTrainer(
        model="Qwen/Qwen2.5-0.5B-Instruct",
        train_dataset=dataset,
    )
    trainer.train()
```

教师服务器、学生的 vLLM 服务器和培训师必须在 **单独的 GPU** 上运行。两者都是普通的 `vllm serve` 实例，但它们需要不同的标志：教师仅获得评分（`--logprobs-mode processed_logprobs`，因此 `teacher_temperature` 达到其返回的对数概率；如果超过 vLLM 的默认上限 20，则添加 `--max-logprobs teacher_top_k`），而学生仅由 NCCL 权重传输生成并需要启用，以便培训师可以将更新的权重推送到其中。评分会发送学生的整个序列，并要求老师再提供一个标记，因此老师的 `--max-model-len` （或其默认值）必须大于学生的：

```bash
# Terminal 1: teacher server on GPU 0 (static, never updated)
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --port 8001 \
    --logprobs-mode processed_logprobs
```

```bash
# Terminal 2: student's vLLM server on GPU 1 (dev mode + NCCL weight transfer are required)
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 vllm serve Qwen/Qwen2.5-0.5B-Instruct --gpu-memory-utilization 0.9 \
    --port 8000 \
    --weight-transfer-config '{"backend":"nccl"}'
```

```bash
# Terminal 3: training on GPU 2
CUDA_VISIBLE_DEVICES=2 python train_async_distillation.py
```

## 洛拉

通过 `peft_config` 在学生上训练 LoRA 适配器而不是完整模型：

```python
from peft import LoraConfig

trainer = AsyncDistillationTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=dataset,
    peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear"),
)
```每次体重同步都必须将更新后的学生发送到其服务器。默认情况下，训练器将适配器合并到基本模型中，并发送完整的合并权重，对于每次同步的 7B 模型来说，该权重约为 15 GB。使用 `--enable-lora` 启动学生的 vLLM 服务器，它仅发送适配器，在 `r=32` 处大约 160 MB：

```bash
CUDA_VISIBLE_DEVICES=1 VLLM_SERVER_DEV_MODE=1 VLLM_ALLOW_RUNTIME_LORA_UPDATING=1 vllm serve Qwen/Qwen2.5-0.5B-Instruct --gpu-memory-utilization 0.9 \
    --port 8000 \
    --weight-transfer-config '{"backend":"nccl"}' \
    --enable-lora \
    --max-lora-rank 32 \
    --max-loras 6
```

`VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` 公开训练器将每个新适配器发布到的端点。如果您提供张量并行服务，请添加 `VLLM_WORKER_MULTIPROC_METHOD=spawn`，并保留 `--weight-transfer-config` 无论哪种方式：训练器仅在启动时选择同步模式，此时服务器已经启动，合并同步是后备。教师服务器不受影响：它永远不会更新。

`--max-lora-rank` 必须是 `1, 8, 16, 32, 64, 128, 256, 320, 512` 之一。它设置服务器可以服务的最高等级，而不是它将服务的等级，因此`r=4`适配器在`8`下可以正常工作。 `--max-loras` 必须至少为 `max_staleness + 2`：训练器会注册 `max_staleness + 1` 适配器版本，以便在旧策略下启动的部署可以在其下完成，而不是在生成中期切换策略，并且每次同步都会在卸载最旧的版本之前加载下一个版本。训练器在启动时检查这两个值，并告诉您使用什么来重新启动服务器。vLLM 从磁盘而不是通过网络加载适配器，因此训练器将每个版本写入 `<output_dir>/.vllm_lora/` 并为服务器提供路径。如果服务器在不同的计算机上运行，​​则该目录必须位于双方都可以看到的文件系统上。

> [!警告]
> `<output_dir>/.vllm_lora/` 是一个服务缓存，而不是保存经过训练的适配器的地方。它只保存最新版本，并且每个版本在脱离过时窗口后不久就会被删除。检查点是保存你训练的适配器的东西，所以不要关闭它们：使用 `save_strategy="no"` 一个多小时的运行完成后不会留下任何东西。 `output_dir` 还必须能够被服务器读取，并且必须比作业的寿命更长，因此节点本地暂存将不起作用，即使它会保持与慢速共享文件系统的同步。

> [!提示]
> 适配器同步并不总是更快。当 vLLM 为 LoRA 适配器提供服务时，vLLM 生成每个令牌的速度大约比为合并权重提供服务时慢 1.33-1.39 倍，并且生成通常是挂钟时间的主导因素。您得到的回报是每次同步时的暂停时间短得多，并且同步带宽减少约 1%。如果生成吞吐量是您的瓶颈，合并同步通常仍然是更好的选择。

## 记录的指标推出在成为渐变之前会经历几个阶段。让我们首先看一下从提示到最终批处理的不同阶段：

```
Dataset row = PROMPT (message list + optional `teacher_id`)
 └─ ROLLOUT            (1 prompt -> 1 student completion -> 1 teacher scoring call)
     ├─ generate       (student's vLLM /v1/completions, sampled)
     └─ score          (the routed teacher's /v1/completions with `prompt_logprobs`, teacher-forced)
         └─ SAMPLE     (prompt + completion + the teacher's sparse per-position distribution)

════════════ Trainer process boundary: `rollout_buffer` (mp.Queue) ════════════

         └─ SAMPLE (Pulled 1 at a time; dropped if staleness > `max_staleness`)
             └─ ROW            (Planner assigns it to one of `dp` rows, Σ Lᵢ²-balanced)
                 └─ MICRO-BATCH (`dp` rows, one per rank)
                     └─ PACKED ROW (1 concat sequence, `position_ids` reset per sample)
                         └─ FORWARD (`compute_loss`, bs=1, inter-rank padding stripped)
             └─ OPTIMIZER STEP (from `grad_accum` micro-batches)
```

从上到下阅读：

- **推出**是一次生成一次并得分一次的提示。没有组：蒸馏没有跨代计算的优势基线，因此不会重复提示，并且一次推出恰好产生一个训练样本。
- **样本**是该完成情况加上教师在每个完成位置上排名最高的`teacher_top_k`候选人。这就是跨越流程边界的内容。
- 越过边界，训练器将样本计划为**行**（每个 DP 等级一个），将每一行打包成一个串联序列，并将 `grad_accum` 微批次累积到单个优化器步骤中。

因此，我们根据指标所涉及的阶段（或_实体_）来划分指标：|命名空间 |重要的实体|
| -------------- | --------------------------------------------------------------------------------------- |
| `rollout/` |一次生成并评分的往返：花了多长时间，走了多远 |
| `completions/` |学生 (vLLM) 针对一个提示生成了什么 |
| `sample/` |代表_一个_训练样本，当它到达队列时 |
| `batch/` |一个微批次或一个优化器步骤（由一个或多个样本构建）|
| `perf/` |测量的秒数和 FLOPs |

损失本身测量的所有内容均不带前缀（`jsd`，`entropy`，`teacher_entropy`），并在 MOPD 下进行`teacher/<teacher_id>/*`细分 - 请参阅下面的[the divergence](#the-divergence)。

我们还定义一些术语以使令牌指标明确：- **生成**令牌是学生生成的（`completions/*`）。
- **转发**令牌是 _forward_ pass 处理的每个令牌：提示和生成的令牌。
- **训练过的**令牌是损失被接管的子集，其中`completion_mask == 1`。训练≠生成：教师没有为候选人评分的完成位置被掩盖在分歧之外，但仍被转发。

每个**日志窗口**记录一次指标：自上一个日志以来记录的所有内容，涵盖最后的`logging_steps`优化器步骤。窗户上方：

- 每次推出、样本或调用测量的平均值，如`rollout/duration_s`和`rollout/score_s`，是窗口中所有推出、样本或调用的平均值。像`rollout/generated_tokens_per_s`这样的比率是总代币除以总秒数。
- 否则，对最后部分包含单词 `count` 的名称进行求和： `sample/dropped_stale_count` 是自最后一个日志（而不是自训练开始以来）删除的样本数。
- 最后一部分包含单词 `max` 或 `min` 的名称，如 `sample/staleness_max` 或 `completions/max_length`，保留最大值或最小值。
- 任何其他指标都是窗口中记录的值的平均值。

单位：- `_s`：秒。
- `tokens_per_s`：每秒令牌数。
- `_frac`：0 到 1 之间的分数。
- `_per_step`：一个优化器步骤中的金额，对窗口中的步骤进行平均。

[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) 还记录的指标保留其 GRPO 名称（`completions/mean_length`、`completions/clipped_ratio`）。

### 批次号是如何组成的

**行**是一个微批次中**一个** DP 排名向前的内容：多个样本连接成一个序列，`position_ids` 在每个样本边界处重新启动。规划器决定哪些样本落在哪一行（平衡 Σ Lᵢ²，因此不会出现排名混乱），然后由数据整理器进行连接。

在我们所有的指标中**一个“步骤”始终意味着一个完整的优化器步骤**，而不是微批次。 `gradient_accumulation_steps` 微批次执行一个步骤，每个名为 `_per_step` 的指标对应于每个优化器步骤，匹配 `global_step`、`logging_steps` 以及其余的 `Trainer` 词汇表。如果指标是每个微批次，则表示为 (`batch/microbatches_per_step`)，或者是每行数量 (`batch/row_*`、`batch/samples_per_row`)。

因此，一步拥有固定数量的**行槽**：

```
row-slots per step = gradient_accumulation_steps x world_size
```

这使得批量指标组成一个梯子，您可以相互检查：

```
sample                                     sample/forwarded_tokens_mean
  └─ packed into a ROW                     batch/samples_per_row, batch/row_tokens_mean
      └─ one row per DP rank               = one micro-batch
          └─ gradient_accumulation_steps micro-batches = one STEP
                                           batch/samples_per_step, batch/forwarded_tokens_per_step
```所以`batch/samples_per_step ≈ row-slots x batch/samples_per_row`，对于代币也是如此。双方仅就步骤内微批次之间的变化达成一致——每步指标是总和，每行指标是平均值——因此预计只有百分之几，而不是完全匹配。

当样本很长时，`batch/row_fill_frac` 是值得关注的：10k 代币样本无法很好地平铺 32k 预算（三个适合，四个永远做不到，因此打包机通常会得到两个，并且行运行约 77% 满），而 10k 代币样本则几乎完美地平铺。这是量化，而不是错误，`token_budget`是杠杆——记住每个序列的注意力是 O(L²)，因此更完整的长序列行不会线性消耗更多内存。

### 推出队列

工作人员将评分的样本推入队列，训练人员从队列中取出。四个指标描述了一个队列，它们回答了不同的问题：|公制|问题|
| --------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `rollout/queue_size` |现在有多少样品正在等待|
| `sample/time_in_queue_s` | **单个样本**在接受训练之前在那里停留了多长时间 - 其离策略的后半部分 |
| `perf/rollout_wait_s` |由于队列**空**，训练被阻塞了多长时间 |
| `rollout/backpressure_s` |一代人（工人）等了多久，因为比训练提前`max_staleness`步|

最后两个指标（`perf/rollout_wait_s`和`rollout/backpressure_s`）是镜像。将它们与队列大小一起读取可以告诉您哪一侧是瓶颈：- 队列接近空，`perf/rollout_wait_s` 高 → **世代限制**。训练师正在挨饿；看看 `rollout/generated_tokens_per_s`、`rollout/concurrency` 和 `rollout/score_s`。
- 队列持有大约 `max_staleness` 步的代币，`rollout/backpressure_s` 高 → **受训练者限制**。生成受到阻碍，`sample/staleness_mean`位于其边界附近。
- 都很高 → `max_staleness` 限制本身太紧：飞行中的部署在样本到达队列之前就填满了它，因此培训师在生成被阻止时等待。加注`max_staleness`。
- 两者都接近于零→平衡！

### 完成情况

**完成**是学生的 vLLM 服务器针对一个提示生成的内容。|公制|意义|
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `completions/mean_length` |每次推出生成的代币 |
| `completions/min_length`、`completions/max_length` |窗口中最短和最长的完成 |
| `completions/clipped_ratio` |未在 EOS 上结束的完成部分，即被 `max_completion_length` | 切断
| `completions/mean_terminated_length`、`completions/min_terminated_length`、`completions/max_terminated_length` |与 EOS 上结束的完成相比，长度相同 |

### 推出

**推出**是一种自始至终的提示：由学生生成，然后通过教师强制执行。因为教师调用位于每次部署的关键路径上（与 GRPO 不同，GRPO 的评分是对已完成的组进行单独循环），所以速度慢的教师会直接显示为 `rollout/duration_s`。|公制|意义|
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `rollout/duration_s` |一次展示的墙时间，从发送到评分样本：生成**和**老师打电话|
| `rollout/score_s` |其中，老师拨打`/v1/completions`电话的时间 || `teacher/<id>/score_s` |仅 MOPD：相同，每位老师。一位缓慢的专家仅限制路由到它的卷展，而混合均值隐藏了这些卷展 |
| `rollout/generated_tokens_per_s` |上一个时间间隔（窗口）的生成吞吐量，因此出现停顿 |
| `rollout/concurrency` |飞行中的推出，即生成或评分 |
| `rollout/vllm_retry_count` |向学生的服务器或教师的服务器重试 vLLM 请求。否则，降级的服务器看起来就像无法解释的缓慢。它位于此处而不是`completions/`，因为它计算对服务器的请求，而不是生成的文本 || `rollout/backpressure_s` |这一代人等了多久，因为它领先了`max_staleness`一步。参见[the rollout queue](#the-rollout-queue) |
| `rollout/queue_size` |对在推出队列中等待的样本进行评分，测量培训师将它们拉到的位置。参见[the rollout queue](#the-rollout-queue)|

### 从队列中到达的样本

每个样本都是一个`RolloutSample`：提示、学生的完成情况以及老师的稀疏评分。工人将他们推入`rollout_buffer`；下面的所有内容都是在训练器端测量的，因为它会拉动它们进行训练。|公制|意义|
| ---------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `sample/forwarded_tokens_mean`、`sample/forwarded_tokens_max` |一个**样本**中的令牌：提示+生成。打包是行级问题，请参阅`batch/row_*` |
| `sample/trained_tokens_mean` |其中，有多少损失被接管|
| `sample/time_in_queue_s` |该样本在接受训练之前在队列中停留了多长时间。与 `perf/rollout_wait_s` 不同 — 请参阅 [the rollout queue](#the-rollout-queue) |
| `sample/staleness_mean`、`sample/staleness_max` |数据背后有多少个政策版本。 `jsd` 显示了离策略对损失的影响；这说明了原因|| `sample/dropped_stale_count` |样本因超过`max_staleness`而被丢弃 |

### 批次

一个微批次是 `world_size` 行（记住将扁平化为 1 个序列），因此每个 DP 等级一个，因此等级 _i_ 向前行 _i_。 `gradient_accumulation_steps` 其中一个优化步骤。然后，一个步骤总共覆盖 `gradient_accumulation_steps × world_size` 行。下面的每个`_per_step`指标都是整个步骤和每个等级的总和； `batch/row_*` 是在行上的_means_。|公制|意义|
| ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `batch/forwarded_tokens_per_step`、`batch/trained_tokens_per_step` |一个优化器步骤中的令牌，分别转发和训练 |
| `batch/samples_per_step` |每个优化器步骤的训练样本 |
| `batch/microbatches_per_step` |算了，没有读出配置|
| `batch/masked_token_frac` |具有 `completion_mask == 0` 的转发代币 — 不获得梯度的转发份额 || `batch/samples_per_row`、`batch/row_tokens_mean`、`batch/row_tokens_max` |规划者将每个等级的行排列得有多密集？
| `batch/row_fill_frac` |针对 `token_budget` 的行标记。低意味着预算没有被使用 |
| `batch/row_imbalance` | `max Σ Lᵢ² / mean Σ Lᵢ²` 跨行。注意力是 O(L²)，因此这可以预测哪个等级会阻止梯度全归约。 1.0完美|
| `batch/pad_frac` |行间填充。仅花费广播字节；它在前进之前被剥离|
| `batch/dropped_oversize_count` |样本因超过`token_budget`而被丢弃 |

### 分歧

目标本身测量的内容，对窗口的训练标记进行平均。这些是需要关注学习的数字，而不是吞吐量的数字。|公制|意义|
| ------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `jsd` |在配置的 `beta` 下，广义 JSD 损耗最小化。下降意味着学生的分布正在向老师的分布收敛 |
| `entropy` |学生自己的预测熵。 `jsd` 的崩溃是学生缩小范围而不是学习 |
| `teacher_entropy` |教师对其报告的候选人的熵。低于真实值，因为只有 `teacher_top_k` 候选者越过电线 |
| `teacher/<id>/jsd` |仅限 MOPD：`jsd` 仅限于教师评分的标记。不同领域的教师可能会以非常不同的速度出现分歧，混合的`jsd`将其合并|| `teacher/<id>/entropy` |仅 MOPD：`teacher_entropy` 的相同细分 |
| `teacher/<id>/token_frac` |仅 MOPD：教师拿走的得分代币份额。否则路由偏斜是不可见的：缺乏行的教师仍然报告健康的`teacher/<id>/jsd` |
| `aux_loss` | MoE 路由器每微批次的负载平衡损失，按等级平均，当模型返回路由器 logits 并且 `router_aux_loss_coef` 不为 0 时记录。与上面的行不同，它不是每个令牌的平均值 |

没有每个老师的`entropy`：学生的熵是其自身策略的属性，而不是哪个老师对样本进行评分，因此混合指标已经涵盖了它。

### 性能

吞吐量衡量训练器每秒处理的令牌数量。 **模型 FLOP 利用率 (MFU)** 估计用于模型前向和后向传递的训练设备理论计算能力的百分比。用于此估计的容量取决于硬件和训练精度。

吞吐量和 MFU 按两个时间基准报告：- **`fwd_bwd_`** 测量向前和向后传递期间的性能。
- **`wall_clock_`** 衡量整个优化器步骤的性能，包括优化器更新、权重同步以及等待推出所花费的时间。

这种差异有助于区分计算性能与等待和协调的成本。这两个 MFU 指标仅描述**训练设备**：它们不包括外部部署或教师服务器的计算或硬件容量。挂钟 MFU 反映了培训师等待这些服务所花费的时间，而不是服务本身的利用率。

仅当本地训练设备在选定精度下的峰值计算能力已知，并且 FLOPs 估计支持模型架构（例如 Llama、Mistral、Gemma 3、GPT-OSS、Qwen3 或 DeepSeek-V3）时，才会报告 MFU。否则，MFU被省略；训练仍在继续，吞吐量和计时指标仍然可用。|公制|意义|
| ------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `perf/step_s` |优化器步骤之间的间隔时间：包括计算、优化器、权重同步和队列等待
| `perf/fwd_bwd_s` |向前 + 向后，对步骤的微批次求和。这是下面每个 `fwd_bwd_` 指标的分母 |
| `perf/fwd_s` |它的前部。 `fwd_s / fwd_bwd_s` 接近 1/3 是通常的分割；较高意味着后向成本较低，或者前向需要重新计算 || `perf/optimizer_s` | `optimizer.step()` |
| `perf/rollout_wait_s` |由于队列空了，培训师被阻塞了多长时间。参见[the rollout queue](#the-rollout-queue)|
| `perf/weight_sync_s` |完全同步，加上 `_pause_s`（等待 vLLM）、`_barrier_s`（排名倾斜）和 `_transfer_s`（字节）|
| `perf/fwd_bwd_forwarded_tokens_per_s`、`perf/wall_clock_forwarded_tokens_per_s` |每秒转发的令牌数 |
| `perf/wall_clock_trained_tokens_per_s` |同样，仅计算损失看到的代币 |
| `perf/fwd_bwd_mfu`、`perf/wall_clock_mfu` |每种基础上的 FLOP 利用率模型 |

## 设计理念该训练器有意保持最小化，并不意味着发展成为通用解决方案。如果您需要不受支持的功能，我们建议克隆存储库并直接根据您的需求调整培训器。只有当社区需求很大时才会考虑新功能。

## AsyncDistillationConfig[[trl.experimental.async_distillation.AsyncDistillationConfig]]

#### trl.experimental.async_distillation.AsyncDistillationConfig[[trl.experimental.async_distillation.AsyncDistillationConfig]]

```python
trl.experimental.async_distillation.AsyncDistillationConfig(output_dir: str | None = None, per_device_train_batch_size: int = 8, num_train_epochs: float = 3.0, max_steps: int = -1, learning_rate: float = 1e-06, lr_scheduler_type: transformers.trainer_utils.SchedulerType | str = 'linear', lr_scheduler_kwargs: dict | str | None = None, warmup_steps: float = 0, optim: transformers.training_args.OptimizerNames | str = 'adamw_torch_fused', optim_args: str | None = None, weight_decay: float = 0.0, adam_beta1: float = 0.9, adam_beta2: float = 0.999, adam_epsilon: float = 1e-08, optim_target_modules: None | str | list[str] = None, gradient_accumulation_steps: int = 1, average_tokens_across_devices: bool = True, max_grad_norm: float = 1.0, label_smoothing_factor: float = 0.0, bf16: bool | None = None, fp16: bool = False, bf16_full_eval: bool = False, fp16_full_eval: bool = False, tf32: bool | None = None, activation_checkpointing: bool | None = None, activation_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, gradient_checkpointing: bool | None = None, gradient_checkpointing_kwargs: dict[str, typing.Any] | str | None = None, torch_compile: bool = False, torch_compile_backend: str | None = None, torch_compile_mode: str | None = None, use_liger_kernel: bool = False, liger_kernel_config: dict[str, bool] | None = None, use_cache: bool = False, neftune_noise_alpha: float | None = None, torch_empty_cache_steps: int | None = None, auto_find_batch_size: bool = False, logging_strategy: transformers.trainer_utils.IntervalStrategy | str = 'steps', logging_steps: float = 1, logging_first_step: bool = False, log_on_each_node: bool = True, logging_nan_inf_filter: bool = True, include_num_input_tokens_seen: str | bool = 'no', log_level: str = 'passive', log_level_replica: str = 'warning', disable_tqdm: bool | None = None, report_to: None | str | list[str] = 'none', run_name: str | None = None, project: str = 'huggingface', trackio_space_id: str | None = None, trackio_bucket_id: str | None = None, trackio_static_space_id: typing.Union[str, NoneType, typing.Literal[False]] = None, eval_strategy: transformers.trainer_utils.IntervalStrategy | str = 'no', eval_steps: float | None = None, eval_delay: float = 0, per_device_eval_batch_size: int = 8, prediction_loss_only: bool = False, eval_on_start: bool = False, eval_do_concat_batches: bool = True, eval_use_gather_object: bool = False, eval_accumulation_steps: int | None = None, include_for_metrics: list[str] = <factory>, batch_eval_metrics: bool = False, save_only_model: bool = False, save_strategy: transformers.trainer_utils.SaveStrategy | str = 'steps', save_steps: float = 500, save_on_each_node: bool = False, save_total_limit: int | None = None, enable_jit_checkpoint: bool = False, push_to_hub: bool = False, hub_token: str | None = None, hub_private_repo: bool | None = None, hub_model_id: str | None = None, hub_strategy: transformers.trainer_utils.HubStrategy | str = 'every_save', hub_always_push: bool = False, hub_revision: str | None = None, load_best_model_at_end: bool = False, metric_for_best_model: str | None = None, greater_is_better: bool | None = None, ignore_data_skip: bool = True, restore_callback_states_from_checkpoint: bool = False, full_determinism: bool = False, seed: int = 42, data_seed: int | None = None, use_cpu: bool = False, accelerator_config: dict | str | None = None, parallelism_config: accelerate.parallelism_config.ParallelismConfig | None = None, dataloader_drop_last: bool = False, dataloader_num_workers: int = 0, dataloader_pin_memory: bool = True, dataloader_persistent_workers: bool = False, dataloader_prefetch_factor: int | None = None, dataloader_multiprocessing_context: str | None = None, dataloader_in_order: bool = True, remove_unused_columns: bool = True, label_names: list[str] | None = None, train_sampling_strategy: str = 'random', length_column_name: str = 'length', ddp_find_unused_parameters: bool | None = None, ddp_bucket_cap_mb: int | None = None, ddp_broadcast_buffers: bool | None = None, ddp_static_graph: bool | None = None, ddp_backend: str | None = None, ddp_timeout: int = 1800, fsdp: str | None = None, fsdp_config: dict[str, typing.Any] | str | None = None, deepspeed: dict | str | None = None, debug: str | list[transformers.debug_utils.DebugOption] = '', skip_memory_metrics: bool = True, do_train: bool = False, do_eval: bool = False, do_predict: bool = False, resume_from_checkpoint: str | None = None, local_rank: int = -1, model_init_kwargs: dict[str, typing.Any] | str | None = None, dtype: str = 'float32', trust_remote_code: bool = False, router_aux_loss_coef: float | None = None, max_completion_length: int = 2048, temperature: float = 1.0, top_p: float = 1.0, top_k: int = 0, min_p: float | None = None, repetition_penalty: float = 1.0, chat_template_kwargs: dict | str | None = None, vllm_server_base_url: str = 'http://localhost:8000', vllm_server_timeout: float = 1800.0, teacher_server_urls: dict[str, str] | str | None = None, beta: float = 0.0, teacher_temperature: float = 1.0, teacher_top_k: int = 8, add_tail_bucket: bool = True, token_budget: int | None = None, max_concurrent_rollouts: int = 512, max_staleness: int = 4, weight_sync_steps: int = 1, rollout_worker_timeout: float = 300.0, log_completions: bool = False, log_completions_steps: int = 100, num_completions_to_print: int | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/async_distillation/async_distillation_config.py#L22)

**控制模型的参数：**

model_init_kwargs（`dict[str, Any]`或`str`，*可选*）：[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)的关键字参数，在从路径实例化学生模型时使用。加载处理类时也会使用`revision`值。dtype (`str`，*可选*，默认为`"float32"`)：加载学生模型的数据类型，`"auto"`、`"bfloat16"`、`"float16"`或`"float32"`之一。它默认为`"float32"`，因为异步训练器测量的训练推理不匹配（[Defeating the Training-Inference Mismatch via FP16](https://huggingface.co/papers/2510.26788)）对训练器自身的精度很敏感。缩小端到端差距还需要以相同的数据类型 (`vllm serve --dtype`) 为学生的 vLLM 服务器提供服务。 `model_init_kwargs` 中的`dtype` 优先。教师服务器不受影响：它们永远不会更新。  这仅设置加载权重的数据类型。在具有混合精度的 FSDP 下（`bf16=True` 是默认值），在分片之前将每个可训练参数加速向上转换为 fp32，因此主权重和优化器状态是 fp32，无论 `dtype` 说什么，而前向和后向运行在 bf16 或 fp16 中。然后检查点以混合精度数据类型写入，而不是以 fp32 写入。如果没有 FSDP，则不会有任何升级：`dtype="bfloat16"` 和 `bf16=True` 保持 bf16 权重和优化器状态，​​这是纯粹的 bf16 训练。

trust_remote_code（`bool`，*可选*，默认为`False`）：是否允许加载从 Hub 发送自定义 Python 代码的模型和标记器。转发至[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM.from_pretrained)和[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)。router_aux_loss_coef (`float`, *可选*) ：混合专家（MoE）模型的负载平衡辅助损失系数，添加到具有此权重的训练损失中。如果未设置，则使用模型配置声明的值。设置为`0.0`以禁用它。与非 MoE 型号一起使用时失败。

**控制生成的参数：**

max_completion_length (`int`，*可选*，默认为`2048`)：每次完成生成的最大令牌数。

温度（`float`，*可选*，默认为`1.0`）：对学生的政策完成情况进行采样的温度。

top_p（`float`，*可选*，默认为`1.0`）：用于策略生成的Top-p（核心）采样参数。

top_k (`int`，*可选*，默认为`0`)：用于策略生成的 Top-k 采样参数。 `0` 禁用 top-k 过滤。

min_p (`float`, *可选*) ：最小标记概率，将按最可能标记的概率进行缩放。它必须是 `0.0` 和 `1.0` 之间的值。典型值在`0.01-0.2`范围内。repetition_penalty (`float`，*可选*，默认为 `1.0`) ：根据新标记是否出现在提示和到目前为止生成的文本中来惩罚新标记的浮点数。值 > `1.0` 鼓励模型使用新代币，而值 < ⟦T255⟧ encourage the model to repeat tokens.

chat_template_kwargs (⟦T256⟧, *optional*) : Additional keyword arguments to pass to the ⟦T257⟧ function when generating completions.

**Parameters that control the vLLM servers:**

vllm_server_base_url (⟦T258⟧, *optional*, defaults to ⟦T259⟧): Base URL of the student's vLLM server, used both for generation and for streaming weight updates.

vllm_server_timeout (⟦T260⟧, *optional*, defaults to ⟦T261⟧) : Timeout in seconds for calls to the vLLM servers: waiting for the student's server to be ready at startup, each generation or scoring request, and each weight-sync call. Waiting for the server and weight-sync calls raise when it runs out; a generation or scoring request that times out is retried.

teacher_server_urls (⟦T262⟧, *optional*, defaults to ⟦T263⟧): Teacher vLLM server(s), each started with ⟦T264⟧. Every teacher is static: this trainer never streams weight updates to any of them, so a teacher needs neither ⟦T265⟧ nor a weight-transfer backend, only that flag, which makes its scoring exact (see ⟦T266⟧ and ⟦T267⟧). Every teacher must share the student's tokenizer: completions are sent as raw token ids, and the ids a teacher reports back are used directly to index the student's own vocabulary in ⟦T268⟧. A teacher with a different vocabulary trains against the wrong tokens, silently if its vocabulary is no larger than the student's. Scoring is a teacher-forced request against the student's own completion tokens (⟦T269⟧, ⟦T270⟧, ⟦T271⟧), the same request ⟦T272⟧ issues for the synchronous server-teacher trainers. Because of that throwaway token, a teacher needs a ⟦T273⟧ larger than the student's, or the longest completions cannot be scored. A single entry scores every sample (plain single-teacher on-policy distillation, the default). Multiple entries enable MOPD (multi-teacher on-policy distillation, see ⟦T394⟧): each training row's ⟦T274⟧ column selects which entry scores it, e.g. ⟦T275⟧ with a ⟦T276⟧ of ⟦T277⟧ or ⟦T278⟧ per row.

**Parameters that control the distillation loss:**

beta (⟦T279⟧, *optional*, defaults to ⟦T280⟧) : Interpolation coefficient for the generalized Jensen-Shannon Divergence. ⟦T281⟧ is forward KL (mean-seeking), ⟦T282⟧ is reverse KL (mode-seeking), and values in between interpolate, following the same generalized-JSD formulation ⟦T395⟧ computes internally. The support the divergence is computed over differs by regime, mirroring ⟦T283⟧: at ⟦T284⟧, the full ⟦T285⟧-wide teacher-reported support (plus tail bucket) is used, since forward KL's weighting is exactly what that support provides. At ⟦T286⟧, the support is narrowed to just two candidates — the teacher's own top-1 token and the completion's actual/realized token — since those are the only two token identities the wire protocol guarantees a teacher logprob for without transmitting a wider (or full) vocabulary; anything wider would only be a probabilistic approximation of covering the student's own likely tokens, not a guarantee.

teacher_temperature (⟦T287⟧, *optional*, defaults to ⟦T288⟧) : Softmax temperature of the divergence, applied to *both* sides: sent to the teacher so vLLM computes its logprobs at this temperature server-side (exact, not a client-side rescaling), and applied to the student's own logits in ⟦T289⟧, mirroring ⟦T290⟧'s single ⟦T291⟧. Unrelated to ⟦T292⟧, which only controls how the student samples its completions. The teacher's server must run with ⟦T293⟧ for this to reach its returned logprobs at all; without it the teacher silently reports raw logprobs and this setting only affects the student's side.

teacher_top_k (⟦T294⟧, *optional*, defaults to ⟦T295⟧) : Number of per-position candidate tokens requested from the teacher via ⟦T296⟧. Only these candidates (plus the realized token, which vLLM always reports even when it falls outside the top-k, plus a tail bucket capturing the remaining probability mass, see ⟦T297⟧) are used to approximate the teacher's distribution, the full vocabulary is never transmitted over HTTP. The student side of the divergence is exact (computed locally, not approximated), since the student is the model being trained and its full logits are already available in ⟦T298⟧. ⟦T299⟧ is a light default for smoke testing; production on-policy-distillation setups in adjacent RL frameworks use a sparse teacher support in roughly the same range (miles defaults to ⟦T300⟧, EasyOPD to ⟦T301⟧), so raising this towards ⟦T302⟧–⟦T303⟧ is reasonable once training for real. Anything above ⟦T304⟧ requires the teacher's server to have been started with ⟦T305⟧. Avoid ⟦T306⟧: on vLLM 0.34 and later, it makes the extensible KV cache reserve memory for full-vocabulary prompt logprobs.

add_tail_bucket (⟦T307⟧, *optional*, defaults to ⟦T308⟧) : Whether to append a tail bucket representing the remaining probability mass outside ⟦T309⟧, to avoid a trivially small divergence when ⟦T310⟧ is small.

token_budget (⟦T311⟧, *optional*) : Maximum number of real tokens packed into a single row (one DP rank's forward). A ⟦T312⟧ forms Σ Lᵢ²-balanced micro-batches whose rows each stay within this budget, bounding peak memory independently of the sample count (the number of samples per row becomes dynamic). If ⟦T313⟧ (default), it is set to the student vLLM server's ⟦T314⟧ (queried at train start) — the cap on prompt + completion length — so no rollout sample can ever exceed the budget. A sample longer than ⟦T315⟧ fits in no row and is dropped with a warning, counted as ⟦T316⟧.

**Parameters that control the async rollout pipeline:**

max_concurrent_rollouts (⟦T317⟧, *optional*, defaults to ⟦T318⟧) : Maximum number of rollouts in flight against the student's and teachers' vLLM servers at once, generating or being scored.

max_staleness (⟦T319⟧, *optional*, defaults to ⟦T320⟧) : Maximum number of weight update steps a rollout sample can lag behind the current model version before being dropped. Generation is held to it: a rollout starts only while the tokens queued and in flight fit in what the trainer consumes in ⟦T321⟧ steps.

weight_sync_steps (⟦T322⟧, *optional*, defaults to ⟦T323⟧) : Number of training steps between weight synchronizations to the student's vLLM server.

rollout_worker_timeout (⟦T324⟧, *optional*, defaults to ⟦T325⟧) : Seconds since the rollout worker's last heartbeat after which the trainer treats it as hung and aborts.

**Parameters that control the logging:**

log_completions (⟦T326⟧, *optional*, defaults to ⟦T327⟧) : Whether to log a sample of (prompt, completion) pairs every ⟦T328⟧ samples scored.

log_completions_steps (⟦T329⟧, *optional*, defaults to ⟦T330⟧) : Number of scored samples between logging completions. Only used if ⟦T331⟧ is ⟦T332⟧. Counted in samples the rollout worker has scored, not optimizer steps: the worker runs in a separate process from the trainer and has no visibility into ⟦T333⟧.

num_completions_to_print (⟦T334⟧, *optional*) : Number of completions to print with ⟦T335⟧. If ⟦T336⟧, all completions are logged.

Configuration class for the ⟦T396⟧.

This class includes only the parameters that are specific to asynchronous on-policy distillation. For a full list
of training arguments, please refer to the ⟦T397⟧ documentation. Note that default
values in this class may differ from those in ⟦T398⟧. Its structure mirrors
⟦T399⟧ (async pipeline, vLLM server, logging fields are the same), with GRPO's clipping/group fields
replaced by the teacher-distillation loss fields below.

> [!NOTE]
> 这些参数的默认值与[TrainingArguments](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/trainer#transformers.TrainingArguments)不同：
> - `logging_steps`：默认为`1`，而不是`500`。
> - `gradient_checkpointing`：默认为`True`，而不是`False`。
> - `bf16`：如果未设置`fp16`，则默认为`True`，而不是`False`。
> - `learning_rate`：默认为`1e-6`，而不是`5e-5`。
> - `ignore_data_skip`：默认为`True`，而不是`False`；基本训练器的跳过和重播循环不适用于异步推出队列。

## AsyncDistillationTrainer[[trl.experimental.async_distillation.AsyncDistillationTrainer]]

#### trl.experimental.async_distillation.AsyncDistillationTrainer[[trl.experimental.async_distillation.AsyncDistillationTrainer]]

```python
trl.experimental.async_distillation.AsyncDistillationTrainer(model: str | PreTrainedModel, args: trl.experimental.async_distillation.async_distillation_config.AsyncDistillationConfig | None = None, train_dataset: datasets.arrow_dataset.Dataset | datasets.iterable_dataset.IterableDataset | None = None, processing_class: transformers.tokenization_utils_base.PreTrainedTokenizerBase | None = None, callbacks: list[transformers.trainer_callback.TrainerCallback] | None = None, optimizers: tuple[typing.Optional[torch.optim.Optimizer], typing.Optional[torch.optim.lr_scheduler.LambdaLR]] = (None, None), peft_config: PeftConfig | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/experimental/async_distillation/async_distillation_trainer.py#L1089)

**参数：**model (`str` or [PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)) ：要训练的学生模型。可以是： - 一个字符串，是在 Huggingface.co 上的模型存储库中托管的预训练模型的 *模型 ID*，或者是包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 *目录* 的路径。该模型加载了其配置中声明的架构：[AutoModelForImageTextToText](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForImageTextToText)用于视觉语言检查点，[AutoModelForCausalLM](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoModelForCausalLM)否则。 - 一个[PreTrainedModel](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/model#transformers.PreTrainedModel)对象。其注意力实现切换到训练器的 FlashAttention 后端进行无填充训练。  配置中的模型名称用于识别 vLLM 服务器上的学生模型。

args（[experimental.async_distillation.AsyncDistillationConfig](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationConfig)，*可选*）：此训练器的配置。如果`None`，则使用默认配置。

train_dataset（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)）：用于训练的数据集。必须包含 `"prompt"` 列（[conversational](dataset_formats#conversational) 格式）。任何附加列都将被忽略。

processing_class ([PreTrainedTokenizerBase](https://huggingface.co/docs/transformers/v5.27.0/en/internal/tokenization_utils#transformers.PreTrainedTokenizerBase), *可选*) ：用于处理数据的处理类。如果是`None`，则从带有[from_pretrained](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/auto#transformers.AutoTokenizer.from_pretrained)的模型名称加载。如果没有填充令牌，则使用`tokenizer.eos_token`。

回调（[TrainerCallback](https://huggingface.co/docs/transformers/v5.27.0/en/main_classes/callback#transformers.TrainerCallback)列表，*可选*）：用于自定义训练循环的回调列表，添加到默认回调中（请参阅[here](https://huggingface.co/docs/transformers/main_classes/callback)）。优化器（`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`，*可选*，默认为`(None, None)`）：包含要使用的优化器和调度器的元组。默认为 `AdamW` 并由 `args` 控制的线性计划。

peft_config ([PeftConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/config#peft.PeftConfig), *可选*) ：用于包装模型的 PEFT 配置。如果`None`，则模型未包装。当学生的 vLLM 服务器使用`--enable-lora`启动时，LoRA 适配器会作为适配器而不是合并权重同步到它；请参阅 AsyncDistillation 文档的 LoRA 部分。

与 [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) 对应的异步版本，其架构与 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 完全相同：后台推出
工作人员生成学生的符合政策的完成情况，并在训练时根据教师服务器对其进行评分
同时进行，将推出与梯度更新循环解耦。 GRPO 减少了政策梯度损失
读取组相对优势，该训练师的 `compute_loss` 读取稀疏的每个位置教师分布
并最大限度地减少针对它的广义 JSD（参见`AsyncDistillationConfig.beta`），始终符合政策：学生
生成它训练的每个完成。与同步 `DistillationTrainer` 不同，该训练器仅支持对通过 HTTP 提供服务的教师进行评分
（外部 vLLM 服务器）。本地（进程内、GPU）教师前向传递无法在 rollout Worker 的内部运行
禁用 CUDA 的生成子进程就像 GRPO 的奖励函数一样，并且需要返回到
主要训练过程；该路径尚未实施。

示例：

```python
>>> from trl.experimental.async_distillation import AsyncDistillationTrainer
>>> from datasets import load_dataset

>>> dataset = load_dataset("trl-lib/DeepMath-103K", split="train")

>>> trainer = AsyncDistillationTrainer(
...     model="Qwen/Qwen2.5-0.5B-Instruct",
...     train_dataset=dataset,
... )
>>> trainer.train()
```

### 参考模型的 BEMA
https://huggingface.co/docs/trl/v1.20.0/bema_for_reference_model.md