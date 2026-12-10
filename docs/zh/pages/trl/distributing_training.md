<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 分发训练

## 使用 TRL 进行多 GPU 训练

TRL 中的训练器通过 PyTorch 的分布式启动器[torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)启动。它为每个 GPU 启动一个进程：

```bash
torchrun --nproc_per_node 8 train.py <SCRIPT_ARGS>
```

`trl` CLI 在底层执行相同的操作，因此 `trl sft ...` 在机器的每个 GPU 上运行；通过`--nproc_per_node`以减少使用。

在底层，[🤗 Accelerate](https://github.com/huggingface/accelerate)为每个 GPU 创建一个模型。各工序：

- 处理自己的一批数据
- 计算该批次的损失和梯度
- 在所有 GPU 之间共享梯度更新

![multi gpu](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/multi_gpu.png)

有效批量大小计算如下：

$$
\text{批量大小} = \text{每个设备\_train\_batch\_size} \times \text{num\_devices} \times \text{梯度\_累积\_步数}
$$

为了在扩展到多个 GPU 时保持一致的批量大小，请确保相应地更新 `per_device_train_batch_size` 和 `gradient_accumulation_steps`。

例如，这些配置是等效的，并且应该产生相同的结果：

| GPU 数量 |每台设备的批量大小 |梯度累积步骤|评论 |
| --- | --- | --- | --- |
| 1 | 32 | 32 1 |内存使用率可能较高，但训练速度更快 |
| 1 | 4 | 8 |内存使用率较低，训练速度较慢 |
| 8 | 4 | 1 |多 GPU 实现两全其美 |> [!提示]
> 每个 GPU 拥有一个模型可能会导致内存使用量较高，这对于大型模型或低内存 GPU 来说可能不可行。在这种情况下，您可以利用[DeepSpeed](https://github.com/deepspeedai/DeepSpeed)，它提供模型分片、零冗余优化器、混合精度训练以及卸载到 CPU 或 NVMe 等优化。请查看我们的 [DeepSpeed Integration](deepspeed_integration) 指南了解更多详细信息。

> [!提示]
> 对很长序列的训练有其自己的指南：[Training Beyond 1M Tokens](long_context_training)。

## 多节点训练

当单台机器没有足够的 GPU 时，torchrun 可以跨多台机器（节点）扩展训练。每个节点都运行相同的命令，包括节点总数、自己的等级以及主节点上的集合端点。

### 选项 1：手动启动（非 HPC）

在每个节点上手动运行以下命令：

```bash
# Node 0 (main node, IP 10.0.0.1)
torchrun --nnodes 2 --nproc_per_node 8 --node_rank 0 --rdzv_backend c10d --rdzv_endpoint 10.0.0.1:29500 train.py

# Node 1
torchrun --nnodes 2 --nproc_per_node 8 --node_rank 1 --rdzv_backend c10d --rdzv_endpoint 10.0.0.1:29500 train.py
```

> [!注意]
> 将 `10.0.0.1` 替换为 0 级（主）节点的实际 IP 地址。

### 选项 2：SLURM 启动（HPC 集群）

对于使用 SLURM 作业调度程序的集群，创建作业脚本（例如 `slurm_job.sh`）：

```bash
#!/bin/bash
#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --job-name=trl_multi

MAIN_NODE=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
srun torchrun --nnodes 2 --nproc_per_node 8 --node_rank $SLURM_NODEID --rdzv_backend c10d --rdzv_endpoint $MAIN_NODE:29500 train.py
```

然后提交作业：

```bash
sbatch slurm_job.sh
```

`srun` 每个节点启动一个 `torchrun`，每个节点为每个 GPU 启动一个进程。**关键 SLURM 指令：**
- `--nodes=2`：请求2个计算节点
- `--gpus-per-node=8`：为每个节点分配 8 个 GPU（总共 16 个）
- `--job-name`：用于在作业队列中跟踪的标签

您可以通过在训练配置中设置 `deepspeed` 将多节点与 DeepSpeed 结合起来。请参阅[DeepSpeed integration guide](deepspeed_integration)。

### 进一步阅读

- [torchrun (Elastic Launch)](https://docs.pytorch.org/docs/stable/elastic/run.html)
- [SLURM Workload Manager Documentation](https://slurm.schedmd.com/) - 用于集群作业调度

### AWS Trainium 上的培训
https://huggingface.co/docs/trl/v1.20.0/aws_trainium.md