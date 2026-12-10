<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加快训练速度

本指南涵盖了加速 TRL 训练的各种方法。每种技术都包含最少的示例以及更全面的文档的链接。

## vLLM 用于在线方法中快速生成

GRPO 或 Online DPO 等 [Online methods](index#online-methods) 要求模型生成补全，这通常是一个缓慢的过程，并且会显着影响训练时间。
为了加快生成速度，您可以使用 [vLLM](https://github.com/vllm-project/vllm)，这是一个可以通过 PagedAttention 等实现快速生成的库。 TRL的在线培训师支持vLLM，大大提高培训速度。欲了解更多详情，请参阅[vLLM Integration](vllm_integration)。

要使用[vLLM](https://github.com/vllm-project/vllm)，请首先使用以下命令安装它：

```bash
pip install trl[vllm]
```

**选项：在线 DPO**

首先，通过运行以下命令启动 vLLM 服务器：

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs
```

然后，运行训练脚本并在训练参数中传递`use_vllm=True`。

```python
from trl.experimental.online_dpo import OnlineDPOConfig

training_args = OnlineDPOConfig(..., use_vllm=True, vllm_mode="server")
```

**选项：GRPO**

首先，通过运行以下命令启动 vLLM 服务器：

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs
```

然后，运行训练脚本并在训练参数中传递`use_vllm=True`。

```python
from trl import GRPOConfig

training_args = GRPOConfig(..., use_vllm=True, vllm_mode="server")
```

您可以通过传递附加参数来自定义服务器配置。欲了解更多信息，请参阅[vLLM integration](vllm_integration)。> [!警告]
> 使用 vLLM 时，请确保分配用于训练和生成的 GPU 是分开的，以避免资源冲突。例如，如果您计划使用 4 个 GPU 进行训练，另外 4 个 GPU 进行 vLLM 生成，则可以使用 `CUDA_VISIBLE_DEVICES` 指定 GPU 分配。  
>
> 为 vLLM 生成设置 GPU **0-3**：  
>
> ```sh
> CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
>     --weight-transfer-config '{"backend": "nccl"}' \
>     --logprobs-mode processed_logprobs
> ```  
>
> 用于训练的 GPU **4-7**：
>
> ```sh
> CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node 4 train.py
> ```

**选项：RLOO**

首先，通过运行以下命令启动 vLLM 服务器：

```bash
VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs
```

然后，运行训练脚本并在训练参数中传递`use_vllm=True`。

```python
from trl import RLOOConfig

training_args = RLOOConfig(..., use_vllm=True, vllm_mode="server")
```

您可以通过传递附加参数来自定义服务器配置。欲了解更多信息，请参阅[vLLM integration](vllm_integration)。

> [!警告]
> 使用 vLLM 时，请确保分配用于训练和生成的 GPU 是分开的，以避免资源冲突。例如，如果您计划使用 4 个 GPU 进行训练，另外 4 个 GPU 进行 vLLM 生成，则可以使用 `CUDA_VISIBLE_DEVICES` 指定 GPU 分配。  
>
> 为 vLLM 生成设置 GPU **0-3**：
>
> ```sh
> CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_SERVER_DEV_MODE=1 vllm serve <model_name> --gpu-memory-utilization 0.9 \
>     --weight-transfer-config '{"backend": "nccl"}' \
>     --logprobs-mode processed_logprobs
> ```  
>
> 用于训练的 GPU **4-7**：
>
> ```sh
> CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node 4 train.py
> ```

## 优化的注意力实现TRL 支持各种优化的注意力实现，可以显着加快训练速度，同时减少内存使用。您可以直接使用来自 [Kernels Hub](kernels_hub) 的预先优化的内核，也可以使用手动构建的注意力后端。

**选项：来自 Hub 的内核**

您可以使用 Hub 中预先优化的注意力内核，无需手动编译：

```python
from trl import SFTConfig

training_args = SFTConfig(..., model_init_kwargs={"attn_implementation": "kernels-community/flash-attn2"})
```

其他选项包括`kernels-community/vllm-flash-attn3`和`kernels-community/paged-attention`。

优化注意力适用于所有 TRL 培训师。欲了解更多详情，请参阅[Kernels Hub Integration](kernels_hub)。

**选项：手动构建**

> [!警告]
> 手动构建优化的注意力后端既复杂又耗时。除非绝对必要，否则从不建议这样做。考虑使用集线器中的内核，如上一节所述。

如果您手动安装了优化的注意力后端（例如 Flash Attention 2），则可以在训练参数中指定它：

```python
from trl import SFTConfig

training_args = SFTConfig(..., model_init_kwargs={"attn_implementation": "flash_attention_2"})
```

## 混合精度训练

使用 bf16 或 fp16 的混合精度训练可以加快训练速度并减少内存使用，同时对模型质量的影响最小。

```python
from trl import SFTConfig

training_args = SFTConfig(..., bf16=True)  # or fp16=True for older GPUs
```

对于 Ampere GPU（A100、RTX 30xx）或更新版本，请使用 `bf16=True`，对于较旧的 GPU，请使用 `fp16=True`。所有 TRL 训练器均支持混合精度训练。### 分发培训
https://huggingface.co/docs/trl/v1.20.0/distributing_training.md