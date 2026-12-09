<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 在 AMD GPU 上训练

TRL 训练器在 AMD Instinct GPU 上运行，无需更改代码。 PyTorch 的 ROCm 构建将它们公开为 `cuda` 设备，因此文档其余部分中的命令按原样工作。

## 安装

安装 PyTorch 的 ROCm 版本，然后在同一环境中安装 TRL：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
pip install trl
```

## 注意内核

本文档示例中使用的 FlashAttention 内核（`kernels-community/flash-attn2`、`flash-attn3` 和 `flash-attn4`）没有 ROCm 版本。在 AMD GPU 上，使用 [⟦T6⟧](https://huggingface.co/kernels-community/aiter-flash-attn)，由 [⟦T7⟧](https://github.com/huggingface/kernels) 库 (`pip install trl[kernels]`) 从集线器下载：

```python
from trl import SFTConfig

training_args = SFTConfig(model_init_kwargs={"attn_implementation": "kernels-community/aiter-flash-attn@v2"})
```

内核没有注意力 logit 软上限，并且 Transformers 会在没有警告的情况下跳过 `attn_logit_softcapping`，因此使用它的模型（例如 Gemma 2）可以在无上限注意力的情况下进行训练。

## vLLM 生成

具有 `use_vllm=True` 的 GRPO 和 RLOO 需要 vLLM 的 ROCm 构建，请参阅[vLLM installation guide](https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html)。

### 训练超过 100 万代币
https://huggingface.co/docs/trl/v1.20.0/long_context_training.md