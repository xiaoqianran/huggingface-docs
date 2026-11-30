<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 在拥抱脸部时使用 mlx-image

[⟦T13⟧](https://github.com/riccardomusmeci/mlx-image)是[Riccardo Musmeci](https://github.com/riccardomusmeci)在Apple[MLX](https://github.com/ml-explore/mlx)上开发的图像模型库。它试图复制伟大的[timm](https://github.com/huggingface/pytorch-image-models)，但适用于 MLX 型号。

## 在 Hub 上探索 mlx-image

您可以通过使用 `mlx-image` 库名称进行过滤来查找 `mlx-image` 模型，如 [this query](https://huggingface.co/models?library=mlx-image&sort=trending) 中所示。
还有一个开放的 [mlx-vision](https://huggingface.co/mlx-vision) 社区，供贡献者转换和发布 MLX 格式的权重。

## 安装

```bash
pip install mlx-image
```

## 型号

模型权重可在 Hugging Face 的 [⟦T16⟧](https://huggingface.co/mlx-vision) 社区上找到。

要加载具有预训练权重的模型：
```python
from mlxim.model import create_model

# loading weights from HuggingFace (https://huggingface.co/mlx-vision/resnet18-mlxim)
model = create_model("resnet18") # pretrained weights loaded from HF

# loading weights from local file
model = create_model("resnet18", weights="path/to/resnet18/model.safetensors")
```

列出所有可用型号：

```python
from mlxim.model import list_models
list_models()
```

## ImageNet-1K 结果

前往[results-imagenet-1k.csv](https://github.com/riccardomusmeci/mlx-image/blob/main/results/results-imagenet-1k.csv)检查转换为`mlx-image`的每个模型及其在不同设置的ImageNet-1K上的性能。

> **TL;DR** 性能与 PyTorch 实现的原始模型相当。

## 与 PyTorch 和其他熟悉的工具的相似之处

`mlx-image` 尝试尽可能接近 PyTorch：
- `DataLoader` -> 您可以定义自己的`collate_fn`，也可以使用`num_workers`来加快数据加载速度
- `Dataset` -> `mlx-image` 已经支持 `LabelFolderDataset` （又好又旧的 PyTorch `ImageFolder`）和 `FolderDataset` （其中包含图像的通用文件夹）- `ModelCheckpoint` -> 跟踪最佳模型并将其保存到磁盘（类似于 PyTorchLightning）。它还建议尽早停止

## 培训

训练与 PyTorch 类似。以下是如何训练模型的示例：

```python
import mlx.nn as nn
import mlx.optimizers as optim
from mlxim.model import create_model
from mlxim.data import LabelFolderDataset, DataLoader

train_dataset = LabelFolderDataset(
    root_dir="path/to/train",
    class_map={0: "class_0", 1: "class_1", 2: ["class_2", "class_3"]}
)
train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=32,
    shuffle=True,
    num_workers=4
)
model = create_model("resnet18") # pretrained weights loaded from HF
optimizer = optim.Adam(learning_rate=1e-3)

def train_step(model, inputs, targets):
    logits = model(inputs)
    loss = mx.mean(nn.losses.cross_entropy(logits, target))
    return loss

model.train()
for epoch in range(10):
    for batch in train_loader:
        x, target = batch
        train_step_fn = nn.value_and_grad(model, train_step)
        loss, grads = train_step_fn(x, target)
        optimizer.update(model, grads)
        mx.eval(model.state, optimizer.state)
```

## 其他资源

* [mlx-image repository](https://github.com/riccardomusmeci/mlx-image)
* [mlx-vision community](https://huggingface.co/mlx-vision)

## 联系方式

如果您有任何疑问，请发送电子邮件至`riccardomusmeci92@gmail.com`。

### MLX
https://huggingface.co/docs/hub/mlx.md

# 在拥抱脸部时使用 MLX

[MLX](https://github.com/ml-explore/mlx)是苹果机器学习研究中心为苹果芯片打造的模型训练和服务框架。

它附带了各种示例：

- [Generate text with MLX-LM](https://github.com/ml-explore/mlx-lm/tree/main) 和 [generating text with MLX-LM for models in GGUF format](https://github.com/ml-explore/mlx-examples/tree/main/llms/gguf_llm)。
- 使用[LLaMA](https://github.com/ml-explore/mlx-examples/tree/main/llms/llama)进行大规模文本生成。
- 使用[LoRA](https://github.com/ml-explore/mlx-examples/tree/main/lora)进行微调。
- 使用[Stable Diffusion](https://github.com/ml-explore/mlx-examples/tree/main/stable_diffusion)生成图像。
- 使用[OpenAI's Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper)进行语音识别。

## 在 Hub 上探索 MLX

您可以通过[models page](https://huggingface.co/models?library=mlx&sort=trending)左侧筛选找到MLX型号。
还有一个开放的 [MLX community](https://huggingface.co/mlx-community) 贡献者转换和发布 MLX 格式的权重。

由于 MLX Hugging Face Hub 集成，您可以使用几行代码加载 MLX 模型。 

＃＃ 安装MLX 作为一个独立的包提供，还有一个名为 MLX-LM 的子包，其中包含用于大型语言模型的 Hugging Face 集成。
要安装MLX-LM，您可以通过`pip`使用以下一行安装：

```bash
pip install mlx-lm
```

您可以获取更多有关它的信息[here](https://github.com/ml-explore/mlx-lm/tree/main)。

如果安装`mlx-lm`，则无需安装`mlx`。如果您不想使用`mlx-lm`而只想使用MLX，您可以按如下方式安装MLX本身。

对于 `pip`：

```bash
pip install mlx
```

对于 `conda`：

```bash
conda install -c conda-forge mlx
```

## 使用现有模型

MLX-LM 具有有用的实用程序来生成文本。以下行直接下载并加载模型并开始生成文本。

```bash
python -m mlx_lm.generate --model mistralai/Mistral-7B-Instruct-v0.2 --prompt "hello"
```

要获取生成选项的完整列表，请运行

```bash
python -m mlx_lm.generate --help
```

您还可以加载模型并开始通过 Python 生成文本，如下所示：

```python
from mlx_lm import load, generate

model, tokenizer = load("mistralai/Mistral-7B-Instruct-v0.2")

response = generate(model, tokenizer, prompt="hello", verbose=True)
```

MLX-LM 支持流行的 LLM 架构，包括 LLaMA、Phi-2、Mistral 和 Qwen。除受支持的型号外，您可以轻松下载以下型号：

设置 `HF_XET_HIGH_PERFORMANCE=1` 会提高具有高带宽和至少 64 GB RAM 的计算机的并发范围和缓冲区大小：

```bash
pip install -U huggingface_hub

export HF_XET_HIGH_PERFORMANCE=1
hf download --local-dir <LOCAL FOLDER PATH> <USER_ID>/<MODEL_NAME>
```

## 转换和共享模型

您可以从 Hugging Face Hub 转换并可选择量化 LLM，如下所示： 

```bash
python -m mlx_lm.convert --hf-path mistralai/Mistral-7B-v0.1 -q 
```如果你想在转换后直接推送模型，你可以像下面这样做。 

```bash
python -m mlx_lm.convert \
    --hf-path mistralai/Mistral-7B-v0.1 \
    -q \
    --upload-repo <USER_ID>/<MODEL_NAME>
```

## 其他资源

* [MLX Repository](https://github.com/ml-explore/mlx)
* [MLX Docs](https://ml-explore.github.io/mlx/)
* [MLX-LM](https://github.com/ml-explore/mlx-lm/tree/main)
* [MLX Examples](https://github.com/ml-explore/mlx-examples/tree/main)
* [All MLX models on the Hub](https://huggingface.co/models?library=mlx&sort=trending)

### OpenCLIP
https://huggingface.co/docs/hub/open_clip.md