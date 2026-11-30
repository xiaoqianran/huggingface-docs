<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 硬件

告诉集线器您拥有哪些计算硬件（GPU、CPU 或 Apple Silicon），它将帮助您找到在您的设置上运行的模型。它还会显示在您的公开个人资料中，因此您可以将您的设置与社区进行比较，并且可以随时将其设为私有。

随时通过您的 [Hardware settings](https://huggingface.co/settings/hardware) 进行管理。

![Hardware settings page in light mode.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/hardware-settings-light.png)

## 添加您的硬件

在您的 [Hardware settings](https://huggingface.co/settings/hardware) 页面上，添加您拥有的每件硬件：

1. 选择**类型**：GPU、CPU 或 Apple Silicon。
2. 选择**提供商**和**型号**（例如 NVIDIA RTX 4090）。
3. 设置您拥有的**内存**（VRAM、RAM 或统一内存）和**单元数量**。

添加任意数量的项目。如果您拥有多个，请将其中一个标记为您的**主要**硬件，以便它首先出现在型号页面上。

> [!提示]
> 默认情况下，您的硬件是公开的。关闭 **公开可见** 开关以保持其私密性。

## 查看哪些型号适合您的硬件

在提供 [GGUF](./gguf) 或 MLX 文件的模型页面上，**硬件兼容性**面板会估计每个量化是否将在您保存的硬件上运行，因此您可以在下载之前选择适合的大小。将其与 [Local Apps](./local-apps) 配对，只需点击几下即可启动并运行。

## 分享和比较当您的硬件是公开的时：

- 您的个人资料上会出现 **TFLOPS** 徽章，总结您的估计总计算能力。
- 您可以浏览 [what the community is running](https://huggingface.co/hardware) 并查看您的设置在 GPU、CPU 和 Apple Silicon 之间的比较情况。
- 每个供应商还有自己的页面，例如 [NVIDIA](https://huggingface.co/hardware/nvidia)、[AMD](https://huggingface.co/hardware/amd)、[Apple](https://huggingface.co/hardware/apple)、[Intel](https://huggingface.co/hardware/intel) 和 [Qualcomm](https://huggingface.co/hardware/qualcomm)，将该品牌的硬件分组到一个地方。

## 从API读取硬件

如果你的硬件是公共的，它也是[available programmatically](https://huggingface-openapi.hf.space/#tag/users/GET/api/users/{username}/overview)：

- 当您的应用程序被授予 `profile` 范围时，`GET https://huggingface.co/oauth/userinfo` 包含 `hardwareItems` 声明，因此 [Sign in with Hugging Face](./oauth) 应用程序无需额外调用即可读取登录用户的设置。
- `GET https://huggingface.co/api/users/{username}/overview` 为任何硬件公开的用户返回一个 `hardwareItems` 数组。

```bash
curl https://huggingface.co/api/users/{username}/overview
```

```json
{
  "hardwareItems": [
    { "sku": ["GPU", "NVIDIA", "RTX 4090"], "mem": 24, "num": 2, "isPrimary": true }
  ]
}
```

每个项目包含：

- `sku`：`[type, provider, model]` 三元组。
- `mem`：以 GB 为单位的内存（VRAM、RAM 或统一内存）。
- `num`：单位数量。
- `isPrimary`：仅出现在标记为主要的项目上。

如果用户关闭 **公开可见** 开关，则两个响应中都会省略 `hardwareItems`。有关完整响应模式，请参阅[Hub API documentation](./api)。

## 后续步骤

- [Use AI Models Locally](./local-apps) — 使用您最喜欢的本地应用程序运行模型。
- [Local Agents with llama.cpp](./agents-local) — 在您自己的硬件上构建编码代理。

### 本地应用程序
https://huggingface.co/docs/hub/local-apps.md

# 在本地使用 AI 模型您可以在计算机上本地运行 Hub 中的 AI 模型。这意味着您可以受益于以下优势：

- **隐私**：您不会将数据发送到远程服务器。
- **速度**：您的硬件是限制因素，而不是服务器或连接速度。
- **控制**：您可以根据自己的喜好配置模型。
- **成本**：您可以在本地运行模型，而无需向 API 提供商付费。

## 如何使用本地应用程序

本地应用程序是可以直接在您的计算机上运行 Hugging Face 模型的应用程序。开始使用：

1. **在[Local Apps settings](https://huggingface.co/settings/local-apps)中启用本地应用程序**。

![Local Apps](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/settings.png)

2. **通过搜索从 Hub 中选择支持的型号**。您可以在过滤器侧边栏`Other`部分的`Apps`组中按应用程序进行过滤，例如[models compatible with llama.cpp](https://huggingface.co/models?apps=llama.cpp)：

![Local Apps](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/search_llamacpp.png)

3. **从模型页面的“使用此模型”下拉列表中选择本地应用程序**。

![Local Apps](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/button.png)

4. **复制并运行** 在终端中提供的命令。

![Local Apps](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/command.png)

## 支持的本地应用程序

支持的本地应用程序列在您的[Local Apps settings](https://huggingface.co/settings/local-apps)中。

在模型页面上，“使用此模型”下拉列表仅在模型与其兼容时显示应用程序（例如，llama.cpp 或 Ollama 的 GGUF 模型）。

Hub 目前提供以下应用程序：|应用程序 |网站 |兼容型号 |
| --- | --- | --- |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/llama-app.svg) [Llama](#llama) | [llama.app](https://llama.app) | GGUF |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/llama-cpp.svg) [llama.cpp](#llamacpp) | [github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/lmstudio.svg) [LM Studio](#lm-studio) | [lmstudio.ai](https://lmstudio.ai) | GGUF、MLX |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/jan.svg) [Jan](#jan) | [jan.ai](https://jan.ai) | GGUF |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/atomic-chat.svg) [Atomic Chat](#atomic-chat) | [atomic.chat](https://atomic.chat) | GGUF、MLX |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/unsloth.svg) [Unsloth Desktop](#unsloth-desktop) | [unsloth.ai/docs](https://unsloth.ai/docs) | GGUF，Unsloth 模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/ollama.svg) [Ollama](#ollama) | [ollama.com](https://ollama.com) | GGUF |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/vllm.svg) [vLLM](#vllm) | [docs.vllm.ai](https://docs.vllm.ai) | Transformers、GGUF、AWQ、GPTQ 文本生成和图像文本到文本模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/sglang.svg) [SGLang](#sglang) | [docs.sglang.io](https://docs.sglang.io) | Transformers、AWQ、GPTQ 文本生成和图像文本到文本模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/mlx-lm.svg) [MLX LM](#mlx-lm) | [github.com/ml-explore/mlx-lm](https://github.com/ml-explore/mlx-lm) | MLX 文本生成模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/docker-model-runner.svg) [Docker Model Runner](#docker-model-runner) | [docs.docker.com/ai/model-runner](https://docs.docker.com/ai/model-runner/) | GGUF、vLLM 兼容型号 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/lemonade.svg) [Lemonade](#lemonade) | [lemonade-server.ai](https://lemonade-server.ai) | GGUF、AMD Ryzen AI 模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/pi.svg) [Pi](#pi) | [github.com/earendil-works/pi](https://github.com/earendil-works/pi) |具有工具调用功能的 GGUF 和 MLX 聊天模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/hermes-agent.svg) [Hermes Agent](#hermes-agent) | [hermes-agent.nousresearch.com](https://hermes-agent.nousresearch.com/) |具有工具调用功能的 GGUF 和 MLX 聊天模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/openclaw.svg) [OpenClaw](#openclaw) | [github.com/openclaw/openclaw](https://github.com/openclaw/openclaw) |具有工具调用功能的 GGUF 和 MLX 聊天模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/drawthings.svg) [Draw Things](#draw-things) | [drawthings.ai](https://drawthings.ai) |扩散器文本到图像模型和 LoRA |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/diffusionbee.svg) [DiffusionBee](#diffusionbee) | [diffusionbee.com](https://diffusionbee.com) |扩散器文本到图像模型 |
| ![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/local-apps/svg/joyfusion.svg) [JoyFusion](#joyfusion) | [joyfusion.app](https://joyfusion.app) |标记为 `joyfusion` 的核心 ML 文本到图像模型 |> [!提示]
> 👨‍💻 要使用这些本地应用程序，请复制上述模型卡中的片段。
>
> 👷 如果您正在构建本地应用程序，您可以在 [this guide](https://huggingface.co/docs/hub/en/models-adding-libraries) 中了解如何与 Hub 集成。

### 骆驼

[Llama](https://llama.app) 是一个本地 macOS 和 Windows 应用程序，用于在本地运行 GGUF 模型。

**优点：**
- 位于菜单栏或任务栏上的轻量级本机应用程序
- 从 Hub 一键安装 GGUF 模型
- 与已安装模型的本地私人聊天
- 获取适合您的计算机的推荐型号
- 轻松与 Pi、Hermes、OpenClaw 等代理集成

要使用 Llama，请导航至 GGUF 模型的模型卡，然后单击“使用此模型”。 Llama 将打开并指导您安装模型。

> [!注意]
> Llama 目前适用于 macOS 和 Windows。

### Llama.cpp[[llamacpp]]

Llama.cpp 是一个高性能 C/C++ 库，用于在本地运行 LLM，并跨许多不同的硬件（包括 CPU、CUDA 和 Metal）进行优化推理。

**优点：**
- 多个 CPU 系列上基于 CPU 的模型具有极快的性能
- 资源使用率低
- 多个界面选项（CLI、带有 Web UI 的 OpenAI 兼容服务器）
- 针对 CPU 和 GPU 进行硬件优化要使用 Llama.cpp，请导航到模型卡并单击“使用此模型”并复制命令。该代码片段涵盖了安装 llama.cpp（在 macOS 和 Linux 上安装脚本，在 Windows 上安装 WinGet，或从源代码构建）并运行模型：

```sh
# Install llama.cpp (macOS, Linux):
curl -LsSf https://llama.app/install.sh | sh

# Start a local OpenAI-compatible server with a web UI:
llama serve -hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# Or run inference directly in the terminal:
llama cli -hf unsloth/gpt-oss-20b-GGUF:Q4_K_M
```

Read our dedicated [llama.cpp + HF doc page](./gguf-llamacpp).

### LM工作室

> [!注意]
> Read our dedicated [LM Studio doc page](./lmstudio)

LM Studio 是一个桌面应用程序，提供了一种下载、运行和试验本地 LLM 的简单方法。

**优点：**
- Intuitive graphical interface
- 内置模型浏览器
- Developer tools and APIs
- Free for personal and commercial use

导航至 GGUF 或 MLX 模型的模型卡，然后单击“使用此模型”。 LM Studio 将打开，您可以通过界面开始聊天。

### 一月

Jan 是一个开源 ChatGPT 替代方案，完全离线运行，具有用户友好的界面。

**优点：**
- 用户友好的图形用户界面
- Chat with documents and files
- OpenAI 兼容的 API 服务器，因此您可以运行模型并从其他应用程序使用它们

要使用 Jan，请导航至 GGUF 模型的模型卡，然后单击“使用此模型”。 Jan 将打开，您可以通过该界面开始聊天。

### 原子聊天[Atomic Chat](https://atomic.chat)是一个用于运行本地模型的桌面聊天应用程序。

**优点：**
- 图形化聊天界面
- 支持GGUF和MLX模型

要使用原子聊天，请导航至 GGUF 或 MLX 模型的模型卡，然后单击“使用此模型”。原子聊天将打开，模型可供下载。

### 卸载桌面

[Unsloth Desktop](https://unsloth.ai/docs) 是 Unsloth 的一款桌面应用程序，用于运行本地模型。

**优点：**
- 图形界面
- 适用于 GGUF 模型和来自 Unsloth 生态系统的模型

要使用 Unsloth Desktop，请导航至 GGUF 或 Unsloth 模型的模型卡，然后单击“使用此模型”。 Unsloth Desktop 将打开模型，包括您选择的 GGUF 文件（如果您从模型文件中选择了一个）。

### 奥拉马

Ollama 是一个应用程序，可让您通过简单的命令行界面在计算机上本地运行大型语言模型。它适用于 GGUF 型号。

**优点：**
- 轻松安装和设置
- 与 Hugging Face Hub 直接集成

要使用 Ollama，请导航至模型卡并单击“使用此模型”并复制命令。

```sh
ollama run hf.co/unsloth/gpt-oss-20b-GGUF:Q4_K_M
```

### 法学硕士

[vLLM](https://docs.vllm.ai) 是一款适用于法学硕士的高吞吐量推理和服务引擎，具有兼容 OpenAI 的 API 服务器。**优点：**
- 高吞吐量，针对 GPU 进行了优化
- 支持 Transformers、GGUF 和量化（AWQ、GPTQ）模型
- OpenAI兼容的API服务器

vLLM 可用于文本生成和图像文本到文本模型。导航到模型卡，单击“使用此模型”并复制命令：

```sh
# Install vLLM from pip:
pip install vllm

# Start the vLLM server:
vllm serve "openai/gpt-oss-20b"

# Call the server using curl (OpenAI-compatible API):
curl -X POST "http://localhost:8000/v1/chat/completions" \
	-H "Content-Type: application/json" \
	--data '{
		"model": "openai/gpt-oss-20b",
		"messages": [{"role": "user", "content": "What is the capital of France?"}]
	}'
```

该代码片段还展示了如何使用 Docker Model Runner 运行模型。

### SGLang

[SGLang](https://docs.sglang.io)是一个针对法学硕士和视觉语言模型的快速服务框架。

**优点：**
- GPU 上的高性能服务
- 支持 Transformers 和量化（AWQ、GPTQ）模型
- OpenAI兼容的API服务器

SGLang 可用于文本生成和图像文本到文本模型。导航到模型卡，单击“使用此模型”并复制命令：

```sh
# Install SGLang from pip:
pip install sglang

# Start the SGLang server:
python3 -m sglang.launch_server \
    --model-path "openai/gpt-oss-20b" \
    --host 0.0.0.0 \
    --port 30000
```

服务器在端口 30000 上公开 OpenAI 兼容的 API。该代码片段还包括使用 `lmsysorg/sglang` 映像的 Docker 命令。

### MLX LM

[MLX LM](https://github.com/ml-explore/mlx-lm) 使用 Apple 的 MLX 框架在 Apple 芯片上运行 LLM。

**优点：**
- 针对 Apple 芯片进行了优化
- 从命令行生成交互式聊天和文本
- OpenAI兼容服务器MLX LM 可用于 MLX 文本生成模型。导航到模型卡，单击“使用此模型”并复制命令：

````嘘