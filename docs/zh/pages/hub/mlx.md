<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 安装 MLX LM
uv工具安装mlx-lm

# 互动聊天 REPL
mlx_lm.chat --模型“mlx-community/Qwen3-4B-4bit”

# 或者启动一个兼容 OpenAI 的服务器
mlx_lm.server --模型“mlx-community/Qwen3-4B-4bit”
```

### Docker Model Runner

[Docker Model Runner](https://docs.docker.com/ai/model-runner/) lets you pull and run models with the Docker CLI.

**Advantages:**
- Uses the familiar Docker tooling
- Supports GGUF models and models compatible with vLLM

Navigate to the model card, click "Use this model" and copy the command:

```sh
docker模型运行hf.co/unsloth/gpt-oss-20b-GGUF:Q4_K_M
```

### Lemonade

[Lemonade](https://lemonade-server.ai) is a local LLM server, optimized for AMD hardware.

**Advantages:**
- Supports GGUF models
- Runs models built for AMD Ryzen AI NPUs (models tagged `ryzenai-npu` or `ryzenai-hybrid`)

After [downloading Lemonade](https://lemonade-server.ai), navigate to the model card, click "Use this model" and copy the commands:

```sh
# 拉取模型
柠檬水拔除树懒/gpt-oss-20b-GGUF:Q4_K_M

# 运行并与模型聊天
柠檬水运行 user.gpt-oss-20b-GGUF-Q4_K_M

# 列出所有可用型号
柠檬水清单
```

### Pi

[Pi](https://github.com/earendil-works/pi) is a coding agent that runs in your terminal.

Pi is available for GGUF and MLX chat models whose chat template supports tool calling. The snippet first starts a local OpenAI-compatible server (`llama serve` for GGUF models, `mlx_lm.server` for MLX models), then configures Pi to use it:

```sh
# 启动本地 OpenAI 兼容服务器：
美洲驼服务-hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# 安装树莓派：
npm install -g @earendil-works/pi-coding-agent

# 在项目目录中启动 Pi：
圆周率

# 配置 Pi 使用你的 llama 服务器：
/登录骆驼.cpp
```

### Hermes Agent

[Hermes Agent](https://hermes-agent.nousresearch.com/) is an AI agent by Nous Research that can run with local models.

Hermes Agent is available for GGUF and MLX chat models whose chat template supports tool calling. The snippet first starts a local OpenAI-compatible server (`llama serve` for GGUF models, `mlx_lm.server` for MLX models), then configures Hermes Agent to use it:

```sh
# 启动本地 OpenAI 兼容服务器：
美洲驼服务-hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# 安装赫尔墨斯：
卷曲-fsSL https://hermes-agent.nousresearch.com/install.sh |巴什
爱马仕设置

# 将 Hermes 指向本地服务器：
Hermes 配置集 model.provider 自定义
爱马仕配置集 model.base_url http://127.0.0.1:8080/v1
Hermes 配置集 model.default unsloth/gpt-oss-20b-GGUF:Q4_K_M# 运行赫尔墨斯
爱马仕
```

### OpenClaw

[OpenClaw](https://github.com/openclaw/openclaw) is an open-source personal AI agent that can run with local models.

OpenClaw is available for GGUF and MLX chat models whose chat template supports tool calling. The snippet first starts a local OpenAI-compatible server (`llama serve` for GGUF models, `mlx_lm.server` for MLX models), then configures OpenClaw to use it:

```sh
# 启动本地 OpenAI 兼容服务器：
美洲驼服务-hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# 安装 OpenClaw:
npm install -g openclaw@latest

# 注册本地服务器并将其设置为默认模型：
openclaw onboard --non-interactive --mode local \
  --auth-choice 自定义 api-key \
  --custom-base-url http://127.0.0.1:8080/v1 \
  --custom-model-id "unsloth/gpt-oss-20b-GGUF:Q4_K_M" \
  --custom-provider-id llama-cpp \
  --自定义兼容性 openai \
  --自定义文本输入 \
  --接受风险\
  --跳过健康

# 运行 OpenClaw
openclaw agent --local --agent main --message “拥抱脸你好”
````

### 画东西

[Draw Things](https://drawthings.ai)是一款用于在Apple设备上本地生成图像的应用程序。

**优点：**
- 完全在设备上运行文本到图像模型
- 可以导入基础模型和 LoRA

要使用 Draw Things，请导航至 Diffusers 文本到图像模型或 LoRA 的模型卡，然后单击“使用此模型”。 Draw Things 将打开并导入模型。

> [!注意]
> Draw Things 仅适用于 macOS。

### 扩散蜜蜂

[DiffusionBee](https://diffusionbee.com) 是一个桌面应用程序，用于使用稳定扩散模型在本地生成图像。**优点：**
- 简单的图形界面
- 无需设置或命令行

要使用 DiffusionBee，请导航至 Diffusers 文本到图像模型的模型卡，然后单击“使用此模型”。 DiffusionBee 将打开并导入模型。

> [!注意]
> DiffusionBee 仅适用于 macOS。

### 欢乐融合

[JoyFusion](https://joyfusion.app)是一款在Apple设备上使用Core ML模型本地生成图像的应用程序。

要使用 JoyFusion，请导航到标记为 `joyfusion` 的 Core ML 文本到图像模型的模型卡，然后单击“使用此模型”。 JoyFusion 将打开并导入模型。

> [!注意]
> JoyFusion 仅适用于 macOS。

### 模型卡
https://huggingface.co/docs/hub/model-cards.md