# Install MLX LM
uv tool install mlx-lm

# Interactive chat REPL
mlx_lm.chat --model "mlx-community/Qwen3-4B-4bit"

# Or start an OpenAI-compatible server
mlx_lm.server --model "mlx-community/Qwen3-4B-4bit"
```

### Docker Model Runner

[Docker Model Runner](https://docs.docker.com/ai/model-runner/) lets you pull and run models with the Docker CLI.

**Advantages:**
- Uses the familiar Docker tooling
- Supports GGUF models and models compatible with vLLM

Navigate to the model card, click "Use this model" and copy the command:

```sh
docker model run hf.co/unsloth/gpt-oss-20b-GGUF:Q4_K_M
```

### Lemonade

[Lemonade](https://lemonade-server.ai) is a local LLM server, optimized for AMD hardware.

**Advantages:**
- Supports GGUF models
- Runs models built for AMD Ryzen AI NPUs (models tagged `ryzenai-npu` or `ryzenai-hybrid`)

After [downloading Lemonade](https://lemonade-server.ai), navigate to the model card, click "Use this model" and copy the commands:

```sh
# Pull the model
lemonade pull unsloth/gpt-oss-20b-GGUF:Q4_K_M

# Run and chat with the model
lemonade run user.gpt-oss-20b-GGUF-Q4_K_M

# List all available models
lemonade list
```

### Pi

[Pi](https://github.com/earendil-works/pi) is a coding agent that runs in your terminal.

Pi is available for GGUF and MLX chat models whose chat template supports tool calling. The snippet first starts a local OpenAI-compatible server (`llama serve` for GGUF models, `mlx_lm.server` for MLX models), then configures Pi to use it:

```sh
# Start a local OpenAI-compatible server:
llama serve -hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# Install Pi:
npm install -g @earendil-works/pi-coding-agent

# start Pi in your project directory:
pi

# configure Pi to use your llama server:
/login llama.cpp
```

### Hermes Agent

[Hermes Agent](https://hermes-agent.nousresearch.com/) is an AI agent by Nous Research that can run with local models.

Hermes Agent is available for GGUF and MLX chat models whose chat template supports tool calling. The snippet first starts a local OpenAI-compatible server (`llama serve` for GGUF models, `mlx_lm.server` for MLX models), then configures Hermes Agent to use it:

```sh
# Start a local OpenAI-compatible server:
llama serve -hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# Install Hermes:
curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash
hermes setup

# Point Hermes at the local server:
hermes config set model.provider custom
hermes config set model.base_url http://127.0.0.1:8080/v1
hermes config set model.default unsloth/gpt-oss-20b-GGUF:Q4_K_M

# Run Hermes
hermes
```

### OpenClaw

[OpenClaw](https://github.com/openclaw/openclaw) is an open-source personal AI agent that can run with local models.

OpenClaw is available for GGUF and MLX chat models whose chat template supports tool calling. The snippet first starts a local OpenAI-compatible server (`llama serve` for GGUF models, `mlx_lm.server` for MLX models), then configures OpenClaw to use it:

```sh
# Start a local OpenAI-compatible server:
llama serve -hf unsloth/gpt-oss-20b-GGUF:Q4_K_M

# Install OpenClaw:
npm install -g openclaw@latest

# Register the local server and set it as the default model:
openclaw onboard --non-interactive --mode local \
  --auth-choice custom-api-key \
  --custom-base-url http://127.0.0.1:8080/v1 \
  --custom-model-id "unsloth/gpt-oss-20b-GGUF:Q4_K_M" \
  --custom-provider-id llama-cpp \
  --custom-compatibility openai \
  --custom-text-input \
  --accept-risk \
  --skip-health

# Run OpenClaw
openclaw agent --local --agent main --message "Hello from Hugging Face"
```

### Draw Things

[Draw Things](https://drawthings.ai) is an app for generating images locally on Apple devices.

**Advantages:**
- Runs text-to-image models fully on-device
- Can import both base models and LoRAs

To use Draw Things, navigate to the model card of a Diffusers text-to-image model or LoRA and click "Use this model". Draw Things will open and import the model.

> [!NOTE]
> Draw Things is available on macOS only.

### DiffusionBee

[DiffusionBee](https://diffusionbee.com) is a desktop app for generating images locally with Stable Diffusion models.

**Advantages:**
- Simple graphical interface
- No setup or command line required

To use DiffusionBee, navigate to the model card of a Diffusers text-to-image model and click "Use this model". DiffusionBee will open and import the model.

> [!NOTE]
> DiffusionBee is available on macOS only.

### JoyFusion

[JoyFusion](https://joyfusion.app) is an app for generating images locally with Core ML models on Apple devices.

To use JoyFusion, navigate to the model card of a Core ML text-to-image model tagged `joyfusion` and click "Use this model". JoyFusion will open and import the model.

> [!NOTE]
> JoyFusion is available on macOS only.

### Model Cards
https://huggingface.co/docs/hub/model-cards.md
