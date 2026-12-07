# Hermes Agent

[Hermes Agent](https://github.com/NousResearch/hermes-agent) is an open-source AI agent CLI by [Nous Research](https://nousresearch.com/) for coding, research, and development tasks in the terminal.

## Overview

Hermes Agent natively supports Hugging Face Inference Providers, giving you access to open models from dozens of providers through a single interface.

## Prerequisites

- Hermes Agent installed ([installation guide](https://github.com/NousResearch/hermes-agent#quick-install))
- A Hugging Face account with [API token](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained) (needs "Make calls to Inference Providers" permission)

## Configuration

Add your token to `~/.hermes/.env`:

```
HF_TOKEN=hf_...
```

Then select Hugging Face as your provider via `hermes model`, or pass it directly:

```bash
hermes chat --provider hf
```

For full configuration options including routing suffixes and permanent config, see the [Hermes Agent HF configuration guide](https://hermes-agent.nousresearch.com/docs/user-guide/configuration/#hugging-face-inference-providers).

## Resources

- [Hermes Agent Documentation](https://hermes-agent.nousresearch.com)
- [HF Configuration Guide](https://hermes-agent.nousresearch.com/docs/user-guide/configuration/#hugging-face-inference-providers)
- [GitHub](https://github.com/NousResearch/hermes-agent)

### VS Code with GitHub Copilot
https://huggingface.co/docs/inference-providers/integrations/vscode.md

# 🤗 Use Hugging Face Inference Providers with GitHub Copilot Chat in VS Code

![Demo](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers-guides/demo_vscode.gif)

Use frontier open LLMs like Kimi K2, DeepSeek V3.1, GLM 4.5 and more in VS Code with GitHub Copilot Chat powered by [Hugging Face Inference Providers](../index) 🔥

## ⚡ Quick start

1. Install the HF Copilot Chat extension [here](https://marketplace.visualstudio.com/items?itemName=HuggingFace.huggingface-vscode-chat).
2. Open VS Code's chat interface.
3. Click the model picker and click "Manage Models...".
4. Select "Hugging Face" provider.
5. Enter your Hugging Face Token. You can get one from your [settings page](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained).
6. Choose the models you want to add to the model picker. 🥳

> [!TIP]
> VS Code 1.104.0+ is required to install the HF Copilot Chat extension. If "Hugging Face" doesn't appear in the Copilot provider list, update VS Code, then reload.

## ✨ Why use the Hugging Face provider in Copilot

- Access [SoTA open‑source LLMs](https://huggingface.co/models?pipeline_tag=text-generation&inference_provider=all&sort=trending) with tool calling capabilities.
- Single API to switch between multiple providers like Fireworks, Cerebras, Together AI, and more.
- Built for high availability (across providers) and low latency.
- Transparent pricing: what the provider charges is what you pay.

💡 Every Hugging Face user can purchase credits for pay‑as‑you‑go access. Upgrade to [Hugging Face PRO](https://huggingface.co/subscribe/pro) or [Team or Enterprise](https://huggingface.co/enterprise) for $2 in monthly credits ($2 per seat for Team or Enterprise)!

Check out the whole workflow in action in the video below:

[YouTube video player](https://www.youtube.com/embed/rqawpJhPhvM)

### NeMo Data Designer
https://huggingface.co/docs/inference-providers/integrations/datadesigner.md
