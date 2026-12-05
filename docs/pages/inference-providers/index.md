# Inference Providers

> Inference Providers offers the best open models for text, image, video and audio, ready to call from your app or your coding agent, at the provider's price with no markup.

Each page below links to its Markdown. The text of every page is in [llms-full.txt](https://huggingface.co/docs/inference-providers/llms-full.txt) (343 KB), and the text of each section in:

- [Get Started](https://huggingface.co/docs/inference-providers/llms-full/get-started.txt): 2 pages, 33 KB
- [Concepts](https://huggingface.co/docs/inference-providers/llms-full/concepts.txt): 3 pages, 8 KB
- [Capabilities](https://huggingface.co/docs/inference-providers/llms-full/capabilities.txt): 25 pages, 153 KB
- [Integrations](https://huggingface.co/docs/inference-providers/llms-full/integrations.txt): 11 pages, 40 KB
- [Tutorials](https://huggingface.co/docs/inference-providers/llms-full/tutorials.txt): 7 pages, 90 KB
- [Reference](https://huggingface.co/docs/inference-providers/llms-full/reference.txt): 3 pages, 18 KB

## Get Started

- [Inference Providers](https://huggingface.co/docs/inference-providers/index.md): Inference Providers offers the best open models for text, image, video and audio, ready to call from your app or your coding agent, at the provider's price with no markup.
- [Pricing and Billing](https://huggingface.co/docs/inference-providers/pricing.md): Access 200+ models from leading AI inference providers with centralized, transparent, pay-as-you-go pricing.

## Concepts

- [Routing and Providers](https://huggingface.co/docs/inference-providers/routing.md): Every request goes through the Hugging Face router, which handles authentication and billing.
- [Hub Integration and Settings](https://huggingface.co/docs/inference-providers/hub-integration.md): Inference Providers is tightly integrated with the Hugging Face Hub.
- [Security](https://huggingface.co/docs/inference-providers/security.md): Hugging Face does not store any user data for training purposes.

## Capabilities

- [Chat Completion](https://huggingface.co/docs/inference-providers/tasks/chat-completion.md): Generate a response given a list of messages in a conversational context, supporting both conversational Language Models (LLMs) and conversational Vision-Language Models (VLMs).
- [Responses API (beta)](https://huggingface.co/docs/inference-providers/guides/responses-api.md): The Responses API (from OpenAI) provides a unified interface for model interactions with Hugging Face Inference Providers.
- [Messages API](https://huggingface.co/docs/inference-providers/guides/messages-api.md): The Messages API (from Anthropic) lets you call Inference Providers with the Anthropic SDKs.
- [Tool Calling](https://huggingface.co/docs/inference-providers/guides/function-calling.md): Function calling enables language models to interact with external tools and APIs by generating structured function calls based on user input.
- [Structured Outputs](https://huggingface.co/docs/inference-providers/guides/structured-output.md): In this guide, we'll show you how to use Inference Providers to generate structured outputs that follow a specific JSON schema.
- [Prompt Caching](https://huggingface.co/docs/inference-providers/prompt-caching.md): Agents resend the same long prompt on every turn: the system prompt, the tools and the conversation so far.
- [Embeddings](https://huggingface.co/docs/inference-providers/tasks/feature-extraction.md): Feature extraction is the task of converting a text into a vector (often called "embedding").
- [Text to Image](https://huggingface.co/docs/inference-providers/tasks/text-to-image.md): Generate an image based on a given text prompt.
- [Text to Video](https://huggingface.co/docs/inference-providers/tasks/text-to-video.md): Generate an video based on a given text prompt.
- [Speech to Text](https://huggingface.co/docs/inference-providers/tasks/automatic-speech-recognition.md): Automatic Speech Recognition (ASR), also known as Speech to Text (STT), is the task of transcribing a given audio to text.

### Other Tasks

- [Audio Classification](https://huggingface.co/docs/inference-providers/tasks/audio-classification.md): Audio classification is the task of assigning a label or class to a given audio.
- [Fill Mask](https://huggingface.co/docs/inference-providers/tasks/fill-mask.md): Mask filling is the task of predicting the right word (token to be precise) in the middle of a sequence.
- [Image Classification](https://huggingface.co/docs/inference-providers/tasks/image-classification.md): Image classification is the task of assigning a label or class to an entire image.
- [Image Segmentation](https://huggingface.co/docs/inference-providers/tasks/image-segmentation.md): Image Segmentation divides an image into segments where each pixel in the image is mapped to an object.
- [Image-Text to Text](https://huggingface.co/docs/inference-providers/tasks/image-text-to-text.md): Image-text-to-text models take in an image and text prompt and output text.
- [Image to Image](https://huggingface.co/docs/inference-providers/tasks/image-to-image.md): Image-to-image is the task of transforming a source image to match the characteristics of a target image or a target image domain.
- [Object Detection](https://huggingface.co/docs/inference-providers/tasks/object-detection.md): Object Detection models allow users to identify objects of certain defined classes.
- [Question Answering](https://huggingface.co/docs/inference-providers/tasks/question-answering.md): Question Answering models can retrieve the answer to a question from a given text, which is useful for searching for an answer in a document.
- [Summarization](https://huggingface.co/docs/inference-providers/tasks/summarization.md): Summarization is the task of producing a shorter version of a document while preserving its important information.
- [Table Question Answering](https://huggingface.co/docs/inference-providers/tasks/table-question-answering.md): Table Question Answering (Table QA) is the answering a question about an information on a given table.
- [Text Classification](https://huggingface.co/docs/inference-providers/tasks/text-classification.md): Text Classification is the task of assigning a label or class to a given text.
- [Text Generation](https://huggingface.co/docs/inference-providers/tasks/text-generation.md): Generate text based on a prompt.
- [Token Classification](https://huggingface.co/docs/inference-providers/tasks/token-classification.md): Token classification is a task in which a label is assigned to some tokens in a text.
- [Translation](https://huggingface.co/docs/inference-providers/tasks/translation.md): Translation is the task of converting text from one language to another.
- [Zero Shot Classification](https://huggingface.co/docs/inference-providers/tasks/zero-shot-classification.md): Zero-shot text classification is super useful to try out classification with zero code, you simply pass a sentence/paragraph and the possible labels for that sentence, and you get a result.

## Integrations

- [Overview](https://huggingface.co/docs/inference-providers/integrations/index.md): Hugging Face Inference Providers plugs into the tools you already use, from coding agents like Claude Code, Codex, and OpenCode to LLM frameworks, evaluation suites, and IDEs.
- [Add Your Integration](https://huggingface.co/docs/inference-providers/integrations/adding-integration.md): Building a tool that works with Hugging Face Inference Providers?

### Coding Agents

- [Claude Code](https://huggingface.co/docs/inference-providers/integrations/claude-code.md): Claude Code is Anthropic's agentic coding tool that lives in your terminal.
- [Codex](https://huggingface.co/docs/inference-providers/integrations/codex.md): Codex is OpenAI's agentic coding CLI that runs in your terminal, reads and edits your codebase, runs commands, and handles multi-step development tasks.
- [OpenCode](https://huggingface.co/docs/inference-providers/integrations/opencode.md): OpenCode is an AI coding agent built for the terminal that helps with code review, refactoring, testing, and general development tasks.
- [Pi](https://huggingface.co/docs/inference-providers/integrations/pi.md): Pi is a minimalist, extensible terminal-based coding assistant designed to adapt to your workflows rather than the other way around.
- [Hermes Agent](https://huggingface.co/docs/inference-providers/integrations/hermes-agent.md): Hermes Agent is an open-source AI agent CLI by Nous Research for coding, research, and development tasks in the terminal.
- [VS Code with GitHub Copilot](https://huggingface.co/docs/inference-providers/integrations/vscode.md): Use frontier open LLMs like Kimi K2, DeepSeek V3.1, GLM 4.5 and more in VS Code with GitHub Copilot Chat powered by Hugging Face Inference Providers 🔥

### Apps and Libraries

- [NeMo Data Designer](https://huggingface.co/docs/inference-providers/integrations/datadesigner.md): DataDesigner is NVIDIA NeMo's framework for generating high-quality synthetic datasets using LLMs.
- [MacWhisper](https://huggingface.co/docs/inference-providers/integrations/macwhisper.md): MacWhisper is a native macOS application that lets you transcribe audio using Whisper models locally on your Mac, with no technical setup required.
- [Vision Agents](https://huggingface.co/docs/inference-providers/integrations/visionagents.md): Vision Agents is an SDK for building real-time AI applications with support for text and vision language models, streaming responses, and video understanding.

## Tutorials

- [Your First API Call](https://huggingface.co/docs/inference-providers/guides/first-api-call.md): In this guide we're going to help you make your first API call with Inference Providers.
- [Building Your First AI App](https://huggingface.co/docs/inference-providers/guides/building-first-app.md): You've learned the basics and understand the provider ecosystem.
- [How to use OpenAI gpt-oss](https://huggingface.co/docs/inference-providers/guides/gpt-oss.md): This guide walks you through using OpenAI's latest gpt-oss models with Hugging Face Inference Providers, which is the same infra that powers the official OpenAI playground (gpt-oss.com).
- [Build an Image Editor](https://huggingface.co/docs/inference-providers/guides/image-editor.md): In this guide, we'll build an AI-powered image editor that lets users upload images and edit them using natural language prompts.
- [Automating Code Review with GitHub Actions](https://huggingface.co/docs/inference-providers/guides/github-actions-code-review.md): OpenCode is an AI coding agent that runs in your terminal and can work with open models via Hugging Face Inference Providers.
- [Agentic Coding Environments with OpenEnv](https://huggingface.co/docs/inference-providers/guides/coding-environment.md): OpenEnv is an open standard for Agentic environments where AI models can interact with tasks like coding, browsing the web, playing games, or trading in a stock market.
- [Evaluating Models with Inspect](https://huggingface.co/docs/inference-providers/guides/evaluation-inspect-ai.md): In this guide, we'll learn how to evaluate models using Inspect, an open-source framework for language model evaluations created by the UK AI Security Institute.

## Reference

- [API Reference](https://huggingface.co/docs/inference-providers/tasks/index.md): Generate a response given a list of messages in a conversational context.
- [Hub API](https://huggingface.co/docs/inference-providers/hub-api.md): The Hub provides a few APIs to interact with Inference Providers.
- [Providers](https://huggingface.co/docs/inference-providers/providers.md): Inference Providers sends each request to a provider serving the model.

### Inference Providers
https://huggingface.co/docs/inference-providers/index.md

# Inference Providers

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers/Inference-providers-banner-light.png)

Inference Providers offers the best open models for text, image, video and audio, ready to call from your app or your coding agent, at the provider's price with no markup. Routing is powered by [OpenRouter](https://openrouter.ai), the unified interface for LLMs trusted by millions: each request goes to a provider serving the model, and switches to another one automatically if it's down or rate limited.

One Hugging Face token gives you the whole stack: [storage](https://huggingface.co/storage), compute with [Jobs](https://huggingface.co/docs/hub/jobs-overview), dedicated inference with [Inference Endpoints](https://huggingface.co/docs/inference-endpoints) and serverless inference with Inference Providers. PRO, Team and Enterprise include monthly credits to spend on compute and inference.

## Quick Setup for Agents

Using a coding agent? Point it at Inference Providers to run [the latest open models available](https://huggingface.co/models?inference_provider=all) with a single Hugging Face token. Pick your tool below to jump straight to its setup guide.

- [OpenCode](./integrations/opencode)
- [Pi](./integrations/pi)
- [Codex](./integrations/codex)
- [Claude Code](./integrations/claude-code)
- [Hermes Agent](./integrations/hermes-agent)

## Why Choose Inference Providers?

When you build AI applications, it's tough to manage multiple provider APIs, comparing model performance, and dealing with varying reliability. Inference Providers solves these challenges by offering:

**Instant Access to Cutting-Edge Models**: Go beyond mainstream providers to access thousands of specialized models across multiple AI tasks. Whether you need the latest language models, state-of-the-art image generators, or domain-specific embeddings, you'll find them here.

**Zero Vendor Lock-in**: Unlike being tied to a single provider's model catalog, you get access to models from Cerebras, Groq, Together AI, Replicate, and more — all through one consistent interface.

**Production-Ready Performance**: Built for enterprise workloads with the reliability your applications demand.

Here's what you can build:

- **Text Generation**: Use Large language models with tool-calling capabilities for chatbots, content generation, and code assistance
- **Image and Video Generation**: Create custom images and videos, including support for LoRAs and style customization
- **Search & Retrieval**: State-of-the-art embeddings for semantic search, RAG systems, and recommendation engines
- **Traditional ML Tasks**: Ready-to-use models for classification, NER, summarization, and speech recognition

⚡ **Get Started**: Inference Providers is pay-as-you-go, with monthly included credits for [PRO users](https://hf.co/subscribe/pro) and [Team & Enterprise organizations](https://huggingface.co/enterprise).

## Key Features

- **🎯 All-in-One API**: A single API for text generation, image generation, document embeddings, NER, summarization, image classification, and more.
- **🔀 Multi-Provider Support**: Easily run models from top-tier providers like fal, Replicate, Together AI, and others.
- **🚀 Scalable & Reliable**: Built for high availability and low-latency performance in production environments.
- **🔧 Developer-Friendly**: Simple requests, fast responses, and a consistent developer experience across Python and JavaScript clients.
- **👷 Easy to integrate**: Drop-in replacement for the OpenAI chat completions API.
- **💰 Cost-Effective**: No extra markup on provider rates.

## Getting Started

Inference Providers works with your existing development workflow. Whether you prefer Python, JavaScript, or direct HTTP calls, we provide native SDKs and OpenAI-compatible APIs to get you up and running quickly.

We'll walk through a practical example using [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), a state-of-the-art open-weights conversational model.

### Inference Playground

Before diving into integration, explore models interactively with our [Inference Playground](https://huggingface.co/playground). Test different [chat completion models](http://huggingface.co/models?inference_provider=all&sort=trending&other=conversational) with your prompts and compare responses to find the perfect fit for your use case.

[![Inference Playground thumbnail](https://cdn-uploads.huggingface.co/production/uploads/5f17f0a0925b9863e28ad517/9_Tgf0Tv65srhBirZQMTp.png)](https://huggingface.co/playground)

Prefer the terminal? Run `hf models ls --warm` with the [`hf` CLI](https://huggingface.co/docs/huggingface_hub/package_reference/cli#hf-models-list) to list every model served by at least one provider, and add `--json` for scripts and agents. See the [Hub API](./hub-api) page for the full set of filters.

### Authentication

You'll need a Hugging Face token to authenticate your requests. Create one by visiting your [token settings](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained) and generating a `fine-grained` token with `Make calls to Inference Providers` permissions.

For complete token management details, see our [security tokens guide](https://huggingface.co/docs/hub/en/security-tokens).

### Quick Start - LLM

Let's start with the most common use case: conversational AI using large language models. This section demonstrates how to perform chat completions using DeepSeek V4.1 Flash, showcasing the different ways you can integrate Inference Providers into your applications.

Whether you prefer our native clients, want OpenAI compatibility, or need direct HTTP access, we'll show you how to get up and running with just a few lines of code.

#### Python

Here are three ways to integrate Inference Providers into your Python applications, from high-level convenience to low-level control:

**Option: huggingface_hub**

For convenience, the `huggingface_hub` library provides an [`InferenceClient`](https://huggingface.co/docs/huggingface_hub/guides/inference) that automatically handles provider selection and request routing.

In your terminal, install the Hugging Face Hub Python client and log in:

```shell
pip install huggingface_hub
hf auth login # get a read token from hf.co/settings/tokens
```

You can now use the client with a Python interpreter.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient()

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
        {
            "role": "user",
            "content": "How many 'G's in 'huggingface'?"
        }
    ],
)

print(completion.choices[0].message)
```

**Option: openai**

If you're already using OpenAI's Python client, then you need a **drop-in OpenAI replacement**. Just swap-out the base URL to instantly access hundreds of additional open-weights models through our provider network.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash:fastest",
    messages=[
        {
            "role": "user",
            "content": "How many 'G's in 'huggingface'?"
        }
    ],
)
```

**Option: requests**

For maximum control and interoperability with custom frameworks, use our OpenAI-compatible REST API directly.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```python
import os
import requests

API_URL = "https://router.huggingface.co/v1/chat/completions"
headers = {"Authorization": f"Bearer {os.environ['HF_TOKEN']}"}
payload = {
    "messages": [
        {
            "role": "user",
            "content": "How many 'G's in 'huggingface'?"
        }
    ],
    "model": "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
}

response = requests.post(API_URL, headers=headers, json=payload)
print(response.json()["choices"][0]["message"])
```

#### JavaScript

Integrate Inference Providers into your JavaScript applications with these flexible approaches:

**Option: huggingface.js**

Our JavaScript SDK provides a convenient interface with automatic provider selection and TypeScript support.

Install with NPM:

```shell
npm install @huggingface/inference
```

Then use the client with JavaScript.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```js
import { InferenceClient } from "@huggingface/inference";

const client = new InferenceClient(process.env.HF_TOKEN);

const chatCompletion = await client.chatCompletion({
  model: "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
  messages: [
    {
      role: "user",
      content: "How many 'G's in 'huggingface'?",
    },
  ],
});

console.log(chatCompletion.choices[0].message);
```

**Option: openai**

If you're already using OpenAI's JavaScript client, then you need a **drop-in OpenAI replacement**. Just swap-out the base URL to instantly access hundreds of additional open-weights models through our provider network.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```javascript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "https://router.huggingface.co/v1",
  apiKey: REDACTED,
});

const completion = await client.chat.completions.create({
  model: "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
  messages: [
    {
      role: "user",
      content: "How many 'G's in 'huggingface'?",
    },
  ],
});

console.log(completion.choices[0].message.content);
```

**Option: fetch**

For lightweight applications or custom implementations, use our REST API directly with standard fetch.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```js
import fetch from "node-fetch";

const response = await fetch(
  "https://router.huggingface.co/v1/chat/completions",
  {
    method: "POST",
    headers: {
      Authorization: `Bearer ${process.env.HF_TOKEN}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
      messages: [
        {
          role: "user",
          content: "How many 'G's in 'huggingface'?",
        },
      ],
    }),
  }
);
console.log(await response.json());
```

#### HTTP / cURL

For testing, debugging, or integrating with any HTTP client, here's the raw REST API format.

The [default routing](./routing#default-routing) balances price, speed and reliability across the providers serving the model.

You can change the provider selection policy by appending a policy suffix to the model id: `:fastest` for the highest throughput, or `:cheapest` for the lowest price. For example, `deepseek-ai/DeepSeek-V4.1-Flash:cheapest`.

You can also select the provider of your choice by appending the provider name to the model id (e.g. `"deepseek-ai/DeepSeek-V4.1-Flash:novita"`).

```bash
curl https://router.huggingface.co/v1/chat/completions \
    -H "Authorization: Bearer $HF_TOKEN" \
    -H 'Content-Type: application/json' \
    -d '{
        "messages": [
            {
                "role": "user",
                "content": "How many G in huggingface?"
            }
        ],
        "model": "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
        "stream": false
    }'
```

### Quick Start - Text-to-Image Generation

Let's explore how to generate images from text prompts using Inference Providers. We'll use [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev), a state-of-the-art diffusion model that produces highly detailed, photorealistic images.

#### Python

Use the `huggingface_hub` library for the simplest image generation experience with automatic provider selection:

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient(api_key=os.environ["HF_TOKEN"])

image = client.text_to_image(
    prompt="A serene lake surrounded by mountains at sunset, photorealistic style",
    model="black-forest-labs/FLUX.1-dev"
)

# Save the generated image
image.save("generated_image.png")
```

#### JavaScript

Use our JavaScript SDK for streamlined image generation with TypeScript support:

```js
import { InferenceClient } from "@huggingface/inference";
import fs from "fs";

const client = new InferenceClient(process.env.HF_TOKEN);

const imageBlob = await client.textToImage({
  model: "black-forest-labs/FLUX.1-dev",
  inputs:
    "A serene lake surrounded by mountains at sunset, photorealistic style",
});

// Save the image
const buffer = Buffer.from(await imageBlob.arrayBuffer());
fs.writeFileSync("generated_image.png", buffer);
```

## Provider Selection

The Inference Providers API acts as a unified proxy layer that sits between your application and multiple AI providers. Understanding how provider selection works is crucial for optimizing performance, cost, and reliability in your applications.

### API as a Proxy Service

When using Inference Providers, your requests go through Hugging Face's proxy infrastructure, which provides several key benefits:

- **Unified Authentication & Billing**: Use a single Hugging Face token for all providers
- **Automatic Failover**: When using automatic provider selection (`provider="auto"`), requests are automatically retried on another provider serving the model if one fails
- **Consistent Interface through client libraries**: When using our client libraries, the same request format works across different providers

Because the API acts as a proxy, the exact HTTP request may vary between providers as each provider has their own API requirements and response formats. **When using our official client libraries** (JavaScript or Python), these provider-specific differences are handled automatically whether you use `provider="auto"` or specify a particular provider.

### Client-Side Provider Selection (Inference Clients)

When using the Hugging Face inference clients (JavaScript or Python), you can explicitly specify a provider or let the system choose automatically. The client then formats the HTTP request to match the selected provider's API requirements.

**Option: javascript**

```javascript
import { InferenceClient } from "@huggingface/inference";

const client = new InferenceClient(process.env.HF_TOKEN);

// Explicit provider selection
await client.chatCompletion({
  model: "deepseek-ai/DeepSeek-R1",
  provider: "novita", // Specific provider
  messages: [{ role: "user", content: "Hello!" }],
});

// Automatic provider selection (default: "auto")
await client.chatCompletion({
  model: "deepseek-ai/DeepSeek-R1",
  // Defaults to "auto" selection of the provider
  // provider="auto",
  messages: [{ role: "user", content: "Hello!" }],
});
```

**Option: python**

```python
import os
from huggingface_hub import InferenceClient

client = InferenceClient(token=os.environ["HF_TOKEN"])

# Explicit provider selection
result = client.chat_completion(
    model="deepseek-ai/DeepSeek-R1",
    provider="novita",  # Specific provider
    messages=[{"role": "user", "content": "Hello!"}],
)

# Automatic provider selection (default: "auto")
result = client.chat_completion(
    model="deepseek-ai/DeepSeek-R1",
    # Defaults to "auto" selection of the provider
    # provider="auto",
    messages=[{"role": "user", "content": "Hello!"}],
)
```

**Provider Selection Policy:**

- `provider: "auto"` (default): [Default routing](./routing#default-routing), which balances price, speed and reliability.
- `provider: "specific-provider"`: Forces use of a specific provider (e.g., "together", "replicate", "fal-ai", ...).

### Alternative: OpenAI-Compatible Endpoints

If you prefer to work with familiar OpenAI APIs or want to migrate existing chat completion code with minimal changes, we offer a drop-in compatible endpoint that handles all provider selection automatically on the server side.

By default, the provider is picked with the [default routing](./routing#default-routing), which balances price, speed and reliability.
You can change that policy by adding a suffix to the model name:

- `:fastest` selects the provider with the highest throughput
- `:cheapest` selects the most cost-efficient provider for the model

**Note**: Speech to text, text to speech and embeddings have OpenAI-compatible endpoints too, see [Speech and embeddings](./routing#speech-and-embeddings). For other tasks like text-to-image, use the Hugging Face inference clients shown above.

**Option: javascript**

```javascript
import { OpenAI } from "openai";

const client = new OpenAI({
  baseURL: "https://router.huggingface.co/v1",
  apiKey: REDACTED,
});

const completion = await client.chat.completions.create({
  model: "deepseek-ai/DeepSeek-R1:fastest",
  messages: [{ role: "user", content: "Hello!" }],
});
```

**Option: python**

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-R1:fastest",
    messages=[{"role": "user", "content": "Hello!"}],
)

print(completion.choices[0].message.content)
```

This endpoint can also be requested through direct HTTP access, making it suitable for integration with various HTTP clients and applications that need to interact with the chat completion service directly.

```bash
curl https://router.huggingface.co/v1/chat/completions \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ai/DeepSeek-R1:fastest",
    "messages": [
      {
        "role": "user",
        "content": "Hello!"
      }
    ]
  }'
```

**Key Features:**

- **Server-Side Provider Selection**: The server picks the provider with the [default routing](./routing#default-routing)
- **Model Listing**: GET `/v1/models` returns available models across all providers, including per-provider pricing (with prompt caching prices), context length, max output tokens, supported parameters, latency, and throughput, as well as reasoning options, when available
- **OpenAI SDK Compatibility**: Works with existing OpenAI client libraries
- **Chat, Speech and Embeddings**: Other tasks need the inference clients

### Choosing the Right Approach

**Use Inference Clients when:**

- You need support for all task types (text-to-image, speech, embeddings, etc.)
- You want explicit control over provider selection
- You're building applications that use multiple AI tasks

**Use OpenAI-Compatible Endpoint when:**

- You're doing chat, speech or embeddings
- You want to migrate existing OpenAI-based code with minimal changes
- You prefer server-side provider management

**Use Direct HTTP when:**

- You're implementing custom request logic
- You need fine-grained control over the request/response cycle
- You're working in environments without available client libraries

## Next Steps

Now that you understand the basics, explore these resources to make the most of Inference Providers:

- **[Announcement Blog Post](https://huggingface.co/blog/inference-providers)**: Learn more about the launch of Inference Providers
- **[Pricing and Billing](./pricing)**: Understand costs and billing of Inference Providers
- **[Hub Integration](./hub-integration)**: Learn how Inference Providers are integrated with the Hugging Face Hub
- **[Hub API](./hub-api)**: Advanced API features and configuration
- **[API Reference](./tasks/index)**: Complete parameter documentation for all supported tasks

### Pricing and Billing
https://huggingface.co/docs/inference-providers/pricing.md
