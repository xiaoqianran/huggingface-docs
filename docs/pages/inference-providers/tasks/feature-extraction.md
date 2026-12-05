# Embeddings
embedding = client.embeddings.create(model="Qwen/Qwen3-Embedding-8B", input="Hello from Hugging Face!")
print(embedding.data[0].embedding)
```

## Turn providers on and off

In your [Inference Providers settings](https://hf.co/settings/inference-providers), you can turn off the providers you don't want. The router never sends your requests to them, and pinning one with a suffix returns an error. OpenRouter can also route to providers the settings don't list, all with [Zero Data Retention](https://openrouter.ai/docs/guides/features/zdr): turn off **Other OpenRouter providers** to skip them too. Requests [billed to an organization](./pricing#billing-for-team-and-enterprise-organizations) follow the organization's settings instead of yours.

## Failover

If a provider fails on a chat request, OpenRouter retries it on another provider serving the model. A pinned provider (`:novita`) is never replaced.

### Hub Integration and Settings
https://huggingface.co/docs/inference-providers/hub-integration.md

# Hub Integration

Inference Providers is tightly integrated with the Hugging Face Hub. No matter which provider you use, the usage and billing will be centralized in your Hugging Face account.

## Model search

When listing models on the Hub, you can filter to select models deployed on the inference provider of your choice. For example, to list all models deployed on Fireworks AI infra: https://huggingface.co/models?inference_provider=fireworks-ai.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers/models-filter-by-provider-light.png)

It is also possible to select all or multiple providers and filter their available models: https://huggingface.co/models?inference_provider=all.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers/models-filter-any-provider-light.png)

## Features using Inference Providers

Several Hugging Face features utilize Inference Providers and count towards your monthly credits. The included monthly credits for PRO and Enterprise should cover moderate usage of these features for most users.

### Inference Widgets

Interactive widgets available on model pages (e.g. [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)). This is the entry point to quickly test a model on the Hub: chat with it, compare the providers serving it in the **Providers** tab, and see the best price, speed and uptime in the **Metrics** tab.

![Chatting with a model in the model page widget, then opening its Providers and Metrics tabs](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/blog/inference-providers-openrouter/widget-playground@2x.gif)

### Inference Playground

A comprehensive chat interface supporting various models and providers available at https://huggingface.co/playground.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers/playground-example-light.png)

### Data Studio AI

Converts text to SQL queries on dataset pages (e.g. [open-r1/codeforces-cots](https://huggingface.co/datasets/open-r1/codeforces-cots/viewer)).

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/inference-providers/data-studio-example-light.png)

## User Settings

In your [Inference Providers settings](https://huggingface.co/settings/inference-providers), you can turn off any provider you don't want to use. The router never sends your requests to a provider you turned off, and pinning it with a suffix returns an error. To also skip the providers OpenRouter routes to that aren't listed, turn off **Other OpenRouter providers**.

## Organization Settings

The same settings, including **Other OpenRouter providers**, can be found in your Organization settings. They apply to every request [billed to the organization](./pricing#billing-for-team-and-enterprise-organizations), instead of the member's own settings. Additionally, you can see a graph of your team member's usage over time, helpful to centralize usage billing at the team level.

### Security
https://huggingface.co/docs/inference-providers/security.md
