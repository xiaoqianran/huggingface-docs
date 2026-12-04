# Routing and Providers

Every request goes through the Hugging Face router, which handles authentication and billing. For language models, OpenRouter picks a provider serving the model and retries on another one if it fails.

## Default routing

Without a suffix, chat requests use [OpenRouter's default routing](https://openrouter.ai/blog/announcements/how-we-rebuilt-provider-routing/). For each request, it compares the cost of a good answer from each provider serving the model:

- **Effective price**: what the provider actually charges, with its real cache hit rate and the model's usual mix of input and output tokens, not just the list price.
- **Speed**: throughput and time to first token, so a faster provider can win the request even at a higher price.
- **Reliability**: how often the provider fails, returns malformed tool calls, or turns requests away because it's out of capacity.

The measures are updated in real time: when a provider slows down or fails, requests move away from it until it recovers.

## Pick a policy with a suffix

Append a suffix to the model id. It works in every client, including tools that only let you set a model name.

| Model id | Routes to |
| --- | --- |
| `deepseek-ai/DeepSeek-V4.1-Flash` | [Default routing](#default-routing): the best mix of price, speed and reliability |
| `deepseek-ai/DeepSeek-V4.1-Flash:fastest` | Highest throughput, in tokens per second |
| `deepseek-ai/DeepSeek-V4.1-Flash:cheapest` | Lowest price |
| `deepseek-ai/DeepSeek-V4.1-Flash:novita` | Only Novita, or an error if it doesn't serve the model. Each provider's suffix is listed in [Providers](./providers) |

## Turn providers on and off

In your [Inference Providers settings](https://hf.co/settings/inference-providers), you can turn off the providers you don't want. The router never sends your requests to them, and pinning one with a suffix returns an error. Requests [billed to an organization](./pricing#billing-for-team-and-enterprise-organizations) follow the organization's settings instead of yours.

## Failover

If a provider fails, OpenRouter retries the request on another provider serving the model. A pinned provider (`:novita`) is never replaced.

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

In your [Inference Providers settings](https://huggingface.co/settings/inference-providers), you can turn off any provider you don't want to use. The router never sends your requests to a provider you turned off, and pinning it with a suffix returns an error.

## Organization Settings

Similar settings can be found in your Organization settings. They apply to every request [billed to the organization](./pricing#billing-for-team-and-enterprise-organizations), instead of the member's own settings. Additionally, you can see a graph of your team member's usage over time, helpful to centralize usage billing at the team level.

### Security
https://huggingface.co/docs/inference-providers/security.md
