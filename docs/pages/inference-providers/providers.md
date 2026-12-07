# Providers

Inference Providers sends each request to a provider serving the model. You pay that provider's price with no markup, and you can turn off the providers listed on this page in your [settings](https://huggingface.co/settings/inference-providers).

## Language models

Chat, vision, agent, speech and embedding requests go through [OpenRouter](https://openrouter.ai), which routes each one to a provider serving the model, including the ones below. See [Routing and Providers](./routing) to choose how a provider is picked. To send a request to one provider only, append the suffix shown on its card to the model id, for example `deepseek-ai/DeepSeek-V4.1-Flash:together`.

### Amazon Bedrock

`:amazon-bedrock` · [On the Hub](https://huggingface.co/amazon) · [Privacy policy](https://aws.amazon.com/privacy/)

### Baseten

`:baseten` · [On the Hub](https://huggingface.co/baseten) · [Privacy policy](https://www.baseten.co/privacy-policy)

### Cerebras

`:cerebras` · [On the Hub](https://huggingface.co/cerebras) · [Privacy policy](https://www.cerebras.ai/privacy-policy)

### Cohere

`:cohere` · [On the Hub](https://huggingface.co/CohereLabs) · [Privacy policy](https://cohere.com/privacy)

### CoreWeave

`:coreweave` · [On the Hub](https://huggingface.co/CoreWeave) · [Privacy policy](https://docs.coreweave.com/policies/terms-of-service/privacy-policy)

### DeepInfra

`:deepinfra` · [On the Hub](https://huggingface.co/DeepInfra) · [Privacy policy](https://deepinfra.com/privacy)

### DigitalOcean

`:digitalocean` · [On the Hub](https://huggingface.co/DigitalOceanHF) · [Privacy policy](https://www.digitalocean.com/legal/privacy-policy)

### Featherless AI

`:featherless` · [On the Hub](https://huggingface.co/featherless-ai) · [Privacy policy](https://featherless.ai/privacy)

### Fireworks

`:fireworks` · [On the Hub](https://huggingface.co/fireworks-ai) · [Privacy policy](https://fireworks.ai/privacy-policy)

### Liquid AI

`:liquid` · [On the Hub](https://huggingface.co/LiquidAI) · [Privacy policy](https://www.liquid.ai/privacy-policy)

### Mistral

`:mistral` · [On the Hub](https://huggingface.co/mistralai) · [Privacy policy](https://mistral.ai/terms/#privacy-policy)

### Moonshot AI

`:moonshotai` · [On the Hub](https://huggingface.co/moonshotai) · [Privacy policy](https://platform.moonshot.ai/docs/agreement/userprivacy)

### Nebius

`:nebius` · [On the Hub](https://huggingface.co/nebius) · [Privacy policy](https://docs.nebius.com/legal/studio/privacy/)

### Novita

`:novita` · [On the Hub](https://huggingface.co/novita) · [Privacy policy](https://novita.ai/legal/privacy-policy)

### Parasail

`:parasail` · [On the Hub](https://huggingface.co/parasail-ai) · [Privacy policy](https://www.parasail.io/legal/privacy-policy)

### Perplexity

`:perplexity` · [On the Hub](https://huggingface.co/perplexity-ai) · [Privacy policy](https://www.perplexity.ai/hub/legal/privacy-policy)

### Prime Intellect

`:primeintellect` · [On the Hub](https://huggingface.co/PrimeIntellect)

### Reka

`:reka` · [On the Hub](https://huggingface.co/RekaAI) · [Privacy policy](https://reka.ai/legal/privacy-policy)

### Tencent

`:tencent` · [On the Hub](https://huggingface.co/tencent) · [Privacy policy](https://www.tencentcloud.com/en/document/product/1300/78952)

### Together AI

`:together` · [On the Hub](https://huggingface.co/togethercomputer) · [Privacy policy](https://www.together.ai/privacy)

### Zai

`:z-ai` · [On the Hub](https://huggingface.co/zai-org) · [Privacy policy](https://chat.z.ai/legal-agreement/privacy-policy)

### Which providers serve a language model

A model's page on the Hub lists its providers. To compare their price, speed and context length, use the [models page](https://huggingface.co/inference/models) or `GET https://router.huggingface.co/v1/models` (see [Hub API](./hub-api#list-openai-compatible-models)).

## Image, video, audio, embeddings and more

Image, video, classification, and other non-LLM tasks go to the following providers through the [Hugging Face SDKs](./tasks/index) (speech and embeddings are also available here via `hf-inference`, `fal-ai`, and `replicate`, in addition to the OpenAI-compatible endpoints routed via OpenRouter above). Each link lists the models a provider serves on the Hub. To pick a provider, pass the id shown on its card as `provider`. The list of providers is also available on each model's page.

### fal

`fal-ai` · [Image, video and speech](https://huggingface.co/models?inference_provider=fal-ai&sort=trending) · [On the Hub](https://huggingface.co/fal)

### HF Inference API

`hf-inference` · [Embeddings, classification and other tasks](https://huggingface.co/models?inference_provider=hf-inference&sort=trending) · [On the Hub](https://huggingface.co/hf-inference)

### Replicate

`replicate` · [Image, video and speech](https://huggingface.co/models?inference_provider=replicate&sort=trending) · [On the Hub](https://huggingface.co/replicate)

### WaveSpeed

`wavespeed` · [Image and video](https://huggingface.co/models?inference_provider=wavespeed&sort=trending) · [On the Hub](https://huggingface.co/wavespeed)
