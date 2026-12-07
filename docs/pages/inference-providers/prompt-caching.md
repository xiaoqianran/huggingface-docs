# Prompt Caching

Agents resend the same long prompt on every turn: the system prompt, the tools and the conversation so far. Many providers cache that repeated prefix, so cached input tokens are faster and usually cheaper.

## How it works

Caching is automatic: there is nothing to turn on. The response tells you how many input tokens came from the cache:

```json
"usage": {
  "prompt_tokens": 12000,
  "completion_tokens": 300,
  "prompt_tokens_details": { "cached_tokens": 11500 }
}
```

## Keep a conversation on one provider

A provider's cache only helps if the next turn goes to the same provider. Send a stable UUID per conversation in the `X-HF-Session-Id` header, and the router keeps it on the same provider. Other values are ignored.

```bash
curl https://router.huggingface.co/v1/chat/completions \
    -H "Authorization: Bearer $HF_TOKEN" \
    -H "X-HF-Session-Id: 3f8c2a1e-6b4d-4e2a-9c1f-7d5b0e8a4c21" \
    -H "Content-Type: application/json" \
    -d '{ "model": "deepseek-ai/DeepSeek-V4.1-Flash", "messages": [...] }'
```

The Hugging Face [Python](https://huggingface.co/docs/huggingface_hub/guides/inference) and [JS](https://huggingface.co/docs/huggingface.js/inference/README) clients handle caching for you automatically, no action or configuration needed.

## Tips

- Put what doesn't change first (system prompt, tools), and what changes last.
- Avoid timestamps or random ids at the top of the system prompt: they break the cache on every turn.

### Embeddings
https://huggingface.co/docs/inference-providers/guides/embeddings.md

# Embeddings

Embedding models convert text into a list of numbers, called a vector. Texts with similar meaning get vectors that are close together. Use embeddings to search documents by meaning, to compare sentences, to group similar items, or as the retrieval step of a RAG app.

> [!TIP]
> This guide assumes you have a Hugging Face account and access token. You can create a free account at [huggingface.co](https://huggingface.co) and get your token from your [settings page](https://huggingface.co/settings/tokens).

## Prerequisites

- Inference Providers credits: included monthly with PRO, Team and Enterprise, or [purchased](../pricing).
- A fine-grained [Hugging Face token](https://huggingface.co/settings/tokens) with "Make calls to Inference Providers" permission stored in `HF_TOKEN`.

## Create an embedding

Send one or more texts and receive one vector per text.

**Option: python**

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.getenv("HF_TOKEN"),
)

response = client.embeddings.create(
    model="Qwen/Qwen3-Embedding-8B",
    input=["How do I reset my password?", "Steps to recover account access"],
)

vectors = [item.embedding for item in response.data]
print(len(vectors), len(vectors[0]))
```

**Option: typescript**

```ts
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "https://router.huggingface.co/v1",
  apiKey: REDACTED,
});

const response = await client.embeddings.create({
  model: "Qwen/Qwen3-Embedding-8B",
  input: ["How do I reset my password?", "Steps to recover account access"],
});

const vectors = response.data.map((item) => item.embedding);
console.log(vectors.length, vectors[0].length);
```

**Option: curl**

```bash
curl https://router.huggingface.co/v1/embeddings \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-Embedding-8B",
    "input": ["How do I reset my password?", "Steps to recover account access"]
  }'
```

## Compare two texts

Embeddings are usually compared with cosine similarity. A score near 1 means the texts are close in meaning.

```python
import math

def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)

score = cosine_similarity(vectors[0], vectors[1])
print(f"Similarity: {score:.3f}")
```

## Search documents

Embed your documents once and store the vectors. For each query, embed the query and rank the documents by similarity.

```python
documents = [
    "To change your password, open Settings and choose Security.",
    "Our office is closed on public holidays.",
    "If you forget your login, use the account recovery link.",
]

doc_vectors = [item.embedding for item in client.embeddings.create(
    model="Qwen/Qwen3-Embedding-8B", input=documents
).data]

query_vector = client.embeddings.create(
    model="Qwen/Qwen3-Embedding-8B", input=["I cannot log in"]
).data[0].embedding

ranked = sorted(
    zip(documents, doc_vectors),
    key=lambda pair: cosine_similarity(query_vector, pair[1]),
    reverse=True,
)
print(ranked[0][0])
```

For large collections, store the vectors in a vector database instead of comparing in memory.

## Choosing a model

Find the list of currently supported models [here](https://huggingface.co/models?pipeline_tag=feature-extraction&inference_provider=all&sort=trending).

Models differ in size, language coverage, and input length. For example, a large multilingual model gives higher quality, while a small English model is faster and cheaper. Compare the model cards in the list above to pick one.

## Tips and limitations

- **Use the same model for indexing and querying.** Vectors from different models cannot be compared.
- **Keep the same model version.** Changing the model means re-embedding all stored documents.
- **Mind the input length.** Very long texts may be truncated. Split long documents into passages before embedding.
- **Batch your inputs.** Send several texts in one request to reduce overhead.
- **Check the model card for prompts.** Some models expect a query prefix or an instruction for queries and documents.

## Using the API

For the OpenAI-compatible embeddings endpoint and how to pin a provider, see [Speech and embeddings](../routing#speech-and-embeddings).

### Text to Image
https://huggingface.co/docs/inference-providers/tasks/text-to-image.md

## Text to Image

Generate an image based on a given text prompt.

> [!TIP]
> For more details about the `text-to-image` task, check out its [dedicated page](https://huggingface.co/tasks/text-to-image)! You will find examples and related materials.

### Recommended models

- [black-forest-labs/FLUX.1-Krea-dev](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev): One of the most powerful image generation models that can generate realistic outputs.
- [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image): A powerful image generation model.
- [ByteDance/Hyper-SD](https://huggingface.co/ByteDance/Hyper-SD): A powerful text-to-image model.

Explore all available models and find the one that suits you best [here](https://huggingface.co/models?inference=warm&pipeline_tag=text-to-image&sort=trending), or from the terminal with the [`hf` CLI](https://huggingface.co/docs/huggingface_hub/package_reference/cli#hf-models-list):

```bash
hf models ls --warm --pipeline-tag text-to-image --sort trending_score
```

### Using the API

### API specification

#### Request

| Headers |   |    |
| :--- | :--- | :--- |
| **authorization** | _string_ | Authentication header in the form `'Bearer hf_****'` when `hf_****` is a personal user access token with "Inference Providers" permission. You can generate one from [your settings page](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained). |

| Payload |  |  |
| :--- | :--- | :--- |
| **inputs*** | _string_ | The input text data (sometimes called "prompt") |
| **parameters** | _object_ |  |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;guidance_scale** | _number_ | A higher guidance scale value encourages the model to generate images closely linked to the text prompt, but values too high may cause saturation and other artifacts. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;negative_prompt** | _string_ | One prompt to guide what NOT to include in image generation. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;num_inference_steps** | _integer_ | The number of denoising steps. More denoising steps usually lead to a higher quality image at the expense of slower inference. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;width** | _integer_ | The width in pixels of the output image |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;height** | _integer_ | The height in pixels of the output image |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;scheduler** | _string_ | Override the scheduler with a compatible one. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;seed** | _integer_ | Seed for the random number generator. |

#### Response

| Body |  |  |
| :--- | :--- | :--- |
| **image** | _unknown_ | The generated image returned as raw bytes in the payload. |

### Text to Video
https://huggingface.co/docs/inference-providers/tasks/text-to-video.md

## Text to Video

Generate a video based on a given text prompt.

> [!TIP]
> For more details about the `text-to-video` task, check out its [dedicated page](https://huggingface.co/tasks/text-to-video)! You will find examples and related materials.

### Recommended models

- [tencent/HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo): A strong model for consistent video generation.
- [Lightricks/LTX-Video-0.9.8-13B-distilled](https://huggingface.co/Lightricks/LTX-Video-0.9.8-13B-distilled): Very fast model for video generation.

Explore all available models and find the one that suits you best [here](https://huggingface.co/models?inference=warm&pipeline_tag=text-to-video&sort=trending), or from the terminal with the [`hf` CLI](https://huggingface.co/docs/huggingface_hub/package_reference/cli#hf-models-list):

```bash
hf models ls --warm --pipeline-tag text-to-video --sort trending_score
```

### Using the API

### API specification

#### Request

| Headers |   |    |
| :--- | :--- | :--- |
| **authorization** | _string_ | Authentication header in the form `'Bearer hf_****'` when `hf_****` is a personal user access token with "Inference Providers" permission. You can generate one from [your settings page](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained). |

| Payload |  |  |
| :--- | :--- | :--- |
| **inputs*** | _string_ | The input text data (sometimes called "prompt") |
| **parameters** | _object_ |  |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;num_frames** | _number_ | The num_frames parameter determines how many video frames are generated. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;guidance_scale** | _number_ | A higher guidance scale value encourages the model to generate videos closely linked to the text prompt, but values too high may cause saturation and other artifacts. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;negative_prompt** | _string[]_ | One or several prompt to guide what NOT to include in video generation. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;num_inference_steps** | _integer_ | The number of denoising steps. More denoising steps usually lead to a higher quality video at the expense of slower inference. |
| **&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;seed** | _integer_ | Seed for the random number generator. |

#### Response

| Body |  |  |
| :--- | :--- | :--- |
| **video** | _unknown_ | The generated video returned as raw bytes in the payload. |

### Speech to Text
https://huggingface.co/docs/inference-providers/guides/speech-to-text.md
