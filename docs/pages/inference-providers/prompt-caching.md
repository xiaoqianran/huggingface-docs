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

## Available models

Browse all currently supported models on the [Embeddings models page](https://huggingface.co/models?pipeline_tag=feature-extraction&inference_provider=all&sort=trending).

Models differ in size, language coverage, and input length. For example, a large multilingual model gives higher quality, while a small English model is faster and cheaper. Compare the model cards to pick one for your use case.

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

## Tips and limitations

- **Use the same model for indexing and querying.** Vectors from different models cannot be compared.
- **Keep the same model version.** Changing the model means re-embedding all stored documents.
- **Mind the input length.** Very long texts may be truncated. Split long documents into passages before embedding.
- **Batch your inputs.** Send several texts in one request to reduce overhead.
- **Check the model card for prompts.** Some models expect a query prefix or an instruction for queries and documents.

## Using the API

For the OpenAI-compatible embeddings endpoint and how to pin a provider, see [Speech and embeddings](../routing#speech-and-embeddings).

### Text to Image
https://huggingface.co/docs/inference-providers/guides/text-to-image.md
