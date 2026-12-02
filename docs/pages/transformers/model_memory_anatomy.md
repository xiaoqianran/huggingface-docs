# GPU memory usage

Training a 4B parameter model in mixed precision on a batch size of 16 requires roughly 85GB of GPU memory. Understanding what occupies GPU memory and the compute operations that occur during training help identify where you can reduce your memory usage.

```text
┌─────────────────────────── TENSORS ──────────────────────────────────┐
│                                                                      │
│  MODEL WEIGHTS       ████████████████████████  6 bytes/param         │
│  (mixed precision)   ├── fp16 copy (2B) — forward/backward pass      │
│                      └── fp32 copy (4B) — stable weight updates      │
│                                                                      │
│  OPTIMIZER STATES    ████████████████████████████████  8 bytes/param │
│  (Adam)              ├── fp32 momentum  (4B)                         │
│                      └── fp32 variance  (4B)                         │
│                      ↳ quantized Adam (bitsandbytes) → 2 bytes/param │
│                                                                      │
│  GRADIENTS           ████████████████  4 bytes/param  (fp32)         │
│                      └── computed in backward pass, per parameter    │
│                                                                      │
│  ACTIVATIONS         ████ varies — batch × seq_len × depth × hidden  │
│  (forward cache)     └── cached for backward; can OOM even if model  │
│                          fits (long seqs / large batches)            │
│                          bf16/fp16 if using mixed precision          │
│                                                                      │
│  TEMPORARY TENSORS   ▓ short-lived (softmax, matmul scratch)         │
│                      └── peak spikes can cause OOM                   │
│                                                                      │
│  OTHER OVERHEAD      ▒ beam search caches, large embedding tables    │
└──────────────────────────────────────────────────────────────────────┘
```

GPU memory holds two categories of things: stored tensors and the ops that process them.

## Tensors

Training requires and produces many tensor types that need to be stored.

- Model weights are stored on the GPU. In mixed precision training, two copies of the weights are required - one in fp16 for the forward/backward pass and one in fp32 as the "main copy" for stable weight updates. This equates to 6 bytes per parameter.

- Optimizer states such as Adam store two extra tensors per parameter, the momentum and variance, which are both in fp32. That's an additional 8 bytes per parameter.

    You could use a different optimizer like a quantized version of Adam from [bitsandbytes](https://huggingface.co/docs/bitsandbytes/main/en/index) to compress it to 2 bytes per parameter.

- Gradient tensors are computed for each parameter in the backward pass. This is kept in fp32 so that's 4 bytes per parameter.

- Forward activations are computed in the forward pass and cached for the backward pass to compute the gradients. These activations vary in size with batch size, sequence length, model depth, and hidden size. This is why batch size or sequence length can exhaust GPU memory even if the model itself fits.

- Temporary tensors are created by ops like softmax and matrix multiplications and released after each op. If the peak of a single op is very intensive, it can create a temporary spike that causes you to run out of memory.

- Some features add their own overhead. For example, beam search maintains multiple outputs, and embedding tables for large vocabularies can be very large.

## Ops

There are three main types of training ops.

- Matrix multiplications (matmuls) are the main op type, covering linear layers, QKV projections, attention output projections, and FFN layers. The main memory hogs are the attention score matrices which grow with the square of the sequence length. This is why long sequences are so expensive and different [attention backends](./attention_interface) exist to avoid materializing the full matrix in memory.

- Reduction ops, like softmax and layer norm, read a full tensor, compute a statistic across a dimension, and then read the tensor again to apply it. This requires accessing memory multiple times per operation.

- Element-wise ops, like activations and dropout, apply a function to each element independently and their memory usage is proportional to tensor size.

## Next steps

- See the [Gradient accumulation](./grad_accumulation) guide to learn how to simulate training on a larger effective batch size without running out of GPU memory.
- See the [Gradient checkpointing](./grad_checkpointing) guide to learn how to reduce memory usage by only storing some intermediate activations.
- See the [Mixed precision training](./mixed_precision_training) guide to learn how to use lower precision data types to reduce memory and speed up training.
- See the [Kernels](./kernels) guide to learn how to speed up training with custom fused kernels.

### Transformers
https://huggingface.co/docs/transformers/v5.25.0/index.md

# Transformers

    

Transformers is the model-definition framework for machine learning models in text, computer vision, audio, video, and multimodal tasks. It defines each model once, in PyTorch, and you use that definition for both inference and training.

Training frameworks, inference engines, and local runtimes build on that definition instead of writing their own. Transformers adds new architectures as they're released and matches each one to its original results, so those tools get each new model as soon as it's added.

  
    
      
        
        
      
    
    
    
      Unsloth
      Fine-tune with less memory. Unsloth trains LLMs in 4-bit, 8-bit, and 16-bit precision with custom kernels.
    
  
  
    
      
        
        
      
    
    
    
      vLLM
      Serve LLMs at scale. vLLM batches requests continuously and keeps KV cache memory compact with PagedAttention.
    
  
  
    
      
        
        
      
    
    
    
      SGLang
      Serve LLMs with low latency. SGLang is a high-throughput inference engine with a frontend language for agentic workflows.
    
  
  
    
      
        
        
      
    
    
    
      llama.cpp
      Run LLMs locally without Python. llama.cpp is a C/C++ inference engine that runs quantized models in the GGUF format.
    
  

Transformers standardizes how every model is written, so hundreds of architectures share one structure. Each model is one file that reads from top to bottom and stays simple without giving up performance. An improvement made once reaches every architecture, so if you find one, [contribute it](./contributing).

Transformers is designed to be read and modified by humans and coding agents alike. To swap how a model computes, register your own attention or experts function, or load an optimized kernel from the Hub, and the model uses it without edits to its code.

## Try a model

Install Transformers with PyTorch. See the [Installation](./installation) guide for other setups.

```bash
uv pip install "transformers[torch]"
```

Create a [Pipeline](/docs/transformers/v5.25.0/en/main_classes/pipelines#transformers.Pipeline) with a chat model from the [Hugging Face Hub](https://huggingface.co/models?library=transformers&sort=trending) and pass it a message.

```py
from transformers import pipeline

pipe = pipeline(task="text-generation", model="Qwen/Qwen3-0.6B")
messages = [
    {"role": "user", "content": "What's the secret to baking a really good cake? Answer in one sentence."},
]
output = pipe(messages, tokenizer_encode_kwargs={"enable_thinking": False})
print(output[0]["generated_text"][-1]["content"])
# The secret to baking a really good cake is combining the perfect balance of ingredients, technique, and a warm, loving atmosphere.
```

The [Quickstart](./quicktour) covers loading models, running inference on other tasks, and training.

## Set up your coding agent

Copy the prompt below into your coding agent. It has the agent check your installed version, read the docs for that version, and use the current Transformers v5 APIs.

> [!AgentPrompt]
> I'm building with Hugging Face Transformers. Before you write any Transformers code:
> 
> 1. Check the installed version with `python -c "import transformers; print(transformers.__version__)"`. If Transformers isn't installed, install it with `pip install "transformers[torch]"`.
> 2. Read the docs index for that version at https://huggingface.co/docs/transformers/v/llms.txt, for example v5.22.2. For a .dev version, use https://huggingface.co/docs/transformers/main/llms.txt. Add .md to any docs page URL to read it as Markdown. Look up each class and argument there instead of relying on memory.
> 3. If the version is 5.0 or later, read https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md. Don't use APIs from older versions.
> 4. Read the model card of each model you use on the Hugging Face Hub. Many models need specific arguments, like a chat template option or a minimum Transformers version.

## Run inference

Load a pretrained model and run it on text, images, audio, video, or any combination of modalities.

  
    Pipeline
    Preprocess the input, run the model, and postprocess the output for a task with one class.
  
  
    Text generation
    Generate text with LLMs and VLMs, and control the decoding strategy and streaming.
  
  
    Chat with models
    Start a chat in your terminal with transformers chat, or pass a chat history to a pipeline.
  

## Serve models

Serve a model to other applications over HTTP. `transformers serve` is for evaluation, experimentation, and moderate load. For large production deployments, use an inference engine with a Transformers model as the backend.

  
    Serve CLI
    Start a local server compatible with the OpenAI SDK with transformers serve.
  
  
    Continuous batching
    Raise throughput by adding new requests to the batch as other requests finish.
  
  
    Inference engines
    Use a Transformers model as the backend for vLLM or SGLang.
  

## Train models

Fine-tune a pretrained model on your data, on one GPU or many.

  
    Trainer
    Run the training loop with support for mixed precision and torch.compile.
  
  
    PEFT
    Train a small adapter instead of all of a model's weights.
  
  
    FSDP
    Shard a model's parameters across GPUs to train models that don't fit on one.
  
  
    Tensor parallelism
    Split each weight matrix across GPUs so every GPU computes part of each layer.
  
  
    Expert parallelism
    Place the experts of a mixture-of-experts model on different GPUs and route tokens to them.
  

## Use less memory and run faster

Fit a model on your hardware and speed it up.

  
    Quantization
    Store weights in fewer bits so a model needs less memory.
  
  
    Kernels
    Load precompiled operations for your hardware from the Hub.
  
  
    Attention backends
    Switch between attention implementations without changing the model.
  

## Add or change a model

Add a model to Transformers or edit an existing one.

  
    Modular Transformers
    Add a model by inheriting from existing models. A converter generates the standalone file.
  
  
    Model structure rules
    Follow the conventions a checker enforces on every modeling, modular, and configuration file.
  
  
    Writing model tests
    Write a small amount of model-specific test code, and the test mixins generate more than 100 tests from it.

### Apple Silicon
https://huggingface.co/docs/transformers/v5.25.0/apple_silicon.md
