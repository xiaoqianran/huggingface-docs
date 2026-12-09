# TRL - Transformers Reinforcement Learning

> TRL is a full stack library where we provide a set of tools to train transformer language models with methods like Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO), Direct…

Each page below links to its Markdown. The text of every page is in [llms-full.txt](https://huggingface.co/docs/trl/v1.20.0/llms-full.txt) (1.3 MB), and the text of each section in:

- [Getting started](https://huggingface.co/docs/trl/v1.20.0/llms-full/getting-started.txt): 4 pages, 16 KB
- [Conceptual Guides](https://huggingface.co/docs/trl/v1.20.0/llms-full/conceptual-guides.txt): 3 pages, 174 KB
- [Trainers](https://huggingface.co/docs/trl/v1.20.0/llms-full/trainers.txt): 8 pages, 520 KB
- [How-to guides](https://huggingface.co/docs/trl/v1.20.0/llms-full/how-to-guides.txt): 10 pages, 87 KB
- [Integrations](https://huggingface.co/docs/trl/v1.20.0/llms-full/integrations.txt): 9 pages, 120 KB
- [Examples](https://huggingface.co/docs/trl/v1.20.0/llms-full/examples.txt): 3 pages, 46 KB
- [API](https://huggingface.co/docs/trl/v1.20.0/llms-full/api.txt): 5 pages, 47 KB
- [Experimental](https://huggingface.co/docs/trl/v1.20.0/llms-full/experimental.txt): 13 pages, 318 KB

## Getting started

- [TRL](https://huggingface.co/docs/trl/v1.20.0/index.md): TRL is a full stack library where we provide a set of tools to train transformer language models with methods like Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO), Direct…
- [Installation](https://huggingface.co/docs/trl/v1.20.0/installation.md): You can install TRL either from PyPI or from source:
- [Quickstart](https://huggingface.co/docs/trl/v1.20.0/quickstart.md): TRL is a comprehensive library for post-training foundation models using techniques like Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO), Direct Preference Optimization (DPO).
- [Usage Stats Collection](https://huggingface.co/docs/trl/v1.20.0/usage_stats.md): TRL collects anonymous usage statistics to help the maintainers understand which trainers, model architectures, and hardware configurations are used in the wild.

## Conceptual Guides

- [Chat Templates](https://huggingface.co/docs/trl/v1.20.0/chat_templates.md): A chat template is a Jinja2 snippet that formats messages into the string a model was trained on.
- [Dataset Formats](https://huggingface.co/docs/trl/v1.20.0/dataset_formats.md): This guide provides an overview of the dataset formats and types supported by each trainer in TRL.
- [Paper Index](https://huggingface.co/docs/trl/v1.20.0/paper_index.md): Papers relating to the GRPOTrainer.

## Trainers

- [Asynchronous GRPO](https://huggingface.co/docs/trl/v1.20.0/async_grpo_trainer.md): AsyncGRPOTrainer implements the same GRPO algorithm but decouples rollout generation from training.
- [Distillation](https://huggingface.co/docs/trl/v1.20.0/distillation_trainer.md): The Distillation Trainer implements on-policy knowledge distillation as described in On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes by Rishabh Agarwal, Nino…
- [DPO](https://huggingface.co/docs/trl/v1.20.0/dpo_trainer.md): TRL supports the Direct Preference Optimization (DPO) Trainer for training language models, as described in the paper Direct Preference Optimization: Your Language Model is Secretly a Reward Model by…
- [GRPO](https://huggingface.co/docs/trl/v1.20.0/grpo_trainer.md): TRL supports the GRPO Trainer for training language models, as described in the paper DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models by Zhihong Shao, Peiyi Wang…
- [KTO](https://huggingface.co/docs/trl/v1.20.0/kto_trainer.md): TRL supports the Kahneman-Tversky Optimization (KTO) Trainer for training language models, as described in the paper KTO: Model Alignment as Prospect Theoretic Optimization by Kawin Ethayarajh…
- [Reward](https://huggingface.co/docs/trl/v1.20.0/reward_trainer.md): TRL supports the Outcome-supervised Reward Modeling (ORM) Trainer for training reward models.
- [RLOO](https://huggingface.co/docs/trl/v1.20.0/rloo_trainer.md): TRL supports the RLOO Trainer for training language models, as described in the paper Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs by Arash…
- [SFT](https://huggingface.co/docs/trl/v1.20.0/sft_trainer.md): TRL supports the Supervised Fine-Tuning (SFT) Trainer for training language models.

## How-to guides

- [Command Line Interface (CLI)](https://huggingface.co/docs/trl/v1.20.0/clis.md): TRL provides a powerful command-line interface (CLI) to fine-tune large language models (LLMs) using methods like Supervised Fine-Tuning (SFT), Direct Preference Optimization (DPO), and more.
- [Training using Jobs](https://huggingface.co/docs/trl/v1.20.0/jobs_training.md): Hugging Face Jobs runs your training on Hugging Face GPUs.
- [Customizing the Training](https://huggingface.co/docs/trl/v1.20.0/customization.md): TRL is designed with modularity in mind so that users are able to efficiently customize the training loop for their needs.
- [Reducing Memory Usage](https://huggingface.co/docs/trl/v1.20.0/reducing_memory_usage.md): Training workflows can often be optimized to reduce memory consumption, and TRL provides several built-in features to help achieve this.
- [Speeding Up Training](https://huggingface.co/docs/trl/v1.20.0/speeding_up_training.md): This guide covers various methods to accelerate training in TRL.
- [Distributing Training](https://huggingface.co/docs/trl/v1.20.0/distributing_training.md): The trainers in TRL are launched with torchrun, PyTorch's distributed launcher.
- [Training on AWS Trainium](https://huggingface.co/docs/trl/v1.20.0/aws_trainium.md): AWS Trainium runs PyTorch natively through the `torch-neuronx` package, which registers the `neuron` device.
- [Training on AMD GPUs](https://huggingface.co/docs/trl/v1.20.0/amd_gpus.md): TRL trainers run on AMD Instinct GPUs without code changes.
- [Training Beyond 1M Tokens](https://huggingface.co/docs/trl/v1.20.0/long_context_training.md): An agent is capable of working on a task for hours: reading files, running commands, and carrying every turn of the session forward.
- [Using Trained Models](https://huggingface.co/docs/trl/v1.20.0/use_model.md): Once you have trained a model using either the SFTTrainer or DPOTrainer, you will have a fine-tuned model that can be used for text generation.

## Integrations

- [DeepSpeed](https://huggingface.co/docs/trl/v1.20.0/deepspeed_integration.md): TRL supports training with DeepSpeed, a library that implements advanced training optimization techniques.
- [Kernels Hub](https://huggingface.co/docs/trl/v1.20.0/kernels_hub.md): The `kernels` library allows optimized compute kernels to be loaded directly from the Hub.
- [OpenEnv](https://huggingface.co/docs/trl/v1.20.0/openenv.md): OpenEnv is an open-source framework for defining, deploying, and interacting with environments in reinforcement learning (RL) and agentic workflows.
- [OpenReward](https://huggingface.co/docs/trl/v1.20.0/openreward.md): OpenReward is an open ecosystem for RL environments built on the Open Reward Standard (ORS) — a public, language-agnostic HTTP/SSE protocol for how an environment exposes its tasks, tools, sessions…
- [PEFT](https://huggingface.co/docs/trl/v1.20.0/peft_integration.md): TRL supports PEFT (Parameter-Efficient Fine-Tuning) methods for memory-efficient model training.
- [RapidFire AI](https://huggingface.co/docs/trl/v1.20.0/rapidfire_integration.md): RapidFire AI is an open-source experiment execution framework that integrates with TRL to turn "train one configuration at a time" into real-time, side-by-side comparison of many configurations on…
- [Trackio](https://huggingface.co/docs/trl/v1.20.0/trackio_integration.md): Trackio is a lightweight, free experiment tracking library built on top of 🤗 Datasets and 🤗 Spaces.
- [Unsloth](https://huggingface.co/docs/trl/v1.20.0/unsloth_integration.md): Unsloth is an open‑source framework for fine‑tuning and reinforcement learning that trains LLMs (like Llama, OpenAI gpt-oss, Mistral, Gemma, DeepSeek, and more) up to 2× faster with up to 80% less…
- [vLLM](https://huggingface.co/docs/trl/v1.20.0/vllm_integration.md): This document will guide you through the process of using vLLM with TRL for faster generation in online methods like GRPO and Online DPO.

## Examples

- [Example Overview](https://huggingface.co/docs/trl/v1.20.0/example_overview.md): The `examples/` directory contains a collection of self-contained examples that demonstrate how to use the TRL library for various applications.
- [Community Tutorials](https://huggingface.co/docs/trl/v1.20.0/community_tutorials.md): Community tutorials are made by active members of the Hugging Face community who want to share their knowledge and expertise with others.
- [LoRA Without Regret](https://huggingface.co/docs/trl/v1.20.0/lora_without_regret.md): Recent research from the team at Thinking Machines Lab (Schulman et al., 2025) shows that LoRA can match full fine-tuning performance when configured correctly, while using only ~67% of the compute.

## API

- [Callbacks](https://huggingface.co/docs/trl/v1.20.0/callbacks.md): A TrainerCallback that displays the progress of training or evaluation using Rich.
- [Reward Functions](https://huggingface.co/docs/trl/v1.20.0/rewards.md): This module contains some useful reward functions, primarily intended for use with the GRPOTrainer and RLOOTrainer.

### Utilities

- [Chat Template Utilities](https://huggingface.co/docs/trl/v1.20.0/chat_template_utils.md): For an overview of the chat templates bundled with TRL and the rationale behind the training patches, see Chat Templates.
- [Data Utilities](https://huggingface.co/docs/trl/v1.20.0/data_utils.md): Parameters:
- [Script Utilities](https://huggingface.co/docs/trl/v1.20.0/script_utils.md): Parameters:

## Experimental

- [Experimental Overview](https://huggingface.co/docs/trl/v1.20.0/experimental_overview.md): This directory contains a minimal, clearly separated space for fast iteration on new ideas.
- [Async Distillation](https://huggingface.co/docs/trl/v1.20.0/async_distillation_trainer.md): experimental.async_distillation.AsyncDistillationTrainer is the async counterpart to DistillationTrainer, architected like AsyncGRPOTrainer: a background rollout worker generates the student's own…
- [BEMA for Reference Model](https://huggingface.co/docs/trl/v1.20.0/bema_for_reference_model.md): This feature implements the BEMA algorithm to update the reference model during DPO training.
- [CPO](https://huggingface.co/docs/trl/v1.20.0/cpo_trainer.md): Contrastive Preference Optimization (CPO) as introduced in the paper Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation by Haoran Xu, Amr Sharaf…
- [GKD](https://huggingface.co/docs/trl/v1.20.0/gkd_trainer.md): Generalized Knowledge Distillation (GKD) was proposed in On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes by Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr…
- [GMPO](https://huggingface.co/docs/trl/v1.20.0/gmpo.md): In the paper Geometric-Mean Policy Optimization, the authors propose a GRPO variant that maximizes the geometric mean of the token-level importance ratios instead of the arithmetic mean.
- [GOLD](https://huggingface.co/docs/trl/v1.20.0/gold_trainer.md): General Online Logit Distillation (GOLD) is an extension of Universal Logit Distillation (ULD) that supports student/teacher pairs with different tokenizers.
- [IW-OPD](https://huggingface.co/docs/trl/v1.20.0/iw_opd_trainer.md): In the paper On the Position Bias of On-Policy Distillation, the authors introduce Importance-Weighted On-Policy Distillation (IW-OPD).
- [MergeModelCallback](https://huggingface.co/docs/trl/v1.20.0/merge_model_callback.md): Parameters:
- [Online DPO](https://huggingface.co/docs/trl/v1.20.0/online_dpo_trainer.md): Online DPO was proposed in Direct Language Model Alignment from Online AI Feedback by Shangmin Guo, Biao Zhang, Tianlin Liu, Tianqi Liu, Misha Khalman, Felipe Llinares, Alexandre Rame, Thomas…
- [ORPO](https://huggingface.co/docs/trl/v1.20.0/orpo_trainer.md): Odds Ratio Preference Optimization (ORPO) was introduced in ORPO: Monolithic Preference Optimization without Reference Model by Jiwoo Hong, Noah Lee, and James Thorne.
- [SDFT](https://huggingface.co/docs/trl/v1.20.0/sdft_trainer.md): Self-Distilled Fine-Tuning (SDFT) is described in the paper Self-Distillation Enables Continual Learning by Idan Shenfeld, Mehul Damani, Jonas Hübotter, and Pulkit Agrawal.
- [SDPO](https://huggingface.co/docs/trl/v1.20.0/sdpo_trainer.md): Self-Distillation Policy Optimization (SDPO) was introduced in Reinforcement Learning via Self-Distillation by Jonas Hübotter, Frederike Lübeck, Lejs Behric, Anton Baumann, Marco Bagatella, Daniel…

### TRL
https://huggingface.co/docs/trl/v1.20.0/index.md

# TRL - Transformers Reinforcement Learning

TRL is a full stack library where we provide a set of tools to train transformer language models with methods like Supervised Fine-Tuning (SFT), Group Relative Policy Optimization (GRPO), Direct Preference Optimization (DPO), Reward Modeling, and more.
The library is integrated with 🤗 [transformers](https://github.com/huggingface/transformers).

## 🎉 What's new

**⚡ AsyncGRPOTrainer is now stable:** [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) graduates to the stable API. It runs GRPO much faster by decoupling generation from training: a vLLM server streams rollouts while the trainer updates the model.

## Taxonomy

Below is an overview of TRL trainers, organized by maturity and method type.

#### Online methods

- [`AsyncGRPOTrainer`](async_grpo_trainer)
- [`GRPOTrainer`](grpo_trainer)
- [`RLOOTrainer`](rloo_trainer)

#### Reward modeling

- [`RewardTrainer`](reward_trainer)

#### Offline methods

- [`SFTTrainer`](sft_trainer)
- [`DPOTrainer`](dpo_trainer)
- [`KTOTrainer`](kto_trainer)

#### Knowledge distillation

- [`DistillationTrainer`](distillation_trainer)

### Experimental

#### Online methods

- [`GMPOTrainer`](gmpo)
- [`OnlineDPOTrainer`](online_dpo_trainer)

#### Offline methods

- [BEMA for Reference Model](bema_for_reference_model)
- [`CPOTrainer`](cpo_trainer)
- [`ORPOTrainer`](orpo_trainer)

#### Knowledge distillation

- [`AsyncDistillationTrainer`](async_distillation_trainer)
- [`GKDTrainer`](gkd_trainer)
- [`GOLDTrainer`](gold_trainer)
- [`IWOPDTrainer`](iw_opd_trainer)
- [`SDFTTrainer`](sdft_trainer)
- [`SDPOTrainer`](sdpo_trainer)

You can also explore TRL-related models, datasets, and demos in the [TRL Hugging Face organization](https://huggingface.co/trl-lib).

## Learn

Learn post-training with TRL and other libraries in 🤗 [smol course](https://github.com/huggingface/smol-course).

## Contents

The documentation is organized into the following sections:

- **Getting Started**: installation and quickstart guide.
- **Conceptual Guides**: dataset formats, training FAQ, and understanding logs.
- **How-to Guides**: reducing memory usage, speeding up training, distributing training, etc.
- **Integrations**: DeepSpeed, PEFT, etc.
- **Examples**: example overview, community tutorials, etc.
- **API**: trainers, utils, etc.

## Blog posts

[![thumbnail](https://huggingface.co/spaces/trl-lib/async-grpo-stable/resolve/main/app/public/thumb.png)](https://huggingface.co/spaces/trl-lib/async-grpo-stable)

Published on November 13, 2026

AsyncGRPOTrainer is stable: async RL in TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/asyncgrpo-lora-hfjobs/thumbnail.png)](https://huggingface.co/blog/asyncgrpo-lora-hfjobs)

Published on September 10, 2026

Async GRPO with LoRA across HF Jobs: a bucket, a proxy, and no NCCL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/delta-weight-sync/thumbnail.png)](https://huggingface.co/blog/delta-weight-sync)

Published on May 27, 2026

Shipping a Trillion Parameters With a Hub Bucket: Delta Weight Sync in TRL

[![thumbnail](https://huggingface.co/spaces/HuggingFaceTB/trl-distillation-trainer/resolve/main/app/public/thumb.png)](https://huggingface.co/spaces/HuggingFaceTB/trl-distillation-trainer)

Published on April 12, 2026

Distilling 100B+ Models 40x Faster with TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/trl-v1/thumbnail.png)](https://huggingface.co/blog/trl-v1)

Published on March 31, 2026

TRL v1.0: Post-Training Library Built to Move with the Field

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/async-rl-landscape/thumbnail.png)](https://huggingface.co/blog/async-rl-training-landscape)

Published on March 10, 2026

Keep the Tokens Flowing: Lessons from 16 Open-Source RL Libraries

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/ulysses/thumbnail.png)](https://huggingface.co/blog/ulysses-sp)

Published on March 9, 2026

Ulysses Sequence Parallelism: Training with Million-Token Contexts

[![thumbnail](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation/resolve/main/app/public/thumb.png)](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation)

Published on October 29, 2025

Unlocking On-Policy Distillation for Any Model Family

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/openenv/thumbnail.png)](https://huggingface.co/blog/openenv)

Published October 23, 2025

Building the Open Agent Ecosystem Together: Introducing OpenEnv

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/trl_vlm/thumbnail.png)](https://huggingface.co/blog/trl-vlm-alignment)

Published on August 7, 2025

Vision Language Model Alignment in TRL ⚡️

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/vllm-colocate/thumbnail.png)](https://huggingface.co/blog/vllm-colocate)

Published on June 3, 2025

NO GPU left behind: Unlocking Efficiency with Co-located vLLM in TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/liger-grpo/thumbnail.png)](https://huggingface.co/blog/liger-grpo)

Published on May 25, 2025

🐯 Liger GRPO meets TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/open-r1/thumbnails.png)](https://huggingface.co/blog/open-r1)

Published on January 28, 2025

Open-R1: a fully open reproduction of DeepSeek-R1

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/dpo_vlm/thumbnail.png)](https://huggingface.co/blog/dpo_vlm)

Published on July 10, 2024

Preference Optimization for Vision Language Models with TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/putting_rl_back_in_rlhf_with_rloo/thumbnail.png)](https://huggingface.co/blog/putting_rl_back_in_rlhf_with_rloo)

Published on June 12, 2024

Putting RL back in RLHF

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/hf_unsloth/thumbnail.png)](https://huggingface.co/blog/unsloth-trl)

Published on January 10, 2024

Make LLM Fine-tuning 2x faster with Unsloth and 🤗 TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/166_trl_ddpo/thumbnail.png)](https://huggingface.co/blog/trl-ddpo)

Published on September 29, 2023

Finetune Stable Diffusion Models with DDPO via TRL

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/157_dpo_trl/dpo_thumbnail.png)](https://huggingface.co/blog/dpo-trl)

Published on August 8, 2023

Fine-tune Llama 2 with DPO

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/138_stackllama/thumbnail.png)](https://huggingface.co/blog/stackllama)

Published on April 5, 2023

StackLLaMA: A hands-on guide to train LLaMA with RLHF

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/133_trl_peft/thumbnail.png)](https://huggingface.co/blog/trl-peft)

Published on March 9, 2023

Fine-tuning 20B LLMs with RLHF on a 24GB consumer GPU

[![thumbnail](https://raw.githubusercontent.com/huggingface/blog/main/assets/120_rlhf/thumbnail.png)](https://huggingface.co/blog/rlhf)

Published on December 9, 2022

Illustrating Reinforcement Learning from Human Feedback

## Talks

[![thumbnail](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/Fine%20tuning%20with%20TRL%20(Oct%2025).png)](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/Fine%20tuning%20with%20TRL%20(Oct%2025).pdf)

Talk given on October 30, 2025

Fine tuning with TRL

### Installation
https://huggingface.co/docs/trl/v1.20.0/installation.md
