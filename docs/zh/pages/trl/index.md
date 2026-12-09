<!-- huggingface-docs: machine-translated zh-CN from English source -->

# TRL - 变形金刚强化学习

> TRL 是一个全栈库，我们提供了一套工具来训练 Transformer 语言模型，方法包括监督微调 (SFT)、组相对策略优化 (GRPO)、直接…

下面的每个页面都链接到其 Markdown。每个页面的文本位于 [llms-full.txt](https://huggingface.co/docs/trl/v1.20.0/llms-full.txt) (1.3 MB) 中，每个部分的文本位于：

- [Getting started](https://huggingface.co/docs/trl/v1.20.0/llms-full/getting-started.txt)：4 页，16 KB
- [Conceptual Guides](https://huggingface.co/docs/trl/v1.20.0/llms-full/conceptual-guides.txt)：3 页，174 KB
- [Trainers](https://huggingface.co/docs/trl/v1.20.0/llms-full/trainers.txt)：8 页，520 KB
- [How-to guides](https://huggingface.co/docs/trl/v1.20.0/llms-full/how-to-guides.txt)：10 页，87 KB
- [Integrations](https://huggingface.co/docs/trl/v1.20.0/llms-full/integrations.txt)：9 页，120 KB
- [Examples](https://huggingface.co/docs/trl/v1.20.0/llms-full/examples.txt)：3 页，46 KB
- [API](https://huggingface.co/docs/trl/v1.20.0/llms-full/api.txt)：5 页，47 KB
- [Experimental](https://huggingface.co/docs/trl/v1.20.0/llms-full/experimental.txt)：13 页，318 KB

## 开始使用- [TRL](https://huggingface.co/docs/trl/v1.20.0/index.md)：TRL 是一个全栈库，我们提供了一套工具来训练 Transformer 语言模型，方法包括监督微调 (SFT)、组相对策略优化 (GRPO)、直接…
- [Installation](https://huggingface.co/docs/trl/v1.20.0/installation.md)：您可以从 PyPI 或源安装 TRL：
- [Quickstart](https://huggingface.co/docs/trl/v1.20.0/quickstart.md)：TRL 是一个用于训练后基础模型的综合库，使用监督微调 (SFT)、组相对策略优化 (GRPO)、直接偏好优化 (DPO) 等技术。
- [Usage Stats Collection](https://huggingface.co/docs/trl/v1.20.0/usage_stats.md)：TRL 收集匿名使用统计数据，以帮助维护人员了解哪些训练器、模型架构和硬件配置在野外使用。

## 概念指南

- [Chat Templates](https://huggingface.co/docs/trl/v1.20.0/chat_templates.md)：聊天模板是一个 Jinja2 片段，它将消息格式化为模型训练所用的字符串。
- [Dataset Formats](https://huggingface.co/docs/trl/v1.20.0/dataset_formats.md)：本指南概述了 TRL 中每个训练器支持的数据集格式和类型。
- [Paper Index](https://huggingface.co/docs/trl/v1.20.0/paper_index.md)：与GRPOTrainer 相关的论文。

## 培训师- [Asynchronous GRPO](https://huggingface.co/docs/trl/v1.20.0/async_grpo_trainer.md)：AsyncGRPOTrainer 实现相同的 GRPO 算法，但将推出生成与训练分离。
- [Distillation](https://huggingface.co/docs/trl/v1.20.0/distillation_trainer.md)：蒸馏训练器实现了策略知识蒸馏，如 Rishabh Agarwal、Nino 的《语言模型的策略蒸馏：从自我生成的错误中学习》中所述。
- [DPO](https://huggingface.co/docs/trl/v1.20.0/dpo_trainer.md)：TRL 支持直接偏好优化 (DPO) 训练器来训练语言模型，如论文“直接偏好优化：您的语言模型是秘密的奖励模型”中所述...
- [GRPO](https://huggingface.co/docs/trl/v1.20.0/grpo_trainer.md)：TRL 支持 GRPO Trainer 来训练语言模型，如zhihong sha、peiyi Wang 的论文《DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models》中所述...
- [KTO](https://huggingface.co/docs/trl/v1.20.0/kto_trainer.md)：TRL 支持 Kahneman-Tversky Optimization (KTO) Trainer 来训练语言模型，如 Kawin Ethayarajh 的论文《KTO：模型对齐作为前景理论优化》中所述……
- [Reward](https://huggingface.co/docs/trl/v1.20.0/reward_trainer.md)：TRL 支持结果监督奖励建模 (ORM) 训练器来训练奖励模型。- [RLOO](https://huggingface.co/docs/trl/v1.20.0/rloo_trainer.md)：TRL 支持 RLOO Trainer 来训练语言模型，如 Arash 的论文 Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs 中所述...
- [SFT](https://huggingface.co/docs/trl/v1.20.0/sft_trainer.md)：TRL 支持监督微调（SFT）训练器来训练语言模型。

## 操作指南

- [Command Line Interface (CLI)](https://huggingface.co/docs/trl/v1.20.0/clis.md)：TRL 提供了强大的命令行界面 (CLI)，可以使用监督微调 (SFT)、直接偏好优化 (DPO) 等方法来微调大型语言模型 (LLM)。
- [Training using Jobs](https://huggingface.co/docs/trl/v1.20.0/jobs_training.md)：Hugging Face Jobs 在 Hugging Face GPU 上运行您的训练。
- [Customizing the Training](https://huggingface.co/docs/trl/v1.20.0/customization.md)：TRL 的设计考虑到了模块化，以便用户能够根据自己的需求高效地定制训练循环。
- [Reducing Memory Usage](https://huggingface.co/docs/trl/v1.20.0/reducing_memory_usage.md)：通常可以优化训练工作流程以减少内存消耗，TRL 提供了多种内置功能来帮助实现这一目标。
- [Speeding Up Training](https://huggingface.co/docs/trl/v1.20.0/speeding_up_training.md)：本指南涵盖了加速 TRL 训练的各种方法。
- [Distributing Training](https://huggingface.co/docs/trl/v1.20.0/distributing_training.md)：TRL 中的训练器通过 PyTorch 的分布式启动器 torchrun 启动。
- [Training on AWS Trainium](https://huggingface.co/docs/trl/v1.20.0/aws_trainium.md)：AWS Trainium 通过 `torch-neuronx` 包本地运行 PyTorch，该包注册 `neuron` 设备。
- [Training on AMD GPUs](https://huggingface.co/docs/trl/v1.20.0/amd_gpus.md)：TRL 训练器在 AMD Instinct GPU 上运行，无需更改代码。- [Training Beyond 1M Tokens](https://huggingface.co/docs/trl/v1.20.0/long_context_training.md)：代理能够花几个小时处理一项任务：读取文件、运行命令以及推进会话的每一步。
- [Using Trained Models](https://huggingface.co/docs/trl/v1.20.0/use_model.md)：使用 SFTTrainer 或 DPOTrainer 训练模型后，您将拥有一个可用于文本生成的微调模型。

## 集成

- [DeepSpeed](https://huggingface.co/docs/trl/v1.20.0/deepspeed_integration.md)：TRL 支持使用 DeepSpeed 进行训练，DeepSpeed 是一个实现高级训练优化技术的库。
- [Kernels Hub](https://huggingface.co/docs/trl/v1.20.0/kernels_hub.md)：`kernels` 库允许直接从 Hub 加载优化的计算内核。
- [OpenEnv](https://huggingface.co/docs/trl/v1.20.0/openenv.md)：OpenEnv 是一个开源框架，用于定义、部署强化学习 (RL) 和代理工作流程中的环境并与之交互。
- [OpenReward](https://huggingface.co/docs/trl/v1.20.0/openreward.md)：OpenReward 是一个基于开放奖励标准 (ORS) 的 RL 环境的开放生态系统，ORS 是一种与语言无关的公共 HTTP/SSE 协议，用于说明环境如何公开其任务、工具、会话……
- [PEFT](https://huggingface.co/docs/trl/v1.20.0/peft_integration.md)：TRL 支持 PEFT（参数高效微调）方法，用于内存高效的模型训练。- [RapidFire AI](https://huggingface.co/docs/trl/v1.20.0/rapidfire_integration.md)：RapidFire AI 是一个开源实验执行框架，它与 TRL 集成，将“一次训练一个配置”转变为对许多配置进行实时、并排比较……
- [Trackio](https://huggingface.co/docs/trl/v1.20.0/trackio_integration.md)：Trackio 是一个轻量级、免费的实验跟踪库，构建于 🤗 数据集和 🤗 空间之上。
- [Unsloth](https://huggingface.co/docs/trl/v1.20.0/unsloth_integration.md)：Unsloth 是一个用于微调和强化学习的开源框架，可训练 LLM（如 Llama、OpenAI gpt-oss、Mistral、Gemma、DeepSeek 等），速度提高 2 倍，成本降低 80%……
- [vLLM](https://huggingface.co/docs/trl/v1.20.0/vllm_integration.md)：本文档将指导您完成将 vLLM 与 TRL 结合使用的过程，以便在 GRPO 和 Online DPO 等在线方法中更快地生成。

## 示例

- [Example Overview](https://huggingface.co/docs/trl/v1.20.0/example_overview.md)：`examples/` 目录包含一系列独立示例，演示如何将 TRL 库用于各种应用程序。
- [Community Tutorials](https://huggingface.co/docs/trl/v1.20.0/community_tutorials.md)：社区教程由 Hugging Face 社区的活跃成员制作，他们希望与他人分享他们的知识和专业知识。
- [LoRA Without Regret](https://huggingface.co/docs/trl/v1.20.0/lora_without_regret.md)：Thinking Machines Lab 团队的最新研究（Schulman 等人，2025）表明，LoRA 在配置正确时可以匹配完整的微调性能，同时仅使用约 67% 的计算。

## API- [Callbacks](https://huggingface.co/docs/trl/v1.20.0/callbacks.md)：使用 Rich 显示训练或评估进度的 TrainerCallback。
- [Reward Functions](https://huggingface.co/docs/trl/v1.20.0/rewards.md)：该模块包含一些有用的奖励函数，主要用于与 GRPOTrainer 和 RLOOTrainer 一起使用。

### 实用程序

- [Chat Template Utilities](https://huggingface.co/docs/trl/v1.20.0/chat_template_utils.md)：有关与 TRL 捆绑在一起的聊天模板的概述以及训练补丁背后的基本原理，请参阅聊天模板。
- [Data Utilities](https://huggingface.co/docs/trl/v1.20.0/data_utils.md)：参数：
- [Script Utilities](https://huggingface.co/docs/trl/v1.20.0/script_utils.md)：参数：

## 实验性的

- [Experimental Overview](https://huggingface.co/docs/trl/v1.20.0/experimental_overview.md)：该目录包含一个最小的、清晰分隔的空间，用于快速迭代新想法。
- [Async Distillation](https://huggingface.co/docs/trl/v1.20.0/async_distillation_trainer.md)：experimental.async_distillation.AsyncDistillationTrainer 是 DistillationTrainer 的异步对应物，其架构类似于 AsyncGRPOTrainer：后台推出工作人员生成学生自己的…
- [BEMA for Reference Model](https://huggingface.co/docs/trl/v1.20.0/bema_for_reference_model.md)：该功能实现了BEMA算法，以在DPO训练期间更新参考模型。
- [CPO](https://huggingface.co/docs/trl/v1.20.0/cpo_trainer.md)：对比偏好优化 (CPO) 在论文对比偏好优化：突破机器翻译中 LLM 性能的界限，作者：Haoran Xu、Amr Sharaf…- [GKD](https://huggingface.co/docs/trl/v1.20.0/gkd_trainer.md)：广义知识蒸馏（GKD）在 Rishabh Agarwal、Nino Vieillard、Yongchao Zhou、Piotr 的 On-Policy Distillation of Language Models: Learning from Self-Generate Mistakes 中提出。
- [GMPO](https://huggingface.co/docs/trl/v1.20.0/gmpo.md)：在几何平均策略优化论文中，作者提出了一种 GRPO 变体，该变体最大化令牌级别重要性比率的几何平均值而不是算术平均值。
- [GOLD](https://huggingface.co/docs/trl/v1.20.0/gold_trainer.md)：通用在线 Logit 蒸馏 (GOLD) 是通用 Logit 蒸馏 (ULD) 的扩展，支持具有不同分词器的学生/教师对。
- [IW-OPD](https://huggingface.co/docs/trl/v1.20.0/iw_opd_trainer.md)：在论文On the Position Bias of On-Policy Distillation中，作者介绍了重要性加权的On-Policy Distillation（IW-OPD）。
- [MergeModelCallback](https://huggingface.co/docs/trl/v1.20.0/merge_model_callback.md)：参数：
- [Online DPO](https://huggingface.co/docs/trl/v1.20.0/online_dpo_trainer.md)：Online DPO 在 Direct Language Model Alignment from Online AI Feedback 中被提出，作者为 ShangminGuo、BiaoZhang、TianlinLiu、TianqiLiu、MishaKhalman、FelipeLlinares、AlexandreRame、Thomas…
- [ORPO](https://huggingface.co/docs/trl/v1.20.0/orpo_trainer.md)：Jiwoo Hong、Noah Lee 和 James Thorne 在《ORPO：无参考模型的整体偏好优化》中介绍了优势比偏好优化 (ORPO)。- [SDFT](https://huggingface.co/docs/trl/v1.20.0/sdft_trainer.md)：自蒸馏微调 (SDFT) 在 Idan Shenfeld、Mehul Damani、Jonas Hübotter 和 Pulkit Agrawal 的论文《自蒸馏实现持续学习》中进行了描述。
- [SDPO](https://huggingface.co/docs/trl/v1.20.0/sdpo_trainer.md)：Jonas Hübotter、Frederike Lübeck、Lejs Behric、Anton Baumann、Marco Bagatella、Daniel 在通过自蒸馏强化学习中引入了自蒸馏策略优化（SDPO）。

### TRL
https://huggingface.co/docs/trl/v1.20.0/index.md

# TRL - 变形金刚强化学习

TRL 是一个全栈库，我们提供了一组工具来训练 Transformer 语言模型，方法包括监督微调 (SFT)、组相对策略优化 (GRPO)、直接偏好优化 (DPO)、奖励建模等。
该库与 🤗 [transformers](https://github.com/huggingface/transformers) 集成。

## 🎉 有什么新鲜事

**⚡ AsyncGRPOTrainer 现已稳定：** [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 升级为稳定 API。通过将生成与训练分离，GRPO 的运行速度要快得多：当训练器更新模型时，vLLM 服务器会流式传输部署。

## 分类法

以下是 TRL 培训师的概述，按成熟度和方法类型进行组织。

#### 在线方法

- [⟦T4⟧](async_grpo_trainer)
- [⟦T5⟧](grpo_trainer)
- [⟦T6⟧](rloo_trainer)

#### 奖励建模

- [⟦T7⟧](reward_trainer)#### 离线方法

- [⟦T8⟧](sft_trainer)
- [⟦T9⟧](dpo_trainer)
- [⟦T10⟧](kto_trainer)

####知识蒸馏

- [⟦T11⟧](distillation_trainer)

### 实验性的

#### 在线方法

- [⟦T12⟧](gmpo)
- [⟦T13⟧](online_dpo_trainer)

#### 离线方法

- [BEMA for Reference Model](bema_for_reference_model)
- [⟦T14⟧](cpo_trainer)
- [⟦T15⟧](orpo_trainer)

####知识蒸馏

- [⟦T16⟧](async_distillation_trainer)
- [⟦T17⟧](gkd_trainer)
- [⟦T18⟧](gold_trainer)
- [⟦T19⟧](iw_opd_trainer)
- [⟦T20⟧](sdft_trainer)
- [⟦T21⟧](sdpo_trainer)

您还可以在[TRL Hugging Face organization](https://huggingface.co/trl-lib)中探索TRL相关的模型、数据集和演示。

## 学习

在 🤗 [smol course](https://github.com/huggingface/smol-course) 中使用 TRL 和其他库学习后期培训。

## 内容

该文档分为以下部分：

- **入门**：安装和快速入门指南。
- **概念指南**：数据集格式、培训常见问题解答和理解日志。
- **操作指南**：减少内存使用、加快训练速度、分配训练等。
- **集成**：DeepSpeed、PEFT 等。
- **示例**：示例概述、社区教程等。
- **API**：训练器、实用程序等。

## 博客文章

[⟦T22⟧](https://huggingface.co/spaces/trl-lib/async-grpo-stable)

发布于 2026 年 11 月 13 日

AsyncGRPOTrainer 稳定：TRL 中的异步 RL

[⟦T23⟧](https://huggingface.co/blog/asyncgrpo-lora-hfjobs)

发布于 2026 年 9 月 10 日

跨 HF 作业使用 LoRA 的异步 GRPO：存储桶、代理，无 NCCL

[⟦T24⟧](https://huggingface.co/blog/delta-weight-sync)

发布于 2026 年 5 月 27 日

使用 Hub Bucket 运输数万亿个参数：TRL 中的 Delta Weight Sync[⟦T25⟧](https://huggingface.co/spaces/HuggingFaceTB/trl-distillation-trainer)

发布于 2026 年 4 月 12 日

使用 TRL 将 100B+ 模型提炼速度提高 40 倍

[⟦T26⟧](https://huggingface.co/blog/trl-v1)

发布于 2026 年 3 月 31 日

TRL v1.0：专为随场移动而构建的训练后库

[⟦T27⟧](https://huggingface.co/blog/async-rl-training-landscape)

发布于 2026 年 3 月 10 日

保持代币流动：来自 16 个开源 RL 库的经验教训

[⟦T28⟧](https://huggingface.co/blog/ulysses-sp)

发布于 2026 年 3 月 9 日

Ulysses 序列并行性：使用百万令牌上下文进行训练

[⟦T29⟧](https://huggingface.co/spaces/HuggingFaceH4/on-policy-distillation)

发布于 2025 年 10 月 29 日

为任何模型系列解锁按策略蒸馏

[⟦T30⟧](https://huggingface.co/blog/openenv)

发布于 2025 年 10 月 23 日

共同构建开放代理生态系统：OpenEnv 简介

[⟦T31⟧](https://huggingface.co/blog/trl-vlm-alignment)

发布于 2025 年 8 月 7 日

TRL 中的视觉语言模型对齐⚡️

[⟦T32⟧](https://huggingface.co/blog/vllm-colocate)

发布于 2025 年 6 月 3 日

没有 GPU 落后：通过 TRL 中的同地 vLLM 释放效率

[⟦T33⟧](https://huggingface.co/blog/liger-grpo)

发布于 2025 年 5 月 25 日

🐯 Liger GRPO 遇见 TRL

[⟦T34⟧](https://huggingface.co/blog/open-r1)

发布于 2025 年 1 月 28 日

Open-R1：DeepSeek-R1的完全开放复制品

[⟦T35⟧](https://huggingface.co/blog/dpo_vlm)

发布于 2024 年 7 月 10 日

使用 TRL 进行视觉语言模型的偏好优化

[⟦T36⟧](https://huggingface.co/blog/putting_rl_back_in_rlhf_with_rloo)

发布于 2024 年 6 月 12 日

将 RL 放回 RLHF

[⟦T37⟧](https://huggingface.co/blog/unsloth-trl)

发布于 2024 年 1 月 10 日

使用 Unsloth 和 🤗 TRL 使 LLM 微调速度提高 2 倍

[⟦T38⟧](https://huggingface.co/blog/trl-ddpo)发布于 2023 年 9 月 29 日

通过 TRL 使用 DDPO 微调稳定扩散模型

[⟦T39⟧](https://huggingface.co/blog/dpo-trl)

发布于 2023 年 8 月 8 日

使用 DPO 微调 Llama 2

[⟦T40⟧](https://huggingface.co/blog/stackllama)

发布于 2023 年 4 月 5 日

StackLLaMA：使用 RLHF 训练 LLaMA 的实践指南

[⟦T41⟧](https://huggingface.co/blog/trl-peft)

发布于 2023 年 3 月 9 日

在 24GB 消费级 GPU 上使用 RLHF 微调 20B LLM

[⟦T42⟧](https://huggingface.co/blog/rlhf)

发布于 2022 年 12 月 9 日

从人类反馈中说明强化学习

## 会谈

[⟦T43⟧.png)](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/Fine%20tuning%20with%20TRL%20(Oct%2025).pdf)

2025 年 10 月 30 日发表的演讲

使用 TRL 进行微调

### 安装
https://huggingface.co/docs/trl/v1.20.0/installation.md