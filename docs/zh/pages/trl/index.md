<!-- huggingface-docs: machine-translated zh-CN from English source -->

# TRL - 变形金刚强化学习

TRL 是一个全栈库，我们提供了一组工具来训练 Transformer 语言模型，方法包括监督微调 (SFT)、组相对策略优化 (GRPO)、直接偏好优化 (DPO)、奖励建模等。
该库与 🤗 [transformers](https://github.com/huggingface/transformers) 集成。

## 🎉 新消息

**⚡ AsyncGRPOTrainer 现已稳定：** [AsyncGRPOTrainer](/docs/trl/v1.19.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 升级为稳定 API。通过将生成与训练分离，GRPO 的运行速度要快得多：vLLM 服务器在训练器更新模型时流式传输部署。

## 分类法

以下是 TRL 培训师的概述，按成熟度和方法类型进行组织。

#### 在线方法

- [⟦T0⟧](async_grpo_trainer)
- [⟦T1⟧](grpo_trainer)
- [⟦T2⟧](rloo_trainer)

#### 奖励建模

- [⟦T3⟧](reward_trainer)

#### 离线方法

- [⟦T4⟧](sft_trainer)
- [⟦T5⟧](dpo_trainer)
- [⟦T6⟧](kto_trainer)

####知识蒸馏

- [⟦T7⟧](distillation_trainer)

### 实验性的

#### 在线方法

- [⟦T8⟧](a2po_trainer)
- [⟦T9⟧](gmpo)
- [⟦T10⟧](online_dpo_trainer)

#### 离线方法

- [BEMA for Reference Model](bema_for_reference_model)
- [⟦T11⟧](cpo_trainer)
- [⟦T12⟧](orpo_trainer)

####知识蒸馏

- [⟦T13⟧](async_distillation_trainer)
- [⟦T14⟧](gkd_trainer)
- [⟦T15⟧](gold_trainer)
- [⟦T16⟧](iw_opd_trainer)
- [⟦T17⟧](sdft_trainer)
- [⟦T18⟧](sdpo_trainer)

您还可以在[TRL Hugging Face organization](https://huggingface.co/trl-lib)中探索TRL相关的模型、数据集和演示。

## 学习

在 🤗 [smol course](https://github.com/huggingface/smol-course) 中使用 TRL 和其他库学习后期培训。

＃＃ 内容该文档分为以下部分：

- **入门**：安装和快速入门指南。
- **概念指南**：数据集格式、培训常见问题解答和理解日志。
- **操作指南**：减少内存使用、加快训练速度、分配训练等。
- **集成**：DeepSpeed、PEFT 等。
- **示例**：示例概述、社区教程等。
- **API**：训练器、实用程序等。

## 博客文章

  
    
      
      发布于 2026 年 11 月 13 日
      AsyncGRPOTrainer 稳定：TRL 中的异步 RL
    
    
      
      发布于 2026 年 9 月 10 日
      跨 HF 作业使用 LoRA 的异步 GRPO：存储桶、代理，无 NCCL
    
    
      
      发布于 2026 年 5 月 27 日
      使用 Hub Bucket 运输数万亿个参数：TRL 中的 Delta Weight Sync
    
    
      
      发布于 2026 年 4 月 12 日
      使用 TRL 将 100B+ 模型提炼速度提高 40 倍
    
    
      
      发布于 2026 年 3 月 31 日
      TRL v1.0：专为随场移动而构建的训练后库
    
    
      
      发布于 2026 年 3 月 10 日
      保持代币流动：来自 16 个开源 RL 库的经验教训
    
    
      
      发布于 2026 年 3 月 9 日Ulysses 序列并行性：使用百万令牌上下文进行训练
    
    
      
      发布于 2025 年 10 月 29 日
      为任何模型系列解锁按策略蒸馏
    
    
      
      发布于 2025 年 10 月 23 日
      共同构建开放代理生态系统：OpenEnv 简介
    
    
      
      发布于 2025 年 8 月 7 日
      TRL 中的视觉语言模型对齐⚡️
    
    
      
      发布于 2025 年 6 月 3 日
      没有 GPU 落后：通过 TRL 中的同地 vLLM 释放效率
    
    
      
      发布于 2025 年 5 月 25 日
      🐯 Liger GRPO 遇见 TRL
    
    
      
      发布于 2025 年 1 月 28 日
      Open-R1：DeepSeek-R1的完全开放复制品
    
    
      
      发布于 2024 年 7 月 10 日
      使用 TRL 进行视觉语言模型的偏好优化
    
    
      
      发布于 2024 年 6 月 12 日
      将 RL 放回 RLHF
    
    
      
      发布于 2024 年 1 月 10 日
      使用 Unsloth 和 🤗 TRL 使 LLM 微调速度提高 2 倍
    
    
      
      发布于 2023 年 9 月 29 日
      通过 TRL 使用 DDPO 微调稳定扩散模型
    
    
      
      发布于 2023 年 8 月 8 日使用 DPO 微调 Llama 2
    
    
      
      发布于 2023 年 4 月 5 日
      StackLLaMA：使用 RLHF 训练 LLaMA 的实践指南
   
    
      
      发布于 2023 年 3 月 9 日
      在 24GB 消费级 GPU 上使用 RLHF 微调 20B LLM
    
    
      
      发布于 2022 年 12 月 9 日
      从人类反馈中说明强化学习
    
  

## 会谈

  
    
      
      2025 年 10 月 30 日发表的演讲
      使用 TRL 进行微调

### 奖励功能
https://huggingface.co/docs/trl/v1.19.0/rewards.md