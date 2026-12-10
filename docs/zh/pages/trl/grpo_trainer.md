<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 面向推理的 GRPO 阶段的示例配置
# 基于 Qwen-7B 的 Open-R1 配方
训练参数 = GRPOConfig(
    学习率=4.0e-5,
    max_completion_length=32768, # 支持长思想链
    num_ Generations=16, # 每个提示采样 16 个输出以获得组相对优势
    beta=0.001, # KL系数
    use_vllm=True, # 使用 vLLM 后端加速部署生成
）

培训师 = GRPPOTrainer(
    型号=型号，
    参数=训练参数，
    train_dataset=数据集，
    reward_funcs=[accuracy_reward, format_reward], # R1-Zero 使用基于规则的奖励
）

训练师.train()
```

### Group Sequence Policy Optimization

**📜 Paper**: https://huggingface.co/papers/2507.18071

GSPO is a GRPO variant that computes importance sampling weights at the sequence level instead of per-token. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig训练参数 = GRPOConfig(
    important_sampling_level="序列",
    loss_type =“grpo”，
    beta=0.0, # GSPO 将 KL 正则化设置为零：https://github.com/volcengine/verl/pull/2775#issuecomment-3131807306
    epsilon=3e-4, # GSPO 文件 (v2)，第 5.1 节
    epsilon_high=4e-4, # GSPO 文件 (v2)，第 5.1 节
    梯度累积步数=1，
    Steps_per_Generation=4, # 将推出批次划分为 4 个小批次。 GSPO 文件 (v2)，第 5.1 节。必须是gradient_accumulation_steps的4倍
）
```

Note that this method only has an effect when training goes slightly off-policy—for example, when `steps_per_generation > gradient_accumulation_steps` or `num_iterations > 1`. Otherwise, it is effectively equivalent to no modification.

TRL shipped an experimental GSPO-token implementation up to v1.13; it is no longer part of the library and remains available in the git history. It differed from the sequence-level objective above only when the advantage varies with  \\( t \\), which TRL does not currently produce.

#### Policy ratio: GRPO vs. GSPO

In GSPO, the policy ratio is defined at the sequence-level. In other words, it is the ratio between the probability of the current policy generating a sequence over the old policy generating that same sequence.

The sequence likelihood is defined as:

$$
\pi_\theta (o_i | q) = \prod_{t=1}^{|o_i|} \pi_\theta  (o_{i,t} | q, o_{i, < t} ),
$$

where  \\( \pi_\theta \\) is the policy  \\( \pi \\) with parameters  \\(\theta\\),  \\( o_i \\) is the  \\( i \\)-th output sequence  \\( o \\) and  \\(o_{i,t}\\) is the  \\( t \\)-th token in this sequence,  \\( q \\) is the input query. The sequence likelihood ratio  \\( s_i (\theta) \\) is defined as:

$$
s_i (\theta) = \left(\frac{\pi_\theta (o_i | q)}{\pi_{\theta_{old}} (o_i | q)} \right)^{\frac{1}{|o_i|}}
$$

The exponent  \\( \frac{1}{|o_i|} \\) represents a sequence-length normalization, minimizing the influence of sequence length in sequence likelihood. In other terms, it computes the geometric mean of token probabilities, ensuring a fair comparison across sequences of varying lengths.

While GSPO defines the policy ratio at the sequence level, GRPO operates at the token level. Specifically, GRPO computes an importance ratio for each token in the sequence:

$$
w_{i,t}(\theta) = \frac{\pi_\theta (o_{i,t} | q, o_{i,< t})}{\pi_{\theta_{\text{old}}} (o_{i,t} | q, o_{i,< t})}
$$

This token-level ratio is then combined with a shared advantage  \\( \hat{A}_i \\), and the GRPO objective clips and optimizes each token independently across the sequence.

### Geometric-Mean Policy Optimization

**📜 Paper**: https://huggingface.co/papers/2507.20673

Geometric-Mean Policy Optimization (GMPO) is a GRPO variant that maximizes the *geometric* mean of the token-level importance ratios instead of the arithmetic mean. The geometric mean is far less sensitive to outlier ratios, so the policy update is more stable and tolerates a much wider clipping range. Clipping is applied per token, in log space, and is one-sided per the advantage sign (the standard PPO trust region) — crucially, *before* the geometric mean is taken. This is what distinguishes GMPO from GSPO (`importance_sampling_level="sequence"`), which clips the sequence-level ratio *after* averaging.

The GMPO objective replaces GRPO's per-token arithmetic mean with the geometric mean of the (clipped) token ratios:

$$
\mathcal{J}_{\text{GMPO}}(\theta) = \mathbb{E}_{q, \{o_i\}} \left[ \frac{1}{G} \sum_{i=1}^{G} \left( \prod_{t=1}^{|o_i|} \min\left[ w_{i,t}(\theta)^{\operatorname{sgn}(\hat{A}_i)},\ \operatorname{clip}\left(w_{i,t}(\theta)^{\operatorname{sgn}(\hat{A}_i)}, \epsilon_1, \epsilon_2\right) \right]^{\operatorname{sgn}(\hat{A}_i)} \right)^{\frac{1}{|o_i|}} \hat{A}_i \right]
$$

where  \\( w_{i,t}(\theta) \\) is the per-token importance ratio. In practice the product and clipping are computed in log space for numerical stability, and the clip range  \\( (\epsilon_1, \epsilon_2) = (e^{-0.4}, e^{0.4}) \\) is markedly wider than GRPO/DAPO to encourage exploration.

TRL provides an experimental implementation, see [Experimental - GMPO](gmpo):

```python
从 trl.experimental.gmpo 导入 GMPOConfig、GMPOTrainer

训练参数 = GMPOConfig(
    epsilon=0.4, # 对数空间剪辑范围 -> 比率剪辑为 (exp(-0.4), exp(0.4));纸，秒。 4
    贝塔=0.0，
）
```

### DAPO: An Open-Source LLM Reinforcement Learning System at Scale

**📜 Paper**: https://huggingface.co/papers/2503.14476

The DAPO algorithm includes 5 key components:

- Overlong Filtering
- Clip-Higher
- Soft Overlong Punishment
- Token-level Loss
- Dynamic Sampling (⚠️ Not supported in TRL)

To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig、GRPOTrainer训练参数 = GRPOConfig(
    # 超长过滤
    mask_truncated_completions=真，
    # 代币级别的损失
    loss_type=“dapo”，
    # 夹子更高
    epsilon_high=0.28, # DAPO 论文：第 4.1 节
    epsilon=0.2, # DAPO 论文：第 4.1 节
    # 使用的其他参数
    per_device_train_batch_size=512, # 论文中训练的小批量大小，DAPO论文：第4.1节
    num_ Generations=16, # 论文中样本响应的数量，DAPO 论文：第 4.1 节
    max_completion_length=20480, # 论文中生成的最大代币数量，DAPO论文：第4.1节
    beta=0.0, # 第 2.3 节，DAPO 论文

）
# 软超长惩罚
sop_reward = get_soft_overlong_punishment(max_completion_len=20480, soft_punish_cache=4096) # DAPO论文：第4.1节
培训师 = GRPPOTrainer(
    ...,
    参数=训练参数，
    奖励_funcs=[..., sop_reward],
）
```

### Demystifying Long Chain-of-Thought Reasoning in LLMs

**📜 Paper**: https://huggingface.co/papers/2502.03373

This paper studies long chain-of-thought RL and introduces two complementary rule-based rewards:

- A **cosine length-scaled reward** ([get_cosine_scaled_reward()](/docs/trl/v1.20.0/en/rewards#trl.rewards.get_cosine_scaled_reward), Appendix C.1) that scales the correctness reward by completion length: a correct completion is rewarded more when it is shorter, while a wrong completion is penalized less when it is longer (preserving exploration).
- An **n-gram repetition penalty** ([get_repetition_penalty_reward()](/docs/trl/v1.20.0/en/rewards#trl.rewards.get_repetition_penalty_reward), Appendix C.2) that discourages the degenerate, repetitive completions that emerge as a reward-hacking strategy under length shaping.

The two are designed to be used together:

```python
从 trl 导入 GRPPOTrainer
从 trl.rewards 导入 get_cosine_scaled_reward, get_repetition_penalty_reward# max_len 应匹配生成预算（以代币为单位）
cosine_scaled_reward = get_cosine_scaled_reward(max_len=4096)
# 对重复的 3-gram 进行惩罚，对于完全重复的完成，惩罚降至 -1.0
重复惩罚 = get_repetition_penalty_reward(ngram_size=3, max_penalty=-1.0)
培训师 = GRPPOTrainer(
    ...,
    reward_funcs=[cosine_scaled_reward,repetition_penalty],
）
```

### INTELLECT-2: A Reasoning Model Trained Through Globally Decentralized Reinforcement Learning

**📜 Paper**: https://huggingface.co/papers/2505.07291

INTELLECT-2 is the first globally distributed reinforcement learning training run of a 32 billion parameter language model using fully asynchronous RL across a dynamic, heterogeneous swarm of permissionless compute contributors. The authors propose modifications to the standard GRPO training recipe, including two-sided GRPO clipping for increased training stability. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    delta=4, # 论文第4.1节中的δ
    epsilon=0.2, 论文第 4.1 节中的 # ε
    beta=0.001, # 论文4.1节中的KL散度系数
    num_ Generations=16, # 论文第 4.1 节中每个提示的响应
    Learning_rate=3e-7, # 论文第4.1节
）
```

### Skywork-OR1: Open Reasoning Models

**📜 Paper**: https://huggingface.co/papers/2505.22312

Skywork-OR1 is a family of open reasoning models trained with GRPO. The paper introduces **adaptive entropy control**: an entropy regularization term `−α·H(π_θ)` is added to the GRPO objective, and the coefficient `α` is automatically adjusted each optimizer step. When the model's mean per-token entropy falls at or below a target, `α` is incremented to encourage more exploration; otherwise it is decremented. The bonus is only applied while entropy is at or below the target. To replicate this adaptive entropy control, use the following configuration:

```python
从 trl 导入 GRPOConfig、GRPOTrainer训练参数 = GRPOConfig(
    use_adaptive_entropy=True, # 启用自适应熵控制（论文第3.3节）
    entropy_coef=0.01, # 初始熵正则化系数
    entropy_target=5.0, # 目标平均每个令牌熵 (nats);调整您的模型
    entropy_coef_delta=0.005, # 每个优化器步骤系数更新的步长
）
培训师 = GRPPOTrainer(
    ...,
    参数=训练参数，
）
```

### Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning

**📜 Paper**: https://huggingface.co/papers/2506.01939

A minority of tokens with high entropy act as reasoning "forks" in the CoT path, driving exploration and performance gains for RLVR, while low-entropy majority tokens contribute little or even impede learning. RLVR mainly adjusts high-entropy tokens, largely preserving the base model’s overall entropy patterns. Thus landing on the 80/20 rule, training on only 20% of the tokens with the highest entropy is comparable or supasses full-gradient updates for Qwen3 models.

The paper's main results use vanilla DAPO (⚠️ Dynamic Sampling is not supported in TRL). To replicate the main results, use the following configuration:

```python
从 trl 导入 GRPOConfig、GRPOTrainer
从 trl.rewards 导入 get_soft_overlong_punishment训练参数 = GRPOConfig(
    # --- 普通 DAPO 参数（80/20 规则：第 5.2 节） --- #
    # 超长过滤
    mask_truncated_completions=真，
    # 代币级别的损失
    loss_type=“dapo”，
    # 夹子更高
    epsilon_high=0.28, # DAPO 论文：第 4.1 节
    epsilon=0.2, # DAPO 论文：第 4.1 节
    # 使用的其他参数
    per_device_train_batch_size=512, # 论文中训练的小批量大小，DAPO论文：第4.1节
    num_ Generations=16, # 论文中样本响应的数量，DAPO 论文：第 4.1 节
    max_completion_length=20480, # 论文中生成的最大代币数量，DAPO论文：第4.1节
    beta=0.0, # 第 2.3 节，DAPO 论文
    # --- 最高熵标记上的梯度 --- #
    顶部熵分位数=0.2
）
# 软超长惩罚
sop_reward = get_soft_overlong_punishment(max_completion_len=20480, soft_punish_cache=4096) # DAPO论文：第4.1节
培训师 = GRPPOTrainer(
    ...,
    参数=训练参数，
    奖励_funcs=[..., sop_reward],
）
```

### Dr. GRPO: Understanding R1-Zero-Like Training: A Critical Perspective

**📜 Paper**: https://huggingface.co/papers/2503.20783

A study of R1-Zero training identifies pretraining effects on RL performance and proffers Dr. GRPO to enhance token efficiency, achieving superior accuracy on AIME 2024. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig训练参数 = GRPOConfig(
    loss_type =“dr_grpo”，
    per_device_train_batch_size=1, # 存储库训练部分中的 train_batch_size_per_device
    num_ Generations=8, # 存储库训练部分中的 num_samples
    max_completion_length=3000, # 存储库训练部分中的generate_max_length
    beta=0.0, # 存储库训练部分中的 β
）
```

### Part I: Tricks or Traps? A Deep Dive into RL for LLM Reasoning (Lite PPO)

**📜 Paper**: https://huggingface.co/papers/2508.08221

The authors of this paper find that the combination of:

1. scaling rewards by the standard deviation computed over the entire batch and
2. aggregating loss over the total number of tokens

can unlock the learning capability of critic-free policies using vanilla PPO loss. Their results demonstrate that this simple combination consistently improves performance, surpassing strategies like GRPO and [DAPO](https://huggingface.co/papers/2503.14476).

TRL supports using these learnings to train a GRPO model by:

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    ...
    scale_rewards=“批量”，
    loss_type=“dapo”，
    # 使用的其他参数
    beta=0.0, #=论文中的init_kl_coef
    顶部_p=0.99，
    顶部_k = 100,
    温度=0.99，
    num_ Generations=8, # = 论文中的num_return_sequences
    num_iterations=1, #=论文中的ppo_epochs
    per_device_train_batch_size=4,
    梯度累积步数=32，
    steps_per_ Generation=8, # (rollout_batch_size*num_return_sequences) / (per_device_train_batch_size*gradient_accumulation_steps)
）
```

Note that when using gradient accumulation, the loss is aggregated over the total number of tokens in the batch, but not over the accumulated batch. For more details, see the [GRPO Trainer - Loss types](grpo_trainer#loss-types).

### Truncated Importance Sampling

**📰 Blog**: https://fengyao.notion.site/off-policy-rl

**📜 Paper**: https://huggingface.co/papers/1606.02647

Online policy learning methods commonly use an optimized inference framework for rollout generation (e.g vLLM) that is separate from the training backend. This introduces a rollout-training mismatch, exemplified in the following PPO objective:

$$
\small{
\mathbb{E}_{a\sim\textcolor{red}{\pi_{\text{inference}}}(\theta_{\mathrm{old}})}
\Bigl[
\min\Bigl(
\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta)}{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})}\,\hat A,
\;\mathrm{clip}\bigl(\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta)}{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})},\,1-\epsilon,\,1+\epsilon\bigr)\,\hat A
\Bigr)
\Bigr]
}
$$

Despite  \\( \textcolor{red}{\pi_{\text{inference}}} \\) and  \\( \textcolor{blue}{\pi_{\text{training}}} \\) sharing the same model parameters  \\( \theta \\), they can produce significantly different token probabilities. This unexpected behavior implicitly breaks the on-policy assumption, and silently turns training off-policy.

Truncated Importance Sampling (TIS) addresses this issue by adapting the model update via importance-sampling correction. The gradient computation of the aforementioned PPO objective becomes

$$
\small{
\mathbb{E}_{a\sim\textcolor{red}{\pi_{\text{inference}}}(\theta_{\mathrm{old}})}
\Bigl[
\underbrace{\text{clip}\bigl(\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})}{\textcolor{red}{\pi_{\text{inference}}}(a, \theta_{\mathrm{old}})}, C_{\min}, C_{\max}\bigr)}_{\text{truncated importance ratio}} \cdot
\nabla_\theta
\min\Bigl(
\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta)}{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})}\,\hat A,
\;\mathrm{clip}\bigl(\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta)}{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})},\,1-\epsilon,\,1+\epsilon\bigr)\,\hat A
\Bigr)
\Bigr]
}
$$

where  \\( C_{\min} \\) and  \\( C_{\max} \\) are hyper-parameters. TIS is implemented in GRPO, and is enabled by selecting a `vllm_importance_sampling_mode` variant that includes the term `truncate`, such as `"sequence_truncate"` or `"token_truncate"`.

```python
从 trl 导入 GRPOConfig训练参数 = GRPOConfig(
    ...
    use_vllm=真，
    vllm_importance_sampling_ Correction=True, # 默认 True
    vllm_importance_sampling_mode="sequence_truncate", # 或 "token_truncate"
    vllm_importance_sampling_clip_max=2.0, # 超参数C_max
）
```

### Masked Importance Sampling

**📰 Blog**: https://ringtech.notion.site/icepop

**📜 Paper**: https://huggingface.co/papers/2510.18855

**📰 Blog**: https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda

Masked Importance Sampling (MIS) addresses the same issue as [Truncated Importance Sampling](#truncated-importance-sampling) but replaces clipping with masking. MIS takes a more decisive stance by discarding updates whose discrepancy falls outside the range  \\( [C_{\min}, C_{\max}] \\).

$$
\small{
\mathbb{E}_{a\sim\textcolor{red}{\pi_{\text{inference}}}(\theta_{\mathrm{old}})}
\Bigl[
\underbrace{\mathbf{1}\left[
C_{\min} \le \frac{\pi_{\text{training}}(a, \theta_{\mathrm{old}})}
{\pi_{\text{inference}}(a, \theta_{\mathrm{old}})}
\le C_{\max}
\right]
\cdot
\frac{\pi_{\text{training}}(a, \theta_{\mathrm{old}})}
{\pi_{\text{inference}}(a, \theta_{\mathrm{old}})}}_{\text{masked importance ratio}} \cdot
\nabla_\theta
\min\Bigl(
\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta)}{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})}\,\hat A,
\;\mathrm{clip}\bigl(\frac{\textcolor{blue}{\pi_{\text{training}}}(a, \theta)}{\textcolor{blue}{\pi_{\text{training}}}(a, \theta_{\mathrm{old}})},\,1-\epsilon,\,1+\epsilon\bigr)\,\hat A
\Bigr)
\Bigr]
}
$$

MIS is implemented for GRPO, and is enabled by selecting a `vllm_importance_sampling_mode` variant that includes the term `"mask"`, such as `"sequence_mask"` or `"token_mask"`.

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    ...
    use_vllm=真，
    vllm_importance_sampling_ Correction=True, # 默认 True
    vllm_importance_sampling_mode="sequence_mask", # 或 "token_mask"
    vllm_importance_sampling_clip_max=2.0, # 超参数C_max
    vllm_importance_sampling_clip_min=0.5, # 超参数C_min
）
```

In the [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer), the old log-probabilities are the sampler's, so the ratio is taken directly between the trained policy and the sampler, and tokens outside  \\( [C_{\min}, C_{\max}] \\) are dropped from the loss. It is on by default:

```python
从 trl 导入 AsyncGRPOConfig

训练参数 = AsyncGRPOConfig(
    ...,
    vllm_importance_sampling_clip_min=0.5, # 超参数C_min
    vllm_importance_sampling_clip_max=5.0, # 超参数C_max
）
```

### Sequence-level Importance Sampling

**📰 Blog**: https://yingru.notion.site/When-Speed-Kills-Stability-Demystifying-RL-Collapse-from-the-Training-Inference-Mismatch-271211a558b7808d8b12d403fd15edda

The theoretically principled way to correct for the training-inference distribution shift is importance sampling, as introduced in the two papers above [Truncated Importance Sampling](#truncated-importance-sampling) and [Masked Importance Sampling](#masked-importance-sampling). However, the choice of formulation is crucial for keeping the gradient unbiased and ensuring stable training.

This work shows that sequence-level importance sampling is the sound approach for addressing the training–inference mismatch. Although token-level importance sampling achieves lower variance than a sequence-level ratio, it introduces bias and is therefore argued to be unsuitable for autoregressive models. The token-level gradient estimator is

$$
\mathbb{E}_{x\sim\mathcal{D},\, y\sim \pi^{\text{inference}}_\theta(\cdot|x)}
\Bigg[
  R(x,y)\,\cdot\,
  \sum_{t=0}^{|y|-1}
    \frac{\pi^{\text{training}}_\theta(y_t\,|\,x, y_{<t})}
         {\pi^{\text{inference}}_\theta(y_t\,|\,x, y_{<t})}
    \,\nabla_\theta \log \pi^{\text{training}}_\theta(y_t\,|\,x, y_{<t})
\Bigg]
$$
The correct, unbiased policy gradient estimator applies a single importance ratio over the entire generated sequence (trajectory)  \\( y \\), The Sequence-Level IS estimator looks like:

$$
\mathbb{E}_{x\sim\mathcal{D},\, y\sim \pi^{\text{inference}}_\theta(\cdot|x)}
\Bigg[
  \frac{\pi^{\text{training}}_\theta(y|x)}
       {\pi^{\text{inference}}_\theta(y|x)}
  \, R(x,y)\,
  \nabla_\theta \log \pi^{\text{training}}_\theta(y|x)
\Bigg]
$$

TRL exposes the Importance Sampling granularity level through the `vllm_importance_sampling_mode` configuration parameter where `"sequence_*"` modes implement a sequence-level importance sampling ratio and `"token_*"` a per-token ratio.

### The Art of Scaling Reinforcement Learning

**📜 Paper**: https://huggingface.co/papers/2510.13786

A systematic study that defines a framework for analyzing and predicting reinforcement learning scaling in large language models, identifies key design choices that affect compute efficiency and propose a best-practice recipe called ScaleRL.

You can partially reproduce the ScaleRL recipe using the [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) with the following configs:

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    loss_type=“cispo”，
    epsilon_high=5.0,
    代数=16，
    scale_rewards=“批量”，
    cast_lm_head_to_fp32=真
）
```

### It Takes Two: Your GRPO Is Secretly DPO

**📜 Paper**: https://huggingface.co/papers/2510.00977

Shows that GRPO's effectiveness stems from an implicit contrastive objective rather than accurate advantage estimation via large group sizes. This establishes a formal connection between GRPO and DPO, where group size only affects Monte Carlo estimators of the contrastive objective. The authors introduce 2-GRPO — using just two rollouts — which matches the performance of 16-GRPO at significantly lower training cost. Used in TRL via [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) with `num_generations=2`. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig、GRPOTrainer训练参数 = GRPOConfig(
    num_ Generations=2, # 论文中的最小两次部署案例 (2-GRPO)
    loss_type =“grpo”，
）
培训师 = GRPPOTrainer(
    ...,
    参数=训练参数，
）
```

### Soft Adaptive Policy Optimization

**📜 Paper**: https://huggingface.co/papers/2511.20347

Soft Adaptive Policy Optimization (SAPO), replaces hard clipping with a smooth, temperature-controlled gate that adaptively attenuates off-policy updates while preserving useful learning signals. Compared with GSPO and GRPO, SAPO is both sequence-coherent and token-adaptive. Like GSPO, SAPO maintains sequence-level coherence, but its soft gating forms a continuous trust region that avoids the brittle hard clipping band used in GSPO.

To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    loss_type =“萨波”，
    sapo_temper_pos=1.0, # 默认值
    sapo_temper_neg=1.05, # 默认值
    scale_rewards=“组”，
    ...
）
```

### DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models

**📜 Paper**: https://huggingface.co/papers/2512.02556

DeepSeek-V3.2 technical report introduces several techniques to enhance the performance of GRPO. In TRL we implement:

- The **Unbiased KL Estimate**, which corrects the K3 estimator (as used in the original GRPO implementation) to obtain an unbiased KL estimate using the importance-sampling ratio between the current policy  \\( \pi_\theta \\) and the behavior policy  \\( \pi_{\text{old}} \\).

$$
\mathrm{D}_{\mathrm{KL}}\!\left(\pi_\theta(o_{i,t}) \,\|\, \pi_{\text{ref}}(o_{i,t})\right) =
\textcolor{red}{\frac{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t}\mid q, o_{i,<t})}}
\left(
  \frac{\pi_{\text{ref}}(o_{i,t}\mid q, o_{i,<t})}{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}
  -
  \log \frac{\pi_{\text{ref}}(o_{i,t}\mid q, o_{i,<t})}{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}
  - 1
\right).
$$

This feature is enabled by default (`use_bias_correction_kl=True` in the [GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig)), so you only need to set `beta > 0`:

```蟒蛇
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    ...,
    beta=0.001, # 论文没有指定使用的值，因此我们使用“DeepSeek-R1 通过强化学习激励 LLM 中的推理”中的值
）
```

- The **Off-Policy Masking**, which stabilizes training by ignoring sequences where the policy performs poorly (negative advantage) **and** has drifted significantly from the old policy (high KL divergence).

The off-policy binary mask  \\(\textcolor{red}{M_{i,t}}\\) is defined as:

$$
\textcolor{red}{M_{i,t}} = \begin{cases}
0 & \text{if } \hat{A}_{i,t} < 0 \quad \text{and} \quad \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \log \frac{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}{\pi_\theta(o_{i,t} \mid q, o_{i,<t})} > \textcolor{blue}{\delta} \\
1 & \text{otherwise}
\end{cases}
$$

This mask is then applied to the GRPO loss as follows:

$$
\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left[ \min \left( \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,< t})} \hat{A}_{i,t}, \, \text{clip}\left( \frac{\pi_\theta(o_{i,t} \mid q, o_{i,< t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,< t})}, 1 - \epsilon, 1 + \epsilon \right) \hat{A}_{i,t} \right) \textcolor{red}{M_{i,t}} - \beta \mathbb{D}_{\text{KL}}\left[\pi_\theta \| \pi_{\text{ref}}\right] \right]
$$

To enable this feature, use the `off_policy_mask_threshold` (corresponding to  \\( \textcolor{blue}{\delta} \\)) in the [GRPOConfig](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOConfig):

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    ...,
    off_policy_mask_threshold=0.5，
）
```

While the paper doesn't specify a  \\( \textcolor{blue}{\delta} \\) value used, a good starting point could be  \\( \textcolor{blue}{\delta} = 0.5 \\). If training seems too conservative or too many sequences are masked, you can increase the value.
For reference,  \\( \textcolor{blue}{\delta} = 1.0 \\) corresponds to an average log-ratio divergence of 1 nat per token, i.e. on sequences where this threshold is exceeded, the old policy was on average  \\( e^1 \approx 2.7 \\) times more likely to generate these tokens than the current policy.

- The **Keep Sampling Mask** strategy, which keeps top-k/top-p sampling unbiased. The sampler draws each token from a truncated support  \\( \textcolor{red}{\mathcal{S}_{i,t}} \\), the tokens left after truncation, so the policy log-probability is renormalized over that same support:

$$
\log \pi_\theta(o_{i,t} \mid q, o_{i,<t}) = z_{o_{i,t}} - \log \sum_{v \in \textcolor{red}{\mathcal{S}_{i,t}}} e^{z_v}.
$$

Without it the importance ratio is biased low and the gradient keeps pushing probability mass onto tokens the sampler never draws, which collapses training. This is supported in the [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer): with `top_p < 1.0`, `top_k > 0` or `min_p > 0.0`, the rollout worker records each token's support from vLLM (>= 0.28, started with `--return-sampling-mask`, plus `--enable-scale-out` from vLLM 0.30) and the trainer renormalizes over it:

```蟒蛇
从 trl 导入 AsyncGRPOConfig

训练参数 = AsyncGRPOConfig(
    ...,
    顶部_p=0.95，
    顶部_k = 512，
）
```

It is also supported in the [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) with vLLM in colocate mode (>= 0.28): with `top_k > 0` and the importance sampling correction enabled (the default), vLLM returns each token's support and the trainer renormalizes over it:

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    ...,
    use_vllm=真，
    顶部_p=0.95，
    顶部_k = 512，
）
```

### GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization

**📜 Paper**: https://huggingface.co/papers/2601.05242

GDPO is a reinforcement learning optimization method designed for multi-reward training. While existing approaches commonly apply Group Relative Policy Optimization (GRPO) in multi-reward settings, the authors show that this leads to reward advantages collapse, reducing training signal resolution and causing unstable or failed convergence. GDPO resolves this issue by decoupling reward normalization across individual rewards, preserving their relative differences and enabling more faithful preference optimization. To enable GDPO for multi-reward RL training, simply set:

For a group of  \\( N \\) rewards and  \\( G \\) samples per group, GDPO normalizes each reward independently:

$$
A_n^{(i,j)} = \frac{r_n^{(i,j)} - \text{mean}\{r_n^{(i,1)}, \ldots, r_n^{(i,G)}\}}{\text{std}\{r_n^{(i,1)}, \ldots, r_n^{(i,G)}\} + \epsilon}
$$

The normalized group advantage is then aggregated across rewards:

$$
A^{(i,j)} = \sum_{n=1}^{N} w_n A_n^{(i,j)}
$$

The final per-batch normalization produces:

$$
\hat{A}^{(i,j)} = \frac{A^{(i,j)} - \text{mean}_{i',j'}\{A^{(i',j')}\}}{\text{std}_{i',j'}\{A^{(i',j')}\} + \epsilon}
$$

Here,  \\( \text{mean}_{i',j'}\{A^{(i',j')}\} \\) and  \\( \text{std}_{i',j'}\{A^{(i',j')}\} \\) denote statistics over all groups in the batch.

```蟒蛇
从 trl 导入 GRPOConfig


训练参数 = GRPOConfig(
    ...,
    multi_objective_aggregation =“normalize_then_sum”，
）
```

Note that this method only has an effect when training involve more than one reward function.

The authors provide a easy-to-use, slurm-free training example that enable the community to quickly validate GDPO’s effectiveness over GRPO, see [Experiment-"Aha" moment](https://github.com/NVlabs/GDPO/tree/main/trl-GDPO).

### Length-Unbiased Sequence Policy Optimization: Revealing and Controlling Response Length Variation in RLVR

**📜 Paper**: https://huggingface.co/papers/2602.05261

Length-Unbiased Sequence Policy Optimization (LUSPO) modifies GSPO by scaling each sequence's loss by its length. This corrects GSPO's gradient bias that penalizes longer responses. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 GRPOConfig训练参数 = GRPOConfig(
    loss_type=“luspo”，
    important_sampling_level="序列",
    epsilon=2e-3, # 论文第 5.1 节
    epsilon_high=2.5e-3, # 论文第 5.1 节
）
```

### VESPO: Variational Sequence-Level Soft Policy Optimization for Stable Off-Policy LLM Training

**📜 Paper**: https://huggingface.co/papers/2602.10693

VESPO addresses training instability in off-policy RL caused by policy staleness, asynchronous updates, and train-inference mismatches. Rather than relying on heuristic token-level clipping (GRPO) or sequence-length normalization (GSPO), VESPO derives a principled reshaping kernel from a variational framework. In practice, this yields a smooth, asymmetric Gamma weighting function that gracefully suppresses extreme sequence-level importance weights without introducing length bias.

$$
\mathcal{L}_{\text{VESPO}}(\theta) = - \mathbb{E}_{\tau \sim \mu} \left[ \underbrace{W(\tau)^{k} \cdot \exp\left(\lambda
(1 - W(\tau))\right)}_{\phi(W) \text{ detached }} \cdot \mathcal{A}(\tau) \cdot \log \pi_\theta(\tau) \right]
$$

with  \\( W(\tau) = \frac{\pi_\theta(\tau)}{\mu(\tau)} \\) the sequence level importance ratio, and  \\( \phi(W) \\) is detached from the computation graph to serve as a gradient scaling coefficient.

```python
从 trl 导入 GRPOConfig

训练参数 = GRPOConfig(
    loss_type=“vespo”，
    use_vllm=True, # 如果不使用任何令牌级别 `vllm_importance_sampling_correction` 方法，则为 False
    vllm_importance_sampling_mode="token_truncate", # VESPO默认校正模式，也支持`token_mask`
    vespo_k_pos=2.0, # 正优势的幂指数（论文第 3.4 节中的 c1）
    vespo_lambda_pos=3.0, # 积极优势的衰减因子（论文第 3.4 节中的 c2）
    vespo_k_neg=3.0, # 负优势的幂指数（论文第 3.4 节中的 c1）
    vespo_lambda_neg=2.0, # 负面优势的衰减因子（论文第 3.4 节中的 c2）
）
```

### Score Centering Stabilizes Off-policy Reinforcement Learning

**📜 Paper**: https://huggingface.co/papers/2609.20807

Under a training-inference mismatch, the score  \\( \nabla_\theta \log \pi_\theta \\) does not average to zero under the sampler  \\( \mu \\), so every update drifts the policy toward the sampler, by an amount that grows with the advantage. Score centering subtracts that expectation at every position, so a constant advantage no longer moves the policy:

$$
\nabla_\theta \mathcal{L} = - \mathbb{E}_{o \sim \mu} \left[ \hat{A} \left( f(r_t) \nabla_\theta \log \pi_\theta(o_t) - \mathbb{E}_{v \sim \mu} \left[ f(r_v) \nabla_\theta \log \pi_\theta(v) \right] \right) \right], \quad r_v = \frac{\pi_\theta(v)}{\mu(v)},
$$

with  \\( f \\) the importance weight of [Masked Importance Sampling](#masked-importance-sampling):  \\( f(r) = r \\) inside  \\( [C_{\min}, C_{\max}] \\) and  \\( 0 \\) outside. The inner expectation is taken over the sampler's most likely tokens at each position, whose log-probabilities it reports; on the rest of the vocabulary the sampler is taken as the trained policy rescaled to the remaining mass.

It is the default objective of the [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer), whose rollout worker requests the top log-probabilities of every generated token from vLLM:

```python
从 trl 导入 AsyncGRPOConfig训练参数 = AsyncGRPOConfig(
    ...,
    Score_centering=True, # 默认值； `False` 使用裁剪后的目标进行训练
    vllm_importance_sampling_clip_min=0.5, # 超参数C_min
    vllm_importance_sampling_clip_max=5.0, # 超参数C_max
    num_sampler_logprobs=8, # 期望被接管的每个位置的标记
）
```

### s3: Simple Scaling of Swarms via Cooperative Multi-agent RL

**📜 Paper**: https://huggingface.co/papers/2611.08615

s3 trains a team of agents that share one model and talk through a message board. A whole team episode gets one reward, \\( R = S \left(1 - \lambda \min\left(1, \frac{\sum_i |\tau_i|}{N L}\right)\right) \\), with  \\( S \\) the team's success and a token cost  \\( \lambda = 0.25 \\). Advantages are standardized over  \\( G \\) team attempts at the same problem, and every agent's tokens get its team's advantage. The [`async_grpo_s3_aggregation`](https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation) example reproduces the paper's information aggregation task with the [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer): one rollout is one team episode, its agents' turns become the team's training rows, `compute_advantages` divides each team's advantage by its length, and the trainer replaces TRL's per-micro-batch token mean with the paper's mean over the update's teams.

```sh
python 示例/async_grpo_s3_aggregation/async_grpo_s3_aggregation.py --vllm-url http://127.0.0.1:8000
```

## Optimal Advantage Regression

### Accelerating RL for LLM Reasoning with Optimal Advantage Regression

**📜 Paper**: https://huggingface.co/papers/2505.20686

A\*-PO (Optimal Advantage Regression) is a two-stage RL method for LLM reasoning that avoids both an online critic and multi-sample group rollouts. Stage 1 estimates the optimal value `V*(x) = β·log E_{y∼π_ref}[exp(r(x, y)/β)]` offline from reference-policy samples; Stage 2 performs on-policy updates with a single generation per prompt using a squared-error regression loss `(β·log(π(y|x)/π_ref(y|x)) − (r(x, y) − V*(x)))²`. This yields faster training and lower peak memory than PPO/GRPO/REBEL. The method assumes a binary verifiable reward and cannot exceed the reference policy's Pass@K. The official code can be found in [ZhaolinGao/A-PO](https://github.com/ZhaolinGao/A-PO). TRL shipped an implementation as `A2POTrainer` up to v1.19; it is no longer part of the library and remains available in the git history.

## Direct Preference Optimization

Papers relating to the [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer)

### Direct Preference Optimization: Your Language Model is Secretly a Reward Model

**📜 Paper**: https://huggingface.co/papers/2305.18290

Direct Preference Optimization (DPO) fine-tunes language models more efficiently and with better performance compared to reinforcement learning from human feedback (RLHF), by directly optimizing policy training based on human preferences. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type="sigmoid", #论文附录B中的损失
    per_device_train_batch_size=64, # 论文附录B中的batch size
    Learning_rate=1e-6, # 论文附录B中的学习率
    beta=0.1, # 论文附录B中的β
）
```

### SLiC-HF: Sequence Likelihood Calibration with Human Feedback

**📜 Paper**: https://huggingface.co/papers/2305.10425

Sequence Likelihood Calibration (SLiC) is shown to be an effective and simpler alternative to Reinforcement Learning from Human Feedback (RLHF) for learning from human preferences in language models. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type="hinge", # 论文第 2 节
    per_device_train_batch_size=512, #论文第3.2节中的batch size
    Learning_rate=1e-4, # 论文3.2节中的学习率
）
```

These parameters only appear in the [published version](https://openreview.net/pdf?id=0qSOodKmJaN)

### Statistical Rejection Sampling Improves Preference Optimization

**📜 Paper**: https://huggingface.co/papers/2309.06657

Proposes **RSO**, selecting stronger preference pairs via statistical rejection sampling to boost offline preference optimization; complements DPO/SLiC. They also introduce a new loss defined as:

$$
\mathcal{L}_{\text{hinge-norm}}(\pi_\theta)
= \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}
\left[
\max\left(0,\; 1 - \left[\gamma \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \gamma \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right]\right)
\right]
$$

To train with RSO-filtered data and the hinge-norm loss, you can use the following code:

```python
从 trl 导入 DPOConfig、DPOTrainer

数据集 = ...def rso_accept(example): # 替换为您的实际过滤器/评分逻辑
    返回示例[“rso_keep”]

train_dataset = train_dataset.filter(rso_accept)

训练参数 = DPOConfig(
    loss_type=“铰链”，
    beta=0.05, # 对应论文中的γ
）

培训师 = DPOTrainer(
    ...,
    参数=训练参数，
    训练数据集=训练数据集，
）
训练师.train()
```

### Beyond Reverse KL: Generalizing Direct Preference Optimization with Diverse Divergence Constraints

**📜 Paper**: https://huggingface.co/papers/2309.16240

Proposes  \(( f \\)-DPO, extending DPO by replacing the usual reverse-KL regularizer with a general \(( f \\)-divergence, letting you trade off mode-seeking vs mass-covering behavior (e.g. forward KL, JS,  \(( \alpha \\)-divergences). The only change is replacing the DPO log-ratio margin with an **f′ score**:

$$
\mathcal{L}_{f\text{-DPO}}(\pi_\theta)
= \mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}
\left[
-\log \sigma\left(
\beta \textcolor{red}{f'}\textcolor{red}{\Big(}\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)}\textcolor{red}{\Big)}
-
\beta \textcolor{red}{f'}\textcolor{red}{\Big(}\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\textcolor{red}{\Big)}
\right)
\right]
$$

Where  \\( f' \\) is the derivative of the convex function defining the chosen  \(( f \\)-divergence.

To reproduce:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type=“乙状结肠”，
    贝塔=0.1，
    f_divergence_type="js_divergence", # 或 "reverse_kl" (默认), "forward_kl", "js_divergence", "alpha_divergence"
    f_alpha_divergence_coef=0.5, # 仅当 f_divergence_type="alpha_divergence" 时使用
）
```

### A General Theoretical Paradigm to Understand Learning from Human Preferences

**📜 Paper**: https://huggingface.co/papers/2310.12036

Learning from human preferences can be written as a single KL-regularized objective over pairwise preference probabilities,

$$
\max_\pi ;\mathbb{E}\big[\Psi\left(p^*(y \succ y' \mid x)\right)\big] - \tau\mathrm{KL}(\pi||\pi_{\text{ref}}),
$$

which reveals RLHF and DPO as special cases corresponding to the logit choice of  \\( \Psi \\).
The paper shows that this logit transform amplifies near-deterministic preferences and effectively weakens KL regularization, explaining overfitting.
Using the **Identity transform (IPO)** avoids this pathology by optimizing preferences directly, without assuming a Bradley–Terry reward model.
To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type="ipo", # 论文第5.1节
    per_device_train_batch_size=90, # 论文第 C.1 节中的小批量大小
    Learning_rate=1e-2, # 论文C.1节中的学习率
）
```

These parameters only appear in the [published version](https://proceedings.mlr.press/v238/gheshlaghi-azar24a/gheshlaghi-azar24a.pdf)

### Towards Efficient and Exact Optimization of Language Model Alignment

**📜 Paper**: https://huggingface.co/papers/2402.00856

The paper shows that direct preference methods like DPO optimize the wrong KL direction, leading to blurred preference capture, and proposes EXO as an efficient way to exactly optimize the human‑preference alignment objective by leveraging reverse KL probability matching rather than forward KL approximations. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig训练参数 = DPOConfig(
    loss_type="exo_pair", # 论文第3.2节
    # 来自论文的 B 部分
    per_device_train_batch_size=64，
    学习率=1e-6,
    贝塔=0.1，
）
```

### Noise Contrastive Alignment of Language Models with Explicit Rewards

**📜 Paper**: https://huggingface.co/papers/2402.05369

The paper reframes language-model alignment as a *noise-contrastive classification* problem, proposing InfoNCA to learn a policy from explicit rewards (or preferences) by matching a reward-induced target distribution over responses, and showing DPO is a special binary case. It then introduces NCA, which adds an absolute likelihood term to prevent the likelihood collapse seen in purely relative (contrastive) objectives.

With pairwise preferences, treat the chosen/rejected \\( K=2 \\), define scores \\( r=\beta(\log\pi_\theta-\log\pi_{\text{ref}}) \\), and apply the NCA preference loss \\( -\log\sigma(r_w)-\tfrac12\log\sigma(-r_w)-\tfrac12\log\sigma(-r_l) \\).

To reproduce the paper's setting, use this configuration:

```蟒蛇
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type =“nca_pair”，
    # 来自论文的 C 部分
    per_device_train_batch_size=32，
    学习率=5e-6,
    贝塔=0.01，
）
```

### Provably Robust DPO: Aligning Language Models with Noisy Feedback

**📜 Paper**: https://huggingface.co/papers/2403.00409

DPO breaks under noisy human preferences because label flips bias the objective. Robust DPO fixes this by analytically debiasing the DPO loss under a simple noise model, with provable guarantees.

$$
\mathcal{L}_{\text{robust}}(\pi_\theta) = \frac{(1-\varepsilon)\mathcal{L}_{\text{DPO}}(y_w, y_l) - \varepsilon\mathcal{L}_{\text{DPO}}(y_l, y_w)}
{1-2\varepsilon}
$$

Where  \\( \mathcal{L}_{\text{DPO}} \\) is the DPO loss defined in [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](#direct-preference-optimization-your-language-model-is-secretly-a-reward-model) and  \\( \varepsilon \\) is the probability of a label flip.

This single correction turns noisy preference data into an unbiased estimator of the clean DPO objective.

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type=“鲁棒”，
    per_device_train_batch_size=16, #论文B节中的batch size
    Learning_rate=1e-3, # 论文B部分的学习率
    beta=0.1, # 论文B节中的β，
    max_length=512, # 论文B节的最大长度
    label_smoothing=0.1 # 论文第 6 节中的标签平滑 $\varepsilon$
）
```

### Binary Classifier Optimization for Large Language Model Alignment

**📜 Paper**: https://huggingface.co/papers/2404.04656

Theoretical analysis and a new algorithm, Binary Classifier Optimization, explain and enhance the alignment of large language models using binary feedback signals. To reproduce the paper's setting, use this configuration:

BCO reframes language-model alignment as behavioral cloning from an optimal reward-weighted distribution, yielding simple supervised objectives that avoid RL while remaining theoretically grounded.
It supports both unpaired reward data and pairwise preference data, with a reward-shift–invariant formulation that reduces to a DPO-style loss in the preference setting.

For the pairwise preference setting, the BCO loss is defined as:

$$
\mathcal{L}_{\text{bco\_pair}}(\pi_\theta) =
\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}}
\left[
-\log \sigma\Big(
\beta[(\log\pi_\theta-\log\pi_{\text{ref}})(y_w)
-
(\log\pi_\theta-\log\pi_{\text{ref}})(y_l)]
\Big)
\right]
$$

To reproduce the paper in this setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type =“bco_pair”，
    # 来自论文的 C 部分
    per_device_train_batch_size=128，
    学习率=5e-7,
    贝塔=0.01，
）
```

### Learn Your Reference Model for Real Good Alignment

**📜 Paper**: https://huggingface.co/papers/2404.09656

Trust Region DPO (TR-DPO) updates the reference policy during training, demonstrating effectiveness against DPO on the Anthropic HH and TLDR datasets, outperforming DPO by up to 19% measured by automatic evaluation with GPT-4, improving coherence, correctness, level of detail, helpfulness, and harmlessness. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig训练参数 = DPOConfig(
    sync_ref_model=True, # 启用 TR-DPO（本文第 3 节）
    ref_model_mixup_alpha=0.6, # α软更新权重（论文表1）
    ref_model_sync_steps=512, # τ 更新频率，以步为单位（论文表 1）
    beta=0.05, # β温度（论文表1）
    Learning_rate=1e-6, # 学习率（论文表2）
    num_train_epochs=1, # 论文表2
    max_length=1024, # 最大tokens长度（论文表2）
    max_grad_norm=2, # 最大梯度范数（论文表2）
    Warmup_steps=100, # 预热步骤（论文表2）
）
```

### Iterative Reasoning Preference Optimization

**📜 Paper**: https://huggingface.co/papers/2404.19733

Iterative RPO improves reasoning by repeatedly generating chain-of-thought candidates, building preference pairs from correct vs. incorrect answers, and training with a DPO + NLL objective. The extra NLL term is key for learning to actually generate winning traces.

TRL can express the DPO + NLL objective by mixing `"sigmoid"` (DPO) with `"sft"` (NLL):

```python
从 trl 导入 DPOConfig、DPOTrainer

训练参数 = DPOConfig(
    loss_type=["sigmoid", "sft"],
    loss_weights=[1.0, 1.0], # 论文中的alpha，推荐值为1.0
）
培训师 = DPOTrainer(
    ...,
    参数=训练参数，
）
```

Note that the paper uses an iterative loop: each iteration regenerates CoT candidates with the current model, then retrains on fresh preference pairs. TRL does not automate that loop for you.

### Self-Play Preference Optimization for Language Model Alignment

**📜 Paper**: https://huggingface.co/papers/2405.00675

A self-play method called SPPO for language model alignment achieves state-of-the-art performance by approximating Nash equilibrium policy in a constant-sum game setting, outperforming other approaches with limited data. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type =“sppo_hard”，
    # 来自论文第 5 节
    β=0.001, # β = η^−1
    per_device_train_batch_size=64，
    学习率=5e-7,
）
```

### Provably Mitigating Overoptimization in RLHF: Your SFT Loss is Implicitly an Adversarial Regularizer

**📜 Paper**: https://huggingface.co/papers/2405.16436

Regularized Preference Optimization (RPO) mitigates overoptimization in RLHF by fusing the DPO loss with the SFT loss, provably preventing the policy from choosing actions with spurious high proxy rewards. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig训练参数 = DPOConfig(
    loss_type=["sigmoid", "sft"], # RPO 损失 = DPO + SFT（论文第 5 节）
    loss_weights=[1.0, 0.005], # 论文附录E.1中的η=0.005 SFT权重
    beta=0.01,#论文附录E.1中的β
    Learning_rate=5e-7, # 论文附录E.1中的学习率
    num_train_epochs=1, # 论文附录E.1
）
```

### Distributional Preference Alignment of LLMs via Optimal Transport

**📜 Paper**: https://huggingface.co/papers/2406.05882

Alignment via Optimal Transport (AOT) aligns large language models distributionally by penalizing violations of stochastic dominance between positive and negative sample distributions, achieving state-of-the-art performance on alignment benchmarks. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type =“aot”，
    beta=0.01, # 来自图 2 的标题
）
```

or, for the unpaired version:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type =“aot_unpaired”，
    beta=0.01, # 来自图 2 的标题
）
```

There is no additional hyperparameter in the paper.

### Discovering Preference Optimization Algorithms with and for Large Language Models

**📜 Paper**: https://huggingface.co/papers/2406.08414

An LLM-driven method automatically discovers performant preference optimization algorithms, leading to a new algorithm called DiscoPOP that blends logistic and exponential losses. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type="discopop",
    per_device_train_batch_size=64, # 论文第 B.1 节中的批量大小
    Learning_rate=5e-7, # 论文B.1节中的学习率
    beta=0.05, # 论文B.1节中的β，
    discopop_tau=0.05 # 论文 E 节中的 τ
）
```

### WPO: Enhancing RLHF with Weighted Preference Optimization

**📜 Paper**: https://huggingface.co/papers/2406.11827

WPO reweights preference pairs by their policy probabilities to reduce the off-policy gap in DPO-style training. The loss is:

$$
\mathcal{L}_{\text{WPO}} = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}} \left[ \textcolor{red}{w(x, y_w) w(x, y_l)} \log p(y_w \succ y_l \mid x) \right]
$$

where the weight  \\( w(x, y) \\) is defined as:

$$
w(x, y) = \exp\left(\frac{1}{|y|}\sum_{t=1}^{|y|} \log \frac{\pi_\theta(y_t \mid x, y_{<t})}{\sum_{v \in \mathcal{V}} \pi_\theta(v \mid x, y_{<t})^2}\right)
$$

To reproduce the paper's setting, use this configuration:

```蟒蛇
从 trl 导入 DPOConfig训练参数 = DPOConfig(
    loss_type="sigmoid", # 论文中使用的DPO损失
    beta=0.01, # 论文第 4 节
    use_weighting=真，
）
```

### Anchored Preference Optimization and Contrastive Revisions: Addressing Underspecification in Alignment

**📜 Paper**: https://huggingface.co/papers/2408.06266

CLAIR and APO enhance LLM alignment through more contrastive preference pairs and controlled alignment objectives, improving model performance close to GPT4-turbo. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type="apo_zero", # 论文第 4 节
    per_device_train_batch_size=64, # 论文第 B.1 节中的批量大小
    Learning_rate=2e-7, #论文5.2节中的学习率
    beta=0.1, # 论文第 5.2 节中的 β，
）
```

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type="apo_down", # 论文第 4 节
    per_device_train_batch_size=64, # 论文第 B.1 节中的批量大小
    Learning_rate=2e-7, #论文5.2节中的学习率
    beta=0.1, # 论文第 5.2 节中的 β，
）
```

These parameters only appear in the [published version](https://aclanthology.org/2025.tacl-1.22.pdf)

### Length Desensitization in Direct Preference Optimization

**📜 Paper**: https://huggingface.co/papers/2409.06411

Shows that standard DPO is inherently length-sensitive, which often pushes models toward overly long or verbose generations. The paper proposes LD-DPO, which modifies the sequence log-prob aggregation by splitting the longer response into a shared prefix (up to the shorter response length) and an excess tail, then downweighting the tail with a factor  \\( \alpha \in [0,1] \\):

$$
\log \pi_\theta(y_{\text{long}}|x) = \log \pi_\theta(y_{1:l_p}|x) + \alpha \cdot \log \pi_\theta(y_{l_p+1:l}|x, y_{1:l_p}),
\quad
l_p=\min(|y_w|,|y_l|).
$$

Setting  \\( \alpha=1 \\) recovers standard DPO; smaller  \\( \alpha \\) reduces verbosity while preserving preference quality.
The optimal  \\( \alpha \\) depends on the model family and whether you’re training a base vs. instruct model, but the paper suggests  \\( \alpha=0.5 \\) as a strong default starting point.

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    ld_alpha=0.5,
）
```

### Enhancing the Reasoning Ability of Multimodal Large Language Models via Mixed Preference Optimization

**📜 Paper**: https://huggingface.co/papers/2411.10442

Introduces Mixed Preference Optimization (MPO) to improve multimodal reasoning in MLLMs, addressing distribution shift and weak Chain-of-Thought (CoT) after standard pre-training and SFT. The paper contributes (1) MMPR, an automated pipeline for high-quality multimodal preference data, and (2) MPO, a combined preference objective (pairwise + BCO-style + SFT) that boosts CoT. InternVL2-8B-MPO reaches 67.0 on MathVista (+8.7 over InternVL2-8B), comparable to the 10× larger InternVL2-76B. Used in TRL via [DPOConfig](/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig) with composite loss. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 DPOConfig训练参数 = DPOConfig(
    loss_type=["sigmoid", "bco_pair", "sft"], # ℒ = w_p·ℒ_p + w_q·ℒ_q + w_g·ℒ_g （论文第 3.2 节）
    loss_weights=[0.8, 0.2, 1.0], # w_p, w_q, w_g 损失权重（论文第7节）
    Learning_rate=5e-6, # 学习率（论文第7节）
）
```

### TÜLU 3: Pushing Frontiers in Open Language Model Post-Training

**📜 Paper**: https://huggingface.co/papers/2411.15124

The length-normalized sigmoid loss addresses length bias in DPO by dividing chosen and rejected log-ratio scores by their respective completion lengths before computing the Bradley-Terry loss. This per-token normalization was introduced in [SimPO](https://huggingface.co/papers/2405.14734) (Appendix I "DPO w/ LN" ablation) as an average log-probability reward for a reference-free setting, and was later adopted for standard reference-model-based DPO in post-training recipes such as [Tülu 3](https://huggingface.co/papers/2411.15124) (Section 4.3). The loss is:

$$
\mathcal{L}_{\text{sigmoid\_norm}} = -\log\sigma\!\left(\beta \left({\color{red}\frac{1}{|y_w|}}\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - {\color{red}\frac{1}{|y_l|}}\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\right)\right),
$$
which can be set with:

```蟒蛇
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type =“sigmoid_norm”，
）
```

### Unbiased Alignment for Large Language Models with Noisy Preferences

**📜 Paper**: https://huggingface.co/papers/2607.03248

This paper models preference noise as labels flipped with probability  \\( \varepsilon \\) and inverts this transition, so that the policy trained on noisy preferences has the same optimum as with clean preferences. TRL implements the normalized form of the resulting Unbiased DPO (UDPO) loss, called α-UDPO in the paper:

$$
\mathcal{L}_{\text{UDPO}} = -\alpha \log \frac{e^{z} + a}{e^{z} + 1}, \quad z = \beta \left( \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right), \quad a = \frac{\varepsilon}{1 - \varepsilon}, \quad \alpha = \frac{1 + \sqrt{a}}{1 - \sqrt{a}},
$$

which is the DPO loss for  \\( a = 0 \\). The constant  \\( \alpha \\) keeps the maximum gradient magnitude at 1, as for DPO. Unlike [Robust DPO](#provably-robust-dpo-aligning-language-models-with-noisy-feedback), the paper shows that the optimum stays unbiased when the true flip probability is lower than the assumed  \\( \varepsilon \\) (Corollary 4.7), so  \\( \varepsilon \\) does not have to be estimated exactly. In TRL,  \\( \varepsilon \\) is set with `label_smoothing`. To use  \\( a = 0.8 \\), the value the paper recommends to practitioners:

```python
从 trl 导入 DPOConfig

训练参数 = DPOConfig(
    loss_type=“udpo”，
    label_smoothing=4 / 9, # 翻转概率 ε，对于 a = ε / (1 - ε) = 0.8，如论文附录 B.1 中建议的
    beta=0.1，# 0.1 表示 HH 和 UltraFeedback，0.5 表示 TL;DR（论文附录 B.1）
    Learning_rate=5e-6, # 5e-6 表示 Llama-3.2-3B 和 Qwen3-1.7B，1e-6 表示 8B 模型（论文附录 B.1）
    num_train_epochs=3, # 论文附录B.1
    per_device_train_batch_size=16, # 8 个 GPU 上的总批量大小为 128（论文附录 B.1）
    max_grad_norm=10.0, # 论文附录B.1
    Warmup_ratio=0.1, # 论文附录B.1
）
```

## Kahneman–Tversky Optimization

Papers relating to the [KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer)

### KTO: Model Alignment as Prospect Theoretic Optimization

**📜 Paper**: https://huggingface.co/papers/2402.01306

KTO derives an alignment objective from prospect theory and learns directly from **binary** human feedback (liked/disliked), matching or surpassing DPO-style methods while handling imbalanced/noisy signals well.
To reproduce the paper's setting, you can use the default configuration of [KTOTrainer](/docs/trl/v1.20.0/en/kto_trainer#trl.KTOTrainer):

```蟒蛇
从 trl 导入 KTOConfig、KTOTrainer
从 Transformer 导入 AutoModelForCausalLM、AutoTokenizer模型 = AutoModelForCausalLM.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(model_id)

训练师 = KTOTrainer(
    型号=型号，
    处理类=分词器，
    args=KTOConfig(),
    训练数据集=...,
）
训练师.train()
```

## Supervised Fine-Tuning

Papers relating to the [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)

### TailSFT: Filtered Fine-Tuning Improves Post-Training Performance

**📜 Paper**: https://huggingface.co/papers/2608.25756

TailSFT preserves response coverage for subsequent reinforcement learning by filtering the sequences whose length-normalized loss has improved the most relative to the initial policy. The [`tail_sft_gsm8k`](https://github.com/huggingface/trl/tree/main/examples/tail_sft_gsm8k) example implements the paper's distributed selection-batch filtering by subclassing [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer). It records each sequence's initial-policy loss before training and filters examples independently in every selection batch.

```sh
python 示例/tail_sft_gsm8k/tail_sft.py
```

### EMA Without the Lag: Bias-Corrected Iterate Averaging Schemes

**📜 Paper**: https://huggingface.co/papers/2508.00180

Bias-Corrected Exponential Moving Average (BEMA) improves the stability and efficiency of language model fine-tuning by reducing stochasticity and eliminating bias. To use BEMA with SFT as described in the paper, you can use the [BEMACallback](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.BEMACallback):

```蟒蛇
从 trl 导入 BEMACallback、SFTTrainer

训练师 = SFTTrainer(
    ...
    回调=[BEMACallback()],
）
```

### On the Generalization of SFT: A Reinforcement Learning Perspective with Reward Rectification

**📜 Paper**: https://huggingface.co/papers/2508.05629

Dynamic Fine-Tuning (DFT) improves the generalization of Large Language Models (LLMs) by dynamically rescaling gradients, outperforming standard Supervised Fine-Tuning (SFT) and showing competitive results in offline reinforcement learning.

$$
\mathcal{L}_{\text{DFT}}(\theta) = \mathbb{E}_{(x,y) \sim \mathcal{D}} \left[ - \sum_{t=1}^{|y|} \textcolor{red}{\text{sg}\big(\pi_\theta(y_t \mid y_{<t}, x)\big)} \; \log \pi_\theta(y_t \mid y_{<t}, x) \right]
$$

where  \\( \text{sg}(\cdot) \\) is the stop-gradient operator. To use DFT with SFT as described in the paper, you can use the `loss_type="dft"` argument:

```蟒蛇
从 trl 导入 SFTConfig

训练参数 = SFTConfig(
    loss_type=“dft”，
    ...
）
```

To closely match the paper’s setup, you can use the following configuration (see Sec. 4.1). Authors also mention that the hyperparameters are not very sensitive (Sec. 4.3):

```python
SFT配置(
    loss_type=“dft”，
    学习率=5e-5,
    最大长度=2048，
    # 目标批量大小256;通过每台设备批次 8 * 梯度累积 32 实现
    per_device_train_batch_size=8，
    梯度累积步数=32，
）
```

### Fewer Truncations Improve Language Modeling

**📜 Paper**: https://huggingface.co/papers/2404.10830

The paper shows that the standard concatenate-then-split preprocessing (`packing_strategy="wrapped"`) used for LLM training causes many documents to be arbitrarily truncated, which harms learning. It proposes packing document chunks into context windows using a Best-Fit Decreasing bin-packing algorithm, greatly reducing truncation while keeping high token utilization and improving model performance. TRL implements this as the `"bfd_split"` packing strategy in [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig). For more details on packing, see the [SFT documentation](sft_trainer#packing).

```python
从 trl 导入 SFTConfig

训练参数 = SFTConfig(
    包装=真实，
    包装策略=“bfd_split”，
    最大长度=4096，
）
```

### Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer

**📜 Paper**: https://huggingface.co/papers/1910.10683

The T5 paper proposes a unified text-to-text framework for transfer learning and introduces **sequence packing** (Section 3.5.2): grouping multiple short sequences into fixed-length blocks to reduce padding and improve training efficiency. Packing is supported in TRL via [SFTConfig](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTConfig) with the [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer). To enable packing with TRL, use this configuration:

```python
从 trl 导入 SFTConfig训练参数 = SFTConfig(
    Packing=True, # 启用序列打包（论文第 3.5.2 节）
    max_length=512, # 打包序列长度（论文第 3.5.2 节）
）
```

### Reparameterizing Uniform Diffusion Models: the Leave-One-Out Denoiser

**📜 Paper**: https://huggingface.co/papers/2605.22765

For uniform discrete diffusion models, the usual plug-in cross-entropy does not learn the plain denoiser \\( \mathbb{E}[X_0 \mid X_t] \\) but the leave-one-out (LOO) posterior, which predicts each token without using its own corrupted value. The paper derives exact conversions between the denoiser, the LOO posterior, and the score, so a network can be trained as either parameterization with the same cross-entropy. Given logits \\( f_\theta \\) whose softmax parameterizes the LOO posterior, the denoiser used in the loss is

$$
d_\theta(x_t, t)^\ell = \mathrm{softmax}\!\left( f_\theta(x_t, t)^\ell + \log\!\left(1 + \frac{K\,\alpha_t}{1 - \alpha_t}\, x_t^\ell\right) \right),
$$

i.e. an additive correction on the logit of the observed token, where \\( K \\) is the vocabulary size and \\( \alpha_t \\) the probability the uniform forward keeps the clean token. The paper reports that the LOO parameterization consistently improves generation. The block-diffusion SFT example [`examples/sft_diffusion_gemma/sft_diffusion_gemma.py`](https://github.com/huggingface/trl/blob/main/examples/sft_diffusion_gemma/sft_diffusion_gemma.py) exposes both parameterizations via `--model_prediction_type` (`mean` for the plain denoiser, matching the released checkpoint, or `mean_loo` for the LOO posterior):

```bash
torchrun --nproc_per_node 8 个示例/sft_diffusion_gemma/sft_diffusion_gemma.py \
    --deepspeed 示例/deepspeed_configs/zero3.json \
    --use_peft \
    --activation_checkpointing \
    --model_prediction_type Mean_loo \
    --output_dir 扩散gemma-26B-A4B-it-gsm8k-lora
```

### Reducing Activation Recomputation in Large Transformer Models

**📜 Paper**: https://huggingface.co/papers/2205.05198

Full activation checkpointing recomputes every op in a checkpointed region during backward, including attention, even though only a few ops (attention among them) account for most of the recomputation cost relative to the memory they'd cost to keep. The paper's selective activation recomputation checkpoints only those expensive ops instead of the whole region. TRL implements this as selective activation checkpointing (SAC) for [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer), saving the attention output during the forward pass so backward does not recompute it:

```python
从 trl 导入 SFTConfig

训练参数 = SFTConfig(
    activation_checkpointing=真，
    activation_checkpointing_kwargs={"selective": True},
）
```

## Parameter-Efficient Fine-Tuning (PEFT)

For general details on using PEFT with TRL, please refer to the [PEFT Integration](peft_integration) guide.

### LoRA: Low-Rank Adaptation of Large Language Models

**📜 Paper**: https://huggingface.co/papers/2106.09685

Low-Rank Adaptation (LoRA) reduces the number of trainable parameters and GPU memory usage in large-scale pre-trained models while maintaining or improving performance on downstream tasks. TRL integrates LoRA via the [PEFT library](https://huggingface.co/docs/peft/index) and can be easily enabled in any TRL trainer by passing a [LoraConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/lora#peft.LoraConfig) to the `peft_config` argument. Here is an example of using LoRA with the [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer):

```python
从 trl 导入 SFTTrainer
从 peft 导入 LoraConfig

训练师 = SFTTrainer(
    ...,
    peft_config=LoraConfig(),
）
```

### DoRA: Weight-Decomposed Low-Rank Adaptation

**📜 Paper**: https://huggingface.co/papers/2402.09353

Weight-Decomposed Low-Rank Adaptation (DoRA) can improve the performance of LoRA, especially at low ranks. DoRA decomposes pre-trained weight into two component: magnitude and direction. Direction is handled by normal LoRA, and magnitude is learnable parameters. TRL integrate DoRA via the [PEFT library](https://huggingface.co/docs/peft/index) and can be easily enable through setting `use_dora=True` to the [LoraConfig](https://huggingface.co/docs/peft/v0.22.0/en/package_reference/lora#peft.LoraConfig).

``` 蟒蛇
从 peft 导入 LoraConfig

配置 = LoraConfig(use_dora=True, ...)
```

## Reinforce Leave-One-Out

Papers relating to the [RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer)

### Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs

**📜 Paper**: https://huggingface.co/papers/2402.14740

RLOO is a variant of REINFORCE that reduces variance by using leave-one-out baselines. It computes rewards by comparing each sample against the average of all other samples in the batch, providing more stable gradients than standard REINFORCE. To reproduce the paper's setting, use this configuration:

```python
从 trl 导入 RLOOConfig训练参数 = RLOOConfig(
    per_device_train_batch_size=512, # 论文的 C 节训练细节
    steps_per_ Generation=2, # 论文的 C 部分训练细节
    beta=0.03, # 论文的 C 部分训练细节
    num_ Generations=2, # 不同论文的实验 num_ Generations={2,4}
    Learning_rate=1e-6, # 论文的 C 部分训练细节
）
```

### REINFORCE++: A Simple and Efficient Approach for Aligning Large Language Models

**📜 Paper**: https://huggingface.co/papers/2501.03262

REINFORCE++ is an enhanced variant of the classical REINFORCE algorithm that incorporates key optimization techniques from PPO while eliminating the need for a critic network. It achieves simplicity, enhanced training stability, and reduced computational overhead through global advantage normalization across the entire batch. To approximate the paper's setting with the [RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer), use this configuration:

```python
从 trl 导入 RLOOConfig

训练参数 = RLOOConfig(
    Normalize_advantages=True, # 全局优势标准化，REINFORCE++的核心
）
```

## Odds Ratio Preference Optimization

Papers relating to the [experimental.orpo.ORPOTrainer](/docs/trl/v1.20.0/en/orpo_trainer#trl.experimental.orpo.ORPOTrainer)

### ORPO: Monolithic Preference Optimization without Reference Model

**📜 Paper**: https://huggingface.co/papers/2403.07691

The introduction of a reference model-free monolithic odds ratio preference optimization algorithm (ORPO) enhances preference alignment during supervised fine-tuning, surpassing larger models in key evaluations. To reproduce the paper's setting, use this configuration:

```蟒蛇
从 trl.experimental.orpo 导入 ORPOConfig

训练参数 = ORPOConfig(
    beta=0.1, # λ 优势比损失权重（论文表7，Mistral-ORPO-β）
    Learning_rate=5e-6, # 学习率（论文附录C）
    lr_scheduler_type="inverse_sqrt", # 调度程序（论文附录C）
    num_train_epochs=5, # 论文附录C
    Warmup_steps=200, # 热身步骤（论文附录C）
    per_device_train_batch_size=8, # 批量大小（论文附录C）
）
```

## Contrastive Preference Optimization

Papers relating to the [experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer)

### Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation

**📜 Paper**: https://huggingface.co/papers/2401.08417

Introduces Contrastive Preference Optimization (CPO), a preference-based method for machine translation that trains models to avoid adequate-but-imperfect translations instead of mimicking references as in SFT. The paper analyzes limitations of SFT on MT (including reference quality issues) and shows that applying CPO to ALMA with only 22K parallel sentences yields ALMA-R, which matches or exceeds WMT competition winners and GPT-4 on WMT'21–WMT'23. Used in TRL via [experimental.cpo.CPOTrainer](/docs/trl/v1.20.0/en/cpo_trainer#trl.experimental.cpo.CPOTrainer). To reproduce the paper's setting, use this configuration:

```python
从 trl.experimental.cpo 导入 CPOConfig训练参数 = CPOConfig(
    loss_type="sigmoid", # 偏好学习损失（论文第 3 节）
    cpo_alpha=1.0, # NLL 正则化器权重（论文第 3 节）
    beta=0.1, # β温度（论文第4.2节）
    Learning_rate=1e-4, # 学习率（官方代码）
    lr_scheduler_type="inverse_sqrt", # 调度器（官方代码）
    num_train_epochs=1, # 论文第4.2节
    Warmup_ratio=0.01, # 预热比率（论文第4.2节）
    max_length=512, # 最大序列长度（论文第 4.2 节）
）
```

### SimPO: Simple Preference Optimization with a Reference-Free Reward

**📜 Paper**: https://huggingface.co/papers/2405.14734

SimPO is a simpler yet more effective preference optimization approach that uses the average log probability of a sequence as the implicit reward, eliminating the need for a reference model. It introduces a target reward margin to the Bradley-Terry objective to encourage a larger margin between winning and losing responses. To reproduce the paper's setting, use this configuration:

```python
从 trl.experimental.cpo 导入 CPOConfig

训练参数 = CPOConfig(
    loss_type="simpo", # SimPO 损失（论文第 3 节）
    cpo_alpha=0.0, # SimPO 没有 BC 正则化器
    beta=2.5, # 论文附录B中的β
    simpo_gamma=1.375, # γ目标奖励裕度，来自论文附录B中的γ/β=0.55
    Learning_rate=1e-6, # 论文附录B中的学习率
    num_train_epochs=1, # 论文附录B
）
```

### AlphaPO -- Reward shape matters for LLM alignment

**📜 Paper**: https://huggingface.co/papers/2501.03884

AlphaPO is a new Direct Alignment Algorithms (DAAs) method that leverages an alpha-parameter to help change the shape of the reward function beyond the standard log reward. AlphaPO helps maintain fine-grained control over likelihood displacement and over-optimization. To reproduce the paper's setting, use this configuration:

```python
从 trl.experimental.cpo 导入 CPOConfig# 来自论文表 3 的 Mistral-Instruct
训练参数 = CPOConfig(
    loss_type =“阿尔法波”，
    α=0.25，
    贝塔=2.5，
    simpo_gamma=0.1,
    学习率=7e-7,
    ...
）
```

## Triple Preference Optimization

### Triple Preference Optimization: Achieving Better Alignment using a Single Step Optimization

**📜 Paper**: https://huggingface.co/papers/2405.16681

Introduces Triple Preference Optimization (TPO), a preference learning method that aligns an LLM with three responses per prompt — a gold (`reference`) completion, a preferred (`chosen`) completion and a dispreferred (`rejected`) completion — in a single optimization step. TPO combines a contrastive objective on the (chosen, rejected) pair with a supervised NLL term on the gold response, removing the need for a separate SFT stage and the reference model used in DPO. TRL shipped an implementation as `TPOTrainer` up to v1.16; it is no longer part of the library and remains available in the git history.

## Nash Learning from Human Feedback

### Nash Learning from Human Feedback

**📜 Paper**: https://huggingface.co/papers/2312.00886

Introduces Nash-MD, an alternative to standard RLHF that learns a preference model conditioned on two inputs and finds a policy at the Nash equilibrium. Instead of optimizing against a reward model, Nash-MD produces policies that consistently generate responses preferred over those of any competing policy. The algorithm is based on mirror descent principles. TRL shipped an implementation as `NashMDTrainer` up to v1.13; it is no longer part of the library and remains available in the git history.

## Reward Modeling

Papers relating to the [RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer)

### Helping or Herding? Reward Model Ensembles Mitigate but do not Eliminate Reward Hacking

**📜 Paper**: https://huggingface.co/papers/2312.09244

This paper proposed an auxiliary loss function designed to directly learn a centered reward model. This auxiliary loss minimizes the squared sum of the rewards, encouraging the model to naturally produce mean-zero outputs and thereby resolving the issue of underdetermination.

$$
\mathcal{L}(\theta) = - \mathbb{E}_{(x,y^+,y^-) \sim \mathcal{D}} \left[ \log \sigma(r_\theta(x, y^+) - r_\theta(x, y^-)) \textcolor{red}{- \eta \cdot (r_\theta(x, y^+) + r_\theta(x, y^-))^2} \right].
$$

To use this auxiliary loss with [RewardTrainer](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardTrainer), you can use the `center_rewards_coefficient` argument in [RewardConfig](/docs/trl/v1.20.0/en/reward_trainer#trl.RewardConfig) as follows:

```python
从 trl 导入 RewardConfig

训练参数 = RewardConfig(
    center_rewards_coefficient=0.01, # 论文中的 η
    ...
）
```

### Llama 2: Open Foundation and Fine-Tuned Chat Models

**📜 Paper**: https://huggingface.co/papers/2307.09288

In this paper, the authors propose to leverage their preference ratings being decomposed as a scale of four points (e.g., _significantly better_) to provide more informative feedback to the reward model. This is done by adding a margin to the loss function, which encourages the reward model to assign larger gaps in scores for pairs with higher preference ratings.

$$
\mathcal{L}(\theta) = - \mathbb{E}_{(x,y^+,y^-,\textcolor{red}{m}) \sim \mathcal{D}} \left[ \log \sigma(r_\theta(x, y^+) - r_\theta(x, y^-) \textcolor{red}{- m}) \right].
$$

You can add a margin to the loss by adding a `margin` column to the dataset. The following example shows how to set up a the "Margin Small" setting of the paper.

```python
def add_margin（示例）：
    利润偏好 = {
        “明显更好”：1.0，
        “更好”：2.0/3.0，
        “稍微好一点”：1.0/3.0，
        “好一点/不确定”：0.0，
    }
    返回 {“margin”：preference_to_margin[example[“preference_label”]]}

数据集 = dataset.map(add_margin)
```

## Online Direct Preference Optimization

Papers relating to the [experimental.online_dpo.OnlineDPOTrainer](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOTrainer)

### Direct Language Model Alignment from Online AI Feedback

**📜 Paper**: https://huggingface.co/papers/2402.04792

Online DPO improves direct alignment from preferences methods by providing real-time feedback from a model, outperforming both DPO and PPO methods.

To use Online DPO, you can use the [experimental.online_dpo.OnlineDPOTrainer](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOTrainer).

### Exploratory Preference Optimization: Harnessing Implicit Q*-Approximation for Sample-Efficient RLHF

**📜 Paper**: https://huggingface.co/papers/2405.21046

XPO augments the DPO objective with a novel and principled exploration bonus, empowering the algorithm to explore outside the support of the initial model and human feedback data. It is a one-line change to online DPO that is provably sample-efficient and converges to a near-optimal language model policy. TRL shipped an implementation as `XPOTrainer` up to v1.13; it is no longer part of the library and remains available in the git history.

## Distillation

Papers relating to training a student model with the help of a teacher model.

### On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes

**📜 Paper**: https://huggingface.co/papers/2306.13649

Introduces Generalized Knowledge Distillation (GKD), which addresses distribution mismatch in KD for auto-regressive models by training the student on its own generated outputs with teacher feedback, instead of a fixed set of sequences. GKD supports flexible loss functions (e.g. beyond KL when the student cannot match the teacher) and integrates with RL fine-tuning (RLHF). The paper reports results on summarization, translation, arithmetic reasoning, and instruction-tuning. Used in TRL via [experimental.gkd.GKDTrainer](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDTrainer), which exposes the paper's on/off-policy mixing (`lmbda`). [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) implements the same generalized-JSD objective for the always-on-policy case. To reproduce the paper's setting, use this configuration:

```python
从 trl.experimental.gkd 导入 GKDConfig# XSum汇总任务（论文表A.1）
训练参数 = GKDConfig(
    lmbda=0.5, # λ 学生数据分数（论文第 3 节）
    beta=0.5, # β 广义 JSD 插值，0=KL，1=反向 KL（论文第 3 节）
    temp=1.0, # 学生训练温度（论文附录A）
    max_steps=40000, # 训练步数（论文表A.1）
    Learning_rate=3e-4, # 学习率（论文表A.1）
    per_device_train_batch_size=32, # 批量大小（论文表A.1）
    Warmup_steps=2000, # 预热步骤（论文表A.1）
    max_new_tokens=64, # 最大输出tokens（论文表A.1）
）
```

### MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training

**📜 Paper**: https://huggingface.co/papers/2606.30406

Structures post-training as three stages: general SFT, independent per-domain RL training of one expert per domain (e.g. verifiable-answer RL for math, sandboxed agent RL for software engineering), and a final MOPD stage that fuses the frozen domain experts into a single unified student. In that final stage, the student generates a trajectory per prompt, each trajectory is dispatched to its corresponding domain teacher (never averaged or ensembled across teachers), and the student is updated by minimizing the per-token reverse KL against that one teacher's distribution along the trajectory. Used in TRL via [experimental.async_distillation.AsyncDistillationTrainer](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationTrainer) (more than one entry in `teacher_server_urls`) and [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) (a mapping of teachers as `teacher_model`, see [Multiple teachers](distillation_trainer#multiple-teachers)), which implement this third, fusion stage, with each row's `teacher_id` column selecting which (already-trained) teacher scores it. Use `beta=1.0` to match the paper's reverse-KL objective.

### On the Position Bias of On-Policy Distillation

**📜 Paper**: https://huggingface.co/papers/2606.22600

Introduces Importance-Weighted On-Policy Distillation (IW-OPD), which addresses the position bias in OPD by reweighting sampled-token distillation updates according to accumulated teacher-student prefix discrepancy. Early tokens keep larger weights, while later tokens after high drift are downweighted. Used in TRL via [experimental.iw_opd.IWOPDTrainer](/docs/trl/v1.20.0/en/iw_opd_trainer#trl.experimental.iw_opd.IWOPDTrainer) with `distillation_objective="iw_opd"`.

The paper optimizes IW-OPD with a clipped policy-gradient setup (verl) and vLLM rollouts. `IWOPDTrainer` exposes the matching distillation and rollout settings below; policy-optimization settings from the paper such as clipping range `0.2`, dual-clip constant `3.0`, inner PPO epochs, entropy coefficient, KL reward penalty, auxiliary KL, and rollout importance correction are not `IWOPDConfig` parameters.

```python
从 trl.experimental.iw_opd 导入 IWOPDConfig# 论文的表 6 和算法 1，映射到可用的 IWOPDConfig。
训练参数 = IWOPDConfig(
    蒸馏目标=“iw_opd”，
    iw_opd_gamma=0.5, # γ放大，算法1和附录C.3
    lmbda=1.0, # 完全符合策略的部署
    Learning_rate=1e-5, # 表 6
    per_device_train_batch_size=1, # 表 6 使用每个 GPU 的 PPO 微批量大小 1
    gradient_accumulation_steps=32, # 使用 32 个 GPU，这给出了论文的 1024 个提示批次
    num_ Generations=1, # 表 6 每个提示的推出示例
    temp=1.0, # 表6 训练解码温度
    top_p=1.0, # 表6 训练解码top-p
    max_prompt_length=2048, # 表 6
    max_completion_length=16384, # 表 6
    Warmup_ratio=0.0, # 表 6
    use_vllm=True, # 表 6 使用 vLLM 部署
    vllm_sync_Frequency=1, # 每次更新后刷新推出策略
    save_steps=10, # 表6 检查点频率
    eval_steps=10, # 表6 验证频率
）
```

### On-Policy Distillation

**📰 Blog**: https://thinkingmachines.ai/blog/on-policy-distillation/

On-Policy Distillation involves a student model generating rollouts for each batch of training data. We subsequently obtain the probability distributions for each token of the rollouts from both the student and teacher models. The student model is then optimized to minimize the negative Kullback-Leibler (KL) divergence between its own token distributions and those of the teacher model.

| Method                  | Sampling   | Reward signal |
|-------------------------|------------|---------------|
| Supervised finetuning   | off-policy | dense         |
| Reinforcement learning  | on-policy  | sparse        |
| On-policy distillation  | on-policy  | dense         |

On-Policy Distillation has been shown to outperform SFT, GRPO and can be used to restore generalization capabilities lost during SFT.

Additionally on-policy distillation is more compute efficient and is less prone to overfitting when trained with limited data.

To train a model with on-policy distillation using TRL, you can use the following configuration, with the [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer) and [DistillationConfig](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationConfig):

```python
从 trl 导入 DistillationConfig训练参数 = DistillationConfig(
    beta=1.0, # 确保reverse-kl作为损失函数
    Teacher_model_name_or_path="teacher-model", # 指定教师模型
）
```

Alternatively, you can use the [experimental.gkd.GKDTrainer](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDTrainer) and [experimental.gkd.GKDConfig](/docs/trl/v1.20.0/en/gkd_trainer#trl.experimental.gkd.GKDConfig):

```python
从 trl.experimental.gkd 导入 GKDConfig

训练参数 = GKDConfig(
    lmbda=1.0, # 学生为所有批次制作卷展
    beta=1.0, # 确保reverse-kl作为损失函数
    Teacher_model_name_or_path="teacher-model", # 指定教师模型
）
```

You can also use [experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer) for on-policy distillation; see [Unlocking On-Policy Distillation for Any Model Family](#unlocking-on-policy-distillation-for-any-model-family).

### Unlocking On-Policy Distillation for Any Model Family

**🌐 Project**: https://huggingface.co/spaces/HuggingFaceH4/general-on-policy-logit-distillation

Introduces General Online Logit Distillation (GOLD), which extends on-policy distillation to student/teacher pairs with different tokenizers and model families. GOLD aligns textual spans across tokenizers and can apply Universal Logit Distillation (ULD) so completion tokens are not dropped. Used in TRL via [experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer).

```蟒蛇
从 trl.experimental.gold 导入 GOLDConfig训练参数 = GOLDConfig(
    lmbda=1.0, # 学生为所有批次制作卷展
    beta=1.0, # 确保reverse-kl作为损失函数
    use_uld_loss=True, # 跨分词器对的通用 Logit 蒸馏
）
```

### X-Token: Projection-Guided Cross-Tokenizer Knowledge Distillation

**📜 Paper**: https://huggingface.co/papers/2605.21699

X-Token extends the GOLD distillation framework to student-teacher pairs that **do not share a tokenizer**. It is an **off-policy** method (`lmbda=0`): the dataset provides the completion text, both student and teacher run forward passes on that text, and the cross-tokenizer KD loss is computed between their logits. No on-policy student rollouts are needed. A precomputed sparse projection matrix W ∈ ℝ^{V_s × V_t} maps each student token to the teacher tokens it most plausibly corresponds to, projecting the student distribution into the teacher vocab space so the two can be compared directly. Used in TRL via [experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer) with `xtoken_loss_type="p_kl"` or `"h_kl"`.

Two loss formulations are provided:

| Variant | `xtoken_loss_type` | Description |
|---------|-------------------|-------------|
| P-KL | `"p_kl"` | Projects the full student distribution into teacher vocab via W and computes forward KL on a global top-k subset. Implements Eq. (4) of the paper. |
| H-KL | `"h_kl"` | Hybrid: forward KL on renormalized distributions over a relaxed common set (top-1 projection weight ≥ 0.6) and sorted-L1 on uncommon tokens. Implements Eq. (3) with the mapping from Eq. (5). |

As in the reference implementation, H-KL slices the full-vocabulary log-probabilities to the common set and P-KL averages the teacher log-probabilities over each span without renormalizing, so the KD term can be negative. CE and KD use separate token and aligned-span counts over each accumulation window. Dynamic CE/KD balancing and P-KL top-k selection are computed per microbatch.

This implementation uses a frozen projection matrix. The paper also jointly learns the matrix for P-KL; that variant is not implemented here.

First build the projection matrix with the prep scripts in `examples/xtoken/`. Step 1 re-tokenizes the student vocab with the teacher tokenizer; the optional `--runtime-top-k` flag then sorts and trims the matrix in one go (equivalent to running `sort_and_cut_projection_matrix.py` afterwards):

```bash
python 示例/xtoken/build_projection_matrix.py \
    --student-model meta-llama/Llama-3.2-1B-Instruct \
    --教师模型 Qwen/Qwen3-4B \
    --运行时-top-k 4 \
    --output-dir cross_tokenizer_data
```

Then train with the example script (off-policy, no vLLM needed):

```bash
python 示例/xtoken/xtoken.py \
    --model_name_or_path meta-llama/Llama-3.2-1B-指示 \
    --teacher_model_name_or_path Qwen/Qwen3-4B \
    --dataset_name trl-lib/chatbot_arena_completions \
    --xtoken_loss_type p_kl \
    --xtoken_projection_matrix_path cross_tokenizer_data/projection_map_Llama-3.2_to_Qwen3_multitoken_top_32_double_special_top4.pt \
    --lmbda 0.0
```

or pass the path to [experimental.gold.GOLDConfig](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDConfig) directly:

```python
从 trl.experimental.gold 导入 GOLDConfig配置=黄金配置（
    lmbda=0.0, #“离策略知识蒸馏”
    xtoken_Temperature=1.0, #“温度τ=1.0”
    xtoken_dynamic_scaling=True, # 等式(7)：停止梯度CE/KD平衡
    xtoken_loss_type =“p_kl”，
    xtoken_projection_matrix_path="cross_tokenizer_data/projection_map_Llama-3.2_to_Qwen3_multitoken_top_32_double_special_top4.pt",
    Teacher_tokenizer_name_or_path="Qwen/Qwen3-4B",
）
```

### Knowledge Distillation of Large Language Models

**📜 Paper**: https://huggingface.co/papers/2306.08543

MiniLLM is the first on-policy knowledge distillation method, which minimizes the sequence-level reverse KLD between the teacher and the student model and is optimized by reinforcement learning.

It is a generalized version of [Think Machine Lab's On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/), with the option to add distribution-level single-step distillation signals (like GKD when `beta=1`) and long-context reverse KLD signals.

TRL shipped an implementation as `MiniLLMTrainer` up to v1.14; it is no longer part of the library and remains available in the git history.

### Reinforcement Learning via Self-Distillation

**📜 Paper**: https://huggingface.co/papers/2601.20802

Self-Distillation Policy Optimization (SDPO) enhances reinforcement learning with verifiable rewards by converting rich textual feedback (e.g., runtime errors, judge evaluations) into a dense learning signal without any external teacher or explicit reward model. SDPO treats the current model conditioned on feedback as a self-teacher and distills its feedback-informed next-token predictions back into the policy. Notably, SDPO also outperforms baselines in standard RLVR environments that only return scalar feedback by using successful rollouts as implicit feedback for failed attempts.

```python
从 trl.experimental.sdpo 导入 SDPOConfig、SDPOTrainer训练参数 = SDPOConfig(
    distillation_alpha=0.5, # Jensen-Shannon 散度（推荐）
    distillation_mode="topk_logits", # 显式选择top-K logit蒸馏
    distillation_topk=100, # top-K logit 蒸馏所需
    蒸馏_is_clip=2.0, # 重要性采样裁剪
    stillation_weight=1.0, # 凸权重：(1-w)*policy + w*distillation; 1.0 = 纯蒸馏
    use_successful_as_teacher=True, # 使用成功的部署作为教师
    Teacher_model_kind="ema", # 支持: "base", "live", "ema"
    Teacher_update_rate=0.05, # EMA更新率
    include_environment_feedback=True, # 使用数据集的privileged_context需要（默认为False）
）

训练师 = SDPOTrainer(
    model="Qwen/Qwen2.5-1.5B-指令",
    奖励函数=...,
    参数=训练参数，
    训练数据集=...,
）
训练师.train()
```

Expected dataset columns:

- `prompt`
- `privileged_context` for optional environment feedback

For more details, see the [SDPO Trainer documentation](sdpo_trainer).

### Self-Distillation Enables Continual Learning

**📜 Paper**: https://huggingface.co/papers/2601.19897

Self-Distilled Fine-Tuning (SDFT) performs on-policy self-distillation by generating completions during training, then distilling an explicit teacher-conditioned view of those same completions back into the student. The teacher is selected by `teacher_model_kind`: `"base"` (the initial student), `"live"` (the current student), or `"ema"` (an exponentially averaged teacher). The teacher prompt is composed internally from the student `prompt` plus the dataset `privileged_context`.

```蟒蛇
从数据集导入数据集

从 trl.experimental.sdft 导入 SDFTConfig、SDFTTrainer数据集=数据集.from_dict(
    {
        "prompt": [[{"role": "user", "content": "求解2+2。"}]],
        "privileged_context": ["示例答案：4。"],
    }
）

训练参数 = SDFTConfig(
    蒸馏_α=0.5，
    蒸馏模式=“topk_logits”，
    蒸馏_topk=5,
    最大完成长度=64，
）

训练师 = SDFTTrainer(
    model="Qwen/Qwen2.5-1.5B-指令",
    参数=训练参数，
    train_dataset=数据集，
）
训练师.train()
```

Expected dataset columns:

- `prompt`
- `privileged_context` containing only the extra teacher-only information

For more details, see the [SDFT Trainer documentation](sdft_trainer).

### Embarrassingly Simple Self-Distillation Improves Code Generation

**📜 Paper**: https://huggingface.co/papers/2604.01193

Simple Self-Distillation (SSD) improves code generation by sampling completions from the model at a training-time temperature and truncation configuration, then fine-tuning on those raw, unverified samples with standard cross-entropy loss. No reward model, verifier, teacher model, or reinforcement learning is needed. SSD reshapes token distributions in a context-dependent way: suppressing distractor tails at "lock" positions (where syntax leaves little ambiguity) while preserving diversity at "fork" positions (where multiple valid continuations exist).

TRL shipped an implementation as `SSDTrainer` up to v1.15; it is no longer part of the library and remains available in the git history.

### A Fix for Softmax and Cross-Entropy

**📜 Paper**: https://huggingface.co/papers/2610.31642

Identifies softmax collapse at high-confidence predictions and cancellation when student and teacher logits nearly
agree. TRL's chunked log-probability and distillation heads use target-excluding normalization and log-space
probability differences to preserve small gradients. The numerical fixes apply automatically, including to forward
KL, reverse KL, and generalized JSD in [DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer).

Appendix B.4 of [Entropy-preserving reinforcement learning](https://huggingface.co/papers/2603.11682) previously
identified the high-confidence policy-gradient failure and proposed selectively recomputing gradients in FP64.
TRL's kernels preserve these gradients using stable FP32 formulas.

The separate FSDP2 output-casting issue discussed in Appendix B.1 is addressed by
[Accelerate #4403](https://github.com/huggingface/accelerate/pull/4403). Older Accelerate versions need a mixed
precision policy with `output_dtype=None` to retain FP32 kernel outputs.

The following example maps Section 7's reported hyperparameters to TRL's forward-KL objective, which shares the
student gradient of soft-target cross-entropy. It illustrates language-model distillation rather than reproducing the
paper's modular arithmetic experiment. The paper initializes the student with the teacher's weights; this must be
handled when constructing the models, independently of the config. Other trainer defaults remain unchanged.

```python
从 trl 导入 DistillationConfig

训练参数 = DistillationConfig(
    beta=0.0, # Forward KL 与软目标交叉熵具有相同的学生梯度。
    温度=4.0,#“蒸馏温度T=4”
    Learning_rate=2e-3, #“eta=2 x 10^-3”
    lr_scheduler_type =“常量”，
    optim="adamw_torch", # 权重衰减为零的 AdamW 与 Adam 具有相同的更新。
    weight_decay=0.0, #“lambda=0”
    adam_epsilon=1e-8, # "epsilon=10^-8"
    max_steps=2000, # "亚当的 2,000 步"
）
```

## Distributed Training

### ZeRO: Memory Optimizations Toward Training Trillion Parameter Models

**📜 Paper**: https://huggingface.co/papers/1910.02054

ZeRO (Zero Redundancy Optimizer) eliminates memory redundancies in data- and model-parallel training by partitioning optimizer states, gradients, and parameters across devices while retaining low communication volume and high computational granularity. This allows for the efficient training of large models that would otherwise not fit in GPU memory.

TRL supports ZeRO via the [DeepSpeed integration](deepspeed_integration). To use it, provide a DeepSpeed configuration file with your desired settings,

```json
{
  “零优化”：{“阶段”：3}，
  "bf16": {"启用": "自动"},
  "train_batch_size": "自动",
  “train_micro_batch_size_per_gpu”：“自动”
}
```

set `deepspeed="zero3.json"` in the training config, and launch the training script with torchrun.

```sh
torchrun --nproc_per_node 2 train.py
````### 异步GRPO
https://huggingface.co/docs/trl/v1.20.0/async_grpo_trainer.md