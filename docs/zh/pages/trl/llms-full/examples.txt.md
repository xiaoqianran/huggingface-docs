<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 例子

[⟦T3⟧](https://github.com/huggingface/trl/tree/main/examples) 目录包含一组独立的示例，演示如何将 TRL 库用于各种应用程序。 **每个示例都位于自己的文件夹中**，以它演示的方法和任务命名（例如 `grpo_wordle`、`sft_gpt_oss_chess`），并包含示例所需的所有内容：脚本、笔记本、提示、聊天模板和评估代码。

基本的单训练器训练脚本不是示例：它们存在于 [⟦T6⟧](https://github.com/huggingface/trl/tree/main/trl/scripts) 中，并通过 [command line interface](clis) 公开（`trl sft`、`trl dpo`、`trl grpo`，...）。每个培训师的文档页面还包含完整的可运行片段。

共享资源位于`examples/`的根：

- [⟦T11⟧](https://github.com/huggingface/trl/tree/main/examples/deepspeed_configs)：DeepSpeed ZeRO 配置文件，通过`--deepspeed` 传递，被许多示例使用。
- [⟦T13⟧](https://github.com/huggingface/trl/tree/main/examples/fsdp_configs)：FSDP 配置文件，通过 `--fsdp --fsdp_config` 传递（命令行上裸露的 `--fsdp` 需要 Transformer 5.10 或更高版本；对于旧版本，在训练配置中设置 `fsdp=True`）。
- [⟦T17⟧](https://github.com/huggingface/trl/tree/main/examples/datasets)：用于生成示例中使用的`trl-lib`数据集的脚本。

**开始使用**

安装 TRL 和其他依赖项，如下所示：

```bash
pip install --upgrade trl[quantization]
```检查其他可选依赖项[here](https://github.com/huggingface/trl/blob/main/pyproject.toml)。基于笔记本的示例是独立的，可以在**免费的 Colab** 上运行；基于脚本的示例在单 GPU、多 GPU 或 DeepSpeed 设置上运行（请参阅下面的[Distributed training](#distributed-training)）。

## 索引

|示例|描述 |在 Colab 中打开 |
| --- | --- | --- |
| [⟦T19⟧](https://github.com/huggingface/trl/tree/main/examples/async_distillation_math) |使用 [experimental.async_distillation.AsyncDistillationTrainer](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationTrainer) 在 GSM8K 上进行异步同策略蒸馏：通过 HTTP 和 vLLM 为教师提供服务。 | |
| [⟦T20⟧](https://github.com/huggingface/trl/tree/main/examples/async_distillation_mopd) |具有 [experimental.async_distillation.AsyncDistillationTrainer](/docs/trl/v1.20.0/en/async_distillation_trainer#trl.experimental.async_distillation.AsyncDistillationTrainer) 的多教师策略蒸馏 (MOPD)：将 Open-MOPD 的数学、代码和指令跟踪专家融合到其 SFT 检查点中：AIME24 上的 17.5 到 24.2，IFEval 上的 67.5 到 73.0，分 60 个步骤（脚本、Hugging Face Jobs 启动器和包含结果的 README）。 | |
| [⟦T21⟧](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor) |通过在 [OpenEnv](openenv) 上服务的任何已安装的编码代理（`mini-swe-agent`、`opencode`、`claude-code`、...）对[Harbor](https://openenv.github.io/OpenEnv/main/environments/harbor) 任务套件进行 AsyncGRPO 训练：代理在沙箱中拥有自己的循环，TRL 在捕获代理记录的令牌 ID 和日志概率上进行训练。 | |
| [⟦T25⟧](https://github.com/huggingface/trl/tree/main/examples/async_grpo_math) | GSM8K 上的异步 GRPO，具有[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)，将生成（vLLM 服务器）与训练解耦，包括仅将适配器同步到 vLLM 服务器的 LoRA 变体。 | || [⟦T26⟧](https://github.com/huggingface/trl/tree/main/examples/async_grpo_s3_aggregation) |具有 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 的多智能体团队 RL：复制 [s3](https://huggingface.co/papers/2611.08615) 的信息聚合任务，其中四个 Qwen3-0.6B 智能体互相发送消息以池化私人号码，一次部署是整个团队的情节。 50 次更新将坚持团队的成功率从 4.7% 提高到 60.9%（利用、培训和评估脚本以及带有结果的自述文件）。 | |
| [⟦T27⟧](https://github.com/huggingface/trl/tree/main/examples/distillation_data_analysis_env) |使用[DistillationTrainer](/docs/trl/v1.20.0/en/distillation_trainer#trl.DistillationTrainer)和`environment_factory`进行数据分析代理的在策略蒸馏：Qwen3.5-2B学生在[OpenEnv](openenv)数据分析环境中回答有关真实数据文件的问题最多10轮，Qwen3.5-9B教师对它写入的每个标记进行评分，工具结果作为上下文并掩盖了损失。在 61 个检查任务中，当仅第一轮被提炼出来时，学生正确回答的问题数从 0.19 到 0.29，当整个剧集都正确回答时，学生的正确回答数为 0.35，并带有三个种子（脚本、评估脚本和带有结果的自述文件）。 | |
| [⟦T29⟧](https://github.com/huggingface/trl/tree/main/examples/dpo_reduce_hallucinations) | DPO 使用 [openbmb/RLAIF-V-Dataset](https://huggingface.co/datasets/openbmb/RLAIF-V-Dataset) 数据集微调视觉语言模型以减少幻觉。 | || [⟦T30⟧](https://github.com/huggingface/trl/tree/main/examples/gold_chatbot_arena) |在 chatbot_arena_completions 上使用 [experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer) 将 Qwen2 教师的一般在线 Logit 蒸馏 (GOLD) 转换为 Llama 3.2 学生（交叉分词器），具有完整的训练和 LoRA 变体。 | |
| [⟦T31⟧](https://github.com/huggingface/trl/tree/main/examples/gold_qwen3_vl) |将 Qwen3-VL-8B 的通用在线 Logit 蒸馏 (GOLD) 转化为具有 [experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer) 的较小 VLM 学生，涵盖同族（JSD 损失）和跨族（ULD 损失）蒸馏。 | |
| [⟦T32⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_2048) | GRPO 通过工具调用来教模型玩 2048 游戏。 | |
| [⟦T33⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_browsergym) | GRPO 与 BrowserGym [OpenEnv](openenv) 环境，具有 LLM 和 VLM 变体。 | |
| [⟦T34⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_carla) | GRPO 具有 CARLA 自动驾驶[OpenEnv](openenv) 环境，具有 LLM 和 VLM 变体（多模态相机图像工具响应）。 | |
| [⟦T35⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_catch) | GRPO 与 Catch (OpenSpiel) [OpenEnv](openenv) 环境。 | |
| [⟦T36⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_continuous_batching) | GRPO 配备 Transformer 的连续批处理引擎，可更快地生成具有可变完成长度的大批次。 | |
| [⟦T37⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_echo) |使用 Echo [OpenEnv](openenv) 环境进行最少的 GRPO 训练。 | |
| [⟦T38⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_ministral3_vl) | GRPO Ministral 3 与 QLoRA 在免费 Colab 上。 | [⟦T86⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/grpo_ministral3_vl/grpo_ministral3_vl.ipynb) |
| [⟦T39⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_multi_env) |多环境 GRPO 训练：同一训练运行中的 Wordle + Catch [OpenEnv](openenv) 环境。 | |
| [⟦T40⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_qlora) |在免费 Colab 上使用 QLoRA 的 GRPO。 | [⟦T87⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/grpo_qlora/grpo_qlora.ipynb) || [⟦T41⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_qwen3_vl) |免费 Colab 上的 GRPO Qwen3-VL 与 QLoRA。 | [⟦T88⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/grpo_qwen3_vl/grpo_qwen3_vl.ipynb) |
| [⟦T42⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_rnj_1_instruct) | rnj-1 上的 GRPO 与 Colab 上的 QLoRA 一起指导添加推理功能。 | [⟦T89⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/grpo_rnj_1_instruct/grpo_rnj_1_instruct.ipynb) |
| [⟦T43⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_seta) |针对 openreward.ai 目录上的 SETA ORS 环境进行 GRPO 培训。请参阅[OpenReward Integration](openreward)指南。 | |
| [⟦T44⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_sql_agent) | GRPO 训练一个代理，通过查询 SQL 数据库（脚本和笔记本；由于 OOM，无法在免费 Colab 上运行）来回答问题。 | |
| [⟦T45⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_sudoku) | GRPO 在 [OpenEnv](openenv) 环境上玩数独 (TextArena)，从 SFT 模型开始：在基础、SFT 和 SFT + GRPO 模型的 26 个空单元格中解决 30 个谜题中的 0、10 和 22 个谜题（脚本、笔记本和自述文件及结果）。 | [⟦T90⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/grpo_sudoku/grpo_sudoku.ipynb) |
| [⟦T46⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_visual_math) |使用 [lmms-lab/multimodal-open-r1-8k-verified](https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified) 数据集对多模态模型进行 GRPO 微调以进行推理。 | |
| [⟦T47⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_wordle) | GRPO 在 [OpenEnv](openenv) 环境上玩 Wordle (TextArena)，从 SFT 模型开始：基础、SFT 和 SFT + GRPO 模型（脚本和笔记本）在 30 场比赛中获胜 0、10 和 20。 | [⟦T91⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/grpo_wordle/grpo_wordle.ipynb) |
| [⟦T48⟧](https://github.com/huggingface/trl/tree/main/examples/gspo_math) | GSPO 通过 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) 在 [AI-MO/NuminaMath-TIR](https://huggingface.co/datasets/AI-MO/NuminaMath-TIR) 数据集上进行数学推理。 | |
| [⟦T49⟧](https://github.com/huggingface/trl/tree/main/examples/gspo_visual_math) | GSPO 通过 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) 微调多模态模型，以使用 [lmms-lab/multimodal-open-r1-8k-verified](https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified) 数据集进行推理。 | || [⟦T50⟧](https://github.com/huggingface/trl/tree/main/examples/lfm2_5_moe_research_agent) | LiquidAI/LFM2.5-8B-A1B 分两步：使用 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 在一个 8xH100 节点上调用 xLAM 函数上的完整 SFT，在加载时由 Transformer `DistributedConfig` 进行分片（具有令牌调度的专家并行性，加上 FSDP），然后使用 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) 和 HotpotQA 上的多轮研究代理的 GRPO `environment_factory`（`search` / `read` 工具，精确匹配奖励）。 | |
| [⟦T55⟧](https://github.com/huggingface/trl/tree/main/examples/mpo_visual_preferences) | MPO 通过 [DPOTrainer](/docs/trl/v1.20.0/en/bema_for_reference_model#trl.DPOTrainer) 使用 [HuggingFaceH4/rlaif-v_formatted](https://huggingface.co/datasets/HuggingFaceH4/rlaif-v_formatted) 数据集和一组损失权重根据偏好调整多模式模型。 | |
| [⟦T56⟧](https://github.com/huggingface/trl/tree/main/examples/online_dpo_visual_math) |使用 [experimental.online_dpo.OnlineDPOTrainer](/docs/trl/v1.20.0/en/online_dpo_trainer#trl.experimental.online_dpo.OnlineDPOTrainer) 在线 DPO 微调视觉语言模型。 | |
| [⟦T57⟧](https://github.com/huggingface/trl/tree/main/examples/rloo_math) | RLOO 与 [RLOOTrainer](/docs/trl/v1.20.0/en/rloo_trainer#trl.RLOOTrainer) 通过 vLLM 对 [AI-MO/NuminaMath-TIR](https://huggingface.co/datasets/AI-MO/NuminaMath-TIR) 数据集进行数学推理。 | |
| [⟦T58⟧](https://github.com/huggingface/trl/tree/main/examples/rloo_visual_math) |使用 [lmms-lab/multimodal-open-r1-8k-verified](https://huggingface.co/datasets/lmms-lab/multimodal-open-r1-8k-verified) 数据集对多模态模型进行 RLOO 微调以进行推理。 | |
| [⟦T59⟧](https://github.com/huggingface/trl/tree/main/examples/sdft_privileged_context) |使用 [experimental.sdft.SDFTTrainer](/docs/trl/v1.20.0/en/sdft_trainer#trl.experimental.sdft.SDFTTrainer) 进行自蒸馏微调，将特权（仅限教师）上下文提取到模型中。 | |
| [⟦T60⟧](https://github.com/huggingface/trl/tree/main/examples/sdpo_math) | SDPO 与[experimental.sdpo.SDPOTrainer](/docs/trl/v1.20.0/en/sdpo_trainer#trl.experimental.sdpo.SDPOTrainer) 使用可验证的数学奖励和[openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k) 上的可选环境反馈。 | || [⟦T61⟧](https://github.com/huggingface/trl/tree/main/examples/sft_agent_traces) | Qwen3.5-2B 在代理跟踪上的 SFT：Qwen3.5-397B-A17B 作为 Hugging Face Sandboxes 中的 OpenCode 代理执行数据分析 [Harbor](https://openenv.github.io/OpenEnv/main/environments/harbor) 任务，由 [OpenEnv](openenv) 记录，并且学生使用仅助理损失来训练已解决的对话。在没有跟踪数据的任务中，大约 500 个跟踪将其从 7.6% 提高到 33.3%（推出、数据集和训练脚本以及带有结果的自述文件）。 | |
| [⟦T62⟧](https://github.com/huggingface/trl/tree/main/examples/sft_beam) |一个 8xB300 节点上的反射/Beam-1.0-501B-A23B 的 LoRA SFT，具有 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)，在加载时由 Transformer 的 `DistributedConfig` 进行分片（具有令牌调度的专家并行性）。 | |
| [⟦T64⟧](https://github.com/huggingface/trl/tree/main/examples/sft_decision_model) |使用 LoRA 和 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 子类训练 Qwen3.5-4B 作为决策模型，其损失是选项标签上的交叉熵，由 `transformers serve` 提供：类型决策的准确率从 56.0% 提高到 67.3%。 | |
| [⟦T66⟧](https://github.com/huggingface/trl/tree/main/examples/sft_diffusion_gemma) |通过使用块扩散目标扩展 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)，在 GSM8K 上实现 DiffusionGemma 块扩散语言模型的 SFT。 | |
| [⟦T67⟧](https://github.com/huggingface/trl/tree/main/examples/sft_gemma3) | Codeforces COTS 数据集上 Gemma 3 的 SFT。 | |
| [⟦T68⟧](https://github.com/huggingface/trl/tree/main/examples/sft_gemma3_vision) | Gemma 3 关于视觉到文本任务的 SFT。 | || [⟦T69⟧](https://github.com/huggingface/trl/tree/main/examples/sft_gpt_oss_chess) |使用 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 对国际象棋拼图上的 openai/gpt-oss-20b 进行全面微调：TRL 加载其反量化的 MXFP4 专家，并且微调后的专家将量化回 MXFP4，以像原始的一样使用。 | |
| [⟦T70⟧](https://github.com/huggingface/trl/tree/main/examples/sft_ministral3_vl) | SFT Ministral 3 与 QLoRA 在免费 Colab 上。 | [⟦T92⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/sft_ministral3_vl/sft_ministral3_vl.ipynb) |
| [⟦T71⟧](https://github.com/huggingface/trl/tree/main/examples/sft_mistral_large_4) | Mistralai/Mistral-Large-4-1T-A52B 的 LoRA SFT 位于一个具有 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 的 8xB300 节点上的 FP8 权重之上，在加载时由 Transformer 的 `DistributedConfig` 进行分片（具有令牌调度的专家并行性）。 | |
| [⟦T73⟧](https://github.com/huggingface/trl/tree/main/examples/sft_nemotron_3) | NVIDIA Nemotron 3 模型的 SFT（脚本和 LoRA 笔记本）。 | [⟦T93⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/sft_nemotron_3/sft_nemotron_3.ipynb) |
| [⟦T74⟧](https://github.com/huggingface/trl/tree/main/examples/sft_qlora) |在免费 Colab 上使用 QLoRA 进行 SFT。 | [⟦T94⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/sft_qlora/sft_qlora.ipynb) |
| [⟦T75⟧](https://github.com/huggingface/trl/tree/main/examples/sft_qwen3_8b_1m_context) |在一个 8xH100 节点上，Qwen3-8B 在具有上下文并行性的 1,048,576 个令牌序列上进行 SFT。 | |
| [⟦T76⟧](https://github.com/huggingface/trl/tree/main/examples/sft_qwen3_vl) |免费 Colab 上带有 QLoRA 的 SFT Qwen3-VL。 | [⟦T95⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/sft_qwen3_vl/sft_qwen3_vl.ipynb) |
| [⟦T77⟧](https://github.com/huggingface/trl/tree/main/examples/tail_sft_gsm8k) |通过使用初始策略损失过滤扩展[SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)，在 GSM8K 上实现 TailSFT。 | |
| [⟦T78⟧](https://github.com/huggingface/trl/tree/main/examples/sft_muse_spark_open) |元模型/Muse-Spark-Open-816B-A42B 的 LoRA SFT 在 8 个节点上具有 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer)，在加载时由 Transformer 的 `DistributedConfig` 进行分片（具有令牌调度的专家并行性）。 | || [⟦T80⟧](https://github.com/huggingface/trl/tree/main/examples/sft_inkling_2_mini_clocks) |教thinkingmachines/Inkling-2-Mini 在带有 [SFTTrainer](/docs/trl/v1.20.0/en/sft_trainer#trl.SFTTrainer) 的一台 H100 上使用 LoRA SFT 读取模拟时钟：从无到 87.0% 的保留时钟读取到秒。 | |
| [⟦T81⟧](https://github.com/huggingface/trl/tree/main/examples/sft_tool_calling) |使用 SFT 和 QLoRA（脚本、聊天模板和笔记本）教授工具调用模型，而无需本机工具调用支持。 | [⟦T96⟧](https://colab.research.google.com/github/huggingface/trl/blob/main/examples/sft_tool_calling/sft_tool_calling.ipynb) |
| [⟦T82⟧](https://github.com/huggingface/trl/tree/main/examples/sft_visual_chat) |聊天环境中视觉语言模型的 SFT。仅使用 [LLaVA 1.5](https://huggingface.co/llava-hf/llava-1.5-7b-hf)、[LLaVA 1.6](https://huggingface.co/llava-hf/llava-v1.6-mistral-7b-hf) 和 [Llama-3.2-11B-Vision-Instruct](https://huggingface.co/meta-llama/Llama-3.2-11B-Vision-Instruct) 进行了测试；用户可能会在其他模型架构中看到意外的行为。 | |
| [⟦T83⟧](https://github.com/huggingface/trl/tree/main/examples/xtoken) | X-Token 使用[experimental.gold.GOLDTrainer](/docs/trl/v1.20.0/en/gold_trainer#trl.experimental.gold.GOLDTrainer)进行离策略交叉分词器知识蒸馏，包括投影矩阵准备。 | |

## 分布式训练

您可以使用 torchrun 在多个 GPU 上运行示例脚本：

```shell
torchrun --nproc_per_node {NUM_GPUS} path_to_script.py --all_arguments_of_the_script
```

对于 DeepSpeed ZeRO-{1,2,3}：

```shell
torchrun --nproc_per_node {NUM_GPUS} path_to_script.py --deepspeed examples/deepspeed_configs/zero{1,2,3}.json --all_arguments_of_the_script
```

根据需要调整`NUM_GPUS`和`--all_arguments_of_the_script`。

### 社区教程
https://huggingface.co/docs/trl/v1.20.0/community_tutorials.md