<!-- huggingface-docs: machine-translated zh-CN from English source -->

# OpenEnv 集成，用于培训法学硕士与环境

[OpenEnv](https://github.com/openenv/OpenEnv) 是一个开源框架，用于定义、部署强化学习 (RL) 和代理工作流程中的环境并与之交互。它为环境交互提供标准化的API，并支持作为后端服务器的运行环境（通过WebSocket或容器化执行）。您可以在 [Hugging Face Hub](https://huggingface.co/collections/openenv/openenv-environment-hub) 上找到一系列即用型 OpenEnv 环境。

本指南涵盖**如何将 OpenEnv 与 TRL 集成**。有关 OpenEnv 本身的更多信息，请参阅 [OpenEnv docs](https://openenv.github.io/OpenEnv/)。

> [!注意]
> 即用型 OpenEnv 示例：[⟦T29⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_echo)（最小）、[⟦T30⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_catch)、[⟦T31⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_wordle)、[⟦T32⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_sudoku)、[⟦T33⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_multi_env)、[⟦T34⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_browsergym)、[⟦T35⟧](https://github.com/huggingface/trl/tree/main/examples/grpo_carla) 和 [⟦T36⟧](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor)（本地和 HF）工作）。

## 何时使用环境[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)可用于培训代理。对于代理任务，它支持两种模式：**工具**，其中模型可以调用外部函数，但每个调用都是无状态且独立的；以及**环境**，它在轮次之间维护状态，从而实现真正的多轮交互，其中代理的行为塑造未来的观察。当连续性很重要时使用环境 - 例如，导航游戏、浏览网页或代理接下来看到的内容取决于它之前所做的任何任务。

## 选择环境集成

OpenEnv 是此处记录的本机路径。 [OpenReward](openreward) 符合相同的`environment_factory` 合同，并且在 TRL 级别可互换。请参阅 GRPO 指南中的[comparison of environment integrations](grpo_trainer#agent-training)，选择其生态系统适合您的任务的生态系统。

## 安装

OpenEnv 环境托管为 Hugging Face Spaces，它们也是可通过 pip 安装的 Git 存储库：

```bash
# Echo environment
pip install "openenv-echo-env @ git+https://huggingface.co/spaces/openenv/echo_env"

# Wordle (TextArena) environment
pip install "openenv-textarena @ git+https://huggingface.co/spaces/openenv/wordle"

# Catch (OpenSpiel) environment
pip install "openenv-openspiel-env @ git+https://huggingface.co/spaces/openenv/openspiel_env"
```

这将安装通过 WebSocket 与远程环境服务器通信的 **环境客户端**（例如 `EchoEnv`），以及操作/观察模型和所有必需的依赖项（包括 `openenv`）。> [!提示]
> 您可以在 HF Space 页面上找到适用于任何环境的安装命令。单击 **⋮（三个点）** 菜单并选择 **“使用此空间”** 以查看安装说明。

> [!提示]
> 您还可以使用 `pip install "openenv>=0.3.1"` 从 PyPI 安装核心包，但请注意，可能需要单独安装特定于环境的依赖项。

对于开发，您可以克隆 OpenEnv 存储库并在本地安装：

```bash
git clone https://github.com/openenv/OpenEnv.git
cd OpenEnv/envs/echo_env
pip install -e .
```

> [!注意]
> TRL 中的每个环境脚本都包含内联依赖元数据 (PEP 723)，因此您也可以使用 [uv](https://docs.astral.sh/uv/) 直接运行它们：
>
> ```bash
> uv run examples/grpo_echo/grpo_echo.py
> ```
>
> 这会自动在隔离的虚拟环境中安装所需的环境包。

## 快速开始

了解集成的最快方法是一个完整的示例。 [echo.py](https://github.com/huggingface/trl/blob/main/examples/grpo_echo/grpo_echo.py) 脚本使用 [Echo environment](https://openenv.github.io/OpenEnv/main/environments/echo) 训练模型，该模型根据文本长度奖励完成情况：

```python
from datasets import Dataset
from echo_env import EchoEnv
from echo_env.models import EchoAction

from trl import GRPOConfig, GRPOTrainer

ENV_URL = "https://openenv-echo-env.hf.space"

class EchoToolEnv:
    def __init__(self):
        self.env = EchoEnv(base_url=ENV_URL)
        self.reward = 0.0

    def reset(self, **kwargs) -> str | None:
        self.reward = 0.0
        return None

    def echo(self, message: str) -> str:
        """
        Echo the message back from the environment.

        Args:
            message: The message to echo

        Returns:
            The echoed message.
        """
        observation = self.env.step(EchoAction(message=message))
        self.reward = observation.observation.reward
        return observation.observation.echoed_message

def reward_func(environments, **kwargs):
    return [env.reward for env in environments]

dataset = Dataset.from_dict(
    {"prompt": [[{"role": "user", "content": "Try to echo 'Hello World!' in the environment."}]] * 64}
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=dataset,
    reward_funcs=reward_func,
    args=GRPOConfig(
        chat_template_kwargs={"enable_thinking": False},
        log_completions=True,
    ),
    environment_factory=EchoToolEnv,
)
trainer.train()
```

就是这样。以下是幕后发生的事情：1. **`environment_factory=EchoToolEnv`**：训练器在每一代创建一个`EchoToolEnv`实例（传递类，而不是实例）。
2. **`reset()`** 在每集开始时调用以初始化状态。返回观察字符串（或`None`）。
3. **工具发现**：训练器发现环境实例（此处为`echo()`）上的所有公共方法，并将它们公开为函数调用工具。每个方法都必须有一个带有类型参数的正确文档字符串，培训师用它来构建工具模式。
4. **多轮循环**：训练器生成补全，解析工具调用，执行`echo()`，追加结果，再次生成，直到模型停止调用工具或达到`max_completion_length`。
5. **奖励功能**：在剧集结束后（环境重置之前）从每个环境实例中读取`env.reward`。

```bash
# Run the example
python examples/grpo_echo/grpo_echo.py

# Customize model and environment URL
python examples/grpo_echo/grpo_echo.py --model Qwen/Qwen3-0.6B --env-host https://openenv-echo-env.hf.space
```

以下是训练的奖励曲线：

[https://trl-lib-trackio.hf.space?project=openenv&metrics=train/rewards/reward_from_env/mean&runs=qgallouedec-1761202871&sidebar=hidden&navbar=hidden](https://trl-lib-trackio.hf.space?project=openenv&metrics=train/rewards/reward_from_env/mean&runs=qgallouedec-1761202871&sidebar=hidden&navbar=hidden)

> [!注意]
> 您可以在本页顶部的注释中探索更多即用型 OpenEnv 示例。

## `environment_factory` 的工作原理TRL 的 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer) 通过 `environment_factory` 参数支持交互式环境训练。当提供时，训练器会自动处理多轮工具调用循环：它生成补全，解析工具调用，针对环境执行它们，并将结果反馈给模型。全部无需自定义推出代码。

### 环境等级要求

您的环境类别必须遵循以下规则：

- `__init__(self)` _（可选）_：如果提供，则不得带任何参数。用它来初始化状态或客户端。如果您需要外部配置（例如 URL），请从封闭范围或模块级变量中捕获它。
- `reset(self, **kwargs)`：在每集开始时调用。接收所有数据集列作为关键字参数。返回一个字符串观察值（或 `None` 对于没有初始观察值）。
- **工具方法**：除`reset`之外的任何公共方法（不以`_`开头）都会自动公开为工具。每个工具方法都必须有一个带有 `Args:` 描述的文档字符串，因为训练者使用这些来生成模型的工具模式。

### 环境类提示- **奖励状态**：您可以在环境实例上存储您想要的任何状态（例如，`self.reward`、`self.done`等），并通过`environments`参数在奖励函数中访问它。有关此模式的示例，请参阅 [Quick Start guide](#quick-start)。
- **错误处理**：如果工具方法引发异常（例如，`ValueError("Game over.")`），训练器会捕获该异常并将错误消息作为工具响应反馈给模型。这是指示操作无效或剧集已结束的推荐方式。

```python
ENV_URL = "https://my-env.hf.space"

class MyEnv:
    def __init__(self):
        self.client = MyClient(base_url=ENV_URL)  # captured from enclosing scope
        self.reward = 0.0

    def reset(self, **kwargs) -> str | None:
        self.reward = 0.0
        return "Initial observation for the model"

    def my_tool(self, arg1: str, arg2: int) -> str:
        """
        Description of what this tool does.

        Args:
            arg1: Description of arg1
            arg2: Description of arg2

        Returns:
            The result message.
        """
        self.reward = 1.0
        return "Tool result"
```

> [!重要]
> 工具必须是**单独的方法**，具有描述性名称和类型参数（例如，`guess(word: str)`、`move(direction: str)`）。我们不建议使用像`step(action)`这样的通用方法，因为模型需要有意义的工具名称和参数描述来学习工具调用。

### 奖励功能

奖励函数接收 `environments` 参数（环境实例列表），因此您可以访问剧集期间存储的任何状态：

```python
def reward_func(environments, **kwargs) -> list[float]:
    return [env.reward for env in environments]
```

有关奖励函数的更多信息，请参阅[GRPO - Custom Reward Functions](grpo_trainer#using-a-custom-reward-function)。

### 奖励函数的提示

我们发现在使用 OpenEnv 环境和 GRPO 时有一些有用的东西：- **确保组不同。** GRPO 比较组内的完成情况，因此相对排名比绝对值更重要，并且每次完成都获得相同奖励的组不会给出任何信号。当模型有时成功时，二元奖励（成功为 1.0，否则为 0.0）是干净的。如果很少这样做，请添加部分信用：数独示例将填充的单元格分数添加到已解决的奖励中，Wordle 示例将最佳猜测的绿色添加。
- **检查最终状态，而不是路径。** 如果可能，让环境判断结果（例如，“模型是否解决了难题？”），而不是检查它是否遵循特定的操作序列。这使得模型可以自由地发现自己的策略。
- **在训练前测试您的奖励。** 手动运行几集（请参阅[Wordle example notebook](https://github.com/huggingface/trl/blob/main/examples/grpo_wordle/grpo_wordle.ipynb)）以确认环境返回合理的奖励。如果有能力的模型得分不能高于随机基线，则奖励信号可能需要调整。

### `max_completion_length` 多回合剧集`max_completion_length` 参数限制**整个多轮对话中的令牌总数**（所有模型生成+工具结果的组合），而不仅仅是单个生成。对于多回合的环境（例如，有数十步的数独），您可能需要增加它：

```python
args = GRPOConfig(
    max_completion_length=4096,  # default is usually 256-1024, increase for long episodes
    # ...
)
```

如果剧集被缩短（模型在游戏中停止），这可能是原因。

### 对抗太空的长跑

Space 可以关闭保持打开状态数小时的 WebSocket（我们大约每 2 小时看到一次）。然后，0.11.0 之前的 OpenEnv 客户端重新连接到新的环境会话，如果游戏正在进行中，则下一个 `step()` 会在客户端永远不会重置的游戏上运行，不会出现错误。从 OpenEnv 0.12.0 开始，客户端改为提高`SessionLostError`，因此游戏失败。为了使掉落物远离训练，请在`reset()`中打开一个新客户端，因此每个连接持续一集，并将`MAX_CONCURRENT_ENVS`设置为略高于一次玩的游戏数量，因为旧会话是异步发布的：

```python
def reset(self, **kwargs) -> str | None:
    self.client.close()
    self.client = TextArenaEnv(base_url=env_url).sync()
    result = self.client.reset()
    ...
```

## 高级示例：Wordle

让我们训练一个模型来使用 [⟦T71⟧](https://openenv.github.io/OpenEnv/main/environments/textarena) 环境来玩 [Wordle](https://www.nytimes.com/games/wordle/index.html)。这演示了多轮交互、累积反馈处理、分成多个项的奖励以及通过异常终止事件。> [!注意]
> [OpenEnv Wordle tutorial](https://openenv.github.io/OpenEnv/main/tutorials/wordle-grpo) 涵盖整个流程：SFT 数据、SFT 预热、GRPO 步骤和评估，以及硬件和成本。本示例的笔记本版本是[⟦T72⟧](https://github.com/huggingface/trl/blob/main/examples/grpo_wordle/grpo_wordle.ipynb)。

### TextArena 环境

[TextArena](https://huggingface.co/papers/2504.11442) 是一个基于文本的竞争性游戏的开源集合，旨在使用 Wordle、Snake、Tic-Tac-Toe 等文本游戏来评估法学硕士的推理技能。

![image of TextArena](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/text_arena_evals.png)

### 为什么是Wordle？

Wordle 是基于环境的 RL 的一个很好的基准，因为它需要对反馈进行推理，是纯粹基于文本的，并且来自 1B 参数的模型可以对此进行改进。

> [!NOTE] Wordle 是如何工作的？
> Wordle 是一款猜词游戏，玩家必须在 6 次尝试中猜出 5 个字母的单词。每次猜测后，环境都会提供逐字反馈：
>
> ```
> G U E S S
> X G Y X X
> ```
>
> X = 不在单词中，G = 正确位置（绿色），Y = 错误位置（黄色）。这里，“U”是正确的并且在适当的位置，“E”在单词中但是放错了位置。

### 从 SFT 热身开始Qwen3-1.7B 几乎从未赢得过一场比赛，因此基本模型中的 GRPO 几乎没有什么可借鉴的：一组没有获胜的比赛不会给出任何信号。该示例从[⟦T73⟧](https://huggingface.co/openenv/Qwen3-1.7B-Wordle-SFT)开始，以相同的工具调用格式在[1,000 games played by a solver](https://huggingface.co/datasets/openenv/wordle-tool-calls-sft)上训练一个时期，在每次猜测之前都有一个简短的推理。

### 环境等级

`WordleEnv`类包装了TextArena客户端，公开`guess()`作为工具并保留奖励所需的内容：

```python
import re

from textarena_env import TextArenaAction, TextArenaEnv

FEEDBACK = re.compile(r"Feedback:\n([A-Z ]+)\n([GYX ]+)")

class WordleEnv:
    def __init__(self):
        self.client = TextArenaEnv(base_url="https://<user>-wordle.hf.space").sync()

    def reset(self, **kwargs) -> str | None:
        # One connection per game, see "Long runs against a Space" above
        self.client.close()
        self.client = TextArenaEnv(base_url="https://<user>-wordle.hf.space").sync()
        result = self.client.reset()
        self._last_full_feedback = result.observation.messages[0].content
        self.done = False
        self.won = False
        self.num_guesses = 0
        self.best_greens = 0
        self.invalid_moves = 0
        return self._last_full_feedback

    def guess(self, guess: str) -> str:
        """
        Make a guess in the Wordle environment.

        Args:
            guess: The guessed word, formatted as '[abcde]'

        Returns:
            The feedback message from the environment.
        """
        if self.done:
            raise ValueError("Game over.")
        result = self.client.step(TextArenaAction(message=guess))
        _full_feedback = result.observation.messages[0].content
        feedback = _full_feedback[len(self._last_full_feedback):]
        self._last_full_feedback = _full_feedback
        if "invalid move" in feedback.lower():
            self.invalid_moves += 1
        else:
            self.num_guesses += 1
            match = FEEDBACK.search(feedback)
            if match:
                self.best_greens = max(self.best_greens, match.group(2).count("G"))
            self.won = result.done and result.reward >= 1.0
        self.done = result.done
        return feedback
```

关键设计选择：

- **`reset()`** 返回初始游戏消息作为模型看到的第一个观察结果。
- **`guess()`** 是唯一的工具。该模型每回合都会用 5 个字母的单词来称呼它。
- **累积反馈切片**：TextArena 每回合返回完整的游戏历史记录。我们只切掉新的部分以避免重复上下文。
- **完成时的异常**：如果模型在游戏结束后尝试猜测，`guess()`会引发`ValueError`。训练器捕捉到这一点并将`"Game over."`作为工具响应反馈给模型，并将其计入`tools/failure_frequency`。

### 奖励功能和培训环境自身的奖励在 1 次猜测或 6 次猜测后支付相同的胜利，并且仅在游戏结束时支付部分信用。通过思考，政策可以学会少思考并使用所有 6 种猜测来达到目的。三个奖励条款可以避免这种情况：

```python
from datasets import Dataset
from trl import GRPOConfig, GRPOTrainer

def reward_win(environments, **kwargs) -> list[float]:
    return [1.0 + 0.5 * (1 - env.num_guesses / 6) if env.won else 0.0 for env in environments]

def reward_partial(environments, **kwargs) -> list[float]:
    return [0.0 if env.won else 0.1 * env.best_greens for env in environments]

def reward_invalid(environments, **kwargs) -> list[float]:
    return [-0.1 * env.invalid_moves for env in environments]

prompt = """You are an expert Wordle solver with deep knowledge of English vocabulary...
Use the tool `guess` to make a guess."""

dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": prompt}]] * 600})

trainer = GRPOTrainer(
    model="openenv/Qwen3-1.7B-Wordle-SFT",
    reward_funcs=[reward_win, reward_partial, reward_invalid],
    train_dataset=dataset,
    args=GRPOConfig(
        use_vllm=True,
        vllm_mode="colocate",
        chat_template_kwargs={"enable_thinking": True},
        max_completion_length=4096,
        max_tool_calling_iterations=12,
        vllm_importance_sampling_mode="token_truncate",
        num_generations=16,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=8,
        learning_rate=1e-6,
        lr_scheduler_type="constant",
        max_steps=150,
    ),
    environment_factory=WordleEnv,
)
trainer.train()
```

赢的钱来得越快（一次猜测为 1.42，六次为 1.0），失败则为游戏的最佳猜测支付，无论是否结束，并且每次无效移动花费 0.1。 TRL 单独记录每个术语，因此 `rewards/reward_win/mean` 随胜率上升。

### 运行示例

每一步进行 64 个游戏，每个游戏一个环境会话。 [Duplicate the ⟦T83⟧ Space](https://huggingface.co/spaces/openenv/wordle?duplicate=true) 并在副本上设置 `MAX_CONCURRENT_ENVS=96` 变量（64 场比赛，加上比赛之间仍处于关闭状态的会话）。

**选项：并置**

**并置模式（1 个 GPU，推荐）**

```bash
python examples/grpo_wordle/grpo_wordle.py --vllm-mode colocate --env-url https://<user>-wordle.hf.space
```

这在与训练相同的过程中运行 vLLM，仅需要一个 GPU。在我们的跑步中，一台 A100 80GB 跑完 150 个步大约需要 2 小时 15 分钟。

**选项：服务器**

**服务器模式（2 个以上 GPU，可扩展）**

```bash
# Terminal 1: Start vLLM inference server
CUDA_VISIBLE_DEVICES=0 VLLM_SERVER_DEV_MODE=1 vllm serve openenv/Qwen3-1.7B-Wordle-SFT --gpu-memory-utilization 0.9 --host 0.0.0.0 --port 8000 \
    --weight-transfer-config '{"backend": "nccl"}' \
    --logprobs-mode processed_logprobs

# Terminal 2: Run GRPO training with OpenEnv
CUDA_VISIBLE_DEVICES=1 python examples/grpo_wordle/grpo_wordle.py --vllm-mode server --vllm-server-url http://localhost:8000 \
    --env-url https://<user>-wordle.hf.space
```

### 结果

从我们的运行来看，每个模型进行一次训练，贪婪地播放相同的 30 个单词：|型号|胜利 |每场胜利的猜测|无效猜测 |
|---|---|---|---|
| Qwen3-1.7B | 0/30 | 0/30 - | 24 |
| + SFT | 10/30 | 3.2 | 41 | 41
| + SFT + GRPO ([model](https://huggingface.co/openenv/Qwen3-1.7B-Wordle-SFT-GRPO)) | 20/30 | 20/30 4.1 | 3 |

GRPO 大部分消除了重复和虚构的单词并赢得了更多比赛。大多数新的胜利需要 4 到 6 次猜测，因此每场胜利的猜测次数有所增加。这 30 个单词来自 TextArena 从中提取秘密的 156 个名词，模型也在训练中看到了这些名词，新的运行将赢得几场胜利（使用相同配方的两次 SFT 运行分别赢得了 10 场和 13 场比赛）。观看三个模型在 [Wordle Arena](https://huggingface.co/spaces/openenv/wordle-arena) 中的比赛，并在 [Trackio](https://huggingface.co/spaces/openenv/wordle-runs) 上查看训练曲线。

## 多环境训练

您可以同时跨多个环境训练单个模型。当您希望模型并行学习不同的技能时，这非常有用。例如，在同一次训练中玩 Wordle（语言推理）和 Catch（空间推理）。

关键思想是创建一个**元环境类**，它包装多个环境并使用数据集列将每个样本路由到正确的环境。

### 它是如何工作的1. 将 `"env"` 列（或类似列）添加到数据集中，用于标识每个样本所属的环境。
2. 在`reset(**kwargs)`中，阅读`kwargs["env"]`来选择该剧集的活动环境。
3.暴露所有环境中的工具；培训师发现所有公共方法。
4. 每个环境使用单独的奖励函数，对于不属于该环境的样本返回`None`。 TRL 使用 `nansum`/`nanmean` 处理 `None` 值。

### 示例：Wordle + Catch

[grpo_multi_env.py](https://github.com/huggingface/trl/blob/main/examples/grpo_multi_env/grpo_multi_env.py) 脚本同时在 Wordle 和 Catch 上进行训练：

```python
class MultiEnv:
    def __init__(self):
        self._wordle_client = None
        self._catch_client = None
        self.active = None
        self.reward = 0.0
        self.done = False

    def reset(self, **kwargs) -> str | None:
        self.active = kwargs.get("env", "wordle")
        self.reward = 0.0
        self.done = False

        if self.active == "wordle":
            if self._wordle_client is not None:
                try:
                    self._wordle_client.close()
                except Exception:
                    pass
            self._wordle_client = TextArenaEnv(base_url=WORDLE_URL).sync()
            result = self._wordle_client.reset()
            self._last_full_feedback = result.observation.messages[0].content
            self.reward = 0.0
            return self._last_full_feedback
        elif self.active == "catch":
            if self._catch_client is not None:
                try:
                    self._catch_client.close()
                except Exception:
                    pass
            self._catch_client = OpenSpielEnv(base_url=CATCH_URL).sync()
            result = self._catch_client.reset()
            self.done = result.observation.done
            return _format_catch_obs(result.observation.info_state)

    # Wordle tool
    def guess(self, guess: str) -> str:
        """Make a guess in the Wordle environment. ..."""
        ...

    # Catch tools
    def move(self, direction: str) -> str:
        """Move the paddle left or right. ..."""
        ...

    def stay(self) -> str:
        """Do nothing and let the ball fall one step. ..."""
        ...
```

关键模式：- **延迟客户端初始化**：在`reset()`而不是`__init__()`中创建客户端，以避免不必要的WebSocket连接。
- **重新打开前关闭**：在创建新客户端之前关闭之前的客户端，以避免服务器容量错误。
- **`kwargs` 路由**：数据集中的 `"env"` 列作为关键字参数传递到 `reset()`。
- **所有工具同时公开**：无论活动环境如何，模型都会将 `guess`、`move` 和 `stay` 视为可用工具。如果它调用了错误的工具（例如，Wordle 期间的`move`），该方法会引发一个`ValueError`，训练师可以优雅地捕捉到。在实践中，模型会根据系统提示学习使用正确的工具。

### 每个环境的奖励函数

对于来自其他环境的样本，每个奖励函数都会返回 `None`：

```python
def wordle_reward(environments, **kwargs) -> list[float | None]:
    return [env.reward if env.active == "wordle" else None for env in environments]

def catch_reward(environments, **kwargs) -> list[float | None]:
    rewards = []
    for env in environments:
        if env.active != "catch":
            rewards.append(None)
        elif env.done:
            rewards.append(max(env.reward, 0.0))
        else:
            rewards.append(0.0)
    return rewards
```

TRL在内部将`None`转换为`nan`，并使用`nansum`/`nanmean`进行聚合，因此每个样本仅根据其相关的奖励函数进行评分。

### 具有环境路由的数据集

```python
n = 500
dataset = Dataset.from_dict({
    "prompt": (
        [[{"role": "user", "content": wordle_prompt}]] * n
        + [[{"role": "user", "content": catch_prompt}]] * n
    ),
    "env": ["wordle"] * n + ["catch"] * n,
})
```

### 运行多环境示例

```bash
python examples/grpo_multi_env/grpo_multi_env.py \
    --wordle-url https://openenv-wordle.hf.space \
    --catch-url https://openenv-openspiel-env.hf.space \
    --vllm-mode colocate \
    --gradient-accumulation-steps 4 \
    --num-generations 8
```> [!提示]
> 跨多个环境进行训练时，监控每个奖励函数指标（`train/reward_func_0`、`train/reward_func_1` 等），而不是组合的 `train/reward`。组合的指标在环境之间交替，并且可能显得嘈杂。

## 运行环境

使用`environment_factory`时，训练器会自动连接到环境服务器。您只需要运行服务器即可。运行 OpenEnv 环境服务器有三种方法：

**选项：空格**

**连接到远程 Hugging Face Space** _（最简单）_

大多数示例脚本默认为托管空间（无需设置）：

```python
env = EchoEnv(base_url="https://openenv-echo-env.hf.space")
```

> [!警告]
> 对于训练，**将空间复制到您自己的帐户**以避免并发问题。训练器同时打开 N 个 WebSocket 连接（每代一个），共享空间可能不支持这一点。详情请参阅[Server concurrency](#server-concurrency)。

**选项：码头工人**

**Docker 容器** _（推荐用于生产）_

```bash
docker run -d -p 8001:8000 --platform linux/amd64 registry.hf.space/openenv-echo-env:latest
```

然后连接：

```python
env = EchoEnv(base_url="http://0.0.0.0:8001")
```

我们将端口 8001 映射到 8000，以使端口 8000 可用于 vLLM 服务器。

您还可以以编程方式启动容器：

```python
env = EchoEnv.from_docker_image("registry.hf.space/openenv-echo-env:latest")
```> [!注意]
> 您可以在 Hub 上找到任意 Space 的 Docker 镜像：打开 Space 页面 → **⋮（三个点）** → **“本地运行”。**
>
> ![open_env_launch_docker](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/open_env_launch_docker.png)

**选项：本地**

**本地Python进程**_（用于开发）_

```bash
hf download openenv/echo_env --repo-type=space --local-dir=echo_env
python -m uvicorn echo_env.src.envs.echo_env.server.app:app --host 0.0.0.0 --port 8001
```

然后连接：

```python
env = EchoEnv(base_url="http://0.0.0.0:8001")
```

欲了解更多详情，请参阅[OpenEnv catalog](https://openenv.github.io/OpenEnv/main/environments)。

## 环境目录

探索当前维护环境目录的最佳方法是访问官方 OpenEnv [catalog](https://huggingface.co/collections/openenv/environment-hub)。

要创建您自己的环境，请查看 [Building Your Own Environment with OpenEnv](https://openenv.github.io/OpenEnv/main/getting_started/environment-builder) 上的指南。环境与 Hub 紧密集成，因此您可以推送新环境供社区重用。

## 服务器并发

使用 `environment_factory` 时，训练器在生成批次中的每次部署中创建一个环境实例，并且每个实例通常在服务器上打开自己的 WebSocket 会话。在整个运行过程中，实例会被池化并重用（通过`reset()`），因此这些会话在步骤之间保持打开状态。因此，使用 [GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)，服务器必须接受 `generation_batch_size` 并发会话：每个进程持有 `per_device_train_batch_size × steps_per_generation` 实例（如果 `per_device_eval_batch_size` 越大，则数量越多），并且 `generation_batch_size`（默认 `per_device_train_batch_size × num_processes × gradient_accumulation_steps`）是进程的总和。通过 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)，最多可以运行 `max_concurrent_rollouts` 部署以及环境实例。默认情况下，OpenEnv 服务器仅允许 1 个并发会话。当训练器打开的会话数量超过服务器允许的数量时，额外的会话将被拒绝，并出现 `CAPACITY_REACHED` 错误。

要接受更多会话，这两者都必须保留在服务器上：

1.环境支持并发会话。它声明它：

```python
SUPPORTS_CONCURRENT_SESSIONS: bool = True
```

2. 服务器应用程序设置会话限制。 OpenEnv 存储库中的大多数环境从 `MAX_CONCURRENT_ENVS` 环境变量中读取它，因此您可以在启动服务器时设置它（例如 `MAX_CONCURRENT_ENVS=64`）或作为 Hugging Face Space 的变量。在您自己的服务器应用程序中：

```python
app = create_app(
    create_my_environment,
    MyAction,
    MyObservation,
    max_concurrent_envs=int(os.getenv("MAX_CONCURRENT_ENVS", "64")),  # >= generation_batch_size
)
```

> [!警告]
> 仅针对会话相互隔离的环境声明`SUPPORTS_CONCURRENT_SESSIONS = True`。所有会话都在同一服务器进程中运行，因此模块级全局变量、共享文件或临时目录、共享解释器或子进程或环境变量让一个情节或模型编写的代码影响另一个情节。如果环境不支持并发会话，请改为运行多个服务器实例（例如每个部署一个）并将环境实例分布在它们之间。> [!提示]
> 例如，对于`per_device_train_batch_size=1`、`gradient_accumulation_steps=64`和单个进程，服务器需要至少 64 个并发会话。

## `environment_factory` 与 `rollout_func`

[GRPOTrainer](/docs/trl/v1.20.0/en/grpo_trainer#trl.GRPOTrainer)支持两种基于环境的培训方法：

- **`environment_factory`**（推荐）：您使用工具方法定义环境类，训练器自动处理生成、工具调用解析和多轮循环。这是本指南通篇使用的方法。
- **`rollout_func`**：您自己编写整个生成和环境交互循环。这可以完全控制如何生成完成、如何执行工具以及如何计算奖励。

当 `environment_factory` 不适合您的用例时，请使用 `rollout_func`。例如，**外部代理服务器**，其中外部服务器拥有生成循环并管理其自己的代理环境交互协议。

## 线束训练：训练真正的编码代理（Harbor）

上面的集成是**白盒**：TRL 驱动多匝循环本身。它对每个回合进行采样，解析工具调用，运行它们，然后反馈结果。有些代理无法以这种方式驱动，因为它们拥有自己的循环。像[⟦T131⟧](https://opencode.ai)或[⟦T132⟧](https://github.com/anthropics/claude-code)这样的生产编码代理工具具有自己的规划器、工具集、上下文管理和停止条件。您想要训练那个确切的代理，而不是重新实现它。

为此，TRL 提供了一个基于 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer) 构建的实验性 **黑盒（循环拥有）** 路径：`HarnessAsyncGRPOTrainer` 驱动 OpenEnv 会话工厂。代理及其沙箱来自 [Harbor](https://openenv.github.io/OpenEnv/main/environments/harbor)，通过 OpenEnv 和 `openenv harbor serve` 提供服务，因此 Harbor 安装的每个代理都可以以相同的方式进行训练：您可以选择一个带有 `--harness` 的代理。请参阅 [⟦T136⟧](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor) 了解完整示例，包括 Hugging Face Jobs 启动器。

> [!注意]
> 此路径需要 `openenv>=0.7.0`，这是带有 `TrainingTrace` 捕获 API 的第一个版本：`pip install "openenv>=0.7.0"`。

### 它是如何工作的

TRL 在这里不对每个回合进行采样。代理自行运行完成，TRL 读回它所做的事情：1. OpenEnv Harbor 服务器在沙箱（例如 E2B）中的 Harbor 任务上启动代理。代理进行的每个模型调用都会通过服务器的捕获代理到达 vLLM 服务器，该服务器记录引擎自己的提示和完成令牌 ID、采样的日志概率以及每个令牌的丢失掩码。
2. 当代理停止时，任务自己的验证器对结果进行评分，TRL 从 OpenEnv 接收经过验证的`TrainingTrace`，并根据其令牌 ID 和掩码构建训练行。 TRL 不会重新标记捕获的提示。
3. GRPO 在这些行上进行训练。奖励通过组相对优势传播到每个经过训练的令牌，并且新的权重被同步回同一 vLLM 服务器。

每个部署都在其自己的隔离会话中运行，具有自己的沙箱和自己的捕获会话。隔离很重要有两个原因：代理必须准确捕获该部署的令牌，并且一个部署不得干扰另一个部署。 `max_concurrent_rollouts` 设置控制同时运行的卷展数量，并且服务器的 `MAX_CONCURRENT_ENVS` 必须至少为 `max_concurrent_rollouts + 1`（工厂为任务元数据保留一个额外的连接）。

### 接线`HarnessAsyncGRPOTrainer`采用与[AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)类似的模型、配置和数据集，并用会话工厂代替`reward_funcs`、`tools`和`environment_factory`。如果没有 `harness_adapter`，代理拥有其循环。训练器使用自己的采样策略构建会话工厂，因此您可以向它传递一个可调用的，例如 `partial(HarborSessionFactory, ...)`，而不是构建的工厂。每个会话都会返回一个 OpenEnv `TrainingTrace`，其中包含精确的引擎令牌、行为日志概率和预填充掩码。 `rollout_reward_fn`可选；如果没有它，TRL 将使用会话的验证者奖励。

```python
from functools import partial

from harbor_env.harness import HarborSessionFactory

from trl import AsyncGRPOConfig
from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer

factory = partial(
    HarborSessionFactory,
    "http://localhost:8200",       # the OpenEnv Harbor server
    split="<hf-dataset>",          # a Harbor task dataset the server serves
    harness="mini-swe-agent",      # or "opencode", "claude-code", ...
    sandbox="e2b",
    llm_url=vllm_url,
    model=model,
)
config = AsyncGRPOConfig(num_generations=8, max_concurrent_rollouts=8, vllm_server_base_url=vllm_url)
trainer = HarnessAsyncGRPOTrainer(
    model=model,
    harness_session_factory=factory,  # called by the trainer with its sampling policy
    args=config,
    train_dataset=dataset,
    rollout_reward_fn=my_reward,      # outcome -> float | None
)
trainer.train()
```

### 你需要定义什么

OpenEnv 拥有捕获验证和令牌选择。 TRL 将生产者的全序列掩码转换为其内部完成掩码，打包结果行并应用 GRPO。它不会重建令牌或推断哪些调用属于代理。

#### `rollout_reward_fn`：如何获得首次展示分数

`Callable[[HarnessRolloutOutcome], float | None]`

TRL 不知道成功对您的任务意味着什么，因此您将每次完成的部署转化为标量奖励。该函数接收一个`HarnessRolloutOutcome`，描述代理做了什么：- `env_reward` (`float | None`)：来自任务验证者的奖励，或者当无法评分时的`None`。
- `completion` (`list[dict]`)：最终消息记录。
- `trace` (`list[TraceEntry]`)：选定的 OpenEnv 捕获记录，包括零屏蔽轮次。
- `tool_call_count` 和 `tool_failure_count` (`int`)：代理进行了多少次工具调用，以及有多少次看起来像是失败。
- `tool_calls_by_name` (`dict[str, int]`)：每个工具的调用，例如`{"bash": 3, "edit": 2}`。
- `timed_out` (`bool`)：代理是否用完其时间预算。

返回 `float`，或返回 `None` 将部署标记为不可评分，以便将其从组基线中删除，而不是计为零。如果您不传递此函数，则按原样使用原始 `env_reward`。 Harbor 的例子将验证者的正确性作为主要信号，并仅在任务解决时添加一个小的工具效率奖励。> [!注意]
> **为什么不直接使用验证器？** 验证器是环境的工作，它回答一个问题，“结果有多正确”，这使其保持干净并可重复用于评估。您训练的奖励是一个单独的训练时决策（将分数二值化、惩罚退化行为、放弃不可评分的部署）。它还需要验证者永远看不到的信号，因为验证者只检查最终结果，而`rollout_reward_fn`还获得轨迹（工具计数，`timed_out`，轨迹）。例如，部署可以通过一些测试但从未运行`bash`；只有`rollout_reward_fn`可以看到并惩罚它。

#### 代币资格来自 OpenEnv

`session.fetch_training_trace()` 返回经过验证的`TrainingTrace`。每个回合都有一个独特的`node_id`、`prompt_token_ids`、`completion_token_ids`、`per_token_logps`以及提示加完成所需的`loss_mask`。提示位置为零。保留部分完成掩码，包括辅助响应中的零。

例如，提示 `[10, 11]`、完成`[20, 21, 22]` 和掩码 `[0, 0, 1, 0, 1]` 在标记 20 和 22 上进行训练。标记 21 保留上下文。保留完全屏蔽的完成以用于上下文和使用情况统计。生产者排除辅助调用和丢弃的重试。此 API 中没有 `train_turn_fn` 或 `agent_turn_fn` 参数。现有集成必须将选择移至其 OpenEnv 掩码中。任务的验证者仍然独立于代币资格。

格式错误的捕获在 OpenEnv 边界处失败并停止训练。传输故障仍然无法记录。重写的历史记录从单独的行开始，保留采样的标记和对数概率。多行仍然共享推出奖励；此 API 不会更改 GRPO 的权重。

### 指标

安全带训练器以相同的名称记录 [tool metrics](async_grpo_trainer#tool-metrics) 和 [AsyncGRPOTrainer](/docs/trl/v1.20.0/en/async_grpo_trainer#trl.AsyncGRPOTrainer)，但存在以下差异：- 当代理拥有其循环（无 `harness_adapter`）时，将根据上次请求中的工具结果估计失败：当结果文本包含 `error`、`failed`、`traceback` 或 `exception`（不区分大小写）时，结果将计为失败，并且使用相同工具和相同前 200 个字符的结果将计数一次。 `tools/latency_s` 和 `tools/<name>/latency_s` 未记录，因为 OpenEnv 的跟踪没有时间戳。
- 对于 `harness_adapter`，当线束报告错误时，工具调用将被视为失败。一个模型回复和下一个请求之间的时间平均分配给该回合的工具调用，并记录为它们的 `tools/latency_s`，因此它包括线束自身的开销。最后一个回合没有计时。
- `tools/unknown_name_count`、`tools/parallel_calls_mean` 和 `tools/loop_exhausted_frac` 来自内置工具循环且未记录。
- 训练器本身没有工具，因此`tools/call_frequency`和`tools/failure_frequency`仅计算至少有一次部署称为工具的组。
- `rollout/correctness_mean` 仅与 `rollout_reward_fn` 一起记录：验证者的 `env_reward`，在具有该`env_reward` 的部署中取平均值。

### 要求

OpenEnv Harbor 服务器拥有数据集和沙箱。它需要沙箱后端的凭证（例如`E2B_API_KEY`）：

```bash
MAX_CONCURRENT_ENVS=9 openenv harbor serve --dataset <hf-dataset> --port 8200 --capture-port 8300 --expose gradio
```vLLM 服务器必须公开工具调用和真实令牌 ID，并启用 NCCL 权重同步，以便代理始终符合当前策略。推出和权重更新必须使用相同的 vLLM 服务器：

```bash
vllm serve <model> --gpu-memory-utilization 0.9 \
    --enable-auto-tool-choice --tool-call-parser <parser> \
    --logprobs-mode processed_logprobs \
    --return-tokens-as-token-ids \
    --weight-transfer-config '{"backend":"nccl"}'
```

> [!注意]
> 循环拥有的训练在 `trl.experimental` 下运行，并且其 API 可能会发生变化。该示例固定了用于测试的 OpenEnv 版本；请参阅其[README](https://github.com/huggingface/trl/tree/main/examples/async_grpo_harbor)了解确切的设置。

### 开放奖励
https://huggingface.co/docs/trl/v1.20.0/openreward.md