<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 拥抱脸部 MCP 服务器

Hugging Face MCP（模型上下文协议）服务器将兼容 MCP 的 AI 助手（例如 Codex、Cursor、VS Code 扩展、Zed、ChatGPT 或 Claude Desktop）直接连接到 Hugging Face Hub。连接后，您的助手可以在编辑器、聊天或 CLI 中搜索和探索 Hub 资源并使用社区工具。

## 你可以做什么

- 搜索和探索 Hub 资源：模型、数据集、空间、论文等。
- 使用自然语言查询搜索 Hugging Face 文档。
- 安排和运行作业并使用沙箱
- 通过[Spaces](https://hf.co/spaces)上托管的 MCP 兼容 Gradio 应用程序运行社区工具。
- 通过元数据、链接和上下文将结果带回您的助手。

## 开始吧

1. 登录后打开[MCP settings](https://huggingface.co/settings/mcp)。

2. 选择您的客户端：选择与 MCP 兼容的客户端（例如 Cursor、VS Code、Zed、Claude Desktop）。该页面显示客户特定的说明和可供复制的配置片段。

3. 粘贴并重新启动：将代码片段复制到客户端的 MCP 配置中，保存并重新启动/重新加载客户端。您应该会在客户端中看到“Hugging Face”（或类似内容）列为已连接的 MCP 服务器。> [!提示]
> 设置页面生成您的客户期望的准确配置。使用它而不是手动编写配置。

![MCP Settings Example](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hf-mcp-settings-new.png)

## 使用服务器

连接后，请您的助手使用拥抱脸部工具。提示示例：

- “搜索 Qwen 3.6 量化的拥抱脸部模型。”
- “找到一个可以转录音频文件的空间。”
- “显示有关天气时间序列的数据集。”
- “创建吉卜力猫风格的 1024 x 1024 图像。”
- “如何将 LoRA 适配器与 PEFT 结合使用？” （使用文档语义搜索）
- “查找有关视觉语言模型的论文。”

您的助手将使用 MCP 服务器公开的工具（包括您选择的空间，如下一节所示）导航 Hub 并返回结果（标题、所有者、下载、链接等）。然后，您可以在 Hub 上打开资源或在同一个聊天中继续迭代。

![HF MCP with Spaces in VS Code](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hf-mcp-vscode.png)

## 内置工具

大多数 Hub 任务可以通过内置的`hf_fs` 工具高效完成。它可以让您的助手高效地导航中心，包括文档和空间的语义搜索。

您可以从 [MCP settings](https://huggingface.co/settings/mcp) 页面配置额外的工具。|工具|描述 |
|------|-------------|
| **贡献存储库** |创建文件并将其写入这些已创建的存储库 |
| **沙箱** |创建和使用沙箱：包括沙箱文件管理 |
| **运行和管理作业** |在 Hugging Face 基础设施上运行、监控和安排作业。 |

> [!提示]
> 不时添加实验工具。尝试并反馈
> 它们是否改善您的体验[here](https://huggingface.co/spaces/huggingface/HuggingDiscussions/discussions/69)

## 添加社区工具（Spaces）

您可以使用社区构建的兼容 MCP 的 Gradio Spaces 来扩展您的设置：

- 通过 MCP 支持[here](https://huggingface.co/spaces?filter=mcp-server) 探索空间。
- 在 Hugging Face [here](https://huggingface.co/settings/mcp) 的 MCP 设置中添加相关空间。

Gradio MCP 应用程序将其功能公开为工具（带有参数和描述），以便您的助手可以直接调用它们。请重新启动或刷新您的客户端，以便它获取您添加的新工具。

![image/png](https://cdn-uploads.huggingface.co/production/uploads/5f17f0a0925b9863e28ad517/ex9KRpvamn84ZaOlSp_Bj.png)

查看我们关于空间作为 MCP 服务器[here](https://huggingface.co/docs/hub/spaces-mcp-servers#add-an-existing-space-to-your-mcp-tools) 的专用指南。

### 空格选项

您的[MCP settings](https://huggingface.co/settings/mcp)提供了多个选项来自定义空间的工作方式：|选项 |描述 |
|--------|-------------|
| **动态空间** |在运行时动态调用 MCP 空间。启用后，您的助手可以即时发现和使用 MCP 兼容的空间，而无需手动添加它们。 |
| **删除嵌入图像** |删除由 Gradio Spaces 生成的嵌入图像。如果您的 MCP 客户端的图像支持有限或您需要纯文本响应，则非常有用。 |

## 了解更多

- 设置和客户端设置：https://huggingface.co/settings/mcp
- 变更日志公告：https://huggingface.co/changelog/hf-mcp-server
- 拥抱脸部 MCP 服务器：https://huggingface.co/mcp
- 使用 Gradio Spaces 构建您自己的 MCP 服务器：https://www.gradio.app/guides/building-mcp-server-with-gradio

### 抱脸特工技能
https://huggingface.co/docs/hub/agents-skills.md

# 技能

> [!提示]
> 正在寻找 `hf` CLI 技能？这是将您的代理连接到 Hugging Face Hub 和生态系统的最快方式。请参阅[Hugging Face CLI for AI Agents](./agents-cli)指南。

Hugging Face 提供了一套专为 AI 构建者打造的精选技能。训练模型、创建数据集、运行评估、跟踪实验。每个技能都是一个独立的`SKILL.md`，您的代理在执行任务时遵循它。技能适用于所有主要编码代理：Claude Code、OpenAI Codex、Google Gemini CLI 和 Cursor。了解有关格式的更多信息，请访问[agentskills.io](https://agentskills.io)。

## 安装

**选项：克劳德代码**

```bash
# install a specific Skill with the hf CLI (use --global to install it for all projects)
hf skills add <skill-name> --global
```

`hf-cli` 技能也可以作为克劳德代码插件使用：

```bash
/plugin marketplace add huggingface/skills
/plugin install hf-cli@huggingface-skills
```

**选项：OpenAI Codex**

将技能从[repository](https://github.com/huggingface/skills)复制或符号链接到法典标准`.agents/skills`位置之一（例如`$REPO_ROOT/.agents/skills`或`$HOME/.agents/skills`）。 Codex 通过代理技能标准自动发现它们。

或者，使用捆绑的 [⟦T17⟧](https://github.com/huggingface/skills/blob/main/agentsmd/AGENTS.md) 作为后备。

**选项：Gemini CLI**

```bash
gemini extensions install https://github.com/huggingface/skills.git --consent
```

**选项：光标**

使用 [repository URL](https://github.com/huggingface/skills) 通过 Cursor 插件流程安装。该存储库包括 `.cursor-plugin/plugin.json` 和 `.mcp.json` 清单。

## 可用技能|技能|它有什么作用 |
| -----| ------------ |
| [⟦T20⟧](https://github.com/huggingface/skills/tree/main/skills/hf-cli) |通过`hf` CLI 进行集线器操作：下载、上传、管理存储库、运行作业 |
| [⟦T22⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-datasets) |探索数据集、对行进行分页、搜索文本、应用过滤器 |
| [⟦T23⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-llm-trainer) |在 HF 职位上使用 TRL（SFT、DPO、GRPO）培训或微调法学硕士 |
| [⟦T24⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-vision-trainer) |训练目标检测和图像分类模型 |
| [⟦T25⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-community-evals) |在本地硬件上对 Hugging Face Hub 上的模型运行评估 |
| [⟦T26⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-trackio) |使用 Trackio 跟踪和可视化 ML 训练实验 |
| [⟦T27⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-papers) |在 Markdown 中查找并阅读 Hugging Face 纸质页面 |
| [⟦T28⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-paper-publisher) |在该中心发布和管理研究论文 |
| [⟦T29⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-tool-builder) |为 HF API 操作构建可重用脚本 |
| [⟦T30⟧](https://github.com/huggingface/skills/tree/main/skills/huggingface-gradio) |构建 Gradio Web UI 和演示 |
| [⟦T31⟧](https://github.com/huggingface/skills/tree/main/skills/transformers-js) |使用 WebGPU/WASM 在 JavaScript/TypeScript 中运行 ML 模型 |

## 使用技巧

安装后，直接在提示中提及技能：

- “使用 HF 模型训练器 Skill 在 Capybara 数据集上通过 SFT 微调 Qwen3-0.6B”
- “使用 HF 评估技能将基准结果添加到我的模型卡中”
- “使用 HF 数据集技能从这些示例创建新数据集”您的代理会自动加载相应的`SKILL.md`指令和帮助程序脚本。

## 资源

- [Skills Repository](https://github.com/huggingface/skills) - 浏览并贡献
- [Agent Skills format](https://agentskills.io/home) - 规范和文档
- [CLI Guide](./agents-cli) - 用于 AI 代理的 Hugging Face CLI
- [MCP Guide](./agents-mcp) - 与技能一起使用

### 使用 HF SDK 构建代理
https://huggingface.co/docs/hub/agents-sdk.md

# 使用 SDK 构建

使用 Hugging Face 代理 SDK 构建 MCP 支持的代理。 `huggingface_hub` (Python) 和 `@huggingface/tiny-agents` (JavaScript) 库提供了将 LLM 连接到 MCP 工具所需的一切。

## 安装

**选项：Python**

```bash
pip install "huggingface_hub[mcp]"
```

**选项：JavaScript**

```bash
npm install @huggingface/tiny-agents
# or
pnpm add @huggingface/tiny-agents
```

## 快速入门：运行代理

最快的入门方法是使用 `tiny-agents` CLI：

**选项：Python**

```bash
tiny-agents run julien-c/flux-schnell-generator
```

**选项：JavaScript**

```bash
npx @huggingface/tiny-agents run "julien-c/flux-schnell-generator"
```

这将从[tiny-agents collection](https://huggingface.co/datasets/tiny-agents/tiny-agents)加载代理，连接到其MCP服务器，并开始交互式聊天。

## 使用代理类

`Agent` 类管理聊天循环和 MCP 工具执行。它使用 [Inference Providers](https://huggingface.co/docs/inference-providers) 来运行 LLM。

**选项：Python**

```python
from huggingface_hub import Agent
import asyncio

agent = Agent(
    model="Qwen/Qwen2.5-72B-Instruct",
    provider="novita",
    servers=[
        {
            "type": "sse",
            "url": "https://evalstate-flux1-schnell.hf.space/gradio_api/mcp/sse"
        }
    ]
)

async def main():
    async for chunk in agent.run("Generate an image of a sunset"):
        if hasattr(chunk, 'choices'):
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end="")

asyncio.run(main())
```

有关所有选项，请参阅[Agent reference](https://huggingface.co/docs/huggingface_hub/package_reference/mcp#huggingface_hub.Agent)。

**选项：JavaScript**

```typescript
import { Agent } from "@huggingface/tiny-agents";

const agent = new Agent({
    model: "Qwen/Qwen2.5-72B-Instruct",
    provider: "novita",
    apiKey: REDACTED,
    servers: [
        {
            type: "sse",
            url: "https://evalstate-flux1-schnell.hf.space/gradio_api/mcp/sse"
        }
    ]
});

await agent.loadTools();

for await (const chunk of agent.run("Generate an image of a sunset")) {
    if ("choices" in chunk) {
        const delta = chunk.choices[0]?.delta;
        if (delta.content) {
            console.log(delta.content);
        }
    }
}
```

有关所有选项，请参阅[tiny-agents documentation](https://huggingface.co/docs/huggingface.js/tiny-agents/README)。

## 直接使用MCPClient

如需更多控制，请使用`MCPClient`直接管理MCP服务器和工具调用。

**选项：Python**```python
import asyncio
from huggingface_hub import MCPClient

async def main():
    async with MCPClient(
        model="Qwen/Qwen2.5-72B-Instruct",
        provider="novita",
    ) as client:
        # Connect to an MCP server
        await client.add_mcp_server(
            type="sse", 
            url="https://evalstate-flux1-schnell.hf.space/gradio_api/mcp/sse"
        )

        # Process a request with tools
        messages = [{"role": "user", "content": "Generate an image of a sunset"}]

        async for chunk in client.process_single_turn_with_tools(messages):
            if hasattr(chunk, 'choices'):
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="")

asyncio.run(main())
```

有关所有选项，请参阅[MCPClient reference](https://huggingface.co/docs/huggingface_hub/package_reference/mcp#huggingface_hub.MCPClient)。

**选项：JavaScript**

JavaScript SDK 使用 `Agent` 类进行 MCP 交互。对于较低级别的控制，请参阅[@huggingface/mcp-client](https://huggingface.co/docs/huggingface.js/mcp-client/README)包。

## 分享你的经纪人

向 Hub 上的[tiny-agents collection](https://huggingface.co/datasets/tiny-agents/tiny-agents) 贡献代理。包括：

- `agent.json` - 代理配置（必填）
- `PROMPT.md` 或 `AGENTS.md` - 系统提示（可选）
- `EXAMPLES.md` - 示例提示和用例（可选）

## 了解更多

- [huggingface_hub MCP Reference](https://huggingface.co/docs/huggingface_hub/package_reference/mcp) - Python API 参考
- [tiny-agents Documentation](https://huggingface.co/docs/huggingface.js/tiny-agents/README) - JavaScript API 参考
- [Inference Providers](https://huggingface.co/docs/inference-providers) - 可用的法学硕士提供商
- [tiny-agents Collection](https://huggingface.co/datasets/tiny-agents/tiny-agents) - 浏览社区代理
- [MCP Server Guide](./agents-mcp) - 连接到 Hugging Face MCP 服务器

### 带有 llama.cpp 的本地代理
https://huggingface.co/docs/hub/agents-local.md