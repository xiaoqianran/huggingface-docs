<!-- huggingface-docs: machine-translated zh-CN from English source -->

# Langfuse 的空间

本指南向您展示如何在 Hugging Face Spaces 上部署 Langfuse 并开始检测您的 LLM 应用程序以实现可观察性。此集成可帮助您在 Hugging Face Hub 上试验 LLM API、在一个位置管理提示并评估模型输出。

## 朗芙斯是什么？

[Langfuse](https://langfuse.com) 是一个开源 LLM 工程平台，可帮助团队协作调试、评估和迭代其 LLM 应用程序。 

Langfuse 的主要功能包括用于捕获应用程序执行流完整上下文的 LLM 跟踪、用于集中和协作提示迭代的提示管理、用于评估输出质量的评估指标、用于测试和基准测试的数据集创建，以及用于试验提示和模型配置的游乐场。

_该视频是 Langfuse 功能的 10 分钟演练：_

[10 min Walkthrough of Langfuse – Open Source LLM Observability, Evaluation, and Prompt Management](https://www.youtube.com/embed/2E8iTvGo9Hs?si=i_mPeArwkWc5_4EO)

## 为什么选择法学硕士可观察性？- 随着语言模型变得越来越流行，理解它们的行为和性能非常重要。
- **LLM 可观察性**涉及通过其输出监控和了解 LLM 申请的内部状态。
- 这对于应对以下挑战至关重要：
  - **复杂的控制流**具有重复或链式调用，使得调试具有挑战性。
  - **非确定性输出**，增加了一致质量评估的复杂性。
  - **不同的用户意图**，需要深入理解才能改善用户体验。
- 构建 LLM 应用程序涉及复杂的工作流程，可观察性有助于管理这些复杂性。

## 步骤 1：在 Spaces 上设置 Langfuse

Langfuse Hugging Face Space 允许您只需点击几下即可启动并运行已部署的 Langfuse 版本。

[⟦T43⟧](https://huggingface.co/new-space?template=langfuse/langfuse-template-space)

要开始，请单击上面的按钮或按照以下步骤操作：1. 创建一个[**new Hugging Face Space**](https://huggingface.co/new-space)
2. 选择 **Docker** 作为 Space SDK
3. 选择 **Langfuse** 作为空间模板
4. 附加 **[Storage Bucket](https://huggingface.co/docs/hub/storage-buckets)** 以确保您的 Langfuse 数据在重新启动后仍保留
5. 确保空间设置为 **公共** 可见性，以便 Langfuse API/SDK 可以访问该应用程序（有关更多详细信息，请参阅下面的注释）
6. [可选但建议]为了安全部署，请替换**环境变量**的默认值：
   - `NEXTAUTH_SECRET`：用于验证登录会话cookie，使用`openssl rand -base64 32`生成至少具有256熵的秘密。
   - `SALT`：用于加盐哈希API密钥，使用`openssl rand -base64 32`生成至少具有256熵的秘密。
   - `ENCRYPTION_KEY`：用于加密敏感数据。必须是256位，64个十六进制格式的字符串字符，通过：`openssl rand -hex 32`生成。
7. 单击**创建空间**！

![Clone the Langfuse Space](https://langfuse.com/images/cookbook/huggingface/huggingface-space-setup.png)

### 用户访问

您的 Langfuse Space 已预先配置了 Hugging Face OAuth 以进行安全身份验证，因此您需要在首次登录时按照弹出窗口中的说明授权 `read` 访问您的 Hugging Face 帐户。

进入应用程序后，您可以使用[the native Langfuse features](https://langfuse.com/docs/rbac)来管理组织、项目和用户。Langfuse 空间_必须_设置为**公共**可见性，以便 Langfuse API/SDK 可以访问应用程序。这意味着默认情况下，任何登录的 Hugging Face 用户都可以访问 Langfuse 空间。

您可以通过两种不同的方法阻止新用户注册和访问该空间：

#### 1.（推荐）Hugging Face 本机组织级 OAuth 限制

如果您想限制仅对指定组织的成员进行访问，您只需在空间的`README.md`文件中设置`hf_oauth_authorized_org`元数据字段，如[here](https://huggingface.co/docs/hub/spaces-oauth#create-an-oauth-app)所示。

配置后，只有属于指定组织的成员的用户才能访问该空间。

#### 2.手动访问控制

您还可以通过将 `AUTH_DISABLE_SIGNUP` 环境变量设置为 `true` 来限制每个用户的访问。在设置此变量之前，请确保您首先登录并通过了空间的身份验证，否则您自己的用户个人资料将无法进行身份验证。> [!提示]
> **注意：** 如果您已将 `AUTH_DISABLE_SIGNUP` 环境变量设置为 `true` 以限制访问，并且想要授予新用户访问该空间的权限，则需要首先将其设置回 `false`（等待重建完成），添加用户并让他们使用 OAuth 进行身份验证，然后将其设置回 `true`。

## 步骤2：使用Langfuse

现在您已经运行了 Langfuse，您可以开始检测您的 LLM 应用程序以捕获跟踪并管理您的提示。让我们看看如何！

### 监控任何应用程序 

Langfuse 与模型无关，可用于跟踪任何应用程序。请按照 Langfuse 文档中的 [get-started guide](https://langfuse.com/docs) 操作，了解如何检测代码。

Langfuse 与许多流行的 LLM 框架保持原生集成，包括 [Langchain](https://langfuse.com/docs/integrations/langchain/tracing)、[LlamaIndex](https://langfuse.com/docs/integrations/llama-index/get-started) 和 [OpenAI](https://langfuse.com/docs/integrations/openai/python/get-started)，并提供 Python 和 JS/TS SDK 来检测您的代码。 Langfuse 还提供各种 API 端点来提取数据，并已被其他开源项目集成，例如[Langflow](https://langfuse.com/docs/integrations/langflow)、[Dify](https://langfuse.com/docs/integrations/dify) 和 [Haystack](https://langfuse.com/docs/integrations/haystack/get-started)。

### 示例 1：跟踪对推理提供程序的调用

作为一个简单的示例，以下是如何使用 Langfuse Python SDK 跟踪对 [Inference Providers](https://huggingface.co/docs/inference-providers/en/index) 的 LLM 调用。请务必首先配置您的 `LANGFUSE_HOST`、`LANGFUSE_PUBLIC_KEY` 和 `LANGFUSE_SECRET_KEY` 环境变量，并确保您有 [authenticated with your Hugging Face account](https://huggingface.co/docs/huggingface_hub/en/quick-start#authentication)。

```python
from langfuse.openai import openai
from huggingface_hub import get_token

client = openai.OpenAI(
    base_url="https://router.huggingface.co/hf-inference/models/meta-llama/Llama-3.3-70B-Instruct/v1",
    api_key=get_token(),
)

messages = [{"role": "user", "content": "What is observability for LLMs?"}]

response = client.chat.completions.create(
    model="meta-llama/Llama-3.3-70B-Instruct",
    messages=messages,
    max_tokens=100,
)
```

### 示例 2：监控 Gradio 应用程序

我们创建了一个 Gradio 模板空间，展示了如何使用 Hugging Face 模型创建简单的聊天应用程序，并在 Langfuse 中跟踪模型调用和用户反馈 - 无需离开 Hugging Face。

[⟦T45⟧](https://huggingface.co/spaces/langfuse/langfuse-gradio-example-template?duplicate=true)

首先，[duplicate this Gradio template space](https://huggingface.co/spaces/langfuse/langfuse-gradio-example-template?duplicate=true) 并按照[README](https://huggingface.co/spaces/langfuse/langfuse-gradio-example-template/blob/main/README.md) 中的说明进行操作。

## 步骤3：在Langfuse中查看痕迹

一旦您检测了您的应用程序，并将跟踪或用户反馈引入 Langfuse，您就可以在 Langfuse 中查看您的跟踪。

![Example trace with Gradio](https://langfuse.com/images/cookbook/huggingface/huggingface-gradio-example-trace.png)

_[Example trace in the Langfuse UI](https://langfuse-langfuse-template-space.hf.space/project/cm4r1ajtn000a4co550swodxv/traces/9cdc12fb-71bf-4074-ab0b-0b8d212d839f?timestamp=2024-12-20T12%3A12%3A50.089Z&view=preview)_

## 其他资源和支持

- [Langfuse documentation](https://langfuse.com/docs)
- [Langfuse GitHub repository](https://github.com/langfuse/langfuse)
- [Langfuse Discord](https://langfuse.com/discord)
- [Langfuse template Space](https://huggingface.co/spaces/langfuse/langfuse-template-space)

如需更多帮助，请在 [GitHub discussions](https://langfuse.com/discussions) 或 [open an issue](https://github.com/langfuse/langfuse/issues) 上打开支持线程。

### 情节冲撞空间
https://huggingface.co/docs/hub/spaces-sdks-docker-dash.md

# 冲向空格

借助 Dash Open Source，您可以使用纯 Python 在笔记本电脑上创建数据应用程序，无需 JavaScript。通过使用开源构建 [sample app](https://dash.plotly.com/tutorial) 来熟悉 Dash。当您的 Dash 应用程序准备好供部门或公司范围内使用时，可使用 [Dash Enterprise](https://plotly.com/dash/) 进行扩展。或者，从一开始就使用 Dash Enterprise 启动您的计划，以解锁开发人员生产力的提高并从 Plotly 团队获得实际加速。

## 在 Spaces 上部署 Dash

要开始使用 Dash on Spaces，请单击下面的按钮：

[⟦T47⟧](http://huggingface.co/new-space?template=plotly/dash-app-template)

这将开始使用 Plotly 的 Dash Docker 模板构建您的空间。如果成功，您应该会看到与[Dash template app](https://huggingface.co/spaces/plotly/dash-app-template)类似的应用程序。

## 定制您的 Dash 应用

如果您以前从未使用过 Dash 构建过，我们建议您开始使用我们的 [Dash in 20 minutes tutorial](https://dash.plotly.com/tutorial)。

创建 Dash Space 时，您将获得一些关键文件来帮助您入门：

### 1.app.py

这是定义项目核心逻辑的主应用程序文件。 Dash 应用程序通常采用模块结构，您可以选择将布局、回调和数据分离到其他文件中，例如 `layout.py` 等。

在`app.py`里面你会看到：

1.`from dash import Dash, html`
   我们导入 `Dash` 对象来定义我们的应用程序，以及 `html` 库，它为我们提供了构建项目的构建块。2.`app = Dash()`
   在这里，我们定义我们的应用程序。布局、服务器和回调都_绑定_到`app`对象。

3.`server = app.server`
   在这里，我们定义服务器变量，用于在生产中运行应用程序。

4.`app.layout = `
   入门应用程序布局定义为 Dash 组件列表、单个 Dash 组件或返回其中任一组件的函数。

   `app.layout` 是您的初始布局，它将通过项目中的回调和其他逻辑更新为单页应用程序。

5.`if __name__ == '__main__': app.run(debug=True)`
   如果您使用 `python app.py` 在本地运行项目，`app.run(...)` 将执行并启动开发服务器来处理您的项目，其功能包括热重载、回调图等。

   在生产中，我们推荐`gunicorn`，它是生产级服务器。使用 `gunicorn` 运行项目时，不会启用调试功能，因此永远不会到达此行。

### 2.Dockerfile

由于 Dash 几乎没有系统依赖性，因此 Dash 应用程序的 Dockerfile 很小。关键要求是：

- 它安装`requirements.txt`中列出的依赖项（使用`uv`）
- 为了安全起见，它创建一个非root用户
- 它使用 `gunicorn app:server --workers 4` 运行应用程序如果您的应用程序需要额外的系统依赖项、权限或其他 CLI 标志，您可能需要修改此文件。

### 3.需求.txt

Space 将自动安装`requirements.txt` 文件中列出的依赖项。您至少必须在此文件中包含 `dash` 和 `gunicorn`。您将需要添加应用程序所需的任何其他必需包。

Dash Space 模板提供了一个基本设置，您可以根据需要进行扩展。

## 其他资源和支持

- [Dash documentation](https://dash.plotly.com)
- [Dash GitHub repository](https://github.com/plotly/dash)
- [Dash Community Forums](https://community.plotly.com)
- [Dash Enterprise](https://plotly.com/dash)
- [Dash template Space](https://huggingface.co/spaces/plotly/dash-app-template)

## 故障排除

如果您遇到问题：

1. 使用 `python app.py` 确保您的笔记本在应用程序模式下本地运行
2. 检查`requirements.txt`中是否列出了所有需要的包
3. 验证端口配置匹配（7860 是 Spaces 的默认值）
4. 检查 Space 日志中是否有任何 Python 错误

如需更多帮助，请访问[Plotly Community Forums](https://community.plotly.com)或[open an issue](https://github.com/plotly/dash/issues)。

### 高级主题
https://huggingface.co/docs/hub/spaces-advanced.md