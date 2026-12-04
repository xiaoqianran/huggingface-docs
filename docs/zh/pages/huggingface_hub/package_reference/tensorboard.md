<!-- huggingface-docs: machine-translated zh-CN from English source -->

# TensorBoard 记录器

TensorBoard 是一个用于机器学习实验的可视化工具包。 TensorBoard 允许跟踪和可视化
损失和准确性等指标、可视化模型图、查看直方图、显示图像等等。
TensorBoard 与 Hugging Face Hub 完美集成。 Hub 自动检测 TensorBoard 痕迹（例如
`tfevents`) 当推送到集线器时，集线器启动一个实例来可视化它们。获取有关 TensorBoard 的更多信息
Hub 上的集成，请查看 [this guide](https://huggingface.co/docs/hub/tensorboard)。

为了从这种集成中受益，`huggingface_hub`提供了一个自定义记录器来将日志推送到集线器。它的工作原理是
[SummaryWriter](https://tensorboardx.readthedocs.io/en/latest/tensorboard.html) 的直接替代品，无需额外
需要代码。跟踪仍然保存在本地，并且后台作业定期将它们推送到集线器。

## HFSummaryWriter[[huggingface_hub.HFSummaryWriter]]

#### Huggingface_hub.HFSummaryWriter[[huggingface_hub.HFSummaryWriter]]

```python
huggingface_hub.HFSummaryWriter(*args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_tensorboard_logger.py#L39)

**参数：**

repo_id (`str`) ：日志将推送到的存储库的 id。

logdir (`str`, *可选*) ：将写入日志的目录。如果未指定，则底层 `SummaryWriter` 对象将创建本地目录。commit_every（`int`或`float`，*可选*）：将日志推送到集线器的频率（以分钟为单位）。默认为 5 分钟。

squash_history (`bool`, *可选*) ：是否在每次提交后压缩存储库的历史记录。默认为`False`。压缩提交对于避免存储库变得太大时性能下降很有用。

repo_type (`str`, *可选*) ：日志将推送到的存储库的类型。默认为“模型”。

repo_revision (`str`, *可选*) ：日志将推送到的存储库的修订版本。默认为“主”。

repo_private (`bool`, *可选*) ：是否将存储库设为私有。如果`None`（默认），则存储库将是公开的，除非组织默认为私有。如果存储库已存在，则忽略该值。

path_in_repo (`str`, *可选*) ：存储库中将推送日志的文件夹的路径。默认为“tensorboard/”。

repo_allow_patterns（`list[str]`或`str`，*可选*）：要包含在上传中的模式列表。默认为 `"*.tfevents.*"`。查看[upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload#upload-a-folder)了解更多详情。repo_ignore_patterns（`list[str]`或`str`，*可选*）：要在上传中排除的模式列表。查看[upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload#upload-a-folder)了解更多详情。

令牌（`str`，*可选*）：身份验证令牌。将默认为存储的令牌。请参阅 https://huggingface.co/settings/token 了解更多详细信息

kwargs ：传递给 `SummaryWriter` 的附加关键字参数。

围绕张量板的 `SummaryWriter` 进行包装，将训练日志推送到 Hub。

数据在本地记录，然后异步推送到集线器。将数据推送到集线器是在单独的过程中完成的
线程以避免阻塞训练脚本。特别是，如果由于任何原因上传失败（例如连接失败）
问题），主脚本不会被中断。数据每隔`commit_every`自动推送到Hub
分钟（默认为每 5 分钟一次）。

> [!警告]
> `HFSummaryWriter` 处于实验阶段。其 API 将来可能会发生更改，恕不另行通知。

示例：
```diff
# Taken from https://pytorch.org/docs/stable/tensorboard.html
- from torch.utils.tensorboard import SummaryWriter
+ from huggingface_hub import HFSummaryWriter

import numpy as np

- writer = SummaryWriter()
+ writer = HFSummaryWriter(repo_id="username/my-trained-model")

for n_iter in range(100):
    writer.add_scalar('Loss/train', np.random.random(), n_iter)
    writer.add_scalar('Loss/test', np.random.random(), n_iter)
    writer.add_scalar('Accuracy/train', np.random.random(), n_iter)
    writer.add_scalar('Accuracy/test', np.random.random(), n_iter)
```

```py
>>> from huggingface_hub import HFSummaryWriter

# Logs are automatically pushed every 15 minutes (5 by default) + when exiting the context manager
>>> with HFSummaryWriter(repo_id="test_hf_logger", commit_every=15) as logger:
...     logger.add_scalar("a", 1)
...     logger.add_scalar("b", 2)
```

### Webhooks 服务器
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/webhooks_server.md

# Webhook 服务器Webhook 是 MLOps 相关功能的基础。它们允许您监听特定存储库的新更改或
属于您感兴趣的特定用户/组织的所有存储库。学习
有关 Huggingface Hub 上的 Webhooks 的更多信息，您可以阅读 Webhooks [guide](https://huggingface.co/docs/hub/webhooks)。

> [!提示]
> 查看此 [guide](../guides/webhooks)，了解有关如何设置 Webhooks 服务器的分步教程以及
> 将其部署为空间。

> [!警告]
> 这是一项实验性功能。这意味着我们仍在努力改进 API。重大变化可能是
> 日后推出，恕不另行通知。确保在您的要求中固定`huggingface_hub`的版本。
> 使用实验性功能时会触发警告。您可以通过将 `HF_HUB_DISABLE_EXPERIMENTAL_WARNING=1` 设置为环境变量来禁用它。

## 服务器

服务器是一个[Gradio](https://gradio.app/)应用程序。它有一个 UI 来为您或您的用户显示说明，还有一个 API
监听网络钩子。实现 webhook 端点就像装饰函数一样简单。然后就可以调试了
在将 Webhooks 部署到空间之前，将其重定向到您的计算机（使用 Gradio 隧道）。

### WebhooksServer[[huggingface_hub.WebhooksServer]]#### Huggingface_hub.WebhooksServer[[huggingface_hub.WebhooksServer]]

```python
huggingface_hub.WebhooksServer(*args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_server.py#L37)

**参数：**

ui (`gradio.Blocks`，可选)：用作 Space 登陆页面的 Gradio UI 实例。如果`None`，则会创建一个显示有关已配置 Webhook 的说明的 UI。

webhook_secret（`str`，可选）：用于验证传入 Webhook 请求的密钥。您可以将此值设置为您想要的任何秘密，只要您也在[webhooks settings panel](https://huggingface.co/settings/webhooks)中配置它即可。您还可以将此值设置为 `WEBHOOK_SECRET` 环境变量。如果未提供机密，则打开 Webhook 端点时没有任何安全性。

[WebhooksServer()](/docs/huggingface_hub/v2.6.0/en/package_reference/webhooks_server#huggingface_hub.WebhooksServer) 类可让您创建可以接收 Huggingface Webhook 的 Gradio 应用程序实例。
这些 webhook 可以使用 `add_webhook()` 装饰器注册。 Webhook 端点已添加到
该应用程序作为 FastAPI 路由器的 POST 端点。注册所有 Webhook 后，必须使用 `launch` 方法
调用以启动应用程序。

建议接受 [WebhookPayload](/docs/huggingface_hub/v2.6.0/en/package_reference/webhooks_server#huggingface_hub.WebhookPayload) 作为 webhook 函数的第一个参数。这是一个 Pydantic
包含有关 webhook 事件的所有信息的模型。系统会自动为您解析数据。查看 [webhooks guide](../guides/webhooks_server) 了解如何设置您的分步教程
WebhooksServer 并将其部署在 Space 上。

> [!警告]
> `WebhooksServer` 处于实验阶段。其 API 将来可能会发生变化。

> [!警告]
> 您必须安装`gradio`才能使用`WebhooksServer` (`pip install --upgrade gradio`)。

示例：

```python
import gradio as gr
from huggingface_hub import WebhooksServer, WebhookPayload

with gr.Blocks() as ui:
    ...

app = WebhooksServer(ui=ui, webhook_secret="my_secret_key")

@app.add_webhook("/say_hello")
async def hello(payload: WebhookPayload):
    return {"message": "hello"}

app.launch()
```

### @webhook_endpoint[[huggingface_hub.webhook_endpoint]]

#### Huggingface_hub.webhook_endpoint[[huggingface_hub.webhook_endpoint]]

```python
huggingface_hub.webhook_endpoint(path: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_server.py#L221)

**参数：**

path (`str`, 可选) : 注册webhook函数的URL路径。如果未提供，函数名称将用作路径。无论如何，所有 webhook 都在 `/webhooks` 下注册。

装饰器启动 [WebhooksServer()](/docs/huggingface_hub/v2.6.0/en/package_reference/webhooks_server#huggingface_hub.WebhooksServer) 并将装饰函数注册为 webhook 端点。

这是快速入门的好帮手。如果您需要更多灵活性（自定义登录页面或 webhook 秘密），
您可以直接使用[WebhooksServer()](/docs/huggingface_hub/v2.6.0/en/package_reference/webhooks_server#huggingface_hub.WebhooksServer)。您可以使用以下方法注册多个 Webhook 端点（到同一服务器）
这个装饰器多次。

查看 [webhooks guide](../guides/webhooks_server) 了解如何设置您的分步教程
服务器并将其部署在空间上。

> [!警告]
> `webhook_endpoint` 处于实验阶段。其 API 将来可能会发生变化。> [!警告]
> 您必须安装`gradio`才能使用`webhook_endpoint` (`pip install --upgrade gradio`)。

示例：
默认用法是将函数注册为 Webhook 端点。函数名称将用作路径。
服务器将在退出时自动启动（即在脚本结束时）。

```python
from huggingface_hub import webhook_endpoint, WebhookPayload

@webhook_endpoint
async def trigger_training(payload: WebhookPayload):
    if payload.repo.type == "dataset" and payload.event.action == "update":
        # Trigger a training job if a dataset is updated
        ...

# Server is automatically started at the end of the script.
```

高级用法：将函数注册为 webhook 端点并手动启动服务器。如果您这样做，这很有用
在笔记本上运行它。

```python
from huggingface_hub import webhook_endpoint, WebhookPayload

@webhook_endpoint
async def trigger_training(payload: WebhookPayload):
    if payload.repo.type == "dataset" and payload.event.action == "update":
        # Trigger a training job if a dataset is updated
        ...

# Start the server manually
trigger_training.launch()
```

## 有效负载[[huggingface_hub.WebhookPayload]]

[WebhookPayload](/docs/huggingface_hub/v2.6.0/en/package_reference/webhooks_server#huggingface_hub.WebhookPayload) 是包含 Webhooks 有效负载的主要数据结构。这是
一个 `pydantic` 类，这使得它非常容易与 FastAPI 一起使用。如果将其作为参数传递给 webhook 端点，它
将被自动验证并解析为 Python 对象。

有关 Webhooks Payload 的更多信息，您可以参考 Webhooks Payload [guide](https://huggingface.co/docs/hub/webhooks#webhook-payloads)。

#### Huggingface_hub.WebhookPayload[[huggingface_hub.WebhookPayload]]

```python
huggingface_hub.WebhookPayload(event: WebhookPayloadEvent, repo: WebhookPayloadRepo, discussion: huggingface_hub._webhooks_payload.WebhookPayloadDiscussion | None = None, comment: huggingface_hub._webhooks_payload.WebhookPayloadComment | None = None, webhook: WebhookPayloadWebhook, movedTo: huggingface_hub._webhooks_payload.WebhookPayloadMovedTo | None = None, updatedRefs: list[huggingface_hub._webhooks_payload.WebhookPayloadUpdatedRef] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L129)

### WebhookPayload[[huggingface_hub.WebhookPayload]]

#### Huggingface_hub.WebhookPayload[[huggingface_hub.WebhookPayload]]

```python
huggingface_hub.WebhookPayload(event: WebhookPayloadEvent, repo: WebhookPayloadRepo, discussion: huggingface_hub._webhooks_payload.WebhookPayloadDiscussion | None = None, comment: huggingface_hub._webhooks_payload.WebhookPayloadComment | None = None, webhook: WebhookPayloadWebhook, movedTo: huggingface_hub._webhooks_payload.WebhookPayloadMovedTo | None = None, updatedRefs: list[huggingface_hub._webhooks_payload.WebhookPayloadUpdatedRef] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L129)

### WebhookPayloadComment[[huggingface_hub.WebhookPayloadComment]]

#### Huggingface_hub.WebhookPayloadComment[[huggingface_hub.WebhookPayloadComment]]```python
huggingface_hub.WebhookPayloadComment(id: str, author: ObjectId, hidden: bool, content: str | None = None, url: WebhookPayloadUrl)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L94)

### WebhookPayloadDiscussion[[huggingface_hub.WebhookPayloadDiscussion]]

#### Huggingface_hub.WebhookPayloadDiscussion[[huggingface_hub.WebhookPayloadDiscussion]]

```python
huggingface_hub.WebhookPayloadDiscussion(id: str, num: int, author: ObjectId, url: WebhookPayloadUrl, title: str, isPullRequest: bool, status: typing.Literal['closed', 'draft', 'open', 'merged'], changes: huggingface_hub._webhooks_payload.WebhookPayloadDiscussionChanges | None = None, pinned: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L101)

### WebhookPayloadDiscussionChanges[[huggingface_hub.WebhookPayloadDiscussionChanges]]

#### Huggingface_hub.WebhookPayloadDiscussionChanges[[huggingface_hub.WebhookPayloadDiscussionChanges]]

```python
huggingface_hub.WebhookPayloadDiscussionChanges(base: str, mergeCommitId: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L89)

### WebhookPayloadEvent[[huggingface_hub.WebhookPayloadEvent]]

#### Huggingface_hub.WebhookPayloadEvent[[huggingface_hub.WebhookPayloadEvent]]

```python
huggingface_hub.WebhookPayloadEvent(action: typing.Literal['create', 'delete', 'move', 'update'], scope: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L84)

### WebhookPayloadMovedTo[[huggingface_hub.WebhookPayloadMovedTo]]

#### Huggingface_hub.WebhookPayloadMovedTo[[huggingface_hub.WebhookPayloadMovedTo]]

```python
huggingface_hub.WebhookPayloadMovedTo(name: str, owner: ObjectId)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L75)

### WebhookPayloadRepo[[huggingface_hub.WebhookPayloadRepo]]

#### Huggingface_hub.WebhookPayloadRepo[[huggingface_hub.WebhookPayloadRepo]]

```python
huggingface_hub.WebhookPayloadRepo(id: str, owner: ObjectId, head_sha: str | None = None, name: str, private: bool, subdomain: str | None = None, tags: list[str] | None = None, type: typing.Literal['dataset', 'model', 'space'], url: WebhookPayloadUrl)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L112)

### WebhookPayloadUrl[[huggingface_hub.WebhookPayloadUrl]]

#### Huggingface_hub.WebhookPayloadUrl[[huggingface_hub.WebhookPayloadUrl]]

```python
huggingface_hub.WebhookPayloadUrl(web: str, api: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L70)

### WebhookPayloadWebhook[[huggingface_hub.WebhookPayloadWebhook]]

#### Huggingface_hub.WebhookPayloadWebhook[[huggingface_hub.WebhookPayloadWebhook]]

```python
huggingface_hub.WebhookPayloadWebhook(id: str, version: typing.Literal[3])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_webhooks_payload.py#L80)### 序列化
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/serialization.md