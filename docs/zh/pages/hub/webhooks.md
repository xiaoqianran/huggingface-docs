<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 网络钩子

Webhook 是 MLOps 相关功能的基础。它们允许您监听特定存储库或属于特定用户/组织集的所有存储库（不仅仅是您的存储库，而是任何存储库）的新更改。

您可以使用它们自动转换模型、构建社区机器人或为您的模型、数据集、空间和存储桶（以及更多！）构建 CI/CD。 Webhook 还可以[trigger Jobs](./jobs-webhooks) 自动执行计算任务以响应存储库事件。

Webhooks 的文档如下 - 或者您也可以浏览我们的**指南**，其中展示了 Webhooks 的一些可能的用例：
- [Fine-tune a new model whenever a dataset gets updated (Python)](./webhooks-guide-auto-retrain)
- [Create a discussion bot on the Hub, using an LLM API (NodeJS)](./webhooks-guide-discussion-bot)
- [Create metadata quality reports (Python)](./webhooks-guide-metadata-review)
- [Process new files in a bucket with Jobs (CLI)](./webhooks-guide-bucket-jobs)
- 还有更多即将推出...

## 创建您的 Webhook

您可以创建新的 Webhooks 并编辑 Webhooks 中的现有 Webhook [settings](https://huggingface.co/settings/webhooks)：

![Settings of an individual webhook](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhook-settings.png)

Webhooks 可以监视存储库更新、拉取请求、讨论和新评论。甚至可以创建一个空间来对您的 Webhooks 做出反应！

## Webhook 有效负载

注册 Webhook 后，您将通过对指定目标 URL 的 `HTTP POST` 调用收到新事件通知。有效负载以 JSON 形式编码。您可以在 Webhook 设置页面的活动选项卡中查看发送的有效负载的历史记录，还可以重播过去的 Webhook 以方便调试：

![image.png](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhook-activity.png)

例如，以下是打开 Pull 请求时的完整负载：

```json
{
  "event": {
    "action": "create",
    "scope": "discussion"
  },
  "repo": {
    "type": "model",
    "name": "openai-community/gpt2",
    "id": "621ffdc036468d709f17434d",
    "private": false,
    "url": {
      "web": "https://huggingface.co/openai-community/gpt2",
      "api": "https://huggingface.co/api/models/openai-community/gpt2"
    },
    "owner": {
      "id": "628b753283ef59b5be89e937"
    }
  },
  "discussion": {
    "id": "6399f58518721fdd27fc9ca9",
    "title": "Update co2 emissions",
    "url": {
      "web": "https://huggingface.co/openai-community/gpt2/discussions/19",
      "api": "https://huggingface.co/api/models/openai-community/gpt2/discussions/19"
    },
    "status": "open",
    "author": {
      "id": "61d2f90c3c2083e1c08af22d"
    },
    "num": 19,
    "isPullRequest": true,
    "changes": {
      "base": "refs/heads/main"
    }
  },
  "comment": {
    "id": "6399f58518721fdd27fc9caa",
    "author": {
      "id": "61d2f90c3c2083e1c08af22d"
    },
    "content": "Add co2 emissions information to the model card",
    "hidden": false,
    // Note: when `hidden` is `true`, `content` will be undefined
    "url": {
      "web": "https://huggingface.co/openai-community/gpt2/discussions/19#6399f58518721fdd27fc9caa"
    }
  },
  "webhook": {
    "id": "6390e855e30d9209411de93b",
    "version": 3
  }
}
```

### 活动

顶级属性 `event` 始终被指定并用于确定事件的性质。

它有两个子属性：`event.action`和`event.scope`。

`event.scope` 将是以下值之一：

- `"repo"` - 回购协议上的全球事件。关联的 `action` 的可能值：`"create"`、`"delete"`、`"update"`、`"move"`。
- `"repo.content"` - 存储库内容的事件，例如新提交或标签。由于新创建的引用/提交，它也会触发新的拉取请求。对于存储桶，它会在添加或删除文件时触发，而不是在 Git 引用上触发。关联的 `action` 始终为 `"update"`。
- `"repo.config"` - 配置上的事件：更新空间秘密、更新设置、更新 DOI、禁用与否等。关联的 `action` 始终为 `"update"`。
- `"discussion"` - 创建讨论或拉取请求，更新标题或状态，然后合并。关联的 `action` 的可能值：`"create"`、`"delete"`、`"update"`。- `"discussion.comment"` - 创建、更新和隐藏评论。关联的 `action` 的可能值：`"create"`、`"update"`。

将来可以添加更多范围。为了处理未知事件，您的 Webhook 处理程序可以将缩小范围内的任何操作视为更广泛范围内的 `"update"` 操作。

例如，如果将来添加 `"repo.config.dois"` 范围，则您的 Webhook 处理程序可以将具有该范围的任何事件视为 `"repo.config"` 范围上的 `"update"` 操作。

### 回购协议

在当前版本的 webhooks 中，始终指定顶级属性 `repo`，因为事件始终可以与存储库关联。例如，考虑以下值：

```json
"repo": {
	"type": "model",
	"name": "some-user/some-repo",
	"id": "6366c000a2abcdf2fd69a080",
	"private": false,
	"url": {
		"web": "https://huggingface.co/some-user/some-repo",
		"api": "https://huggingface.co/api/models/some-user/some-repo"
	},
	"headSha": "c379e821c9c95d613899e8c4343e4bfee2b0c600",
	"owner": {
		"id": "61d2000c3c2083e1c08af22d"
	}
}
```

`repo.headSha` 是存储库的 `main` 分支上最新提交的 sha。它仅在 `event.scope` 以 `"repo"` 开头时发送，不会在讨论和评论等社区活动中发送，也不会在没有 Git 历史记录的存储桶中发送。

### 代码更改

在代码更改时，顶级属性 `updatedRefs` 在存储库事件上指定。它是一组已更新的参考文献。这是一个示例值：

```json
"updatedRefs": [
  {
    "ref": "refs/heads/main",
    "oldSha": "ce9a4674fa833a68d5a73ec355f0ea95eedd60b7",
    "newSha": "575db8b7a51b6f85eb06eee540738584589f131c"
  },
  {
    "ref": "refs/tags/test",
    "oldSha": null,
    "newSha": "575db8b7a51b6f85eb06eee540738584589f131c"
  }
]
```

新创建的引用会将 `oldSha` 设置为 `null`。删除的引用会将 `newSha` 设置为 `null`。您可以对特定拉取请求、新标签或新分支的新提交做出反应。

### 桶

[Buckets](./storage-buckets) 不是 Git 存储库：它们没有提交、分支或标签。生命周期事件（`create`、`delete`、`move`和可见性等配置更新）使用与其他存储库类型相同的`"repo"` / `"repo.config"`范围。

文件更改使用`"repo.content"`，但有效负载具有`updatedFiles`属性而不是`updatedRefs`。覆盖现有文件会报告为 `"add"`。以下是添加一个文件并删除另一个文件后的负载示例：

```json
{
  "event": {
    "action": "update",
    "scope": "repo.content"
  },
  "repo": {
    "type": "bucket",
    "name": "some-user/some-bucket",
    "id": "6366c000a2abcdf2fd69a080",
    "private": false,
    "url": {
      "web": "https://huggingface.co/buckets/some-user/some-bucket",
      "api": "https://huggingface.co/api/buckets/some-user/some-bucket"
    },
    "owner": {
      "id": "61d2000c3c2083e1c08af22d"
    }
  },
  "updatedFiles": [
    {
      "path": "data/train.txt",
      "action": "add",
      "xetHash": "55faef2f2f80cd1a087c35b729f228960739441d38073cd5aa4320751e137166",
      "size": 20
    },
    {
      "path": "data/old.txt",
      "action": "delete"
    },
    ...
  ],
  "updatedFilesTruncated": true,
  "webhook": {
    "id": "6390e855e30d9209411de93b",
    "version": 3
  }
}
```

当仅文件的 [metadata](./storage-buckets#file-metadata) 更改而没有新内容时，该条目具有 `"action": "metadata"` 并仅携带更改的字段：`mtime` (ISO 8601)、`mode`、`contentType`。 `"add"`总是意味着新内容。

```json
{ "path": "bin/run.sh", "action": "metadata", "mode": 33261 }
```

超过 10,000 个条目时，列表会被缩短，并且 `updatedFilesTruncated` 设置为 `true`。在这种情况下，请列出存储桶以获取完整情况。

存储桶没有讨论或拉取请求，因此您永远不会收到它们的 `"discussion"` 和 `"discussion.comment"` 事件。

如果您希望客户端直接跟踪存储桶的文件更改，而不是通过回调到您自己的服务器，则存储桶还会公开 [live follow stream](./storage-buckets#live-follow)。

### 配置更改当顶级属性`event.scope`为`"repo.config"`时，指定`updatedConfig`属性。它是一个包含更新配置的对象。这是一个示例值：

```json
"updatedConfig": {
  "private": false
}
```

当 webhook 不支持更新的配置键时，该对象将为空：

```json
"updatedConfig": {}
```

目前仅支持`private`。如果您希望从此处提供的更多配置密钥中受益，请通过 website@huggingface.co 告知我们。

### 讨论和拉取请求

顶级属性 `discussion` 在社区活动（讨论和 Pull 请求）上指定。 `discussion.isPullRequest` 属性是一个布尔值，指示讨论是否也是 Pull 请求（在 Hub 上，PR 是一种特殊类型的讨论）。这是一个示例值：

```json
"discussion": {
	"id": "639885d811ae2bad2b7ba461",
	"title": "Hello!",
	"url": {
		"web": "https://huggingface.co/some-user/some-repo/discussions/3",
		"api": "https://huggingface.co/api/models/some-user/some-repo/discussions/3"
	},
	"status": "open",
	"author": {
		"id": "61d2000c3c2083e1c08af22d"
	},
	"isPullRequest": true,
	"changes": {
		"base": "refs/heads/main"
	}
	"num": 3
}
```

### 评论

顶级属性 `comment` 在创建评论（包括创建讨论）或更新时指定。这是一个示例值：

```json
"comment": {
	"id": "6398872887bfcfb93a306f18",
	"author": {
		"id": "61d2000c3c2083e1c08af22d"
	},
	"content": "This adds an env key",
	"hidden": false,
	"url": {
		"web": "https://huggingface.co/some-user/some-repo/discussions/4#6398872887bfcfb93a306f18"
	}
}
```

## Webhook 秘密

设置 Webhook 机密有助于确保发送到 Webhook 处理程序 URL 的有效负载实际上来自 Hugging Face。

如果您为 Webhook 设置秘密，它将在每个请求上作为 `X-Webhook-Secret` HTTP 标头发送。仅支持 ASCII 字符。> [!提示]
> 也可以直接在处理程序 URL 中添加机密。例如，将其设置为查询参数：https://example.com/webhook?secret=XXX。
>
> 如果访问请求的 HTTP 标头对于 Webhook 处理程序来说很复杂，这会很有帮助。

## 交付和重试

Webhook 有效负载会在集线器上发生事件后不久异步传递。顺序无法保证：如果多个事件同时发生，它们可能会乱序到达。

您的处理人员应使用 `2xx` 状态代码确认交货。任何其他状态代码都被视为失败的传递，就像连接错误一样：通过退避重试。如果您的处理速度很慢，请立即回复`2xx`并异步完成工作，这样就不会认为交付失败。

每个交付都有一个唯一的 `Webhook-Id` HTTP 标头。失败传递的重试会重用相同的 ID，因此您可以将其视为幂等键并处理每个事件一次。

当向 Webhook 的传送持续失败时，Webhook 将自动暂停，并通过电子邮件通知其所有者。您可以对其进行故障排除并从 Webhooks [settings](https://huggingface.co/settings/webhooks) 重新启用它。

## 速率限制每个 Webhook 每 24 小时最多可触发 1,000 次。您可以在 Webhook 设置页面的“活动”选项卡中查看您的使用情况。

如果您需要增加 Webhook 的触发器数量，请升级到 PRO、Team 或 Enterprise，并通过 website@huggingface.co 联系我们。

## 开发您的 Webhook

如果您没有 HTTPS 端点/URL，您可以尝试使用公共工具进行 Webhook 测试。这些工具充当发送给它们的包罗万象（捕获所有请求）并给出 200 OK 状态代码。 [Beeceptor](https://beeceptor.com/) 是一种可用于创建临时 HTTP 端点并检查传入负载的工具。另一个这样的工具是[Webhook.site](https://webhook.site/)。

此外，您可以在开发过程中将真实的 Webhook 有效负载路由到计算机上本地运行的代码。这是测试和调试以实现更快集成的好方法。您可以通过将本地主机端口公开到互联网来完成此操作。为了能够走这条路，您可以使用[ngrok](https://ngrok.com/)或[localtunnel](https://theboroer.github.io/localtunnel-www/)。

## 调试 Webhook

您可以轻松找到最近为您的 webhook 生成的事件。打开 Webhook 的活动选项卡。在那里您将看到最近事件的列表。

![image.png](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhook-payload.png)您可以在此处查看 HTTP 状态代码和生成的事件的负载。此外，您可以通过单击 `Replay` 按钮重播这些事件！ 

注意：更改 Webhook 的目标 URL 或机密时，重播事件会将有效负载发送到更新的 URL。

注意：重播事件使用与原始交付相同的 `Webhook-Id` 发送。

## 常见问题解答

##### 我可以在我的组织和我的用户帐户上定义 webhook 吗？

不，目前不支持此功能。

##### 我如何订阅 HF 上的所有事件（或跨整个存储库类型，如所有型号）？

目前尚未向最终用户公开，但如果您发送电子邮件至 website@huggingface.co，我们可以为您切换此功能。

### 操作方法：使用自动训练进行自动微调
https://huggingface.co/docs/hub/webhooks-guide-auto-retrain.md

# Webhook 指南：设置自动系统以在数据集更改时重新训练模型

本指南将帮助您完成 Hugging Face 平台上自动训练管道的设置
使用 HF 数据集、Webhooks、Spaces 和 AutoTrain。

我们将构建一个 Webhook，用于监听图像分类数据集的变化并触发微调
使用 [AutoTrain](https://huggingface.co/autotrain) 的 [microsoft/resnet-50](https://huggingface.co/microsoft/resnet-50)。## 先决条件：将数据集上传到 Hub

我们将使用[simple image classification dataset](https://huggingface.co/datasets/huggingface-projects/auto-retrain-input-dataset)
的例子。了解有关将数据上传到中心[here](https://huggingface.co/docs/datasets/upload_dataset)的更多信息。

![dataset](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/002-auto-retrain/dataset.png)

## 创建一个 Webhook 来响应数据集的更改

首先，让我们从您的 [settings]( https://huggingface.co/settings/webhooks) 创建一个 Webhook。

- 选择您的数据集作为目标存储库。在此示例中，我们将定位[huggingface-projects/auto-retrain-input-dataset](https://huggingface.co/datasets/huggingface-projects/auto-retrain-input-dataset)。
- 您现在可以输入一个虚拟的 Webhook URL。定义 Webhook 将让您查看将发送给它的事件。您还可以重播它们，这对于调试很有用！
- 输入密码以使其更安全。
- 订阅“Repo update”事件，因为我们希望对数据更改做出反应

您的 Webhook 将如下所示：

![webhook-creation](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/002-auto-retrain/webhook-creation.png)

## 创建一个空间来响应您的 Webhook

我们现在需要一种方法来响应您的 Webhook 事件。一个简单的方法是使用[Space](https://huggingface.co/docs/hub/spaces-overview)！

您可以找到一个示例空间[here](https://huggingface.co/spaces/huggingface-projects/auto-retrain/tree/main)。

该空间使用 Docker、Python、[FastAPI](https://fastapi.tiangolo.com/) 和 [uvicorn](https://uvicorn.dev) 来运行简单的 HTTP 服务器。了解有关 Docker Spaces [here](https://huggingface.co/docs/hub/spaces-sdks-docker) 的更多信息。

入口点是[src/main.py](https://huggingface.co/spaces/huggingface-projects/auto-retrain/blob/main/src/main.py)。让我们浏览一下这个文件并详细说明它的作用：

1. 它会生成一个 FastAPI 应用程序，该应用程序将侦听 `/webhook` 上的 HTTP `POST` 请求：

```python
from fastapi import FastAPI

# [...]
@app.post("/webhook")
async def post_webhook(
	# ...
):

# ...
```2. 2. 此路由检查 `X-Webhook-Secret` 标头是否存在，并且其值是否与您在 Webhook 设置中设置的值相同。 `WEBHOOK_SECRET` 密钥必须在空间设置中设置，并且与 Webhook 中设置的密钥相同。

```python
# [...]

WEBHOOK_SECRET=REDACTED

# [...]

@app.post("/webhook")
async def post_webhook(
	# [...]
	x_webhook_secret:  Optional[str] = Header(default=None),
	# ^ checks for the X-Webhook-Secret HTTP header
):
	if x_webhook_secret is None:
		raise HTTPException(401)
	if x_webhook_secret != WEBHOOK_SECRET:
		raise HTTPException(403)
	# [...]
```

3. 事件的有效负载被编码为 JSON。在这里，我们将使用 pydantic 模型来解析事件负载。我们还指定仅在以下情况下运行 Webhook：
- 事件涉及输入数据集
- 该事件是存储库内容的更新，即有一个新的提交

```python
# defined in src/models.py
class WebhookPayloadEvent(BaseModel):
	action: Literal["create", "update", "delete", "move"]
	scope: str

class WebhookPayloadRepo(BaseModel):
	type: Literal["dataset", "model", "space"]
	name: str
	id: str
	private: bool
	headSha: str

class WebhookPayload(BaseModel):
	event: WebhookPayloadEvent
	repo: WebhookPayloadRepo

# [...]

@app.post("/webhook")
async def post_webhook(
	# [...]
	payload: WebhookPayload,
	# ^ Pydantic model defining the payload format
):
	# [...]
	if not (
		payload.event.action == "update"
		and payload.event.scope.startswith("repo.content")
		and payload.repo.name == config.input_dataset
		and payload.repo.type == "dataset"
	):
		# no-op if the payload does not match our expectations
		return {"processed": False}
	#[...]
```

4. 如果有效负载有效，下一步是在 AutoTrain 上创建一个项目，安排对输入数据集的输入模型（在我们的示例中为`microsoft/resnet-50`）进行微调，并在完成后创建关于数据集的讨论！

```python
def schedule_retrain(payload: WebhookPayload):
	# Create the autotrain project
	try:
		project = AutoTrain.create_project(payload)
		AutoTrain.add_data(project_id=project["id"])
		AutoTrain.start_processing(project_id=project["id"])
	except requests.HTTPError as err:
		print("ERROR while requesting AutoTrain API:")
		print(f"  code: {err.response.status_code}")
		print(f"  {err.response.json()}")
		raise
	# Notify in the community tab
	notify_success(project["id"])
```

访问评论内的链接查看训练成本估算，并开始微调模型！

![community tab notification](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/002-auto-retrain/notification.png)

在此示例中，我们使用 Hugging Face AutoTrain 快速微调我们的模型，但您当然可以插入您的训练基础设施！请随意将空间复制到您的个人命名空间并使用它。您需要提供两个秘密：
- `WEBHOOK_SECRET`：来自 Webhook 的秘密。
- `HF_ACCESS_TOKEN`：具有`write`权限的用户访问令牌。您可以创建一个 [from your settings](https://huggingface.co/settings/tokens)。

您还需要调整 [⟦T107⟧ file](https://huggingface.co/spaces/huggingface-projects/auto-retrain/blob/main/config.json) 以使用您选择的数据集和模型：

```json
{
	"target_namespace": "the namespace where the trained model should end up",
	"input_dataset": "the dataset on which the model will be trained",
	"input_model": "the base model to re-train",
	"autotrain_project_prefix": "A prefix for the AutoTrain project"
}
```

## 配置您的 Webhook 以将事件发送到您的空间

最后但并非最不重要的一点是，您需要配置 Webhook 以将 POST 请求发送到您的空间。

首先，我们从上下文菜单中获取 Space 的“直接 URL”。单击“嵌入此空间”并复制“直接 URL”。

![embed this Space](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/002-auto-retrain/duplicate-space.png)

![direct URL](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/002-auto-retrain/direct-url.png)

更新您的 Webhook 以将请求发送到该 URL：

![webhook settings](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/002-auto-retrain/update-webhook.png)

就是这样！现在，对输入数据集的每次提交都将触发使用 AutoTrain 对 ResNet-50 进行微调 🎉

### 操作方法：使用推理提供程序构建讨论机器人
https://huggingface.co/docs/hub/webhooks-guide-discussion-bot.md

# Webhook 指南：使用 LLM 回复构建讨论机器人

以下是有关如何使用 Hugging Face Webhooks 构建机器人的简短指南，该机器人可以通过您选择的法学硕士通过 [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/en/index) 生成的回复来回复 Hub 上的讨论评论。## 在您的用户个人资料中创建您的 Webhook

首先，让我们从 [settings]( https://huggingface.co/settings/webhooks) 创建一个 Webhook。

- 输入您的 Webhook 将侦听的一些目标存储库。
- 您现在可以放置一个虚拟的 Webhook URL，但是定义您的 Webhook 将让您查看将发送到它的事件（并且您可以重放它们，这对于调试非常有用）。
- 输入一个秘密，这样会更安全。
- 订阅社区（公关和讨论）活动，因为我们正在构建讨论机器人。

您的 Webhook 将如下所示：

![webhook-creation](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/001-discussion-bot/webhook-creation.png)

## 创建一个新的`Bot`用户配置文件

在本指南中，我们创建一个单独的用户帐户来托管空间并发表评论：

![discussion-bot-profile](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/001-discussion-bot/discussion-bot-profile.png)

> [!提示]
> 创建将与 Hub 上的其他用户交互的机器人时，我们要求您将该帐户明确标记为“机器人”（请参阅个人资料屏幕截图）。

## 创建一个将对您的 Webhook 做出反应的空间

第三步实际上是监听Webhook事件。

一个简单的方法是使用 Space。我们使用我们创建的用户帐户，但如果您愿意，也可以从主用户帐户执行此操作。

空间的代码是[here](https://huggingface.co/spaces/discussion-bot/webhook/tree/main)。我们使用 NodeJS 和 TypeScript 来实现它，但任何语言或框架都可以同样良好地工作。了解有关 Docker Spaces [here](https://huggingface.co/docs/hub/spaces-sdks-docker) 的更多信息。

**主要的`server.ts`文件是[here](https://huggingface.co/spaces/discussion-bot/webhook/blob/main/server.ts)**

让我们看看这个文件中发生了什么：

```ts
app.post("/", async (req, res) => {
	if (req.header("X-Webhook-Secret") !== process.env.WEBHOOK_SECRET) {
		console.error("incorrect secret");
		return res.status(400).json({ error: "incorrect secret" });
	}
	...
```

在这里，我们监听对`/`发出的POST请求，然后检查`X-Webhook-Secret`标头是否等于我们之前定义的秘密（您还需要在空间设置中设置`WEBHOOK_SECRET`秘密才能验证它）。

```ts
	const event = req.body.event;
	if (
		event.action === "create" &&
		event.scope === "discussion.comment" &&
		req.body.comment.content.includes(BOT_USERNAME)
	) {
		...
```

事件的有效负载被编码为 JSON。在这里，我们指定仅在以下情况下运行 Webhook：
- 事件涉及讨论评论
- 该事件是一个创作，即已发布新评论
- 评论内容包含`@discussion-bot`，即我们的机器人刚刚在评论中提到。

在这种情况下，我们将继续下一步：

```ts
	const CHAT_API_URL =
		"https://router.huggingface.co/v1/chat/completions";
	const SYSTEM_PROMPT = `You are a helpful bot that replies to discussions about machine learning. Keep your responses concise and friendly.`;

	const response = await fetch(CHAT_API_URL, {
		method: "POST",
		headers: {
			"Authorization": `Bearer ${process.env.HF_TOKEN}`,
			"Content-Type": "application/json",
		},
		body: JSON.stringify({
			model: "moonshotai/Kimi-K2.6",
			messages: [
				{ role: "system", content: SYSTEM_PROMPT },
				{ role: "user", content: req.body.comment.content },
			],
			max_tokens: 500,
		}),
	});
	if (response.ok) {
		const output = await response.json();
		const continuationText = output.choices[0].message.content;
		...
```

这是最酷的部分：使用[Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers/tasks/chat-completion)，我们调用一个带有系统提示和用户评论的开放权重模型（`moonshotai/Kimi-K2.6`）。该模型生成一个回复，我们从 `choices[0].message.content` 中提取该回复。

您可以从 [list of available models](https://huggingface.co/inference/models) 中选择任何型号 — 只需交换 `model` 字段即可。

最后，我们将在同一讨论线程中将其作为回复发布：

```ts
	const commentUrl = req.body.discussion.url.api + "/comment";

	const commentApiResponse = await fetch(commentUrl, {
		method: "POST",
		headers: {
			Authorization: `Bearer ${process.env.HF_TOKEN}`,
			"Content-Type": "application/json",
		},
		body: JSON.stringify({ comment: continuationText }),
	});

	const apiOutput = await commentApiResponse.json();
```

## 配置您的 Webhook 以将事件发送到您的空间最后但并非最不重要的一点是，您需要配置 Webhook 以将 POST 请求发送到您的空间。

首先，我们从上下文菜单中获取 Space 的“直接 URL”。单击“嵌入此空间”并复制“直接 URL”。

![embed this Space](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/001-discussion-bot/embed-space.png)
![direct URL](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/001-discussion-bot/direct-url.png)

更新您的 webhook 以将请求发送到该 URL：

![webhook settings](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/001-discussion-bot/webhook-creation.png)

## 结果

![discussion-result](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/001-discussion-bot/discussion-result.png)

### 操作方法：创建自动元数据质量报告
https://huggingface.co/docs/hub/webhooks-guide-metadata-review.md

# Webhook 指南：为模型和数据集设置自动元数据质量审查 

本指南将引导您创建一个系统，该系统可以对 Hub 上用户或组织的模型或数据集的更改做出反应，并为更改的存储库创建“元数据审查”。 

## 我们正在构建什么以及为什么？

在深入探讨此特定工作流程中涉及的技术细节之前，我们将快速概述我们正在创建的内容以及原因。 

[Model cards](https://huggingface.co/docs/hub/model-cards) 和 [dataset cards](https://huggingface.co/docs/hub/datasets-cards) 是记录机器学习模型和数据集的重要工具。 Hugging Face Hub 使用包含 [YAML](https://en.wikipedia.org/wiki/YAML) 标头块的 `README.md` 文件来生成模型和数据集卡。此`YAML`部分定义与模型或数据集相关的元数据。例如： 

```yaml
---
language: 
  - "List of ISO 639-1 code for your language"
  - lang1
  - lang2
tags:
- tag1
- tag2
license: "any valid license identifier"
datasets:
- dataset1
---
```此元数据包含有关潜在用户的模型或数据集的基本信息。例如，许可证定义了可以使用模型或数据集的条款。 Hub 用户还可以使用`YAML`元数据中定义的字段作为过滤器来识别符合特定条件的模型或数据集。 

由于此块中定义的元数据对于我们的模型和数据集的潜在用户至关重要，因此完成此部分非常重要。在团队或组织设置中，将模型和数据集推送到 Hub 的用户可能对此 YAML 元数据块的重要性有不同的熟悉程度。虽然团队中的某人可以承担审查此元数据的责任，但我们可以采取一些自动化措施来帮助我们解决此问题。结果将是当中心上的存储库发生更改时自动发布或更新的元数据审查报告。对于我们的元数据质量，该系统的工作原理与[CI/CD](https://en.wikipedia.org/wiki/CI/CD)类似。

![Metadata review](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/003-metadata-review/metadata-report-screenshot.png)

您还可以找到示例评论[here](https://huggingface.co/datasets/davanstrien/test_webhook/discussions/1#63d932fe19aa7b8ed2718b3f)。 

## 使用 Hub 客户端库创建模型审核卡`huggingface_hub` 是一个 Python 库，可让您与 Hub 交互。我们可以使用该库通过 `DatasetCard.load` 或 `ModelCard.load` 方法从 Hub 访问 [download model and dataset cards](https://huggingface.co/docs/huggingface_hub/how-to-model-cards)。特别是，我们将使用这些方法加载 Python 字典，其中包含模型或数据集卡的 `YAML` 中定义的元数据。我们将创建一个小的 Python 函数来包装这些方法并进行一些异常处理。 

```python
from huggingface_hub import DatasetCard, ModelCard
from huggingface_hub.utils import EntryNotFoundError 

def load_repo_card_metadata(repo_type, repo_name):
    if repo_type == "dataset":
        try:
            return DatasetCard.load(repo_name).data.to_dict()
        except EntryNotFoundError:
            return {}
    if repo_type == "model":
        try:
            return ModelCard.load(repo_name).data.to_dict()
        except EntryNotFoundError:
            return {}
```

此函数将返回一个包含与存储库关联的元数据的 Python 字典（如果没有元数据，则返回一个空字典）。

```python
{'license': 'afl-3.0'}
```

## 创建我们的元数据审查报告

一旦我们有了包含与存储库关联的元数据的 Python 字典，我们将为元数据审查创建一个“报告卡”。在这个特定的实例中，我们将通过定义一些我们想要值的元数据字段来检查我们的元数据。例如，我们可能希望确保 `license` 字段始终已完成。为了对元数据进行评级，我们将计算所需字段中存在哪些元数据字段，并根据我们希望查看值的所需元数据字段的覆盖率返回百分比分数。由于我们有一个包含元数据的 Python 字典，因此我们可以循环遍历该字典来检查是否存在我们想要的键。如果所需的元数据字段（字典中的键）丢失，我们将将该值指定为 `None`。

```python
def create_metadata_key_dict(card_data, repo_type: str):
    shared_keys = ["tags", "license"]
    if repo_type == "model":
        model_keys = ["library_name", "datasets", "metrics", "co2", "pipeline_tag"]
        shared_keys.extend(model_keys)
        keys = shared_keys
        return {key: card_data.get(key) for key in keys}
    if repo_type == "dataset":
        # [...]
```

该函数将返回一个字典，其中包含表示模型或数据集所需的元数据字段的键。字典值将包含为该字段输入的元数据，或者如果 `YAML` 中缺少该元数据字段，则包含 `None`。 

```python
{'tags': None,
 'license': 'afl-3.0',
 'library_name': None,
 'datasets': None,
 'metrics': None,
 'co2': None,
 'pipeline_tag': None}
```

一旦我们有了这个字典，我们就可以创建我们的元数据报告。为了简洁起见，我们不会在此处包含完整的代码，但此 Webhook 的 Hugging Face Spaces [repository](https://huggingface.co/spaces/librarian-bot/webhook_metadata_reviewer/blob/main/main.py) 包含完整的代码。

我们创建一个函数，该函数创建一个 Markdown 表，该表生成元数据覆盖字典中数据的更漂亮版本。 

```python
def create_metadata_breakdown_table(desired_metadata_dictionary):
    # [...]
    return tabulate(
        table_data, tablefmt="github", headers=("Metadata Field", "Provided Value")
    )
```

我们还有一个生成分数的 Python 函数（表示存在的所需元数据字段的百分比）

```python
def calculate_grade(desired_metadata_dictionary):
    # [...]
    return round(score, 2)
```以及一个为我们的元数据审查创建 Markdown 报告的 Python 函数。该报告包含分数和元数据表，以及报告内容的一些说明。

```python
def create_markdown_report(
    desired_metadata_dictionary, repo_name, repo_type, score, update: bool = False
):
    # [...]
    return report
```

## 如何自动发布评论？

我们现在有了 Markdown 格式的元数据审查报告。我们将使用 `huggingface_hub` 库来发布此评论。我们定义一个函数，用于取回从 Hub 接收到的 Webhook 数据、解析数据并创建元数据报告。根据之前是否已创建报告，该函数会创建新报告或将新问题发布到现有元数据审核线程。

```python
def create_or_update_report(data):
    if parsed_post := parse_webhook_post(data):
        repo_type, repo_name = parsed_post
    else:
        return Response("Unable to parse webhook data", status_code=400)
    # [...]
    return True
```

> [!提示]
> `:=` 是 Python 3.8 版本中添加的赋值表达式运算符的 Python 语法（俗称海象运算符）。人们对这种语法有不同的看法，如果你不使用它，它不会改变 Python 计算代码的方式。您可以在[Real Python article](https://realpython.com/python-walrus-operator)中阅读有关此运算符的更多信息。

## 创建 Webhook 来响应 Hub 上的更改我们现在已经获得了为模型或数据集创建元数据审核报告的核心功能。下一步是使用 Webhooks 自动响应更改。 

## 在您的用户配置文件中创建一个 Webhook

首先，访问 https://huggingface.co/settings/webhooks 创建 Webhook。

- 输入您的 Webhook 将侦听的一些目标存储库（您可能希望将其限制为您自己的存储库或您所属组织的存储库）。
- 输入一个秘密以使您的 Webhook 更安全（如果您不知道为此选择什么，您可能需要使用 [password generator](https://1password.com/password-generator/) 为您的秘密生成足够长的随机字符串）。
- 我们现在可以为 `Webhook URL` 参数传递一个虚拟 URL。 

您的 Webhook 将如下所示：

![webhook settings](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/003-metadata-review/webhook-settings.png)

## 创建新的 Bot 用户配置文件

本指南创建一个单独的用户帐户来发布元数据评论。 

![Bot user account](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/003-metadata-review/librarian-bot-profile.png)

> [!提示]
> 创建将与 Hub 上的其他用户交互的机器人时，我们要求您将该帐户明确标记为“机器人”（请参阅个人资料屏幕截图）。

## 创建 Webhook 监听器我们现在需要某种方式来监听 Webhook 事件。您可以使用许多可能的工具来侦听 Webhook 事件。许多现有服务，例如 [Zapier](https://zapier.com/) 和 [IFTTT](https://ifttt.com)，可以使用 Webhooks 来触发操作（例如，它们可以在每次更新模型时发布推文）。在本例中，我们将使用 [FastAPI](https://fastapi.tiangolo.com/) 实现 Webhook 监听器。 

[FastAPI](https://fastapi.tiangolo.com/)是一个Python Web框架。我们将使用 FastAPI 创建 Webhook 侦听器。特别是，我们需要实现一个在 `/webhook` 上接受 `POST` 请求的路由。为了进行身份验证，我们将比较 `X-Webhook-Secret` 标头与可以传递给我们的 [Docker container at runtime](./spaces-sdks-docker#runtime) 的 `WEBHOOK_SECRET` 秘密。

```python
from fastapi import FastAPI, Request, Response
import os

KEY = os.environ.get("WEBHOOK_SECRET")

app = FastAPI()

@app.post("/webhook")
async def webhook(request: Request):
    if request.method == "POST":
        if request.headers.get("X-Webhook-Secret") != KEY:
            return Response("Invalid secret", status_code=401)
        data = await request.json()
        result = create_or_update_report(data)
        return "Webhook received!" if result else result
```

上述函数将接收 Webhook 事件并为更改的存储库创建或更新元数据审核报告。

## 使用 Spaces 部署我们的 Webhook 应用程序 

我们的 [main.py](https://huggingface.co/spaces/librarian-bot/webhook_metadata_reviewer/blob/main/main.py) 文件包含 Webhook 应用程序所需的所有代码。为了部署它，我们将使用[Space](./spaces-overview)。对于我们的 Space，我们将使用 Docker 来运行我们的应用程序。 [Dockerfile](https://huggingface.co/spaces/librarian-bot/webhook_metadata_reviewer/blob/main/Dockerfile) 复制我们的应用程序文件，安装所需的依赖项，然后运行应用程序。为了填充 `KEY` 变量，我们还将使用我们之前生成的秘密为我们的空间设置一个 `WEBHOOK_SECRET` 秘密。您可以阅读有关 Docker Spaces [here](./spaces-sdks-docker) 的更多信息。

最后，我们需要将 Webhook 设置中的 URL 更新为我们空间的 URL。我们可以从上下文菜单中获取空间的“直接 URL”。单击“嵌入此空间”并复制“直接 URL”。

![direct url](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/webhooks-guides/003-metadata-review/direct-url.png)

获得此 URL 后，我们可以将其传递给 Webhook 设置中的 `Webhook URL` 参数。当受监控的存储库发生变化时，我们的机器人现在应该开始发布评论！ 

## 结论和后续步骤

我们现在有一个自动元数据审查机器人！以下是一些关于如何在本指南的基础上进行构建的想法：

- 我们的机器人所做的元数据审查相对粗糙；您可以添加更复杂的规则来查看元数据。
- 您可以使用完整的`README.md`文件进行审核。
- 您可能想要定义对您的组织特别重要的“规则”，并使用 Webhook 来检查这些规则是否得到遵守。如果您使用 Webhooks 构建元数据质量应用程序，请标记我@davanstrien；我很想知道！

### 操作方法：使用作业处理存储桶中的新文件
https://huggingface.co/docs/hub/webhooks-guide-bucket-jobs.md