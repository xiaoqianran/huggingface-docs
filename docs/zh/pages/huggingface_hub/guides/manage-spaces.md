<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 管理你的空间

在本指南中，我们将了解如何管理您的 Space 运行时
([secrets](https://huggingface.co/docs/hub/spaces-overview#managing-secrets),
[hardware](https://huggingface.co/docs/hub/spaces-gpus) 和卷）使用 `huggingface_hub`。

## 搜索空间

您可以使用 [search_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.search_spaces) 使用语义搜索来搜索 Hub 上的空间。这对多词查询使用基于嵌入的搜索，对单词查询使用全文搜索。

```py
>>> from huggingface_hub import search_spaces
>>> results = list(search_spaces("generate image"))
>>> results[0]
SpaceSearchResult(id='mrfakename/Z-Image-Turbo', title='Z Image Turbo', sdk='gradio', likes=2867, ...)
```

您可以按 SDK 或标签过滤结果：

```py
>>> results = search_spaces("chatbot", sdk="gradio", filter="mcp-server")
```

或者通过 CLI：

```bash
>>> hf spaces search "generate image"
>>> hf spaces search "chatbot" --sdk gradio --limit 5
```

## 一个简单的例子：配置秘密和硬件。

以下是在 Hub 上创建和设置空间的端到端示例。

### 在 Hub 上创建空间

```py
>>> from huggingface_hub import HfApi
>>> repo_id = "Wauplin/my-cool-training-space"
>>> api = HfApi()

# For example with a Gradio SDK
>>> api.create_repo(repo_id=repo_id, repo_type="space", space_sdk="gradio")
```

> [!提示]
> 静态空间对所有人免费。 Gradio 和 Docker Spaces 在计算上运行：在免费的 `cpu-basic` 硬件上，它们需要订阅（用户为 PRO，组织为团队或企业），而付费硬件仅需要计费（付款方式和预付积分）。如果没有订阅，在 `cpu-basic` 上创建、复制或移动 Gradio 或 Docker Space 将失败并出现支付错误 (HTTP 402)。更多详情请参阅[pricing](https://huggingface.co/pricing)。

### 从模板创建空间您可以从 Hub 上提供的官方模板之一（例如 JupyterLab、Gradio 聊天机器人、Streamlit 应用程序等）播种新空间，而不是从空空间开始。使用 [list_space_templates()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_space_templates) 列出可用模板，然后将模板的 `repo_id` （或其简称 `name`）作为 `space_template` 传递给 [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo)。 SDK是从模板推断出来的。您还可以显式传递 `space_sdk`，但它必须与模板的 SDK 匹配。

```py
>>> from huggingface_hub import HfApi
>>> api = HfApi()

# List available templates
>>> for template in api.list_space_templates():
...     print(f"{template.name} ({template.repo_id})")
Streamlit (streamlit/streamlit-template-space)
JupyterLab (SpacesExamples/jupyterlab)
chatbot (gradio-templates/chatbot)
...

# Create a Space from a template, by repo id or by short name
>>> api.create_repo(repo_id=repo_id, repo_type="space", space_template="SpacesExamples/jupyterlab")
>>> api.create_repo(repo_id=repo_id, repo_type="space", space_template="JupyterLab")
```

建议将某些模板设为私有（例如 JupyterLab）。如果您没有明确设置可见性，此类空间将自动创建为私有空间。

在 CLI 中，可以通过 `hf spaces templates` 和 `hf repos create --template` 获得相同的功能：

```bash
# List available templates
>>> hf spaces templates
NAME            REPO_ID                                        SDK    PREFERRED_PRIVATE
--------------- ---------------------------------------------- ------ -----------------
Streamlit       streamlit/streamlit-template-space             docker
JupyterLab      SpacesExamples/jupyterlab                      docker ✔
Argilla         argilla/argilla-template-space                 docker
Livebook        livebook-dev/livebook                          docker
...

# Create a Space from a template
>>> hf repos create my-jupyterlab --type space --template jupyterlab
```

### 复制一个空格

如果您想从现有空间构建而不是从头开始，这可能会很有用。
如果您想要控制公共空间的配置/设置，它也很有用。更多详情请参见[duplicate_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.duplicate_repo)。

```py
>>> api.duplicate_repo("multimodalart/dreambooth-training", repo_type="space")
```

### 使用您首选的解决方案上传您的代码

以下是将本地文件夹`src/`从您的计算机上传到您的空间的示例：

```py
>>> api.upload_folder(repo_id=repo_id, repo_type="space", folder_path="src/")
```

在此步骤中，您的应用程序应该已经在 Hub 上运行！但是，您可能希望使用机密和升级的硬件进一步配置它。### 配置秘密和变量

您的空间可能需要一些密钥、令牌或变量才能工作。
更多详情请参阅[docs](https://huggingface.co/docs/hub/spaces-overview#managing-secrets)。
例如，从您的空间生成后，用于将图像数据集上传到集线器的 HF 令牌。

```py
>>> api.add_space_secret(repo_id=repo_id, key="HF_TOKEN", value="hf_api_***")
>>> api.add_space_variable(repo_id=repo_id, key="MODEL_REPO_ID", value="user/repo")
```

您可以列出现有的秘密和变量。秘密值是只写的，因此仅返回键、描述和更新时间戳：

```py
>>> api.get_space_secrets(repo_id=repo_id)
{'HF_TOKEN': SpaceSecret(key='HF_TOKEN', description=None, updated_at=datetime.datetime(...))}
>>> api.get_space_variables(repo_id=repo_id)
{'MODEL_REPO_ID': SpaceVariable(key='MODEL_REPO_ID', value='user/repo', description=None, updated_at=...)}
```

秘密和变量也可以被删除：
```py
>>> api.delete_space_secret(repo_id=repo_id, key="HF_TOKEN")
>>> api.delete_space_variable(repo_id=repo_id, key="MODEL_REPO_ID")
```

> [!提示]
> 在您的空间内，秘密可作为环境变量（或
> Streamlit 机密管理（如果使用 Streamlit）。无需通过 API 获取它们！

> [!警告]
> 空间配置（机密或硬件）的任何更改都将触发应用程序的重新启动。

**奖励：在创建或复制空间时设置秘密和变量！**

创建或复制空间时可以设置秘密和变量：

```py
>>> api.create_repo(
...     repo_id=repo_id,
...     repo_type="space",
...     space_sdk="gradio",
...     space_secrets=[{"key": "HF_TOKEN", "value": "hf_api_***"}, ...],
...     space_variables=[{"key": "MODEL_REPO_ID", "value": "user/repo"}, ...],
... )
```

```py
>>> api.duplicate_repo(
...     from_id=repo_id,
...     repo_type="space",
...     space_secrets=[{"key": "HF_TOKEN", "value": "hf_api_***"}, ...],
...     space_variables=[{"key": "MODEL_REPO_ID", "value": "user/repo"}, ...],
... )
```

### 配置硬件默认情况下，您的空间在免费的 `cpu-basic` 硬件上运行（需要订阅 Gradio 和 Docker Spaces，请参阅上文）。您可以升级硬件以在 GPU 上运行它。升级您的空间需要付款方式和预付积分（或社区补助金）。更多详情请参阅[docs](https://huggingface.co/docs/hub/spaces-gpus)。

```py
# Use `SpaceHardware` enum
>>> from huggingface_hub import SpaceHardware
>>> api.request_space_hardware(repo_id=repo_id, hardware=SpaceHardware.T4_MEDIUM)

# Or simply pass a string value
>>> api.request_space_hardware(repo_id=repo_id, hardware="t4-medium")
```

硬件更新不会立即完成，因为您的空间必须重新加载到我们的服务器上。
您可以随时检查您的空间正在运行哪些硬件，以了解您的请求是否有效
已经满足了。

```py
>>> runtime = api.get_space_runtime(repo_id=repo_id)
>>> runtime.stage
"RUNNING_BUILDING"
>>> runtime.hardware
"cpu-basic"
>>> runtime.requested_hardware
"t4-medium"
```

您现在已经拥有一个完全配置的空间。使用完毕后，请务必将您的空间降级回`cpu-basic`。

**奖励：创建或复制空间时请求硬件！**

升级后的硬件将在您的空间建成后自动分配给您。

```py
>>> api.create_repo(
...     repo_id=repo_id,
...     repo_type="space",
...     space_sdk="gradio",
...     space_hardware="cpu-upgrade",
...     space_sleep_time=7200, # 2 hours in secs
... )
```
```py
>>> api.duplicate_repo(
...     from_id=repo_id,
...     repo_type="space",
...     space_hardware="cpu-upgrade",
...     space_sleep_time=7200, # 2 hours in secs
... )
```

### 跟踪您的 ZeroGPU 配额

[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) 空间在按需分配的共享 GPU 上运行。每次您使用 ZeroGPU 空间（从 UI 或通过其 API）时，都会从您的个人配额中扣除一些 GPU 时间，该配额会定期重置。如果您正在 ZeroGPU Spaces 上构建应用程序、代理或 MCP 服务器，您可以使用 [get_zero_gpu_quota()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_zero_gpu_quota) 跟踪您的使用情况。值以 GPU 秒表示。

```py
>>> quota = api.get_zero_gpu_quota()
>>> quota
ZeroGpuQuota(base=2400, remaining=1810, resets_at=datetime.datetime(2026, 9, 30, 9, 12, 3, tzinfo=datetime.timezone.utc), overquota_used=0)
>>> if quota.remaining < 60:
...     print(f"Less than 1 minute of ZeroGPU left. Quota resets at {quota.resets_at}.")
```如果您自上次重置后未使用过 ZeroGPU，则`resets_at` 为 `None`。如果您使用细粒度令牌，则它必须具有“计费 > 读取计费使用情况和付款方式状态”权限。通过 CLI `hf spaces zero-gpu quota` 可以获得相同的信息。

一旦配额用完，PRO、Team 和 Enterprise 用户可以通过消耗预付费积分继续使用 ZeroGPU Spaces。您可以从您的[billing settings](https://huggingface.co/settings/billing?add-credits=true)购买积分。更多详情请参阅[Extending quota with credits](https://huggingface.co/docs/hub/spaces-zerogpu#extending-quota-with-credits)。

### 暂停并重新启动您的空间

默认情况下，如果您的空间在升级的硬件上运行，它将永远不会停止。但为了避免被扣款，
当您不使用它时，您可能想暂停它。使用 [pause_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_space) 可以实现这一点。暂停的空间将是
在空间所有者通过 UI 或使用 [restart_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.restart_space) 通过 API 重新启动它之前，该空间处于非活动状态。
有关暂停模式的更多详细信息，请参阅[this section](https://huggingface.co/docs/hub/spaces-gpus#pause)

```py
# Pause your Space to avoid getting billed
>>> api.pause_space(repo_id=repo_id)
# (...)
# Restart it when you need it
>>> api.restart_space(repo_id=repo_id)
```

另一种可能性是为您的空间设置超时。如果您的空间处于非活动状态的时间超过超时时间，
它会去睡觉。任何登陆您空间的访客都会将其重新启动。您可以使用设置超时
[set_space_sleep_time()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.set_space_sleep_time)。有关睡眠模式的更多详细信息，请参阅[this section](https://huggingface.co/docs/hub/spaces-gpus#sleep-time)。

```py
# Put your Space to sleep after 1h of inactivity
>>> api.set_space_sleep_time(repo_id=repo_id, sleep_time=3600)
```注意：如果您使用“cpu-basic”硬件，则无法配置自定义睡眠时间。您的空间将自动
48 小时不活动后暂停。

**奖励：在请求硬件时设置睡眠时间**

升级后的硬件将在您的空间建成后自动分配给您。

```py
>>> api.request_space_hardware(repo_id=repo_id, hardware=SpaceHardware.T4_MEDIUM, sleep_time=3600)
```

**奖励：在创建或复制空间时设置睡眠时间！**

```py
>>> api.create_repo(
...     repo_id=repo_id,
...     repo_type="space",
...     space_sdk="gradio",
...     space_hardware="t4-medium",
...     space_sleep_time=3600,
... )
```
```py
>>> api.duplicate_repo(
...     from_id=repo_id,
...     repo_type="space",
...     space_hardware="t4-medium",
...     space_sleep_time=3600,
... )
```

### 通过读取日志来调试失败的空间

当空间无法构建或在运行时崩溃时，您通常在浏览器中查看的日志也可以通过[fetch_space_logs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.fetch_space_logs)以编程方式获得。这对于无法打开浏览器的脚本或代理工作流程特别有用。

```py
# Drain the currently available run logs and return immediately (like `docker logs`)
>>> for line in api.fetch_space_logs(repo_id=repo_id):
...     print(line, end="")

# Read the container build logs instead (useful when the Space is stuck in BUILD_ERROR)
>>> for line in api.fetch_space_logs(repo_id=repo_id, build=True):
...     print(line, end="")

# Stream run logs in real time until the server closes the stream (Ctrl-C to stop)
>>> for line in api.fetch_space_logs(repo_id=repo_id, follow=True):
...     print(line, end="")
```

CLI 提供相同的功能：

```bash
hf spaces logs username/my-space             # drain run logs
hf spaces logs username/my-space --build     # read build logs
hf spaces logs username/my-space -f          # stream in real time
hf spaces logs username/my-space -n 50       # last 50 lines only
```

### SSH 进入空间（开发模式）

[Dev Mode](https://huggingface.co/docs/hub/spaces-dev-mode) 可让您通过 SSH 连接到正在运行的 Space 容器，以进行实时调试和开发。使用 `hf spaces ssh` 直接从终端打开会话。如果空间上尚未启用开发模式，CLI 将提示您启用它（或通过 `--auto` 跳过提示）。

您的 SSH 公钥必须在 [in your settings](https://huggingface.co/settings/keys) 注册。

```bash
# SSH into a Space (enables Dev Mode if needed)
hf spaces ssh username/my-space

# Auto-enable Dev Mode without prompting
hf spaces ssh username/my-space --auto

# Print the SSH command without running it
hf spaces ssh username/my-space --dry-run

# Use a specific SSH key
hf spaces ssh username/my-space -i ~/.ssh/id_ed25519
```您还可以使用 `hf spaces dev-mode` 在没有 SSH 的情况下启用开发模式，它会打印 SSH、VS Code、Cursor 和 Windsurf 的连接说明：

```bash
hf spaces dev-mode username/my-space
```

启用开发模式需要 PRO 或团队和企业计划。始终允许禁用它，例如，如果您的订阅在开发模式开启时已过期：

```bash
hf spaces dev-mode username/my-space --stop
```

### 在您的空间中挂载卷

您可以将 Hub 资源（模型、数据集或存储桶）作为卷装载到空间容器中。这使您的 Space 可以直接文件系统访问这些资源，而无需在代码中下载它们。创建或复制空间时可以直接设置卷：

```py
>>> from huggingface_hub import Volume
>>> api.create_repo(
...     repo_id=repo_id,
...     repo_type="space",
...     space_sdk="gradio",
...     space_volumes=[
...         Volume(type="model", source="username/my-model", mount_path="/models", read_only=True),
...         Volume(type="bucket", source="username/my-bucket", mount_path="/data"),
...     ],
... )
```
```py
>>> api.duplicate_repo(
...     from_id=repo_id,
...     repo_type="space",
...     space_volumes=[
...         Volume(type="model", source="username/my-model", mount_path="/models", read_only=True),
...         Volume(type="bucket", source="username/my-bucket", mount_path="/data"),
...     ],
... )
```

您可以通过 Space 运行时检查当前安装了哪些卷：

```py
>>> runtime = api.get_space_runtime(repo_id=repo_id)
>>> runtime.volumes
[Volume(type='model', source='username/my-model', mount_path='/models', read_only=True), ...]
```

如果您需要更新现有空间上的卷，请使用[set_space_volumes()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.set_space_volumes)。请注意，这会替换所有先前安装的卷。

```py
>>> api.set_space_volumes(
...     repo_id=repo_id,
...     volumes=[
...         Volume(type="model", source="username/my-model", mount_path="/models", read_only=True),
...         Volume(type="dataset", source="username/my-dataset", mount_path="/data", read_only=True),
...         Volume(type="bucket", source="username/my-bucket", mount_path="/output"),
...     ],
... )
```

要从空间中删除所有卷：

```py
>>> api.delete_space_volumes(repo_id=repo_id)
```

> [!注意]
> 模型、数据集和空间始终以只读方式安装。仅存储桶支持读写挂载。> [!警告]
> 设置卷将替换任何先前安装的卷。要将卷添加到现有列表，请首先从运行时读取当前卷并将它们包含在新列表中。

所有卷操作也可以从 CLI 进行：

```bash
# List current volumes
hf spaces volumes ls username/my-space

# Set (replace) volumes
hf spaces volumes set username/my-space \
    -v hf://models/username/my-model:/models \
    -v hf://buckets/username/my-bucket:/data

# Remove all volumes
hf spaces volumes delete username/my-space
```

## 更高级：暂时升级你的空间！

空间允许许多不同的用例。有时，您可能想要
要在特定硬件上临时运行空间，请执行某些操作，然后将其关闭。在
在本节中，我们将探讨如何利用 Spaces 来按需微调模型。
这只是解决这个特定问题的一种方法。必须将其视为建议
并适应您的用例。

假设我们有一个空间来微调模型。这是一个 Gradio 应用程序，它作为输入
模型 ID 和数据集 ID。工作流程如下：

0.（提示用户输入模型和数据集）
1. 从 Hub 加载模型。
2. 从 Hub 加载数据集。
3. 在数据集上微调模型。
4. 将新模型上传到 Hub。步骤 3. 需要定制硬件，但您不希望您的 Space 一直在付费上运行
图形处理器。解决方案是动态请求硬件进行训练并关闭它
之后就下来了。由于请求硬件会重新启动您的空间，因此您的应用程序必须以某种方式“记住”
它正在执行的当前任务。有多种方法可以做到这一点。在本指南中
我们将看到一种使用数据集作为“任务调度程序”的解决方案。

### 应用程序骨架

您的应用程序如下所示。启动时，检查是否计划了任务，如果是，则在正确的硬件上运行它。完成后，将硬件设置回空闲的 `cpu-basic` CPU 并提示用户执行新任务。

> [!警告]
> 这样的工作流程不支持像普通演示那样的并发访问。
> 特别是，当训练发生时，该界面将被禁用。
> 最好将您的存储库设置为私有，以确保您是唯一的用户。

```py
# Space will need your token to request hardware: set it as a Secret !
HF_TOKEN=REDACTED

# Space own repo_id
TRAINING_SPACE_ID = "Wauplin/dreambooth-training"

from huggingface_hub import HfApi, SpaceHardware
api = HfApi(token=HF_TOKEN)

# On Space startup, check if a task is scheduled. If yes, finetune the model. If not,
# display an interface to request a new task.
task = get_task()
if task is None:
    # Start Gradio app
    def gradio_fn(task):
        # On user request, add task and request hardware
        add_task(task)
        api.request_space_hardware(repo_id=TRAINING_SPACE_ID, hardware=SpaceHardware.T4_MEDIUM)

    gr.Interface(fn=gradio_fn, ...).launch()
else:
    runtime = api.get_space_runtime(repo_id=TRAINING_SPACE_ID)
    # Check if Space is loaded with a GPU.
    if runtime.hardware == SpaceHardware.T4_MEDIUM:
        # If yes, finetune base model on dataset !
        train_and_upload(task)

        # Then, mark the task as "DONE"
        mark_as_done(task)

        # DO NOT FORGET: set back CPU hardware
        api.request_space_hardware(repo_id=TRAINING_SPACE_ID, hardware=SpaceHardware.CPU_BASIC)
    else:
        api.request_space_hardware(repo_id=TRAINING_SPACE_ID, hardware=SpaceHardware.T4_MEDIUM)
```

### 任务调度器

可以通过多种方式来完成任务安排。这是一个如何使用它来完成的示例
存储为数据集的简单 CSV。

```py
# Dataset ID in which a `tasks.csv` file contains the tasks to perform.
# Here is a basic example for `tasks.csv` containing inputs (base model and dataset)
# and status (PENDING or DONE).
#     multimodalart/sd-fine-tunable,Wauplin/concept-1,DONE
#     multimodalart/sd-fine-tunable,Wauplin/concept-2,PENDING
TASK_DATASET_ID = "Wauplin/dreambooth-task-scheduler"

def _get_csv_file():
    return hf_hub_download(repo_id=TASK_DATASET_ID, filename="tasks.csv", repo_type="dataset", token=HF_TOKEN)

def get_task():
    with open(_get_csv_file()) as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        for row in csv_reader:
            if row[2] == "PENDING":
                return row[0], row[1] # model_id, dataset_id

def add_task(task):
    model_id, dataset_id = task
    with open(_get_csv_file()) as csv_file:
        with open(csv_file, "r") as f:
            tasks = f.read()

    api.upload_file(
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo="tasks.csv",
        # Quick and dirty way to add a task
        path_or_fileobj=(tasks + f"\n{model_id},{dataset_id},PENDING").encode()
    )

def mark_as_done(task):
    model_id, dataset_id = task
    with open(_get_csv_file()) as csv_file:
        with open(csv_file, "r") as f:
            tasks = f.read()

    api.upload_file(
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo="tasks.csv",
        # Quick and dirty way to set the task as DONE
        path_or_fileobj=tasks.replace(
            f"{model_id},{dataset_id},PENDING",
            f"{model_id},{dataset_id},DONE"
        ).encode()
    )
```

### 集成一个库
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/integrations.md

# 将任何 ML 框架与 Hub 集成Hugging Face Hub 让社区托管和共享模型变得简单。它支持
开源生态系统中的[dozens of libraries](https://huggingface.co/docs/hub/models-libraries)。我们总是
致力于扩大这种支持，以推动协作机器学习向前发展。 `huggingface_hub` 库起着
在此过程中发挥着关键作用，允许任何Python脚本轻松推送和加载文件。

将库与 Hub 集成有四种主要方法：
1. **推送到Hub：**实现将模型上传到Hub的方法。这包括模型权重，以及
   [the model card](https://huggingface.co/docs/huggingface_hub/how-to-model-cards) 以及任何其他相关信息
   或运行模型所需的数据（例如训练日志）。这种方法通常被称为`push_to_hub()`。
2. **从Hub下载：** 实现从Hub加载模型的方法。该方法应该下载模型
   配置/权重并加载模型。这种方法通常被称为`from_pretrained`或`load_from_hub()`。
3. **小部件：** 在 Hub 上模型的登陆页面上显示小部件。它允许用户快速尝试模型
   从浏览器。在本指南中，我们将重点关注前两个主题。我们将介绍您可以用来集成的两种主要方法
图书馆，各有优点和缺点。指南末尾总结了所有内容，以帮助您选择
两者之间。请记住，这些只是指导方针，您可以根据自己的要求自由调整。

如果您对 Inference 和 Widgets 感兴趣，可以关注[this guide](https://huggingface.co/docs/hub/models-adding-libraries#set-up-the-inference-api)。
在这两种情况下，如果您正在将图书馆与中心集成并希望被列出，您可以联系我们
[in our docs](https://huggingface.co/docs/hub/models-libraries)。

## 灵活的方法：助手

将库集成到 Hub 的第一种方法是实际实现 `push_to_hub` 和 `from_pretrained`
自己的方法。这使您可以完全灵活地选择需要上传/下载的文件以及如何处理输入
具体到您的框架。您可以参考[upload files](./upload)和[download files](./download)两个指南
详细了解如何做到这一点。例如，这就是 FastAI 集成的实现方式（参见 [push_to_hub_fastai()](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.push_to_hub_fastai)
和[from_pretrained_fastai()](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.from_pretrained_fastai)）。

库之间的实现可能有所不同，但工作流程通常相似。

### from_pretrained

`from_pretrained` 方法通常如下所示：

```python
def from_pretrained(model_id: str) -> MyModelClass:
    # Download model from Hub
    cached_model = hf_hub_download(
        repo_id=model_id,
        filename="model.pkl",
        library_name="fastai",
        library_version=get_fastai_version(),
    )

    # Load model
    return load_model(cached_model)
```

### 推送到集线器`push_to_hub` 方法通常需要更多的复杂性来处理存储库创建、生成模型卡和保存权重。
一种常见的方法是将所有这些文件保存在临时文件夹中，上传然后删除。

```python
def push_to_hub(model: MyModelClass, repo_name: str) -> None:
   api = HfApi()

   # Create repo if not existing yet and get the associated repo_id
   repo_id = api.create_repo(repo_name, exist_ok=True).repo_id

   # Save all files in a temporary directory and push them in a single commit
   with TemporaryDirectory() as tmpdir:
      tmpdir = Path(tmpdir)

      # Save weights
      save_model(model, tmpdir / "model.safetensors")

      # Generate model card
      card = generate_model_card(model)
      (tmpdir / "README.md").write_text(card)

      # Save logs
      # Save figures
      # Save evaluation metrics
      # ...

      # Push to hub
      return api.upload_folder(repo_id=repo_id, folder_path=tmpdir)
```

这当然只是一个例子。如果您对更复杂的操作感兴趣（删除远程文件、上传
动态权重、本地持久权重等）请参阅[upload files](./upload)指南。

### 限制

虽然很灵活，但这种方法也有一些缺点，特别是在维护方面。拥抱脸用户经常
习惯于使用 `huggingface_hub` 时的附加功能。例如，当从 Hub 加载文件时，
通常提供如下参数：
- `token`：从私人仓库下载
- `revision`：从特定分支下载
- `cache_dir`：将文件缓存到特定目录中
- `force_download`/`local_files_only`：是否重用缓存
- `proxies`：配置HTTP会话推送模型时，支持类似的参数：
- `commit_message`：自定义提交消息
- `private`：如果缺少，则创建一个私有仓库
- `create_pr`：创建 PR 而不是推送到 `main`
- `branch`：推送到分支而不是`main`分支
- `allow_patterns`/`ignore_patterns`：过滤要上传的文件
- `token`
- ...

所有这些参数都可以添加到我们上面看到的实现中并传递给 `huggingface_hub` 方法。
但是，如果参数更改或添加新功能，您将需要更新您的软件包。支持那些
参数还意味着您需要维护更多文档。要了解如何减轻这些限制，让我们跳转
到我们的下一节**类继承**。

## 更复杂的方法：类继承

正如我们在上面看到的，有两种主要方法可以包含在您的库中以将其与 Hub 集成： 上传文件
(`push_to_hub`) 并下载文件(`from_pretrained`)。您可以自己实现这些方法，但它附带
注意事项。为了解决这个问题，`huggingface_hub`提供了一个使用类继承的工具。让我们看看它是如何工作的！在很多情况下，库已经使用 Python 类实现了其模型。该类包含以下属性
模型以及加载、运行、训练和评估它的方法。我们的方法是扩展此类以包括上传和
使用 mixins 下载功能。 [Mixin](https://stackoverflow.com/a/547714) 是一个旨在扩展
具有一组使用多重继承的特定功能的现有类。 `huggingface_hub`提供了自己的mixin，
[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)。这里的关键是理解它的行为以及如何定制它。

[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 类实现 3 个 *public* 方法（`push_to_hub`、`save_pretrained` 和 `from_pretrained`）。那些
是您的用户将调用以使用您的库加载/保存模型的方法。 [ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)也定义了2
*私有*方法（`_save_pretrained`和`_from_pretrained`）。这些是您必须实施的。所以要整合
您的图书馆，您应该：1. 让你的Model类继承[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)。
2. 实现私有方法：
    - [_save_pretrained()](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin._save_pretrained)：方法将目录路径作为输入并将模型保存到其中。
    您必须在此方法中编写转储模型的所有逻辑：模型卡、模型权重、配置文件、
    培训日志和数据。该模型的任何相关信息都必须通过该方法处理。
    [Model Cards](https://huggingface.co/docs/hub/model-cards) 对于描述您的模型特别重要。检查
    出[our implementation guide](./model-cards)了解更多详情。
    - [_from_pretrained()](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin._from_pretrained)：**类方法** 将 `model_id` 作为输入并返回实例化
    模型。该方法必须下载相关文件并加载它们。
3. 你完成了！

使用 [ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 的优点是，一旦你处理好文件的序列化/加载，你就可以开始了。您无需担心存储库创建、提交、PR 或修订等问题。 [ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 还确保公共方法被记录并带有类型注释，并且您将能够在 Hub 上查看模型的下载计数。所有这些都由 [ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 处理并可供您的用户使用。

### 一个具体的例子：PyTorch我们上面看到的一个很好的例子是[PyTorchModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.PyTorchModelHubMixin)，我们对 PyTorch 框架的集成。这是一个即用型集成。

#### 如何使用它？

以下是任何用户如何从 Hub 加载 PyTorch 模型或将 PyTorch 模型保存到 Hub 的方法：

```python
>>> import torch
>>> import torch.nn as nn
>>> from huggingface_hub import PyTorchModelHubMixin


# Define your Pytorch model exactly the same way you are used to
>>> class MyModel(
...         nn.Module,
...         PyTorchModelHubMixin, # multiple inheritance
...         library_name="keras-nlp",
...         tags=["keras"],
...         repo_url="https://github.com/keras-team/keras-nlp",
...         docs_url="https://keras.io/keras_nlp/",
...         # ^ optional metadata to generate model card
...     ):
...     def __init__(self, hidden_size: int = 512, vocab_size: int = 30000, output_size: int = 4):
...         super().__init__()
...         self.param = nn.Parameter(torch.rand(hidden_size, vocab_size))
...         self.linear = nn.Linear(vocab_size, output_size)

...     def forward(self, x):
...         return self.linear(x + self.param)

# 1. Create model
>>> model = MyModel(hidden_size=128)

# Config is automatically created based on input + default values
>>> model.param.shape[0]
128

# 2. (optional) Save model to local directory
>>> model.save_pretrained("path/to/my-awesome-model")

# 3. Push model weights to the Hub
>>> model.push_to_hub("my-awesome-model")

# 4. Initialize model from the Hub => config has been preserved
>>> model = MyModel.from_pretrained("username/my-awesome-model")
>>> model.param.shape[0]
128

# Model card has been correctly populated
>>> from huggingface_hub import ModelCard
>>> card = ModelCard.load("username/my-awesome-model")
>>> card.data.tags
["keras", "pytorch_model_hub_mixin", "model_hub_mixin"]
>>> card.data.library_name
"keras-nlp"
```

#### 实施

实现实际上非常简单，完整的实现可以找到[here](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/hub_mixin.py)。

1. 首先，从`ModelHubMixin`继承你的类：

```python
from huggingface_hub import ModelHubMixin

class PyTorchModelHubMixin(ModelHubMixin):
   (...)
```

2. 实现`_save_pretrained`方法：

```py
from huggingface_hub import ModelHubMixin

class PyTorchModelHubMixin(ModelHubMixin):
    (...)

    def _save_pretrained(self, save_directory: Path) -> None:
        """Save weights from a Pytorch model to a local directory."""
        model_to_save = self.module if hasattr(self, "module") else self
        save_model_as_safetensor(model_to_save, str(save_directory / SAFETENSORS_SINGLE_FILE))

```

3. 实现`_from_pretrained`方法：

```python
class PyTorchModelHubMixin(ModelHubMixin):
    (...)

    @classmethod # Must be a classmethod!
    def _from_pretrained(
        cls,
        *,
        model_id: str,
        revision: str,
        cache_dir: str,
        force_download: bool,
        local_files_only: bool,
        token: Union[str, bool, None],
        map_location: str = "cpu", # additional argument
        strict: bool = False, # additional argument
        **model_kwargs,
    ):
        """Load Pytorch pretrained weights and return the loaded model."""
        model = cls(**model_kwargs)
        if os.path.isdir(model_id):
            print("Loading weights from local directory")
            model_file = os.path.join(model_id, SAFETENSORS_SINGLE_FILE)
            return cls._load_as_safetensor(model, model_file, map_location, strict)

        model_file = hf_hub_download(
            repo_id=model_id,
            filename=SAFETENSORS_SINGLE_FILE,
            revision=revision,
            cache_dir=cache_dir,
            force_download=force_download,
            token=token,
            local_files_only=local_files_only,
        )
        return cls._load_as_safetensor(model, model_file, map_location, strict)
```

就是这样！您的库现在允许用户在 Hub 上上传和下载文件。

### 高级用法

在上面的部分中，我们快速讨论了 [ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 的工作原理。在本节中，我们将看到它的一些更高级的功能，以改善您的库与 Hugging Face Hub 的集成。

#### 模型卡

[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 为您生成模型卡。模型卡是模型附带的文件，提供有关模型的重要信息。在底层，模型卡是带有附加元数据的简单 Markdown 文件。模型卡对于可发现性、可重复性和共享至关重要！查看[Model Cards guide](https://huggingface.co/docs/hub/model-cards)了解更多详情。半自动生成模型卡是确保您的库推送的所有模型共享通用元数据的好方法：`library_name`、`tags`、`license`、`pipeline_tag` 等。这使得您的库支持的所有模型都可以在 Hub 上轻松搜索，并为登录 Hub 的用户提供一些资源链接。继承[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)时可以直接定义元数据：

```py
class UniDepthV1(
   nn.Module,
   PyTorchModelHubMixin,
   library_name="unidepth",
   repo_url="https://github.com/lpiccinelli-eth/UniDepth",
   docs_url=...,
   pipeline_tag="depth-estimation",
   license="cc-by-nc-4.0",
   tags=["monocular-metric-depth-estimation", "arxiv:1234.56789"]
):
   ...
```

默认情况下，将使用您提供的信息生成通用模型卡（例如：[pyp1/VoiceCraft_giga830M](https://huggingface.co/pyp1/VoiceCraft_giga830M)）。但您也可以定义自己的模型卡模板！

在此示例中，使用 `VoiceCraft` 类推送的所有模型将自动包含引用部分和许可证详细信息。有关如何定义模型卡模板的更多详细信息，请查看[Model Cards guide](./model-cards)。

```py
MODEL_CARD_TEMPLATE = """
---
# For reference on model card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/model-cards
{{ card_data }}
---

This is a VoiceCraft model. For more details, please check out the official Github repo: https://github.com/jasonppy/VoiceCraft. This model is shared under a Attribution-NonCommercial-ShareAlike 4.0 International license.

## Citation

@article{peng2024voicecraft,
  author    = {Peng, Puyuan and Huang, Po-Yao and Li, Daniel and Mohamed, Abdelrahman and Harwath, David},
  title     = {VoiceCraft: Zero-Shot Speech Editing and Text-to-Speech in the Wild},
  journal   = {arXiv},
  year      = {2024},
}
"""

class VoiceCraft(
   nn.Module,
   PyTorchModelHubMixin,
   library_name="voicecraft",
   model_card_template=MODEL_CARD_TEMPLATE,
   # ...
):
   ...
```

最后，如果你想用动态值扩展模型卡生成过程，你可以重写 `generate_model_card()` 方法：

```py
from huggingface_hub import ModelCard, PyTorchModelHubMixin

class UniDepthV1(nn.Module, PyTorchModelHubMixin, ...):
   (...)

   def generate_model_card(self, *args, **kwargs) -> ModelCard:
      card = super().generate_model_card(*args, **kwargs)
      card.data.metrics = ...  # add metrics to the metadata
      card.text += ... # append section to the modelcard
      return card
```

#### 配置[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) 为您处理模型配置。当您实例化模型并将其序列化到 `config.json` 文件中时，它会自动检查输入值。这有两个好处：
1. 用户将能够使用与您完全相同的参数重新加载模型。
2. 拥有 `config.json` 文件会自动启用集线器上的分析（即“下载”计数）。

但它在实践中是如何运作的呢？从用户的角度来看，有几条规则可以使该过程尽可能顺利：
- 如果您的 `__init__` 方法需要 `config` 输入，它将自动在存储库中保存为 `config.json`。
- 如果 `config` 输入参数用数据类类型注释（例如 `config: Optional[MyConfigClass] = None`），则 `config` 值将为您正确反序列化。
- 初始化时传递的所有值也将存储在配置文件中。这意味着您不一定需要期望 `config` 输入才能从中受益。

示例：

```py
class MyModel(ModelHubMixin):
   def __init__(self, value: str, size: int = 3):
      self.value = value
      self.size = size

   (...) # implement _save_pretrained / _from_pretrained

model = MyModel(value="my_value")
model.save_pretrained(...)

# config.json contains passed and default values
{"value": "my_value", "size": 3}
```但是如果一个值无法序列化为 JSON 该怎么办？默认情况下，保存配置文件时将忽略该值。但是，在某些情况下，您的库已经期望自定义对象作为无法序列化的输入，并且您不希望更新内部逻辑来更新其类型。不用担心！当继承[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)时，您可以传递任何类型的自定义编码器/解码器。这需要更多的工作，但可以确保在将库与 Hub 集成时，内部逻辑不会受到影响。

这是一个具体示例，其中类需要 `argparse.Namespace` 配置作为输入：

```py
class VoiceCraft(nn.Module):
    def __init__(self, args):
      super().__init__()
      self.args = args
      self.pattern = self.args.pattern
      self.hidden_size = self.args.hidden_size
      ...
```

一种解决方案是将 `__init__` 签名更新为 `def __init__(self, pattern: str, hidden_size: int)` 并更新实例化类的所有片段。这是一种完全有效的修复方法，但它可能会破坏使用您的库的下游应用程序。

另一个解决方案是提供一个简单的编码器/解码器来将`argparse.Namespace`转换为字典。

```py
from argparse import Namespace

class VoiceCraft(
   nn.Module,
   PyTorchModelHubMixin,  # inherit from mixin
   coders={
      Namespace : (
         lambda x: vars(x),  # Encoder: how to convert a `Namespace` to a valid jsonable value?
         lambda data: Namespace(**data),  # Decoder: how to reconstruct a `Namespace` from a dictionary?
      )
   }
):
    def __init__(self, args: Namespace): # annotate `args`
      super().__init__()
      self.args = args
      self.pattern = self.args.pattern
      self.hidden_size = self.args.hidden_size
      ...
```在上面的代码片段中，类的内部逻辑和`__init__`签名都没有改变。这意味着您的库的所有现有代码片段将继续工作。为了实现这一目标，我们必须：
1. 继承自mixin（本例中为`PytorchModelHubMixin`）。
2. 在继承中传递一个`coders`参数。这是一本字典，其中键是您要处理的自定义类型。值是一个元组`(encoder, decoder)`。
   - 编码器期望指定类型的对象作为输入并返回 jsonable 值。这将在使用 `save_pretrained` 保存模型时使用。
   - 解码器期望原始数据（通常是字典）作为输入并重建初始对象。这将在使用 `from_pretrained` 加载模型时使用。
3. 在`__init__`签名中添加类型注释。这对于让 mixin 知道类需要哪种类型以及使用哪个解码器非常重要。

为了简单起见，上例中的编码器/解码器功能并不鲁棒。对于具体的实现，您很可能必须正确处理极端情况。

## 快速比较让我们快速总结一下我们看到的两种方法及其优点和缺点。下表仅供参考。
您的框架可能有一些需要解决的特殊性。本指南仅提供指导和
关于如何处理集成的想法。无论如何，如果您有任何疑问，请随时与我们联系！

|           整合 |                                                      使用助手 |                                     使用[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin) |
| :-----------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------: | :-----------------------------------------------------------------------------------------------------------------: |
|         用户体验 |                                `model = load_from_hub(...)` `push_to_hub(model, ...)` |               `model = MyModel.from_pretrained(...)` `model.push_to_hub(...)` ||           灵活性 |                                 非常灵活。您完全控制实施。                                  |                    不太灵活。您的框架必须有一个模型类。                    |
|           保养|更多维护以添加对配置和新功能的支持。可能还需要修复用户报告的问题。 |维护较少，因为与 Hub 的大部分交互都是在 `huggingface_hub` 中实现的。 |
|文档/类型注释 |                                                 需要手动编写。                                                  |                             部分由`huggingface_hub`处理。                             |
|        下载计数器 |                                                 需手动处理。                                                  |                      如果类具有 `config` 属性，则默认启用。                      ||           型号卡|                                                  需要手动处理 |                       默认生成带有library_name、标签等。

### 网络钩子
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/webhooks.md