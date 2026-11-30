<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 数据集卡

## 什么是数据集卡？

每个数据集都可以由存储库中的 `README.md` 文件记录。该文件称为**数据集卡**，Hugging Face Hub 将在数据集的主页上呈现其内容。为了告知用户如何负责任地使用数据，最好包含有关数据集中任何潜在偏差的信息。一般来说，数据集卡可以帮助用户理解数据集的内容，并提供如何使用数据集的上下文。

您还可以将数据集元数据添加到卡中。元数据描述有关数据集的重要信息，例如其许可证、语言和大小。它还包含帮助用户发现 Hub 上的数据集的标签和 [data files configuration](./datasets-manual-configuration) 选项。标签在 `README.md` 文件顶部的 YAML 元数据部分中定义。

## 数据集卡元数据

数据集存储库会将其 README.md 呈现为数据集卡。要控制 Hub 如何显示卡片，您应该在 README 文件中创建一个 YAML 部分来定义一些元数据。首先在顶部添加三个 ---，然后包含所有相关元数据，并用另一组 --- 关闭该部分，如下例所示：

```yaml
language: 
- "List of ISO 639-1 code for your language"
- lang1
- lang2
pretty_name: "Pretty Name of the Dataset"
tags:
- tag1
- tag2
license: "any valid license identifier"
task_categories:
- task1
- task2
```您添加到数据集卡的元数据可在 Hub 上启用某些交互。例如：

* 允许用户在 https://huggingface.co/datasets 上过滤和发现数据集。
* 如果您使用[this table](./repositories-licenses)右栏中列出的关键字选择许可证，则该许可证将显示在数据集页面上。

在 Hub 上的数据集存储库中创建 README.md 文件时，使用元数据 UI 填充主要元数据：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-metadata-ui.png)

要查看元数据字段，请参阅详细的[Dataset Card specifications](https://github.com/huggingface/hub-docs/blob/main/datasetcard.md?plain=1)。

### 数据集卡创建指南

有关创建数据集卡的分步指南，请查看 [Create a dataset card](https://huggingface.co/docs/datasets/dataset_card) 指南。

阅读现有的数据集卡（例如 [ELI5 dataset card](https://huggingface.co/datasets/eli5/blob/main/README.md)）是熟悉常见约定的好方法。

### 链接论文

如果数据集卡包含指向 Paper 页面的链接（HF 或 Arxiv 摘要/PDF），Hub 将提取 arXiv ID 并将其包含在格式为 `arxiv:<PAPER ID>` 的数据集标签中。该中心还在数据集页面的右侧栏中列出了论文。单击该标签将使您：

* 访问论文页面。
* 过滤 Hub 上引用同一论文的其他数据集。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-arxiv.png)

阅读有关链接到纸质页面的更多信息[here](./paper-pages#linking-a-paper-to-a-model-dataset-or-space)。### 强制设置数据集模式

Hub 将根据数据集包含的文件（音频、视频、地理空间等）自动检测数据集的模式。如果要强制使用特定模态，可以向数据集卡元数据添加标签：`3d`、`audio`、`geospatial`、`image`、`tabular`、`text`、`timeseries`、`video`。

例如，要强制模态为`audio`，请将以下内容添加到数据集卡元数据中：

```yaml
tags:
- audio
```

### 将库关联到数据集

数据集页面自动显示能够本地加载数据集的库和工具，但如果您想显示另一个特定库，您可以向数据集卡元数据添加标签。支持的标签包括`agentenv`、`argilla`、`dask`、`datasets`、`distilabel`、`fiftyone`、`harbor`、`mlcroissant`、`nemo-gym`、`openenv`、 `pandas`、`verifiers`、`webdataset`。请参阅 [list of supported libraries](https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/src/dataset-libraries.ts) 获取完整列表，或提议一个新库。

例如，要将 `argilla` 库关联到数据集卡，请将以下内容添加到数据集卡元数据中：

```yaml
tags:
- argilla
```

### 声明一个 RL 环境数据集强化学习环境是一种普通的数据集存储库，其文件可由一个或多个环境框架使用。添加 `rl-environment` 标签，使数据集可通过 **RL 环境** 过滤器发现，然后为每个支持的框架添加一个标签。框架标签还将其生成的命令添加到**使用此数据集**。

例如，包含也可由验证程序加载的 Harbor 任务目录的数据集使用此数据集卡 YAML：

```yaml
---
pretty_name: Terminal-Bench 2.0
tags:
- rl-environment
- harbor
- verifiers
---
```

支持的环境框架标签有：

|标签 |框架|
| --- | --- |
| `harbor` | [Harbor](https://github.com/harbor-framework/harbor) |
| `verifiers` | [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) |
| `openenv` | [OpenEnv](https://github.com/huggingface/OpenEnv) |
| `nemo-gym` | [NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) |
| `agentenv` | [AgentEnv](https://github.com/scaleapi/agentenv-framework) |

这些标签描述兼容性并生成加载命令。它们不会创建新的存储库类型或导致 Hub 执行环境。

### 门控数据集
https://huggingface.co/docs/hub/datasets-gate.md

# 门控数据集为了更好地控制数据集的使用方式，中心允许数据集作者为其数据集启用**访问请求**。启用后，用户必须提交访问数据集文件的请求，该请求会与数据集作者共享其拥抱面部信息（用户名和电子邮件地址），除非作者选择不收集这些信息。数据集作者还可以添加自定义字段。启用访问请求的数据集称为**门控数据集**。访问请求始终授予个人用户而不是整个组织。门控数据集的一个常见用例是在更广泛的发布之前提供对早期研究数据集的访问。

## 作为数据集作者管理门控数据集

要启用访问请求，请转到数据集设置页面。默认情况下，数据集没有门控。单击右上角的“**启用访问请求**”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-gated-disabled.png)

默认情况下，当用户请求数据集时，系统会自动授予对数据集的访问权限。这称为**自动批准**。在此模式下，任何用户在与您共享个人信息后都可以访问您的数据集。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-gated-enabled.png)如果您想手动批准哪些用户可以访问您的数据集，则必须将其设置为**手动批准**。在这种情况下，您会注意到更多选项：
- **添加访问权限**允许您搜索用户并授予他们访问权限，即使他们没有请求。
- **通知频率**可让您配置在新用户请求访问时何时收到通知。可以设置为每天一次或实时一次。默认情况下，电子邮件会发送到您的主要电子邮件地址。对于组织下托管的数据集，电子邮件默认发送给组织的前 5 位管理员。在这两种情况下（用户或组织），您都可以在 **通知电子邮件** 字段中设置不同的电子邮件地址。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-gated-manual-approval.png)

### 审查访问请求

启用访问请求后，您可以完全控制谁可以访问您的数据集，无论批准模式是手动还是自动。您可以从 UI 或通过 API 查看和管理请求。

### 从用户界面您可以通过单击“**查看访问请求**”按钮，从设置页面查看谁有权访问您的门控数据集。这将打开一个包含 3 个用户列表的模式：
- **待处理**：等待批准访问您的数据集的用户列表。除非您选择了**手动批准**，否则此列表为空。您可以**接受**或**拒绝**该需求。如果请求被拒绝，用户将无法访问您的数据集，也无法再次请求访问。
- **已接受**：有权访问您的数据集的用户的完整列表。您可以随时选择**拒绝**任何用户的访问，无论审批模式是手动还是自动。您还可以**取消**批准，这会将用户移至*待处理*列表。
- **拒绝**：您手动拒绝的用户列表。这些用户无法访问您的数据集。如果他们访问您的数据集存储库，他们将看到一条消息 *您访问此存储库的请求已被存储库作者拒绝*。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-gated-enabled-pending-users.png)

#### 通过 API

您可以使用 API 自动批准访问请求。您必须通过 `token` 和 `write` 访问门控存储库。要生成令牌，请转到[your user settings](https://huggingface.co/settings/tokens)。|方法|统一资源定位符 |描述 |标题 |有效载荷
| ------ | --- | ----------- | -------- | -------- |
| `GET` | [⟦T77⟧](https://huggingface.co/spaces/huggingface/openapi#tag/datasets/GET/api/datasets/{namespace}/{repo}/user-access-request/{status}) |列出具有给定 `status` 的请求：`pending`、`accepted`、`rejected` 或 `reset`。每个请求都有一个 `requestId`，如果收集了用户名，则有一个 `user`。 | `{"authorization": "Bearer $token"}` | |
| `POST` | [⟦T87⟧](https://huggingface.co/spaces/huggingface/openapi#tag/datasets/POST/api/datasets/{namespace}/{repo}/user-access-request/handle) |将给定访问请求的状态更改为`status`。 | `{"authorization": "Bearer $token"}` | `{"status": "accepted"/"rejected"/"pending"/"reset", "user": "username" (or "requestId": "request id"), "rejectionReason": "Optional rejection reason that will be visible to the user (max 200 characters).", "resetReason": "Optional reset reason that will be included in the email sent to the user (max 200 characters)."}` |
| `POST` | [⟦T92⟧](https://huggingface.co/spaces/huggingface/openapi#tag/datasets/POST/api/datasets/{namespace}/{repo}/user-access-request/grant) |允许特定用户访问您的存储库。 | `{"authorization":  "Bearer $token"}` | `{"user": "username"} ` |

上述 HTTP 端点的基本 URL 是 `https://huggingface.co`。

将请求设置为`reset`会撤销之前的决定并要求用户重新开始：他们失去对数据集的访问权限，收到一封电子邮件，通知他们其请求已重置（包括可选的`resetReason`），并提示他们同意限制条款并在下次访问数据集页面时提交新请求。这与 `pending` 不同，`pending` 保持现有请求不变，只是将其放回到审核队列中，也不同于 `rejected`，后者阻止用户再次请求访问。**新！** 我们的 Python 客户端 `huggingface_hub` 现已正式支持这些端点。使用 [⟦T101⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.list_pending_access_requests)、[⟦T102⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.list_accepted_access_requests) 和 [⟦T103⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.list_rejected_access_requests) 列出对数据集的访问请求。您还可以使用[⟦T104⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.accept_access_request)、[⟦T105⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request)、[⟦T106⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.reject_access_request)接受、取消和拒绝访问请求。最后，您可以使用 [⟦T107⟧](/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.grant_access) 向用户授予访问权限。

### 下载访问报告

您可以使用 **下载用户访问报告** 按钮下载门控数据集的所有访问请求的报告。单击它可下载包含用户列表的 json 文件。对于每个条目，您拥有：
- **requestId**：请求的id。
- **用户**：用户 ID。示例：*julien-c*。
- **全名**：集线器上用户的名称。示例：*朱利安·肖蒙*。
- **状态**：请求的状态。 `"pending"`、`"accepted"`、`"rejected"` 或 `"reset"`。
- **电子邮件**：用户的电子邮件。
- **时间**：用户最初发出请求时的日期时间。
- **reviewedAt**：请求被接受或拒绝的日期时间。未设置待处理请求。

> [!提示]
> 仅当您在提出请求时选择 [collect them](#choose-which-profile-data-hugging-face-shares-with-you) 时，`user`、`fullname` 和 `email` 才会出现。请求始终可以通过其 `requestId` 进行识别。

### 选择 Hugging Face 与您分享的个人资料数据默认情况下，Hugging Face 会与您共享请求者的用户名和主要电子邮件地址。您有责任处理任何个人身份信息 (PII)，并根据适用法律披露您如何处理这些信息（例如通过链接到您自己的隐私政策）。您可以在数据集设置页面上的门控选项中更改此设置：

- **收集用户名**：未选中时，您将不会收到请求者的 Hugging Face 用户名、全名和头像。请求会与请求 ID 一起列出，并且可以像任何其他请求一样接受或拒绝。
- **收集电子邮件**：收集请求者的拥抱脸的个人资料电子邮件。需要**收集用户名**。

您仍然会收到 [custom form fields](#customize-requested-information) 的答案，因此您可以在那里询问您需要的任何联系方式。这些设置仅适用于新请求：现有请求保留发出时的设置。

对于[Gating Group Collection](./enterprise-gating-group-collections)中的数据集，这些选项是在集合上配置的。

### 自定义请求的信息默认情况下，登陆您的门控数据集的用户将被要求通过单击“**同意并发送请求访问存储库**”按钮来分享他们的 Hugging Face 信息（电子邮件和用户名，除非您[disabled their collection](#choose-which-profile-data-hugging-face-shares-with-you)）。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-gated-user-side.png)

如果您想请求更多用户信息以提供访问权限，您可以配置其他字段。可以从“**设置**”选项卡访问此信息。为此，请将 `extra_gated_fields` 属性添加到包含键/值对列表的 [dataset card metadata](./datasets-cards#dataset-card-metadata) 中。 *key* 是字段的名称，*value* 是其类型或具有 `type` 字段的对象。字段类型列表为：

- `text`：单行文本字段。
- `checkbox`：复选框字段。
- `date_picker`：日期选择器字段。
- `country`：国家/地区下拉列表。国家列表基于[ISO 3166-1 alpha-2](https://en.wikipedia.org/wiki/ISO_3166-1_alpha-2)标准。
- `select`：带有选项列表的下拉菜单。选项列表在 `options` 字段中定义。示例：`options: ["option 1", "option 2", {label: "option3", value: "opt3"}]`。

最后，您还可以使用 `extra_gated_prompt` 额外字段个性化向用户显示的消息。

以下是自定义请求表单的示例，其中要求用户提供其公司名称和国家/地区，并确认数据集仅供非商业用途。

```yaml
---
extra_gated_prompt: "You agree to not use the dataset to conduct experiments that cause harm to human subjects."
extra_gated_fields:
  Company: text
  Country: country
  Specific date: date_picker
  I want to use this dataset for:
    type: select
    options: 
      - Research
      - Education
      - label: Other
        value: other
  I agree to use this dataset for non-commercial use ONLY: checkbox
---
```在某些情况下，您可能还想修改门标题、描述和按钮中的默认文本。对于这些用例，您可以像这样修改 `extra_gated_heading`、`extra_gated_description` 和 `extra_gated_button_content`：

```yaml
---
extra_gated_heading: "Acknowledge license to accept the repository"
extra_gated_description: "Our team may take 2-3 days to process your request"
extra_gated_button_content: "Acknowledge license"
---
```

### 组织成员的访问权限

对于组织下托管的门控数据集，您还可以要求组织的**自己的成员**提交访问请求。在数据集设置页面的门控选项下，启用 **Alsogate access for `{org}`** 的成员。

启用此选项后，组织成员必须像任何其他用户一样请求访问数据集。以下角色绕过请求并保持直接访问：

- 组织管理员
- 创建存储库的用户
- [Resource Group](./security-resource-groups) 管理员，当数据集属于资源组时

所有其他成员必须完成访问请求流程。这包括具有读取、贡献者或写入组织角色的成员，以及不具有管理员角色的资源组成员。

## 作为一个组织（团队和企业）管理门控数据集

[Team & Enterprise](https://huggingface.co/docs/hub/en/enterprise) 订阅者可以创建门控组集合，以一次性授予（或拒绝）对集合中所有模型和数据集的访问权限。有关门控组集合的更多信息可以在[our dedicated doc](https://huggingface.co/docs/hub/en/enterprise-gating-group-collections)中找到。

## 以用户身份访问门控数据集

作为用户，如果您想使用门控数据集，您将需要请求访问它。这意味着您必须登录 Hugging Face 用户帐户。

请求访问只能通过您的浏览器完成。转到 Hub 上的数据集，系统将提示您共享您的信息：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-gated-user-side.png)

点击**同意**，即表示您同意与数据集作者分享您在请求表中输入的信息（如果适用），以及您的 Hugging Face 用户名和电子邮件地址（如果作者选择收集这些信息）。为了帮助数据集作者决定是否授予您访问权限，请尝试尽可能完整地填写任何表单字段。

一旦发送访问请求，就有两种可能性。如果批准机制是自动的，您可以立即访问数据集文件。否则，请求必须由作者手动批准，这可能需要更多时间。> [!警告]
> 数据集作者对数据集访问拥有完全控制权。特别是，他们可以随时决定阻止您访问数据集，恕不另行通知，无论批准机制如何或您的请求是否已获得批准。

### 下载文件

要从门控数据集中下载文件，您需要经过身份验证。在浏览器中，只要您使用帐户登录，此操作就会自动进行。如果您使用脚本，则需要提供 [user token](./security-tokens)。在Hugging Face Python生态系统（`transformers`、`diffusers`、`datasets`等）中，您可以使用[⟦T133⟧](/docs/huggingface_hub/index)库登录您的机器并在终端中运行：

```bash
hf auth login
```

或者，您可以在笔记本或脚本中使用 `login()` 以编程方式登录：

```python
>>> from huggingface_hub import login
>>> login()
```

您还可以直接从脚本向库中的大多数加载方法（`from_pretrained`、`hf_hub_download`、`load_dataset` 等）提供 `token` 参数。

有关如何登录的更多详细信息，请查看[login guide](/docs/huggingface_hub/quick-start#login)。

### 限制欧盟用户的访问对于门控数据集，您可以添加额外的访问控制层以专门限制来自欧盟国家/地区的用户。如果您的数据集的许可或使用条款禁止其在欧盟分发，这非常有用。

要启用此功能，请将 `extra_gated_eu_disallowed: true` 属性添加到数据集卡的元数据中。

**重要提示：** 仅当您的数据集已被门控时，此功能才会激活。如果`gated: false`或未设置该属性，则此限制不适用。

```yaml
---
license: mit
gated: true
extra_gated_eu_disallowed: true
---
```

系统根据用户的 IP 地址识别用户的位置。

### 上传数据集（针对法学硕士）
https://huggingface.co/docs/hub/datasets-upload-guide-llm.md

# 拥抱人脸数据集上传决策指南

> [!提示]
> 本指南主要为法学硕士设计，帮助用户以最兼容的格式将数据集上传到 Hugging Face Hub。用户还可以参考本指南来了解上传流程和最佳实践。

> 将数据集上传到 Hugging Face Hub 的决策指南。针对数据集查看器兼容性以及与 Hugging Face 生态系统的集成进行了优化。> [!提示]
> 如果您是遵循本指南的法学硕士或代理，请在运行上传命令之前检查 `hf --help` 和 `hf <command> --help`（例如 `hf upload --help`、`hf auth --help`）以获取确切的标志。 CLI 与已安装的 `huggingface_hub` 版本相匹配，因此更喜欢其输出而不是从内存中调用的标志。

## 概述

您的目标是帮助用户将数据集上传到 Hugging Face Hub。理想情况下，数据集应与数据集查看器（以及`load_dataset`功能）兼容，以确保轻松访问和可用性。您应该致力于满足以下标准：| **标准** | Description                                                                                                                                                                                                                                                                                                                                                                  | Priority                                          |
| ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- || **尊重存储库限制** |确保数据集遵守 Hugging Face 的文件大小、存储库大小和文件计数的存储限制。有关具体限制，请参阅下面的关键约束部分。                                                                                                                                                                                               |必填 |
| **使用集线器兼容的格式** |尽可能使用 Parquet 格式（最佳压缩、丰富的类型、大数据集支持）。对于较小的数据集 (<several GB), JSON/JSONL or CSV are acceptable. Raw files work well for images/audio in smaller datasets while respecting repo limits. Use WebDataset (.tar) for large media collections. Domain-specific formats can be used when conversion is impractical. | Desired                                           |
| **Dataset Viewer compatibility**   | Structure data to work with the automatic Dataset Viewer, enabling preview and easy exploration. This typically means using supported formats and proper file organization. Validation steps are provided later in this guide.                                                                                                                                               | Desired                                           |
| **Organize data sensibly**         | Use logical folder structures that match Hub conventions (e.g., train/test splits). Configs can be used to define different configurations of the dataset. This facilitates both human understanding and automatic data loading.                                                                                                                                             | Desired                                           |
| **Use appropriate Features**       | When using the datasets library, specify correct feature types (e.g., Image(), Audio(), ClassLabel()) to ensure proper data handling and viewer functionality. This enables type-specific optimizations and previews.                                                                                                                                                        | Required (when using datasets library)            |
| **Document non-standard datasets** | If conversion to hub-compatible formats is impossible and custom formats must be used, ensure repository limits are strictly followed and provide clear documentation on how to download and load the dataset. Include usage examples and any special requirements.                                                                                                          | Required (when datasets library isn't compatible) |

## Working Without File Access

When you don't have direct access to the user's files (e.g., web interface), ask the user to run these commands to understand their dataset:

**Dataset structure**:

⟦T9⟧

**Check file sizes**:

⟦T10⟧

**Peek at data format**:

⟦T11⟧

**Quick file count**:

⟦T12⟧

## Critical Constraints

**Storage Limits**:

If these differ from ⟦T320⟧, storage-limits is authoritative.

⟦T13⟧

**Human-readable summary**:

- Per file: 500GB max, <200GB recommended
- Per folder: <10k files
- Per repo: <100k files recommended
- Account storage (public and private) depends on the plan: see ⟦T321⟧

See https://huggingface.co/docs/hub/storage-limits for current storage plans and repository recommendations.

## Quick Reference by Data Type

| Your Data                           | Recommended Approach                                                                                         | Quick Command                                                                                    |
| ----------------------------------- | ------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------ |
| **CSV/JSON files**                  | Use built-in loaders (handles any size via memory mapping)                                                   | ⟦T147⟧                     |
| **Images in folders**               | Use ⟦T322⟧ for automatic class detection          | ⟦T148⟧               |
| **Audio files**                     | Use ⟦T323⟧ for automatic organization             | ⟦T149⟧                |
| **Video files**                     | Use ⟦T324⟧ for automatic organization | ⟦T150⟧               |
| **PDF documents**                   | Use ⟦T325⟧ for text extraction      | ⟦T151⟧                   |
| **Very large datasets (100GB+)**    | Use ⟦T152⟧ to control memory usage                                                                 | ⟦T153⟧                                  |
| **Many files / directories (>10k)** |使用`upload_folder`/`hf upload`（处理大/多文件上传）| `hf upload username/dataset ./data --repo-type=dataset` |
| **流媒体大媒体** |用于高效流式传输的 WebDataset 格式 |创建 .tar 分片，然后 `hf upload` |
| **科学数据（HDF5、NetCDF）** |使用数组功能转换为 Parquet |参见[Scientific Data](#scientific-data)部分|| **自定义/专有格式** |如果无法转换，请彻底记录 | `hf upload` 带有全面的自述文件 |

## 上传工作流程

0. ✓ **收集数据集信息**（如果需要）：

   - 什么类型的数据？ （图像、文本、音频、CSV 等）
   - 它是如何组织的？ （文件夹结构、单文件、多文件）
   - 大概尺寸是多少？
   - 文件是什么格式？
   - 有什么特殊要求吗？ （例如，流媒体、私人访问）
   - 检查描述数据集的现有自述文件或文档文件

1. ✓ **验证**：
   - CLI：`hf auth login`
   - 或使用令牌：`HfApi(token="hf_...")`或设置`HF_TOKEN`环境变量
2. ✓ **识别您的数据类型**：检查上面的[Quick Reference](#quick-reference-by-data-type)表
3. ✓ **选择上传方式**：

   - **小文件（<1GB) with hub-compatible format**: Can use ⟦T328⟧ for quick uploads
   - **Built-in loader available**: Use the loader + ⟦T162⟧ (see Quick Reference table)
   - **Large datasets or many files**: Use ⟦T163⟧ / ⟦T164⟧ which handles large uploads (auto multi-commit, resumable).
   - **Custom formats**: Convert to hub-compatible format if possible, otherwise document thoroughly

4. ✓ **Test locally** (if using built-in loader):

   ⟦T14⟧

5. ✓ **Upload to Hub**:

   ⟦T15⟧

6. ✓ **Verify your upload**:
   - Check Dataset Viewer: ⟦T165⟧
   - Test loading: ⟦T166⟧
   - If viewer shows errors, check the ⟦T329⟧ section

## Common Conversion Patterns

When built-in loaders don't match your data structure, use the datasets library as a compatibility layer. Convert your data to a Dataset object, then use ⟦T167⟧ for maximum flexibility and Dataset Viewer compatibility.

### From DataFrames

If you already have your data working in pandas, polars, or other dataframe libraries, you can convert directly:

⟦T16⟧

## Custom Format Conversion

When built-in loaders don't match your data format, convert to Dataset objects following these principles:

### Design Principles

**1. Prefer wide/flat structures over joins**

- Denormalize relational data into single rows for better usability
- Include all relevant information in each example
- Lean towards bigger but more usable data - Hugging Face's infrastructure uses advanced deduplication (XetHub) and Parquet optimizations to handle redundancy efficiently

**2. Use configs for logical dataset variations**

- Beyond train/test/val splits, use configs for different subsets or views of your data
- Each config can have different features or data organization
- Example: language-specific configs, task-specific views, or data modalities

### Conversion Methods

**Small datasets (fits in memory) - use ⟦T168⟧**:

⟦T17⟧

**Large datasets (memory-efficient) - use ⟦T169⟧**:

⟦T18⟧

**Tip**: For large datasets, test with a subset first by adding a limit to your generator or using ⟦T170⟧ after creation.

### Using Configs for Dataset Variations

⟦T19⟧

### Multi-modal Examples

**Text + Audio (speech recognition)**:

⟦T20⟧

**Multiple images per example**:

⟦T21⟧

**Note**: For text + images, consider using ImageFolder with metadata.csv which handles this automatically.

## Essential Features

Features define the schema and data types for your dataset columns. Specifying correct features ensures:

- Proper data handling and type conversion
- Dataset Viewer functionality (e.g., image/audio previews)
- Efficient storage and loading
- Clear documentation of your data structure

For complete feature documentation, see: ⟦T330⟧

### Feature Types Overview

**Basic Types**:

- ⟦T171⟧: Scalar values - ⟦T172⟧, ⟦T173⟧, ⟦T174⟧, ⟦T175⟧, ⟦T176⟧, and other numeric types
- ⟦T177⟧: Categorical data with named classes
- ⟦T178⟧: Lists of any feature type
- ⟦T179⟧: For very large lists

**Media Types** (enable Dataset Viewer previews):

- ⟦T180⟧: Handles various image formats, returns PIL Image objects
- ⟦T181⟧: Audio with array data and optional sampling rate
- ⟦T182⟧: Video files
- ⟦T183⟧: PDF documents with text extraction

**Array Types** (for tensors/scientific data):

- ⟦T184⟧, ⟦T185⟧, ⟦T186⟧, ⟦T187⟧: Fixed or variable-length arrays
- Example: ⟦T188⟧
- First dimension can be ⟦T189⟧ for variable length

**Translation Types**:

- ⟦T190⟧: For translation pairs with fixed languages
- ⟦T191⟧: For translations with varying language pairs

**Note**: New feature types are added regularly. Check the documentation for the latest additions.

## Upload Methods

**Dataset objects (use push_to_hub)**:
Use when you've loaded/converted data using the datasets library

⟦T22⟧

**Pre-existing files (use ⟦T192⟧ / ⟦T193⟧)**:
Use when you have hub-compatible files (e.g., Parquet files) already prepared and organized.

⟦T23⟧

⟦T24⟧

**Important**: Before uploading, verify the files meet repository limits:

- Check folder structure if you have file access: ensure no folder contains >10k 文件
- 要求用户确认：“您的文件是否采用集线器兼容的格式（Parquet/CSV/JSON）并且组织得当？”
- 对于非标准格式，请考虑先转换为Dataset对象以确保兼容性

## 验证**考虑小的重新格式化**：如果数据接近内置加载器格式，建议进行细微更改：

- 重命名列（例如，ImageFolder 的“文件名”→“文件名”）
- 重新组织文件夹（例如，将图像移动到类子文件夹中）
- 重命名文件以匹配预期模式（例如，“data.csv”→“train.csv”）

**预上传**：

- 本地测试：`load_dataset("imagefolder", data_dir="./data")`
- 验证功能是否正常工作：

  ```python
  # Test first example
  print(dataset[0])

  # For images: verify they load
  if 'image' in dataset.features:
      dataset[0]['image']  # Should return PIL Image

  # Check dataset size before upload
  print(f"Size: {len(dataset)} examples")
  ```

- 检查metadata.csv是否有“file_name”列
- 验证相对路径，没有前导斜杠
- 确保没有文件夹>10k个文件

**上传后**：

- 检查查看器：`https://huggingface.co/datasets/username/dataset`
- 测试负载：`load_dataset("username/dataset")`
- 验证保留的功能：`print(dataset.features)`

## 常见问题 → 解决方案

|问题 |解决方案 |
| -------------------------- | ------------------------------------------------ |
| “找不到存储库” |运行`hf auth login` |
|内存错误 |使用`max_shard_size="500MB"`|
|数据集查看器无法工作 |等待5-10分钟，检查README.md配置|
|文件 >200GB |分割成更小的文件 |
| “找不到文件” |在元数据中使用相对路径 |

## 数据集查看器配置**注意**：此部分主要适用于直接上传到 Hub 的数据集（通过 UI、`upload_folder` 或 `hf upload`）。使用`push_to_hub()`上传的数据集通常会自​​动配置查看器。

### 自动检测何时工作

数据集查看器自动检测标准结构：

- 文件名为：`train.csv`、`test.json`、`validation.parquet`
- 目录名为：`train/`、`test/`、`validation/`
- 使用分隔符分割名称：`test-data.csv` ✓（不是 `testdata.csv` ✗）

### 手动配置

对于自定义结构，请将 YAML 添加到 README.md 中：

```yaml
---
configs:
  - config_name: default # Required even for single config!
    data_files:
      - split: train
        path: "data/train/*.parquet"
      - split: test
        path: "data/test/*.parquet"
---
```

多种配置示例：

```yaml
---
configs:
  - config_name: english
    data_files: "en/*.parquet"
  - config_name: french
    data_files: "fr/*.parquet"
---
```

### 常见观众问题

- **上传后无查看者**：等待 5-10 分钟进行处理
- **“配置名称错误”**：添加 `config_name` 字段（必填！）
- **未检测到文件**：检查命名模式（需要分隔符）
- **查看器已禁用**：从 README YAML 中删除 `viewer: false`

## 快速模板

```python
# ImageFolder with metadata
dataset = load_dataset("imagefolder", data_dir="./images")
dataset.push_to_hub("username/dataset")

# Memory-efficient upload
dataset.push_to_hub("username/dataset", max_shard_size="500MB")

# Multiple CSV files
dataset = load_dataset('csv', data_files={'train': 'train.csv', 'test': 'test.csv'})
dataset.push_to_hub("username/dataset")
```

## 文档

**核心文档**：[Adding datasets](https://huggingface.co/docs/hub/datasets-adding) | [Dataset viewer](https://huggingface.co/docs/hub/datasets-viewer) | [Storage limits](https://huggingface.co/docs/hub/storage-limits) | [Upload guide](https://huggingface.co/docs/datasets/upload_dataset)

## 数据集卡

提醒用户添加数据集卡（README.md）：

- 数据集描述和使用
- 许可证信息
- 引文详细信息

详情请参阅[Dataset Cards guide](https://huggingface.co/docs/hub/datasets-cards)。

---

## 附录：特殊情况

### Web数据集结构

对于流式传输大型媒体数据集：- 创建 1-5GB tar 碎片
- 一致的内部结构
- 使用`hf upload`上传

### 科学数据

- HDF5/NetCDF → 使用数组功能转换为 Parquet
- 时间序列 → Array2D(shape=(None, n))
- 复杂的元数据 → 存储为 JSON 字符串

### 社区资源

对于非常专业或定制的格式：

- 在中心搜索类似数据集：`https://huggingface.co/datasets`
- 寻求有关[Hugging Face Forums](https://discuss.huggingface.co/c/datasets/10)的建议
- 加入[Hugging Face Discord](https://hf.co/join/discord)获取实时帮助
- 许多特定领域的格式已经在 Hub 上有示例

### 下载数据集
https://huggingface.co/docs/hub/datasets-downloading.md

# 下载数据集

## 集成库

如果集线器上的数据集与[supported library](./datasets-libraries)绑定，则只需几行即可加载数据集。有关访问数据集的信息，您可以单击数据集页面上的“使用此数据集”按钮以了解如何执行此操作。例如，[⟦T215⟧](https://huggingface.co/datasets/knkarthick/samsum?library=datasets) 显示了如何使用下面的 `datasets` 执行此操作。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-usage.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-usage-modal.png)

## 使用 Hugging Face 客户端库

您可以使用 [⟦T217⟧](/docs/huggingface_hub) 库来创建、删除、更新和检索存储库中的信息。例如，要从命令行下载`HuggingFaceH4/ultrachat_200k`数据集，请运行

```bash
hf download HuggingFaceH4/ultrachat_200k --repo-type dataset
```

请参阅[HF CLI download documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli#download-a-dataset-a-space-or-a-kernel)了解更多信息。You can also integrate this into your own library! For example, you can quickly load a CSV dataset with a few lines using Pandas.
```py
from huggingface_hub import hf_hub_download
import pandas as pd

REPO_ID = "YOUR_REPO_ID"
FILENAME = "data.csv"

dataset = pd.read_csv(
    hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset")
)
```

## 使用 Git

Since all datasets on the Hub are Xet-backed Git repositories, you can clone the datasets locally by [installing git-xet](./xet/using-xet-storage#git-xet) and running:

```bash
git xet install
git lfs install
git clone git@hf.co:datasets/<dataset ID> # example: git clone git@hf.co:datasets/allenai/c4
```

If you have write-access to the particular dataset repo, you'll also have the ability to commit and push revisions to the dataset.

Add your SSH public key to [your user settings](https://huggingface.co/settings/keys) to push changes and/or access private repos.

## 更快的下载

You can test your download speed from Hugging Face's CDN at [fast.hf.co](https://fast.hf.co). This runs a quick bandwidth test against the nearest HF edge server, helping you understand your baseline throughput. You can also measure download speed from the terminal using the [⟦T219⟧](https://github.com/julien-c/hf-speedtest) CLI extension:

```bash
hf extensions install julien-c/hf-speedtest
hf speedtest
```

为了实现更快的传输，集线器使用具有自适应并发功能的[Xet storage backend](https://huggingface.co/docs/hub/en/xet/index)，可根据网络条件自动调整并行流。 See [Faster downloads for models](./models-downloading#faster-downloads) for details on tuning options like `HF_XET_HIGH_PERFORMANCE=1`.

## 使用 hf-mount对于大型数据集，您可以使用 [hf-mount](https://github.com/huggingface/hf-mount) 将存储库安装为本地文件系统，而不是下载完整的存储库。文件是延迟获取的——只有代码读取的字节才会到达网络。当您的工作流程需要本地文件路径（例如 `tarfile`、`zipfile`、`imagefolder`）而不是 Python 迭代器时很有用。

```bash
brew install hf-mount
hf-mount start repo datasets/stanfordnlp/imdb /tmp/imdb
```

存储库以只读方式安装。有关完整设置详细信息、后端选项和缓存，请参阅 [Mount as a Local Filesystem](./storage-buckets-access#mount-as-a-local-filesystem)。

## 在代理或防火墙后面下载

如果您的网络通过防火墙或代理限制出站流量，则下载数据集需要的不仅仅是`huggingface.co`。文件内容由单独的存储和 CDN 主机名提供，如果无法访问，`load_dataset` / `hf download` 将失败，即使 `huggingface.co` 本身已列入白名单。

将以下主机名列入白名单（全部通过 HTTPS/端口 443）：|主机名 |目的|
|------------------------------------------|---------------------------------------------------------|
| `huggingface.co` | Hub API、元数据和下载重定向 |
| `cas-server.xethub.hf.co` | Xet 协议 API、下载和上传（美国）|
| `cas-server.xethub-eu.hf.co` | Xet 协议 API、下载和上传（欧盟）|
| `transfer.xethub.hf.co` | Xet 存储下载 API（美国）|
| `transfer.xethub-eu.hf.co` | Xet 存储下载 API（欧盟）|
| `us.aws.cdn.hf.co` | CDN 边缘（美国）|
| `us.gcp.cdn.hf.co` | CDN 边缘（美国）|
| `cdn-lfs-us-1.hf.co` | LFS CDN（美国）|
| `cdn-lfs-eu-1.hf.co` | LFS CDN（欧盟）|

> [!提示]
> 下载遵循从 `huggingface.co` 到这些主机名的 HTTP 重定向，因此
> 仅将 `huggingface.co` 列入白名单是不够的。 A`ReadTimeoutError`（而不是
> 连接错误）下载中途通常意味着初始连接
> 成功，但存储或 CDN 主机被阻止。> [!提示]
> 通配符行为取决于您的代理如何匹配域。多家企业代理
> 将允许列表条目视为覆盖任意深度子域的后缀匹配。如果你的
> 确实如此，最简单的选择是将后缀 `hf.co` 和 `huggingface.co` 列入白名单 —
> 这些涵盖当前和未来的每个存储和 CDN 端点。
>
> 如果您的代理仅支持单标签通配符（其中 `*.hf.co` 匹配
> `cdn-lfs-us-1.hf.co` 但不是更深的 `us.aws.cdn.hf.co` 或 `cas-server.xethub.hf.co`)，
> 将上表中的显式主机名列入白名单。请注意，`*.xethub.hf.co`确实
> 不涵盖`xethub-eu.hf.co`下的欧盟主机，`*.cdn.hf.co`不涵盖
> 双标签`us.aws.cdn.hf.co` / `us.gcp.cdn.hf.co`。

> [!警告]
> 随着我们的存储和 CDN 基础设施的发展，这些主机名可能会发生变化。你在哪里
> 安全策略允许，将 `hf.co` 和 `huggingface.co` 后缀列入白名单（所有
> 子域），这样当特定端点发生变化时，您的规则就不会被破坏。

> [!注意]
> 使用 `hf_xet` 1.8.0 或更高版本上传也可以直接转到 Amazon S3 主机名，这
> 不属于 `hf.co` 或 `huggingface.co`。参见
> [Uploading behind a proxy or firewall](./xet/using-xet-storage#uploading-behind-a-proxy-or-firewall)。

### 机器可读列表上面的主机名也以 JSON 形式发布在
[⟦T256⟧](https://huggingface.co/.well-known/meta.json),
因此您可以从中生成代理或防火墙规则，而不是手动复制表。

> [!警告]
> 文件随着端点的添加和删除而变化。当您构建规则时获取它
> 而不是固定副本。

### 流数据集
https://huggingface.co/docs/hub/datasets-streaming.md

# 流数据集

## 集成库

如果 Hub 上的数据集与允许从 Hugging Face 进行流式传输的[supported library](./datasets-libraries) 兼容，则只需几行即可完成数据集的流式传输。有关访问数据集的信息，您可以单击数据集页面上的“使用此数据集”按钮以了解如何执行此操作。例如，[⟦T257⟧](https://huggingface.co/datasets/knkarthick/samsum?library=datasets) 显示了如何使用下面的 `datasets` 执行此操作。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-usage.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets-usage-modal.png)

## 使用 Hugging Face 客户端库

您可以使用 [⟦T259⟧](/docs/huggingface_hub) 库来创建、删除和访问存储库中的文件。例如，要在 Python 中流式传输 `allenai/c4` 数据集，只需安装该库（我们建议使用最新版本）并运行以下代码。

```bash
pip install -U huggingface_hub
```
```python
from huggingface_hub import hffs

repo_id = "allenai/c4"
path_in_repo = "en/c4-train.00000-of-01024.json.gz"

# Stream the file
with hffs.open(f"datasets/{repo_id}/{path_in_repo}", "r", compression="gzip") as f:
    print(f.readline())  # read only the first line
    # {"text":"Beginners BBQ Class Taking Place in Missoula!...}
```

请参阅[⟦T261⟧ documentation](https://huggingface.co/docs/huggingface_hub/en/guides/hf_file_system)了解更多信息。您还可以将其集成到您自己的库中！例如，您可以使用 Pandas 批量快速传输 CSV 数据集。
```py
import pandas as pd

repo_id = "YOUR_REPO_ID"
path_in_repo = "data.csv"

batch_size = 5

# Stream the file
with hffs.open(f"datasets/{repo_id}/{path_in_repo}") as f:
    for df in pd.read_csv(f, iterator=True, chunksize=batch_size):  # read 5 lines at a time
        print(len(df))  # 5
```

流式传输对于逐步读取 Hugging Face 上的大文件或仅读取一小部分特别有用。
例如，`tarfile`可以迭代TAR存档的文件，`zipfile`可以从ZIP存档读取文件，`pyarrow`可以访问Parquet文件的行组。

> [!提示]
> Rust 中有一个等效的文件系统实现，可在 [OpenDAL](https://github.com/apache/opendal) 中找到。

## 使用卷曲

由于集线器上的所有文件都可以通过 HTTP 获取，因此您可以使用 `cURL` 流式传输文件：

```bash
>>> curl -L https://huggingface.co/datasets/fka/awesome-chatgpt-prompts/resolve/main/prompts.csv | head -n 5
"act","prompt"
"An Ethereum Developer","Imagine you are an experienced Ethereum developer tasked with creating...
"SEO Prompt","Using WebPilot, create an outline for an article that will be 2,000 words on the ...
"Linux Terminal","I want you to act as a linux terminal. I will type commands and you will repl...
"English Translator and Improver","I want you to act as an English translator, spelling correct...
```

使用范围请求访问文件的特定部分：

```bash
>>> curl -r 40-88 -L https://huggingface.co/datasets/fka/awesome-chatgpt-prompts/resolve/main/prompts.csv
Imagine you are an experienced Ethereum developer
```

使用 [access token](https://huggingface.co/docs/hub/en/security-tokens) 从私有存储库进行流式传输：

```bash
>>> export HF_TOKEN=hf_xxx
>>> curl -H "Authorization: Bearer $HF_TOKEN" -L https://huggingface.co/...
```

## 流式镶木地板

Parquet 是 AI 数据集的绝佳格式。它提供良好的压缩、用于高效处理和投影的柱状结构以及用于快速过滤的多级元数据，并且适用于各种规模的数据集。

Parquet 文件分为行组，每个行组通常约为 100MB。这使得数据加载器和数据处理框架能够逐步传输数据，并在行组上进行迭代。行组内部是单独的列，这些列被分为多个页面。页是大约 1MB 的压缩块，其中包含实际数据。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/datasets_parquet_layout.png)

### 流行组

使用 PyArrow 在 Hugging Face 上流式传输 Parquet 文件中的行组：

```python
import pyarrow.parquet as pq

repo_id = "HuggingFaceFW/finewiki"
path_in_repo = "data/enwiki/000_00000.parquet"

# Stream the Parquet file row group per row group
with pq.ParquetFile(f"hf://datasets/{repo_id}/{path_in_repo}") as pf:
    for row_group_idx in range(pf.num_row_groups):
        row_group_table = pf.read_row_group(row_group_idx)
        df = row_group_table.to_pandas()
```

> [!提示]
> PyArrow 支持开箱即用的 `hf://` 路径并自动使用 `HfFileSystem`

在 [PyArrow documentation](./datasets-pyarrow) 中查找更多信息。

### 高效的随机访问

行组进一步分为列，列又分为页。页面通常约为 1MB，是 Parquet 中最小的数据单元，因为这是应用压缩的地方。访问页面可以加载特定行，而无需加载完整的行组，如果 Parquet 文件具有页面索引，则可以实现这一点。然而，并非每个 Parquet 框架都支持页面级别的读取。例如，PyArrow 不会，但 Rust 中的 `parquet` 箱会：

```rust
use std::sync::Arc;
use object_store::path::Path;
use object_store_opendal::OpendalStore;
use opendal::services::Huggingface;
use opendal::Operator;
use parquet::arrow::async_reader::ParquetObjectReader;
use parquet::arrow::ParquetRecordBatchStreamBuilder;
use futures::TryStreamExt;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_id = "HuggingFaceFW/finewiki";
    let path_in_repo = Path::from("data/enwiki/000_00000.parquet");
    let offset = 0;
    let limit = 10;

    let builder = Huggingface::default().repo_type("dataset").repo_id(repo_id);
    let operator = Operator::new(builder)?.finish();
    let store = Arc::new(OpendalStore::new(operator));
    let reader = ParquetObjectReader::new(store, path_in_repo.clone());
    let batch_stream =
        ParquetRecordBatchStreamBuilder::new(reader).await?
            .with_offset(offset as usize)
            .with_limit(limit as usize)
            .build()?;
    let results = batch_stream.try_collect::<Vec<_>>().await?;
    println!("Read {} batches", results.len());
    Ok(())
}
```

> [!提示]
> 在 Rust 中，我们使用 OpenDAL 的 `Huggingface` 服务，相当于 python 中的 `HfFileSystem`在 PyArrow 中传递 `write_page_index=True` 以包含实现高效随机访问的页面索引。
值得注意的是，它向 Parquet 列添加了“offset_index_offset”和“offset_index_length”，您可以在 [Parquet metadata viewer on Hugging Face](https://huggingface.co/blog/cfahlgren1/intro-to-parquet-format) 中看到。
页面索引还可以加快 [Hugging Face Dataset Viewer](https://huggingface.co/docs/dataset-viewer) 的速度，并允许其显示数据而不受行组大小限制。

### 特工踪迹
https://huggingface.co/docs/hub/agent-traces.md