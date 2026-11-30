<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 访问基准排行榜数据

Hub 上的[Benchmark datasets](./eval-results#benchmark-datasets) 包含按评估分数排名的排行榜模型。您可以通过编程方式访问这些数据，以在其基础上进行分析、构建仪表板或工具。

## 发现官方基准

使用`huggingface_hub`查找所有官方基准数据集：

```python
from huggingface_hub import HfApi

api = HfApi()
for ds in api.list_datasets(benchmark=True):
    print(ds.id)
```

或者直接通过 REST API（对于代理和脚本编写很有用）：

```
GET https://huggingface.co/api/datasets?filter=benchmark:official
```

## 获取排行榜排名

排行榜 API 返回基准数据集的排名模型分数：

```
GET https://huggingface.co/api/datasets/{dataset_id}/leaderboard
```

使用 [⟦T17⟧](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.get_dataset_leaderboard) 获取排序模型分数作为键入的 [⟦T18⟧](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.DatasetLeaderboardEntry) 对象：

```python
from huggingface_hub import HfApi

api = HfApi()
leaderboard = api.get_dataset_leaderboard("SWE-bench/SWE-bench_Verified")

for entry in leaderboard[:5]:
    print(f"#{entry.rank} {entry.model_id}: {entry.value}")
```

> [!提示]
> `huggingface_hub` 默认使用您缓存的令牌。对于门控基准数据集，请确保您已登录 (`hf auth login`) 或显式传递令牌：
> ```python
> leaderboard = api.get_dataset_leaderboard("gated/benchmark", token="hf_...")
> ```

> [!提示]
> 卷曲一行以快速访问（对于代理和脚本编写很有用）：
> ```bash
> curl https://huggingface.co/api/datasets/cais/hle/leaderboard \
>   --header "Authorization: Bearer $(cat ~/.cache/huggingface/token)" | jq .
> ```

### 响应字段

每个[⟦T21⟧](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.DatasetLeaderboardEntry)包含：|领域 |描述 |
|---|---|
| `rank` |排行榜上的位置 |
| `model_id` |完整型号 ID（例如 `Qwen/Qwen3.5-397B-A17B`）|
| `value` |基准分数 |
| `verified` |结果是否经过独立验证 |
| `author` | [⟦T28⟧](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.User) 或 [⟦T29⟧](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.Organization) 对象 |
| `source` |结果从哪里提交（模型卡、外部等）|
| `filename` |评估结果 YAML 文件的路径（例如 `.eval_results/swe_bench_verified.yaml`）|
| `pull_request` |基准数据集存储库上提交的 PR 编号 |
| `notes` |与条目相关的可选注释 |

## 预先聚合的多基准数据集

如果您希望在单个文件中获得多个基准测试的分数，[⟦T35⟧](https://huggingface.co/datasets/OpenEvals/leaderboard-data) 数据集会将官方基准测试的分数汇总到一个 Parquet 文件中：

您可以使用 `hf://` 路径直接使用 [pandas](./datasets-pandas) 加载它：

```python
import pandas as pd

df = pd.read_parquet(
    "hf://datasets/OpenEvals/leaderboard-data/data/train-00000-of-00001.parquet"
)
print(df[["model_name", "provider", "aime2026_score", "mmluPro_score"]].head())
```

这是无需调用多个 API 端点即可获取交叉基准视图的最快方法。

## 丰富模型元数据

使用 `huggingface_hub` 通过发布日期、参数计数和其他元数据来丰富排行榜数据：

```python
from huggingface_hub import HfApi

api = HfApi()
info = api.model_info("Qwen/Qwen3.5-397B-A17B")

print(f"Released: {info.created_at}")
print(f"Parameters: {info.safetensors.total / 1e9:.1f}B" if info.safetensors else "")
```

## 以模型为中心的视图：每个模型的评估结果排行榜 API 提供了一种以数据集为中心的视图（所有模型都基于一个基准）。相反，单个模型的所有基准分数 - 使用 `model_info` 和 `expand=["evalResults"]`：

```python
from huggingface_hub import HfApi

api = HfApi()
info = api.model_info("Qwen/Qwen3.5-397B-A17B", expand=["evalResults"])

for result in info.eval_results:
    print(f"{result.dataset_id}: {result.value}")
```

这将返回从模型的 `.eval_results/` 文件解析的 [⟦T40⟧](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.EvalResultEntry) 对象。

## 示例：基于排行榜数据构建

[Benchmark Leaderboard Race](https://huggingface.co/spaces/davanstrien/benchmark-race) Space 结合了这些数据源，创建了模型排名如何随时间演变的动画可视化。您可以在此数据的基础上构建自己的分析和可视化 - 有关完整示例，请参阅 [source code](https://huggingface.co/spaces/davanstrien/benchmark-race/tree/main)。

## 在网页中嵌入排行榜

您可以使用 iframe 将基准数据集的排行榜直接嵌入到您自己的网页中。

要使用的 URL 为 `https://huggingface.co/datasets/<namespace>/<dataset-name>/embed/leaderboard`，其中 `<namespace>` 是基准数据集的所有者（用户或组织），`<dataset-name>` 是数据集的名称。

```html
<iframe
  src="https://huggingface.co/datasets/cais/hle/embed/leaderboard"
  frameborder="0"
  width="100%"
  height="560px"
></iframe>
```

### 参数

您可以通过在 iframe URL 中传递查询参数来配置嵌入式排行榜：|参数|描述 |
|---|---|
| `leaderboard_task_id` |要显示的任务 ID，如基准测试的 `eval.yaml` 中所定义（例如 `gpqa_diamond`）。默认为第一个任务。 |
| `eval_result` |要在排行榜上突出显示的型号 ID（例如 `meta-llama/Llama-3.1-8B`）。 |
| `leaderboard_max_params` |按最大参数计数过滤行。接受以下值之一：`1B`、`3B`、`6B`、`12B`、`32B`、`128B` 或 `500B`。 |
| `leaderboard_is_expanded` |设置为 `true` 可使排行榜完全展开而不是折叠。 |

例如，要嵌入 HLE 排行榜，并展开表格并突出显示特定模型：

```html
<iframe
  src="https://huggingface.co/datasets/cais/hle/embed/leaderboard?leaderboard_is_expanded=true&eval_result=meta-llama/Llama-3.1-8B"
  frameborder="0"
  width="100%"
  height="560px"
></iframe>
```

嵌入仅适用于有评估结果的[official benchmark datasets](./eval-results#benchmark-datasets)。

## 相关

- [Eval Results](./eval-results) — 如何提交评估结果并注册基准
- [Official Benchmark Datasets](https://huggingface.co/datasets?benchmark=benchmark:official&sort=trending) — 浏览所有官方基准测试

### 门控模型
https://huggingface.co/docs/hub/models-gate.md

# 门控模型为了更好地控制模型的使用方式，中心允许模型作者为其模型启用**访问请求**。启用后，用户必须提交访问请求才能访问模型文件，该模型文件将与模型作者共享其 Hugging Face 信息（用户名和电子邮件地址），除非作者选择不收集这些信息。模型作者还可以添加自定义字段。启用访问请求的模型称为**门控模型**。访问请求始终授予个人用户而不是整个组织。门控模型的一个常见用例是在更广泛的发布之前提供对早期研究模型的访问。

## 作为模型作者管理门控模型

要启用访问请求，请转至模型设置页面。默认情况下，模型没有门控。单击右上角的“**启用访问请求**”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gated-disabled.png)

默认情况下，当用户请求时，会自动授予对模型的访问权限。这称为**自动批准**。在此模式下，任何用户在与您共享个人信息后都可以访问您的模型。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gated-enabled.png)如果您想手动批准哪些用户可以访问您的模型，则必须将其设置为**手动批准**。在这种情况下，您会注意到更多选项：
- **添加访问权限**允许您搜索用户并授予他们访问权限，即使他们没有请求。
- **通知频率**可让您配置在新用户请求访问时何时收到通知。可以设置为每天一次或实时一次。默认情况下，电子邮件会发送到您的主要电子邮件地址。对于组织下托管的模型，电子邮件默认发送给组织的前 5 位管理员。在这两种情况下（用户或组织），您都可以在 **通知电子邮件** 字段中设置不同的电子邮件地址。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gated-manual-approval.png)

### 审查访问请求

启用访问请求后，您可以完全控制谁可以访问您的模型，无论审批模式是手动还是自动。您可以从 UI 或通过 API 查看和管理请求。

#### 从用户界面您可以通过单击 **查看访问请求** 按钮，从其设置页面查看谁有权访问您的门控模型。这将打开一个包含 3 个用户列表的模式：
- **待处理**：等待批准访问您的模型的用户列表。除非您选择了**手动批准**，否则此列表为空。您可以**接受**或**拒绝**该需求。如果请求被拒绝，用户将无法访问您的模型，也无法再次请求访问。
- **已接受**：有权访问您的模型的用户的完整列表。您可以随时选择**拒绝**任何用户的访问，无论审批模式是手动还是自动。您还可以**取消**批准，这会将用户移至*待处理*列表。
- **拒绝**：您手动拒绝的用户列表。这些用户无法访问您的模型。如果他们访问您的模型存储库，他们将看到一条消息 *您访问此存储库的请求已被存储库作者拒绝*。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gated-enabled-pending-users.png)

#### 通过 API

您可以使用 API 自动批准访问请求。您必须通过 `token` 和 `write` 访问门控存储库。要生成令牌，请转到[your user settings](https://huggingface.co/settings/tokens)。|方法|统一资源定位符 |描述 |标题 |有效载荷
| ------ | --- | ----------- | -------- | -------- |
| `GET` | [⟦T63⟧](https://huggingface.co/spaces/huggingface/openapi#tag/models/GET/api/models/{namespace}/{repo}/user-access-request/{status}) |列出具有给定 `status` 的请求：`pending`、`accepted`、`rejected` 或 `reset`。每个请求都有一个 `requestId`，如果收集了用户名，则有一个 `user`。 | `{"authorization": "Bearer $token"}` | |
| `POST` | [⟦T73⟧](https://huggingface.co/spaces/huggingface/openapi#tag/models/POST/api/models/{namespace}/{repo}/user-access-request/handle) |将给定访问请求的状态更改为`status`。 | `{"authorization": "Bearer $token"}` | `{"status": "accepted"/"rejected"/"pending"/"reset", "user": "username" (or "requestId": "request id"), "rejectionReason": "Optional rejection reason that will be visible to the user (max 200 characters).", "resetReason": "Optional reset reason that will be included in the email sent to the user (max 200 characters)."}` |
| `POST` | [⟦T78⟧](https://huggingface.co/spaces/huggingface/openapi#tag/models/POST/api/models/{namespace}/{repo}/user-access-request/grant) |允许特定用户访问您的存储库。 | `{"authorization":  "Bearer $token"}` | `{"user": "username"} ` |

上述 HTTP 端点的基本 URL 是 `https://huggingface.co`。

将请求设置为`reset`会撤销之前的决定并要求用户重新开始：他们失去对模型的访问权限，收到一封电子邮件，通知他们其请求已重置（包括可选的`resetReason`），并提示他们同意限制条款并在下次访问模型页面时提交新请求。这与 `pending` 不同，`pending` 保持现有请求不变，只是将其放回到审核队列中，也不同于 `rejected`，后者阻止用户再次请求访问。**新！** 我们的 Python 客户端 `huggingface_hub` 现已正式支持这些端点。使用 [⟦T87⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.list_pending_access_requests)、[⟦T88⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.list_accepted_access_requests) 和 [⟦T89⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.list_rejected_access_requests) 列出对您的模型的访问请求。您还可以使用 [⟦T90⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.accept_access_request)、[⟦T91⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request)、[⟦T92⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.reject_access_request) 接受、取消和拒绝访问请求。最后，您可以使用 [⟦T93⟧](https://huggingface.co/docs/huggingface_hub/main/en/package_reference/hf_api#huggingface_hub.HfApi.grant_access) 向用户授予访问权限。

### 下载访问报告

您可以使用 **下载用户访问报告** 按钮下载门控模型的所有访问请求的报告。单击它可下载包含用户列表的 json 文件。对于每个条目，您拥有：
- **requestId**：请求的id。
- **用户**：用户 ID。示例：*julien-c*。
- **全名**：集线器上用户的名称。示例：*朱利安·肖蒙*。
- **状态**：请求的状态。 `"pending"`、`"accepted"`、`"rejected"` 或 `"reset"`。
- **电子邮件**：用户的电子邮件。
- **时间**：用户最初发出请求时的日期时间。
- **reviewedAt**：请求被接受或拒绝的日期时间。未设置待处理请求。

> [!提示]
> 仅当您在提出请求时选择 [collect them](#choose-which-profile-data-hugging-face-shares-with-you) 时，`user`、`fullname` 和 `email` 才会出现。请求始终可以通过其 `requestId` 进行识别。

### 选择 Hugging Face 与您分享的个人资料数据默认情况下，Hugging Face 会与您共享请求者的用户名和主要电子邮件地址。您有责任处理任何个人身份信息 (PII)，并根据适用法律披露您如何处理这些信息（例如通过链接到您自己的隐私政策）。您可以在模型设置页面的门控选项中更改此设置：

- **收集用户名**：未选中时，您将不会收到请求者的 Hugging Face 用户名、全名和头像。请求会与请求 ID 一起列出，并且可以像任何其他请求一样接受或拒绝。
- **收集电子邮件**：收集请求者的拥抱脸的个人资料电子邮件。需要**收集用户名**。

您仍然会收到 [custom form fields](#customize-requested-information) 的答案，因此您可以在那里询问您需要的任何联系方式。这些设置仅适用于新请求：现有请求保留发出时的设置。

对于 [Gating Group Collection](./enterprise-gating-group-collections) 中的型号，这些选项是在集合上配置的。

### 自定义请求的信息默认情况下，登陆您的门控模型的用户将被要求通过单击“**同意并发送请求访问存储库**”按钮来分享他们的 Hugging Face 信息（电子邮件和用户名，除非您[disabled their collection](#choose-which-profile-data-hugging-face-shares-with-you)）。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gated-user-side.png)

如果您想收集更多的用户信息，您可以配置其他字段。可以从“**设置**”选项卡访问此信息。为此，请将 `extra_gated_fields` 属性添加到包含键/值对列表的 [model card metadata](./model-cards#model-card-metadata) 中。 *key* 是字段的名称，*value* 是其类型或具有 `type` 字段的对象。字段类型列表为：

- `text`：单行文本字段。
- `checkbox`：复选框字段。
- `date_picker`：日期选择器字段。
- `country`：国家/地区下拉菜单。国家列表基于[ISO 3166-1 alpha-2](https://en.wikipedia.org/wiki/ISO_3166-1_alpha-2)标准。
- `select`：带有选项列表的下拉菜单。选项列表在 `options` 字段中定义。示例：`options: ["option 1", "option 2", {label: "option3", value: "opt3"}]`。

最后，您还可以使用 `extra_gated_prompt` 额外字段个性化向用户显示的消息。

以下是定制请求表的示例，其中要求用户提供其公司名称和国家/地区，并确认该模型仅供非商业用途。

```yaml
---
extra_gated_prompt: "You agree to not use the model to conduct experiments that cause harm to human subjects."
extra_gated_fields:
  Company: text
  Country: country
  Specific date: date_picker
  I want to use this model for:
    type: select
    options: 
      - Research
      - Education
      - label: Other
        value: other
  I agree to use this model for non-commercial use ONLY: checkbox
---
```在某些情况下，您可能还想修改门标题、描述和按钮中的默认文本。对于这些用例，您可以像这样修改 `extra_gated_heading`、`extra_gated_description` 和 `extra_gated_button_content`：

```yaml
---
extra_gated_heading: "Acknowledge license to accept the repository"
extra_gated_description: "Our team may take 2-3 days to process your request"
extra_gated_button_content: "Acknowledge license"
---
```

### 以编程方式管理访问请求的示例用例

以下是我们在社区中看到的一些以编程方式管理门控存储库访问请求的有趣用例。
提醒一下，模型存储库需要设置为手动批准，否则用户会自动访问它。程序化管理的可能用例包括：
- 如果您有高级用户请求筛选要求（高级合规性要求等）或者您希望在中心之外处理用户请求。
    - 一个例子是 Meta 的 [Llama 2](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf) 初始版本，用户必须在 Meta 网站上请求访问权限。
    - 您可以在访问流程中询问用户的 HF 用户名，然后使用脚本根据您的一组条件以编程方式接受 Hub 上的用户请求。
- 如果您想根据完成支付流程来限制对模型的访问（请注意，实际支付流程发生在中心之外）。
    - 这是来自 TrelisResearch 的使用此用例的 [example repo](https://huggingface.co/Trelis/openchat_3.5-function-calling-v3)。
   - [@RonanMcGovern](https://huggingface.co/RonanMcGovern) 发布了 [video about the flow](https://www.youtube.com/watch?v=2OT2SI5auQU) 以及有关如何实施它的提示。

### 组织成员的访问权限

对于组织下托管的门控模型，您还可以要求组织的**自己的成员**提交访问请求。在模型设置页面的门控选项下，启用 **Alsogate access for `{org}`** 的成员。启用此选项后，组织成员必须像任何其他用户一样请求访问模型。以下角色绕过请求并保持直接访问：

- 组织管理员
- 创建存储库的用户
- [Resource Group](./security-resource-groups) 管理员，当模型属于资源组时

所有其他成员必须完成访问请求流程。这包括具有读取、贡献者或写入组织角色的成员，以及不具有管理员角色的资源组成员。

## 作为一个组织（团队和企业）管理门控模型

[Team & Enterprise](https://huggingface.co/docs/hub/en/enterprise) 订阅者可以创建门控组集合，以一次性授予（或拒绝）对集合中所有模型和数据集的访问权限。

有关门控组集合的更多信息，请参阅[our dedicated doc](https://huggingface.co/docs/hub/en/enterprise-gating-group-collections)。

## 作为用户访问门控模型

作为用户，如果您想使用门控模型，您将需要请求访问它。这意味着您必须登录 Hugging Face 用户帐户。

请求访问只能通过您的浏览器完成。转到 Hub 上的模型，系统将提示您共享您的信息：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gated-user-side.png)点击**同意**，即表示您同意与模型作者分享您在请求表中输入的信息（如果适用），以及您的 Hugging Face 用户名和电子邮件地址（如果作者选择收集这些信息）。为了帮助模型作者决定是否授予您访问权限，请尝试尽可能完整地填写任何表单字段。

一旦发送访问请求，就有两种可能性。如果批准机制是自动的，您可以立即访问模型文件。否则，请求必须由作者手动批准，这可能需要更多时间。 

> [!警告]
> 模型作者可以完全控制模型访问。特别是，他们可以随时决定阻止您访问模型，恕不另行通知，无论批准机制如何或您的请求是否已获得批准。

### 下载文件要从门控模型下载文件，您需要经过身份验证。在浏览器中，只要您使用帐户登录，此操作就会自动进行。如果您使用脚本，则需要提供[user token](./security-tokens)。在Hugging Face Python生态系统（`transformers`、`diffusers`、`datasets`等）中，您可以使用[⟦T119⟧](https://huggingface.co/docs/huggingface_hub/index)库登录您的机器并在终端中运行：

```bash
hf auth login
```

或者，您可以在笔记本或脚本中使用 `login()` 以编程方式登录：

```python
>>> from huggingface_hub import login
>>> login()
```

您还可以直接从脚本向库中的大多数加载方法（`from_pretrained`、`hf_hub_download`、`load_dataset` 等）提供 `token` 参数。

有关如何登录的更多详细信息，请查看[login guide](https://huggingface.co/docs/huggingface_hub/quick-start#login)。

### 限制欧盟用户的访问

对于门控模型，您可以添加额外的访问控制层以专门限制来自欧盟国家/地区的用户。如果您的模型的许可证或使用条款禁止其在欧盟分发，这非常有用。

要启用此功能，请将 `extra_gated_eu_disallowed: true` 属性添加到模型卡的元数据中。

**重要提示：** 仅当您的模型已被门控时，此功能才会激活。如果`gated: false`或未设置该属性，则此限制不适用。

```yaml
---
license: mit
gated: true
extra_gated_eu_disallowed: true
---
```系统根据用户的 IP 地址识别用户的位置。

### 预发布模型页面
https://huggingface.co/docs/hub/models-release-announcements.md