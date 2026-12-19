<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 下载分析

下载分析为组织提供了 Hugging Face 使用情况的带宽级别视图：正在下载多少数据以及由谁下载。

![screenshot of the organization Downloads settings page, showing daily egress usage and the per-member breakdown](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/download-analytics.png)

## 访问下载分析

组织管理员可以在组织的下载设置页面`https://huggingface.co/organizations/[organizationIdentifier]/settings/downloads`找到下载分析。个人用户可以在`https://huggingface.co/settings/downloads`查看自己的使用情况。

## 出口概览

该页面显示每日出站流量（下载带宽）图表，以及过去 30 天内的总出站流量与计划包含的出站流量限额的比较。仅统计经过 Hugging Face CDN 的流量。

您的出口限额会计算下载的字节数。单独的 [Hub rate limits](./rate-limits) 限制您在五分钟窗口内可以发出的请求数量，包括 API 调用和解析文件的请求。

## 每个成员的详细信息

对于组织的每个成员，细分显示：

- 下载的总数据量（以字节为单位）
- 最后一次下载的日期

这使管理员能够快速了解谁在推动整个组织的带宽使用，一目了然。

## 数据范围

下载分析报告每个成员的总带宽；它不记录下载了哪些特定存储库、修订版或文件。如果您发布自己的模型或数据集并希望了解这些存储库的每个存储库下载计数，请参阅[Publisher Analytics](./publisher-analytics)。

有关集线器下载流量的全局视图，请参阅 [live CDN map](https://hf.co/cdn)。

## 数据可用性和保留

CDN 使用计量保留 90 天。

### 速率限制
https://huggingface.co/docs/hub/rate-limits.md

# 集线器速率限制

为了保护我们平台的完整性并确保尽可能多的 AI 社区成员可用，我们对向 Hugging Face Hub 发出的所有请求实施速率限制。

我们为不同类别的请求定义不同的速率限制。我们区分三个主要的桶：- **集线器 API**
  - 例如模型或数据集搜索、存储库创建、用户管理等。属于此存储桶的所有端点都记录在[Hub API Endpoints](./api)中。
- **解析器**
  - 它们都是路径中包含 `/resolve/` 段的 URL，这些 URL 提供来自 Hub 的用户生成的内容。具体来说，这些是由开源库（transformers、datasets、vLLM、llama.cpp 等）或 AI 应用程序（LM Studio、Jan、ollama 等）构建的 URL，用于从 HF 下载模型/数据集文件。
  - 具体来说，这是我们的 OpenAPI 规范中记录的 ["Resolve a file" endpoint](https://huggingface-openapi.hf.space/#tag/models/get/apiresolve-cachemodelsnamespacereporevpath)。
  - 解决请求被社区大量使用，由于我们优化了基础设施以最大效率地为他们服务，因此解析器的速率限制是最高的。
- **页面**
  - 我们在 Huggingface.co 上托管的所有网页。
  - 通常 Web 浏览请求是由人类发出的，因此速率限制不需要与上述编程端点一样高。

> [!提示]
> 所有值均在 5 分钟窗口内定义，从应用程序或开发人员的角度来看，这允许一定程度的“突发”。如果您、您的组织或您的应用程序需要更高的速率限制，我们鼓励您将帐户升级到 PRO、Team 或 Enterprise。我们优先考虑来自 PRO、团队和企业客户的支持请求 - 请参阅[Rate limit Tiers](#rate-limit-tiers) 中的内置限制。

## 计费仪表板

您可以随时在您（或您的组织）的计费页面上检查速率限制状态：https://huggingface.co/settings/billing

![dashboard for rate limits](https://cdn-uploads.huggingface.co/production/uploads/5dd96eb166059660ed1ee413/0pzQQyuVG3c9tWjCqrX9Y.png)

在右侧，您将看到三个仪表，每个仪表代表一桶请求。

每个存储桶显示当前（过去 5 分钟）请求的数量，以及基于您的用户帐户或组织计划允许的请求数量。

每当您在过去 5 分钟内超过限制（视图实时更新），该条就会变成红色。

注意：您可以使用上下文切换器在您的用户帐户和组织之间轻松切换。

## HTTP 标头

每当您或您的组织达到速率限制时，您都会收到 **429** `Too Many Requests` HTTP 错误。

我们实现了标题为“HTTP 的 RateLimit HTTP 标头字段”的 [IETF draft (Version 9)](https://datatracker.ietf.org/doc/draft-ietf-httpapi-ratelimit-headers/) 中描述的机制（也称为 `draft-ietf-httpapi-ratelimit-headers`）。目标是定义标准化的 HTTP 标头，服务器可以使用这些标头来通告配额/速率限制策略并向客户端传达当前使用/限制，以便它们避免受到限制。

准确地说，我们实现了以下标头：

|标题 |目的/意义|
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **`RateLimit`** |当前窗口允许的总速率限制。 “您可以执行多少（此类）请求。”                      |
| **`RateLimit-Policy`** |本身带有速率限制策略（例如“每 5 分钟 100 个请求”）。内容丰富；显示客户受哪些政策约束。 |

一组例子如下：|标题 |示例|
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| **`RateLimit`** | `"api\|pages\|resolvers";r=[remaining];t=[seconds remaining until reset]` |
| **`RateLimit-Policy`** | `"fixed window";"api\|\pages\|resolvers";q=[total allowed for window];w=[window duration in seconds]` |

## 速率限制等级

以下是基于您的计划的当前费率限制（25 年 9 月）：

|计划|应用程序接口 |旋转变压器|页数 |
| ---------------------------------------------------------------------------------- | -------- | ---------| ------ |
|匿名用户（每个 IP 地址）|第 500 章3,000 \* | | 3,000 100 \* | 100
|免费用户| 1,000 \* | | 1,000 5,000 \* | | 5,000第200章
|专业用户| 2,500 | 2,500 12,000 | 400 |
|团队组织| 3,000 | 20,000 | 400 ||企业组织| 6,000 | 50,000 | 600 |
|企业+组织| 10,000 | 100,000 | 1,000 |
|启用“更高集线器速率限制”的 Enterprise Plus 组织 | 100,000 | 500,000 | 10,000 |
|学术中心组织| 3,000 | 20,000 | 400 |

\* 匿名和免费用户可能会随着时间的推移而变化，具体取决于平台的健康状况🤞

> [!注意]
> 所有配额均按 5 分钟固定窗口计算。

注意：对于组织，速率限制单独应用于每个成员，而不是在成员之间共享。

## 如果我受到速率限制怎么办

首先，确保您始终传递`HF_TOKEN`，并将其传递到下游到从集线器下载_stuff_的所有库或应用程序。

这是用户受到速率限制的首要原因，并且是一个非常容易解决的问题。

尽管通过了`HF_TOKEN`，如果您仍然受到费率限制，您可以：- 将您的请求分散到更长的时间内
- 尽可能用解析器调用替换集线器 API 调用（解析器速率限制更高且更优化）。
- 升级到 PRO、Team 或 Enterprise。

## 使用 `huggingface_hub` 进行智能速率限制处理

Hub Python 库[⟦T14⟧](https://huggingface.co/docs/huggingface_hub/index)（版本 **1.2.0+**）包括针对速率限制错误的智能重试处理。

当发生 429 错误时，SDK 会自动解析 `RateLimit` 标头，以提取速率限制重置之前的准确秒数，然后在重试之前精确等待该持续时间。这适用于文件下载（即解析器）和分页 Hub API 调用（列表模型、数据集、空间等）。

**我们强烈建议对集线器的所有编程访问使用`huggingface_hub`**，以便从这种优化的重试行为中受益，并避免实施自定义速率限制处理。

## 精细的用户操作速率限制

除了这些主要类别的速率限制之外，我们还对某些特定类型的用户操作实施限制，例如：

- 回购创建
- 回购提交
- 讨论和评论
- 节制行动
- 等我们目前没有记录这些特定操作的速率限制，因为它们往往会随着时间的推移而更频繁地发生变化。如果您遇到配额错误，我们鼓励您将帐户升级到 PRO、Team 或 Enterprise。
请随时通过支持团队与我们联系。

## 速率限制和下载带宽

速率限制限制了您可以发出的请求数量。您的用户或组织计划还包括单独的 [egress allowance](./download-analytics#egress-overview)，它限制您通过 HF CDN 下载的数据量。

### 博客文章
https://huggingface.co/docs/hub/enterprise-blog-articles.md