<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 计费

在 Hugging Face，我们为 ML 社区（即 Hub）构建了一个协作平台，并通过提供高级功能和简单的 AI 计算访问来实现盈利。

欢迎与计费相关的任何反馈或支持请求：billing@huggingface.co

## 团队和企业订阅

我们通过团队或企业计划为组织提供先进的安全性和合规性功能，其中包括用于存储库的[Single Sign-On](./enterprise-sso)、[Advanced Access Control](./enterprise-resource-groups)、对数据位置的控制、用于公共和私有存储库的更高[storage capacity](./storage-limits)等等。

团队和企业计划的计费方式与典型订阅相同。它们会自动续订，但您可以随时在组织的结算设置中选择取消。

您可以使用信用卡或 AWS 或 Google Cloud 帐户支付团队订阅费用，也可以通过年度合同升级到企业版。

续订后，您的订阅中的席位数量将更新，以匹配您组织的成员数量。
[included storage](./storage-limits) 以上的私有存储库存储将与您的订阅续订一起计费。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/billing/enterprise-sub-light.png)

## PRO 订阅

PRO 订阅为认真的用户解锁了基本功能，包括：- 公共和私人存储库的[storage capacity](./storage-limits)更高
- 更高的带宽和 API [rate limits](./rate-limits)
- 包括每月计算积分，可在所有 Hugging Face 计算服务中使用：[Inference Providers](/docs/inference-providers/)、[Inference Endpoints](https://huggingface.co/docs/inference-endpoints)、[Spaces](./spaces-overview) 升级硬件和 [Jobs](./jobs-overview)
- 更高级别的 ZeroGPU 空间使用和即用即付配额扩展
- 能够创建在计算上运行的 Gradio 和 Docker 空间，托管最多 10 个 ZeroGPU 空间，并使用开发模式
- 能够发布社交帖子和社区博客
- 在私人数据集上利用[Data Studio](./data-studio)

在 https://huggingface.co/pro 查看完整的福利列表，然后在 https://huggingface.co/subscribe/pro 订阅

与团队和企业订阅类似，PRO 订阅的计费方式与典型订阅相同。订阅会自动为您续订。您可以随时在结算设置中选择取消订阅：https://huggingface.co/settings/billing

您只能使用信用卡支付 PRO 订阅费用。订阅与任何即用即付的计算使用量分开计费。
[included storage](./storage-limits) 以上的私有存储库存储将与您的订阅续订一起计费。

注意：PRO 福利也包含在 [Enterprise subscription](https://huggingface.co/enterprise) 中。## 按量付费私人存储 

除了 PRO、Team 和 Enterprise 中包含的 1TB（或每个席位 1TB）私有存储之外，额外的私有存储按 1TB 增量计费，基本价格为 **18 美元/TB/月**。 

在即用即付模式下，超额费用将通过您的付款方式收取。

我们的客户经理可以为大批量提供额外折扣。
请在[huggingface.co/pricing](https://huggingface.co/pricing#storage)查看完整的定价等级。

## Hub 上的计算服务

我们还直接通过[Spaces](./spaces)、[Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index)和[Inference Providers](https://huggingface.co/docs/inference-providers/index)提供计算服务。

虽然我们的一些计算服务有免费套餐，但用户和组织可以付费访问更强大的硬件加速器。

我们的计算服务的计费是基于使用量的，这意味着您只需为您使用的量付费。您可以随时从位于用户或组织的设置菜单中的计费仪表板监控您的使用情况。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/billing/billing-dashboard-light.png)

计算服务使用量与 PRO 和团队/企业订阅（以及潜在的私人存储）分开计费。
计算服务的发票在每个月初编辑。

## 可用的付款方式

Hugging Face 使用 [Stripe](https://stripe.com) 安全地处理您的付款信息。Hugging Face 计算服务通过信用卡支付。您可以通过结算设置将信用卡添加到您的帐户。

组织也可以通过 [cloud marketplace](#cloud-providers-partnerships) 订阅进行计费，这样 Hugging Face 的使用情况就会显示在其 AWS 或 Google Cloud 账单上。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/billing/payment-method-light.png)

## 云提供商合作伙伴关系

我们与[AWS](https://huggingface.co/blog/aws-partnership)、[Azure](https://huggingface.co/blog/hugging-face-endpoints-on-azure)等云提供商合作，
[Google Cloud](https://huggingface.co/blog/llama31-on-vertex-ai)，让客户可以轻松地直接在他们选择的云中使用 Hugging Face。
这些解决方案和使用量由云提供商直接计费。最终，我们希望人们无论何时何地都有使用 Hugging Face 的绝佳选择
构建机器学习驱动的产品。

您还可以选择通过云市场将您的 Hugging Face 组织链接到您的云提供商帐户。 Hugging Face 计算服务的使用量将包含在您的云提供商账单中，而不是从信用卡中扣除。

支持两个市场：

* **AWS Marketplace** — 从 [Hugging Face Platform listing](https://aws.amazon.com/marketplace/pp/prodview-n6vsyhdjkfng2) 订阅以链接您的 AWS 账户。请阅读我们的[blog post](https://huggingface.co/blog/aws-marketplace)了解更多信息。
* **Google Cloud Marketplace** — 从 [Hugging Face Hub listing](https://console.cloud.google.com/marketplace/product/huggingface-public/hugging-face-hub) 订阅以链接您的 Google Cloud 帐户。在这两种情况下，您都从市场列表开始，然后选择要链接的 Hugging Face 组织。链接后，组织的付款方式将显示在其计费设置中，显示链接的云帐户和当前的订阅状态。

云市场订阅必须先获得 Hugging Face 团队的批准，然后才能开始通过云市场订阅付费。在订阅生效并获得批准之前，组织的计费设置会将其显示为待处理，并且使用量将继续按组织的现有付款方式计费。订阅验证后，您将收到一封电子邮件通知。

订阅获得批准后，已存档信用卡的组织将在下一个计费周期开始时切换到云市场计费。没有信用卡备案的免费层组织通常会立即切换，因此他们的付费使用会立即通过云市场进行计费。云市场计费仅适用于组织，并取代信用卡作为组织的付款方式。当组织通过云市场计费时，无法添加积分：而是对使用情况进行计量并向您的云提供商报告。云市场帐户的链接和取消链接记录在您组织的 [audit logs](./audit-logs) 中。

## 从 CLI 检查并购买积分

您可以检查您的信用余额或使用[⟦T1⟧ CLI](/docs/huggingface_hub/package_reference/cli#hf-billing)创建购买链接：

```bash
hf billing credits info              # add --namespace my-org for an organization
hf billing credits purchase-link 50  # nothing is charged until confirmed in a browser
```

在Python中，使用[⟦T2⟧](/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.get_credits)和[⟦T3⟧](/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.create_credits_purchase_link)。

## 支持常见问题解答 

**问。为什么我需要添加学分？我可以用它们做什么？**

A. 积分可让您使用 HF 按量付费服务：

- 作业：在 GPU 上运行任何工作负载
- 推理提供者：通过 API 调用 250k+ 模型
- 推理端点：专用部署
- GPU 空间：托管在定制硬件上
- ZeroGPU：每日津贴之外的额外配额
- 私人存储：私人存储库的额外存储

如果您有 PRO、Team 或 Enterprise 订阅，则订阅中包含的积分每月都会记入，并计入相同的服务。在对任何即用即付使用量进行计费之前，它们会自动应用。**问。如果我用完积分会怎样？**

答：一旦您的余额达到 0 美元，付费计算服务（例如作业、付费空间硬件和推理提供商）就会停止，直到添加积分为止。我们建议启用自动充值，以避免积分用完后服务中断。

如果未启用自动充值，当您的积分按您当前的使用情况即将用完时，即您的余额达到 0 美元的前几天，您将收到一封电子邮件警告（发送给组织的组织管理员）。该电子邮件会显示您的剩余余额以及预计可以持续多长时间。

这不适用于通过 [cloud marketplace](#cloud-providers-partnerships) 计费的组织：它们的使用量是按云提供商计量的，而不是从信用中提取，因此他们不会收到低信用警告，并且他们的服务不会停止在 0 美元信用余额。

**问。我的积分会过期吗？**

答：是的。购买和授予的积分都有到期日，到期后任何未使用的金额将从您的余额中删除。您的 PRO、团队或企业订阅中每月包含的积分将每月再次存入。计费仪表板（在用户或组织的设置中）中的**积分**卡会显示您的下一个余额即将到期的时间。如果您有多个余额，请将鼠标悬停在到期日期旁边的信息图标上，以查看每个购买和授予的余额及其到期日期。

在积分到期之前，您还会收到一封电子邮件提醒（发送给组织的组织管理员）。如果启用了自动充值，请记住，过期的积分会降低您的余额，并可能触发您的付款方式充值。

**问。我在添加卡时遇到问题。怎么了？**

答：请确保该卡支持 3D 安全身份验证，并针对定期在线付款进行了正确配置。我们尚不支持在印度发行的信用卡，因为我们正在努力增加系统对最新 RBI 指令的合规性。在我们添加对印度信用卡的支持之前，您可以：
* 通过 [cloud marketplace](#cloud-providers-partnerships) 将组织帐户链接到 AWS 或 Google Cloud 帐户，以便访问即用即付功能（端点、空间、AutoTrain）。对于 AWS，请参阅 [Hugging Face Platform on the AWS Marketplace: Pay with your AWS Account](https://huggingface.co/blog/aws-marketplace)
* 使用其他国家发行的信用卡

**问。如何添加我的税号或更新账单详细信息？**答：在 https://huggingface.co/settings/billing/ payment 上添加或更新卡时，请选中 **其他发票信息（可选）** 框。然后，您可以提供**公司名称**和**发票详细信息**（例如税号、采购订单号或公司注册号），这些信息将显示在您的发票上。如果您需要进一步帮助，请发送电子邮件至 billing@huggingface.co。

**问。几天前我刚刚收到 PRO/Team 订阅费用。为什么又向我收费？**

答：所有订阅均在每月 1 号续订。如果您在月中注册 Team 或 PRO 的第一个月，我们将按比例收取订阅费用。

**问。我需要过去发票的副本，在哪里可以找到这些？**

答：在此处查看并下载所有发票：https://huggingface.co/settings/billing/invoices。发票也通过电子邮件发送。

**问。我需要更新我帐户中的信用卡。该怎么办？**

答：前往 https://huggingface.co/settings/billing/ payment 并随时更新您的付款方式。 

**问。如果我删除我的付款方式会怎样？**答：删除您的付款方式将取消您的付费订阅（例如 PRO 或 Team）以及任何公共存储订阅。它们将保持活跃状态​​，直到当前计费周期结束。在删除付款方式之前，会出现一个确认对话框，显示哪些订阅将被取消以及订阅何时结束。之后添加新卡并不会自行恢复您的订阅：新卡备案后，您可以在计费周期结束前点击 https://huggingface.co/settings/billing/ payment 上的支付页面上的“**重新订阅**”。

**订阅**

**问。我需要暂停我的 PRO 订阅，在哪里可以执行此操作？**

答：您可以随时在此处取消订阅：https://huggingface.co/settings/billing/subscription。 
请通过 billing@huggingface.co 向我们发送您的反馈。

**问。我的组织有团队或企业订阅，我需要更新席位数。我该怎么做？**A. The number of seats will automatically be adjusted at the time of the subscription renewal to reflect any increases in the number of members in the organization during the previous period.由于是固定费用订阅，因此无需在当月或当年更新订阅的席位数。

### 适度
https://huggingface.co/docs/hub/moderation.md