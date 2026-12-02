<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 服务帐户

> [!警告]
> 此功能是 [Enterprise](https://huggingface.co/enterprise) 和 [Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) 计划的一部分。

服务帐户是组织拥有的身份，旨在以编程方式访问组织的资源，例如 CI/CD 管道、自动化脚本和后端集成。与个人会员帐户不同，服务帐户不与个人绑定：它属于组织并由其管理员管理。

由于服务帐户与任何个人分离，因此即使人们加入或离开组织，它也能保持自动化工作流程运行，并且它允许您在不影响任何成员的个人令牌的情况下确定范围和轮换凭证。

## 创建服务帐户

作为组织管理员，请转到组织设置的 **服务帐户** 部分来创建和管理服务帐户。

![Creating a new service account from the organization settings.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/service-account-create.png)

创建服务帐户时，您需要提供：

- 用于标识服务帐户的**名称**。
- 可选的**描述**，用于记录服务帐户的用途。服务帐户没有密码，无法交互式登录 - 它们只能通过您为其颁发的访问令牌进行访问。与普通用户不同，他们也没有 HF 个人资料页面，不属于组织的成员列表，并且只能通过 **服务帐户** 设置进行管理。

服务帐户无法添加到[Resource Groups](./security-resource-groups)，包括通过自动加入。要限制服务帐户可以访问的存储库，请改为限制其访问令牌（见下文）。

## 管理访问令牌

服务帐户对您组织的访问完全由您向其颁发的细粒度访问令牌定义。对于每个令牌，您可以选择一个名称和一组细粒度的权限，以便您可以仅授予给定工作流所需的访问权限。

可以在三个级别授予权限：- **组织范围**：在组织中的所有存储库中应用权限（例如，对存储库内容的读取或写入访问权限）。
- **每个资源组**：授予对所选[Resource Groups](./security-resource-groups)中每个存储库的读取或写入访问权限，包括稍后添加到其中的存储库。对于这些存储库，这些权限将取代组织范围的权限。仅当您的组织有资源组时才会出现此选项。
- **每个存储库**：仅对特定存储库进行读或写访问。搜索并选择令牌应应用到的存储库，然后选择要授予的权限。您可以选择组织拥有的存储库，以及服务帐户已被授予访问权限的组织外部的封闭存储库。对于选定的存储库，这些权限将替换组织范围和资源组的权限。

这使您可以发出范围狭窄的令牌（例如，只能读取单个模型存储库的令牌），而不是授予对整个组织的访问权限。

令牌还可以在令牌表单的 **门控存储库** 部分下与组织外部的 [gated repositories](./models-gated) 配合使用：- **读取服务帐户有权访问的门控存储库的内容** — 一旦服务帐户被授予访问权限，就读取门控存储库。
- **请求访问门控存储库** — 让令牌代表服务帐户向门控存储库提交访问请求。

要仅授予令牌访问其中某些门控存储库的权限，请保留 **读取服务帐户有权访问的门控存储库的内容** 未选中，并在每个存储库权限下单独选择它们。

![Creating a new access token with fine-grained permissions for a service account.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/service-account-create-token.png)

从服务帐户的页面，管理员可以：

- **创建**具有所选名称和细粒度权限的新访问令牌。
- **更新**现有令牌的名称或权限。
- **旋转**令牌以将其替换为新值。之前的令牌会立即停止工作，如果凭证可能已泄露，这会很有用。
- **删除**令牌以永久撤销其访问权限。

服务帐户令牌不受 ["Require administrator approval"](./enterprise-tokens-management#token-policy) 和 ["Require repository-scoped tokens"](./enterprise-tokens-management#require-repository-scoped-tokens) 令牌政策的约束。他们可以在创建后立即访问您组织的资源。与个人访问令牌一样，服务帐户令牌[expire after a year without use](./security-tokens#expiration-of-unused-tokens)。组织管理员会在 30 天前收到一封电子邮件，并且令牌会在服务帐户页面上显示 **过期** 徽章。要保留令牌，请在该日期之前使用它。过期的令牌会显示**无效**徽章并停止工作。旋转它们以获得新值，然后您需要在使用令牌的任何地方更新该值。

如果服务帐户令牌被公开暴露并报告给 Hugging Face，例如通过秘密扫描合作伙伴或通过 [⟦T0⟧](./security-tokens#revoking-a-leaked-token) 端点，则该令牌将过期，其 S3 凭证将被撤销。组织管理员会收到一封电子邮件，其中包含已知的泄漏位置，并且过期时间记录在组织的 [Audit Logs](./audit-logs) 中。旋转令牌以获得新值。

> [!警告]
> 访问令牌仅在创建或轮换时显示一次。安全地保存它——以后无法取回。如果丢失，请旋转令牌以生成新值。

### 生成 S3 凭证

服务帐户令牌可用于通过 [S3-compatible API](./storage-buckets-s3) 访问您组织的 [Storage Buckets](./storage-buckets)。网关使用从服务帐户令牌派生的 AWS 样式访问密钥进行身份验证。1. 转到服务帐户页面。 [Create a token](#managing-access-tokens) 如果您还没有**创建新令牌**按钮。令牌的权限成为 S3 凭证的权限。
2. 在列表中找到令牌，打开其下拉菜单，然后选择 **生成 S3 凭证**。

   ![Generate S3 credentials option in service account token's dropdown menu](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/service-account-generate-s3-credentials.png)

3. 将生成的 **访问密钥 ID**（前缀 `HFAK…`）和 **秘密访问密钥** 复制到安全的地方 — 秘密仅显示一次。如果您丢失了它，请使用**无效并刷新 S3 凭据**来生成新的对。之前的访问密钥立即停止工作。

S3 凭证继承底层访问令牌的权限。将令牌的范围仅限于您打算使用的存储桶。

使用 **撤销 S3 凭据** 禁用该对而不删除令牌 - 删除令牌（或服务帐户）也会撤销其 S3 凭据。服务帐户的页面显示当前与每个令牌配对的访问密钥 ID。

使用您的组织名称作为端点 URL 中的 `<namespace>`（请参阅 [Configuring a Client](./storage-buckets-s3#configuring-a-client)）。生成和撤销 S3 凭证记录在组织的 [Audit Logs](./audit-logs) 中。

如果令牌启用了 [Network Security exemption](#network-security-exemption)，则只有组织管理员才能为其生成 S3 凭证。### 网络安全豁免

> [!警告]
> 此选项是 [Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) 计划的一部分。

如果您的组织使用 [Network Security](./enterprise-network-security) 设置，则服务帐户令牌将像任何其他凭据一样受到它们的约束：它们仅在您组织的 IP 范围内工作，并且内容访问策略适用于它们可以访问的范围。

一些自动化工作流程在公司网络外部运行 - 例如，由云提供商托管的 CI 作业。对于这些情况，您可以使用令牌表单中的 **绕过 IP 限制和内容访问策略** 选项，使单个令牌免于组织的网络安全强制执行。

启用后：

- 令牌可在任何 IP 地址上使用，即使**仅限制组织访问您的 IP 范围**打开也是如此。
- 令牌可以访问您组织的内容访问策略否则会阻止的内容。
- 豁免仅适用于您自己组织的网络安全设置。它永远不会绕过其他组织的策略。
- 令牌在服务帐户页面上列出，并带有 **无 IP 限制** 徽章。
- 轮换令牌可保留豁免。只有组织管理员才能启用豁免或轮换已豁免的令牌。

由于豁免令牌不再受到网络边界的保护，因此令牌本身成为保护其可以访问的资源的唯一凭证。我们建议将其范围限制为尽可能小的存储库集，在足够的情况下授予只读权限，并定期轮换它。

## 值得信赖的出版商

您可以让颁发 OIDC 令牌的工作负载（GitHub Actions、GitLab CI、Kubernetes、云提供商等）将自己的 ID 令牌交换为充当服务帐户的短期令牌，而不是将长期服务帐户令牌存储为 CI 密钥。这些令牌是只读的，无法访问您组织的私人存储库。

在服务帐户页面上，打开 **受信任的发布者** 选项卡，然后单击 **添加受信任的发布者** 以配置颁发者和必须匹配的声明。然后，工作负载使用服务帐户的用户名作为 `resource` 交换其 ID 令牌。交换的令牌将在 60 分钟后过期。与任何组织成员一样，这些令牌可以读取您组织的门控存储库，而无需访问请求。由于服务帐户是组织管理员，因此这还包括 [repos gated for organization members](./models-gated#gate-access-for-organization-members)。启用前请参阅[Service account trusted publishers](./trusted-publishers#service-account-trusted-publishers)，了解有关配置、可用选项和交换的详细信息。

## 计费

服务帐户不计为组织的计费成员，因此创建它们不会占用计划中的付费席位。

### 发布商分析
https://huggingface.co/docs/hub/publisher-analytics.md