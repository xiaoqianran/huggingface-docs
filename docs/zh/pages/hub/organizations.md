<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 组织

Hugging Face Hub 提供**组织**，可用于对帐户进行分组并管理数据集、模型和空间。该中心还允许管理员将用户角色设置为 [**control access to repositories**](./organizations-security) 并管理其组织的 [payment method and billing info](https://huggingface.co/pricing)。

如果组织由于许可或隐私问题需要跟踪用户对数据集或模型的访问，则组织可以启用 [user access requests](./datasets-gated)。

注意：使用组织设置中的上下文切换器可在您的帐户和组织之间快速切换。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/context-switcher.png)

## 内容

- [Managing Organizations](./organizations-managing)
- [Organization Cards](./organizations-cards)
- [Access Control in Organizations](./organizations-security)

## 下一步：为您的组织提供动力

- [Team & Enterprise Plans](./enterprise)

### 管理组织
https://huggingface.co/docs/hub/organizations-managing.md

# 管理组织

## 创建组织

访问[New Organization](https://hf.co/organizations/new)表格来创建组织。

## 管理会员

通过访问 **组织设置** 并单击 **成员** 选项卡，可以将新成员添加到组织中。在那里，您将能够生成邀请链接、单独添加成员或批量发送电子邮件邀请。如果启用了**允许从组织页面加入的请求**设置，您还可以在**成员**页面上批准或拒绝任何待处理的请求。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/organizations-members.png)您还可以在此页面上撤销用户的成员资格或更改他们的角色。

### 通过 SSO 邀请成员

如果您的组织启用了 [Basic SSO](./security-sso-basic)，则可以复制直接加入链接并与新成员共享。此 SSO 加入链接在 **SSO** 和 **成员** 设置选项卡中均可用。由于启用了 SSO 的组织无法使用经典邀请链接，因此 SSO 加入链接是邀请团队成员加入组织的主要方法。只需单击复制按钮即可将链接复制到剪贴板并与您想要邀请的成员共享。当收件人单击共享链接时，他们将能够通过 SSO 进行身份验证并直接加入您的组织。

使用 [Managed SSO](./enterprise-advanced-sso) 的组织通过 [SCIM](./enterprise-scim) 直接通过其身份提供商提供用户。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso-join-link.png)

## 组织域名

在组织设置的**帐户**选项卡下，您可以设置**组织电子邮件域**。指定域将允许 Hugging Face Hub 上具有匹配电子邮件地址的任何用户加入您的组织。

## 离开组织用户可以离开组织，访问其 [organization settings](https://huggingface.co/settings/organizations) 并单击他们想要离开的组织旁边的 **离开组织**。组织管理员始终可以如上所述删除用户。

### 组织卡
https://huggingface.co/docs/hub/organizations-cards.md

# 组织卡

您可以创建组织卡来帮助用户详细了解您的组织正在做什么以及用户如何使用您的库、模型、数据集和空间。

组织卡显示在组织的个人资料上：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-card.png)

如果您是组织的成员，您将在组织的主页上看到用于创建或编辑组织卡的按钮。组织卡是名为 `README` 的 Space 存储库中的 `README.md` 静态文件。该卡片可以像 Markdown 文本一样简单，也可以使用 HTML 创建更加自定义的外观。

空间必须设置为 **公共** 可见性。如果将其设置为“受保护”或“私有”，组织卡将不会显示在组织的个人资料页面上。

[Hugging Face Course organization](https://huggingface.co/huggingface-course)的卡，如上所示，[contains the following HTML](https://huggingface.co/spaces/huggingface-course/README/blob/main/README.md)：

```html
<p>
  This is the organization grouping all the models and datasets used in the
  <a href="https://huggingface.co/course/chapter1" class="underline">Hugging Face course</a>.
</p>
```

有关更多示例，请查看：

- [Amazon's](https://huggingface.co/spaces/amazon/README/blob/main/README.md)组织卡源代码
- [spaCy's](https://huggingface.co/spaces/spacy/README/blob/main/README.md)组织卡源代码。### 组织中的访问控制
https://huggingface.co/docs/hub/organizations-security.md

# 组织中的访问控制

> [!提示]
> 您可以设置 [Single Sign-On (SSO)](./security-sso) 以便能够从组织的身份提供商映射访问控制规则。

> [!提示]
> 通过[Resource Groups](./security-resource-groups)可以实现高级且更细粒度的访问控制。
>
> 资源组功能是[Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

组织成员可以具有五种不同的角色：`no_access`、`read`、`contributor`、`write` 或 `admin`：

- `no_access`：成员属于该组织，但无权访问其存储库或设置。与 [Resource Groups](./security-resource-groups) 一起使用仅授予对特定存储库的访问权限。

- `read`：对组织的存储库和元数据/设置（例如组织的个人资料、成员列表、API 令牌等）的只读访问权限。

- `contributor`：对用户创建的组织存储库子集的附加写入权限。即，用户可以创建存储库，然后仅修改这些存储库。这类似于 `write` 角色，但范围仅限于用户创建的存储库。- `write`：对本组织所有存储库的写入权。用户可以在组织命名空间中创建、删除或重命名任何存储库。用户还可以从浏览器编辑器编辑和删除文件，并使用`git`推送内容。

- `admin`：除了对存储库的写入权限之外，管理员成员还可以更新组织的配置文件、刷新组织的 API 令牌以及管理组织成员。

作为组织 `admin`，请转到组织设置的 **成员** 部分来管理用户的角色。要以编程方式更改角色或资源组分配，请参阅 [Programmatic User Access Control Management](./programmatic-user-access-control) 指南​​。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-members-page.png)

## 查看会员的电子邮件地址

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

您也许能够查看组织成员的电子邮件地址。电子邮件地址的可见性取决于组织的 SSO 配置或已验证的组织状态。

- 通过您组织的[verifying an email domain](./organizations-managing#organization-domain-name)，您可以查看具有匹配电子邮件域的成员的电子邮件地址。
- 如果您的组织配置了 SSO，您可以通过在 SSO 配置中设置 `Matching email domains` 查看每个组织成员的电子邮件地址

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-members-page-emails.png)## 管理具有对我的组织的访问权限的访问令牌

参见[Tokens Management](./enterprise-tokens-management)

### OAuth 应用程序访问策略
https://huggingface.co/docs/hub/security-oauth-apps.md

# OAuth 应用程序访问策略

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

默认情况下，成员授权的任何 OAuth 应用程序都可以使用该成员的权限访问组织的资源。作为管理员，您只能限制对批准的应用程序的访问。

有以下限制：

- 来自未经批准的应用程序的 OAuth 令牌在组织中没有成员权限。它仍然可以读取组织的公共资源。
- 批准是针对每个应用程序的。一旦您批准 OAuth 应用程序，之前请求访问权限的每个成员都会获得对该应用程序的访问权限，而无需再次授权该应用程序。
- 始终允许使用 Hugging Face 应用程序和组织自己的应用程序（列在 [**Organization apps**](./oauth#organization-owned-oauth-apps) 下）。
- 使用 [OAuth](./spaces-oauth) 的空间需要像任何其他应用程序一样获得批准，即使组织拥有它们，因为任何具有写入权限的成员都可以在空间中打开 OAuth。

## 打开或关闭限制

只有管理员可以更改策略。其他成员会在选项卡上看到通知。1. 转到您组织的设置，然后转到 **OAuth 应用程序** (`https://huggingface.co/organizations/<your-org>/settings/applications`)。
2. 打开**访问策略**选项卡。
3. 单击“**限制访问**”，然后确认。

![Access policy tab of the organization OAuth Apps settings, with the Restrict access button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/oauth-org-access-policy.png)

未经批准的应用程序在下次请求时将失去对组织资源的访问权限。要关闭限制，请单击“**删除限制**”。现有的批准、拒绝和待处理的请求将被保留，因此，如果您稍后限制访问，它们将再次适用。

## 请求访问 OAuth 应用程序

当成员登录 OAuth 应用程序时，同意屏幕会列出他们的组织。尚未批准该应用程序的组织默认呈灰色且未选中：

![OAuth consent screen with an organization grayed out and a Request access button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/oauth-consent-org-approval.png)

每个灰显行显示该组织的应用程序的状态：

- **请求访问**：尚未有人请求该应用程序。单击它会发送一个请求，组织的管理员会收到一封电子邮件，其中包含用于审核该请求的链接。
- **访问请求待处理**：请求已发送，但管理员尚未做出决定。
- **拒绝**（红十字图标）：管理员拒绝了该应用程序。

作为管理员，您会看到 **授予**，它会立即批准整个组织的应用程序。成员仍然可以选择灰显的组织，请求访问时会自动选择该组织。一旦您批准该应用程序，它就可以访问该组织，而无需成员再次授权。外部协作者和服务帐户无法请求访问权限。

## 审查请求

**访问策略**选项卡上的 **OAuth 应用程序请求**列表显示请求的每个应用程序成员，最新的在前。每个条目都显示应用程序的客户端 ID、它请求的权限、请求者、决定者及其状态。

![OAuth app requests list with Approve and Deny buttons](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/oauth-org-app-requests.png)

对于每个请求，您可以：

- 单击“**批准**”以允许应用程序访问组织。提出请求的会员会收到一封电子邮件。
- 单击“**拒绝**”以阻止它。该应用程序在下次请求时将失去对组织资源的访问权限，并且成员保留其个人授权。

政策变更、请求和决策均记录在组织的[audit logs](./audit-logs#oauth-apps)中。

### 安全
https://huggingface.co/docs/hub/security.md