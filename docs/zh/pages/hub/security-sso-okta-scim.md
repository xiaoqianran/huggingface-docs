<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 如何使用 Okta 配置 SCIM

本指南介绍如何使用 SCIM 在 Okta 和您的 Hugging Face 组织之间设置 SCIM 用户和组配置。

> [!警告]
> 此功能是 [Enterprise](https://huggingface.co/enterprise) 和 [Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) 计划的一部分。

> [!注意]
> SCIM 要求首先在您的组织上设置 SSO。 [Basic SSO](./security-sso-basic)是自助的，[Managed SSO](./enterprise-advanced-sso)是和Hugging Face团队一起设立的。

## 步骤 1：从 Hugging Face 获取 SCIM 配置

1. 登录作为组织所有者的 Hugging Face 帐户。
2. 导航到 Hugging Face 上您组织的设置页面。
3. 转到 **SSO** 选项卡，然后单击 **SCIM** 子选项卡。
4. 复制 **SCIM 租户 URL**。您将需要它来进行 Okta 配置。
5. 单击**生成访问令牌**。将生成一个新的 SCIM 令牌。立即复制此令牌并安全存储，因为您将无法再次看到它。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/scim-settings.png)

## 第 2 步：输入管理员凭据1. 在 Okta 中，转到 **应用程序** 并选择您的 Hugging Face 应用程序。
2. 转到 **常规** 选项卡，然后单击应用程序设置上的 **编辑**
3. 对于配置选项，选择 **SCIM**，单击 **保存**
4. 转到“**配置**”选项卡，然后在“**设置**”下单击“**集成**”。
5. 输入 **SCIM 租户 URL** 作为 SCIM 连接器基本 URL。
6. 在用户的唯一标识符字段中输入 **userName**。
7. 为支持的配置操作选择所有必要的操作。
8. 为身份验证模式选择 **HTTP 标头**。
9. 输入您生成的**访问令牌**作为授权承载令牌。
10. 单击“**测试连接器配置**”以验证连接。
11. 保存您的更改。

## 步骤 3：检查您的 SAML 设置

在 **常规** 选项卡的 **SAML 设置** 下，检查：

- 姓名ID格式为`Unspecified`
- 应用程序用户名是`Custom`，表达式为`user.getInternalProperty("id")`
- 在**属性语句**下，`http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress` 设置为 `user.email`

如果您更改了其中任何设置，请在 Hugging Face 上组织的 SSO 设置中禁用然后重新启用 SSO。

## 步骤 4：配置配置1. 在 **配置** 选项卡中，单击侧面导航栏中的 **到应用程序**。
2. 单击“**编辑**”并选中启用您需要的所有功能，即创建、更新、删除用户。
3. 单击底部的**保存**。

## 步骤 5：配置属性映射

1. 仍在 **Provisioning** 选项卡中，向下滚动到 Attribute Mappings 部分
2. 默认属性映射通常需要调整以实现稳健的配置。我们建议使用以下配置。您可以删除此处不存在的属性：

![Okta SCIM mappings](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/scim-okta-mappings.png)

## 步骤 6：分配用户或组

1. 访问**分配**选项卡，单击**分配**
2. 单击“**分配给人员**”或“**分配给组**”
3. 找到需要分配的用户或组后，单击其名称旁边的**分配**。保留用户名不变。
4. 向下滚动并单击“**保存并返回**”
5. 单击**完成**
6. 确认您的 Hugging Face 组织中的用户或组已按预期创建、更新或停用。

## 步骤 7：通过 SCIM 将 Okta Groups 推送到 Hugging Face在将组链接到 Hugging Face 资源组之前，您需要使用 **推送组** 选项卡将 Okta 组推送到 Hugging Face。这与步骤 6 中将用户分配给应用程序不同。

> [!警告]
> Okta 不支持使用同一组进行应用程序分配（步骤 6）和组推送。使用专门的小组进行推送——将推送组与任务组分开。

1. 在 Okta 管理控制台中，转到 **应用程序** 并选择您的 Hugging Face 应用程序。
2. 单击“**推送组**”选项卡。
3. 单击“**+ 推送组**”并选择“**按名称查找组**”。
4. 搜索要推送的 Okta 组并从结果中选择它。
5. 选择如何处理抱脸中的群组：
    - **创建组**：在您的 Hugging Face 组织中创建一个新的 SCIM 组。
    - **链接组**：链接到您的 Hugging Face 组织中已有的现有组。
6. 单击“**保存**”。要推送其他组，请单击“**保存并添加另一个**”并重复。

推送后，该组将显示在 Hugging Face 组织设置中的 **SCIM 组** 下（SSO → SCIM 选项卡）。您在 Okta 中对群组所做的任何成员资格更改都会自动同步到 Hugging Face。## 步骤 8：将 SCIM 组链接到 Hugging Face 资源组

从 Okta 配置您的组后，您可以将它们链接到 Hugging Face 资源组以大规模管理权限。这允许 SCIM 组的所有成员自动接收资源集合的特定角色（例如读取或写入）。

> [!注意]
> 在链接之前，请确保您要链接的资源组是**空**（没有现有成员）并且**未**启用自动加入。这两个条件都是必需的 - 否则链接将失败。

1. 在 Hugging Face 组织设置中，导航到 **SSO** -> **SCIM** 选项卡。您将在 **SCIM 组** 下看到您配置的组的列表。
2. 找到您要配置的组，然后单击其行中的 **链接资源组**。
3. 将出现一个对话框。单击“**链接资源组**”。
4. 从下拉菜单中，选择要链接的 **资源组** 以及要授予 SCIM 组成员的 **角色分配**。
5. 单击 **链接到 SCIM 组** 并保存映射。链接后，资源组将变为 **SCIM 管理**：SCIM 组中已有的任何成员都会立即添加到资源组（回填），并且 Okta 中所有未来的成员资格更改都会自动反映。通过 Hub UI 或 API 对资源组进行手动成员资格编辑将被阻止。

### 如何使用 EntraID 配置 SAML (Azure AD)
https://huggingface.co/docs/hub/security-sso-azure-saml.md

# 如何使用 Microsoft Entra ID (Azure AD) 配置 SAML SSO

在本指南中，我们将使用 Microsoft Entra ID 作为 SSO 提供程序，并使用安全断言标记语言 (SAML) 协议作为我们的首选身份协议。

我们目前支持 SP 发起和 IdP 发起的身份验证。有关用户配置，请参阅[SCIM](./enterprise-scim)。

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 第 1 步：在您的身份提供商中创建一个新应用程序

在浏览器中打开新选项卡/窗口并登录到组织的 Azure 门户。

导航到“企业应用程序”并单击“新建应用程序”按钮。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-1.png)

您将被重定向到此页面，单击“创建您自己的应用程序”，填写应用程序的名称，然后“创建”应用程序。![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-2.png)

然后选择“单点登录”，并选择 SAML

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-3.png)

## 步骤 2：在 Azure 上配置您的应用程序

在浏览器中打开一个新选项卡/窗口，然后导航到组织设置的 SSO 部分。选择 SAML 协议。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-navigation-settings.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-settings-saml.png)

从 Hugging Face 上的组织设置中复制“SP 实体 Id”，并将其粘贴到 Azure 上的“标识符（实体 Id）”字段中 (1)。

从 Hugging Face 上的组织设置中复制“断言消费者服务 URL”，并将其粘贴到 Azure 上的“回复 URL”字段中 (2)。

URL 如下所示：`https://huggingface.co/organizations/[organizationIdentifier]/saml/consume`。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-4.png)

然后在“SAML 证书”下，验证“登录选项”是否设置为“签署 SAML 响应和断言”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-5.png)

保存您的新申请。

## 步骤 3：完成 Hugging Face 上的配置

在 Azure 应用程序中的“设置”下，找到以下字段：

- 登录网址

在“SAML 证书”下：

- 下载“证书（base64）”

您将需要它们来完成 Hugging Face 上的 SSO 设置。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-6.png)

在组织设置的 SSO 部分中，从 Azure 复制粘贴以下值：

- 登录 URL -> 登录 URL
- 证书 -> 公共证书公共证书必须具有以下格式：

```
-----BEGIN CERTIFICATE-----
{certificate}
-----END CERTIFICATE-----
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-7.png)

您现在可以单击“更新并测试 SAML 配置”来保存设置。

您应该被重定向到 SSO 提供商 (IdP) 登录提示。登录后，您将被重定向到组织的设置页面。

SAML 选择器附近的绿色复选标记将证明测试成功。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-azure-guide-8.png)

## 步骤 4：在您的组织中启用 SSO

现在单点登录已配置并测试完毕，您可以通过单击“启用”按钮为组织的成员启用它。

启用后，您组织的成员必须完成 [How it works](./security-sso-basic#how-it-works) 部分中描述的 SSO 身份验证流程。

### 如何使用 EntraID 配置 OIDC (Azure AD)
https://huggingface.co/docs/hub/security-sso-azure-oidc.md

# 如何使用 Microsoft Entra ID (Azure AD) 配置 OIDC SSO

本指南将使用 Microsoft Entra ID 作为 SSO 提供程序，并使用 Open ID Connect (OIDC) 协议作为我们的首选身份协议。

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 第 1 步：在您的身份提供商中创建一个新应用程序在浏览器中打开新选项卡/窗口并登录到组织的 Azure 门户。

导航到 Microsoft Entra ID 管理中心并单击“企业应用程序”

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-1.png)

您将被重定向到此页面。然后单击顶部的“新应用程序”和“创建您自己的应用程序”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-2.png)

输入应用程序的名称（例如 Hugging Face SSO），然后选择“注册应用程序以与 Microsoft Entra ID 集成（您正在开发的应用程序）”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-3.png)

## 步骤 2：在 Azure 上配置您的应用程序

在浏览器中打开一个新选项卡/窗口，然后导航到组织设置的 SSO 部分。选择 OIDC 协议。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-navigation-settings.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-settings.png)

从 Hugging Face 上的组织设置中复制“重定向 URI”，并将其粘贴到 Azure Entra ID 上的“重定向 URI”字段中。确保在下拉菜单中选择“Web”。
URL 如下所示：`https://huggingface.co/organizations/[organizationIdentifier]/oidc/consume`。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-4.png)

保存您的新申请。

## 步骤 3：完成 Hugging Face 上的配置

我们需要收集以下信息来完成 Hugging Face 上的设置：

- OIDC 应用程序的客户端 ID
- OIDC 应用程序的客户端密钥
- OIDC 应用程序的发行者 URL在 Microsoft Entra ID 中，导航到企业应用程序，然后单击列表中新创建的应用程序。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-5.png)

在应用程序概述中，单击“单点登录”，然后单击“转到应用程序”

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-6.png)

在 OIDC 应用程序概述中，您将找到一个名为“应用程序（客户端）ID”的可复制字段。
将该 ID 复制到剪贴板并将其粘贴到 Hugging Face 上的“客户端 ID”字段中。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-7.png)

接下来，单击 Microsoft Entra 顶部菜单中的“端点”。
复制“OpenID 连接元数据文档”字段中的值并将其粘贴到 Hugging Face 中的“问题 URL”字段中。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-8.png)

返回 Microsoft Entra，导航到“证书和机密”，然后通过单击“新客户端机密”生成新机密。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-9.png)

创建秘密后，复制秘密值并将其粘贴到 Hugging Face 上的“客户端秘密”字段中。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/b134c56c2d4748be0a161ed13211407228f34553/hub/sso/sso-azure-oidc-guide-10.png)

您现在可以单击“更新并测试 OIDC 配置”来保存设置。

您应该被重定向到 SSO 提供商 (IdP) 登录提示。登录后，您将被重定向到组织的设置页面。

OIDC 选择器附近的绿色复选标记将证明测试成功。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-6.png)

## 步骤 4：在您的组织中启用 SSO现在单点登录已配置并测试完毕，您可以通过单击“启用”按钮为组织的成员启用它。

启用后，您组织的成员必须完成 [How it works](./security-sso-basic#how-it-works) 部分中描述的 SSO 身份验证流程。

### 如何使用 EntraID 配置 SCIM (Azure AD)
https://huggingface.co/docs/hub/security-sso-entra-id-scim.md

# 如何使用 Microsoft Entra ID (Azure AD) 配置 SCIM

本指南介绍如何使用 SCIM 在 Microsoft Entra ID 和 Hugging Face 组织之间设置自动用户和组配置。

> [!警告]
> 此功能是 [Enterprise](https://huggingface.co/enterprise) 和 [Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) 计划的一部分。

> [!注意]
> SCIM 要求首先在您的组织上设置 SSO。 [Basic SSO](./security-sso-basic)是自助的，[Managed SSO](./enterprise-advanced-sso)是和Hugging Face团队一起设立的。

## 步骤 1：从 Hugging Face 获取 SCIM 配置1. 登录作为组织所有者的 Hugging Face 帐户。
2. 导航到 Hugging Face 上您组织的设置页面。
3. 转到 **SSO** 选项卡，然后单击 **SCIM** 子选项卡。
4. 复制 **SCIM 租户 URL**。您将需要它来进行 Entra ID 配置。
5. 单击**生成访问令牌**。将生成一个新的 SCIM 令牌。立即复制此令牌并安全存储，因为您将无法再次看到它。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/scim-settings.png)

## 步骤 2：在 Microsoft Entra ID 中配置配置

1. 在 Microsoft Entra 管理中心中，导航到您的 Hugging Face 企业应用程序。
2. 在左侧菜单中，选择**配置**。
3. 单击**开始**。
4. 将**配置模式**从“手动”更改为**自动**。

## 步骤 3：输入管理员凭据

1. 在 **管理员凭据** 部分中，将 Hugging Face 中的 **SCIM 租户 URL** 粘贴到 **租户 URL** 字段中。
2. 将 Hugging Face 中的 **SCIM 令牌** 粘贴到 **Secret Token** 字段中。
3. 单击“**测试连接**”。您应该会看到一条成功通知。
4. 单击“**保存**”。

![Entra ID SCIM Admin Credentials](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/scim-entra-creds.png)

## 步骤 4：配置属性映射1. 在 **映射** 部分下，单击 **配置 Microsoft Entra ID 用户**。
2. 默认属性映射通常需要调整以实现稳健的配置。我们建议使用以下配置。您可以删除此处未列出的属性：

    | `customappsso` 属性 | Microsoft Entra ID Attribute |匹配优先级 |
    |---|---|---|
    | `userName` | `Replace([mailNickname], ".", "", "", "", "", "")` | |
    | `active` | `Switch([IsSoftDeleted], , "False", "True", "True", "False")` | |
    | `emails[type eq "work"].value` | `userPrincipalName` | |
    | `name.givenName` | `givenName` | |
    | `name.familyName` | `surname` | |
    | `externalId` | `objectId` | `1` |

3. 用户名需符合以下规则。

> [!警告]
> 
> 用户名中仅接受常规字符和`-`。
> `--` (double dash) is forbidden.
> `-` cannot start or end the name.
> Digit-only names are not accepted.
> Minimum length is 2 and maximum length is 42.
> Username has to be unique within your org.
> 

4.  After configuring the user mappings, go back to the Provisioning screen and click on **Provision Microsoft Entra ID Groups** to review group mappings.组的默认设置通常就足够了。

## Step 5: Start Provisioning1. 在主配置屏幕上，将**配置状态**设置为**打开**。
2. 在**设置**下，您可以将**范围**配置为“仅同步分配的用户和组”或“同步所有用户和组”。我们建议从“仅同步分配的用户和组”开始。
3. 保存您的更改。

初始同步最多可能需要 40 分钟才能开始。您可以在 **配置日志** 选项卡中监控进度。

### 分配用户和组进行配置

要控制向您的 Hugging Face 组织配置哪些用户和组，您需要将它们分配给 Microsoft Entra ID 中的 Hugging Face 企业应用程序。这是在应用程序的 **用户和组** 选项卡中完成的。

1. 导航到 Microsoft Entra 管理中心中的 Hugging Face 企业应用程序。
2. 转到 **用户和组** 选项卡。
3. 单击“**添加用户/组**”。
4. 选择要配置的用户和组，然后单击“**分配**”。

![Entra ID SCIM User and Group Assignment](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/scim-entra-users-groups.png)

如果您将**范围**设置为“仅同步分配的用户和组”，则只有您在此处分配的用户和组才会配置到 Hugging Face。> [!提示]
> **Active Directory Plan Considerations**
> 
> 通过**免费、Office 365 和高级 P1/P2 计划**，您可以将单个用户分配给应用程序进行配置。
> 通过 **Premium P1/P2 计划**，您还可以分配组。这是大规模管理访问的推荐方法，因为您可以在 AD 中管理组成员身份，并且更改将自动反映在 Hugging Face 中。
> 

## Step 6: Verify Provisioning in Hugging Face

同步完成后，导航回您的 Hugging Face 组织设置：
- 已配置的用户将显示在“**用户管理**”选项卡中。
- 配置的组将显示在 **SCIM** 选项卡中的 **SCIM 组** 下。然后可以将这些组分配给[Resource Groups](./security-resource-groups)以进行细粒度的访问控制。

## 步骤 7：将 SCIM 组链接到 Hugging Face 资源组

从 Entra ID 配置您的组后，您可以将它们链接到 Hugging Face 资源组以大规模管理权限。这允许 SCIM 组的所有成员自动接收资源集合的特定角色（例如读取或写入）。> [!注意]
> 在链接之前，请确保您要链接的资源组是**空**（没有现有成员）并且**未**启用自动加入。这两个条件都是必需的 - 否则链接将失败。

1. 在 Hugging Face 组织设置中，导航到 **SSO** -> **SCIM** 选项卡。您将在 **SCIM 组** 下看到您配置的组的列表。

![Link SCIM group to a resource group](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/scim-provisioned-group.png)

2. 找到您要配置的组，然后单击其行中的 **链接资源组**。
3. 将出现一个对话框。单击“**链接资源组**”。
4. 从下拉菜单中，选择要链接的 **资源组** 以及要授予 SCIM 组成员的 **角色分配**。
5. 单击 **链接到 SCIM 组** 并保存映射。

链接后，资源组将变为 **SCIM 管理**：SCIM 组中已有的任何成员都会立即添加到资源组（回填），并且 Entra ID 中所有未来的成员资格更改都会自动反映。通过 Hub UI 或 API 对资源组进行手动成员资格编辑将被阻止。

### 如何使用 Google Workspace 配置 SAML
https://huggingface.co/docs/hub/security-sso-google-saml.md# 如何使用 Google Workspace 配置 SAML SSO

在本指南中，我们将使用 Google Workspace 作为 SSO 提供商，并使用安全断言标记语言 (SAML) 协议作为我们的首选身份协议。

我们目前支持 SP 发起和 IdP 发起的身份验证。有关用户配置，请参阅[SCIM](./enterprise-scim)。

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 第 1 步：在 Google Workspace 中创建 SAML 应用

- 在 Google Workspace 管理控制台中，导航至 `Admin` > `Apps` > `Web and mobile apps`。
- 单击`Add app`，然后单击`Add custom SAML app`。
- 您必须在“应用程序名称”字段中提供应用程序的名称。
- 单击`Continue`。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-google-saml-app-details.png)

## 步骤 2：使用 Google 的 IdP 详细信息配置拥抱脸部

- Google 设置中的下一个屏幕包含您的应用程序的 SSO 信息。
- 在 Hugging Face 组织设置中，转到 `SSO` 选项卡并选择 `SAML` 协议。
- 将 Google 中的 **SSO URL** 复制到 Hugging Face 上的 **登录 URL** 字段中。
- 将 Google 的 **证书** 复制到 Hugging Face 上的相应字段中。公共证书必须具有以下格式：
  ```
  -----BEGIN CERTIFICATE-----
  {certificate}
  -----END CERTIFICATE-----
  ```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-google-saml-idp-details.png)

- 在 Google Workspace 设置中，点击 `Continue`。## 步骤 3：使用 Hugging Face 的 SP 详细信息配置 Google

- 在“服务提供商详细信息”屏幕中，您需要 Hugging Face SSO 设置中的 `Assertion Consumer Service URL` 和 `SP Entity ID`。将它们复制到 Google 中相应的 `ACS URL` 和 `Entity ID` 字段中。
- 确保设置以下内容：
    - 勾选**签名回复**框。
    - 姓名ID格式：`EMAIL`
    - 姓名 ID：`Basic Information > Primary email`

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-google-saml-sp-details.png)

- 点击`Continue`。

## 步骤 4：属性映射

- 在“属性映射”屏幕上，单击`Add mapping`并配置要发送的属性。此步骤是可选的，取决于您要在 Hugging Face 上使用 [Role Mapping](./security-sso-user-management#role-mapping) 还是 [Resource Group Mapping](./security-sso-user-management#resource-group-mapping)。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-google-saml-attribute-mapping.png)

- 点击`Finish`。

## 步骤 5：测试并启用 SSO

> [!警告]
> 测试之前，请确保您已在 Google Workspace 管理控制台中应用的“用户访问权限”设置下为相应用户授予了应用访问权限。执行测试的管理员必须具有访问权限。用户访问权限更改可能需要几分钟才能应用到 Google Workspace。- 现在，在 Hugging Face SSO 设置中，单击 **“更新和测试 SAML 配置”**。
- 您应该被重定向到您的 Google 登录提示。登录后，您将被重定向到组织的设置页面。
- SAML 选择器附近的绿色复选标记将确认测试成功。
- 测试成功后，您可以通过单击“启用”按钮为您的组织启用 SSO。
- 启用后，您组织的成员必须完成[How it works](./security-sso-basic#how-it-works) 部分中描述的 SSO 身份验证流程。

### 如何使用 Google Workspace 配置 OIDC
https://huggingface.co/docs/hub/security-sso-google-oidc.md

# 如何使用 Google Workspace 配置 OIDC SSO

在本指南中，我们将使用 Google Workspace 作为 SSO 提供商，并使用 OpenID Connect (OIDC) 协议作为我们的首选身份协议。

我们目前支持 SP 发起的身份验证。有关用户配置，请参阅[SCIM](./enterprise-scim)。

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 第 1 步：在 Google Workspace 中创建 OIDC 应用- 在 Google Cloud 控制台中，搜索并导航到 `Google Auth Platform` > `Clients`。
- 单击`Create Client`。
- 对于应用程序类型，选择`Web Application`。
- 为您的应用程序提供一个名称。
- 从 Hugging Face 组织设置中检索 `Redirection URI`，转到 `SSO` 选项卡并选择 `OIDC` 协议。
- 点击`Create`。
- 将出现一个弹出窗口，其中包含 `Client ID` 和 `Client Secret`，复制它们并将其粘贴到您的 Hugging Face 组织设置中。在 `SSO` 选项卡中（确保选择 `OIDC`），粘贴 `Client Identifier` 和 `Client Secret` 的相应值。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-google-oidc-create.png)

## 步骤 2：使用 Google 的 OIDC 详细信息配置拥抱脸部

- 此时，应在 Hugging Face 组织设置 `SSO` 选项卡中设置 **Client ID** 和 **Client Secret**。
- 将 **发行者 URL** 设置为 `https://accounts.google.com`。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-google-oidc-hf-details.png)

## 步骤 3：测试并启用 SSO

> [!警告]
> 测试之前，请确保您已授予适当用户访问应用程序的权限。执行测试的管理员必须具有访问权限。- 现在，在 Hugging Face SSO 设置中，单击 **“更新并测试 OIDC 配置”**。
- 您应该被重定向到您的 Google 登录提示。登录后，您将被重定向到组织的设置页面。
- OIDC 选择器附近的绿色复选标记将确认测试成功。
- 测试成功后，您可以通过单击“启用”按钮为您的组织启用 SSO。
- 启用后，您组织的成员必须完成[How it works](./security-sso-basic#how-it-works) 部分中描述的 SSO 身份验证流程。

### 编辑数据集
https://huggingface.co/docs/hub/datasets-editing.md