<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 单点登录配置指南

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

这些指南可帮助您使用 [Basic SSO](./security-sso-basic) 的身份提供商配置 SAML 2.0 和 OpenID Connect (OIDC)。 Hugging Face Hub 可以与任何 SAML 或 OIDC 兼容的身份提供商一起使用。

> [!注意]
> 如果您想要设置 [Managed SSO](./enterprise-advanced-sso)，配置是与 Hugging Face 团队合作完成的。请[contact us](https://huggingface.co/contact/sales?from=enterprise)开始。

> [!提示]
> **OIDC 令牌端点身份验证方法。** 交换授权代码时，Hugging Face 使用 `client_secret_post` 方法对身份提供商的令牌端点进行身份验证。如果您的 IdP 应用程序配置为需要不同的方法（例如 `client_secret_basic`），则登录将失败并出现 `invalid_client` 错误。要解决此问题，请将 IdP 应用程序的令牌端点身份验证方法设置为 `client_secret_post`。

## 奥克塔

- [How to configure OIDC with Okta](./security-sso-okta-oidc)
- [How to configure SAML with Okta](./security-sso-okta-saml)
- [How to configure SCIM with Okta](./security-sso-okta-scim)

## Microsoft Entra ID (Azure AD)

- [How to configure SAML with Entra ID](./security-sso-azure-saml)
- [How to configure OIDC with Entra ID](./security-sso-azure-oidc)
- [How to configure SCIM with Entra ID](./security-sso-entra-id-scim)

## Google 工作区

- [How to configure SAML with Google Workspace](./security-sso-google-saml)
- [How to configure OIDC with Google Workspace](./security-sso-google-oidc)

### 如何使用 Okta 配置 OIDC
https://huggingface.co/docs/hub/security-sso-okta-oidc.md

# 如何使用 Okta 配置 OIDC SSO在本指南中，我们将使用 Okta 作为 SSO 提供商，并使用 Open ID Connect (OIDC) 协议作为我们的首选身份协议。

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 第 1 步：在您的身份提供商中创建一个新应用程序

在浏览器中打开新选项卡/窗口并登录您的 Okta 帐户。

导航到“管理/应用程序”，然后单击“创建应用程序集成”按钮。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-1.png)

然后选择“OIDC - OpenID Connect”应用程序，选择应用程序类型“Web 应用程序”并单击“创建”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-2.png)

## 步骤 2：在 Okta 中配置您的应用程序

在浏览器中打开一个新选项卡/窗口，然后导航到组织设置的 SSO 部分。选择 OIDC 协议。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-navigation-settings.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-settings.png)

从 Hugging Face 上的组织设置中复制“重定向 URI”，并将其粘贴到 Okta 上的“登录重定向 URI”字段中。
URL 如下所示：`https://huggingface.co/organizations/[organizationIdentifier]/oidc/consume`。

您可以将可选的注销重定向 URI 留空。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-3.png)

保存您的新申请。

## 步骤 3：完成 Hugging Face 上的配置

在 Okta 应用程序的“常规”下，找到以下字段：- 客户ID
- 客户秘密
- 发行人网址
  您将需要这些来完成 Hugging Face 上的 SSO 设置。

Okta 发行人 URL 通常是类似 `https://tenantId.okta.com` 的 URL；你可以参考他们的[guide](https://support.okta.com/help/s/article/What-is-theIssuerlocated-under-the-OpenID-Connect-ID-Token-app-settings-used-for?language=en_US)了解更多详情。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-4.png)

在 Hugging Face 上组织设置的 SSO 部分中，从 Okta 复制粘贴以下值：

- 客户ID
- 客户秘密

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-5.png)

您现在可以单击“更新并测试 OIDC 配置”来保存设置。

您应该被重定向到 SSO 提供商 (IdP) 登录提示。登录后，您将被重定向到组织的设置页面。

OIDC 选择器附近的绿色复选标记将证明测试成功。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-6.png)

## 步骤 4：在您的组织中启用 SSO

现在单点登录已配置并测试完毕，您可以通过单击“启用”按钮为组织的成员启用它。

启用后，您组织的成员必须完成 [How it works](./security-sso-basic#how-it-works) 部分中描述的 SSO 身份验证流程。

### 如何使用 Okta 配置 SAML
https://huggingface.co/docs/hub/security-sso-okta-saml.md

# 如何使用 Okta 配置 SAML SSO在本指南中，我们将使用 Okta 作为 SSO 提供商，并使用安全断言标记语言 (SAML) 协议作为我们的首选身份协议。

我们目前支持 SP 发起和 IdP 发起的身份验证。有关用户配置，请参阅[SCIM](./enterprise-scim)。

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 第 1 步：在您的身份提供商中创建一个新应用程序

在浏览器中打开新选项卡/窗口并登录您的 Okta 帐户。

导航到“管理/应用程序”，然后单击“创建应用程序集成”按钮。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-1.png)

然后选择“SAML 2.0”应用程序并单击“创建”。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-1.png)

## 步骤 2：在 Okta 上配置您的应用程序

在浏览器中打开一个新选项卡/窗口，然后导航到组织设置的 SSO 部分。选择 SAML 协议。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-navigation-settings.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-settings-saml.png)

从 Hugging Face 上的组织设置中复制“断言消费者服务 URL”，并将其粘贴到 Okta 上的“单点登录 URL”字段中。
URL 如下所示：`https://huggingface.co/organizations/[organizationIdentifier]/saml/consume`。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-2.png)

在 Okta 上，进行以下设置：- 设置受众 URI（SP 实体 ID）以匹配 Hugging Face 上的“SP 实体 ID”值。
- 将名称 ID 格式设置为`Unspecified`。
- 将应用程序用户名设置为`Custom`，表达式为`user.getInternalProperty("id")`。
- 在“属性语句”下，添加 `http://schemas.xmlsoap.org/ws/2005/05/identity/claims/emailaddress` 和值 `user.email`。
- 在“显示高级设置”下，验证响应和断言签名是否设置为：已签名。

保存您的新申请。

## 步骤 3：完成 Hugging Face 上的配置

在 Okta 应用程序的“登录/设置/更多详细信息”下，找到以下字段：

- 登录网址
- 公共证书
- SP实体ID
  您将需要它们来完成 Hugging Face 上的 SSO 设置。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-4.png)

在组织设置的 SSO 部分中，从 Okta 复制粘贴以下值：

- 登录网址
- SP实体ID
- 公共证书

公共证书必须具有以下格式：

```
-----BEGIN CERTIFICATE-----
{certificate}
-----END CERTIFICATE-----
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-5.png)

您现在可以单击“更新并测试 SAML 配置”来保存设置。

您应该被重定向到 SSO 提供商 (IdP) 登录提示。登录后，您将被重定向到组织的设置页面。

SAML 选择器附近的绿色复选标记将证明测试成功。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/sso/sso-okta-guide-saml-6.png)## 步骤 4：在您的组织中启用 SSO

现在单点登录已配置并测试完毕，您可以通过单击“启用”按钮为组织的成员启用它。

启用后，您组织的成员必须完成 [How it works](./security-sso-basic#how-it-works) 部分中描述的 SSO 身份验证流程。

### 如何使用 Okta 配置 SCIM
https://huggingface.co/docs/hub/security-sso-okta-scim.md