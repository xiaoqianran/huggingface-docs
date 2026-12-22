<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 审核日志

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

审核日志使组织管理员能够轻松审查成员采取的操作，包括组织成员身份、存储库设置和计费更改。

![screenshot of Hugging Face Audit Logs feature](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/audit-logs.png)

## 访问审核日志

可通过您的组织设置访问审核日志。每个日志条目包括：

- 谁执行了该动作
- 采取了什么类型的行动
- 变更的描述
- 位置和匿名 IP 地址
- 行动的日期和时间

您还可以将完整的审核日志下载为 JSON 文件以进行进一步分析。

### 通过API导出

程序化导出可在以下位置获得：

```
GET https://huggingface.co/api/organizations/{org}/audit-log/export
```

使用具有组织的 **导出审核日志** 权限 (`org.auditLog.write`) 的用户访问令牌或服务帐户令牌进行身份验证。响应是日志条目的 JSON 数组，与从设置页面下载的文件相同。与手动导出一样，API 调用记录为`org.audit_log.export`。

该端点也记录在[OpenAPI reference](https://huggingface.co/spaces/huggingface/openapi#tag/orgs/GET/api/organizations/%7Bname%7D/audit-log/export)中。

### 流式传输到存储桶

在 Enterprise Plus 计划中，审核事件和存储库访问日志可以流式传输到组织中的专用存储桶，然后从那里传输到 SIEM。参见[Audit Logs Streaming](./audit-logs-streaming)。## 跟踪哪些事件？

每个操作都有一个`scope.action`格式的**事件名称**（例如`repo.create`、`collection.delete`）。这是每个日志条目和导出的 JSON 中的 `type` 字段 - 在搜索或过滤日志时使用它。

### 组织管理与安全

  > [!提示]
  > 下面的 **设置更改** 事件仅适用于 2026 年 6 月 16 日之后采取的操作。该日期之前的事件使用唯一的 `org.update_settings` 事件类型。任何过滤或解析 2026 年 6 月 16 日之前创建的组织的事件 `type` 字段的集成都应该处理这两者。- **核心组织变更** — 创建、删除、恢复和重命名。
  - **活动：** `org.create`、`org.delete`、`org.restore`、`org.rename`
- **设置更改** — 组织设置的更新被记录为精细的 `org.settings.*` 事件，因此您可以准确地查明更改的设置。
  - 常规设置 — 配置文件、存储区域、资源组和发布者门控。
  - **活动：** `org.settings.profile`、`org.settings.regions`、`org.settings.resource_groups`、`org.settings.publisher_gating`
  - 推理提供程序 — 提供程序配置、API 密钥添加/删除以及使用设置。
  - **活动：** `org.settings.inference_providers`、`org.settings.inference_providers.keys.add`、`org.settings.inference_providers.keys.remove`、`org.settings.inference_providers.usage`
  - SSO — SSO 配置更新，以及启用或禁用 SSO。
  - **活动：** `org.settings.sso`、`org.settings.sso.enable`、`org.settings.sso.disable`
  - 安全性 — 默认存储库可见性，以及启用或禁用 2FA 实施、自动加入和成员隐私。
  - **活动：** `org.settings.security.repo_visibility`、`org.settings.security.2fa.enable`、`org.settings.security.2fa.disable`、`org.settings.security.auto_join.enable`、`org.settings.security.auto_join.disable`、`org.settings.security.members_privacy.enable`、`org.settings.security.members_privacy.disable`
  - 网络 — 网络配置更新，以及启用或禁用 IP 访问限制和身份验证强制。
  - **活动：** `org.settings.network`、`org.settings.network.ip_restriction.enable`、`org.settings.network.ip_restriction.disable`、`org.settings.network.auth_enforcement.enable`、`org.settings.network.auth_enforcement.disable`- **安全管理**
  - 组织 API 令牌轮换。
  - **活动：** `org.rotate_token`
  - 令牌批准系统 — 启用或禁用策略、授权请求、批准、拒绝和撤销。
  - **活动：** `org.token_approval.enabled`、`org.token_approval.disabled`、`org.token_approval.authorization_request`、`org.token_approval.authorization_request.authorized`、`org.token_approval.authorization_request.revoked`、`org.token_approval.authorization_request.denied`
  - 细粒度令牌策略 — 启用或禁用该策略。
  - **活动：** `org.token_fine_grained.enabled`、`org.token_fine_grained.disabled`
  - 现有读/写令牌豁免 — 启用或禁用豁免。
  - **活动：** `org.token_classic_exemption.enabled`、`org.token_classic_exemption.disabled`
  - 存储库范围的令牌 — 启用或禁用策略。
  - **活动：** `org.token_repo_scope.enabled`、`org.token_repo_scope.disabled`
  - SSO — 通过 SSO 登录和加入，以及成员授权或取消授权其访问令牌和 SSH 密钥。
  - **活动：** `org.sso_login`、`org.sso_join`、`org.sso_credential.authorize`、`org.sso_credential.deauthorize`
- **加入设置** — 基于域的访问和自动加入配置。
  - **活动：** `org.update_join_settings`
- **分析导出** — 下载存储库和博客文章的 [Publisher Analytics](./publisher-analytics) CSV 导出。
  - **活动：** `org.repo_analytics.export`、`org.blog_analytics.export`

### 会员资格和访问控制- **成员生命周期** — 添加和删除成员、角色更改以及成员离开组织。
  - **活动：** `org.add_user`、`org.remove_user`、`org.change_role`、`org.leave`
- **账户类型** — 将会员转换为 [external collaborator](./security-sso-user-management#external-collaborators)，或重新转换为会员。
  - **活动：** `org.change_account_type`
- **邀请** — 通过电子邮件发送邀请、邀请链接以及用户接受邀请。
  - **活动：** `org.invite_user`、`org.invite.accept`、`org.invite.email`
- **自动加入** — 通过经过验证的电子邮件域或“请求访问”加入。
  - **活动：** `org.join.from_domain`、`org.join.automatic`

### 服务帐户

- **服务帐户生命周期**：服务帐户的创建和删除。
  - **活动：** `org.service_account.create`、`org.service_account.delete`
- **服务帐户令牌**：令牌创建、删除、轮换和更新（名称、权限、网络安全豁免）、Hugging Face 令牌过期（例如公开暴露或一年未使用后），以及与令牌配对的 S3 凭证的生成和撤销。
  - **活动：** `org.service_account.token.create`、`org.service_account.token.delete`、`org.service_account.token.invalidate`、`org.service_account.token.rotate`、`org.service_account.token.update`、`org.service_account.token.s3_credential.create`、`org.service_account.token.s3_credential.delete`
- **服务帐户可信发布者**：在服务帐户上添加和删除 [trusted publishers](./trusted-publishers#service-account-trusted-publishers)。
  - **活动：** `org.service_account.trusted_publisher.create`、`org.service_account.trusted_publisher.delete`

### OAuth 应用程序- **OAuth 应用程序管理** — 创建、更新（名称、URL、范围或令牌过期）和删除组织拥有的 [OAuth apps](./oauth#organization-owned-oauth-apps)，包括其 [Token Exchange app](./oauth#token-exchange-for-organizations-rfc-8693)，以及将成员的个人应用程序转移到组织。不记录徽标更改。
  - **活动：** `oauth.app.create`、`oauth.app.update`、`oauth.app.delete`、`oauth.app.move`
- **客户端密钥** — 轮换客户端密钥（或向公共应用程序添加一个）、删除它，并通过 Hugging Face 使密钥过期。
  - **活动：** `oauth.app.secret.rotate`、`oauth.app.secret.delete`、`oauth.app.secret.expire`
- **令牌发行** — 通过组织的 [Token Exchange](./oauth#token-exchange-for-organizations-rfc-8693) 应用程序向成员发行令牌。
  - **活动：** `oauth.token`
- **OAuth 应用程序访问策略** — 打开或关闭 [OAuth app access restrictions](./security-oauth-apps)、成员对应用程序的请求以及管理员批准和拒绝。请求、批准和拒绝事件包括应用程序的名称和客户端 ID。
  - **活动：** `org.oauth_app_approval.enabled`、`org.oauth_app_approval.disabled`、`org.oauth_app_approval.requested`、`org.oauth_app_approval.approved`、`org.oauth_app_approval.denied`
- **令牌撤销**：在将其提交到 [⟦T91⟧](./security-tokens#revoking-a-leaked-token) 端点后，或由 OAuth 应用程序本身通过 [⟦T92⟧](./oauth#revoking-tokens) 端点撤销具有组织访问权限的 OAuth 令牌。该事件的`reason`分别为`leaked`或`client`。
  - **活动：** `oauth.token.revoke`

### 内容和资源管理- **存储库管理** — 创建、删除、移动、禁用/重新启用、重复设置、DOI 删除、资源组分配和常规存储库设置（可见性、门控、讨论等）。还有LFS文件删除。
  - **活动：** `repo.create`、`repo.delete`、`repo.move`、`repo.disable`、`repo.removeDisable`、`repo.duplication`、`repo.delete_doi`、`repo.update_resource_group`、`repo.update_settings`、 `repo.delete_lfs_file`
- **集合** — 创建和删除集合。
  - **活动：** `collection.create`、`collection.delete`
- **存储库安全性** — 秘密和变量（单独和批量添加/更新/删除）。
  - **事件（秘密）：** `repo.add_secret`、`repo.update_secret`、`repo.remove_secret`、`repo.add_secrets`、`repo.remove_secrets`
  - **事件（变量）：** `repo.add_variable`、`repo.update_variable`、`repo.remove_variable`、`repo.add_variables`、`repo.remove_variables`
- **空间配置** — 存储层更改、卷更改、硬件（风格）更新、睡眠时间调整以及启用或禁用 [Dev Mode](./spaces-dev-mode)。
  - **活动：** `spaces.add_storage`、`spaces.remove_storage`、`spaces.set_volumes`、`spaces.remove_volumes`、`spaces.update_hardware`、`spaces.update_sleep_time`、`spaces.update_dev_mode`
- **空间 SSH 访问** — 与空间的成功和拒绝的 SSH 连接。每个条目记录是否允许访问以及所使用的 SSH 密钥的指纹。
  - **活动：** `spaces.ssh_access`

### 资源组- **资源组管理** — 创建、删除和设置更改。
  - **活动：** `resource_group.create`、`resource_group.delete`、`resource_group.settings`
- **资源组成员** — 添加和删除用户以及角色更改。
  - **活动：** `resource_group.add_users`、`resource_group.remove_users`、`resource_group.change_role`
- **资源组邀请** — 邀请组织外部的用户加入资源组，并撤销这些邀请。
  - **活动：** `resource_group.invite_user`、`resource_group.invite.revoke`

### 作业和预定作业

- **作业** - 作业创建（例如在空间上）、取消、标签更新和公开端口更改。
  - **活动：** `jobs.create`、`jobs.cancel`、`jobs.update_labels`、`jobs.update_expose`
- **作业 SSH 访问** — 成功和拒绝的作业 SSH 连接。每个条目记录是否允许访问、身份验证方法（SSH 密钥或访问令牌）以及使用 SSH 密钥时的密钥指纹。
  - **活动：** `jobs.ssh_access`
- **计划作业** — 创建、删除、恢复、暂停和触发运行。
  - **活动：** `scheduled_job.create`、`scheduled_job.delete`、`scheduled_job.resume`、`scheduled_job.suspend`、`scheduled_job.run`

### 计费和云集成- **付款和客户** — 付款方式更新、附加和删除；客户帐户创建。
  - **活动：** `billing.update_payment_method`、`billing.create_customer`、`billing.remove_payment_method`
- **云市场** — AWS 和 GCP 市场链接/取消链接以及市场批准。
  - **活动：** `billing.aws_add`、`billing.aws_remove`、`billing.gcp_add`、`billing.gcp_remove`、`billing.marketplace_approve`
- **订阅** — 启动、续订、取消、重新激活和更新订阅（包括计划和合同详细信息）。
  - **活动：** `billing.start_subscription`、`billing.renew_subscription`、`billing.cancel_subscription`、`billing.un_cancel_subscription`、`billing.update_subscription`、`billing.update_subscription_plan`、`billing.update_subscription_contract_details`

## 事件参考

上面的列表涵盖了审核日志 UI 和导出中显示的每种事件类型。事件名称遵循 `scope.action` 模式；范围包括 `org`、`repo`、`collection`、`spaces`、`resource_group`、`jobs`、`scheduled_job`、`oauth` 和 `billing`。导出操作本身记录为 `org.audit_log.export`，但该事件不包含在默认审核日志视图中。

### 审计日志流
https://huggingface.co/docs/hub/audit-logs-streaming.md