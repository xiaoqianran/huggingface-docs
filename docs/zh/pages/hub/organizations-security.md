<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 具有资源组的组织中的高级访问控制

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

在 Hugging Face 组织中，您可以使用资源组来控制哪些成员有权访问特定存储库。

## 它是如何工作的？

资源组允许组织管理员**将相关存储库分组在一起**，从而允许组织中的不同团队处理独立的存储库集。

- **资源**：该组的存储库和集合。每个资源只能属于**一个**资源组，并且可以由具有适当权限的成员在组之间移动。
- **成员**：组织成员**需要添加**到资源组才能访问其存储库。一个成员可以属于**多个资源组**。

在每个资源组中为成员分配一个**角色**，该角色决定了他们对该组存储库的权限。资源组存在四种不同的角色：- `read`：授予资源组内存储库的**读取访问权限**。
- `contributor`：提供**仅限于用户创建的存储库的写入权限**（即，用户可以创建存储库，然后仅修改这些存储库）。与“写入”角色类似，但仅限于用户创建的存储库。
- `write`：提供对资源组中所有存储库的**写访问权限。用户可以创建、删除或重命名资源组中的任何存储库。
- `admin`：除了对存储库的写权限之外，管理员成员还可以**管理资源组**：添加、删除和更改其他成员的角色。他们还可以管理资源组中现有的存储库。
- `inherit`：成员在资源组中的角色与其**组织角色**相同。例如，具有 `write` 组织角色的成员添加到具有 `inherit` 的群组后，将获得群组中的 `write` 访问权限

此外，组织管理员可以管理组织内的**所有资源组**。这包括将存储库移入和移出任何资源组。

资源组还会影响组织内部私有存储库的可见性：- 属于资源组一部分的 **私有** 存储库仅对该资源组**的成员可见。
- **公共**存储库对组织内部和外部的**任何人**都是可见的。
- 相同的可见性规则适用于属于资源组的私有**集合**。

## 开始使用

前往您的组织设置，然后导航至左侧菜单中的“资源组”条目。该页面分为两个选项卡：**资源组**，其中列出和管理组本身，以及**访问设置**，组织管理员在其中配置谁可以创建资源组以及哪些成员可以使用特定组织功能。

![The Resource Groups settings page](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-resource-groups-page.png)

组织管理员可以从该页面创建和管理资源组。根据组织的设置，角色较低的成员也可能被允许创建资源组（请参阅下面的[Who can create Resource Groups](#who-can-create-resource-groups)）。

创建资源组并为其指定一个有意义的名称后，您将进入该组的页面。它分为四个选项卡：- **概述**：组的摘要（存储库类型、成员角色、自动包含状态和支出限制）以及其资源和用户的预览。
- **资源**：该组的存储库和集合的完整列表，以及向该组计费的作业，包括搜索、排序和分页。您可以在此处向组添加资源。
- **用户**：群组的成员及其角色，可搜索和排序。您可以在此处添加用户并管理他们的角色。
- **设置**：组的自动包含和支出限制配置。

![The Overview tab of a resource group](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-resource-group-overview.png)

您可以从 **资源** 和 **用户** 选项卡开始将存储库和用户添加到组中。

![The Add resources modal](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-resource-group-add-resources-modal.png)

> [!提示]
> 将用户添加到资源组时，您可以通过电子邮件地址搜索用户是否具有与您的组织电子邮件域匹配的组织特定电子邮件（例如，`user@your-company.com`）。

请记住，一个存储库只能属于一个资源组。当您尝试添加已属于另一个资源组的存储库时，您会收到警告。

## 自动加入自动加入会自动将**组织成员**添加到具有指定角色的资源组：启用自动加入时已在组织中的成员以及将来加入的任何新成员。

这对于整个组织都可以访问的资源组非常有用，而无需手动成员管理。

### 启用自动加入

- **通过 UI**：打开资源组的 **设置** 选项卡并选中 **自动包含组织成员** 部分中的 **自动包含所有组织成员** 选项，然后选择要分配的角色。 “用户”选项卡也链接到那里，显示自动包含是打开还是关闭。
- **通过 API**：参见 [Configure auto-join via API](./programmatic-user-access-control#configure-auto-join-via-api)。
- **通过 CLI**：将 `--auto-join <role>` 传递到 `hf resource-groups create`。参见[Manage Resource Groups from the CLI](#manage-resource-groups-from-the-cli)。

![The Auto-include org members settings](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-resource-group-auto-include.png)

在现有资源组上启用自动加入后，匹配所选范围的当前组织成员将**立即添加**到已配置角色的组中（回填）。

### 自动加入范围

自动加入可应用于：- **所有组织成员**（默认）：保留 **包括 no_access 成员** 未选中，以排除具有 `no_access` 组织角色的成员。
- **所有组织成员，包括 no_access**：选中 **包括 no_access 成员** 以包括每个成员，包括具有 `no_access` 组织角色的成员。

当 `no_access` 成员应仅保留对手动或通过其他配置流程添加的特定资源组的访问权限时，请使用 **仅读取+ 成员**。

### 自动加入和 SCIM

自动加入和 SCIM 管理在同一资源组上**互斥**。自动加入会自动添加组织成员，而 SCIM 管理意味着只有 IdP 控制成员资格。这两种行为是冲突的，所以：

- 您无法在链接到 SCIM 组的资源组上启用自动加入。
- 您无法将 SCIM 组链接到启用了自动加入的资源组。

要将资源组从自动加入切换到 SCIM 管理（反之亦然），请首先禁用当前设置。

## 外部邀请您可以与组织外部的用户共享资源组。组织管理员可以直接邀请他们。为了让资源组管理员也邀请他们，组织管理员在资源组设置页面的 **访问设置** 选项卡中打开 **外部邀请** 设置。默认情况下它是关闭的。在具有 [managed users](./enterprise-advanced-sso) 的组织中，无法邀请外部用户加入资源组。

受邀用户以[external collaborators](./security-sso-user-management#external-collaborators)身份加入：

- 默认情况下，他们获得 `no_access` 组织角色，因此他们只能看到该资源组的资源。
- 您可以使用资源组中的`read`或`write`角色来邀请他们。
- 他们不必使用您组织的 SSO 登录。

要邀请某人，请打开资源组的 **用户** 选项卡并按用户名添加他们。组织成员立即加入群组；外人收到邀请函。待处理的邀请会与群组用户一起置于“待处理”徽章下，您可以重新发送或撤销它们。使用 **外部** 过滤器仅列出外部协作者。

### 与外部协作者共享存储库当外部邀请开启时，组织管理员和资源组管理员还可以从其**设置**页面的**与外部协作者共享**下共享私有存储库。该部分列出了存储库资源组中已有的人员，并允许您邀请外部协作者加入其中。您添加到那里的任何人都可以访问资源组中的每个资源，而不仅仅是该存储库。

![The Share with external collaborators section](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/repo-settings-external-collaborators-light-min.png)

如果存储库尚未位于资源组中，组织管理员可以从该部分创建一个资源组并同时邀请协作者。 **自动包含** 默认情况下处于启用状态：它通过具有 `inherit` 角色的 [auto-join](#auto-join) 将组织的成员（具有 `no_access` 角色的成员除外）放入新组中，以便他们保留当前对存储库的访问权限。如果将其关闭，则只有您添加到资源组的用户以及组织管理员才能看到它。

您还可以通过API管理外部邀请：[Invite external collaborators via API](./programmatic-user-access-control#invite-external-collaborators-via-api)。

## 谁可以创建资源组默认情况下，只有组织管理员才能创建新资源组。组织管理员可以通过在资源组设置页面的**访问设置**选项卡中设置创建资源组所需的**最低成员角色**来更改此设置。

可用的选项有：
- **仅限管理员**（默认）：只有组织管理员才能创建资源组。
- **写入+**：具有写入或管理员角色的成员可以创建资源组。
- **贡献者+**：具有贡献者、写入或管理员角色的成员可以创建资源组。
- **阅读+**：任何组织成员都可以创建资源组，具有 `no_access` 组织角色的成员除外。

当非管理员成员通过 UI 创建资源组时，他们会自动添加为该新创建组的 **管理员**。通过 API，这不会自动发生，因为 API 调用者可能代表其他人创建组。非管理员 API 调用者必须在组的初始成员列表中包含至少一名具有管理员角色的用户。非管理员成员无法在他们创建的资源组上启用 [auto-join](#auto-join)。如果他们是当前所属资源组的管理员，则只能将存储库添加到新组。不在资源组中的存储库只能由组织管理员移至资源组中。

## 细粒度功能访问

> [!警告]
> 此功能是 [Enterprise](https://huggingface.co/enterprise) 及以上计划的一部分。

组织管理员还可以控制谁可以使用给定的组织功能，与存储库访问分开。该设置位于资源组设置页面的 **访问设置** 选项卡上。

![The Granular feature access table](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/feature-access.png)

可以限制以下功能：

- **博客**：写作和出版组织[blog articles](./enterprise-blog-articles)。
- **收藏**：创建和编辑组织[collections](./collections)。
- **作业**：运行和查看向组织计费的 [Jobs](./jobs)。
- **推理端点**：创建、管理和调用组织拥有的推理端点。
- **推理提供商**：[Inference Providers](/docs/inference-providers) 向组织计费的请求。

对于每一个，您都可以选择谁有权访问：- **所有人**（默认）：组织的每个成员，具体取决于其组织角色。
- **仅限组织管理员**：仅组织管理员保留访问权限。
- **特定资源组**：仅限所选资源组的成员，具体取决于他们在组中的角色。

无论选择哪个选项，组织管理员始终可以访问每个功能。

将功能限制为特定资源组可以控制“谁”可以使用该功能，而不是“在哪里”。所选组的成员可以继续在组织中的任何位置使用该功能（例如，创建不属于任何资源组的集合），而其他成员则完全失去对该功能的访问权限。该限制永远不会授予额外的权限：成员可以执行的操作仍然由其组织角色决定。

没有访问权限的成员无法再通过 API 和 UI 在组织上下文中使用该功能。 API 请求返回授权错误。他们的个人帐户或其他组织中没有任何变化。

## 成本归因

> [!警告]
> 此功能是[Enterprise](https://huggingface.co/enterprise)及以上计划的一部分。资源组还充当计算服务的成本归属单位。当计算按资源组计费时，每个组的成本都会单独跟踪，从而更容易了解跨团队的支出。

- **空间**：成本自动归因于空间所属的资源组。
- **作业**：将 `namespace` 设置为所属组织，并使用 Python 中的 `resource_group_id`、CLI 中的 `--resource-group-id` 或 HTTP 请求正文中的 `resourceGroupId` 传递资源组的 ID。参见[Bill to a resource group](./jobs-pricing#bill-to-a-resource-group)。
- **推理提供程序**：通过 `X-HF-Bill-To` 标头（或 SDK 中的 `bill_to` 参数）传递资源组的 ID。参见[Billing for Team and Enterprise organizations](/docs/inference-providers/pricing#billing-for-team-and-enterprise-organizations)。
- **推理端点**：成本自动归因于模型存储库所属的资源组。目前不支持直接从内置推理端点目录实例化的端点。

您可以使用[dedicated API endpoint](https://huggingface.co/spaces/huggingface/openapi#tag/orgs/GET/api/organizations/{name}/billing/usage-by-resource-group)检索资源组的成本归因数据。

## 支出限额

> [!警告]
> 此功能是 [Enterprise](https://huggingface.co/enterprise) 及以上计划的一部分。

除了跟踪成本之外，您还可以设置上限。组织管理员和资源组管理员可以在组的**设置**选项卡中的**支出限制**下设置每月支出限额。

![The Spend limits settings](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/org-resource-group-spend-limits.png)有两种限额可用，均以美元表示：

- **总计（所有产品）**：限制组的合并计算支出。
- 除总数之外，每个产品对 **推理提供程序**、**空间**、**作业** 和 **推理端点** 都有限制。

将字段留空，没有限制。当总限制和每个产品限制同时适用时，两者中较严格者获胜。

限制适用于当前日历月归属于群组的支出，因此达到限制的群组将在下月初或管理员提高限制后立即解除阻止。

### 达到限制时会发生什么

向资源组计费的新使用量被拒绝并出现授权错误：

- **推理提供商**：拒绝向该组计费的请求。
- **作业**：在组中创建、重新提交或恢复作业被拒绝，包括计划的作业。
- **空间**：将群组中的空间升级到付费硬件被拒绝。
- **推理端点**：创建、更新或恢复组中的端点被拒绝。

达到限制后不久，组中已运行的工作负载也会停止：- 付费**空间**已暂停。免费硬件上的空间将被保留，在[hardware grant](./spaces-gpus)上运行的空间也是如此。
- **作业**被取消，以 `Resource group spend limit reached` 作为其停止原因。
- 正在运行的 **推理端点** 已暂停。

对推理端点的请求（包括将其从缩放到零的唤醒请求）不会被限制本身阻止：端点将继续提供服务，直到暂停。

提高限制或新月份的开始，可以让成员再次开始新的工作负载。已停止的空间、作业和推理端点不会自动重新启动。

您还可以通过编程方式设置支出限额，请参阅[Set spend limits via API](./programmatic-user-access-control#set-spend-limits-via-api)，或使用`hf resource-groups update --spend-limit`（请参阅[Manage Resource Groups from the CLI](#manage-resource-groups-from-the-cli)）。

## 从 CLI 管理资源组

您还可以使用[⟦T30⟧ CLI](/docs/huggingface_hub/guides/cli#hf-resource-groups)管理资源组。群组通过其 ID 传递：组织设置中群组 URL 的最后部分，也由 `hf resource-groups ls` 显示。

```bash
# List the groups you administer (all groups if you are an org admin)
hf resource-groups ls --org my-org

# Show a group: description, auto-join, spend limits, members and resources
hf resource-groups info <resource-group-id> --org my-org

# Create a group with members, repositories and auto-join
hf resource-groups create research --org my-org --description "Research team" \
  --user alice:admin --user bob:write \
  --repo my-org/my-model --repo datasets/my-org/my-data \
  --auto-join read --auto-join-scope read_plus

# Rename it and set spend limits (in cents), or remove one
hf resource-groups update <resource-group-id> --org my-org --name ml-research \
  --spend-limit total=50000 --spend-limit jobs=10000
hf resource-groups update <resource-group-id> --org my-org --no-spend-limit jobs

# Delete it (its resources stay in the organization, without a group)
hf resource-groups delete <resource-group-id> --org my-org
```

要将单个资源移入或移出组，请使用 `assign` 和 `unassign`。默认类型为`model`；将 `--type` 用于 `dataset`、`space`、`bucket`、`container`、`collection`（传递收集段）或`blog`（传递`<namespace>/<slug>`）。已属于另一组的资源将移至该组。

```bash
hf resource-groups assign <resource-group-id> my-org/my-model
hf resource-groups assign <resource-group-id> my-org/my-data --type dataset
hf resource-groups unassign my-org/my-data --type dataset
```[permissions](#how-does-it-work) 与 UI 中的应用相同：从组中取出资源需要成为该组或组织的管理员，而添加资源则需要目标组中的 `admin`、`write` 或 `contributor` 角色。细粒度令牌需要组织的“写入资源组”权限。对所有选项运行 `hf resource-groups --help`。

## 资源组 API

您可以通过 Hub API 列出资源组并向其中添加用户（或更改成员的组织角色和资源组分配）。有关完整参考、示例和批处理工作流程，请参阅 [Programmatic User Access Control Management](./programmatic-user-access-control) 指南。

### 编程式用户访问控制管理
https://huggingface.co/docs/hub/programmatic-user-access-control.md