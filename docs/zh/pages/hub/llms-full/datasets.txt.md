<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 数据集

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

Data Studio 在您的团队或企业组织下的私有数据集上启用。

Data Studio 使团队能够了解他们的数据并帮助他们为 AI 构建更好的数据处理和过滤。这个功能强大的查看器允许您探索数据集内容、检查数据分布、按值过滤、搜索关键字，甚至无需离开浏览器即可对数据运行 SQL 查询。

有关[Data Studio](./data-studio)的更多信息。

![screenshot of Data Studio on a private dataset owned by a Team or Enterprise organization.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/private-dataset-viewer.png)

### 资源组（访问控制）
https://huggingface.co/docs/hub/enterprise-resource-groups.md

# 资源组

> [!警告]
> 此功能是 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

资源组允许组织对其存储库实施细粒度的访问控制。

![The Overview tab of a resource group](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/enterprise/resource-groups.png)

此功能允许组织管理员：- 将相关存储库分组在一起以更好地组织
- 在组级别而不是单个存储库级别控制成员访问
- 为团队成员分配不同的权限角色（no_access、读取、贡献者、写入、管理、继承）
- 保持私有存储库仅对授权组成员可见
- 使多个团队能够在同一组织内独立工作
- 配置允许哪些成员角色创建新资源组
- 与[external collaborators](./security-resource-groups#external-invitations)共享资源组及其存储库
- 将博客、集合、作业、推理端点和推理提供程序等组织功能限制为特定资源组的成员
- 将成本归因于特定资源组，以实现更好的预算管理
- 每个资源组、总计或每个产品的每月计算支出上限

此团队和企业功能可帮助组织管理复杂的团队结构并对其存储库保持适当的访问控制。

[Getting started with Resource Groups →](./security-resource-groups)

### 高级计算选项
https://huggingface.co/docs/hub/advanced-compute-options.md