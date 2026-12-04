<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 容器存储库访问控制

谁可以拉取和推送图像取决于存储库的可见性以及每个成员在组织中的角色：任何人都可以从公共存储库中拉取，只能从私有存储库中拉取，并且推送需要`write`角色。代币遵循相同的规则：一个带有 `read` 拉动的 [User Access Token](./security-tokens)，一个带有 `write` 推动的 [User Access Token](./security-tokens)。 CI 作业也可以在没有存储令牌的情况下通过存储库上配置的 [trusted publisher](./containers#pushing-from-github-actions) 进行推送。

## 资源组的访问控制

在团队或企业计划的组织中，容器存储库可以属于[Resource Group](./security-resource-groups)。然后，组中成员的角色将替换其在该存储库中的组织角色：`read` 进行拉取，`write` 进行推送。资源组中的私有存储库只能由该组的成员和组织管理员从中提取。

创建存储库时，从存储库的设置或组的 **资源** 选项卡中选择组。使用 API，在创建存储库时传递 `resourceGroupId`，或移动现有存储库（组 ID 以其页面 URL 结尾，`GET /api/organizations/my-org/resource-groups` 列出它们）：

```bash
curl -X POST https://huggingface.co/api/containers/my-org/my-app/resource-group \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"resourceGroupId": "<resource-group-id>"}'
```

使用[⟦T9⟧ CLI](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-resource-groups)，将存储库分配给组，或将其从组中取出：

```bash
hf resource-groups assign <resource-group-id> my-org/my-app --type container
hf resource-groups unassign my-org/my-app --type container
```

`hf resource-groups ls --org my-org` 列出组及其 ID。### 工作
https://huggingface.co/docs/hub/jobs.md