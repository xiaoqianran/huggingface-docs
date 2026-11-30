<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 空间自定义域

> [!警告]
> 此功能是 [PRO](https://huggingface.co/pro) 或 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 自定义域入门

空间自定义域允许您在您选择的自定义域上托管您的空间：`yourdomain.example.com`。自定义域必须是有效的 DNS 名称。

> [!注意]
> 自定义域要求您的空间具有 **公共** 或 **受保护** 可见性。私人空间不支持它们。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/custom-domain-feature_light.png)

### 设置您的域

您可以在空间设置中的“自定义域”下提交自定义域。您需要添加一条 CNAME 记录，将您的域指向 `hf.space`：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/custom-domain-dns_light.png)

### 验证您的域名

提交后，请求将转为“待处理”状态：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/custom-domain-pending_light.png)

正确配置 DNS 后，您将看到“就绪”状态，确认自定义域在您的空间中处于活动状态。

如果您已完成所有步骤，但没有看到“就绪”状态，则可以输入您的域 [here](https://toolbox.googleapps.com/apps/dig/#CNAME/) 来验证它是否指向 `hf.space`。如果没有，请检查您的域名托管服务商以确保 CNAME 记录已正确添加。

## 删除自定义域只需使用空间设置中“自定义域”右侧的删除按钮即可删除自定义域。您可以在自定义域处于待处理或就绪状态时删除。

### 空间作为 MCP 服务器
https://huggingface.co/docs/hub/spaces-mcp-servers.md