<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 空间自定义域

> [!警告]
> 此功能是 [PRO](https://huggingface.co/pro) 或 [Team & Enterprise](https://huggingface.co/enterprise) 计划的一部分。

## 自定义域入门

空间自定义域允许您在您选择的自定义域或子域上托管您的空间：`yourdomain.com` 或 `sub.yourdomain.io`。自定义域必须是有效的 DNS 名称。

> [!注意]
> 自定义域要求您的空间具有 **公共** 或 **受保护** 可见性。私人空间不支持它们。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/custom-domain-feature_light.png)

## 设置您的域

您可以在空间设置中的“自定义域”下提交自定义域。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/custom-domain-dns_light.png)

输入您的自定义域后，我们将显示您需要在我们的 DNS 提供商上设置的一些说明。

对于 `www.example.com` 等子域，添加指向 `hf.space` 的 CNAME 记录。
对于像 `example.com` 这样的根级域（也称为顶点），请阅读以下部分。

### 在根级别托管您的空间

#### 选项 1. 将根域指向`hf.space`

使用 `ALIAS` 记录（某些 DNS 提供商称为 `ANAME`）或根部（也称为区域顶点）的 CNAME 扁平化。您的 DNS 提供商查找 `hf.space` 并返回其当前的 IP 地址，因此记录会自动跟踪地址更改。| DNS 提供商 |为 `example.com` 创建的记录 |
| --- | --- |
| [Cloudflare](https://developers.cloudflare.com/dns/cname-flattening/) |在 `@` 处创建一个指向 `hf.space` 的 `CNAME` 并选择 **仅限 DNS**。 Cloudflare 扁平化根 CNAME。 |
| [DNSimple](https://support.dnsimple.com/articles/alias-record/) |在根节点创建一个指向`hf.space`的`ALIAS`。 |
| [Namecheap](https://www.namecheap.com/support/knowledgebase/article.aspx/10128/2237/how-to-create-an-alias-record/) |在 `@` 处创建一个 `ALIAS` 指向 `hf.space`。可用于 BasicDNS、FreeDNS 和 PremiumDNS。 |
| [Porkbun](https://kb.porkbun.com/article/85-how-to-connect-your-root-domain-when-your-web-host-wont-provide-an-ip-address) |选择 **ALIAS - CNAME 扁平化**，将 **Host** 留空，然后输入 `hf.space` 作为答案。 |
| [Google Cloud DNS](https://docs.cloud.google.com/dns/docs/records-overview#alias_records) |使用 gcloud CLI 或 API 在根指向 `hf.space` 创建一个 `ALIAS`。此预览功能需要禁用 DNSSEC 的公共区域。 |

#### 选项 2. 在根设置 A 记录

如果您的 DNS 提供商无法将根别名为外部主机名（例如 AWS Route 53），请将根的 A 记录设置为以下所有三个 IPv4 地址。在这个例子中，`@`代表`example.com`。

```dns
@  IN  A  34.228.148.230
@  IN  A  52.6.65.23
@  IN  A  3.219.13.128
```

### 验证您的域名

提交后，请求将转为“待处理”状态：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/custom-domain-pending_light.png)

正确配置 DNS 后，您将看到“就绪”状态，确认自定义域在您的空间中处于活动状态。如果域名仍处于待处理状态，则[look up your subdomain's CNAME](https://toolbox.googleapps.com/apps/dig/#CNAME/)并检查其目标是否为`hf.space`。对于根域，[look up its A records](https://toolbox.googleapps.com/apps/dig/#A/) 并将地址与`hf.space` 的当前 A 记录进行比较。

## 删除自定义域

只需使用空间设置中“自定义域”右侧的删除按钮即可删除自定义域。您可以在自定义域处于待处理或就绪状态时删除。

### 空间作为 MCP 服务器
https://huggingface.co/docs/hub/spaces-mcp-servers.md