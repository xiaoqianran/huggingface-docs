<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 安全

Hugging Face Hub 提供多种安全功能，以确保您的代码和数据的安全。除了为模型、数据集和空间提供[private repositories](./repositories-settings#private-repositories)之外，该中心还支持访问令牌、资源组、MFA、提交签名、恶意软件扫描等。

Hugging Face 符合 GDPR 规定。如果您需要合同或特定数据存储，我们建议您查看我们的[Team & Enterprise Support](https://huggingface.co/support)。 Hugging Face 还可以通过 [Enterprise Plan](https://huggingface.co/pricing) 提供业务伙伴附录或 GDPR 数据处理协议。 

Hugging Face 也是[SOC2 Type 2 certified](https://us.aicpa.org/interestareas/frc/assuranceadvisoryservices/aicpasoc2report.html)，这意味着我们为客户提供安全认证，并积极监控和修补任何安全漏洞。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/security-soc-1.jpg)

对于任何其他安全问题，请随时向我们发送电子邮件：security@huggingface.co。

## 内容

- [User Access Tokens](./security-tokens)
- [Two-Factor Authentication (2FA)](./security-2fa)
- [Passkeys](./security-passkeys)
- [Git over SSH](./security-git-ssh)
- [Signing commits with GPG](./security-gpg)
- [Single Sign-On (SSO)](./security-sso)
- [Advanced Access Control (Resource Groups)](./security-resource-groups)
- [Malware Scanning](./security-malware)
- [Pickle Scanning](./security-pickle)
- [Secrets Scanning](./security-secrets)
- [Third-party scanner: Protect AI](./security-protectai)
- [Third-party scanner: JFrog](./security-jfrog)

### 用户访问令牌
https://huggingface.co/docs/hub/security-tokens.md

# 用户访问令牌

## 什么是用户访问令牌？

用户访问令牌是向 Hugging Face 服务验证应用程序或笔记本的首选方式。您可以在[settings](https://huggingface.co/settings/tokens)中管理您的访问令牌。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/User-Access-Token.png)访问令牌允许应用程序和笔记本执行由以下所示的角色范围指定的特定操作：

- `fine-grained`：具有此角色的代币可用于提供对特定资源的细粒度访问，例如特定组织中的特定模型或模型。这种类型的令牌在生产环境中非常有用，因为您可以使用自己的令牌，而无需共享对所有资源的访问权限。要通过 API 请求访问 [gated repositories](./models-gated)，请使用具有 **请求访问门控存储库** 权限的细粒度令牌。 `read` 令牌不能用于提交访问请求。

- `read`：具有此角色的令牌只能用于提供对您可以读取的存储库的读取访问权限。这包括您或您所属的组织拥有的公共和私人存储库。如果您只需要从 Hugging Face Hub 读取内容（例如，下载私有模型或进行推理时），请使用此角色。

- `write`：具有此角色的令牌还授予对您有写访问权限的存储库的写访问权限。如果您需要创建内容或将内容推送到存储库（例如，在训练模型或修改模型卡时），请使用此令牌。如果您是具有读/写/管理员角色的组织成员，则您的用户访问令牌将能够根据令牌权限（读/写）和组织成员身份（读/写/管理员）读/写资源。

对于组织的存储库，可以在三个级别授予细粒度的权限：

- **组织范围**：在组织的所有存储库中应用权限（例如，对存储库内容的读取或写入访问权限）。
- **每个资源组**：授予对所选[Resource Groups](./security-resource-groups)中每个存储库的读取或写入访问权限，包括稍后添加到其中的存储库。您可以选择您所属的资源组以及您管理的组织的每个资源组。对于这些存储库，这些权限将取代组织范围的权限。仅当您的组织之一拥有资源组时，才会显示此部分。
- **每个存储库**：仅对特定存储库进行读或写访问。对于选定的存储库，这些权限将替换组织范围和资源组的权限。

## 如何管理用户访问令牌？要创建访问令牌，请转到您的设置，然后单击 [Access Tokens tab](https://huggingface.co/settings/tokens)。单击 **新令牌** 按钮创建新的用户访问令牌。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/new-token.png)

为您的代币选择一个角色和名称，然后瞧 - 您就可以开始了！

您可以通过单击“**管理**”按钮来删除和刷新用户访问令牌。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/delete-token.png)

### 使用链接预填写新令牌表单

您可以使用预先填写表单的查询参数链接到 [huggingface.co/settings/tokens/new](https://huggingface.co/settings/tokens/new)。这对于需要某人创建具有特定权限的令牌的文档、应用程序和代理非常有用：打开链接的人查看预填写的表单并单击 **创建令牌**。在他们创造之前，什么都不会被创造。

例如，[this link](https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=bucket-sync&repos=bucket:username/my-bucket&repoPermissions=repo.write)预填充名为`bucket-sync`的细粒度令牌，该令牌具有对单个存储桶的写访问权限（该存储桶需要存在）：

```
https://huggingface.co/settings/tokens/new?tokenType=fineGrained&displayName=bucket-sync&repos=bucket:username/my-bucket&repoPermissions=repo.write
```

并且 [this one](https://huggingface.co/settings/tokens/new?preset=inference&displayName=my-app) 预填充 **Inference** 预设中的标记：

```
https://huggingface.co/settings/tokens/new?preset=inference&displayName=my-app
```

支持的参数有：|参数|价值|描述 |
|---|---|---|
| `displayName` |任何文字|预填充令牌名称。 |
| `tokenType` | `fineGrained`（默认）、`read` 或 `write` |令牌类型。 |
| `preset` | `read-only`、`inference`、`write`、`ci-cd`、`full-access` 或 `custom` |选择细粒度的权限预设。对于`custom`以外的预设，仅在其之上应用`displayName`、`orgs`和`userScope`；下面的权限参数将被忽略。 |
| `userScope` | `false` |使用预设和`orgs`，仅将预设应用于组织，而无需您自己的帐户的任何权限。 |
| `ownUserPermissions` |权限名称，例如 `repo.content.read` 或 `inference.serverless.write`。可重复。 |您自己的帐户和存储库的权限。 |
| `globalPermissions` | `discussion.write` 或 `post.write`。可重复。 |有权在 Hub 上的任何位置展开讨论和撰写帖子。 |
| `canReadGatedRepos` | `true` |允许令牌读取您有权访问的公共门控存储库。 |
| `orgs` |组织名称。可重复。 |要授予权限的组织。您不属于的组织将被忽略。 |
| `orgPermissions` |权限名称，例如 `repo.content.read` 或 `org.read`。可重复。 |权限应用于`orgs`中的每个组织。 || `repos` | `type:namespace/name`，其中 `type` 为 `model`、`dataset`、`space`、`bucket`、`kernel` 或 `container`。可重复，最多 100 个。令牌范围的存储库。匹配不区分大小写，并且您无法访问的存储库将被默默排除。 |
| `repoPermissions` | `repo.content.read`、`repo.access.read`、`discussion.write` 或 `repo.write`。可重复。 |权限应用于`repos`中的每个存储库。 `repo.write` 还检查 `repo.content.read` 和 `repo.access.read`。如果 `repos` 未选择任何存储库，则忽略。 |

重复一个参数以传递多个值，例如 `repos=model:username/model-a&repos=dataset:username/dataset-b` 以及包含特殊字符的 URL 编码值。未知的权限名称将被忽略，但格式错误的 `repos` 值（未知类型、缺少 `type:` 前缀或超过 100 个值）会导致页面加载失败。如果没有 `preset`，任何权限、`orgs` 或 `repos` 参数都会选择 **自定义** 预设。

## 如何使用用户访问令牌？

有很多方法可以使用用户访问令牌来访问 Hugging Face Hub，为您提供在其上构建出色应用程序所需的灵活性。

用户访问令牌可以是：- 使用**代替密码**通过 git 或基本身份验证访问 Hugging Face Hub。
- 调用 [Inference Providers](https://huggingface.co/docs/inference-providers) 时作为 **不记名令牌** 传递。
- 用于 Hugging Face Python 库，例如 `transformers` 或 `datasets`：

```python
from transformers import AutoModel

access_token = "hf_..."

model = AutoModel.from_pretrained("private/model", token=access_token)
```

> [!警告]
> 尽量不要泄露您的令牌！尽管您始终可以轮换它，但任何人都可以同时读取或写入您的私人存储库，如果令牌已公开，请参阅[Revoking a leaked token](#revoking-a-leaked-token)。

### 最佳实践

我们建议您为每个应用程序或使用情况创建一个访问令牌。例如，您可以拥有一个单独的令牌：

- 本地机器。
- Colab 笔记本。
- 一个很棒的自定义推理服务器。

这样，您就可以使一个令牌失效，而不会影响您的其他用途。

我们还建议仅将细粒度令牌用于生产用途。如果泄露，影响将会减少，并且它们可以在您的组织之间共享，而不会影响您的帐户。例如，如果您的生产应用程序需要对门控模型的读取访问权限，则组织的成员可以请求对该模型的访问权限，然后创建具有对该模型的读取访问权限的细粒度令牌。然后可以在您的生产应用程序中使用该令牌，而无需授予其访问所有私有模型的权限。

### 对于 CI/CD 管道

如果您只需要从 CI/CD 工作流程（GitHub Actions、GitLab CI、CircleCI 等）进行访问，则可以完全避免将访问令牌存储为 CI 机密。请参阅[Trusted Publishers](./trusted-publishers)，它会在每次运行开始时将 CI 提供商的 OpenID Connect (OIDC) 身份令牌交换为短期 Hub 令牌 - 要么是存储库范围（用于发布模型、数据集、空间或内核，或以只读方式拉取它们），要么是用户范围（用于读取您有权访问的门控存储库并获取帐户的速率限制）。

### 对于企业组织

如果您的组织需要以编程方式为成员颁发令牌而不要求每个用户创建自己的令牌，请参阅[OAuth Token Exchange](./oauth#token-exchange-for-organizations-rfc-8693)。此企业计划功能非常适合构建需要代表组织成员访问 Hugging Face 资源的内部平台、CI/CD 管道或自定义集成。## 未使用的代币过期

一年未使用的访问令牌会自动过期，以限制忘记令牌的风险。每次使用代币都会重置一年倒计时。

您将在令牌过期前 30 天收到一封电子邮件，并且令牌将在您的 [Access Tokens settings](https://huggingface.co/settings/tokens) 中显示 **过期** 徽章。要保留它，请在该日期之前使用它。

过期的令牌会显示**无效**徽章并停止工作。您可以随时刷新它们以获取新值，然后在使用令牌的任何地方都需要更新该值。

## 撤销泄露的令牌

如果您自己的令牌之一已泄露，请从设置的[Access Tokens tab](https://huggingface.co/settings/tokens)中删除或刷新它。

如果您发现了其他人的 Hugging Face 访问令牌或 OAuth 令牌，您可以使用 [⟦T81⟧](https://huggingface-openapi.hf.space/#tag/tokens/POST/api/credentials/revoke) 端点使其失效。您不需要对拥有该令牌的帐户或组织拥有任何权限。

```bash
# LEAKED_HF_TOKEN should contain the raw token value to revoke
curl -X POST "https://huggingface.co/api/credentials/revoke" \
  -H "Content-Type: application/json" \
  -d "{\"credentials\": [\"${LEAKED_HF_TOKEN}\"]}"
```

您可以在一次调用中传递`credentials`数组中的多个令牌值，这对于批量报告结果的秘密扫描管道来说很方便。

您还可以使用 `hf` CLI 或 `huggingface_hub` Python 库撤销令牌。两者都不会随请求发送您自己的令牌：

```bash
hf auth revoke hf_xxxx hf_yyyy
```

```python
from huggingface_hub import revoke_tokens

revoke_tokens(["hf_xxxx", "hf_yyyy"])
```每个与现有令牌匹配的提交令牌都会立即失效，并在所有地方停止工作 - 与[organization-level revocation](./enterprise-tokens-management#revoking-via-api)不同，它只会切断令牌对单个组织的访问。令牌的所有者会收到电子邮件通知，需要创建新令牌才能恢复访问权限。

端点还接受通过 [Sign-In with HF](./oauth) 颁发的 OAuth 令牌：访问令牌 (`hf_oauth_...`) 和刷新令牌。每个提交的 OAuth 令牌都会被撤销并停止工作，并且颁发给该令牌的用户会收到电子邮件通知；他们可能需要再次登录该应用程序。撤销刷新令牌也会撤销随其颁发的访问令牌。如果您是 OAuth 应用程序的开发人员，并且想要撤销自己用户的令牌（例如，当他们注销时），请改用应用程序的 [⟦T86⟧](./oauth#revoking-tokens) 端点，该端点不会发送泄漏通知电子邮件。

您还可以撤销泄露的[S3 credentials](./storage-buckets-s3)。将同一 `credentials` 数组中的每个元素作为对象及其访问密钥 ID 和秘密访问密钥传递：

```bash
curl -X POST "https://huggingface.co/api/credentials/revoke" \
  -H "Content-Type: application/json" \
  -d "{\"credentials\": [{\"accessKeyId\": \"${LEAKED_ACCESS_KEY_ID}\", \"secretAccessKey\": \"${LEAKED_SECRET_ACCESS_KEY}\"}]}"
```

有效的 S3 凭证将被删除，并且生成该凭证的访问令牌将失效。当您撤销原始令牌时，从它生成的 S3 凭证也会被删除。无论您提交的任何令牌是否存在，端点总是以`202 Accepted`响应，因此它的响应不能用于探测令牌是否有效。再次提交相同的令牌是无害的：重复调用不会执行任何操作，并且所有者只会收到一次通知。

> [!提示]
> 为了避免泄漏 shell 历史记录或日志中的令牌值，请通过环境变量或文件传递它们，并避免将原始令牌直接粘贴到命令行中。

## 具有代币管理政策的组织中的代币

团队和企业计划的组织可以强制执行令牌策略，这些策略会影响您的令牌在访问该组织的资源时的工作方式。

### 当您的令牌需要批准时（团队和企业组织）

当您创建范围仅限于需要管理员批准的组织的细粒度令牌时，令牌会自动进入 **待处理** 状态。这包括组织的存储库或资源组范围内的令牌。在管理员批准之前，它无法访问该组织的资源。当您的令牌被批准或拒绝时，您将收到电子邮件通知。当您添加该组织的权限、存储库或资源组时，编辑已批准的令牌会将其发送回 **待处理**。

您可以从令牌列表页面检查状态，待处理的令牌在其权限徽章旁边显示橙色沙漏图标，被拒绝或撤销的令牌显示红色感叹号图标。如果您的令牌被拒绝或撤销，令牌的编辑页面上也会出现红色错误横幅。

> [!注意]
> 如果您是组织的管理员，您创建的范围仅限于该组织的细粒度令牌将自动获得批准 - 无需审核步骤。

### 当您的令牌被拒绝时（团队和企业组织）

如果您的令牌被拒绝，您将收到一封电子邮件通知。该令牌保留在您的帐户中，并且仍然可以用于组织外部的资源。被拒绝的令牌稍后可以由管理员批准，从而恢复访问权限，而无需创建新令牌。

当尝试对组织资源使用被拒绝的令牌时，您将收到 `403` 错误。

### 当您的令牌被撤销时（企业组织）撤销是永久性的。与拒绝不同，撤销的令牌无法恢复。如果您的令牌已被撤销，您必须将其删除并创建一个新令牌。如果组织需要管理员批准，新令牌将以待处理状态开始。

当尝试对组织资源使用已撤销的令牌时，您将收到`403`错误，并显示以下消息：_“您的令牌已被组织管理员撤销，您无法再访问组织资源。请联系他们以获取更多信息。”_

撤销仅影响撤销它的组织。该令牌继续对其作用范围内的所有其他资源正常工作。

### 当您的组织仅允许细粒度令牌时（团队和企业组织）

如果您的组织设置了需要细粒度令牌的策略，则在针对该组织的资源使用读/写令牌时，读/写令牌将被拒绝，并出现 `403` 错误。

如果组织豁免现有的读/写令牌，则您在启用豁免之前创建的读/写令牌将继续工作，即使在您刷新它们之后也是如此。随后创建的读/写令牌将被拒绝。参见[Exempting Existing Read/Write Tokens](./enterprise-tokens-management#exempting-existing-readwrite-tokens)。### 当您的组织需要存储库范围的令牌时（企业组织）

如果您的组织需要存储库范围的令牌，则您的细粒度令牌无法拥有整个组织的存储库权限。选择 **存储库权限** 下的特定存储库，或 **资源组权限** 下的资源组。具有组织范围存储库权限的现有令牌将被拒绝，并在该组织的资源上出现 `403` 错误。参见[Require Repository-Scoped Tokens](./enterprise-tokens-management#require-repository-scoped-tokens)。

### 值得信赖的出版商 (CI/CD)
https://huggingface.co/docs/hub/trusted-publishers.md

# 值得信赖的出版商

**从 CI 推送到集线器，而不存储 `HF_TOKEN` 秘密。**

您的 CI 作业使用 CI 提供商提供的短期 OpenID Connect (OIDC) 令牌向 Hugging Face 证明其身份，并作为交换取回短期 Hugging Face 令牌。没有 HF 令牌可以作为秘密存储或轮换。

| |个人访问令牌 |值得信赖的出版商 |
| --- | --- | --- |
|终身|直至撤销 | 1小时|
|存储| CI秘密|没有什么可存储的 |
|旋转|手册|自动，每次运行 |
|如果泄露|有效期至您撤销为止 |最多约 1 小时，范围仅限于一个存储库 |受信任的发布者与 PyPI 的 [Trusted Publishers](https://docs.pypi.org/trusted-publishers/) 和 [npm's Trusted Publishing](https://docs.npmjs.com/trusted-publishers) 的想法相同。

## 简单示例：从 GitHub Actions 发布模型

您在 HF Hub 上维护 `acme/awesome-model`，并希望外部托管的 `acme/awesome-model-training` 存储库（在 GitHub、GitLab 或任何符合 OIDC 的提供商上）中的 CI 推送新的检查点 — 无 `HF_TOKEN` 秘密。

### 1. 在 Hub 上配置受信任的发布者

在 `https://huggingface.co/acme/awesome-model/settings` 上，打开 **受信任的发布者** 并添加：

- **提供者**：GitHub Actions
- **声明**（所有声明都必须匹配才能成功交换）：
  - `repository` = `acme/awesome-model-training`
  - `branch` = `main`
  - `workflow` = `publish.yml`

> [!提示]
> `repository` 单独将发布者范围限定为 GitHub 存储库。添加 `branch` 和/或 `workflow` 也可以将其固定到分支或工作流程文件 - 推荐。

### 2. 将工作流程添加到您的 GitHub 存储库

`.github/workflows/publish.yml`：

```yaml
name: Publish to Hugging Face

on:
  push:
    branches: [main]
  workflow_dispatch:

jobs:
  publish:
    runs-on: ubuntu-latest

    permissions:
      id-token: write  # required so the job can request an OIDC token
      contents: read

    steps:
      - uses: actions/checkout@v4

      - name: Install the hf CLI
        run: |
          curl -LsSf https://hf.co/cli/install.sh | bash
          echo "$HOME/.local/bin" >> "$GITHUB_PATH"

      - name: Upload checkpoint
        env:
          # The HF repo to publish to. For non-model repos, prefix accordingly:
          #   datasets/acme/awesome-dataset, spaces/acme/awesome-space, kernels/acme/awesome-kernel,
          #   containers/acme/awesome-app
          HF_OIDC_RESOURCE: acme/awesome-model
        run: hf upload acme/awesome-model ./checkpoint . --commit-message "Publish from ${GITHUB_SHA::7}"
```

就是这样。在 GitHub Actions 上，`hf` CLI (`huggingface_hub>=1.19.0`) 检测提供者、执行交换并自动使用生成的令牌。您只需设置`HF_OIDC_RESOURCE`。

> [!提示]
> `hf` 安装程序需要 Python 3.10 或更高版本。在没有它的跑步者（一些自托管图像）上，首先添加 [⟦T112⟧](https://github.com/actions/setup-python) 步骤。要将存储库镜像到集线器而不安装任何内容，请使用 [⟦T113⟧](./repositories-github-actions#trusted-publishing) 操作和 `trusted_publishing: true`。> [!提示]
> 在一次运行中发布到多个存储库（例如模型**和**数据集）？每个步骤设置`HF_OIDC_RESOURCE`，以便每个令牌的范围仅限于该步骤推送到的存储库。

#### 其他 CI 提供商

目前，`hf` CLI 仅在 GitHub Actions 上本地生成 ID 令牌。在 GitLab、CircleCI、Bitbucket 或任何其他提供商上，您自己创建 ID 令牌（请参阅[Supported CI providers](#supported-ci-providers)）并通过`HF_OIDC_ID_TOKEN` 传递它 — CLI 直接交换它：

```yaml
# GitLab CI (.gitlab-ci.yml)
publish:
  id_tokens:
    HF_ID_TOKEN:
      aud: https://huggingface.co
  script:
    - curl -LsSf https://hf.co/cli/install.sh | bash
    - export PATH="$HOME/.local/bin:$PATH"
    - HF_OIDC_ID_TOKEN="REDACTED" HF_OIDC_RESOURCE="acme/awesome-model" hf upload acme/awesome-model ./checkpoint .
```

完整的工作示例：

- GitHub 操作 — [⟦T118⟧](https://github.com/coyotte508/publish-to-hf)
- GitLab CI — [⟦T119⟧](https://gitlab.com/coyotte508/publish-to-hf)

## 三种风格：回购发布者、CI/CD 身份和服务帐户发布者|风味 |配置于 |你得到什么 |用它来... |
| --- | --- | --- | --- |
| **回购受信任的发布者** |存储库的**设置 → 受信任的发布者** |具有**对该一个存储库的写入权限**（或[read-only access](#read-only-repo-publishers)）的令牌|从 CI 发布模型、数据集、空间、内核、存储桶或[container image](./containers#pushing-from-github-actions)，或拉取私有模型 |
| **帐户 CI/CD 身份** |您的帐户是 [**Authentication settings → CI/CD Access**](https://huggingface.co/settings/authentication#ci-cd-access) |具有 `gated-repos` 范围的只读令牌，加上 [optional capabilities](#optional-capabilities-for-account-tokens) |阅读**您有权访问的门控存储库，使用您的速率限制，并可选择致电推理提供商或请求从 CI | 访问门控存储库
| **[Service account](./enterprise-service-accounts) 值得信赖的发布者** |组织的 **设置 → 服务帐户 → *服务帐户* → 受信任的发布者** |充当服务帐户的令牌，具有 `gated-repos` 范围加上 [optional capabilities](#optional-capabilities-for-account-tokens) |充当 [organization workload](#service-account-trusted-publishers) 的服务帐户，无需存储长期令牌 |

所有令牌将在 60 分钟后过期。您需要 Hub 存储库上的 **Write** 角色来管理其受信任的发布者。

### 从 CI 访问门控存储库

如果您只需要*读取*门控存储库（例如从作业下载模型），请在[**Authentication settings → CI/CD Access**](https://huggingface.co/settings/authentication#ci-cd-access)下的帐户上添加 CI/CD 身份，而不是在特定存储库上添加 CI/CD 身份，然后使用您的 **用户名** 作为资源。在 **GitHub Actions** 上，`hf` CLI 会为您进行交换，只需设置 `HF_OIDC_RESOURCE`：

```yaml
      - name: Download a gated model
        env:
          HF_OIDC_RESOURCE: your-hf-username
        run: hf download acme/gated-model
```

在 **其他提供商** 上，您自己铸造 ID 令牌（请参阅[Other CI providers](#other-ci-providers)）并通过 `HF_OIDC_ID_TOKEN` 传递它：

```bash
# $ID_TOKEN is the OIDC token your provider minted (e.g. $HF_ID_TOKEN on GitLab)
HF_OIDC_ID_TOKEN="$ID_TOKEN" HF_OIDC_RESOURCE="your-hf-username" hf download acme/gated-model
```

生成的令牌可以读取您有权访问的门控存储库并使用您帐户的速率限制。它**无法**写入任何内容，并且**无法**读取您的私人存储库。要从 CI 中提取私有存储库，请改用 [read-only repo publisher](#read-only-repo-publishers)。

> [!提示]
> 需要令牌本身（对于 `curl`、`git clone` 或读取 `HF_TOKEN` 的工具）？ `hf auth token` 执行交换并将短期令牌打印到标准输出：
>
> ```yaml
>       - name: Get a short-lived HF token
>         env:
>           HF_OIDC_RESOURCE: your-hf-username  # or a repo, e.g. acme/awesome-model
>         run: echo "HF_TOKEN=$(hf auth token)" >> "$GITHUB_ENV"
> ```
>
> 这适用于 CI/CD 身份和存储库发布者 - 令牌的范围为 `HF_OIDC_RESOURCE` 指向的任何内容。

### 只读存储库发布者默认情况下，存储库受信任的发布者会铸造可以推送到存储库的令牌。如果工作负载仅需要“拉取”存储库（例如，从 CI 作业或发行自己的 OIDC 令牌的外部平台下载私有模型或数据集），请在添加发布者时勾选 **只读**。然后，交换的令牌可以读取存储库的内容，但无法写入内容，并且该条目在列表中显示**只读**徽章。这适用于模型、数据集、空间、内核、存储桶和容器映像。

交易所本身没有变化。在仓库中点`HF_OIDC_RESOURCE`（或`resource`）。

```yaml
    permissions:
      id-token: write  # required so the job can request an OIDC token

    steps:
      - name: Download a private model
        env:
          HF_OIDC_RESOURCE: acme/private-model
        run: hf download acme/private-model
```

与其他发布者设置一样，权限在创建时固定。要更改它，请删除发布者并重新添加。

### 帐户令牌的可选功能

来自 CI/CD 身份或 [service account trusted publisher](#service-account-trusted-publishers) 的令牌默认是只读的。添加身份或发布者时，您可以选择额外的功能：- **允许推理提供者调用** — 请参阅 [Calling Inference Providers from CI](#calling-inference-providers-from-ci)。
- **允许请求访问门控存储库** — 交换的代币可以代表账户向[gated repos](./models-gated)提交访问请求，条目在列表中显示**门控访问请求**徽章。不会自动授予任何内容：门控存储库的所有者仍然批准或拒绝每个请求。一旦请求被接受，令牌就可以读取存储库。

存储库发布者没有资格使用这些功能。能力在创造时就已确定；要更改它们，请删除身份或发布者并重新添加。

### 从 CI 调用推理提供程序

要让 CI/CD 身份令牌调用推理提供程序，请在添加身份时勾选 **允许推理提供程序调用** — 交换的令牌除了 `gated-repos` 之外还带有 `inference-api` 范围，并且条目会在列表中显示 **推理** 徽章。

推理使用**记入您的帐户**，就像您自己提出请求一样 - 因此在启用它之前请紧紧固定声明（`repository` *和* `branch` 和/或 `workflow`）。对于服务帐户发布者，设置 `X-HF-Bill-To` 来向您的组织计费（请参阅 [Service account trusted publishers](#service-account-trusted-publishers)）。

```yaml
      - name: Run inference from CI
        env:
          HF_OIDC_RESOURCE: your-hf-username
        run: |
          export HF_TOKEN="$(hf auth token)"
          python inference_script.py
```

### 服务帐户可信发布者> [!警告]
> [Service accounts](./enterprise-service-accounts) 是[Enterprise](https://huggingface.co/enterprise) 和[Enterprise Plus](https://huggingface.co/contact/sales?from=enterprise) 计划的一部分。

组织管理员可以在 [service account](./enterprise-service-accounts) 上配置受信任的发布者。平台发行 OIDC 令牌（GitHub Actions、GitLab CI、Kubernetes、云提供商等）的任何工作负载都可以将其 ID 令牌交换为充当服务帐户的短期令牌，无需存储或轮换长期服务帐户令牌。

交换的令牌在其范围内充当服务帐户。与任何组织成员一样，这些令牌可以读取组织的门控存储库，而无需访问请求。由于服务帐户是组织管理员，因此这还包括 [repos gated for organization members](./models-gated#gate-access-for-organization-members)。仅为您信任且具有该访问权限的工作负载添加受信任的发布者，并严格固定声明。对于最低权限，请使用 [repo trusted publisher](#three-flavors-repo-publishers-cicd-identities-and-service-account-publishers) 代替。

1. 在您的组织设置中，打开 **服务帐户**，选择服务帐户，然后打开 **受信任的发布者** 选项卡。
2. 单击“**添加可信发布者**”，选择提供商（或输入自定义颁发者 URL），然后设置必须匹配的声明。可以选择启用[extra capabilities](#optional-capabilities-for-account-tokens)。
3. 在您的工作负载中，使用服务帐户的 **用户名** 作为资源来交换 ID 令牌。该选项卡显示要使用的确切 `resource=…` 值。```bash
HF_OIDC_ID_TOKEN="$ID_TOKEN" HF_OIDC_RESOURCE="<service-account-username>" hf download acme/gated-model
```

在 GitHub Actions 上，设置`HF_OIDC_RESOURCE`就足够了，至于[CI/CD identities](#accessing-gated-repos-from-ci)。

要知道的事情：

- 交换的令牌是只读的，无法访问私人存储库，包括您组织自己的存储库。对于这些，请使用 [service account token](./enterprise-service-accounts#managing-access-tokens)。
- 一旦服务帐户的访问请求被接受，加上发布者上启用的任何[optional capabilities](#optional-capabilities-for-account-tokens)，交换的令牌还可以读取其他组织的门控存储库。
- 对于**允许推理提供程序调用**，您必须使用 `X-HF-Bill-To: <org>` 标头（`huggingface_hub` / `huggingface.js` 客户端中的`bill_to`）向您的组织收取请求费用。服务帐户没有自己的计费帐户。
- 交换的代币受您组织的 [Network Security](./enterprise-network-security) IP 限制。您组织的 SSO 不适用于他们。
- 删除发布者会停止新的交易，但已发行的代币在过期之前仍然有效。删除服务帐户会立即撤销其令牌。
- 发行者必须可通过公共 HTTPS 访问，以便中心可以获取其 OIDC 发现文档。对于自托管 Kubernetes 集群，公开发布集群的服务帐户颁发者发现文档和密钥。
- 通过交易所获得的代币无法添加或删除可信发布者。您还可以通过API管理这些发布者，在`/api/organizations/{org}/service-accounts/{serviceAccountId}/trusted-publishers`上使用`GET`和`POST`，在`/api/organizations/{org}/service-accounts/{serviceAccountId}/trusted-publishers/{publisherId}`上使用`DELETE`。

## 支持的 CI 提供商

设置 UI 附带了以下提供商的预设，但任何符合 OIDC 的提供商都可以使用（AWS、GCP、Buildkite、您自己的 IdP，...）。

|供应商|发行人 |如何获取ID令牌|
| --- | --- | --- |
| **GitHub 操作** | `https://token.actions.githubusercontent.com` |设置`permissions: id-token: write`，然后使用`audience=https://huggingface.co`调用元数据端点。 [Docs](https://docs.github.com/en/actions/deployment/security-hardening-your-deployments/about-security-hardening-with-openid-connect)。 |
| **亚搏体育appGitLab CI** | `https://gitlab.com`（或您的自托管 URL）|在工作中声明`id_tokens: { HF_ID_TOKEN: { aud: https://huggingface.co } }`；阅读`$HF_ID_TOKEN`。 [Docs](https://docs.gitlab.com/ci/yaml/#id_tokens)。 |
| **圆CI** | `https://oidc.circleci.com/org/<org-uuid>` |使用`$CIRCLE_OIDC_TOKEN_V2`（v2 允许您在项目设置中设置受众）。 [Docs](https://circleci.com/docs/openid-connect-tokens/)。 |
| **Bitbucket 管道** | `https://api.bitbucket.org/2.0/workspaces/<workspace>/pipelines-config/identity/oidc` |在台阶上设置`oidc: true`；阅读`$BITBUCKET_STEP_OIDC_TOKEN`。 [Docs](https://support.atlassian.com/bitbucket-cloud/docs/integrate-pipelines-with-resource-servers-using-oidc/)。 |

一旦您拥有 ID 令牌，跨提供商的交换调用是相同的 - 只有您在集线器端配置的**声明**有所不同。

## 它是如何工作的1. 您的 CI 提供商会创建一个短暂的 **OIDC ID 令牌** 来描述作业（哪个存储库、哪个分支、哪个工作流程……）。
2. 您的工作流程 `POST` 将该令牌连同 `resource`（它想要访问的存储库或用户名）一起发送给 `https://huggingface.co/oauth/token`。
3. Hub 根据您为该资源配置的发布者检查令牌的签名和声明，并返回 Hugging Face 令牌。

```
┌──────────┐  1. mint ID token   ┌──────────┐  2. exchange   ┌────────────┐
│ CI job   │ ─────────────────▶  │ CI OIDC  │ ──────────────▶│ huggingface│
│          │                     │ issuer   │                │  /oauth/   │
│          │ ◀──────────────────────────────────────────────│  token     │
└──────────┘        3. short-lived HF token (valid 1 h)      └────────────┘
```

## API 参考

**端点、请求和响应**

**端点：** `POST https://huggingface.co/oauth/token` 与 `Content-Type: application/json`。

不需要客户端身份验证 - OIDC ID 令牌对请求进行身份验证。兑换遵循[RFC 8693 — OAuth 2.0 Token Exchange](https://www.rfc-editor.org/rfc/rfc8693.html)。

**请求正文：**

|领域|必填 |价值|
| --- | --- | --- |
| `grant_type` |是的 | `urn:ietf:params:oauth:grant-type:token-exchange` |
| `subject_token_type` |是的 | `urn:ietf:params:oauth:token-type:id_token` |
| `subject_token` |是的 |来自 CI 提供商的原始 OIDC ID 令牌 (JWT)。其 `aud` 声明**必须**为 `https://huggingface.co`。 |
| `resource` |是的 |用于用户范围令牌的 Hub 存储库（`namespace/name`、`datasets/namespace/name`、`spaces/namespace/name`、`kernels/namespace/name`、`buckets/namespace/name`、`containers/namespace/name`）或 Hub **用户名**（无斜线）。使用服务帐户的用户名作为充当 [service account](#service-account-trusted-publishers) 的令牌。 |

**成功响应：**

```json
{
  "access_token":      "hf_jwt_…",   // "hf_oauth_…" for user resources
  "token_type":        "bearer",
  "expires_in":        3600,
  "issued_token_type": "urn:ietf:params:oauth:token-type:access_token"
}
```

**错误** — `400 Bad Request` 具有 OAuth 样式主体：| `error` |为什么 |
| --- | --- |
| `invalid_request` |参数丢失/格式错误，或 `resource` 格式错误。 |
| `invalid_grant` |未找到存储库或用户；没有发行商与该发行人匹配；配置的声明不匹配；签名或观众检查失败；帐户被锁定。 |

当 `hf` CLI 执行交换时，故障会显示 `error` 代码以及 `(Request ID: …)` — 在报告问题时包含该请求 ID，以便我们可以在日志中跟踪交换。

## 安全模型

- **令牌是短暂的。** 自交换之日起 60 分钟 — 时钟仅在您调用端点时启动，而不是在工作流程启动时启动。没有刷新令牌；长期工作应该重新调换。
- **回购代币是回购范围的。** `acme/awesome-model` 的代币不能触及 `acme/anything-else`。推送归因于合成的`[OIDC]`系统用户，并参考原始发行者和主题。来自只读发布者的令牌只能读取该存储库。- **用户令牌是只读的。** 默认情况下`gated-repos`范围 - 没有写入，没有私人存储库，没有帐户管理。可选的 `inference-api` 范围添加推理提供程序调用（向您的帐户计费），可选的 `request-gated-repos` 范围允许令牌提交门控存储库访问请求（每个请求仍由存储库所有者批准），但仍然没有写入或私有存储库访问权限。
- **服务帐户令牌遵循相同的模型**，不同之处在于，像任何组织成员一样，它们无需访问请求即可读取组织的门控存储库（包括为组织成员门控的存储库，因为服务帐户是管理员）。它们仍然受到该组织的知识产权限制。
- **声明完全匹配，或者通过提供商预设需要的前缀**（GitHub 的`workflow_ref`）。没有正则表达式。
- **名称声明在首次使用时固定到 ID。** 第一次成功的交换记录每个名称声明背后的不可变 ID（例如 `repository` → `repository_id`），以后的交换必须匹配它。以相同名称重新创建已删除的存储库或组织的人无法使用您的发布商。如果您重新创建自己的 CI 存储库，请删除并重新添加发布者。- **审核日志。** 记录添加或删除发布者，并成功交换更新上次使用的时间。

## 另请参阅

- [User Access Tokens](./security-tokens) — 人类和一次性脚本的正确选择
- [Service Accounts](./enterprise-service-accounts) — 组织拥有的自动化身份
- [OAuth / Sign in with HF](./oauth) — 相同的 `/oauth/token` 端点，用于交互流
- [Managing Spaces with GitHub Actions](./spaces-github-actions)
- [GitHub Actions integration for the Hub](./repositories-github-actions)

### 双因素身份验证
https://huggingface.co/docs/hub/security-2fa.md