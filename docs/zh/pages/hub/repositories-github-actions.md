<!-- huggingface-docs: machine-translated zh-CN from English source -->

# GitHub 操作

您可以使用 [GitHub Actions](https://docs.github.com/en/actions) 自动将 GitHub 存储库同步到 Hugging Face Hub。官方[⟦T3⟧](https://github.com/marketplace/actions/sync-github-to-hugging-face-hub)操作支持同步**模型**、**数据集**和**空间**。

> [!提示]
> 对于无密钥发布 — 无需存储或轮换 `HF_TOKEN` 秘密 — 请参阅下面的 [Trusted Publishing](#trusted-publishing)。

## 设置

1. 创建一个拥抱脸[access token](https://huggingface.co/settings/tokens)，并对目标存储库具有**写入**权限。为了获得更好的安全性，请使用范围仅限于您要同步到的存储库的[fine-grained token](https://huggingface.co/settings/tokens)。
2. 在存储库设置中将令牌添加为名为 `HF_TOKEN` 的 [GitHub secret](https://docs.github.com/en/actions/security-guides/encrypted-secrets#creating-encrypted-secrets-for-an-environment)。
3. 将工作流程文件（例如`.github/workflows/sync-to-hub.yml`）添加到您的存储库。

## 基本用法

```yaml
name: Sync to Hugging Face Hub
on:
  push:
    branches: [main]

jobs:
  sync:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v6
      - uses: huggingface/hub-sync@v0.4.0
        with:
          github_repo_id: ${{ github.repository }}
          huggingface_repo_id: username/repo-name
          hf_token: ${{ secrets.HF_TOKEN }}
```

默认情况下，这会同步到 **Space**。要同步模型或数据集，请设置 `repo_type` 参数：

```yaml
      - uses: huggingface/hub-sync@v0.4.0
        with:
          github_repo_id: ${{ github.repository }}
          huggingface_repo_id: username/my-dataset
          hf_token: ${{ secrets.HF_TOKEN }}
          repo_type: dataset
```

## 值得信赖的出版商

要在不存储 `HF_TOKEN` 密钥的情况下进行同步，请将 GitHub Actions 添加为 [Trusted Publisher](./trusted-publishers) 在现有空间、模型或数据集的设置中，仅限于 GitHub 存储库（最好是分支和工作流程文件）。然后授予作业`id-token: write`并设置`trusted_publishing: true`而不是`hf_token`：

```yaml
jobs:
  sync:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      id-token: write
    steps:
      - uses: actions/checkout@v6
      - uses: huggingface/hub-sync@v0.4.0
        with:
          github_repo_id: ${{ github.repository }}
          huggingface_repo_id: username/repo-name
          trusted_publishing: true
````hf` CLI 将作业的 OIDC 令牌交换为范围为 `repo_type` 和 `huggingface_repo_id` 的短期令牌。受信任的发布者是在现有存储库上配置的，因此该操作不会创建它：`private` 和 `space_sdk` 将被忽略。

## 参数

|参数|必填|默认 |描述 |
|---|---|---|---|
| `github_repo_id` |是的 | — | GitHub 存储库（使用`${{ github.repository }}`）|
| `huggingface_repo_id` |是的 | — | Hub 上的目标存储库 (`username/repo-name`) |
| `hf_token` |除非`trusted_publishing`| — |拥抱具有写入权限的人脸访问令牌 |
| `trusted_publishing` |没有 | `false` |使用[Trusted Publishing](#trusted-publishing)代替`hf_token`（需要`id-token: write`）|
| `repo_type` |没有 | `space` | `space`、`model` 或 `dataset` |
| `space_sdk` |没有 | `gradio` | `gradio`、`streamlit`、`docker` 或 `static`（仅当操作创建空间时）|
| `private` |没有 | `false` |是否将存储库创建为私有 |
| `subdirectory` |没有 | `''`（根）|同步特定子目录（对于 monorepos 很有用）|
| `exclude` |没有 | `''` |要跳过的额外 glob 模式，每行一个 |
| `include` |没有 | `''` | glob 模式的白名单，每行一个：如果设置，则仅上传匹配的文件 |
| `delete_removed` |没有 | `true` |删除上传集之外的 Hub 文件。设置为 `false` 仅添加或更新文件 |
| `hf_version` |没有 |最新 |固定`hf` CLI 版本 || `python_version` |没有 | `>=3.10` | Python 用于运行 `hf` CLI。跑步者的Python匹配时会被重用，否则会下载一个，所以不需要`setup-python`步骤 |

该操作使用 `hf` CLI 将您的文件镜像到 Hub — 它不是 git 到 git 同步。它始终排除根 git 元数据 (`.git*`) 以及嵌套的 `.git/` 和 `.github/` 目录，并镜像删除：从 GitHub 中删除的文件或通过 `include`/`exclude` 过滤掉的文件将从 Hub 中删除，除非 `delete_removed` 是 `false`。

对于更复杂的工作流程（例如构建步骤、自定义上传逻辑），您可以直接在工作流程中安装和使用 [⟦T63⟧ CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)。它需要 Python 3.10 或更高版本：在没有它的运行器上（一些自托管图像），请在安装 `hf` 之前添加 [⟦T64⟧](https://github.com/actions/setup-python) 步骤。

有关特定于空间的指南（文件大小限制、LFS 处理），请参阅 [Managing Spaces with GitHub Actions](./spaces-github-actions)。

### 笔记本
https://huggingface.co/docs/hub/notebooks.md