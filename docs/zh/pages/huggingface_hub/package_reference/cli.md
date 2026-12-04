<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 命令行界面 (CLI)

`huggingface_hub` Python 包附带一个名为 `hf` 的内置 CLI。该工具允许您直接从终端与 Hugging Face Hub 进行交互。例如，您可以登录帐户、创建存储库、上传和下载文件等。它还具有配置计算机或管理缓存的便捷功能。在本指南中，我们将了解 CLI 的主要功能以及如何使用它们。

> [!提示]
> 本指南涵盖了 `hf` CLI 最重要的功能。
> 有关所有命令和选项的完整参考，请参阅 [CLI reference](../package_reference/cli)。

> [!提示]
> 将 `hf` CLI 与 AI 代理一起使用？安装技能并查看[Hugging Face CLI for AI Agents](https://huggingface.co/docs/hub/agents-cli)指南。
> ```bash
> # works with Claude Code, Codex, Cursor, OpenCode, Pi and any agent that loads skills from `.agents/skills`
> hf skills add
> ```
> 独立安装程序会为您安装它（见下文），然后 `hf update` 会刷新它。

## 开始使用

### 独立安装程序（推荐）

您可以使用单个命令安装 `hf` CLI：

在 macOS 和 Linux 上：

```bash
>>> curl -LsSf https://hf.co/cli/install.sh | bash
```

在 Windows 上：

```powershell
>>> powershell -ExecutionPolicy ByPass -c "irm https://hf.co/cli/install.ps1 | iex"
```

安装程序还会在全球范围内安装 [⟦T82⟧ skill](https://huggingface.co/docs/hub/agents-cli)，供 Claude Code 和任何读取 `~/.agents/skills` 的代理使用。通过 `--exclude-skill` 跳过它：

```bash
>>> curl -LsSf https://hf.co/cli/install.sh | bash -s -- --exclude-skill
```

```powershell
>>> powershell -ExecutionPolicy ByPass -c "& ([scriptblock]::Create((irm https://hf.co/cli/install.ps1))) -ExcludeSkill"
```

安装后，您可以检查 CLI 是否设置正确：

```bash
>>> hf --help
Usage: hf [OPTIONS] COMMAND [ARGS]...

  Hugging Face Hub CLI

Options:
  --skills              Print the `hf-cli` SKILL.md to stdout (alias for `hf skills preview`).
  --install-completion  Install completion for the current shell.
  --show-completion     Show completion for the current shell, to copy it or customize the installation.
  -h, --help            Show this message and exit.

Main commands:
  auth                 Manage authentication (login, logout, etc.).
  buckets              Commands to interact with buckets.
  cache                Manage local cache directory.
  collections          Interact with collections on the Hub.
  datasets             Interact with datasets on the Hub.
  download             Download files from the Hub.
  endpoints            Manage Hugging Face Inference Endpoints.
  extensions           Manage hf CLI extensions.
  jobs                 Run and manage Jobs on the Hub.
  models               Interact with models on the Hub.
  papers               Interact with papers on the Hub.
  repos                Manage repos on the Hub.
  skills               Manage skills for AI assistants.
  spaces               Interact with spaces on the Hub.
  sync                 Sync files between local directory and a bucket.
  upload               Upload a file or a folder to the Hub.

Help commands:
  env      Print information about the environment.
  version  Print information about the hf version.
```如果 CLI 安装正确，您应该会看到 CLI 中所有可用选项的列表。如果您收到诸如`command not found: hf`之类的错误消息，请参阅[Installation](../installation)指南。

> [!提示]
> `--help` 选项对于获取有关命令的更多详细信息非常方便。您可以随时使用它来列出所有可用选项及其详细信息。例如，`hf upload --help`提供了有关如何使用 CLI 上传文件的更多信息。

### 使用紫外线

使用 `hf` CLI 最简单的方法是使用 [⟦T89⟧](https://docs.astral.sh/uv/concepts/tools/)。它始终在隔离环境中运行最新版本 - 无需安装！

确保首先安装`uv`。有关说明，请参阅[uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)。

然后直接使用CLI：

```bash
>>> uvx hf auth login
>>> uvx hf download
>>> uvx hf ...
```

> [!提示]
> `uvx hf` 使用[⟦T92⟧ PyPI package](https://pypi.org/project/hf/)。

### 使用 pip 安装

CLI 还随核心 `huggingface_hub` 包一起提供：

```bash
>>> pip install -U "huggingface_hub"
```

### 使用自制软件

您还可以使用 [Homebrew](https://brew.sh/) 安装 CLI：

```bash
>>> brew install hf
```

查看 Homebrew Huggingface 页面 [here](https://formulae.brew.sh/formula/hf) 了解更多详细信息。

### 更新中

要升级到最新版本，请运行：

```bash
>>> hf update
```这会检测`hf`的安装方式（Homebrew、独立安装程序或 pip）并运行匹配的更新命令。如果全局安装了`hf-cli`技能，它也会被刷新，以便代理看到新的命令界面。如果不是，它会保持卸载状态：如果您跳过或删除它，更新永远不会将其恢复。

默认情况下，当 PyPI 上有更新版本时，CLI 还会向 stderr 打印一行黄色警告。要使其静音（例如在离线 CI 中），请设置 `HF_HUB_DISABLE_UPDATE_CHECK=1`。

## 输出格式

大多数 `hf` 命令接受同一组全局格式化标志。它们记录在每个 `--help` 页面的专用 `Formatting options` 部分中，并且可以添加到任何命令中，而无需为每个命令声明它们：|旗帜|同等|描述 |
| ---- | ---------- | ----------- |
| `--format <value>` | — |明确选择输出格式。接受的值：`auto`（默认）、`human`、`agent`、`json`、`quiet`。 |
| `--json` | `--format json` |打印结构化 JSON。对于通过管道输送到 `jq` 或其他脚本很有用。 |
| `-q`、`--quiet` | `--format quiet` |仅打印 ID（每行一个）。对于将 ID 通过管道传输到其他命令中非常有用。 |
| `--no-truncate` | — |在人类表格中显示完整值，而不是使用 `...` 缩短长值。该表可能会溢出终端宽度。使用 `--format json` 进行列表/字典列的结构化输出。 |

`auto`（默认）为交互式终端选​​择`human`，当 AI 代理调用 CLI 时选择`agent`。 `human` 添加颜色和漂亮的表格； `agent` 生成不截断的制表符分隔值； `json` 发出一个紧凑的 JSON 对象或数组。混合两个输出模式标志（例如 `--json` 与 `--format human`）会引发使用错误。人类表格会自动适应您的终端宽度：仅当自然宽度溢出屏幕时，最宽的列才会缩短（因此在宽终端上，您通常会看到没有`...`的完整值）。通过 `--no-truncate` 强制使用全值，无论宽度如何；使用 `--format json` 进行列表/字典列的结构化输出。

```bash
# JSON output for scripting
>>> hf models ls --search bert --limit 2 --json | jq '.[].id'

# IDs only, one per line
>>> hf collections ls --owner nvidia -q
nvidia/nemotron-supervised-fine-tuning-69eab9824c9120a3a3b1e25e
nvidia/nvidia-nemotron-v3-69388dda16167bb1607171ea
```

> [!提示]

## hf 身份验证登录

在许多情况下，您必须登录 Hugging Face 帐户才能与 Hub 交互（下载私人存储库、上传文件、创建 PR 等）。为此，请在终端中运行以下命令：

```bash
>>> hf auth login
```

如果您已经登录，该命令会再次让您登录：新令牌将与现有令牌一起保存并成为活动令牌。使用`hf auth switch`切换回来。

默认情况下，该命令会使用浏览器登录：它会打印 URL 和短代码。打开 URL，输入代码，批准请求，CLI 将检索访问令牌并将其保存在您的计算机上。令牌会在一段时间后过期，但只要您继续使用它就会自动刷新。

```
? How would you like to log in?  [Use arrows, Enter to confirm]
> Log in with your browser
  Paste an access token

    Open this URL in your browser:
        https://huggingface.co/oauth/device

    And enter the code: ABCD-EFGH

    Waiting for authorization...
Token is valid.
The token `oauth-wauplin` has been saved to /home/wauplin/.cache/huggingface/stored_tokens
Your token has been saved to /home/wauplin/.cache/huggingface/token
Login successful.
```您还可以选择以交互方式（选择*粘贴访问令牌*）或直接从命令行粘贴从 [Settings page](https://huggingface.co/settings/tokens) 生成的 [User Access Token](https://huggingface.co/docs/hub/security-tokens)。为了更安全，我们建议将您的令牌作为环境变量传递，以避免将其粘贴到命令历史记录中。

```bash
# Or using an environment variable
>>> hf auth login --token $HF_TOKEN --add-to-git-credential
Token is valid (permission: write).
The token `token_name` has been saved to /home/wauplin/.cache/huggingface/stored_tokens
Your token has been saved in your configured git credential helpers (store).
Your token has been saved to /home/wauplin/.cache/huggingface/token
Login successful
The current active token is: `token_name`
```

当由 AI 代理（自动检测或使用`--format agent`）运行时，该命令永远不会提示：它运行浏览器流程并打印代理可以转发给用户的简单指令，然后等待授权：

```bash
>>> hf auth login --format agent
Ask the user to open https://huggingface.co/oauth/device in a browser and enter the code ABCD-EFGH. The code expires in 900 seconds. Waiting for authorization...
Login successful: logged in as wauplin (token saved as 'oauth-wauplin').
```

`hf auth login` 是交互式的，因此不支持 `--format json` 和 `--format quiet`：通过 `--token` 进行脚本化、非交互式登录。

有关身份验证的更多详细信息，请查看[this section](../quick-start#authentication)。

## hf auth whoami

如果您想知道您是否已登录，可以使用`hf auth whoami`。它会在 Hub 上打印您的用户名和您所属的组织：

```bash
>>> hf auth whoami
✓ Logged in
  user: Wauplin
  orgs: huggingface,hf-internal-testing,templates
```

使用 `--raw` 将来自 Hub 的原始 whoami 响应打印为 JSON，包括令牌的角色和细粒度权限 (`auth.accessToken`)（如果适用）：

```bash
>>> hf auth whoami --raw
{
  "type": "user",
  "name": "Wauplin",
  ...
  "auth": {
    "type": "access_token",
    "accessToken": {
      "displayName": "my-token",
      "role": "fineGrained",
      "fineGrained": {...}
    }
  }
}
```

如果您没有登录，将会打印一条错误消息。

## hf 身份验证注销该命令将您注销。实际上，它将删除您计算机上存储的所有令牌。如果要删除特定令牌，可以指定令牌名称作为参数。

如果您使用 `HF_TOKEN` 环境变量登录（请参阅 [reference](../package_reference/environment_variables#hftoken)），此命令不会让您注销。如果是这种情况，您必须在计算机配置中取消设置环境变量。

## hf 授权撤销

如果您遇到泄漏的令牌（在存储库、日志、粘贴的片段中……），您可以立即使用 `hf auth revoke` 撤销它。任何持有令牌原始价值的人都可以撤销它：您不需要登录，令牌的所有者就会收到一封电子邮件。您自己的令牌永远不会随此请求一起发送。

```bash
>>> hf auth revoke hf_xxx hf_yyy
✓ Revocation requested for 2 token(s)
  count: 2
```

集线器不会说明令牌是否存在：传递给命令的任何有效令牌都会被撤销。 Python 中的 [revoke_tokens()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.revoke_tokens) 也提供了同样的功能。

## 高频下载

使用`hf download`命令直接从Hub下载文件。在内部，它使用 [Download](./download) 指南中描述的相同 [hf_hub_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.hf_hub_download) 和 [snapshot_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.snapshot_download) 帮助程序，并将返回的路径打印到终端。在下面的示例中，我们将介绍最常见的用例。要获得可用选项的完整列表，您可以运行：

```bash
hf download --help
```### 下载单个文件

要从存储库下载单个文件，只需提供 repo_id 和文件名，如下所示：

```bash
>>> hf download gpt2 config.json
downloading https://huggingface.co/gpt2/resolve/main/config.json to /home/wauplin/.cache/huggingface/hub/tmpwrq8dm5o
(…)ingface.co/gpt2/resolve/main/config.json: 100%|██████████████████████████████████| 665/665 [00:00<00:00, 2.49MB/s]
/home/wauplin/.cache/huggingface/hub/models--gpt2/snapshots/11c5a3d5811f50298f278a704980280950aedb10/config.json
```

该命令将始终在最后一行打印本地计算机上文件的路径。

要下载位于存储库子目录中的文件，您应该以 posix 格式提供存储库中文件的路径，如下所示：

```bash
>>> hf download HiDream-ai/HiDream-I1-Full text_encoder/model.safetensors
```

### 下载整个存储库

在某些情况下，您只想从存储库下载所有文件。只需指定 repo id 即可完成此操作：

```bash
>>> hf download HuggingFaceH4/zephyr-7b-beta
Fetching 23 files:   0%|                                                | 0/23 [00:00<?, ?it/s]
...
...
/home/wauplin/.cache/huggingface/hub/models--HuggingFaceH4--zephyr-7b-beta/snapshots/3bac358730f8806e5c3dc7c7e19eb36e045bf720
```

### 下载多个文件

您还可以使用单个命令从存储库下载文件的子集。这可以通过两种方式完成。如果您已经有了要下载的文件的精确列表，您只需按顺序提供它们即可：

```bash
>>> hf download gpt2 config.json model.safetensors
Fetching 2 files:   0%|                                                                        | 0/2 [00:00<?, ?it/s]
downloading https://huggingface.co/gpt2/resolve/11c5a3d5811f50298f278a704980280950aedb10/model.safetensors to /home/wauplin/.cache/huggingface/hub/tmpdachpl3o
(…)8f278a7049802950aedb10/model.safetensors: 100%|██████████████████████████████| 8.09k/8.09k [00:00<00:00, 40.5MB/s]
Fetching 2 files: 100%|████████████████████████████████████████████████████████████████| 2/2 [00:00<00:00,  3.76it/s]
/home/wauplin/.cache/huggingface/hub/models--gpt2/snapshots/11c5a3d5811f50298f278a704980280950aedb10
```

另一种方法是使用 `--include` 和 `--exclude` 提供模式来过滤要下载的文件。例如，如果要下载 [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) 中的所有 safetensors 文件，除了 FP16 精度的文件：

```bash
>>> hf download stabilityai/stable-diffusion-xl-base-1.0 --include "*.safetensors" --exclude "*.fp16.*"*
Fetching 8 files:   0%|                                                                         | 0/8 [00:00<?, ?it/s]
...
...
Fetching 8 files: 100%|█████████████████████████████████████████████████████████████████████████| 8/8 (...)
/home/wauplin/.cache/huggingface/hub/models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/462165984030d82259a11f4367a4eed129e94a7b
```

### 下载数据集、空间或内核

上面的示例展示了如何从模型存储库下载。要下载数据集、Space 或内核，请使用 `--repo-type` 选项：```bash
# https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k
>>> hf download HuggingFaceH4/ultrachat_200k --repo-type dataset

# https://huggingface.co/spaces/HuggingFaceH4/zephyr-chat
>>> hf download HuggingFaceH4/zephyr-chat --repo-type space

...
```

### 下载特定版本

上面的示例展示了如何从主分支上的最新提交下载。要从特定修订版（提交哈希、分支名称或标签）下载，请使用 `--revision` 选项：

```bash
>>> hf download bigcode/the-stack --repo-type dataset --revision v1.1
...
```

### 使用 hf:// URI

您可以提供单个 `hf://` URI，而不是将存储库类型、修订版和文件路径作为单独的参数和选项传递。 URI 立即对所有内容进行编码，遵循语法 `hf://[<TYPE>/]<ID>[@<REVISION>][/<PATH>]`（有关完整语法，请参阅 [HF URIs reference](../package_reference/hf_uris)）：

```bash
# Equivalent to: hf download bigcode/the-stack --repo-type dataset --revision v1.1
>>> hf download hf://datasets/bigcode/the-stack@v1.1

# Download a single file from a specific revision
>>> hf download hf://datasets/HuggingFaceM4/FineVision@refs/pr/1/data/train.parquet

# Download a subfolder (note the trailing slash)
>>> hf download hf://datasets/HuggingFaceM4/FineVision/art/

# A bare id still works and defaults to a model repo
>>> hf download hf://openai-community/gpt2/config.json
```

当给定 URI 时，也无法设置 `--repo-type` 和 `--revision`，因为它们已经是 URI 的一部分（否则会引发错误），并且嵌入在 URI 中的文件路径无法与位置文件名组合。路径上的尾随 `/` 表示子文件夹（与位置参数一样）。包含 `/` 的分支名称必须进行 URL 编码为 `%2F`（例如 `hf://my-org/my-model@feature%2Ffoo`）。

### 下载到本地文件夹

从集线器下载文件的推荐（也是默认）方法是使用缓存系统。但是，在某些情况下，您想要下载文件并将其移动到特定文件夹。这对于使工作流程更接近 git 命令提供的功能很有用。您可以使用 `--local-dir` 选项来做到这一点。将在本地目录的根目录下创建一个 `.cache/huggingface/` 文件夹，其中包含有关下载文件的元数据。如果文件已经是最新的，这可以防止重新下载文件。如果元数据已更改，则下载新的文件版本。这使得`local-dir`针对仅拉取最新更改进行了优化。

> [!提示]
> 有关如何下载到本地文件的更多详细信息，请查看 [download](./download#download-files-to-a-local-folder) 指南。

```bash
>>> hf download adept/fuyu-8b model-00001-of-00002.safetensors --local-dir fuyu
...
fuyu/model-00001-of-00002.safetensors
```

### 试运行模式

在某些情况下，您希望在实际下载之前检查将下载哪些文件。您可以使用 `--dry-run` 参数进行检查。它列出了存储库上要下载的所有文件，并检查它们是否已下载。这可以了解必须下载的文件数量及其大小。

```sh
>>> hf download openai-community/gpt2 --dry-run
[dry-run] Fetching 26 files: 100%|█████████████| 26/26 [00:04<00:00,  6.26it/s]
[dry-run] Will download 11 files (out of 26) totalling 5.6G.
File                              Bytes to download
--------------------------------- -----------------
.gitattributes                    -
64-8bits.tflite                   125.2M
64-fp16.tflite                    248.3M
64.tflite                         495.8M
README.md                         -
config.json                       -
flax_model.msgpack                497.8M
generation_config.json            -
merges.txt                        -
model.safetensors                 548.1M
onnx/config.json                  -
onnx/decoder_model.onnx           653.7M
onnx/decoder_model_merged.onnx    655.2M
onnx/decoder_with_past_model.onnx 653.7M
onnx/generation_config.json       -
onnx/merges.txt                   -
onnx/special_tokens_map.json      -
onnx/tokenizer.json               -
onnx/tokenizer_config.json        -
onnx/vocab.json                   -
pytorch_model.bin                 548.1M
rust_model.ot                     702.5M
tf_model.h5                       497.9M
tokenizer.json                    -
tokenizer_config.json             -
vocab.json                        -
```

欲了解更多详情，请查看[download guide](./download#dry-run-mode)。

###指定缓存目录

如果不使用`--local-dir`，所有文件都会默认下载到`HF_HOME`[environment variable](../package_reference/environment_variables#hfhome)定义的缓存目录中。您可以使用 `--cache-dir` 指定自定义缓存：

```bash
>>> hf download adept/fuyu-8b --cache-dir ./path/to/cache
...
./path/to/cache/models--adept--fuyu-8b/snapshots/ddcacbcf5fdf9cc59ff01f6be6d6662624d9c745
```

### 指定一个令牌要访问私有或封闭的存储库，您必须使用令牌。默认情况下，将使用本地保存的令牌（使用`hf auth login`）。如果您想显式进行身份验证，请使用 `--token` 选项：

```bash
>>> hf download gpt2 config.json --token=hf_****
/home/wauplin/.cache/huggingface/hub/models--gpt2/snapshots/11c5a3d5811f50298f278a704980280950aedb10/config.json
```

### 安静模式

默认情况下，`hf download`命令将是详细的。它将打印警告消息、有关下载文件的信息和进度条等详细信息。如果您想消除所有这些，请使用 `--quiet` 选项。仅打印最后一行（即下载文件的路径）。如果您想将输出传递给脚本中的另一个命令，这可能非常有用。

```bash
>>> hf download gpt2 --quiet
/home/wauplin/.cache/huggingface/hub/models--gpt2/snapshots/11c5a3d5811f50298f278a704980280950aedb10
```

### 下载超时

在连接速度较慢的计算机上，您可能会遇到如下超时问题：

```bash
`httpx2.TimeoutException: (TimeoutException("HTTPSConnectionPool(host='cdn-lfs-us-1.huggingface.co', port=443): Read timed out. (read timeout=10)"), '(Request ID: a33d910c-84c6-4514-8362-c705e2039d38)')`
```

为了缓解此问题，您可以将 `HF_HUB_DOWNLOAD_TIMEOUT` 环境变量设置为更高的值（默认值为 10）：

```bash
export HF_HUB_DOWNLOAD_TIMEOUT=30
```

欲了解更多详情，请查看[environment variables reference](../package_reference/environment_variables#hfhubdownloadtimeout)。并重新运行您的下载命令。

## 高频上传

使用`hf upload`命令直接将文件上传到Hub。在内部，它使用与 [Upload](./upload) 指南中描述的相同的 [upload_file()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_file) 和 [upload_folder()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_folder) 帮助器。在下面的示例中，我们将介绍最常见的用例。要获得可用选项的完整列表，您可以运行：

```bash
>>> hf upload --help
```### 上传整个文件夹

该命令的默认用法是：

```bash
# Usage:  hf upload [repo_id] [local_path] [path_in_repo]
```

要上传存储库根目录下的当前目录，请使用：

```bash
>>> hf upload my-cool-model . .
https://huggingface.co/Wauplin/my-cool-model/tree/main/
```

> [!提示]
> 如果存储库尚不存在，则会自动创建。

您还可以上传特定文件夹：

```bash
>>> hf upload my-cool-model ./models .
https://huggingface.co/Wauplin/my-cool-model/tree/main/
```

最后，您可以将文件夹上传到存储库上的特定目的地：

```bash
>>> hf upload my-cool-model ./path/to/curated/data /data/train
https://huggingface.co/Wauplin/my-cool-model/tree/main/data/train
```

### 上传单个文件

您还可以通过设置 `local_path` 指向您计算机上的文件来上传单个文件。如果是这种情况，`path_in_repo`是可选的，并且默认为本地文件的名称：

```bash
>>> hf upload Wauplin/my-cool-model ./models/model.safetensors
https://huggingface.co/Wauplin/my-cool-model/blob/main/model.safetensors
```

如果要上传单个文件到特定目录，请相应设置`path_in_repo`：

```bash
>>> hf upload Wauplin/my-cool-model ./models/model.safetensors /vae/model.safetensors
https://huggingface.co/Wauplin/my-cool-model/blob/main/vae/model.safetensors
```

### 上传多个文件

要一次从文件夹上传多个文件而不上传整个文件夹，请使用 `--include` 和 `--exclude` 模式。它还可以与 `--delete` 选项结合使用，在上传新文件的同时删除存储库上的文件。在下面的例子中，我们通过删除远程文件并上传除`/logs`中的文件之外的所有文件来同步本地空间：

```bash
# Sync local Space with Hub (upload new files except from logs/, delete removed files)
>>> hf upload Wauplin/space-example --repo-type=space --exclude="/logs/*" --delete="*" --commit-message="Sync local Space with Hub"
...
```

### 上传到数据集或空间

要上传到数据集或空间，请使用 `--repo-type` 选项：

```bash
>>> hf upload Wauplin/my-cool-dataset ./data /train --repo-type=dataset
...
```

### 上传到组织要将内容上传到组织拥有的存储库而不是个人存储库，您必须在 `repo_id` 中明确指定：

```bash
>>> hf upload MyCoolOrganization/my-cool-model . .
https://huggingface.co/MyCoolOrganization/my-cool-model/tree/main/
```

### 上传到特定版本

默认情况下，文件上传到`main`分支。如果要将文件上传到另一个分支或引用，请使用 `--revision` 选项：

```bash
# Upload files to a PR
>>> hf upload bigcode/the-stack . . --repo-type dataset --revision refs/pr/104
...
```

**注意：**如果`revision`不存在且`--create-pr`未设置，则会从`main`分支自动创建一个分支。

### 使用 hf:// URI

与 `hf download` 一样，目标可以表示为遵循语法 `hf://[<TYPE>/]<ID>[@<REVISION>][/<PATH>]` 的单个 `hf://` URI（有关完整语法，请参阅 [HF URIs reference](../package_reference/hf_uris)）。存储库类型、修订版本和 `path_in_repo` 均从 URI 中读取：

```bash
# Equivalent to: hf upload Wauplin/my-cool-dataset ./train.csv data/train.csv --repo-type dataset --revision my-branch
>>> hf upload hf://datasets/Wauplin/my-cool-dataset@my-branch/data/train.csv ./train.csv

# Upload a whole folder to the root of a model repo
>>> hf upload hf://Wauplin/my-cool-model ./models
```

当给定 URI 时，也无法设置 `--repo-type` 和 `--revision`，因为它们已经是 URI 的一部分（否则会引发错误），并且嵌入在 URI 中的路径无法与 `path_in_repo` 参数组合。

### 上传并创建 PR

如果您没有推送到存储库的权限，则必须打开 PR 并让作者知道您想要进行的更改。这可以通过设置 `--create-pr` 选项来完成：

```bash
# Create a PR and upload the files to it
>>> hf upload bigcode/the-stack . . --repo-type dataset --revision refs/pr/104
https://huggingface.co/datasets/bigcode/the-stack/blob/refs%2Fpr%2F104/
```

### 定期上传在某些情况下，您可能希望将定期更新推送到存储库。例如，如果您正在训练模型并且希望每 10 分钟上传一次日志文件夹，则这非常有用。您可以使用 `--every` 选项来执行此操作：

```bash
# Upload new logs every 10 minutes
hf upload training-model logs/ --every=10
```

### 指定提交消息

使用 `--commit-message` 和 `--commit-description` 为您的提交设置自定义消息和描述，而不是默认的消息和描述

```bash
>>> hf upload Wauplin/my-cool-model ./models . --commit-message="Epoch 34/50" --commit-description="Val accuracy: 68%. Check tensorboard for more details."
...
https://huggingface.co/Wauplin/my-cool-model/tree/main
```

### 指定一个令牌

要上传文件，您必须使用令牌。默认情况下，将使用本地保存的令牌（使用`hf auth login`）。如果您想显式进行身份验证，请使用 `--token` 选项：

```bash
>>> hf upload Wauplin/my-cool-model ./models . --token=hf_****
...
https://huggingface.co/Wauplin/my-cool-model/tree/main
```

### 安静模式

默认情况下，`hf upload`命令将是详细的。它将打印警告消息、有关上传文件的信息和进度条等详细信息。如果您想消除所有这些，请使用 `--quiet` 选项。仅打印最后一行（即上传文件的 URL）。如果您想将输出传递给脚本中的另一个命令，这可能非常有用。

```bash
>>> hf upload Wauplin/my-cool-model ./models . --quiet
https://huggingface.co/Wauplin/my-cool-model/tree/main
```

## 高频桶使用 `hf buckets` 管理 Hugging Face Hub 上的存储桶。 Buckets 在 Hugging Face 上提供类似 S3 的对象存储，由 Xet 存储后端提供支持。与存储库（基于 git 并跟踪文件历史记录）不同，存储桶是远程对象存储容器，专为具有内容可寻址重复数据删除功能的大型文件而设计。它们专为需要简单、快速、可变存储的用例而设计，例如存储训练检查点、日志、中间工件或任何不需要版本控制的大型文件集合。在下面的示例中，我们将介绍最常见的用例。如需完整指南，请参阅[Buckets guide](./buckets)。

### 创建一个桶

要创建新存储桶，请使用`hf buckets create`。默认情况下，该存储桶将在您的命名空间下创建：

```bash
>>> hf buckets create my-bucket
```

您还可以使用 `--private` 标志创建私有存储桶：

```bash
>>> hf buckets create my-bucket --private
```

### 列出并检查存储桶

要列出所有存储桶，请使用 `hf buckets list`（或其简写形式 `hf buckets ls`）。您还可以列出特定组织中的存储桶：

```bash
>>> hf buckets list
ID                   PRIVATE       SIZE TOTAL_FILES CREATED_AT
-------------------- ------- ---------- ----------- ----------
username/my-bucket                   32           5 2026-02-16
username/checkpoints         117609095         700 2026-02-13
username/logs                321757477        2000 2026-02-13

# Human-readable sizes
>>> hf buckets list -h
ID                   PRIVATE     SIZE TOTAL_FILES CREATED_AT
-------------------- ------- -------- ----------- ----------
username/my-bucket               32 B           5 2026-02-16
username/checkpoints         117.6 MB         700 2026-02-13
username/logs                321.8 MB        2000 2026-02-13

# List buckets in a specific namespace
>>> hf buckets ls my-org

# Filter buckets by name
>>> hf buckets list --search "checkpoint"
```

要获取有关特定存储桶的详细信息（以 JSON 形式返回），请使用 `hf buckets info`：

```bash
>>> hf buckets info username/my-bucket
{
  "id": "username/my-bucket",
  "private": false,
  "created_at": "2026-02-16T15:28:32+00:00",
  "size": 32,
  "total_files": 5
}
```

### 更改存储桶可见性

要在私有和公共之间切换存储桶，请使用 `hf buckets settings`：

```bash
# Make a bucket private
>>> hf buckets settings username/my-bucket --private

# Make it public again
>>> hf buckets settings username/my-bucket --public
```### 删除一个桶

要删除存储桶，请使用`hf buckets delete`。除非您通过`--yes`，否则系统会提示您确认：

```bash
>>> hf buckets delete username/my-bucket --yes
```

### 删除文件

使用`hf buckets remove`（或其简写`hf buckets rm`）从存储桶中删除文件。

要删除单个文件，请指定其路径：

```bash
>>> hf buckets rm username/my-bucket/old-model.bin
```

要删除某个前缀下的所有文件，请使用 `--recursive`：

```bash
>>> hf buckets rm username/my-bucket/logs/ --recursive
```

您还可以定位存储桶中不带前缀的所有文件：

```bash
>>> hf buckets rm username/my-bucket --recursive --include "*.tmp"
```

使用 `--dry-run` 预览将要删除的内容，而无需实际删除任何内容：

```bash
>>> hf buckets rm username/my-bucket/checkpoints/ --recursive --dry-run
```

### 浏览文件

使用 `hf buckets list` 和存储桶 ID 来列出存储桶中的文件：

```bash
>>> hf buckets list username/my-bucket
        2048  2026-01-15 10:30:00  big.bin
           5  2026-01-15 10:30:00  file.txt
              2026-01-15 10:30:00  sub/
```

添加 `-R` 用于递归列表，添加 `-h` 用于人类可读的文件大小和短日期。您还可以使用 `--tree` 显示 ASCII 树视图，或使用 `--tree --quiet` 来显示没有元数据的干净树：

```bash
# Recursive with human-readable sizes
>>> hf buckets list username/my-bucket -R -h
      2.0 KB         Jan 15 10:30  big.bin
         5 B         Jan 15 10:30  file.txt
        14 B         Jan 15 10:30  sub/nested.txt
         4 B         Jan 15 10:30  sub/deep/file.txt

# Tree with human-readable sizes
>>> hf buckets list username/my-bucket --tree -h -R
2.0 KB  Jan 15 10:30  ├── big.bin
   5 B  Jan 15 10:30  ├── file.txt
                      └── sub/
                          ├── deep/
   4 B  Jan 15 10:30  │       └── file.txt
  14 B  Jan 15 10:30  └── nested.txt

# Clean tree without metadata
>>> hf buckets list username/my-bucket --tree --quiet -R
├── big.bin
├── file.txt
└── sub/
    ├── deep/
    │   └── file.txt
    └── nested.txt
```

要按前缀过滤，请将前缀附加到存储桶路径：

```bash
>>> hf buckets list username/my-bucket/sub -R
```

### 复制文件

使用 `hf cp` 在本地计算机、存储库和存储桶之间复制单个文件。源和目标都可以是本地路径、`hf://` URI（存储库或存储桶）或`-`（stdin/stdout）。> [!提示]
> `hf cp` 接受存储库和存储桶。分组命令限制远程端点：对存储库使用`hf repos cp`，对存储桶使用`hf buckets cp`。对于下载，源决定使用哪个命令。对于 Hub 位置之间的上传和复制，请使用目标。

上传文件（本地 → 存储库或存储桶）：

```bash
# To a repository
>>> hf cp ./model.safetensors hf://username/my-model/model.safetensors

# To a bucket (uses the local filename when the destination ends with /)
>>> hf cp ./data.csv hf://buckets/username/my-bucket/logs/
```

下载文件（存储库或存储桶 → 本地）：

```bash
# From a repository
>>> hf cp hf://datasets/username/my-dataset@refs/pr/1/data.csv ./data.csv

# From a bucket, to the current directory (destination omitted)
>>> hf cp hf://buckets/username/my-bucket/config.json
```

您还可以使用 `-` 流式传输到标准输出或从标准输入：

```bash
# Download to stdout
>>> hf cp hf://buckets/username/my-bucket/config.json - | jq .

# Upload from stdin
>>> echo "hello" | hf cp - hf://username/my-model/hello.txt
```

要在集线器上的两个位置之间进行复制（存储库/存储桶→存储库/存储桶）：

```bash
# Repo to repo
>>> hf cp hf://username/source-model/config.json hf://username/dest-model/config.json

# Repo to bucket
>>> hf cp hf://datasets/username/my-dataset/data/train/ hf://buckets/username/my-bucket/datasets/train/

# Bucket to bucket
>>> hf cp hf://buckets/username/source-bucket/logs/ hf://buckets/username/archive-bucket/logs/
```

在两个 Hub 位置之间复制文件夹时，源路径上的尾随 `/` 控制是嵌套文件夹本身还是仅复制其内容（rsync 样式）：

```bash
# Without trailing slash: "logs" dir is nested => archive/logs/...
>>> hf cp hf://buckets/username/my-bucket/logs hf://buckets/username/archive-bucket/

# With trailing slash: only contents of "logs" are copied => archive/...
>>> hf cp hf://buckets/username/my-bucket/logs/ hf://buckets/username/archive-bucket/
```

注意事项：

- `hf cp` 当涉及本地路径时复制单个文件。要将整个目录复制到本地/从本地复制整个目录，请使用`hf upload`/`hf download`（存储库）或`hf buckets sync`（存储桶）。
- 尚不支持存储桶到存储库的复制。
- 不支持本地到本地复制（使用 shell 的 `cp`）。
- 两个 Hub 位置之间的副本只能在同一 [storage region](https://huggingface.co/docs/hub/storage-regions) 内使用。

### 同步目录使用 `hf buckets sync` 同步本地机器和存储桶之间的目录。它比较源和目标并仅传输更改的文件。

将本地目录上传到存储桶：

```bash
>>> hf buckets sync ./data hf://buckets/username/my-bucket
```

从存储桶下载到本地目录：

```bash
>>> hf buckets sync hf://buckets/username/my-bucket ./data
```

使用 `--delete` 删除源中不存在的目标文件：

```bash
>>> hf buckets sync ./data hf://buckets/username/my-bucket --delete
```

您可以使用 `--include` 和 `--exclude` 模式过滤要同步的文件：

```bash
>>> hf buckets sync ./data hf://buckets/username/my-bucket --include "*.safetensors" --exclude "*.tmp"
```

要仅更新现有文件（跳过新文件），请使用 `--existing`。要仅创建新文件（跳过现有文件），请使用 `--ignore-existing`：

```bash
>>> hf buckets sync ./data hf://buckets/username/my-bucket --existing
>>> hf buckets sync ./data hf://buckets/username/my-bucket --ignore-existing
```

为了更加安全，您可以在执行之前生成一个计划进行审查，然后应用它：

```bash
# Generate a plan
>>> hf buckets sync ./data hf://buckets/username/my-bucket --plan sync-plan.jsonl

# Review and apply the plan
>>> hf buckets sync --apply sync-plan.jsonl
```

使用 `--dry-run` 将同步计划作为 JSONL 打印到 stdout，而不执行任何操作。这对于通过管道传输到 `jq` 或其他工具非常方便：

```bash
>>> hf buckets sync ./data hf://buckets/username/my-bucket --dry-run | jq .
```

> [!提示]
> `hf sync` 是`hf buckets sync` 的一个方便的顶级别名。有关所有同步选项的完整详细信息，请参阅[Buckets guide](./buckets#sync-directories)。

## 高频型号

使用 `hf models` 列出 Hub 上的型号并获取有关特定型号的详细信息。

### 列出型号

````bash
# 列出热门型号
>>> 高频型号 LS