<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建 CLI 扩展

`hf` CLI 支持扩展、社区提供的自定义命令，可无缝集成
进入 CLI。扩展作为公共 GitHub 存储库托管，可以使用单个命令安装。
安装后，它们就像内置命令一样显示为顶级 `hf` 命令。

该系统的灵感来自[GitHub CLI extensions](https://docs.github.com/en/github-cli/github-cli/creating-github-cli-extensions)。
在本指南中，您将学习如何创建自己的扩展、发布它并使其可被发现。

> [!提示]
> 有关安装和管理扩展的面向用户的文档，请参阅
> [CLI reference for ⟦T76⟧](../package_reference/cli#hf-extensions)。

## 概述

有两种类型的扩展：

1. **Shell脚本扩展**：放置在
   存储库的根。
2. **Python扩展**：带有`pyproject.toml`的标准Python包。安装在隔离的虚拟环境中
   环境，因此依赖项不会与用户系统发生冲突。

两种类型共享相同的约定：

- GitHub 存储库**必须**命名为 `hf-<name>`（例如，`hf-claude`、`hf-mem`）。
- 安装后，用户使用 `hf <name>` 运行扩展（例如 `hf claude`）。
- 扩展列在“扩展命令”下的`hf --help`中。当用户运行`hf extensions install [OWNER/]hf-<name>`时，系统首先查找二进制/脚本文件
在存储库根目录中命名为 `hf-<name>`。如果找到，它将作为 shell 脚本扩展安装。否则，它
退回到将存储库安装为 Python 包。

## 创建 shell 脚本扩展

shell 脚本扩展是最简单的类型。您只需要一个带有可执行文件的 GitHub 存储库
根名为 `hf-<name>`。

> [!警告]
> Windows 不支持 Shell 脚本扩展。如果您的扩展必须在 Windows 上运行，请将其设为
> 改为[Python extension](#create-a-python-extension)。

### 最小示例

使用单个文件在 GitHub 上创建名为 `hf-hello` 的存储库：

**`hf-hello`**（位于存储库根目录）：

```bash
#!/usr/bin/env bash
set -euo pipefail

echo "Hello from hf-hello extension!"
echo "Arguments: $@"
```

就是这样！用户现在可以安装并运行它：

```bash
>>> hf extensions install <your-username>/hf-hello
>>> hf hello
Hello from hf-hello extension!
Arguments:
```

### shell 脚本扩展的技巧- 为了安全起见，始终从 shebang (`#!/usr/bin/env bash`) 和 `set -euo pipefail` 开始。
- 脚本接收用户传递的所有额外参数。例如`hf hello --name world`
  将 `--name world` 传递给脚本。
- 如果用户已登录，您可以通过 `HF_TOKEN` 环境变量访问用户的 Hugging Face 令牌。
- 在存储库根添加`manifest.json`以提供描述（请参阅[Add a description](#add-a-description)）。
- 外部依赖项（例如，`fzf`、`jq` 等）**不会**随您的扩展自动安装。检查
  在脚本开始时查找所需的工具，如果缺少这些工具，则会优雅地失败并显示有用的错误消息。

> [!提示]
> 有关实际示例，请参阅 [hanouticelina/hf-claude](https://github.com/hanouticelina/hf-claude) —
> 一个 shell 脚本扩展，可使用 HF 推理提供程序启动 Claude Code。

## 创建Python扩展

Python 扩展是安装在隔离虚拟环境中的完整 Python 包。这是最好的
当您的扩展具有 Python 依赖项或更复杂的逻辑时的选择。

### 最小示例

在 GitHub 上创建一个名为 `hf-hello` 的存储库，结构如下：

```
hf-hello/
├── pyproject.toml
└── src/
    └── hf_hello/
        ├── __init__.py
        └── cli.py
```

**`pyproject.toml`**：

```toml
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "hf-hello"
version = "0.1.0"
description = "A hello-world hf CLI extension"
requires-python = ">=3.10"

[project.scripts]
hf-hello = "hf_hello.cli:main"
```

**`src/hf_hello/cli.py`**：

```python
import sys

def main():
    print("Hello from hf-hello extension!")
    print(f"Arguments: {sys.argv[1:]}")

if __name__ == "__main__":
    main()
```关键部分是`[project.scripts]`入口点：它**必须**命名为`hf-<name>`（此处为`hf-hello`）。
这就是`hf` CLI 发现并执行您的扩展的方式。

用户安装并运行它的方式相同：

```bash
>>> hf extensions install <your-username>/hf-hello
>>> hf hello
Hello from hf-hello extension!
Arguments: []
```

### Python 扩展是如何安装的

当用户安装 Python 扩展时，会发生以下情况：

1. 在`~/.local/share/hf/extensions/hf-<name>/venv/`创建虚拟环境。
2. 您的软件包是通过 GitHub 存储库存档中的 `pip install` 安装的。
3. 系统验证 venv 中是否创建了`hf-<name>` 控制台脚本。

这意味着您的扩展的依赖项是完全隔离的 - 它们不会与用户的依赖项发生冲突
其他 Python 包。

> [!提示]
> 有关真实世界的示例，请参阅 [alvarobartt/hf-mem](https://github.com/alvarobartt/hf-mem) —
> 一个 Python 扩展，用于估计 HF 模型的推理内存需求。

## 添加描述

描述可以帮助用户了解您的扩展程序的用途。出现在`hf extensions list`
以及`hf --help`。

系统按以下顺序查找描述：

1. **`manifest.json`** 位于存储库根目录：

```json
{
    "description": "A short description of what your extension does"
}
```

2. **`pyproject.toml`** `description`字段（用于Python扩展）：

```toml
[project]
description = "A short description of what your extension does"
```

3. **GitHub 存储库描述**（存储库页面上的“关于”字段）。对于Python扩展，在`pyproject.toml`中设置`description`是最自然的方法。
对于 shell 脚本扩展，请使用 `manifest.json` 文件或设置 GitHub 存储库描述。

## 让你的扩展可被发现

为了帮助用户找到您的扩展，请将 **`hf-extension`** 主题添加到您的 GitHub 存储库：

1. 转到 GitHub 上的存储库。
2. 单击右侧边栏“关于”旁边的齿轮图标。
3. 在“主题”下添加`hf-extension`。

这是一个社区约定，可以轻松浏览网站上的所有可用扩展
[hf-extension topic page](https://github.com/topics/hf-extension)。

然后，用户可以使用 `hf extensions search` 直接从 CLI 发现您的扩展，其中列出了
所有带有 `hf-extension` 主题标记的 GitHub 存储库，按星号排序：

```bash
>>> hf extensions search
NAME   REPO                    STARS DESCRIPTION                         INSTALLED
------ ----------------------- ----- ----------------------------------- ---------
claude hanouticelina/hf-claude     2 Extension for `hf` CLI to launch... yes
agents hanouticelina/hf-agents       HF extension to run local coding...
```

`INSTALLED` 列显示本地已安装哪些扩展。从那里，用户可以
使用 `hf extensions install <repo>` 安装任何列出的扩展。

## 测试你的扩展

在开发过程中，您可以直接从 GitHub 存储库安装扩展：

```bash
# Install from your repo
>>> hf extensions install <your-username>/hf-<name>

# Run it
>>> hf <name>

# Reinstall after making changes (push to GitHub first)
>>> hf extensions install <your-username>/hf-<name> --force

# Update to the latest version (only if a newer commit is available)
>>> hf extensions update <name>

# List installed extensions
>>> hf extensions list

# Remove when done
>>> hf extensions remove <name>
```

> [!提示]
> 在测试更新时使用`--force`覆盖以前安装的版本。

## 更新已安装的扩展

安装扩展后，您可以将其更新到 GitHub 上发布的最新版本：

```bash
# Update a single extension (accepts `<name>`, `hf-<name>` or `OWNER/hf-<name>`)
>>> hf extensions update hf-claude

# Check every installed extension and update the outdated ones
>>> hf extensions update
````hf extensions update` 仅更新已安装的扩展。如果未安装扩展，则会出现错误。已更新的扩展将被跳过。

扩展的版本是安装它的提交，在 `hf extensions list` 的 `VERSION` 列中显示为短 SHA。当 GitHub 上没有可用的更新提交时，会检查 `LATEST` 列，并且运行过时的扩展会打印一条建议 `hf extensions update <name>` 的提示。为了保持在 GitHub 对未经身份验证的请求的速率限制内，`hf` 每天最多查找一次每个扩展的最新提交。设置 `HF_HUB_DISABLE_UPDATE_CHECK=1` 禁用这些检查。

如果 Python 扩展由于安装时所用的 Python 被删除而停止工作（例如，在 Homebrew 升级之后），`hf extensions update <name>` 会重新创建其虚拟环境。

## 命名规则

扩展名必须遵循以下规则：

- GitHub 存储库必须命名为 `hf-<name>`。
- `<name>` 必须以字母或数字开头。
- `<name>`可以包含字母、数字、`.`、`_`和`-`。
- `<name>` 不能与内置 `hf` 命令冲突（例如，`download`、`upload`、`auth`）。

安装时，用户可以指定完整的`OWNER/hf-<name>`或仅指定`hf-<name>`（其中
默认为`huggingface`组织）。

## 现有扩展以下是一些社区扩展，您可以作为参考：

|扩展|类型 |描述 |
|------------|------|-------------|
| [hanouticelina/hf-claude](https://github.com/hanouticelina/hf-claude) |外壳脚本 |与 HF 推理提供商一起启动 Claude Code |
| [alvarobartt/hf-mem](https://github.com/alvarobartt/hf-mem) |蟒蛇 |估计 HF 模型的推理内存需求 |

### Hf文件系统
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/hf_file_system.md

# 通过文件系统 API 与 Hub 交互

除了 [HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi) 之外，`huggingface_hub` 库还提供 [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem)，这是 Hugging Face Hub 的 pythonic [fsspec-compatible](https://filesystem-spec.readthedocs.io/en/latest/) 文件接口。 [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 构建在 [HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi) 之上，并提供典型的文件系统风格操作，例如 `cp`、`mv`、`ls`、`du`、`glob`、`get_file` 和`put_file`。

> [!警告]
> [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 提供 fsspec 兼容性，这对于需要它的库很有用（例如，阅读
> 直接使用 `pandas` 拥抱人脸数据集和存储桶）。然而，由于这种兼容性，它引入了额外的开销
> 层。为了获得更好的性能和可靠性，建议尽可能使用[HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi)方法。

## 用法

```python
>>> from huggingface_hub import hffs

>>> # List all files in a dataset directory
>>> hffs.ls("datasets/my-username/my-dataset-repo/data", detail=False)
['datasets/my-username/my-dataset-repo/data/train.csv', 'datasets/my-username/my-dataset-repo/data/test.csv']

>>> # List all files in a bucket directory
>>> hffs.ls("buckets/my-username/my-bucket/experiment-data", detail=False)
['buckets/my-username/my-bucket/experiment-data/train-0000.parquet', 'buckets/my-username/my-bucket/experiment-data/train-0001.parquet', ...]

>>> # List all ".csv" files in a dataset repository
>>> hffs.glob("datasets/my-username/my-dataset-repo/**/*.csv")
['datasets/my-username/my-dataset-repo/data/train.csv', 'datasets/my-username/my-dataset-repo/data/test.csv']

>>> # Read a remote file
>>> with hffs.open("datasets/my-username/my-dataset-repo/data/train.csv", "r") as f:
...     train_data = f.readlines()

>>> # Read the content of a remote file as a string
>>> train_data = hffs.read_text("datasets/my-username/my-dataset-repo/data/train.csv", revision="dev")

>>> # Write a remote file
>>> with hffs.open("datasets/my-username/my-dataset-repo/data/validation.csv", "w") as f:
...     f.write("text,label\n")
...     f.write("Fantastic movie!,good")
```可以传递可选的 `revision` 参数来从特定提交（例如分支、标记名称或提交哈希）运行操作。请注意，`revision` 与 Buckets 不兼容。 

与Python内置的`open`不同，`fsspec`的`open`默认为二进制模式`"rb"`。这意味着您必须明确将模式设置为`"r"`（用于在文本模式下读取）和`"w"`（用于在文本模式下写入）。尚不支持附加到文件（模式 `"a"` 和 `"ab"`）。

## 列出大型存储库

递归列出文件的操作，例如`find`和`glob`，需要获取整个文件
存储库的内容。中心逐页返回这些条目，并且只有在返回后才能请求页面
已收到上一个：列出包含 800k 文件的存储库需要约 800 个连续请求，并且
因此大约需要30分钟。

为了避免这种情况，[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem)并行地按目录列出大型存储库：

```python
>>> from huggingface_hub import hffs

>>> # Takes ~30s on a repository holding 800k files
>>> files = hffs.glob("datasets/allenai/objaverse/**/*.glb", maxdepth=3)
```

并发请求数由[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem)的`max_workers`参数控制。默认为 16
并且可以设置为 1 以禁用并行列表。
请注意，传递 `maxdepth` 也会显着加快列表速度，因为 Hub 仅返回条目
实际要求的。## 保持列表新鲜

目录只会列出一次，并且其内容会被缓存，因此其他人刚刚更改的目录不会被缓存
自动拾取。 [HfFileSystem.invalidate_cache()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem.invalidate_cache) 删除缓存的列表，无论是对于一个路径（及其
父母）或在任何地方调用时不带参数：

```python
>>> hffs.ls("buckets/my-username/my-bucket/data", detail=False)  # listing is cached
>>> # ... another process uploads a file to the bucket ...
>>> hffs.invalidate_cache("buckets/my-username/my-bucket/data")
>>> hffs.ls("buckets/my-username/my-bucket/data", detail=False)  # listed again
['buckets/my-username/my-bucket/data/train.csv', 'buckets/my-username/my-bucket/data/new-file.csv']
```

对于存储桶，`huggingface_hub` 可以为您做到这一点：集线器在存储桶发生文件更改时流式传输
[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 一旦发生更改，就会删除受更改影响的列表。启用它
`live_follow=True`：

```python
>>> from huggingface_hub import HfFileSystem
>>> hffs = HfFileSystem(live_follow=True)
>>> hffs.ls("buckets/my-username/my-bucket/data", detail=False)  # starts following that bucket
>>> # ... another process uploads a file to the bucket ...
>>> hffs.ls("buckets/my-username/my-bucket/data", detail=False)  # refreshed as changes arrive
['buckets/my-username/my-bucket/data/train.csv', 'buckets/my-username/my-bucket/data/new-file.csv']
```

它也可以通过 fsspec、`fsspec.filesystem("hf", live_follow=True)` 或通过
`storage_options` 接受一个库的参数（pandas，arrow，...）。

关于它有几点需要了解：- **仅限存储桶。** 模型、数据集和空间存储库是 git 存储库，Hub 不会传输它们的数据
  更改：将 `refresh=True` 传递给 [HfFileSystem.ls()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem.ls) （或使用 [HfApi.list_repo_tree()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_tree)）以查看新提交。
- **仅刷新列表及其携带的元数据。** 读取文件总是请求其内容
  Hub，因此实时关注仅影响`ls`，`info`，`exists`，`glob`，...报告。
- 列出存储桶后立即开始关注，并且每个关注的一个后台连接保持打开状态
  存储桶，由所有[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem)实例共享。这就是为什么该选项是选择加入的原因。

## 交易

[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 仅支持[fsspec transactions](https://filesystem-spec.readthedocs.io/en/latest/features.html#transactions) 用于存储桶。
交易内写入的文件会在区块结束时上传。如果该块引发错误，则不会上传任何内容：

```python
>>> with hffs.transaction:
...     with hffs.open("buckets/my-username/my-bucket/checkpoints/last.ckpt", "wb") as f:
...         f.write(data)
...     # not uploaded yet
>>> # uploaded now
```

## 集成

[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 可以与集成 `fsspec` 的任何库一起使用，前提是 URL 遵循以下方案：

```
hf://[<repo_type_prefix>]<repo_id>[@<revision>]/<path/in/repo>
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/huggingface_hub/hf_urls_with_buckets.png)

对于数据集，`repo_type_prefix` 是 `datasets/`，对于空间，`spaces/`，并且模型不需要在 URL 中添加前缀。

除了存储库之外，[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem)还支持Hugging Face Buckets，这是一种类似S3的对象存储（有关更多详细信息，请参阅[this guide](./buckets)）：

```
hf://buckets/<bucket_id>/<path/in/bucket>
```下面列出了一些有趣的集成，其中 [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 简化了与 Hub 的交互：

* 从 Hub 存储库读取/写入 [Pandas](https://pandas.pydata.org/pandas-docs/stable/user_guide/io.html#reading-writing-remote-files) DataFrame：

  ```python
  >>> import pandas as pd

  >>> # Read a remote CSV file into a dataframe
  >>> df = pd.read_csv("hf://datasets/my-username/my-dataset-repo/train.csv")
  >>> df = pd.read_csv("hf://buckets/my-username/my-bucket/train.csv")

  >>> # Write a dataframe to a remote CSV file
  >>> df.to_csv("hf://datasets/my-username/my-dataset-repo/test.csv")
  >>> df.to_csv("hf://buckets/my-username/my-bucket/test.csv")
  ```

相同的工作流程也可用于 [Dask](https://docs.dask.org/en/stable/how-to/connect-to-remote-data.html) 和 [Polars](https://docs.pola.rs/api/python/stable/reference/io.html) DataFrame。

* 使用[DuckDB](https://duckdb.org/docs/guides/python/filesystems)查询（远程）Hub文件：

  ```python
  >>> from huggingface_hub import HfFileSystem
  >>> import duckdb

  >>> fs = HfFileSystem()
  >>> duckdb.register_filesystem(fs)
  >>> # Query a remote file and get the result back as a dataframe
  >>> fs_query_file = "hf://datasets/my-username/my-dataset-repo/data_dir/data.parquet"
  >>> df = duckdb.query(f"SELECT * FROM '{fs_query_file}' LIMIT 10").df()
  ```

* 使用 Hub 作为数组存储，并使用 [Zarr](https://zarr.readthedocs.io/en/stable/user-guide/storage/#remote-store)：

  ```python
  >>> import numpy as np
  >>> import zarr

  >>> embeddings = np.random.randn(50000, 1000).astype("float32")

  >>> # Write an array to a repo
  >>> root = zarr.open_group("hf://my-username/my-model-repo/array-store", mode="w")
  >>> foo = root.create_group("embeddings")
  >>> foobar = foo.zeros(name="experiment_0", shape=(50000, 1000), chunks=(10000, 1000), dtype="f4")
  >>> foobar[:] = embeddings

  >>> # Read an array from a repo
  >>> root = zarr.open_group("hf://my-username/my-model-repo/array-store", mode="r")
  >>> first_row = root["embeddings/experiment_0"][0]
  ```

## 身份验证

在许多情况下，您必须使用 Hugging Face 帐户登录才能与 Hub 交互。请参阅文档的[Authentication](../quick-start#authentication)部分，了解有关集线器上的身份验证方法的更多信息。

也可以通过将 `token` 作为参数传递给 [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 以编程方式登录：

```python
>>> from huggingface_hub import HfFileSystem
>>> hffs = HfFileSystem(token=token)
```

如果您以这种方式登录，请注意在分享源代码时不要意外泄漏令牌！

### 存储库
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/repository.md

# 创建并管理存储库

Hugging Face Hub 是 git 存储库的集合。 [Git](https://git-scm.com/)是软件中广泛使用的工具
协作工作时轻松进行项目版本开发。本指南将向您展示如何与
Hub 上的存储库，特别是：- 创建和删除存储库。
- 管理分支和标签。
- 重命名您的存储库。
- 更新您的存储库可见性。
- 管理存储库的本地副本。

> [!警告]
> 如果您习惯使用 GitLab/GitHub/Bitbucket 等平台，您的第一直觉
> 可能是使用 `git` CLI 克隆您的存储库 (`git clone`)，提交更改 (`git add, git commit`) 并推送它们
> (`git push`)。这在使用 Hugging Face Hub 时有效。然而，软件工程和机器学习确实
> 不共享相同的要求和工作流程。模型存储库可能会维护不同的大型模型权重文件
> 框架和工具，因此克隆存储库可能会导致您维护大量的本地文件夹。作为
> 因此，使用我们自定义的 HTTP 方法可能会更有效。您可以阅读我们的[Git vs HTTP paradigm](../concepts/git_vs_http)
> 说明页面了解更多详细信息。

如果您想在Hub上创建和管理存储库，您的机器必须登录。如果您没有登录，请参阅
[this section](../quick-start#authentication)。在本指南的其余部分中，我们将假设您的计算机已登录。

## 列出您的存储库您可以使用 [list_user_repos()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_user_repos) 列出您的账户或组织的所有存储库（模型、数据集、空间和存储桶）。结果包括存储信息并按存储使用情况排序。

```py
>>> from huggingface_hub import list_user_repos

# List repos for the authenticated user
>>> repos = list(list_user_repos())
>>> for repo in repos[:3]:
...     print(f"{repo.id} ({repo.type}) - {repo.storage} bytes")
username/my-model (model) - 4828692480 bytes
username/my-dataset (dataset) - 598427559 bytes
username/my-space (space) - 120620146 bytes

# List repos from an organization
>>> repos = list(list_user_repos(namespace="my-org"))
```

或者通过 CLI（默认显示 30 个存储库，使用 `--limit 0` 列出所有）：

```bash
>>> hf repos ls
>>> hf repos ls --namespace my-org --type model
>>> hf repos ls --limit 0 --format json | jq '.[].id'
```

## 仓库创建和删除

第一步是了解如何创建和删除存储库。您只能管理您拥有的存储库（在
您的用户名命名空间）或来自您具有写入权限的组织。

### 创建存储库

使用 [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) 创建一个空存储库，并使用 `repo_id` 参数为其命名。 `repo_id` 是您的命名空间，后跟存储库名称：`username_or_org/repo_name`。

```py
>>> from huggingface_hub import create_repo
>>> create_repo("lysandre/test-model")
RepoUrl('https://huggingface.co/lysandre/test-model', endpoint='https://huggingface.co', repo_type='model', repo_id='lysandre/test-model')
```

或者通过 CLI：

```bash
>>> hf repos create lysandre/test-model
Successfully created lysandre/test-model on the Hub.
Your repo is now available at https://huggingface.co/lysandre/test-model
```

默认情况下，[create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) 创建模型存储库。但您可以使用 `repo_type` 参数来指定其他存储库类型。例如，如果您想创建一个数据集存储库：

```py
>>> from huggingface_hub import create_repo
>>> create_repo("lysandre/test-dataset", repo_type="dataset")
RepoUrl('https://huggingface.co/datasets/lysandre/test-dataset', endpoint='https://huggingface.co', repo_type='dataset', repo_id='lysandre/test-dataset')
```

或者通过 CLI：

```bash
>>> hf repos create lysandre/test-dataset --repo-type dataset
```

创建存储库时，可以使用 `visibility` 参数设置存储库可见性：

```py
>>> from huggingface_hub import create_repo
>>> create_repo("lysandre/test-private", visibility="private")
```

或者通过 CLI：

```bash
>>> hf repos create lysandre/test-private --private
```

如果您想稍后更改存储库可见性，可以使用 [update_repo_settings()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_repo_settings) 函数。> [!提示]
> 如果您属于具有团队或企业计划的组织，您可以通过将 `resource_group_id` 作为参数传递给 [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) 在特定资源组中创建存储库。资源组是一项安全功能，用于控制组织中的哪些成员可以访问给定资源。您可以通过从 Hub 上的组织设置页面 URL 复制资源组 ID 来获取资源组 ID（例如 `"https://huggingface.co/organizations/huggingface/settings/resource-groups/66670e5163145ca562cb1988"` => `"66670e5163145ca562cb1988"`）。有关资源组的更多详细信息，请查看此[guide](https://huggingface.co/docs/hub/en/security-resource-groups)。

您还可以通过传递 `region` 作为参数在特定云区域中创建存储库：

```py
>>> from huggingface_hub import create_repo
>>> create_repo("lysandre/test-model", region="us")
```

### 删除存储库

使用 [delete_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_repo) 删除存储库。确保您要删除存储库，因为这是一个不可逆的过程！

指定要删除的存储库的 `repo_id`：

```py
>>> delete_repo(repo_id="lysandre/my-corrupted-dataset", repo_type="dataset")
```

如果存储库不存在，则传递 `missing_ok=True` 以静默忽略调用：

```py
>>> delete_repo(repo_id="lysandre/my-corrupted-dataset", repo_type="dataset", missing_ok=True)
```

或者通过 CLI：

```bash
>>> hf repos delete lysandre/my-corrupted-dataset --repo-type dataset
```

### 复制存储库在某些情况下，您想要复制其他人的存储库以使其适应您的用例。
这可以使用 [duplicate_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.duplicate_repo) 方法实现。它将复制整个存储库，保留完整的 git 历史记录。
这适用于模型、数据集和空间。对于 Spaces，您仍然需要配置自己的设置（硬件、睡眠时间、存储、变量和秘密）。请查看我们的 [Manage your Space](./manage-spaces) 指南以了解更多详细信息。

```py
>>> from huggingface_hub import duplicate_repo

# Duplicate a Space
>>> duplicate_repo("multimodalart/dreambooth-training", repo_type="space", private=False)
RepoUrl('https://huggingface.co/spaces/nateraw/dreambooth-training',...)

# Duplicate a dataset
>>> duplicate_repo("openai/gdpval", repo_type="dataset")
RepoUrl('https://huggingface.co/datasets/nateraw/gdpval',...)
```

与 [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) 一样，[duplicate_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.duplicate_repo) 接受 `resource_group_id` 来直接在企业组织的资源组内创建副本（`--resource-group-id` 和 `hf repos duplicate`）。

git 历史记录会立即复制，但一旦 [duplicate_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.duplicate_repo) 返回，LFS/Xet 文件仍可能在后台复制。在复制完成之前，从新存储库下载这些文件可能会失败。检查返回值上的 `files_copy_pending` 以了解复制是否仍在进行中：

```py
>>> from huggingface_hub import duplicate_repo
>>> repo_url = duplicate_repo("openai/gdpval", repo_type="dataset")
>>> repo_url.files_copy_pending
True
```

## 搜索空间

Hub 提供了用于发现空间的语义搜索 API。您可以通过 [search_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.search_spaces) 使用自然语言查询进行搜索：

```py
>>> from huggingface_hub import search_spaces
>>> results = list(search_spaces("generate image"))
>>> results[0].id
'mrfakename/Z-Image-Turbo'
```

有关更多详细信息和过滤选项，请参阅 [Manage your Spaces](./manage-spaces#search-for-spaces) 指南。

## 上传和下载文件现在您已经创建了存储库，您有兴趣将更改推送到它并从中下载文件。

这两个主题值得有自己的指南。请参阅[upload](./upload)和[download](./download)指南
了解如何使用您的存储库。

## 复制文件

使用 [copy_files()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.copy_files) 将集线器上已托管的文件从一个存储库复制到另一个存储库（甚至在同一存储库内），而无需下载和重新上传它们。支持单个文件和整个文件夹，并且使用 Xet 或 LFS 跟踪的文件通过哈希值复制到服务器端。

```py
>>> from huggingface_hub import copy_files

# Copy a single file from one repo to another
>>> copy_files(
...     "hf://username/source-model/config.json",
...     "hf://username/dest-model/config.json",
... )

# Copy an entire folder (a trailing "/" copies the folder *contents*, rsync-style)
>>> copy_files(
...     "hf://datasets/username/my-dataset/data/",
...     "hf://datasets/username/my-dataset-copy/data/",
... )
```

或者通过 CLI，使用统一的 `hf cp` 命令（也可用作 `hf repos cp`）：

```bash
# Copy a single file between repositories
>>> hf cp hf://username/source-model/config.json hf://username/dest-model/config.json

# Copy a file from a repo to your local machine
>>> hf repos cp hf://username/my-model/config.json ./config.json

# Upload a local file to a repository
>>> hf repos cp ./model.safetensors hf://username/my-model/model.safetensors
```

> [!提示]
> `copy_files`（和`hf cp`）还可以将文件从存储库复制到[Bucket](./buckets)。不支持从存储桶复制到存储库。有关更多详细信息，请参阅 [Buckets](./buckets) 指南。

> [!警告]
> 服务器端副本只能在同一个[storage region](https://huggingface.co/docs/hub/storage-regions)内工作。

## 分支和标签

Git 存储库通常使用分支来存储同一存储库的不同版本。
标签还可以用于标记存储库的特定状态，例如在发布版本时。
更一般地，分支和标签被称为[git references](https://git-scm.com/book/en/v2/Git-Internals-Git-References)。### 创建分支和标签

您可以使用 [create_branch()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_branch) 和 [create_tag()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_tag) 创建新分支和标签：

```py
>>> from huggingface_hub import create_branch, create_tag

# Create a branch on a Space repo from `main` branch
>>> create_branch("Matthijs/speecht5-tts-demo", repo_type="space", branch="handle-dog-speaker")

# Create a tag on a Dataset repo from `v0.1-release` branch
>>> create_tag("bigcode/the-stack", repo_type="dataset", revision="v0.1-release", tag="v0.1.1", tag_message="Bump release version.")
```

或者通过 CLI：

```bash
>>> hf repos branch create Matthijs/speecht5-tts-demo handle-dog-speaker --repo-type space
>>> hf repos tag create bigcode/the-stack v0.1.1 --repo-type dataset --revision v0.1-release -m "Bump release version."
```

您可以以同样的方式使用[delete_branch()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_branch)和[delete_tag()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_tag)函数来删除分支或标签，或者在CLI中分别使用`hf repos branch delete`和`hf repos tag delete`。

### 列出所有分支和标签

您还可以使用 [list_repo_refs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_refs) 列出存储库中现有的 git 引用：

```py
>>> from huggingface_hub import list_repo_refs
>>> list_repo_refs("bigcode/the-stack", repo_type="dataset")
GitRefs(
   branches=[
         GitRefInfo(name='main', ref='refs/heads/main', target_commit='18edc1591d9ce72aa82f56c4431b3c969b210ae3'),
         GitRefInfo(name='v1.1.a1', ref='refs/heads/v1.1.a1', target_commit='f9826b862d1567f3822d3d25649b0d6d22ace714')
   ],
   converts=[],
   tags=[
         GitRefInfo(name='v1.0', ref='refs/tags/v1.0', target_commit='c37a8cd1e382064d8aced5e05543c5f7753834da')
   ]
)
```

## 更改存储库设置

存储库附带一些您可以配置的设置。大多数时候，您需要在
浏览器中的存储库设置页面。您必须具有对存储库的写访问权限才能配置它（要么拥有它，要么成为该存储库的一部分）
一个组织）。在本节中，我们将看到您也可以使用 `huggingface_hub` 以编程方式配置的设置。

一些设置特定于空间（硬件、环境变量……）。要配置这些，请参阅我们的[Manage your Spaces](../guides/manage-spaces)指南。

### 更新可见性

存储库可以是公共的或私有的。私有存储库仅对您或存储库所在组织的成员可见。将存储库更改为私有，如下所示：

```py
>>> from huggingface_hub import update_repo_settings
>>> update_repo_settings(repo_id=repo_id, private=True)
```

或者通过 CLI：

```bash
>>> hf repos settings lysandre/test-private --private
```

### 更改存储库的资源组> [!警告]
> 资源组是一项付费功能，可供团队和企业计划中的组织使用。欲了解更多详情，请查看[Hub documentation](https://huggingface.co/docs/hub/en/security-resource-groups)。

使用 [assign_resource_group_item()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.assign_resource_group_item) 将组织拥有的现有存储库分配给资源组，或将其移动到另一个资源组，并使用 [unassign_resource_group_item()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.unassign_resource_group_item) 将其从其组中删除。相同的方法适用于集合和博客文章（`item_type="collection"` 或 `item_type="blog"`）。

```py
>>> from huggingface_hub import assign_resource_group_item, unassign_resource_group_item
>>> assign_resource_group_item("66980ecfc1e12a49c8f0e42d", "my-org/my-data", item_type="dataset")
>>> unassign_resource_group_item("my-org/my-data", item_type="dataset")
```

或者通过 CLI，一次一项：

```bash
>>> hf resource-groups assign 66980ecfc1e12a49c8f0e42d my-org/my-data --type dataset
>>> hf resource-groups unassign my-org/my-data --type dataset
```

要管理组本身，请使用 [list_resource_groups()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_resource_groups)、[get_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_resource_group)、[create_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_resource_group)、[update_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_resource_group) 和 [delete_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_resource_group)（或 `hf resource-groups ls|info|create|update|delete`）。

### 设置门控访问

为了更好地控制存储库的使用方式，中心允许存储库作者为其存储库启用**访问请求**。用户必须同意与存储库作者共享其联系信息（用户名和电子邮件地址），才能在启用后访问文件。启用访问请求的存储库称为**门控存储库**。

您可以使用 [update_repo_settings()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_repo_settings) 将存储库设置为门禁：

```py
>>> from huggingface_hub import HfApi

>>> api = HfApi()
>>> api.update_repo_settings(repo_id=repo_id, gated="auto")  # Set automatic gating for a model
```

或者通过 CLI：

```bash
>>> hf repos settings lysandre/test-private --gated auto
```

### 重命名你的存储库您可以使用 [move_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.move_repo) 重命名 Hub 上的存储库。使用此方法，您还可以将存储库从用户移动到
一个组织。这样做时，会出现一个[few limitations](https://hf.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo)
您应该知道这一点。例如，您无法将存储库转移给其他用户。

```py
>>> from huggingface_hub import move_repo
>>> move_repo(from_id="Wauplin/cool-model", to_id="huggingface/cool-model")
```

或者通过 CLI：

```bash
>>> hf repos move Wauplin/cool-model huggingface/cool-model
```

## 内核存储库

Hub 支持用于托管计算内核的 `"kernel"` 存储库类型。这不是完全兼容的存储库类型。仅有限的一组方法经过测试并得到官方支持：

- [kernel_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.kernel_info)
- [hf_hub_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.hf_hub_download)
- [snapshot_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.snapshot_download)
- [list_repo_refs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_refs)
- [list_repo_files()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_files)
- [list_repo_tree()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_tree)

请注意，[create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) 和 [delete_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_repo) 也兼容，但仅限于 Hub 上允许的一小部分用户和组织。

对于构建、发布和使用内核存储库，请改用专用的 [⟦T212⟧](https://github.com/huggingface/kernels) 包。更多详情请参阅[Kernels documentation](https://huggingface.co/docs/kernels/index)。

### 搜索
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/search.md

# 搜索中心

在本教程中，您将学习如何使用`huggingface_hub`在Hub上搜索模型、数据集和空间。

## 如何列出存储库？

`huggingface_hub` 库包含一个 HTTP 客户端 [HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi) 来与集线器交互。
除此之外，它还可以列出存储在 Hub 上的模型、数据集和空间：```py
>>> from huggingface_hub import HfApi
>>> api = HfApi()
>>> models = api.list_models()
```

[list_models()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_models) 的输出是存储在 Hub 上的模型的迭代器。

同样，您可以使用 [list_datasets()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_datasets) 列出数据集，使用 [list_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_spaces) 列出空间。

## 如何过滤存储库？

列出存储库很棒，但现在您可能想要过滤搜索。
列表助手有几个属性，例如：
- `filter`
- `author`
- `search`
- `num_parameters`
- ...

让我们看一个示例，获取 Hub 上进行图像分类、已在 imagenet 数据集上进行训练并与 PyTorch 一起运行的所有模型。

```py
models = api.list_models(filter=["image-classification", "pytorch", "imagenet"])
```

您还可以使用与 Hub UI 相同的范围语法按参数计数过滤模型：

```py
models = api.list_models(num_parameters="min:6B,max:128B")
```

过滤时，您还可以对模型进行排序并仅获取最靠前的结果。例如，
以下示例获取 Hub 上下载次数最多的前 5 个数据集：

```py
>>> list(api.list_datasets(sort="downloads", limit=5))
[DatasetInfo(
	id='argilla/databricks-dolly-15k-curated-en',
	author='argilla',
	sha='4dcd1dedbe148307a833c931b21ca456a1fc4281',
	last_modified=datetime.datetime(2023, 10, 2, 12, 32, 53, tzinfo=datetime.timezone.utc),
	private=False,
	downloads=8889377,
	(...)
```

要探索 Hub 上的可用过滤器，请访问 [models](https://huggingface.co/models) 和 [datasets](https://huggingface.co/datasets) 页面
在浏览器中搜索一些参数并查看 URL 中的值。

## 使用 CLI

您还可以使用 `hf` 命令行界面列出和搜索模型、数据集和空间：

```bash
# List models
>>> hf models ls --search "llama" --sort downloads --limit 5

# List datasets
>>> hf datasets ls --author Qwen

# List Spaces
>>> hf spaces ls --search "3d"

# Get info about a specific model
>>> hf models info Lightricks/LTX-2
```

欲了解更多详情，请参阅[CLI guide](./cli#hf-models)。

### 推论
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/inference.md# 在服务器上运行推理

推理是使用经过训练的模型对新数据进行预测的过程。由于此过程可能是计算密集型的，因此在专用或外部服务上运行可能是一个有趣的选择。
`huggingface_hub` 库提供了一个统一的接口，可以为 Hugging Face Hub 上托管的模型跨多个服务运行推理：

1. [Inference Providers](https://huggingface.co/docs/inference-providers/index)：对数百种机器学习模型的简化、统一访问，由我们的无服务器推理合作伙伴提供支持。这种新方法建立在我们之前的无服务器推理 API 的基础上，在世界一流的提供商的帮助下，提供了更多的模型、改进的性能和更高的可靠性。请参阅 [documentation](https://huggingface.co/docs/inference-providers/index#partners) 了解受支持的提供商列表。
2. [Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index)：一款轻松将模型部署到生产环境的产品。推理由 Hugging Face 在您选择的云提供商的专用、完全托管的基础设施中运行。
3. 本地端点：您还可以通过将客户端连接到这些本地端点，使用[llama.cpp](https://github.com/ggerganov/llama.cpp)、[Ollama](https://ollama.com/)、[vLLM](https://github.com/vllm-project/vllm)、[LiteLLM](https://docs.litellm.ai/docs/simple_proxy)或[Text Generation Inference (TGI)](https://github.com/huggingface/text-generation-inference)等本地推理服务器运行推理。> [!提示]
> [InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 是一个 Python 客户端，对我们的 API 进行 HTTP 调用。如果你想直接使用 HTTP 调用
> 您喜欢的工具（curl、postman...），请参阅[Inference Providers](https://huggingface.co/docs/inference-providers/index)文档
> or to the [Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index) documentation pages.
>
> 对于 Web 开发，[JS client](https://huggingface.co/docs/huggingface.js/inference/README) 已发布。
> 如果您对游戏开发感兴趣，您可以看看我们的[C# project](https://github.com/huggingface/unity-api)。

## 开始使用

Let's get started with a text-to-image task:

```python
>>> from huggingface_hub import InferenceClient

# Example with an external provider (e.g. replicate)
>>> replicate_client = InferenceClient(
...     provider="replicate",
...     api_key="REDACTED",
... )
>>> replicate_image = replicate_client.text_to_image(
...     "A flying car crossing a futuristic cityscape.",
...     model="black-forest-labs/FLUX.1-schnell",
... )
>>> replicate_image.save("flying_car.png")
```

在上面的示例中，我们使用第三方提供商[Replicate](https://replicate.com/)初始化了[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)。使用提供程序时，您必须指定要使用的模型。模型id必须是Hugging Face Hub上的模型id，而不是第三方提供商的模型id。
在我们的示例中，我们根据文本提示生成了图像。返回值是一个 `PIL.Image` 对象，可以保存到文件中。有关更多详细信息，请查看 [text_to_image()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient.text_to_image) 文档。

现在让我们看一个使用 [chat_completion()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion) API 的示例。此任务使用 LLM 从消息列表生成响应：

```python
>>> from huggingface_hub import InferenceClient
>>> messages = [
...     {
...         "role": "user",
...         "content": "What is the capital of France?",
...     }
... ]
>>> client = InferenceClient(
...     model="deepseek-ai/DeepSeek-V4.1-Flash",
...     api_key="hf_****",  # Your Hugging Face token
... )
>>> client.chat_completion(messages, max_tokens=100)
ChatCompletionOutput(
    choices=[
        ChatCompletionOutputComplete(
            finish_reason="stop",
            index=0,
            message=ChatCompletionOutputMessage(
                role="assistant", content="The capital of France is **Paris**.", tool_calls=None, ...
            ),
            logprobs=None,
        )
    ],
    object="chat.completion",
    usage=ChatCompletionOutputUsage(completion_tokens=18, prompt_tokens=37, total_tokens=55, ...),
    ...
)
```在上面的示例中，我们指定了要使用的模型 (`"deepseek-ai/DeepSeek-V4.1-Flash"`)。 Inference is powered by [OpenRouter](https://openrouter.ai): each request goes to a provider serving the model, and switches to another one automatically if it's down or rate limited.然后，我们给出了要完成的消息列表（此处是一个问题），并向 API 传递了一个附加参数 (`max_tokens=100`)。输出是遵循 OpenAI 规范的 `ChatCompletionOutput` 对象。生成的内容可以通过`output.choices[0].message.content`访问。有关更多详细信息，请查看 [chat_completion()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion) 文档。

> [!警告]
> API 设计得很简单。并非所有参数和选项都可供最终用户使用或描述。退房
> [this page](https://huggingface.co/docs/api-inference/detailed_parameters) 如果您有兴趣了解更多
> 每个任务可用的所有参数。

### 使用特定的提供商

如果要使用特定的提供者，可以在初始化客户端时指定。 The default value is "auto" which will select the first of the providers available for the model, sorted by the user's order in https://hf.co/settings/inference-providers.请参阅 [Inference Providers documentation](https://huggingface.co/docs/inference-providers/index) 了解受支持的提供商列表。

```python
>>> from huggingface_hub import InferenceClient
>>> client = InferenceClient(provider="replicate", api_key="REDACTED")
```

### 使用特定模型如果您想使用特定模型怎么办？您可以将其指定为参数或直接在实例级别指定：

```python
>>> from huggingface_hub import InferenceClient
# Initialize client for a specific model
>>> client = InferenceClient(provider="fal-ai", model="black-forest-labs/FLUX.1-schnell")
>>> client.text_to_image("An astronaut riding a horse on the moon.")
# Or use a generic client but pass your model as an argument
>>> client = InferenceClient(provider="fal-ai")
>>> client.text_to_image("An astronaut riding a horse on the moon.", model="black-forest-labs/FLUX.1-schnell")
```

> [!提示]
> 使用“hf-inference”提供程序时，每个任务都会附带 Hub 上 100 万多个可用模型中的推荐模型。
> 然而，这一建议可能会随着时间的推移而改变，因此最好在决定使用哪个模型后明确设置一个模型。
> 对于第三方提供商，您必须始终指定与该提供商兼容的型号。
>
> 访问中心上的 [Models](https://huggingface.co/models?inference=warm) 页面，探索通过推理提供程序可用的模型。

### 使用推理端点

我们上面看到的示例使用推理提供程序。虽然这些被证明对于原型设计非常有用
并快速测试。一旦准备好将模型部署到生产中，您将需要使用专用的基础设施。
这就是[Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index)发挥作用的地方。它允许您部署
任何模型并将其公开为私有 API。部署后，您将获得一个可以使用完全相同的 URL 进行连接的 URL
代码与以前一样，仅更改 `model` 参数：

```python
>>> from huggingface_hub import InferenceClient
>>> client = InferenceClient(model="https://uu149rez6gw9ehej.endpoints.huggingface.cloud/deepfloyd-if")
# or
>>> client = InferenceClient()
>>> client.text_to_image(..., model="https://uu149rez6gw9ehej.endpoints.huggingface.cloud/deepfloyd-if")
```请注意，您不能同时指定 URL 和提供程序 - 它们是互斥的。 URL 用于直接连接到已部署的端点。

### 使用本地端点

您可以使用 [InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 与在您自己的计算机上运行的本地推理服务器（llama.cpp、vllm、litellm 服务器、TGI、mlx 等）运行聊天完成。 API 应与 OpenAI API 兼容。

```python
>>> from huggingface_hub import InferenceClient
>>> client = InferenceClient(model="http://localhost:8080")

>>> response = client.chat.completions.create(
...     messages=[
...         {"role": "user", "content": "What is the capital of France?"}
...     ],
...     max_tokens=100
... )
>>> print(response.choices[0].message.content)
```

> [!提示]
> 与 OpenAI Python 客户端类似，[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 可用于通过任何 OpenAI REST API 兼容端点运行聊天完成推理。

### 身份验证

身份验证可以通过两种方式完成：

**通过 Hugging Face 路由** ：使用 Hugging Face 作为代理访问第三方提供商。呼叫将使用我们的提供商密钥通过 Hugging Face 的基础设施进行路由，并且使用量将直接记入您的 Hugging Face 帐户。

您可以使用[User Access Token](https://huggingface.co/docs/hub/security-tokens)进行身份验证。您可以使用 `api_key` 参数直接提供您的 Hugging Face 令牌：

```python
>>> client = InferenceClient(
...     provider="replicate",
...     api_key="hf_****"  # Your HF token
... )
```

如果您*不*传递 `api_key`，客户端将尝试查找并使用本地存储在您计算机上的令牌。如果您之前登录过，通常会发生这种情况。有关登录的详细信息，请参阅[Authentication Guide](https://huggingface.co/docs/huggingface_hub/quick-start#authentication)。

```python
>>> client = InferenceClient(
...     provider="replicate",
...     token="hf_****"  # Your HF token
... )
```**直接访问提供商**：使用您自己的 API 密钥直接与提供商的服务交互：
```python
>>> client = InferenceClient(
...     provider="replicate",
...     api_key="r8_****"  # Your Replicate API key
... )
```

欲了解更多详情，请参阅[Inference Providers pricing documentation](https://huggingface.co/docs/inference-providers/pricing#routed-requests-vs-direct-calls)。

## 支持的提供者和任务

[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 的目标是提供最简单的接口来在任何提供商的 Hugging Face 模型上运行推理。它有一个简单的 API，支持最常见的任务。

使用 Hugging Face 令牌，[chat_completion()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion) 会通过位于 `https://router.huggingface.co/v1/chat/completions` 的 Hugging Face 路由器。推理由 [OpenRouter](https://openrouter.ai)​​ 提供支持，它会选择一个为模型提供服务的提供商，并在失败时重试另一个提供商。通过 `provider` 固定它：模型以 `model:provider` 形式发送（例如 `moonshotai/Kimi-K3.1-Pro:deepinfra`）。要列出为模型提供服务的提供商，请检查 Hub 上的模型页面。

对于支持每项任务的提供者，请检查[Inference Providers documentation](https://huggingface.co/docs/inference-providers/index)。

> [!提示]
> 查看 [Tasks](https://huggingface.co/tasks) 页面以了解有关每项任务的更多信息。

## OpenAI 兼容性

`chat_completion` 任务遵循 [OpenAI's Python client](https://github.com/openai/openai-python) 语法。这对你来说意味着什么？这意味着，如果您习惯使用`OpenAI`的API，您只需更新2行代码就可以切换到`huggingface_hub.InferenceClient`来使用开源模型！

```diff
- from openai import OpenAI
+ from huggingface_hub import InferenceClient

- client = OpenAI(
+ client = InferenceClient(
    base_url=...,
    api_key=...,
)


output = client.chat.completions.create(
    model="meta-llama/Meta-Llama-3-8B-Instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Count to 10"},
    ],
    stream=True,
    max_tokens=1024,
)

for chunk in output:
    print(chunk.choices[0].delta.content)
```就是这样！唯一需要的更改是将 `from openai import OpenAI` 替换为 `from huggingface_hub import InferenceClient`，将 `client = OpenAI(...)` 替换为 `client = InferenceClient(...)`。您可以通过将模型 ID 作为 `model` 参数传递，从 Hugging Face Hub 中选择任何 LLM 模型。 [Here is a list](https://huggingface.co/models?pipeline_tag=text-generation&other=conversational,text-generation-inference&sort=trending) 支持的型号。对于身份验证，您应该传递有效的 [User Access Token](https://huggingface.co/settings/tokens) 作为 `api_key` 或使用 `huggingface_hub` 进行身份验证（请参阅 [authentication guide](https://huggingface.co/docs/huggingface_hub/quick-start#authentication)）。

所有输入参数和输出格式都严格相同。特别是，您可以传递 `stream=True` 来接收生成的令牌。您还可以使用 [AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient) 使用 `asyncio` 运行推理：

```diff
import asyncio
- from openai import AsyncOpenAI
+ from huggingface_hub import AsyncInferenceClient

- client = AsyncOpenAI()
+ client = AsyncInferenceClient()

async def main():
    stream = await client.chat.completions.create(
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        messages=[{"role": "user", "content": "Say this is a test"}],
        stream=True,
    )
    async for chunk in stream:
        print(chunk.choices[0].delta.content or "", end="")

asyncio.run(main())
```你可能想知道为什么使用[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)而不是OpenAI的客户端？ There are a few reasons for that:
1. [InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)配置为Hugging Face服务。您不需要提供 `base_url` 即可使用推理提供程序运行模型。如果您的计算机已正确登录，您也不需要提供 `token` 或 `api_key`。
2. [InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 专为文本生成推理 (TGI) 和 `transformers` 框架量身定制，这意味着您可以放心，它将始终与最新更新保持一致。
3. [InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 与我们的推理端点服务集成，可以更轻松地启动推理端点、检查其状态并在其上运行推理。 Check out the [Inference Endpoints](./inference_endpoints) guide for more details.

> [!提示]
> `InferenceClient.chat.completions.create` is simply an alias for `InferenceClient.chat_completion`.查看[chat_completion()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient.chat_completion)的封装参考了解更多详情。实例化客户端时的`base_url`和`api_key`参数也是`model`和`token`的别名。定义这些别名是为了减少从 `OpenAI` 切换到 `InferenceClient` 时的摩擦。

## 函数调用函数调用允许 LLM 与外部工具交互，例如定义的函数或 API。这使用户能够轻松构建针对特定用例和实际任务定制的应用程序。
`InferenceClient` 实现与 OpenAI Chat Completions API 相同的工具调用接口。下面是一个简单的工具调用示例：

```python
from huggingface_hub import InferenceClient

tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current temperature for a given location.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "City and country e.g. Paris, France"
                        }
                    },
                    "required": ["location"],
                },
            }
        }
]

client = InferenceClient()

response = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
    {
        "role": "user",
        "content": "What's the weather like the next 3 days in London, UK?"
    }
    ],
    tools=tools,
    tool_choice="auto",
)

print(response.choices[0].message.tool_calls[0].function.arguments)
```

> [!提示]
> 请参阅提供商的文档以验证其支持哪些模型进行函数/工具调用。

## 结构化输出和 JSON 模式

InferenceClient 支持 JSON 模式以实现语法上有效的 JSON 响应，并支持结构化输出以实现架构强制响应。 JSON 模式提供没有严格结构的机器可读数据，而结构化输出保证有效的 JSON 并遵守预定义的模式，以实现可靠的下游处理。

我们遵循 JSON 模式和结构化输出的 OpenAI API 规范。您可以通过 `response_format` 参数启用它们。以下是结构化输出的示例：

```python
from huggingface_hub import InferenceClient

json_schema = {
    "name": "book",
    "schema": {
        "properties": {
            "name": {
                "title": "Name",
                "type": "string",
            },
            "authors": {
                "items": {"type": "string"},
                "title": "Authors",
                "type": "array",
            },
        },
        "required": ["name", "authors"],
        "title": "Book",
        "type": "object",
    },
    "strict": True,
}

client = InferenceClient()


completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
        {"role": "system", "content": "Extract the books information."},
        {"role": "user", "content": "I recently read 'The Great Gatsby' by F. Scott Fitzgerald."},
    ],
    response_format={
        "type": "json_schema",
        "json_schema": json_schema,
    },
)

print(completion.choices[0].message)
```
> [!提示]
> 请参阅提供商的文档以验证他们支持哪些模型的结构化输出和 JSON 模式。

## 异步客户端还提供了基于`asyncio`和`httpx2`的异步版本客户端。所有异步 API 端点均可通过 [AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient) 获得。其初始化和 API 与仅同步版本严格相同。

```py
# Code must be run in an asyncio concurrent context.
# $ python -m asyncio
>>> from huggingface_hub import AsyncInferenceClient
>>> client = AsyncInferenceClient()

>>> image = await client.text_to_image("An astronaut riding a horse on the moon.")
>>> image.save("astronaut.png")

>>> async for token in await client.text_generation("The Huggingface Hub is", stream=True):
...     print(token, end="")
 a platform for sharing and discussing ML-related content.
```

有关`asyncio`模块的更多信息，请参阅[official documentation](https://docs.python.org/3/library/asyncio.html)。

## MCP 客户端

`huggingface_hub` 库现在包含一个实验性的 [MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient)，旨在使大型语言模型 (LLM) 能够通过 [Model Context Protocol](https://modelcontextprotocol.io) (MCP) 与外部工具交互。该客户端扩展了[AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient)以无缝集成工具使用。

[MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient) 连接到公开工具的 MCP 服务器（本地 `stdio` 脚本或远程 `http`/`sse` 服务）。它将这些工具提供给法学硕士（通过[AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient)）。如果 LLM 决定使用工具，[MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient) 管理对 MCP 服务器的执行请求，并将工具的输出转发回 LLM，通常实时传输结果。

在以下示例中，我们使用[deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)型号，由[OpenRouter](https://openrouter.ai)提供支持。然后，我们添加一个远程 MCP 服务器，在本例中是一个 SSE 服务器，它使 Flux 图像生成工具可供 LLM 使用。

```python
import os

from huggingface_hub import ChatCompletionInputMessage, ChatCompletionStreamOutput, MCPClient


async def main():
    async with MCPClient(
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        api_key=os.environ["HF_TOKEN"],
    ) as client:
        await client.add_mcp_server(type="sse", url="https://evalstate-flux1-schnell.hf.space/gradio_api/mcp/sse")

        messages = [
            {
                "role": "user",
                "content": "Generate a picture of a cat on the moon",
            }
        ]

        async for chunk in client.process_single_turn_with_tools(messages):
            # Log messages
            if isinstance(chunk, ChatCompletionStreamOutput):
                delta = chunk.choices[0].delta
                if delta.content:
                    print(delta.content, end="")

            # Or tool calls
            elif isinstance(chunk, ChatCompletionInputMessage):
                print(
                    f"\nCalled tool '{chunk.name}'. Result: '{chunk.content if len(chunk.content) < 1000 else chunk.content[:1000] + '...'}'"
                )


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
```为了更简单的开发，我们提供了更高级别的[Agent](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.Agent)类。这个“小代理”通过管理聊天循环和状态来简化会话代理的创建，本质上充当[MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient)的包装器。它被设计为一个简单的 while 循环，构建在 [MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient) 之上。您可以直接从命令行运行这些代理：

```bash
# install latest version of huggingface_hub with the mcp extra
pip install -U huggingface_hub[mcp]
# Run an agent that uses the Flux image generation tool
tiny-agents run julien-c/flux-schnell-generator

```

启动后，代理将加载并列出它从连接的 MCP 服务器中发现的工具，然后就可以等待您的提示了！

## 高级提示

在上一节中，我们看到了[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)的主要方面。让我们深入了解一些更高级的技巧。

### 计费作为 HF 用户，您每月可以获得积分，可以通过 Hub 上的各种提供商进行推理。您获得的积分金额取决于您的帐户类型（免费、PRO 或 Enterprise Hub）。您需要为每个推理请求付费，具体取决于提供商的定价表。默认情况下，请求将记入您的个人帐户。但是，可以设置计费，以便通过简单地将 `bill_to="<your_org_name>"` 传递到 `InferenceClient` 来向您所属的组织收取请求费用。为此，您的组织必须订阅 Enterprise Hub。有关计费的更多详细信息，请查看[this guide](https://huggingface.co/docs/api-inference/pricing#features-using-inference-providers)。

```py
>>> from huggingface_hub import InferenceClient
>>> client = InferenceClient(provider="fal-ai", bill_to="openai")
>>> image = client.text_to_image(
...     "A majestic lion in a fantasy forest",
...     model="black-forest-labs/FLUX.1-schnell",
... )
>>> image.save("lion.png")
```

请注意，无法向您不属于的其他用户或组织收费。如果您想授予其他人一些学分，您必须与他们创建一个联合组织。

### 超时

推理调用可能会花费大量时间。默认情况下，[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)将“无限期”等待，直到推理完成。如果您想对工作流程进行更多控制，可以将 `timeout` 参数设置为特定值（以秒为单位）。如果超时延迟到期，则会引发 [InferenceTimeoutError](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceTimeoutError)，您可以在代码中捕获它：

```python
>>> from huggingface_hub import InferenceClient, InferenceTimeoutError
>>> client = InferenceClient(timeout=30)
>>> try:
...     client.text_to_image(...)
... except InferenceTimeoutError:
...     print("Inference timed out after 30s.")
```

### 二进制输入某些任务需要二进制输入，例如在处理图像或音频文件时。在这种情况下，[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)
尝试尽可能宽容并接受不同的类型：
- 原始`bytes`
- 类似文件的对象，以二进制形式打开（`with open("audio.flac", "rb") as f: ...`）
- 指向本地文件的路径（`str`或`Path`）
- 指向远程文件的 URL (`str`)（例如 `https://...`）。在这种情况下，文件将先下载到本地
被发送到 API。

```py
>>> from huggingface_hub import InferenceClient
>>> client = InferenceClient()
>>> client.image_classification("https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Cute_dog.jpg/320px-Cute_dog.jpg")
[{'score': 0.9779096841812134, 'label': 'Blenheim spaniel'}, ...]
```

### 推理端点
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/inference_endpoints.md