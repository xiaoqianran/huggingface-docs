<!-- huggingface-docs: machine-translated zh-CN from English source -->

# Hub Local Cache

This document describes the on-disk layout of the HF Hub local cache.它旨在作为以任何语言重新实现缓存系统的参考。

以下是使用此缓存布局的库和应用程序的部分列表。请打开 PR 来添加您自己的 PR。

### Libraries

|图书馆 |语言 |笔记|
|--------|----------|--------|
| [⟦T17⟧](https://github.com/huggingface/huggingface_hub) |蟒蛇 | And any library that depends on it (e.g. `transformers`, `diffusers`, `datasets`, `mlx`, `vllm` …) |
| [⟦T23⟧](https://github.com/huggingface/hf-hub) |铁锈| |
| [⟦T24⟧](https://github.com/huggingface/swift-huggingface) |斯威夫特 | |
| [⟦T25⟧](https://github.com/huggingface/huggingface.js) | JavaScript |仅限 Node.js |
| [⟦T26⟧](https://github.com/haifengl/smile) |爪哇 |请参阅[⟦T27⟧](https://haifengl.github.io/api/java/smile/util/HuggingFaceHub.html)文档 |

### 应用程序

|应用 |语言 | Notes |
|------------|---------|--------|
| [⟦T28⟧](https://github.com/ggml-org/llama.cpp) | C++ |自[#20775](https://github.com/ggml-org/llama.cpp/pull/20775) |
| [⟦T29⟧](https://github.com/ggml-org/Llama-macOS) |斯威夫特 | macOS 应用程序，基于 `llama.cpp` 构建 |
| [⟦T31⟧](https://github.com/bodaay/HuggingFaceModelDownloader) |去 | |
| [⟦T32⟧](https://github.com/jundot/omlx) |蟒蛇 | macOS MLX 推理服务器，自 [v0.4.0](https://github.com/jundot/omlx/commit/341aebbeaba1ca3452f83dedf03a0d102cef9fd4) |
| [⟦T33⟧](https://github.com/raullenchai/Rapid-MLX) |蟒蛇 |用于 Apple Silicon 的本地 LLM 推理服务器，基于 MLX 构建；通过 `huggingface_hub` 使用集线器缓存 |

## 缓存位置

默认缓存目录是：

```
~/.cache/huggingface/hub
```这可以用环境变量覆盖：
- `HF_HUB_CACHE` - 缓存目录的直接路径（优先）
- `HF_HOME` - Hugging Face 主目录的路径；如果设置，缓存位于`$HF_HOME/hub`

## 概述

```
<CACHE_DIR>/
├── .locks/                                  # Lock files for concurrent download safety
├── blobs/                                   # Shared blob store: Xet files deduplicated across repos
├── models--<org>--<repo>/                   # Cached model repositories
├── datasets--<org>--<repo>/                 # Cached dataset repositories
└── spaces--<org>--<repo>/                   # Cached space repositories
```

每个下载的存储库都有一个单一的平面文件夹。在每个存储库文件夹内，文件一次存储在内容寻址的 `blobs/` 目录中，并通过 `snapshots/` 符号链接访问。命名引用（分支、标签）在 `refs/` 中跟踪。从 `huggingface_hub` 1.32 开始，使用 `hf_xet` 下载的文件在整个缓存中存储一​​次，存储在缓存根目录的 [shared blob store](#shared-blob-store) 中。存储库的 `blobs/` 条目是该文件的符号链接。

## 架构

```
                     ┌──────────────────────────────────────────┐
                     │           Repository folder              │
                     │  models--julien-c--EsperBERTo-small      │
                     └──────────────┬───────────────────────────┘
                                    │
              ┌─────────────┬───────┴───────┬──────────────┐
              │             │               │              │
              v             v               v              v
          ┌───────┐    ┌────────┐    ┌────────────┐   ┌──────────┐
          │ refs/ │    │ blobs/ │    │ snapshots/ │   │.no_exist/│
          └───┬───┘    └────┬───┘    └──────┬─────┘   └────┬─────┘
              │             │               │              │
              │             │               │              │
   "main" contains     Files stored     One folder     Empty marker
   commit hash         by content       per commit     files for
   e.g. "aaaaaa"       hash (SHA-1      hash, e.g.     files known
                       or SHA-256)      aaaaaa/        not to exist
   Resolves a                           bbbbbb/
   branch/tag to                            │
   a snapshot ──────────────────────►  Contains symlinks
                                       to ../../blobs/{hash}
```

## 存储库文件夹命名

存储库作为平面目录存储在缓存根目录中。文件夹名称对存储库类型和存储库 ID 进行编码：

```
{type}s--{repo_id_with_slashes_replaced_by_--}
```

规则：
- 仓库类型是**复数**：`models`、`datasets`、`spaces`
- 存储库 ID 中的正斜杠 (`/`) 替换为 `--`
- 所有部分之间的分隔符是`--`
- 外壳被保留

示例：|集线器存储库 ID |回购类型 |缓存文件夹名称 |
|--------------------------------------------------|------------------------|----------------------------------------------------------|
| `julien-c/EsperBERTo-small` |型号| `models--julien-c--EsperBERTo-small` |
| `huggingface/DataMeasurementsFiles` |数据集| `datasets--huggingface--DataMeasurementsFiles` |
| `dalle-mini/dalle-mini` |空间| `spaces--dalle-mini--dalle-mini` |

> [!注意]
> 存储桶不由该缓存处理，因为它们不受 git 支持。请改用专用的 `hf buckets sync` 命令。

## 在存储库文件夹内

每个缓存存储库都有相同的内部结构：

```
<repo_folder>/
├── blobs/
├── refs/
├── snapshots/
└── .no_exist/    # may not always be present
```

### `blobs/`：内容寻址文件存储

`blobs/`目录存储实际的文件内容。每个文件都以其在 Hub 上的文件 etag 命名：

- **Git 跟踪的文件**：由其 **SHA-1** 哈希命名（40 个十六进制字符）
- **Git LFS 文件**：由其 **SHA-256** 哈希命名（64 个十六进制字符）

这是一个平面目录——没有子目录。不同版本的相同文件仅存储一次。条目可以是常规文件，也可以是[shared blob store](#shared-blob-store)的相对符号链接；读者应遵循。

```
blobs/
├── 403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd   # SHA-256 (LFS)
├── 7cb18dc9bafbfcf74629a4b760af1b160957a83e                           # SHA-1 (git)
└── d7edf6bd2a681fb0175f7735299831ee1b22b812                           # SHA-1 (git)
```

### `refs/`：分支和标签引用`refs/` 目录将人类可读的引用（分支名称、标签、PR 号）映射到提交哈希值。

每个引用都是一个纯文本文件，包含一行：完整提交哈希（40 个十六进制字符）。

```
refs/
├── main            # contains e.g. "bbc77c8132af1cc5cf678da3f1ddf2de43606d48"
├── 2.4.0           # a tag
└── refs/
    └── pr/
        └── 1       # pull request reference
```

当使用分支或标记名称下载文件时，将使用最新的提交哈希创建或更新相应的引用文件。

### `snapshots/`：修订视图

`snapshots/` 目录包含每个缓存修订版（提交哈希）的一个子目录。每个修订目录都镜像 Hub 上存储库的文件结构，但文件是指向 `../../blobs/{hash}` 的**符号链接**。

```
snapshots/
├── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
│   ├── README.md -> ../../blobs/d7edf6bd2a681fb0175f7735299831ee1b22b812
│   └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
└── bbc77c8132af1cc5cf678da3f1ddf2de43606d48/
    ├── README.md -> ../../blobs/7cb18dc9bafbfcf74629a4b760af1b160957a83e
    └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
```

主要特性：
- 符号链接使用**相对路径**：`../../blobs/{hash}`
- 如果文件在两个修订版之间未更改，则两个符号链接都指向**相同的 blob** 且没有数据重复
- Hub 上子目录中的文件在快照中表示为子目录（保留完整的相对路径）

快照之间的切换类似于在本地 git 存储库中使用 `git checkout`。

### `.no_exist/`：不存在的缓存

`.no_exist/` 目录跟踪已请求但集线器上不存在的文件。这避免了对可选文件的重复 HTTP 请求。结构镜像`snapshots/`：每个提交哈希一个子目录，包含以丢失文件命名的**空文件**（不是符号链接）。

```
.no_exist/
└── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
    └── config_that_does_not_exist.json    # empty file
```

磁盘使用量可以忽略不计，因为这些只是空标记文件。

## 共享 blob 存储

通过 Xet 下载的文件会跨存储库进行重复数据删除。这样的文件在缓存根目录`blobs/`下存储一次，并且每个需要它的存储库都会获得相对符号链接而不是副本：

```
<CACHE_DIR>/
├── blobs/
│   ├── .huggingface-shared-blobs                 # marker file, contains the layout version ("1")
│   └── 73/                                       # first two hex characters of the Xet hash
│       ├── 73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59                       # the file, named by its Xet hash (64 hex characters)
│       ├── 73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59.refs                  # manifest: one line per repo blob that references it (path relative to the cache root)
│       └── 73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59.lock                  # lock file
│
└── models--HuggingFaceTB--SmolLM2-135M-Instruct/
    └── blobs/
        └── 5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c -> ../../blobs/73/73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59
```

主要特性：
- 存储库条目保留其 etag 名称并成为 **相对符号链接**：`../../blobs/{xet_hash[:2]}/{xet_hash}`
- `snapshots/`布局不变，因此[file resolution](#file-resolution-logic)不受影响
- 标记文件标识存储：缓存根目录下的非空`blobs/`目录，并且从未使用或修改过它
- 商店需要符号链接和`hf_xet`。如果共享失败，文件会像以前一样存储在 repo 文件夹中。 `HF_HUB_DISABLE_SHARED_BLOBS=1` 禁用商店
- 只有新的下载才会通过商店进行。由旧版本或其他客户端写入的文件保留在存储库文件夹中的常规文件，因此缓存可以包含两者

仅读取缓存的实现不需要更改：以下符号链接的工作方式与以前一样。从缓存中删除的实现应该将作为符号链接的存储库 blob 视为对存储的引用：
- 删除存储库的`blobs/`中的符号链接，而不是它指向的共享文件
- 在检查清单和删除之前锁定`<xet_hash>.lock`
- 仅当清单中没有列出的符号链接仍然指向共享文件及其`.refs`时，才删除共享文件及其`.refs`
- 如果清单丢失或无法读取，请保留共享文件

有关旧客户端的删除行为和限制，请参阅[⟦T78⟧ cache guide](https://huggingface.co/docs/huggingface_hub/guides/manage-cache#shared-blobs-across-repos)。

## 锁定文件

锁定文件可防止并发进程同时下载相同的 blob。它们存储在缓存根目录的 `.locks/` 目录中（不在 repo 文件夹内）：

```
<CACHE_DIR>/.locks/<repo_folder_name>/<blob_hash>.lock
```

示例：
```
<CACHE_DIR>/.locks/models--julien-c--EsperBERTo-small/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd.lock
```

## 完整示例

```
~/.cache/huggingface/hub/
├── .locks/
│   └── models--julien-c--EsperBERTo-small/
│       └── 403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd.lock
│
└── models--julien-c--EsperBERTo-small/
    ├── blobs/
    │   ├── [321M]  403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │   ├── [ 398]  7cb18dc9bafbfcf74629a4b760af1b160957a83e
    │   └── [1.4K]  d7edf6bd2a681fb0175f7735299831ee1b22b812
    │
    ├── refs/
    │   └── main    # contains "bbc77c8132af1cc5cf678da3f1ddf2de43606d48"
    │
    ├── snapshots/
    │   ├── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
    │   │   ├── README.md         -> ../../blobs/d7edf6bd2a681fb0175f7735299831ee1b22b812
    │   │   └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │   │
    │   └── bbc77c8132af1cc5cf678da3f1ddf2de43606d48/
    │       ├── README.md         -> ../../blobs/7cb18dc9bafbfcf74629a4b760af1b160957a83e
    │       └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │
    └── .no_exist/
        └── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
            └── optional_config.json    # empty file
```

请注意 `pytorch_model.bin` 如何在两个版本中指向 **相同的 blob**。 321 MB 文件仅在磁盘上存储一次。

## 文件解析逻辑

要在磁盘上找到缓存文件：

1. **解决提交哈希的修订**
   - 如果修订版本已经是 40 个字符的十六进制字符串，则直接使用它
   - 否则，读取`refs/{revision}`处的文件以获取提交哈希2. **查看快照**
   - 寻找`snapshots/{commit_hash}/{relative_path}`
   - 如果存在（作为符号链接或文件），则该文件将被缓存。按照符号链接获取内容

3. **检查不存在**
   - 寻找`.no_exist/{commit_hash}/{relative_path}`
   - 如果存在，则该文件已知在此版本的集线器上不存在

4. **缓存未命中**
   - 如果两个路径都不存在，则文件尚未被缓存

## Windows 行为

缓存依赖于**符号链接**。在符号链接不可用的 Windows 系统上，缓存以 **降级模式** 运行：实际文件副本直接放置在 `snapshots/` 而不是符号链接中。该模式下不使用`blobs/`目录和[shared blob store](#shared-blob-store)。

这意味着相同的文件内容可能会在各个修订版本中重复，从而增加磁盘使用量。要在 Windows 上启用符号链接支持，请激活 [Developer Mode](https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development) 或以管理员身份运行。

### 拉取请求和讨论
https://huggingface.co/docs/hub/repositories-pull-requests-discussions.md

# 拉取请求和讨论

Hub Pull 请求和讨论允许用户对存储库进行社区贡献。拉取请求和讨论对于所有存储库类型都是相同的。在较高层面上，目标是构建其他 git 主机（例如 GitHub）的 PR 和问题的更简单版本：
- 不涉及分叉：贡献者直接推送到源存储库上的特殊 `ref` 分支。
- 讨论和 PR 之间没有严格的区别：它们本质上是相同的，因此它们显示在相同的列表中。
- 它们针对 ML（即模型/数据集/空间存储库）进行了简化，而不是任意存储库。

_注意，拉取请求和讨论可以从 [repository settings](./repositories-settings#disabling-discussions--pull-requests)_ 启用或禁用

## 列表

通过转到任何存储库中的社区选项卡，您可以查看所有讨论和拉取请求。您还可以过滤以仅查看打开的内容。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-list.png)

## 查看

讨论页面允许您查看不同用户的评论。如果是拉取请求，您可以通过转到“文件已更改”选项卡来查看所有更改。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-view.png)

## 编辑讨论/拉取请求标题

如果您打开了 PR 或讨论，是存储库的作者，或者对其具有写入权限，则可以通过单击铅笔按钮来编辑讨论标题。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-edit-title.PNG)

## 固定讨论/拉取请求如果您拥有存储库的写入权限，则可以固定讨论和拉取请求。固定讨论出现在所有讨论的顶部。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-pin.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-pinned.png)

## 锁定讨论/拉取请求

如果您拥有存储库的写入权限，则可以锁定讨论或拉取请求。讨论锁定后，之前的评论仍然可见，并且用户将无法添加新评论。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-lock.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-locked.png)

## 评论编辑和审核

如果您撰写了评论或对存储库具有写入权限，则可以从评论框右上角的上下文菜单编辑评论内容。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-menu.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-menu-edit.png)

编辑评论后，评论上方将出现一个新链接。此链接显示编辑历史记录。 

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-edit-link.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-edit-history.png)

您还可以隐藏评论。隐藏评论是不可逆转的，任何人都无法看到其内容，也无法再对其进行编辑。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-hidden.png)

另请阅读[moderation](./moderation)，了解如何举报辱骂性评论。

## 我可以在评论和讨论中使用 Markdown 和 LaTeX 吗？是的！您可以使用 Markdown 为评论添加格式。此外，您可以利用 LaTeX 进行数学排版，您的公式将在 Markdown 中解析之前使用 [KaTeX](https://katex.org/) 渲染。

对于 LaTeX 方程，您必须使用以下分隔符：
- `$$ ... $$` 用于显示模式
- `&#92;&#92;(...\\)` 用于内联模式（斜杠和括号之间没有空格）。

## 如何在本地管理 Pull 请求？

假设您的 PR 号是 42。 

```bash
git fetch origin refs/pr/42:pr/42
git checkout pr/42
# Do your changes
git add .
git commit -m "Add your change"
git push origin pr/42:refs/pr/42
```

### 草稿模式

草稿模式是在“高级模式”下从头开始打开新的 Pull 请求时的默认状态。在此状态下，其他贡献者知道您的 Pull 请求正在处理中并且无法合并。当您的分支准备就绪时，只需点击“发布”按钮即可将拉取请求的状态更改为“打开”。请注意，一旦发布，您将无法返回草稿模式。 

## 删除 Pull 请求引用

当 Pull 请求关闭或合并时，您可以删除其关联的 git ref （存储 PR 提交的分支）以释放存储空间。关闭或合并 PR 后，您将在讨论底部看到一条通知，显示通过删除引用可以释放的估计存储空间。单击“删除引用”按钮可永久删除 PR 的 git 引用并回收存储。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-delete-ref.png)

> [!提示]
> 当主分支被压缩并且文件稍后被删除时，这特别有用。即使这些文件不是由 PR 本身添加的，它们也会保留在 PR 分支历史记录中，从而占用可以释放的存储空间。

> [!警告]
> 删除 PR 参考是不可逆的。删除后，您将无法再在本地获取或签出 PR 的提交。

## Pull请求高级用法

### git 存储库中的更改存储在哪里？

我们的 Pull 请求不使用分叉和分支，而是使用名为 `refs` 的自定义“分支”，它们直接存储在源存储库上。

[Git References](https://git-scm.com/book/en/v2/Git-Internals-Git-References) 是 git 的内部机制，它已经存储了标签和分支。

使用自定义引用（例如 `refs/pr/42`）而不是分支的优点是，克隆存储库的人（包括存储库“所有者”）不会（默认情况下）获取它们，但仍然可以根据需要获取它们。### 获取所有 Pull 请求：适用于 git 魔术师🧙‍♀️

您可以调整本地 **refspec** 以获取所有 Pull 请求：

1. 获取

```bash
git fetch origin "refs/pr/*:refs/remotes/origin/pr/*"
```

2. 创建一个本地分支来跟踪 ref

```bash
git checkout pr/{PR_NUMBER}
# for example: git checkout pr/42
```

3. 如果您进行本地更改，请推送至 PR 参考：

```bash
git push origin pr/{PR_NUMBER}:refs/pr/{PR_NUMBER}
# for example: git push origin pr/42:refs/pr/42
```

### 通知
https://huggingface.co/docs/hub/notifications.md