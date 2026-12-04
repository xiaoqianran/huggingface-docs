<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 环境变量

`huggingface_hub` 可以使用环境变量进行配置。

如果您不熟悉环境变量，这里有关于它们的通用文章
[on macOS and Linux](https://linuxize.com/post/how-to-set-and-list-environment-variables-in-linux/)
以及[Windows](https://phoenixnap.com/kb/windows-set-environment-variable)。

此页面将引导您了解特定于 `huggingface_hub` 的所有环境变量
以及它们的意义。

> [!提示]
> 所有环境变量均在`huggingface_hub` 导入时读取。任何修改
> 之后制作的内容将不予考虑。确保设置环境变量
> 导入`huggingface_hub` 之前。

## 通用

### HF_INFERENCE_ENDPOINT

配置推理 api 基本 url。如果您的组织您可能需要设置此变量
指向 API 网关而不是直接指向推理 api。

默认为`"https://api-inference.huggingface.co"`。

### HF_HOME

配置`huggingface_hub`本地存储数据的位置。特别是，您的代币
并且缓存将存储在该文件夹中。

默认为 `"~/.cache/huggingface"`，除非设置了 [XDG_CACHE_HOME](#xdgcachehome)。

### HF_HUB_CACHE

配置来自 Hub 的存储库在本地缓存的位置（模型、数据集和
空格）。

默认为 `"$HF_HOME/hub"`（例如默认为 `"~/.cache/huggingface/hub"`）。

### HF_XET_CACHE

配置 Xet 存储其分片缓存的位置并在本地上传暂存数据。更多详情请参阅[Xet caching](../guides/manage-cache#xet-caching)。默认为 `"$HF_HOME/xet"`（例如默认为 `"~/.cache/huggingface/xet"`）。

### HF_ASSETS_CACHE

配置下游库创建[assets](../guides/manage-cache#caching-assets)的位置
将被缓存在本地。这些资产可以是预处理数据、从 GitHub 下载的文件、
日志、...

默认为 `"$HF_HOME/assets"`（例如默认为 `"~/.cache/huggingface/assets"`）。

### HF_TOKEN

配置用户访问令牌以向集线器进行身份验证。如果设置，该值将
覆盖存储在机器上的令牌（如果未设置，则在`$HF_TOKEN_PATH`或`"$HF_HOME/token"`中）。

有关身份验证的更多详细信息，请查看[this section](../quick-start#authentication)。

### HF_TOKEN_PATH

配置 `huggingface_hub` 应存储用户访问令牌的位置。默认为 `"$HF_HOME/token"`（例如默认为 `~/.cache/huggingface/token`）。

### HF_HUB_VERBOSITY

设置 `huggingface_hub` 记录器的详细级别。必须是其中之一
`{"debug", "info", "warning", "error", "critical"}`。

默认为`"warning"`。

欲了解更多详情，请参阅[logging reference](../package_reference/utilities#huggingface_hub.utils.logging.get_verbosity)。

### HF_HUB_ETAG_TIMEOUT整数值，用于定义在下载文件之前从存储库获取最新元数据时等待服务器响应的秒数。如果请求超时，`huggingface_hub`将默认使用本地缓存的文件。设置较低的值可以加快连接速度较慢且已缓存文件的计算机的工作流程。较高的值可保证元数据调用在更多情况下成功。默认为 10 秒。

### HF_HUB_DOWNLOAD_TIMEOUT

用于定义下载文件时等待服务器响应的秒数的整数值。如果请求超时，则会引发 TimeoutError。设置较高的值对于连接速度较慢的计算机是有益的。较小的值会使进程在网络完全中断的情况下失败得更快。默认为 10 秒。

## Xet 

### 其他 Xet 环境变量
* [⟦T34⟧](../package_reference/environment_variables#hfhubdisablexet)
* [⟦T35⟧](../package_reference/environment_variables#hfxetcache)
* [⟦T36⟧](../package_reference/environment_variables#hfxethighperformance)
* [⟦T37⟧](../package_reference/environment_variables#hfxetreconstructwritesequentially)

### HF_XET_CHUNK_CACHE_SIZE_BYTES

该变量不再有任何影响。 `hf_xet` 不再使用本地块缓存进行下载，并且设置此变量不会启用它。详情请参阅[xet-core#715](https://github.com/huggingface/xet-core/issues/715)。

### HF_XET_SHARD_CACHE_SIZE_LIMIT本地设置 Xet 分片缓存的大小。增加此值将提高上传效率，因为缓存分片文件中引用的块不会重新上传。请注意，默认软限制可能足以满足大多数工作负载。 

默认为 `16000000000` (16GB)。

### HF_XET_NUM_CONCURRENT_RANGE_GETS

该变量不再使用。从`hf_xet` 1.3.0开始，下载并发量是自适应控制的。

## 布尔值

以下环境变量需要布尔值。将考虑变量
如果其值为 `{"1", "ON", "YES", "TRUE"}` 之一（不区分大小写），则为 `True`。任何其他值
（或未定义）将被视为`False`。

### HF_DEBUG

如果设置，`huggingface_hub` 记录器的日志级别将设置为 DEBUG。此外，HF 库发出的所有请求都将记录为等效的 cURL 命令，以便于调试和再现。

### HF_HUB_OFFLINE

如果设置，则不会对 Hugging Face Hub 进行 HTTP 调用。如果您尝试下载文件，则只会访问缓存的文件。如果未检测到缓存文件，则会引发错误。如果您的网络速度较慢并且您不关心文件的最新版本，这非常有用。如果`HF_HUB_OFFLINE=1`设置为环境变量并且调用[HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi)的任何方法，都会引发[OfflineModeIsEnabled](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.OfflineModeIsEnabled)异常。

**注意：** 即使缓存了文件的最新版本，调用 `hf_hub_download` 仍然会触发 HTTP 请求来检查新版本是否可用。设置 `HF_HUB_OFFLINE=1` 将跳过此调用，从而加快加载时间。

如果您想检查离线模式是否启用，可以使用[is_offline_mode()](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.is_offline_mode)助手。

### HF_HUB_DISABLE_IMPLICIT_TOKEN

并非每个向集线器发出的请求都必须进行身份验证。例如，请求
`"gpt2"`型号详情无需认证。但是，如果用户是
[logged in](./authentication)，默认行为是始终发送令牌
为了在访问私有或门控存储库时减轻用户体验（永远不会出现 HTTP 401 Unauthorized）。为了保护隐私，您可以
通过设置 `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` 禁用此行为。在这种情况下，
令牌将仅针对“写访问”调用发送（例如：创建提交）。

**注意：** 禁用隐式发送令牌可能会产生奇怪的副作用。例如，
如果您想列出 Hub 上的所有模型，则您的私有模型将不会列出。你
需要在脚本中显式传递 `token=True` 参数。### HF_HUB_DISABLE_PROGRESS_BARS

对于耗时的任务，`huggingface_hub`默认显示进度条（使用tqdm）。
您可以通过设置`HF_HUB_DISABLE_PROGRESS_BARS=1`一次性禁用所有进度条。

### HF_HUB_DISABLE_SYMLINKS

如果设置，`huggingface_hub`将永远不会在缓存中创建符号链接。相反，文件将被复制或直接移动到快照目录中。这是一项高级用户功能，使缓存目录以降级模式运行，其中巨大的文件最终会在硬盘驱动器上重复。

一个示例用例是当共享网络驱动器（例如 NAS）在运行不同操作的计算机之间用作 `HF_HUB_CACHE` 时
系统。在 Linux 上创建的符号链接并不总是可以在 Windows 上遍历，从而导致错误。设置`HF_HUB_DISABLE_SYMLINKS=1`可以避免此问题，但代价是磁盘空间重复数据删除。

### HF_HUB_DISABLE_SYMLINKS_WARNING如果您使用的是Windows机器，建议启用开发者模式或运行
`huggingface_hub` 处于管理模式。否则，`huggingface_hub`将无法创建
缓存系统中的符号链接。您将能够执行除用户体验之外的任何脚本
将会降级，因为一些大文件可能最终会在您的硬盘驱动器上重复。警告
系统会触发消息来警告您此行为。设置`HF_HUB_DISABLE_SYMLINKS_WARNING=1`，
禁用此警告。

欲了解更多详情，请参阅[cache limitations](../guides/manage-cache#limitations)。

### HF_HUB_DISABLE_EXPERIMENTAL_WARNING

`huggingface_hub` 的一些功能是实验性的。这意味着您可以使用它们，但我们不保证它们会被使用
保留在未来。特别是，我们可能会更新此类功能的 API 或行为，而不会造成任何弃用
循环。使用实验性功能时会触发警告消息来警告您。如果您愿意使用实验性功能调试任何潜在问题，则可以设置 `HF_HUB_DISABLE_EXPERIMENTAL_WARNING=1` 来禁用警告。

如果您正在使用实验性功能，请告诉我们！您的反馈可以帮助我们设计和改进它。

### HF_HUB_DISABLE_TELEMETRY默认情况下，HF 库（`transformers`、`datasets`、`gradio`、..）收集一些数据，以监控使用情况、调试问题并帮助确定功能的优先级。
每个库定义了自己的策略（即监视哪些使用情况），但核心实现发生在`huggingface_hub`（请参阅`send_telemetry`）。

您可以将 `HF_HUB_DISABLE_TELEMETRY=1` 设置为环境变量以全局禁用遥测。这还会禁用 `hf_xet` 发送到 Xet 存储服务的传输性能报告。

### HF_HUB_DISABLE_UPDATE_CHECK

默认情况下，`hf` CLI 在启动时检查 PyPI 是否有较新版本（最多每 24 小时一次），并在可用时向 stderr 打印一行黄色警告，建议使用 `hf update`。该检查在开发版本和预发布版本上已经是无效的。

它还检查（最多每 24 小时一次，纯本地）`hf-cli` 技能是否已安装并由运行版本生成，如果没有，则建议 `hf skills add` / `hf skills update`。该检查仅打印提示，它永远不会触及您的技能目录。

在运行已安装的 [CLI extension](../guides/cli-extensions) 之前，它会检查（每个扩展最多每 24 小时检查一次）GitHub 上是否有更新的提交，如果有，则建议 `hf extensions update <name>`。 `hf extensions list`对其`LATEST`列使用相同的检查。设置 `HF_HUB_DISABLE_UPDATE_CHECK=1` 跳过这些请求并静音所有这些提示。在离线 CI 环境中或当您喜欢更安静的 shell 输出时很有用。

### HF_HUB_DISABLE_XET

设置为禁用使用 `hf-xet`，即使它在您的 Python 环境中可用。这是因为如果找到`hf-xet`，它将自动使用，这允许显式禁用其使用。如果您要禁用 Xet，请考虑 [filing an issue and including the diagnostics](https://github.com/huggingface/xet-core?tab=readme-ov-file#issues-diagnostics--debugging) 信息，以帮助我们了解 Xet 为何不适合您。

### HF_HUB_ENABLE_HF_TRANSFER

> [!警告]
> 这是一个已弃用的环境变量。
> 现在 Hugging Face Hub 完全由 Xet 存储后端提供支持，所有文件传输都通过 `hf-xet` 二进制包进行。它使用基于块的重复数据删除策略提供高效的传输，并与`huggingface_hub`无缝集成。
> 这意味着`hf_transfer`不能再使用了。如果您对更高的性能感兴趣，请查看[⟦T82⟧ section](#hf_xet_high_performance)

### HF_HUB_DISABLE_SHARED_BLOBS设置为 `1` 以禁用缓存范围的共享 blob 存储。默认情况下，成功下载的 Xet 文件存储在 `<CACHE_DIR>/blobs/<prefix>/<xet_hash>` 中并符号链接到存储库缓存中，因此相同的文件在存储库中仅存储在磁盘上一次，并且可以重复使用而无需重新获取。默认情况下启用此优化，但如果 Xet 不可用（例如，如果设置了 `HF_HUB_DISABLE_XET=1`）或本地不支持符号链接，则会禁用此优化。在这些情况下，它会默默地退回到常规存储库本地存储。详情请参阅[caching guide](../guides/manage-cache#shared-blobs-across-repos)。

### HF_XET_HIGH_PERFORMANCE

将 `hf-xet` 设置为以增加的设置运行，以最大限度地利用计算机上的网络和磁盘资源。启用高性能模式将尝试使本机的网络带宽饱和，并利用所有 CPU 核心进行并行上传/下载活动。

将此视为类似于旧版 `HF_HUB_ENABLE_HF_TRANSFER=1` 环境变量，但应用于 `hf-xet`。

要了解有关 Xet 存储和 `hf_xet` 的优势的更多信息，请参阅此 [section](https://huggingface.co/docs/hub/xet/index)。

### HF_XET_RECONSTRUCT_WRITE_SEQUENTIALLY

该变量不再使用。从`hf_xet` 1.3.0开始，文件总是按顺序写入本地磁盘（参见[file writer in v1.3.0](https://github.com/huggingface/xet-core/blob/v1.3.0/file_reconstruction/src/data_writer/data_writer.rs#L76-L91)）。

## 已弃用的环境变量为了标准化 Hugging Face 生态系统中的所有环境变量，一些变量已被标记为已弃用。尽管它们仍然有效，但它们不再优先于其替代品。下表概述了已弃用的变量及其相应的替代变量：

|已弃用的变量 |更换|
| --------------------------------------- | ------------------ |
| `HUGGINGFACE_HUB_CACHE` | `HF_HUB_CACHE` |
| `HUGGINGFACE_ASSETS_CACHE` | `HF_ASSETS_CACHE` |
| `HUGGING_FACE_HUB_TOKEN` | `HF_TOKEN` |

## 来自外部工具

某些环境变量并非特定于`huggingface_hub`，但在设置时仍会考虑在内。

### 请勿追踪

布尔值。相当于`HF_HUB_DISABLE_TELEMETRY`。当设置为 true 时，遥测在 Hugging Face Python 生态系统中全局禁用（`transformers`、`diffusers`、`gradio` 等）。请参阅 https://donottrack.sh/ 了解更多详细信息。

### 无颜色

布尔值。设置后，`hf` CLI 将不会打印任何 ANSI 颜色。
参见[no-color.org](https://no-color.org/)。

### XDG_CACHE_HOME

仅当`HF_HOME`未设置时使用！

这是默认的配置方式[user-specific non-essential (cached) data should be written](https://wiki.archlinux.org/title/XDG_Base_Directory)
在 Linux 机器上。

如果未设置`HF_HOME`，则默认主页将为`"$XDG_CACHE_HOME/huggingface"`
`"~/.cache/huggingface"`。### 拥抱 Face Hub API
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/hf_api.md

# HfApi 客户端

以下是 `HfApi` 类的文档，该类充当 Hugging Face Hub API 的 Python 包装器。

`HfApi` 中的所有方法也可以直接从包的根目录访问。下面详细介绍这两种方法。

使用 root 方法更简单，但 [HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi) 类为您提供了更大的灵活性。
特别是，您可以传递一个将在所有 HTTP 调用中重复使用的令牌。这是不同的
来自 `hf auth login` 或 [login()](/docs/huggingface_hub/v2.6.0/en/package_reference/authentication#huggingface_hub.login)，因为令牌未保留在计算机上。
还可以提供不同的端点或配置自定义用户代理。

```python
from huggingface_hub import HfApi, list_models

# Use root method
models = list_models()

# Or configure a HfApi client
hf_api = HfApi(
    endpoint="https://huggingface.co", # Can be a Private Hub endpoint.
    token="hf_xxx", # Token is not persisted on the machine.
)
models = hf_api.list_models()
```

## HfApi[[huggingface_hub.HfApi]]

#### Huggingface_hub.HfApi[[huggingface_hub.HfApi]]

```python
huggingface_hub.HfApi(endpoint: str | None = None, token: str | bool | None = None, library_name: str | None = None, library_version: str | None = None, user_agent: dict | str | None = None, headers: dict[str, str] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2295)

**参数：**

端点（`str`，*可选*）：集线器的端点。默认为<https://huggingface.co>。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。 Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).要禁用身份验证，请传递`False`。library_name (`str`, *可选*) ：发出 HTTP 请求的库的名称。 Will be added to the user-agent header.示例：`"transformers"`。

library_version (`str`, *可选*) ：发出 HTTP 请求的库的版本。 Will be added to the user-agent header.示例：`"4.24.0"`。

user_agent (`str`, `dict`, *可选*) ：字典或单个字符串形式的用户代理信息。它将包含有关已安装软件包的信息来完成。

headers (`dict`, *可选*) ：随每个请求发送的附加标头。示例：`{"X-My-Header": "value"}`。此处传递的标头优先于默认标头。

客户端通过 HTTP 与 Hugging Face Hub 交互。

客户端使用所有请求中使用的一些高级设置进行初始化
发送到集线器（HF 端点、身份验证、用户代理...）。使用`HfApi`
客户端是首选但不是强制性的，因为它的所有公共方法都是公开的
directly at the root of `huggingface_hub`.

####接受_访问_请求[[huggingface_hub.HfApi.accept_access_request]]

```python
accept_access_request(repo_id: str, user: str | None = None, request_id: str | None = None, repo_type: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11275)

**参数：**

repo_id (`str`) : 接受访问请求的repo的id。user (`str`, *可选*) : 应接受访问请求的用户的用户名。必须提供 `user` 或 `request_id` 之一。

request_id (`str`, *可选*) : 接受的访问请求的id（参见`AccessRequest`）。当存储库配置为不共享请求者的用户名时，这是必需的。必须提供 `user` 或 `request_id` 之一。

repo_type (`str`, *可选*) ：接受访问请求的存储库的类型。必须是 `model`、`dataset` 或 `space` 之一。默认为`model`。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

**加薪：** `HfHubHTTPError`- `HfHubHTTPError` -- 
  如果存储库没有门控，则为 HTTP 400。
- `HfHubHTTPError` -- 
  如果您对存储库只有只读访问权限，则为 HTTP 403。如果您没有 `write`，可能会出现这种情况
  或存储库所属组织中的`admin`角色，或者如果您传递了`read`令牌。
- `HfHubHTTPError` -- 
  如果集线器上不存在用户，则返回 HTTP 404。
- `HfHubHTTPError` -- 
  如果找不到用户访问请求，则返回 HTTP 404。
- `HfHubHTTPError` -- 
  如果用户访问请求已在接受列表中，则返回 HTTP 404。

接受用户对给定门控存储库的访问请求。

一旦请求被接受，用户将能够下载存储库的任何文件并访问社区
选项卡。如果审批模式为自动，则无需手动接受请求。接受的请求可以是
使用[cancel_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request)和[reject_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.reject_access_request)随时取消或拒绝。

有关门控存储库的更多信息，请参阅 https://huggingface.co/docs/hub/models-ated。

#### add_collection_item[[huggingface_hub.HfApi.add_collection_item]]

```python
add_collection_item(collection_slug: str, item_id: str, item_type: CollectionItemType_T, note: str | None = None, exists_ok: bool = False, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10822)

**参数：**

collection_slug (`str`) ：要更新的集合的 Slug。示例：`"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`。item_id (`str`) ：要添加到集合中的项目的 ID。使用存储库/空间/数据集的 repo_id，论文的论文 id，另一个集合的 slug（例如 `"moonshotai/kimi-k2"`）或存储桶 id（例如 `"namespace/bucket-name"`）。

item_type (`str`) ：要添加的项目的类型。可以是 `"model"`、`"dataset"`、`"space"`、`"paper"`、`"collection"` 或 `"bucket"` 之一。

note (`str`, *可选*) ：附加到集合中的项目的注释。注释的最大长度为 500 个字符。

contains_ok (`bool`, *可选*) ：如果`True`，如果项目已存在，则不会引发错误。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

**加薪：** `HfHubHTTPError`- `HfHubHTTPError` -- 
  如果您对存储库只有只读访问权限，则为 HTTP 403。如果您没有 `write`，可能会出现这种情况
  或存储库所属组织中的`admin`角色，或者如果您传递了`read`令牌。
- `HfHubHTTPError` -- 
  如果您尝试添加到集合中的项目在集线器上不存在，则会出现 HTTP 404。
- `HfHubHTTPError` -- 
  如果您尝试添加到集合中的项目已在集合中（且存在_ok = False），则 HTTP 409

将项目添加到 Hub 上的集合中。

返回：[Collection](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.Collection)

示例：

```py
>>> from huggingface_hub import add_collection_item
>>> collection = add_collection_item(
...     collection_slug="davanstrien/climate-64f99dc2a5067f6b65531bab",
...     item_id="pierre-loic/climate-news-articles",
...     item_type="dataset"
... )
>>> collection.items[-1].item_id
"pierre-loic/climate-news-articles"
# ^item got added to the collection on last position

# Add item with a note
>>> add_collection_item(
...     collection_slug="davanstrien/climate-64f99dc2a5067f6b65531bab",
...     item_id="datasets/climate_fever",
...     item_type="dataset",
...     note="This dataset adopts the FEVER methodology that consists of 1,535 real-world claims regarding climate-change collected on the internet."
... )
(...)
```

#### add_space_secret[[huggingface_hub.HfApi.add_space_secret]]

```python
add_space_secret(repo_id: str, key: str, value: str, description: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8324)

**参数：**

repo_id (`str`) ：要更新的存储库的 ID。示例：`"bigcode/in-the-stack"`。

key (`str`) ：秘密密钥。示例：`"GITHUB_API_KEY"`

value (`str`) ：秘密值。示例：`"your_github_api_key"`。

描述（`str`，*可选*）：秘密描述。示例：`"Github API key to access the Github API"`。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

添加或更新空间中的秘密。秘密允许为空间设置秘密密钥或令牌，而无需对其进行硬编码。
有关更多详细信息，请参阅 https://huggingface.co/docs/hub/spaces-overview#managing-secrets。

#### add_space_variable[[huggingface_hub.HfApi.add_space_variable]]

```python
add_space_variable(repo_id: str, key: str, value: str, description: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8450)

**参数：**

repo_id (`str`) ：要更新的存储库的 ID。示例：`"bigcode/in-the-stack"`。

key (`str`) : 可变键。示例：`"MODEL_REPO_ID"`

value (`str`) ：变量值。示例：`"the_model_repo_id"`。

描述 (`str`) ：变量的描述。示例：`"Model Repo ID of the implemented model"`。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

添加或更新空间中的变量。

变量允许将环境变量设置为空间，而无需对其进行硬编码。
有关更多详细信息，请参阅 https://huggingface.co/docs/hub/spaces-overview#managing-secrets-and-environment-variables

#### 分配资源组项目[[huggingface_hub.HfApi.分配资源组项目]]

```python
assign_resource_group_item(resource_group_id: str, item_id: str, item_type: ResourceGroupItemType_T = 'model', token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5099)

**参数：**resource_group_id (`str`) ：资源组的 ID，为 24 个字符的十六进制字符串。

item_id (`str`) ：项目的 ID：存储库 ID (`"my-org/my-model"`)、集合 slug (`"my-org/my-collection-64f9a55bb3115b4f513ec026"`) 或博客文章 ID (`"my-org/my-post"`)。

item_type (`str`, *可选*) ：项目的类型。 `"model"`（默认）、`"dataset"`、`"space"`、`"bucket"`、`"container"`、`"collection"` 或 `"blog"` 之一。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

将组织拥有的项目分配给资源组。

一项最多属于一个资源组：分配已在组中的一项会将其移至该资源组
一。将项目添加到组需要该组中的管理员、编写者或贡献者角色。将其移出
其当前组需要成为该组或组织的管理员。细粒度的代币需要
组织的“写入资源组”权限。

要了解有关资源组的更多信息，请参阅 https://huggingface.co/docs/hub/en/security-resource-groups。

示例：

```py
>>> from huggingface_hub import assign_resource_group_item
>>> assign_resource_group_item("66980ecfc1e12a49c8f0e42d", "my-org/my-model")
>>> assign_resource_group_item("66980ecfc1e12a49c8f0e42d", "my-org/my-data", item_type="dataset")
```#### auth_check[[huggingface_hub.HfApi.auth_check]]

```python
auth_check(repo_id: str, repo_type: str | None = None, token: bool | str | None = None, write: bool = False)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12668)

**参数：**

repo_id (`str`) ：要检查访问权限的存储库。格式应为`"user/repo_name"`。示例：`"user/my-cool-model"`。 

repo_type (`str`, *可选*) ：存储库的类型。应为 `"model"`、`"dataset"` 或 `"space"` 之一。如果不指定，默认为`"model"`。 

令牌（`Union[bool, str, None]`，*可选*）：有效的用户访问令牌。如果未提供，将使用本地保存的令牌，这是推荐的身份验证方法。设置为 `False` 以禁用身份验证。请参阅：https://huggingface.co/docs/huggingface_hub/quick-start#authentication。 

write (`bool`, *可选*) ：如果`True`，则检查用户是否具有存储库的内容写入权限。如果`False`（默认），则仅检查读取访问权限。

**加薪：** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) 或 [GatedRepoError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.GatedRepoError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  如果存储库不存在、是私有的或用户无权访问，则会引发该异常。这个可以
  如果 `repo_id` 或 `repo_type` 不正确或者存储库是私有的但用户
  未经过身份验证。

- [GatedRepoError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.GatedRepoError) -- 
  如果存储库存在但被限制且用户无权访问它，则会引发该异常。检查提供的用户令牌是否有权访问 Hugging Face Hub 上的特定存储库。

此方法验证通过提供的令牌进行身份验证的用户是否有权访问指定的
存储库。如果找不到存储库或者用户缺乏访问它所需的权限，
该方法引发适当的异常。

示例：

检查用户是否有权访问存储库：

```python
>>> from huggingface_hub import auth_check
>>> from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

try:
    auth_check("user/my-cool-model")
except GatedRepoError:
    # Handle gated repository error
    print("You do not have permission to access this gated repository.")
except RepositoryNotFoundError:
    # Handle repository not found error
    print("The repository was not found or you do not have access.")
```

在这个例子中：
- 如果用户具有访问权限，则该方法成功完成。
- 如果存储库被限制或不存在，则会引发适当的异常，允许用户
来相应地处理它们。

####batch_bucket_files[[huggingface_hub.HfApi.batch_bucket_files]]

```python
batch_bucket_files(bucket_id: str, add: list[tuple[str | Path | bytes, str]] | None = None, copy: list[tuple[str, str, str, str]] | None = None, delete: list[str] | None = None, token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L15384)

**参数：**

bucket_id (`str`) ：存储桶的 ID（例如 `"username/my-bucket"`）。

add (`list` of `tuple`, *可选*) : 要上传的文件。每个元素都是一个 `(source, destination)` 元组，其中 `source` 是本地文件（`str` 或 `Path`）或原始 `bytes` 内容的路径，`destination` 是存储桶中的路径。copy (`list` of `tuple`, *可选*) ：通过 xet 哈希复制的文件。每个元素都是一个 `(source_repo_type, source_repo_id, xet_hash, destination)` 元组，其中： - `source_repo_type` 是源存储库的类型：`"model"`、`"dataset"`、`"space"` 或 `"bucket"`。 - `source_repo_id` 是源存储库或存储桶的 ID（例如 `"username/my-model"`）。 - `xet_hash` 是要复制的文件的 xet 哈希值。 - `destination` 是桶中的目标路径。这是服务器端操作 - 不会下载或重新上传数据。

delete (`list` of `str`, *可选*) : 要从存储桶中删除的文件的路径。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

**加薪：** `BucketBatchError`

- `BucketBatchError` -- 
  如果服务器报告某些操作失败。每次操作完成后都会引发错误
  已发送，因此该批次的其他操作已应用。

添加、复制和/或删除存储桶中的文件。

这是一个非事务性操作。如果过程中出现错误，可能是某些文件已经上传，
复制或删除，而其他人则没有。示例：
````蟒蛇
>>>从huggingface_hub导入batch_bucket_files