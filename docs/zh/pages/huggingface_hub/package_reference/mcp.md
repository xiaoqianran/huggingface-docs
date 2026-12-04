<!-- huggingface-docs: machine-translated zh-CN from English source -->

#MCP 客户端

`huggingface_hub` 库现在包含一个 [MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient)，旨在使大型语言模型 (LLM) 能够通过 [Model Context Protocol](https://modelcontextprotocol.io) (MCP) 与外部工具交互。该客户端扩展了[AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient)以无缝集成工具使用。

[MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient) 连接到公开工具的 MCP 服务器（本地 `stdio` 脚本或远程 `http`/`sse` 服务）。它将这些工具提供给法学硕士（通过[AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient)）。如果 LLM 决定使用工具，[MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient) 管理对 MCP 服务器的执行请求，并将工具的输出转发回 LLM，通常实时传输结果。

我们还提供更高级别的[Agent](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.Agent)课程。这个“小代理”通过管理聊天循环和状态来简化会话代理的创建，充当[MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient)的包装器。

## MCP 客户端[[huggingface_hub.MCPClient]]

#### Huggingface_hub.MCPClient[[huggingface_hub.MCPClient]]

```python
huggingface_hub.MCPClient(model: typing.Optional[str] = None, provider: typing.Union[typing.Literal['deepinfra', 'fal-ai', 'hf-inference', 'openai', 'replicate', 'wavespeed'], typing.Literal['auto'], str, NoneType] = None, base_url: typing.Optional[str] = None, api_key: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_mcp/mcp_client.py#L55)

**参数：**

model (`str`, `optional`) ：运行推理的模型。可以是 Hugging Face Hub 上托管的模型 ID，例如`meta-llama/Meta-Llama-3-8B-Instruct` 或已部署推理端点或其他本地或远程端点的 URL。提供者（`str`，*可选*）：用于推理的提供者的名称。默认为“auto”，即模型可用的第一个提供程序，按 https://hf.co/settings/inference-providers 中用户的顺序排序。如果 model 是 URL 或传递了 `base_url`，则不使用 `provider`。

base_url (`str`, *可选*) ：运行推理的基本 URL。默认为无。

api_key (`str`, `optional`) ：用于身份验证的令牌。如果未提供，将默认为本地 Hugging Face 保存的令牌。您还可以使用自己的提供商 API 密钥直接与提供商的服务进行交互。

用于连接到一台或多台 MCP 服务器并使用工具处理聊天完成的客户端。

> [!警告]
> 该课程是实验性的，将来可能会发生重大变化，恕不另行通知。

#### add_mcp_server[[huggingface_hub.MCPClient.add_mcp_server]]

```python
add_mcp_server(type: typing.Literal['stdio', 'sse', 'http'], **params: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_mcp/mcp_client.py#L123)

**参数：**

type (`str`) ：要连接的服务器的类型。可以是以下之一： - “stdio”：标准输入/输出服务器（本地） - “sse”：服务器发送事件 (SSE) 服务器 - “http”：StreamableHTTP 服务器- ****params** (`dict[str, Any]`) ：服务器参数可以是： - 对于 stdio 服务器： - command (str)：运行 MCP 服务器的命令 - args (list[str]，可选)：命令的参数 - env (dict[str, str]，可选)：命令的环境变量 - cwd (Union[str, Path, None]，可选)：命令的工作目录 - allowed_tools (list[str], 可选): 允许来自该服务器的工具名称列表 - 对于 SSE 服务器: - url (str): SSE 服务器的 URL - headers (dict[str, Any], 可选): SSE 连接的标头 - timeout (float, 可选): 连接超时 - sse_read_timeout (float, 可选): SSE 读取超时 - allowed_tools (list[str], 可选): 允许来自该服务器的工具名称列表- 对于 StreamableHTTP 服务器： - url (str)：StreamableHTTP 服务器的 URL - headers (dict[str, Any], 可选)：StreamableHTTP 连接的标头 - timeout (timedelta，可选)：连接超时 - sse_read_timeout (timedelta，可选)：SSE 读取超时 - Terminate_on_close (bool，可选)：是否在关闭时终止 - allowed_tools (list[str]，可选)：允许使用的工具名称列表服务器

连接到 MCP 服务器#### 清理[[huggingface_hub.MCPClient.cleanup]]

```python
cleanup()
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_mcp/mcp_client.py#L109)

清理资源

#### process_single_turn_with_tools[[huggingface_hub.MCPClient.process_single_turn_with_tools]]

```python
process_single_turn_with_tools(messages: list[typing.Union[dict, huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputMessage]], exit_loop_tools: typing.Optional[list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputTool]] = None, exit_if_first_chunk_no_tool: bool = False)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_mcp/mcp_client.py#L252)

**参数：**

messages (`list[dict]`) : 代表对话历史的消息对象列表

exit_loop_tools (`list[ChatCompletionInputTool]`, *可选*) ：调用时应退出生成器的工具列表

exit_if_first_chunk_no_tool (`bool`, *可选*) ：如果第一个块中不存在工具则退出。默认为 False。

**产量：**

[ChatCompletionStreamOutput](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_types#huggingface_hub.ChatCompletionStreamOutput) 块或 [ChatCompletionInputMessage](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_types#huggingface_hub.ChatCompletionInputMessage) 对象

使用 `self.model` 和可用工具处理查询，生成块和工具输出。

## 代理[[huggingface_hub.Agent]]

#### Huggingface_hub.Agent[[huggingface_hub.Agent]]

```python
huggingface_hub.Agent(model: Optional[str] = None, servers: Iterable[ServerConfig], provider: Optional[PROVIDER_OR_POLICY_T] = None, base_url: Optional[str] = None, api_key: Optional[str] = None, prompt: Optional[str] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_mcp/agent.py#L13)

**参数：**

model (`str`, *可选*) ：运行推理的模型。可以是 Hugging Face Hub 上托管的模型 ID，例如`meta-llama/Meta-Llama-3-8B-Instruct` 或已部署推理端点或其他本地或远程端点的 URL。

服务器 (`Iterable[dict]`) ：要连接的 MCP 服务器。每个服务器都是一个包含 `type` 键和 `config` 键的字典。 `type` 键可以是 `"stdio"` 或 `"sse"`，`config` 键是服务器参数的字典。提供者（`str`，*可选*）：用于推理的提供者的名称。默认为“auto”，即模型可用的第一个提供程序，按 https://hf.co/settings/inference-providers 中用户的顺序排序。如果 model 是 URL 或传递了 `base_url`，则不使用 `provider`。

base_url (`str`, *可选*) ：运行推理的基本 URL。默认为无。

api_key (`str`, *可选*) ：用于身份验证的令牌。如果未提供，将默认为本地 Hugging Face 保存的令牌。您还可以使用自己的提供商 API 密钥直接与提供商的服务进行交互。

提示（`str`，*可选*）：用于代理的系统提示。默认为`constants.py`中的默认系统提示符。

简单代理的实现，这是一个构建在 [MCPClient](/docs/huggingface_hub/v2.6.0/en/package_reference/mcp#huggingface_hub.MCPClient) 之上的简单 while 循环。

> [!警告]
> 该课程是实验性的，将来可能会发生重大变化，恕不另行通知。

#### 运行[[huggingface_hub.Agent.run]]

```python
run(user_input: str, abort_event: Optional[asyncio.Event] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_mcp/agent.py#L57)

**参数：**

user_input (`str`) ：用于运行代理的用户输入。

abort_event (`asyncio.Event`, *可选*) ：可用于中止代理的事件。如果设置了该事件，代理将停止运行。使用给定的用户输入运行代理。

### Hf文件系统
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/hf_file_system.md

# 文件系统API

`HfFileSystem`类为基于[⟦T64⟧](https://filesystem-spec.readthedocs.io/en/latest/)的Hugging Face Hub提供了Pythonic文件接口。

## HfFileSystem[[huggingface_hub.HfFileSystem]]

`HfFileSystem`基于[fsspec](https://filesystem-spec.readthedocs.io/en/latest/)，因此它与其提供的大多数API兼容。有关更多详细信息，请查看 [our guide](../guides/hf_file_system) 和 fsspec 的 [API Reference](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem)。

#### Huggingface_hub.HfFileSystem[[huggingface_hub.HfFileSystem]]

```python
huggingface_hub.HfFileSystem(*args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L370)

**参数：**

端点（`str`，*可选*）：集线器的端点。默认为<https://huggingface.co>。

令牌（`bool` 或 `str`，*可选*）：有效的用户访问令牌（字符串）。默认为本地保存的令牌，这是推荐的身份验证方法（请参阅 https://huggingface.co/docs/huggingface_hub/quick-start#authentication）。要禁用身份验证，请传递`False`。

block_size (`int`, *可选*) ：读写文件的块大小。

Expand_info (`bool`, *可选*) : 是否扩展文件信息。max_workers (`int`, *可选*) ：用于并行列出大型目录的最大并发请求数（请参阅[find()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem.find)）。默认为 16。将其设置为 1 以禁用并行列表。

live_follow (`bool`, *可选*) : 是否跟踪集线器上发生的存储桶中的文件更改，以便缓存的列表保持最新状态，而无需手动 [HfFileSystem.invalidate_cache()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem.invalidate_cache) 调用。启用后，列出存储桶会打开与该存储桶的集线器事件源的后台连接。对模型、数据集和空间存储库没有影响（中心不会为这些存储库提供更改）。

- ****storage_options** （`dict`，*可选*）：文件系统的附加选项。参见[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.__init__)。

访问远程 Hugging Face Hub 存储库，就像访问本地文件系统一样。

> [!警告]
> [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 提供 fsspec 兼容性，这对于需要它的库很有用（例如，阅读
> 直接使用`pandas`拥抱人脸数据集）。然而，由于这种兼容性，它引入了额外的开销
> 层。为了获得更好的性能和可靠性，建议尽可能使用`HfApi`方法。

文件系统支持 `hf://` 协议的路径，该协议遵循以下 URL 方案：* 模型、数据集和空间存储库：

  ```
  hf://<repo-id>[@<revision>]/<path/in/repo>
  hf://datasets/<repo-id>[@<revision>]/<path/in/repo>
  hf://spaces/<repo-id>[@<revision>]/<path/in/repo>
  ```

* 桶（通用存储）：

  ```
  hf://buckets/<bucket-id>/<path/in/bucket>
  ```

注意：当直接使用[HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem)时，在路径中传递`hf://`协议前缀是可选的。

用途：

```python
>>> from huggingface_hub import hffs

>>> # List files
>>> hffs.glob("my-username/my-model/*.bin")
['my-username/my-model/pytorch_model.bin']
>>> hffs.ls("datasets/my-username/my-dataset", detail=False)
['datasets/my-username/my-dataset/.gitattributes', 'datasets/my-username/my-dataset/README.md', 'datasets/my-username/my-dataset/data.json']

>>> # Read/write files
>>> with hffs.open("my-username/my-model/pytorch_model.bin") as f:
...     data = f.read()
>>> with hffs.open("my-username/my-model/pytorch_model.bin", "wb") as f:
...     f.write(data)
```

指定用于身份验证的令牌：
```python
>>> from huggingface_hub import HfFileSystem
>>> hffs = HfFileSystem(token=token)
```

#### cp_file[[huggingface_hub.HfFileSystem.cp_file]]

```python
cp_file(path1: str, path2: str, revision: str | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1122)

**参数：**

path1 (`str`) ：从中复制的源路径。

path2 (`str`) ：要复制到的目标路径。

revision (`str`, *可选*) ：要从中复制的 git 修订版。

将文件复制到存储库内或存储库之间，或者复制到存储桶中。

> [!警告]
> 注意：如果可能，请使用 `HfApi.upload_file()` 以获得更好的性能。

#### 存在[[huggingface_hub.HfFileSystem.exists]]

```python
exists(path, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1357)

**参数：**

path (`str`) ：要检查的路径。

**返回：** `bool`

如果文件存在则为 True，否则为 False。

检查文件是否存在。

更多详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.exists)。

> [!警告]
> 注意：如果可能，请使用 `HfApi.file_exists()` 以获得更好的性能。

#### 查找[[huggingface_hub.HfFileSystem.find]]

```python
find(path: str, maxdepth: int | None = None, withdirs: bool = False, detail: bool = False, refresh: bool = False, revision: str | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1058)

**参数：**

path (`str`) : 列出文件的根路径。

maxdepth (`int`, *可选*) : 下降到子目录的最大深度。withdirs (`bool`, *可选*) ：在输出中包含目录路径。默认为 False。

详细信息（`bool`，*可选*）：如果为True，则返回将路径映射到文件信息的字典。默认为 False。

刷新（`bool`，*可选*）：如果为True，则绕过缓存并获取最新数据。默认为 False。

revision (`str`, *可选*) ：要列出的 git 修订版本。

**返回：** `Union[list[str], dict[str, dict[str, Any]]]`

文件信息的路径或字典列表。

列出路径下的所有文件。

更多详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.find)。

> [!提示]
> 大型存储库按目录并行列出，以解决以下问题
> Hub `tree` 端点基于光标的分页。使用 `max_workers` 进行调音
> [HfFileSystem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_file_system#huggingface_hub.HfFileSystem) 的论证。

#### get_file[[huggingface_hub.HfFileSystem.get_file]]

```python
get_file(rpath, lpath = None, callback = <fsspec.callbacks.NoOpCallback object at 0x7f1195fe5a50>, outfile = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1465)

**参数：**

rpath (`str`) ：下载的远程路径。

lpath (`str`, *可选*) : 下载到的本地路径。如果提供了`outfile`，则可以省略。

回调（`Callback`，*可选*）：可选回调来跟踪下载进度。默认不回调。

outfile (`IO`, *可选*) ：可选的要写入的类文件对象。如果提供，`lpath` 将被忽略。

将单个远程文件复制到本地。> [!警告]
> 注意：如果可能，请使用 `HfApi.hf_hub_download()` 或 `HfApi.download_bucket_files` 以获得更好的性能。

#### glob[[huggingface_hub.HfFileSystem.glob]]

```python
glob(path: str, maxdepth: int | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1040)

**参数：**

path (`str`) ：要匹配的路径模式。

maxdepth (`int`, *可选*) ：下降到目录的最大深度。默认情况下，没有限制。

**返回：** `list[str]`

与模式匹配的路径列表。

通过全局匹配查找文件。

更多详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.glob)。

####信息[[huggingface_hub.HfFileSystem.info]]

```python
info(path: str, refresh: bool = False, revision: str | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1237)

**参数：**

path (`str`) : 获取信息的路径。

刷新（`bool`，*可选*）：如果为 True，则绕过缓存并获取最新数据。默认为 False。

revision (`str`, *可选*) ：从中获取信息的 git 版本。

**返回：** `dict[str, Any]`

包含文件信息（类型、大小、提交信息等）的字典。

获取有关文件或目录的信息。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.info)。

> [!警告]
> 注意：如果可能，请使用 `HfApi.get_paths_info()` 或 `HfApi.repo_info()` 以获得更好的性能
> （或 `HfApi.get_bucket_paths_info()` 或 `HfApi.bucket_info()` 对于存储桶）

#### invalidate_cache[[huggingface_hub.HfFileSystem.invalidate_cache]]

```python
invalidate_cache(path: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L599)

**参数：**path (`str`, *可选*) : 从缓存中清除的路径。如果未提供，请清除整个缓存。

清除给定路径的缓存。

更多详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.invalidate_cache)。

#### isdir[[huggingface_hub.HfFileSystem.isdir]]

```python
isdir(path)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1382)

**参数：**

path (`str`) ：要检查的路径。

**返回：** `bool`

如果路径是目录则为 True，否则为 False。

检查路径是否是目录。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.isdir)。

#### isfile[[huggingface_hub.HfFileSystem.isfile]]

```python
isfile(path)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1400)

**参数：**

path (`str`) ：要检查的路径。

**返回：** `bool`

如果路径是文件则为 True，否则为 False。

检查路径是否是文件。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.isfile)。

#### ls[[huggingface_hub.HfFileSystem.ls]]

```python
ls(path: str, detail: bool = True, refresh: bool = False, revision: str | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L795)

**参数：**

路径 (`str`) ：目录的路径。

详细信息（`bool`，*可选*）：如果为 True，则返回包含文件信息的字典列表。如果为 False，则返回文件路径列表。默认为 True。

刷新（`bool`，*可选*）：如果为True，则绕过缓存并获取最新数据。默认为 False。

revision (`str`, *可选*) ：要列出的 git 修订版本。

**返回：** `list[Union[str, dict[str, Any]]]`文件路径列表（如果detail=False）或文件信息列表
字典（如果详细信息= True）。

列出目录的内容。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.ls)。

> [!警告]
> 注意：如果可能，请使用 `HfApi.list_repo_tree()` 以获得更好的性能。

#### 修改[[huggingface_hub.HfFileSystem.modified]]

```python
modified(path: str, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1212)

**参数：**

路径 (`str`) ：文件的路径。

**返回：** `datetime`

文件的最后修改时间。

获取文件的最后修改时间。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.modified)。

#### 解析路径[[huggingface_hub.HfFileSystem.resolve_path]]

```python
resolve_path(path: str, revision: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L520)

**参数：**

path (`str`) ：解析路径。

revision (`str`, *可选*) ：要解析的存储库的修订版本。默认为路径中指定的修订版。

**返回：** `HfFileSystemResolvedPath`

包含`repo_type`、`repo_id`、`revision`和`path_in_repo`的已解析路径信息。

**加薪：** ``ValueError`` or ``NotImplementedError``

- ``ValueError`` -- 
  如果路径包含冲突的修订信息。
- ``NotImplementedError`` -- 
  如果尝试列出存储库。

将 Hugging Face 文件系统路径解析为其组件。

#### rm[[huggingface_hub.HfFileSystem.rm]]

```python
rm(path: str, recursive: bool = False, maxdepth: int | None = None, revision: str | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L742)

**参数：**

path (`str`) ：要删除的路径。recursive (`bool`, *可选*) ：如果为 True，则删除目录及其所有内容。默认为 False。

maxdepth (`int`, *可选*) : 递归删除时要访问的子目录的最大数量。

revision (`str`, *可选*) ：要从中删除的 git 修订版。

从存储库中删除文件。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.rm)。

> [!警告]
> 注意：如果可能，请使用 `HfApi.delete_file()` 以获得更好的性能。

#### url[[huggingface_hub.HfFileSystem.url]]

```python
url(path: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1418)

**参数：**

path (`str`) : 获取 URL 的路径。

**退货：** `str`

用于访问 Hub 上的文件或目录的 HTTP URL。

获取给定路径的 HTTP URL。

#### 步行[[huggingface_hub.HfFileSystem.walk]]

```python
walk(path: str, *args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_file_system.py#L1024)

**参数：**

path (`str`) : 列出文件的根路径。

**返回：** `Iterator[tuple[str, list[str], list[str]]]`

（路径、目录名列表、文件名列表）元组的迭代器。

返回给定路径下的所有文件。

详情请参阅[fsspec documentation](https://filesystem-spec.readthedocs.io/en/latest/api.html#fsspec.spec.AbstractFileSystem.walk)。

### HF URI
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/hf_uris.md