<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 管理您的 Space 运行时

查看 [HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi) 文档页面，获取管理 Hub 上空间的方法参考。

- 获取当前运行时间：[get_space_runtime()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_space_runtime)
- 获取构建或运行日志：[fetch_space_logs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.fetch_space_logs)
- 管理秘密：[add_space_secret()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.add_space_secret)和[delete_space_secret()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_space_secret)
- 管理硬件：[request_space_hardware()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.request_space_hardware)
- 管理状态：[pause_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_space)、[restart_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.restart_space)、[set_space_sleep_time()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.set_space_sleep_time)
- 等待空间准备好：[wait_for_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.wait_for_space)
- 检查您的 ZeroGPU 配额：[get_zero_gpu_quota()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_zero_gpu_quota)

## 数据结构

### SpaceRuntime[[huggingface_hub.SpaceRuntime]]

#### Huggingface_hub.SpaceRuntime[[huggingface_hub.SpaceRuntime]]

```python
huggingface_hub.SpaceRuntime(data: dict)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L201)

**参数：**

stage (`str`) ：空间的当前阶段。示例：跑步。

hardware (`str` or `None`) : 空间的当前硬件。示例：“cpu 基本”。如果空间第一次是`BUILDING`，可以是`None`。

requests_hardware (`str` 或 `None`) ：请求的硬件。可能与 `hardware` 不同，尤其是在刚刚提出请求的情况下。示例：“t4-中”。如果尚未请求任何硬件，则可以是`None`。sleep_time（`int`或`None`）：最后一次请求后空间将保持活动状态的秒数。默认情况下（如果值为`None`），如果 Space 在升级的硬件上运行，则它永远不会进入睡眠状态，而在空闲的“cpu-basic”硬件上它将在 48 小时后进入睡眠状态。有关更多详细信息，请参阅 https://huggingface.co/docs/hub/spaces-gpus#sleep-time。

volumes（`list[Volume]`或`None`）：空间中安装的卷列表。每个卷都是一个 [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) 对象，描述其类型、源、安装路径和可选设置。 `None` 如果未附加任何卷。

raw (`dict`) ：来自服务器的原始响应。包含有关 Space 运行时的更多信息，例如副本数量、CPU 数量、内存大小……

包含有关空间当前运行时间的信息。

### SpaceHardware[[huggingface_hub.SpaceHardware]]

#### Huggingface_hub.SpaceHardware[[huggingface_hub.SpaceHardware]]

```python
huggingface_hub.SpaceHardware(value, names = None, module = None, qualname = None, type = None, start = 1)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L68)

可用于在 Hub 上运行 Space 的硬件的枚举。

值可以与字符串进行比较：
```py
assert SpaceHardware.CPU_BASIC == "cpu-basic"
```

取自https://github.com/huggingface-internal/moon-landing/blob/main/server/repo_types/SpaceHardwareFlavor.ts（私人网址）。

### SpaceStage[[huggingface_hub.SpaceStage]]#### Huggingface_hub.SpaceStage[[huggingface_hub.SpaceStage]]

```python
huggingface_hub.SpaceStage(value, names = None, module = None, qualname = None, type = None, start = 1)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L22)

枚举 Hub 上空间的可能阶段。

值可以与字符串进行比较：
```py
assert SpaceStage.BUILDING == "BUILDING"
```

取自https://github.com/huggingface/moon-landing/blob/main/server/repo_types/SpaceInfo.ts#L61（私人网址）。

### SpaceStorage[[huggingface_hub.SpaceStorage]]

#### Huggingface_hub.SpaceStorage[[huggingface_hub.SpaceStorage]]

```python
huggingface_hub.SpaceStorage(value, names = None, module = None, qualname = None, type = None, start = 1)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L110)

Hub 上的空间可用的持久存储的枚举。

值可以与字符串进行比较：
```py
assert SpaceStorage.SMALL == "small"
```

取自https://github.com/huggingface/moon-landing/blob/main/server/repo_types/SpaceHardwareFlavor.ts#L24（私人网址）。

### SpaceVariable[[huggingface_hub.SpaceVariable]]

#### Huggingface_hub.SpaceVariable[[huggingface_hub.SpaceVariable]]

```python
huggingface_hub.SpaceVariable(key: str, values: dict)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L280)

**参数：**

key (`str`) ：可变键。示例：`"MODEL_REPO_ID"`

value (`str`) ：变量值。示例：`"the_model_repo_id"`。

描述（`str`或无）：变量的描述。示例：`"Model Repo ID of the implemented model"`。

UpdatedAt（`datetime`或None）：变量上次更新的日期时间（如果变量已至少更新一次）。

包含有关空间当前变量的信息。### SpaceTemplate[[huggingface_hub.SpaceTemplate]]

#### Huggingface_hub.SpaceTemplate[[huggingface_hub.SpaceTemplate]]

```python
huggingface_hub.SpaceTemplate(data: dict)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L375)

**参数：**

name (`str`) ：模板的人类友好名称（例如`"JupyterLab"`、`"chatbot"`）。

repo_id (`str`) ：模板空间的 Repo id（例如`"SpacesExamples/jupyterlab"`）。

sdk (`str`) ：构建模板所用的 SDK（例如 `"gradio"`、`"docker"`、`"static"`）。

Preferred_private (`bool`) ：是否建议从此模板创建的空间为私有。

包含有关 Hub 上可用的空间模板的信息。

由[HfApi.list_space_templates()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_space_templates)返回。 `repo_id` 可以作为 `space_template` 传递
到 [HfApi.create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) 从该模板播种一个新空间。

### ZeroGpuQuota[[huggingface_hub.ZeroGpuQuota]]

#### Huggingface_hub.ZeroGpuQuota[[huggingface_hub.ZeroGpuQuota]]

```python
huggingface_hub.ZeroGpuQuota(data: dict)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L406)

**参数：**

base (`float`) ：总配额，以 GPU 秒为单位。

剩余（`float`）：剩余配额，以GPU秒为单位。

Resets_at (`datetime` 或 `None`) ：重置配额的日期。 `None` 如果配额尚未使用。overquota_used（`float` 或 `None`）：基本配额耗尽后消耗的超额（付费）GPU 秒数。 PRO、团队和企业用户可以在 https://huggingface.co/settings/billing?add-credits=true 上购买积分以超出基本配额。

包含有关经过身份验证的用户的 ZeroGPU 配额的信息。

每次使用 ZeroGPU 空间（从 UI 或通过其 API）时都会消耗 ZeroGPU 配额并重置
定期。有关更多详细信息，请参阅 https://huggingface.co/docs/hub/spaces-zerogpu。

由[HfApi.get_zero_gpu_quota()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_zero_gpu_quota)返回。

### 收藏
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/collections.md

# 管理集合

查看 [HfApi](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi) 文档页面，获取管理 Hub 上的空间的方法参考。

- 获取收藏内容：[get_collection()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_collection)
- 创建新集合：[create_collection()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_collection)
- 更新收藏：[update_collection_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_collection_metadata)
- 更新集合的资源组：[update_collection_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_collection_resource_group)
- 删除收藏：[delete_collection()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_collection)
- 将项目添加到集合中：[add_collection_item()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.add_collection_item)
- 更新集合中的项目：[update_collection_item()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_collection_item)
- 从集合中删除项目：[delete_collection_item()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_collection_item)

### 集合[[huggingface_hub.Collection]]

#### Huggingface_hub.Collection[[huggingface_hub.Collection]]

```python
huggingface_hub.Collection(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1413)

**参数：**slug (`str`)：集合中的slug。例如。 `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`。

title (`str`) ：集合的标题。例如。 `"Recent models"`。

所有者 (`str`) ：集合的所有者。例如。 `"TheBloke"`。

items (`list[CollectionItem]`) ：集合中的项目列表。

last_updated (`datetime`) ：集合上次更新的日期。

位置 (`int`) : 集合在所有者集合列表中的位置。

private (`bool`) : 集合是否是私有的。

theme (`str`) ：集合的主题。例如。 `"green"`。

upvotes (`int`) : 集合的点赞数。

描述（`str`，*可选*）：集合的描述，作为纯文本。

url (`str`) ：（属性）Hub 上集合的 URL。

包含有关 Hub 上集合的信息。

### CollectionItem[[huggingface_hub.CollectionItem]]

#### Huggingface_hub.CollectionItem[[huggingface_hub.CollectionItem]]

```python
huggingface_hub.CollectionItem(_id: str, id: str, type: CollectionItemType_T, position: int, note: dict | None = None, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1365)

**参数：**

item_object_id (`str`) ：集合中项目的唯一 ID。

item_id (`str`) ：Hub 上底层对象的 ID。可以是 repo_id、论文 id、集合 slug 或存储桶 id。例如`"jbilcke-hf/ai-comic-factory"`、`"2307.09288"`、`"celinah/cerebras-function-calling-682607169c35fbfa98b30b9a"`。item_type (`str`) ：底层对象的类型。可以是 `"model"`、`"dataset"`、`"space"`、`"paper"`、`"collection"` 或 `"bucket"` 之一。

位置 (`int`) ：集合中项目的位置。

note (`str`, *可选*) ：与项目相关的注释，作为纯文本。

包含有关集合（模型、数据集、空间、论文、集合或存储桶）的项目的信息。

### TensorBoard 记录器
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/tensorboard.md