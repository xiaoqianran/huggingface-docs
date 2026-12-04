<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 序列化

`huggingface_hub` 提供帮助程序以标准化方式保存和加载 ML 模型权重。这部分库仍在开发中，将在未来的版本中得到改进。目标是协调在 Hub 上保存和加载权重的方式，既消除库之间的代码重复，又建立一致的约定。

## DDUF 文件格式

DDUF 是一种专为扩散模型设计的文件格式。它允许将运行模型的所有信息保存在单个文件中。这项工作的灵感来自于[GGUF](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)格式。 `huggingface_hub` 提供保存和加载 DDUF 文件的帮助程序，确保遵循文件格式。

> [!警告]
> 这是解析器的一个非常早期的版本。 API 和实现可能会在不久的将来发展。
>
> 解析器目前只进行很少的验证。有关文件格式的更多详细信息，请查看 https://github.com/huggingface/huggingface.js/tree/main/packages/dduf。

### 如何写入DDUF文件？

以下是如何使用 [export_folder_as_dduf()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.export_folder_as_dduf) 导出包含扩散模型不同部分的文件夹：

```python
# Export a folder as a DDUF file
>>> from huggingface_hub import export_folder_as_dduf
>>> export_folder_as_dduf("FLUX.1-dev.dduf", folder_path="path/to/FLUX.1-dev")
```

为了获得更大的灵活性，您可以使用 [export_entries_as_dduf()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.export_entries_as_dduf) 并传递要包含在最终 DDUF 文件中的文件列表：

```python
# Export specific files from the local disk.
>>> from huggingface_hub import export_entries_as_dduf
>>> export_entries_as_dduf(
...     dduf_path="stable-diffusion-v1-4-FP16.dduf",
...     entries=[ # List entries to add to the DDUF file (here, only FP16 weights)
...         ("model_index.json", "path/to/model_index.json"),
...         ("vae/config.json", "path/to/vae/config.json"),
...         ("vae/diffusion_pytorch_model.fp16.safetensors", "path/to/vae/diffusion_pytorch_model.fp16.safetensors"),
...         ("text_encoder/config.json", "path/to/text_encoder/config.json"),
...         ("text_encoder/model.fp16.safetensors", "path/to/text_encoder/model.fp16.safetensors"),
...         # ... add more entries here
...     ]
... )
````entries`参数还支持传递路径或字节的可迭代对象。如果您有一个已加载的模型并希望将其直接序列化为 DDUF 文件，而不必先将每个组件序列化到磁盘，然后再将其序列化为 DDUF 文件，那么这可能非常有用。以下是如何将 `StableDiffusionPipeline` 序列化为 DDUF 的示例：

```python
# Export state_dicts one by one from a loaded pipeline 
>>> from diffusers import DiffusionPipeline
>>> from typing import Generator, Tuple
>>> import safetensors.torch
>>> from huggingface_hub import export_entries_as_dduf
>>> pipe = DiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4")
... # ... do some work with the pipeline

>>> def as_entries(pipe: DiffusionPipeline) -> Generator[Tuple[str, bytes], None, None]:
...     # Build a generator that yields the entries to add to the DDUF file.
...     # The first element of the tuple is the filename in the DDUF archive (must use UNIX separator!). The second element is the content of the file.
...     # Entries will be evaluated lazily when the DDUF file is created (only 1 entry is loaded in memory at a time)
...     yield "vae/config.json", pipe.vae.to_json_string().encode()
...     yield "vae/diffusion_pytorch_model.safetensors", safetensors.torch.save(pipe.vae.state_dict())
...     yield "text_encoder/config.json", pipe.text_encoder.config.to_json_string().encode()
...     yield "text_encoder/model.safetensors", safetensors.torch.save(pipe.text_encoder.state_dict())
...     # ... add more entries here

>>> export_entries_as_dduf(dduf_path="stable-diffusion-v1-4.dduf", entries=as_entries(pipe))
```

**注意：** 在实践中，`diffusers`提供了直接序列化DDUF文件中的管道的方法。上面的代码片段仅作为示例。

### 如何读取DDUF文件？

```python
>>> import json
>>> import safetensors.torch
>>> from huggingface_hub import read_dduf_file

# Read DDUF metadata
>>> dduf_entries = read_dduf_file("FLUX.1-dev.dduf")

# Returns a mapping filename <> DDUFEntry
>>> dduf_entries["model_index.json"]
DDUFEntry(filename='model_index.json', offset=66, length=587)

# Load model index as JSON
>>> json.loads(dduf_entries["model_index.json"].read_text())
{'_class_name': 'FluxPipeline', '_diffusers_version': '0.32.0.dev0', '_name_or_path': 'black-forest-labs/FLUX.1-dev', 'scheduler': ['diffusers', 'FlowMatchEulerDiscreteScheduler'], 'text_encoder': ['transformers', 'CLIPTextModel'], 'text_encoder_2': ['transformers', 'T5EncoderModel'], 'tokenizer': ['transformers', 'CLIPTokenizer'], 'tokenizer_2': ['transformers', 'T5TokenizerFast'], 'transformer': ['diffusers', 'FluxTransformer2DModel'], 'vae': ['diffusers', 'AutoencoderKL']}

# Load VAE weights using safetensors
>>> with dduf_entries["vae/diffusion_pytorch_model.safetensors"].as_mmap() as mm:
...     state_dict = safetensors.torch.load(mm)
```

### 助手[[huggingface_hub.export_entries_as_dduf]]

#### Huggingface_hub.export_entries_as_dduf[[huggingface_hub.export_entries_as_dduf]]

```python
huggingface_hub.export_entries_as_dduf(dduf_path: str | os.PathLike, entries: collections.abc.Iterable[tuple[str, str | pathlib.Path | bytes]])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_dduf.py#L160)

**参数：**

dduf_path（`str`或`os.PathLike`）：要写入的DDUF文件的路径。

Entrys (`Iterable[tuple[str, Union[str, Path, bytes]]]`) ：要写入 DDUF 文件的可迭代条目。每个条目都是一个包含文件名和内容的元组。文件名应该是 DDUF 存档中文件的路径。内容可以是字符串或表示本地磁盘上文件路径的pathlib.Path，也可以直接将内容表示为字节。

**加薪：** `-`

- - -- `DDUFExportError`：如果导出过程中出现任何问题（例如无效的条目名称、缺少“model_index.json”等）。从可迭代的条目写入 DDUF 文件。

这是一个比 [export_folder_as_dduf()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.export_folder_as_dduf) 更低级别的帮助程序，在序列化数据时提供更大的灵活性。
特别是，在将数据导出到 DDUF 文件之前，您不需要将数据保存在磁盘上。

示例：
```python
# Export specific files from the local disk.
>>> from huggingface_hub import export_entries_as_dduf
>>> export_entries_as_dduf(
...     dduf_path="stable-diffusion-v1-4-FP16.dduf",
...     entries=[ # List entries to add to the DDUF file (here, only FP16 weights)
...         ("model_index.json", "path/to/model_index.json"),
...         ("vae/config.json", "path/to/vae/config.json"),
...         ("vae/diffusion_pytorch_model.fp16.safetensors", "path/to/vae/diffusion_pytorch_model.fp16.safetensors"),
...         ("text_encoder/config.json", "path/to/text_encoder/config.json"),
...         ("text_encoder/model.fp16.safetensors", "path/to/text_encoder/model.fp16.safetensors"),
...         # ... add more entries here
...     ]
... )
```

```python
# Export state_dicts one by one from a loaded pipeline
>>> from diffusers import DiffusionPipeline
>>> from typing import Generator, Tuple
>>> import safetensors.torch
>>> from huggingface_hub import export_entries_as_dduf
>>> pipe = DiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4")
... # ... do some work with the pipeline

>>> def as_entries(pipe: DiffusionPipeline) -> Generator[tuple[str, bytes], None, None]:
...     # Build a generator that yields the entries to add to the DDUF file.
...     # The first element of the tuple is the filename in the DDUF archive (must use UNIX separator!). The second element is the content of the file.
...     # Entries will be evaluated lazily when the DDUF file is created (only 1 entry is loaded in memory at a time)
...     yield "vae/config.json", pipe.vae.to_json_string().encode()
...     yield "vae/diffusion_pytorch_model.safetensors", safetensors.torch.save(pipe.vae.state_dict())
...     yield "text_encoder/config.json", pipe.text_encoder.config.to_json_string().encode()
...     yield "text_encoder/model.safetensors", safetensors.torch.save(pipe.text_encoder.state_dict())
...     # ... add more entries here

>>> export_entries_as_dduf(dduf_path="stable-diffusion-v1-4.dduf", entries=as_entries(pipe))
```

#### Huggingface_hub.export_folder_as_dduf[[huggingface_hub.export_folder_as_dduf]]

```python
huggingface_hub.export_folder_as_dduf(dduf_path: str | os.PathLike, folder_path: str | os.PathLike)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_dduf.py#L249)

**参数：**

dduf_path（`str`或`os.PathLike`）：要写入的DDUF文件的路径。

folder_path（`str`或`os.PathLike`）：包含扩散模型的文件夹的路径。

将文件夹导出为 DDUF 文件。

A在引擎盖下使用[export_entries_as_dduf()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.export_entries_as_dduf)。

示例：
```python
>>> from huggingface_hub import export_folder_as_dduf
>>> export_folder_as_dduf(dduf_path="FLUX.1-dev.dduf", folder_path="path/to/FLUX.1-dev")
```

#### Huggingface_hub.read_dduf_file[[huggingface_hub.read_dduf_file]]

```python
huggingface_hub.read_dduf_file(dduf_path: os.PathLike | str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_dduf.py#L91)

**参数：**

dduf_path（`str`或`os.PathLike`）：要读取的DDUF文件的路径。

**返回：** `dict[str, DDUFEntry]`

按文件名索引的[DDUFEntry](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.DDUFEntry)字典。

**加薪：** `-`

- - -- `DDUFCorruptedFileError`：如果 DDUF 文件已损坏（即不遵循 DDUF 格式）。

读取 DDUF 文件并返回条目字典。

仅读取元数据，不会将数据加载到内存中。

示例：
```python
>>> import json
>>> import safetensors.torch
>>> from huggingface_hub import read_dduf_file

# Read DDUF metadata
>>> dduf_entries = read_dduf_file("FLUX.1-dev.dduf")

# Returns a mapping filename <> DDUFEntry
>>> dduf_entries["model_index.json"]
DDUFEntry(filename='model_index.json', offset=66, length=587)

# Load model index as JSON
>>> json.loads(dduf_entries["model_index.json"].read_text())
{'_class_name': 'FluxPipeline', '_diffusers_version': '0.32.0.dev0', '_name_or_path': 'black-forest-labs/FLUX.1-dev', ...

# Load VAE weights using safetensors
>>> with dduf_entries["vae/diffusion_pytorch_model.safetensors"].as_mmap() as mm:
...     state_dict = safetensors.torch.load(mm)
```

#### Huggingface_hub.DDUFEntry[[huggingface_hub.DDUFEntry]]

```python
huggingface_hub.DDUFEntry(filename: str, length: int, offset: int, dduf_path: Path)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_dduf.py#L36)

**参数：**filename (str) ：DDUF 存档中的文件名。

offset (int) ：文件在 DDUF 存档中的偏移量。

length (int) ：DDUF 存档中文件的长度。

dduf_path (str) ：DDUF 存档的路径（供内部使用）。

表示 DDUF 文件中的文件条目的对象。

有关如何读取 DDUF 文件，请参阅[read_dduf_file()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.read_dduf_file)。

#### as_mmap[[huggingface_hub.DDUFEntry.as_mmap]]

```python
as_mmap()
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_dduf.py#L58)

将文件作为内存映射文件打开。

对于直接从文件加载安全张量很有用。

示例：
```py
>>> import safetensors.torch
>>> with entry.as_mmap() as mm:
...     tensors = safetensors.torch.load(mm)
```

#### read_text[[huggingface_hub.DDUFEntry.read_text]]

```python
read_text(encoding: str = 'utf-8')
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_dduf.py#L75)

以文本形式读取文件。

对于“.txt”和“.json”条目很有用。

示例：
```py
>>> import json
>>> index = json.loads(entry.read_text())
```

### 错误[[huggingface_hub.errors.DDUFError]]

#### Huggingface_hub.errors.DDUFError[[huggingface_hub.errors.DDUFError]]

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L544)

与 DDUF 格式相关的错误的基本异常。

#### Huggingface_hub.errors.DDUFCorruptedFileError[[huggingface_hub.errors.DDUFCorruptedFileError]]

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L548)

DDUF 文件损坏时引发异常。

#### Huggingface_hub.errors.DDUFExportError[[huggingface_hub.errors.DDUFExportError]]

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L552)

DDUF 导出期间错误的基本异常。#### Huggingface_hub.errors.DDUFInvalidEntryNameError[[huggingface_hub.errors.DDUFInvalidEntryNameError]]

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L556)

当条目名称无效时抛出异常。

## 保存张量

`serialization`模块的主要助手将火炬`nn.Module`作为输入并将其保存到磁盘。它处理保存共享张量的逻辑（参见[safetensors explanation](https://huggingface.co/docs/safetensors/torch_shared_tensors)）以及将状态字典分割成分片的逻辑，在底层使用[split_torch_state_dict_into_shards()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.split_torch_state_dict_into_shards)。目前仅支持`torch`框架。

如果您想保存状态字典（例如层名称和相关张量之间的映射）而不是`nn.Module`，您可以使用[save_torch_state_dict()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.save_torch_state_dict)，它提供相同的功能。例如，如果您想在保存之前将自定义逻辑应用于状态字典，这非常有用。

### save_torch_model[[huggingface_hub.save_torch_model]]

#### Huggingface_hub.save_torch_model[[huggingface_hub.save_torch_model]]

```python
huggingface_hub.save_torch_model(model: torch.nn.Module, save_directory: str | pathlib.Path, filename_pattern: str | None = None, force_contiguous: bool = True, max_shard_size: int | str = '5GB', metadata: dict[str, str] | None = None, safe_serialization: bool = True, is_main_process: bool = True, shared_tensors_to_discard: list[str] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L47)

**参数：**

model (`torch.nn.Module`) ：保存在磁盘上的模型。

save_directory（`str`或`Path`）：保存模型的目录。filename_pattern (`str`, *可选*) ：生成保存模型的文件名的模式。 Pattern 必须是可以使用 `filename_pattern.format(suffix=...)` 格式化的字符串，并且必须包含关键字 `suffix` 默认为 `"model{suffix}.safetensors"` 或 `pytorch_model{suffix}.bin`，具体取决于 `safe_serialization` 参数。

force_contigious (`boolean`, *可选*) ：强制将 state_dict 保存为连续张量。这对模型的正确性没有影响，但如果专门为此选择张量的布局，则可能会改变性能。默认为 `True`。

max_shard_size（`int`或`str`，*可选*）：每个分片的最大大小，以字节为单位。默认为 5GB。

元数据（`dict[str, str]`，*可选*）：与模型一起保存的额外信息。将为每个删除的张量添加一些元数据。这些信息不足以恢复整个共享​​结构，但可能有助于理解事物。

safe_serialization (`bool`, *可选*) ：是否保存为安全张量，这是默认行为。如果`False`，则分片将保存为pickle。出于安全原因，建议使用安全序列化。另存为 pickle 已被弃用，并将在未来版本中删除。is_main_process (`bool`, *可选*) ：调用此进程的进程是否为主进程。在像 TPU 这样的分布式训练中并且需要从所有进程调用此函数时非常有用。在这种情况下，仅在主进程上设置 `is_main_process=True` 以避免竞争条件。默认为 True。

shared_tensors_to_discard (`list[str]`, *可选*) ：保存共享张量时要删除的张量名称列表。如果未提供并且检测到共享张量，它将按字母顺序删除名字。

将给定的火炬模型保存到磁盘，处理分片和共享张量问题。

另请参阅[save_torch_state_dict()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.save_torch_state_dict)以更灵活地保存状态字典。

有关张量共享的更多信息，请查看[this guide](https://huggingface.co/docs/safetensors/torch_shared_tensors)。

模型状态字典被分成多个分片，以便每个分片都小于给定的大小。碎片是
与给定的 `filename_pattern` 一起保存在 `save_directory` 中。如果模型太大而无法放入单个分片中，
`save_directory`中保存有一个索引文件，以指示每个张量的保存位置。这个助手使用
[split_torch_state_dict_into_shards()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.split_torch_state_dict_into_shards) 在引擎盖下。如果`safe_serialization`是`True`，则分片保存为
安全张量（默认）。否则，碎片将保存为 pickle。在保存模型之前，会清除 `save_directory` 之前的任何分片文件。

> [!警告]
> 如果其中一个模型的张量大于 `max_shard_size`，它将最终出现在自己的分片中，该分片将具有
> 尺寸大于`max_shard_size`。

> [!警告]
> 如果您的模型是 `transformers.PreTrainedModel`，则应将 `model._tied_weights_keys` 作为 `shared_tensors_to_discard` 传递，以正确处理共享张量保存。这确保了在保存过程中丢弃正确的重复张量。

示例：

```py
>>> from huggingface_hub import save_torch_model
>>> model = ... # A PyTorch model

# Save state dict to "path/to/folder". The model will be split into shards of 5GB each and saved as safetensors.
>>> save_torch_model(model, "path/to/folder")

# Load model back
>>> from huggingface_hub import load_torch_model  # TODO
>>> load_torch_model(model, "path/to/folder")
>>>
```

### save_torch_state_dict[[huggingface_hub.save_torch_state_dict]]

#### Huggingface_hub.save_torch_state_dict[[huggingface_hub.save_torch_state_dict]]

```python
huggingface_hub.save_torch_state_dict(state_dict: dict[str, 'torch.Tensor'], save_directory: str | pathlib.Path, filename_pattern: str | None = None, force_contiguous: bool = True, max_shard_size: int | str = '5GB', metadata: dict[str, str] | None = None, safe_serialization: bool = True, is_main_process: bool = True, shared_tensors_to_discard: list[str] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L141)

**参数：**

state_dict (`dict[str, torch.Tensor]`) ：要保存的状态字典。

save_directory（`str`或`Path`）：保存模型的目录。

filename_pattern (`str`, *可选*) ：生成保存模型的文件名的模式。 Pattern 必须是可以使用 `filename_pattern.format(suffix=...)` 格式化的字符串，并且必须包含关键字 `suffix` 默认为 `"model{suffix}.safetensors"` 或 `pytorch_model{suffix}.bin`，具体取决于 `safe_serialization` 参数。force_contigious (`boolean`, *可选*) ：强制将 state_dict 保存为连续张量。这对模型的正确性没有影响，但如果专门为此选择张量的布局，则可能会改变性能。默认为`True`。

max_shard_size（`int`或`str`，*可选*）：每个分片的最大大小，以字节为单位。默认为 5GB。

元数据（`dict[str, str]`，*可选*）：与模型一起保存的额外信息。将为每个删除的张量添加一些元数据。这些信息不足以恢复整个共享​​结构，但可能有助于理解事物。

safe_serialization (`bool`, *可选*) ：是否保存为安全张量，这是默认行为。如果`False`，则分片将保存为pickle。出于安全原因，建议使用安全序列化。另存为 pickle 已被弃用，并将在未来版本中删除。is_main_process (`bool`, *可选*) ：调用此进程的进程是否为主进程。在像 TPU 这样的分布式训练中并且需要从所有进程调用此函数时非常有用。在这种情况下，仅在主进程上设置 `is_main_process=True` 以避免竞争条件。默认为 True。

shared_tensors_to_discard (`list[str]`, *可选*) ：保存共享张量时要删除的张量名称列表。如果未提供并且检测到共享张量，它将按字母顺序删除名字。

将模型状态字典保存到磁盘，处理分片和共享张量问题。

另请参阅[save_torch_model()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.save_torch_model)直接保存 PyTorch 模型。

有关张量共享的更多信息，请查看[this guide](https://huggingface.co/docs/safetensors/torch_shared_tensors)。

模型状态字典被分成多个分片，以便每个分片都小于给定的大小。碎片是
与给定的 `filename_pattern` 一起保存在 `save_directory` 中。如果模型太大而无法放入单个分片中，
`save_directory`中保存有一个索引文件，以指示每个张量的保存位置。这个助手使用
[split_torch_state_dict_into_shards()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.split_torch_state_dict_into_shards) 在引擎盖下。如果`safe_serialization`是`True`，则分片保存为
安全张量（默认）。否则，碎片将保存为 pickle。在保存模型之前，会清除 `save_directory` 之前的任何分片文件。

> [!警告]
> 如果其中一个模型的张量大于 `max_shard_size`，它将最终出现在自己的分片中，该分片将具有
> 尺寸大于`max_shard_size`。

> [!警告]
> 如果您的模型是 `transformers.PreTrainedModel`，则应将 `model._tied_weights_keys` 作为 `shared_tensors_to_discard` 传递，以正确处理共享张量保存。这确保了在保存过程中丢弃正确的重复张量。

示例：

```py
>>> from huggingface_hub import save_torch_state_dict
>>> model = ... # A PyTorch model

# Save state dict to "path/to/folder". The model will be split into shards of 5GB each and saved as safetensors.
>>> state_dict = model_to_save.state_dict()
>>> save_torch_state_dict(state_dict, "path/to/folder")
```

`serialization` 模块还包含低级帮助程序，用于将状态字典拆分为多个分片，同时在此过程中创建适当的索引。这些助手可用于 `torch` 张量，并且旨在轻松扩展到任何其他 ML 框架。

### split_torch_state_dict_into_shards[[huggingface_hub.split_torch_state_dict_into_shards]]

#### Huggingface_hub.split_torch_state_dict_into_shards[[huggingface_hub.split_torch_state_dict_into_shards]]

```python
huggingface_hub.split_torch_state_dict_into_shards(state_dict: dict[str, 'torch.Tensor'], filename_pattern: str = 'model{suffix}.safetensors', max_shard_size: int | str = '5GB')
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L302)

**参数：**

state_dict (`dict[str, torch.Tensor]`) ：要保存的状态字典。filename_pattern (`str`, *可选*) ：生成保存模型的文件名的模式。 Pattern 必须是可以使用 `filename_pattern.format(suffix=...)` 格式化的字符串，并且必须包含关键字 `suffix` 默认为 `"model{suffix}.safetensors"`。

max_shard_size（`int`或`str`，*可选*）：每个分片的最大大小，以字节为单位。默认为 5GB。

**返回：** `StateDictSplit`

一个 `StateDictSplit` 对象，包含分片和检索它们的索引。

将模型状态字典拆分为分片，使每个分片小于给定大小。

分片是通过按照键的顺序迭代 `state_dict` 来确定的。没有优化
使每个分片尽可能接近通过的最大大小。例如，如果限制是 10GB 并且我们
有大小为 [6GB, 6GB, 2GB, 6GB, 2GB, 2GB] 的张量，它们将被分片为 [6GB], [6+2GB], [6+2+2GB] 而不是
[6+2+2GB]、[6+2GB]、[6GB]。

> [!提示]
> 要将模型状态字典保存到磁盘，请参阅[save_torch_state_dict()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.save_torch_state_dict)。这个助手使用
> `split_torch_state_dict_into_shards` 在引擎盖下。

> [!警告]
> 如果其中一个模型的张量大于 `max_shard_size`，它将最终出现在自己的分片中，该分片将具有
> 尺寸大于`max_shard_size`。

示例：
```py
>>> import json
>>> import os
>>> from safetensors.torch import save_file as safe_save_file
>>> from huggingface_hub import split_torch_state_dict_into_shards

>>> def save_state_dict(state_dict: dict[str, torch.Tensor], save_directory: str):
...     state_dict_split = split_torch_state_dict_into_shards(state_dict)
...     for filename, tensors in state_dict_split.filename_to_tensors.items():
...         shard = {tensor: state_dict[tensor] for tensor in tensors}
...         safe_save_file(
...             shard,
...             os.path.join(save_directory, filename),
...             metadata={"format": "pt"},
...         )
...     if state_dict_split.is_sharded:
...         index = {
...             "metadata": state_dict_split.metadata,
...             "weight_map": state_dict_split.tensor_to_filename,
...         }
...         with open(os.path.join(save_directory, "model.safetensors.index.json"), "w") as f:
...             f.write(json.dumps(index, indent=2))
```### split_state_dict_into_shards_factory[[huggingface_hub.split_state_dict_into_shards_factory]]

这是每个特定于框架的帮助器派生的底层工厂。在实践中，除非您需要将其调整到尚不支持的框架，否则您不需要直接使用该工厂。如果是这种情况，请通过 `huggingface_hub` 存储库上的 [opening a new issue](https://github.com/huggingface/huggingface_hub/issues/new) 告知我们。

#### Huggingface_hub.split_state_dict_into_shards_factory[[huggingface_hub.split_state_dict_into_shards_factory]]

```python
huggingface_hub.split_state_dict_into_shards_factory(state_dict: dict[str, ~TensorT], get_storage_size: collections.abc.Callable[[~TensorT], int], filename_pattern: str, get_storage_id: collections.abc.Callable[[~TensorT], typing.Optional[typing.Any]] = <function <lambda> at 0x7f11949293f0>, max_shard_size: int | str = '5GB')
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_base.py#L50)

**参数：**

state_dict (`dict[str, Tensor]`) ：要保存的状态字典。

get_storage_size (`Callable[[Tensor], int]`) ：返回张量保存在磁盘上时的大小（以字节为单位）的函数。

get_storage_id (`Callable[[Tensor], Optional[Any]]`, *可选*) ：将唯一标识符返回到张量存储的函数。多个不同的张量可以共享相同的底层存储。在该张量的生命周期内，该标识符保证是唯一且恒定的。具有不重叠生命周期的两个张量存储可以具有相同的id。filename_pattern (`str`, *可选*) ：生成保存模型的文件名的模式。 Pattern 必须是可以使用`filename_pattern.format(suffix=...)`格式化的字符串，并且必须包含关键字`suffix`

max_shard_size（`int`或`str`，*可选*）：每个分片的最大大小，以字节为单位。默认为 5GB。

**返回：** `StateDictSplit`

一个 `StateDictSplit` 对象，包含分片和检索它们的索引。

将模型状态字典拆分为分片，使每个分片小于给定大小。

分片是通过按照键的顺序迭代 `state_dict` 来确定的。没有优化
使每个分片尽可能接近通过的最大大小。例如，如果限制是 10GB 并且我们
有大小为 [6GB, 6GB, 2GB, 6GB, 2GB, 2GB] 的张量，它们将被分片为 [6GB], [6+2GB], [6+2+2GB] 而不是
[6+2+2GB]、[6+2GB]、[6GB]。

> [!警告]
> 如果其中一个模型的张量大于 `max_shard_size`，它将最终出现在自己的分片中，该分片将具有
> 尺寸大于`max_shard_size`。

## 加载张量加载助手支持 safetensors 或 pickle 格式的单文件和分片检查点。 [load_torch_model()](/docs/huggingface_hub/v2.6.0/en/package_reference/serialization#huggingface_hub.load_torch_model) 采用 `nn.Module` 和检查点路径（单个文件或目录）作为输入，并将权重加载到模型中。

> [!警告]
> 两个助手都默认为 `safe=True`，这意味着检查点始终使用 safetensors 加载器反序列化 - 无论文件命名如何。加载 pickle 检查点需要显式选择，因为 unpickle 在加载时执行任意代码：
> ```py
> >>> from huggingface_hub import load_state_dict_from_file, load_torch_model
>
> # Raises: the file is not safetensors
> >>> load_state_dict_from_file("path/to/pytorch_model.bin")
> >>> load_torch_model(model, "path/to/pytorch_model.bin")
>
> # Explicit opt-in
> >>> load_state_dict_from_file("path/to/pytorch_model.bin", safe=False)
> >>> load_torch_model(model, "path/to/pytorch_model.bin", safe=False)
> ```
> pickle 路径另外默认为 `weights_only=True`，即 torch 的受限 unpickler。保存非张量对象（优化器状态、整个模型……）的检查点需要在 `safe=False` 之上。

### load_torch_model[[huggingface_hub.load_torch_model]]

#### Huggingface_hub.load_torch_model[[huggingface_hub.load_torch_model]]

```python
huggingface_hub.load_torch_model(model: torch.nn.Module, checkpoint_path: str | os.PathLike, strict: bool = False, safe: bool = True, weights_only: bool = True, map_location: typing.Union[str, ForwardRef('torch.device'), NoneType] = None, mmap: bool = False, filename_pattern: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L375)

**参数：**

model (`torch.nn.Module`) ：加载检查点的模型。

checkpoint_path（`str`或`os.PathLike`）：检查点文件或包含检查点的目录的路径。strict (`bool`，*可选*，默认为`False`)：是否严格强制模型状态字典中的键与检查点中的键匹配。与 `torch.nn.Module.load_state_dict` 一样，检查点加载后就会进行检查，因此在引发错误时模型可能已部分更新。

safe（`bool`，*可选*，默认为`True`）：如果`safe`为True，则将加载safetensors文件。如果 `safe` 为 False，该函数将首先尝试加载安全张量文件（如果可用），否则它将回退到加载 pickle 文件。当 `safe=True` 时，未描述安全张量文件的 `filename_pattern` 将被拒绝。

weights_only（`bool`，*可选*，默认为`True`）：如果为True，则使用torch的受限unpickler仅加载模型权重，而不加载优化器状态和其他元数据。设置为 False 以允许 pickle 检查点中的任意 Python 对象（这会在加载时执行任意代码）。对具有基于 zip 文件的检查点的 PyTorch < 1.13, which has no restricted unpickler and always unpickles without restriction.

map_location (⟦T177⟧ or ⟦T178⟧, *optional*) : A ⟦T179⟧ object, string or a dict specifying how to remap storage locations. It indicates the location where all tensors should be loaded.

mmap (⟦T180⟧, *optional*, defaults to ⟦T181⟧) : Whether to use memory-mapped file loading. Memory mapping can improve loading performance for large models in PyTorch >= 2.1.0 没有影响。

filename_pattern (`str`, *可选*) ：查找索引文件的模式。 Pattern 必须是可以使用 `filename_pattern.format(suffix=...)` 格式化的字符串，并且必须包含关键字 `suffix` 默认为 `"model{suffix}.safetensors"`。**返回：** `NamedTuple`

具有 `missing_keys` 和 `unexpected_keys` 字段的命名元组。
- `missing_keys` 是包含缺失键的 str 列表，即模型中但不在检查点中的键。
- `unexpected_keys` 是包含意外键的 str 列表，即位于检查点但不在模型中的键。

**加薪：** ``FileNotFoundError`` or ``ImportError`` or ``ValueError``

- [⟦T196⟧](https://docs.python.org/3/library/exceptions.html#FileNotFoundError) -- 
  如果检查点文件或目录不存在。
- [⟦T197⟧](https://docs.python.org/3/library/exceptions.html#ImportError) -- 
  如果在尝试分别加载 .safetensors 文件或 PyTorch 检查点时未安装 safetensors 或 torch。
- [⟦T198⟧](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  如果无法确定检查点格式。

将检查点加载到模型中，处理分片和非分片检查点。

示例：
```python
>>> from huggingface_hub import load_torch_model
>>> model = ... # A PyTorch model
>>> load_torch_model(model, "path/to/checkpoint")
```

### load_state_dict_from_file[[huggingface_hub.load_state_dict_from_file]]

#### Huggingface_hub.load_state_dict_from_file[[huggingface_hub.load_state_dict_from_file]]

```python
huggingface_hub.load_state_dict_from_file(checkpoint_file: str | os.PathLike, map_location: typing.Union[str, ForwardRef('torch.device'), NoneType] = None, weights_only: bool = True, mmap: bool = False, safe: bool = True)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L633)

**参数：**

checkpoint_file (`str` 或 `os.PathLike`) ：要加载的检查点文件的路径。可以是安全张量或 pickle (`.bin`) 检查点。map_location (`str` or `torch.device`, *optional*) : A `torch.device` object, string or a dict specifying how to remap storage locations.它指示应加载所有张量的位置。

weights_only（`bool`，*可选*，默认为`True`）：如果为True，则使用torch的受限unpickler仅加载模型权重，而不加载优化器状态和其他元数据。设置为 False 以允许 pickle 检查点中的任意 Python 对象（这会在加载时执行任意代码）。 Has no effect when loading safetensors files, nor on PyTorch < 1.13 which has no restricted unpickler — those versions always unpickle without restriction and a warning is logged.

mmap (⟦T207⟧, *optional*, defaults to ⟦T208⟧) : Whether to use memory-mapped file loading. Memory mapping can improve loading performance for large models in PyTorch >= 2.1.0 with zipfile-based checkpoints. Has no effect when loading safetensors files, as the `safetensors` library uses memory mapping by default.

safe (`bool`, *optional*, defaults to `True`) : If True, the checkpoint is always loaded as safetensors, whatever its name.任何其他格式（例如 pickle `.bin` 文件）都会引发 `ValueError` 而不是被反序列化：pickle 检查点可以在加载时执行任意代码。如果为 False，则文件将在其名称所示时作为安全张量加载，否则使用 `torch.load`。

**退货：** `Union[dict[str, "torch.Tensor"], Any]`已加载的检查点。
- 对于 safetensors 文件：始终返回将参数名称映射到张量的字典。
- 对于pickle文件：返回任何被pickle的Python对象（通常是一个状态字典，但也可以是
  整个模型、优化器状态或任何其他 Python 对象）。

**加薪：** ``FileNotFoundError`` or ``ImportError`` or ``OSError`` or ``ValueError``

- [⟦T223⟧](https://docs.python.org/3/library/exceptions.html#FileNotFoundError) -- 
  如果检查点文件不存在。
- [⟦T224⟧](https://docs.python.org/3/library/exceptions.html#ImportError) -- 
  如果在尝试分别加载 .safetensors 文件或 PyTorch 检查点时未安装 safetensors 或 torch。
- [⟦T225⟧](https://docs.python.org/3/library/exceptions.html#OSError) -- 
  如果检查点文件格式无效或者 git-lfs 文件未正确下载。
- [⟦T226⟧](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  如果检查点文件路径为空或无效，或者无法反序列化为安全张量
  `safe=True`（通过`safe=False`以允许pickle检查点）。

加载检查点文件，处理安全张量和 pickle 检查点格式。

示例：
```python
>>> from huggingface_hub import load_state_dict_from_file

# Load a safetensors checkpoint (safe by default)
>>> state_dict = load_state_dict_from_file("path/to/model.safetensors", safe=True)
>>> model.load_state_dict(state_dict)

# Load a pickle checkpoint. `safe=False` is required: pickle files can execute arbitrary code.
>>> state_dict = load_state_dict_from_file("path/to/model.bin", safe=False, map_location="cpu")
>>> model.load_state_dict(state_dict)
```

## 张量助手

### get_torch_storage_id[[huggingface_hub.get_torch_storage_id]]

#### Huggingface_hub.get_torch_storage_id[[huggingface_hub.get_torch_storage_id]]

```python
huggingface_hub.get_torch_storage_id(tensor: torch.Tensor)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L878)

将唯一标识符返回到张量存储。多个不同的张量可以共享相同的底层存储。这个标识符是
保证该张量在其生命周期内的存储是唯一且恒定的。两个张量存储
非重叠的生命周期可能具有相同的 id。
对于元张量，我们返回 None，因为我们无法判断它们是否共享相同的存储。

摘自https://github.com/huggingface/transformers/blob/1ecf5f7c982d761b4daaa96719d162c324187c64/src/transformers/pytorch_utils.py#L278。

### get_torch_storage_size[[huggingface_hub.get_torch_storage_size]]

#### Huggingface_hub.get_torch_storage_size[[huggingface_hub.get_torch_storage_size]]

```python
huggingface_hub.get_torch_storage_size(tensor: torch.Tensor)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/serialization/_torch.py#L895)

摘自https://github.com/huggingface/safetensors/blob/08db34094e9e59e2f9218f2df133b7b4aaff5a99/bindings/python/py_src/safetensors/torch.py#L31C1-L41C59

### 严格的数据类
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/dataclasses.md

# 严格的数据类`huggingface_hub` 包提供了一个实用程序来创建**严格的数据类**。这些是 Python 标准 `dataclass` 的增强版本，具有附加验证功能。严格的数据类确保字段在初始化和分配期间都得到验证，这使得它们非常适合数据完整性至关重要的场景。

## 概述

严格的数据类是使用 `@strict` 装饰器创建的。它们通过以下方式扩展常规数据类的功能：

- 根据类型提示验证字段类型
- 支持自定义验证器进行额外检查
- 可以选择在构造函数中允许任意关键字参数
- 在初始化和分配期间验证字段

## 好处

- **数据完整性**：确保字段始终包含有效数据
- **易于使用**：与 Python 的 `dataclass` 模块无缝集成
- **灵活性**：支持复杂验证逻辑的自定义验证器
- **轻量级**：不需要额外的依赖项，例如 Pydantic、attrs 或类似的库

## 用法

### 基本示例

```python
from dataclasses import dataclass
from huggingface_hub.dataclasses import strict, as_validated_field

# Custom validator to ensure a value is positive
@as_validated_field
def positive_int(value: int):
    if not value > 0:
        raise ValueError(f"Value must be positive, got {value}")

@strict
@dataclass
class Config:
    model_type: str
    hidden_size: int = positive_int(default=16)
    vocab_size: int = 32  # Default value

    # Methods named `validate_xxx` are treated as class-wise validators
    def validate_big_enough_vocab(self):
        if self.vocab_size < self.hidden_size:
            raise ValueError(f"vocab_size ({self.vocab_size}) must be greater than hidden_size ({self.hidden_size})")
```

字段在初始化期间进行验证：

```python
config = Config(model_type="bert", hidden_size=24)   # Valid
config = Config(model_type="bert", hidden_size=-1)   # Raises StrictDataclassFieldValidationError
```

初始化期间也会验证字段之间的一致性（按类验证）：

```python
# `vocab_size` too small compared to `hidden_size`
config = Config(model_type="bert", hidden_size=32, vocab_size=16)   # Raises StrictDataclassClassValidationError
```字段也会在分配期间进行验证：

```python
config.hidden_size = 512  # Valid
config.hidden_size = -1   # Raises StrictDataclassFieldValidationError
```

要在分配后重新运行类范围的验证，您必须显式调用 `.validate`：

```python
config.validate()  # Runs all class validators
```

### 自定义验证器

您可以使用 `validated_field` 将多个自定义验证器附加到字段。验证器是一个可调用的函数，它接受单个参数，并在该值无效时引发异常。

```python
from dataclasses import dataclass
from huggingface_hub.dataclasses import strict, validated_field

def positive_int(value: int):
    if value <= 0:
        raise ValueError(f"Value must be positive, got {value}")

def multiple_of_64(value: int):
    if value % 64 != 0:
        raise ValueError(f"Value must be a multiple of 64, got {value}")

@strict
@dataclass
class Config:
    hidden_size: int = validated_field(validator=[positive_int, multiple_of_64])
```

在此示例中，两个验证器都应用于 `hidden_size` 字段。

### 附加关键字参数

默认情况下，严格数据类仅接受类中定义的字段。您可以通过在 `@strict` 装饰器中设置 `accept_kwargs=True` 来允许其他关键字参数。

```python
from dataclasses import dataclass
from huggingface_hub.dataclasses import strict

@strict(accept_kwargs=True)
@dataclass
class ConfigWithKwargs:
    model_type: str
    vocab_size: int = 16

config = ConfigWithKwargs(model_type="bert", vocab_size=30000, extra_field="extra_value")
print(config)  # ConfigWithKwargs(model_type='bert', vocab_size=30000, *extra_field='extra_value')
```

其他关键字参数出现在数据类的字符串表示形式中，但以 `*` 为前缀，以突出显示它们未经验证。

### 与类型提示集成

严格的数据类尊重类型提示并自动验证它们。例如：

```python
from typing import List
from dataclasses import dataclass
from huggingface_hub.dataclasses import strict

@strict
@dataclass
class Config:
    layers: List[int]

config = Config(layers=[64, 128])  # Valid
config = Config(layers="not_a_list")  # Raises StrictDataclassFieldValidationError
```

支持的类型包括：
- 任意
- 联盟
- 可选
- 字面意思
- 列表
- 字典
- 元组
- 设置

以及这些类型的任意组合。如果您需要更复杂的类型验证，可以通过自定义验证器来完成。

### 类验证器名为 `validate_xxx` 的方法被视为类验证器。这些方法必须仅采用 `self` 作为参数。类验证器在初始化期间运行一次，就在`__post_init__`之后。您可以根据需要定义任意多个 - 它们将按照出现的顺序依次执行。

请注意，初始化后更新字段时，类验证器不会自动重新运行。要手动重新验证对象，您需要调用`obj.validate()`。

```py
from dataclasses import dataclass
from huggingface_hub.dataclasses import strict

@strict
@dataclass
class Config:
    foo: str
    foo_length: int
    upper_case: bool = False

    def validate_foo_length(self):
        if len(self.foo) != self.foo_length:
            raise ValueError(f"foo must be {self.foo_length} characters long, got {len(self.foo)}")

    def validate_foo_casing(self):
        if self.upper_case and self.foo.upper() != self.foo:
            raise ValueError(f"foo must be uppercase, got {self.foo}")

config = Config(foo="bar", foo_length=3) # ok

config.upper_case = True
config.validate() # Raises StrictDataclassClassValidationError

Config(foo="abcd", foo_length=3) # Raises StrictDataclassClassValidationError
Config(foo="Bar", foo_length=3, upper_case=True) # Raises StrictDataclassClassValidationError
```

> [!警告]
> 方法`.validate()` 是严格数据类上的保留名称。
> 为了防止意外行为，如果您的类已经定义了一个 `StrictDataclassDefinitionError` 错误，则会引发该错误。

## API 参考

### `@strict`[[huggingface_hub.dataclasses.strict]]

`@strict` 装饰器通过严格的验证增强了数据类。

#### Huggingface_hub.dataclasses.strict[[huggingface_hub.dataclasses.strict]]

```python
huggingface_hub.dataclasses.strict(accept_kwargs: bool = False)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/dataclasses.py#L56)

**参数：**

cls ：要转换为严格数据类的类。

Accept_kwargs (`bool`, *可选*) ：如果为 True，则允许 `__init__` 中的任意关键字参数。默认为 False。

**退货：**

增强的数据类，对字段分配进行严格验证。

装饰器向数据类添加严格的验证。该装饰器必须在`@dataclass`之上使用，以确保IDE和静态类型工具
将该类识别为数据类。

可以带或不带参数使用：
- `@strict`
- `@strict(accept_kwargs=True)`

示例：
```py
>>> from dataclasses import dataclass
>>> from huggingface_hub.dataclasses import as_validated_field, strict, validated_field

>>> @as_validated_field
>>> def positive_int(value: int):
...     if not value >= 0:
...         raise ValueError(f"Value must be positive, got {value}")

>>> @strict(accept_kwargs=True)
... @dataclass
... class User:
...     name: str
...     age: int = positive_int(default=10)

# Initialize
>>> User(name="John")
User(name='John', age=10)

# Extra kwargs are accepted
>>> User(name="John", age=30, lastname="Doe")
User(name='John', age=30, *lastname='Doe')

# Invalid type => raises
>>> User(name="John", age="30")
huggingface_hub.errors.StrictDataclassFieldValidationError: Validation error for field 'age':
    TypeError: Field 'age' expected int, got str (value: '30')

# Invalid value => raises
>>> User(name="John", age=-1)
huggingface_hub.errors.StrictDataclassFieldValidationError: Validation error for field 'age':
    ValueError: Value must be positive, got -1
```

### `validate_typed_dict`[[huggingface_hub.dataclasses.validate_typed_dict]]

验证字典是否符合 `TypedDict` 类中定义的类型的方法。

这相当于数据类验证，但对于 `TypedDict`s。由于类型化字典永远不会被实例化（仅由静态类型检查器使用），因此必须手动调用验证步骤。

#### Huggingface_hub.dataclasses.validate_typed_dict[[huggingface_hub.dataclasses.validate_typed_dict]]

```python
huggingface_hub.dataclasses.validate_typed_dict(schema: type[~TypedDictType], data: dict)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/dataclasses.py#L286)

**参数：**

schema (`type[TypedDictType]`) ：定义预期结构和类型的 TypedDict 类。

data (`dict`) ：要验证的字典。

**加薪：** ``StrictDataclassFieldValidationError``

- ``StrictDataclassFieldValidationError`` -- 
  如果字典中的任何字段不符合预期类型。

验证字典是否符合 TypedDict 类中定义的类型。

在底层，类型化的字典被转换为严格的数据类，并使用 `@strict` 装饰器进行验证。

示例：
```py
>>> from typing import Annotated, TypedDict
>>> from huggingface_hub.dataclasses import validate_typed_dict

>>> def positive_int(value: int):
...     if not value >= 0:
...         raise ValueError(f"Value must be positive, got {value}")

>>> class User(TypedDict):
...     name: str
...     age: Annotated[int, positive_int]

>>> # Valid data
>>> validate_typed_dict(User, {"name": "John", "age": 30})

>>> # Invalid type for age
>>> validate_typed_dict(User, {"name": "John", "age": "30"})
huggingface_hub.errors.StrictDataclassFieldValidationError: Validation error for field 'age':
    TypeError: Field 'age' expected int, got str (value: '30')

>>> # Invalid value for age
>>> validate_typed_dict(User, {"name": "John", "age": -1})
huggingface_hub.errors.StrictDataclassFieldValidationError: Validation error for field 'age':
    ValueError: Value must be positive, got -1
```

### `as_validated_field`[[huggingface_hub.dataclasses.as_validated_field]]装饰器创建一个`validated_field`。建议用于具有单个验证器的字段以避免样板代码。

#### Huggingface_hub.dataclasses.as_validated_field[[huggingface_hub.dataclasses.as_validated_field]]

```python
huggingface_hub.dataclasses.as_validated_field(validator: collections.abc.Callable[[typing.Any], None])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/dataclasses.py#L426)

**参数：**

validator (`Callable`) ：一种将值作为输入并在该值无效时引发 ValueError/TypeError 的方法。

将验证器函数装饰为`validated_field`（即具有自定义验证器的数据类字段）。

### `validated_field`[[huggingface_hub.dataclasses.validated_field]]

创建具有自定义验证的数据类字段。

#### Huggingface_hub.dataclasses.validated_field[[huggingface_hub.dataclasses.validated_field]]

```python
huggingface_hub.dataclasses.validated_field(validator: list[collections.abc.Callable[[typing.Any], None]] | collections.abc.Callable[[typing.Any], None], default: typing.Any = <dataclasses._MISSING_TYPE object at 0x7f11984e69e0>, default_factory: typing.Any = <dataclasses._MISSING_TYPE object at 0x7f11984e69e0>, init: bool = True, repr: bool = True, hash: bool | None = None, compare: bool = True, metadata: dict | None = None, **kwargs: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/dataclasses.py#L383)

**参数：**

验证器（`Callable` 或 `list[Callable]`）：一种将值作为输入并在该值无效时引发 ValueError/TypeError 的方法。可以是应用多个检查的验证器列表。

- ****kwargs** ：传递给`dataclasses.field()`的附加参数。

**退货：**

元数据中附加了验证器的字段

使用自定义验证器创建数据类字段。

对一个字段应用多项检查很有用。如果只应用一条规则，请查看 `as_validated_field` 装饰器。### 错误[[huggingface_hub.errors.StrictDataclassError]]

#### Huggingface_hub.errors.StrictDataclassError[[huggingface_hub.errors.StrictDataclassError]]

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L563)

严格数据类的基本异常。

#### Huggingface_hub.errors.StrictDataclassDefinitionError[[huggingface_hub.errors.StrictDataclassDefinitionError]]

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L567)

当严格数据类定义不正确时抛出异常。

#### Huggingface_hub.errors.StrictDataclassFieldValidationError[[huggingface_hub.errors.StrictDataclassFieldValidationError]]

```python
huggingface_hub.errors.StrictDataclassFieldValidationError(field: str, cause: Exception)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/errors.py#L571)

当严格数据类对给定字段的验证失败时抛出异常。

## 为什么不使用`pydantic`？ （或`attrs`？或`marshmallow_dataclass`？）- 请参阅 https://github.com/huggingface/transformers/issues/36329 中有关添加 Pydantic 作为依赖项的讨论。这将是一个沉重的补充，需要仔细的逻辑来支持 v1 和 v2。
- 我们不需要 Pydantic 的大部分功能，尤其是那些与自动转换、jsonschema、序列化、别名等相关的功能。
- 我们不需要从字典实例化类的能力。
- 我们不想改变数据。在`@strict`中，“验证”的意思是“检查值是否有效”。在 Pydantic 中，“验证”意味着“转换一个值，可能会改变它，然后检查它是否有效”。
- 我们不需要极快的验证。 `@strict` 不适用于性能至关重要的重负载。常见用例涉及验证模型配置（执行一次，与运行模型相比可以忽略不计）。这使我们能够保持最少的代码。

### OAuth
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/oauth.md