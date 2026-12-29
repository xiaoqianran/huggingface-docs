<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 主要类

## 数据集信息[[数据集.数据集信息]]

#### datasets.DatasetInfo[[datasets.DatasetInfo]]

```python
datasets.DatasetInfo(description: str = <factory>, citation: str = <factory>, homepage: str = <factory>, license: str = <factory>, features: typing.Optional[datasets.features.features.Features] = None, post_processed: typing.Optional[datasets.info.PostProcessedInfo] = None, supervised_keys: typing.Optional[datasets.info.SupervisedKeysData] = None, builder_name: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, version: typing.Union[str, datasets.utils.version.Version, NoneType] = None, splits: typing.Optional[datasets.splits.SplitDict] = None, download_checksums: typing.Optional[dict] = None, download_size: typing.Optional[int] = None, post_processing_size: typing.Optional[int] = None, dataset_size: typing.Optional[int] = None, size_in_bytes: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/info.py#L92)

**参数：**

描述 (`str`) ：数据集的描述。

引用 (`str`)：数据集的 BibTeX 引用。

主页 (`str`) ：数据集官方主页的 URL。

许可证 (`str`) ：数据集的许可证。它可以是许可证的名称或包含许可证条款的段落。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*) ：用于指定数据集列类型的特征。

post_processed (`PostProcessedInfo`，*可选*)：已弃用。有关数据集可能后处理的资源的信息。例如，它可以包含索引的信息。

监督密钥（`SupervisedKeysData`，*可选*）：指定监督学习的输入特征和标签（如果适用于数据集）（来自 TFDS）。

builder_name (`str`, *可选*) ：用于创建数据集的`GeneratorBasedBuilder`子类的名称。它也是数据集构建器类名的 Snake_case 版本。

config_name (`str`, *可选*) ：源自[BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)的配置名称。版本（`str`或[Version](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.Version)，*可选*）：数据集的版本。

splits (`dict`, *可选*) ：拆分名称和元数据之间的映射。

download_checksums (`dict`, *可选*) ：下载数据集校验和的 URL 与相应元数据之间的映射。

download_size (`int`, *可选*) ：要下载以生成数据集的文件的大小，以字节为单位。

post_processing_size (`int`, *可选*) : 已弃用。后处理后的数据集大小（以字节为单位）（如果有）。

dataset_size (`int`, *可选*) ：所有拆分的 Arrow 表的组合大小（以字节为单位）。

size_in_bytes（`int`，*可选*）：与数据集关联的所有文件（下载的文件 + Arrow 文件）的总大小（以字节为单位）。

- ****config_kwargs** （附加关键字参数）：要传递到 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 并在 [DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder) 中使用的关键字参数。

有关数据集的信息。

`DatasetInfo` 记录数据集，包括其名称、版本和功能。
有关完整列表，请参阅构造函数参数和属性。

并非所有字段在构建时都是已知的，并且可能会在以后更新。

#### from_directory[[datasets.DatasetInfo.from_directory]]

```python
from_directory(dataset_info_dir: str, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/info.py#L247)

**参数：**dataset_info_dir (`str`) ：包含元数据文件的目录。这应该是特定数据集版本的根目录。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

从 `dataset_info_dir` 中的 JSON 文件创建 [DatasetInfo](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetInfo)。

该函数更新所有动态生成的字段（num_examples、
[DatasetInfo](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetInfo) 的哈希值、创建时间……）。

这将覆盖所有以前的元数据。

示例：

```py
>>> from datasets import DatasetInfo
>>> ds_info = DatasetInfo.from_directory("/path/to/directory/")
```

#### write_to_directory[[datasets.DatasetInfo.write_to_directory]]

```python
write_to_directory(dataset_info_dir, pretty_print = False, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/info.py#L186)

**参数：**

dataset_info_dir (`str`) ：目标目录。

Pretty_print（`bool`，默认为`False`）：如果`True`，JSON将以缩进级别4进行漂亮打印。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

将 `DatasetInfo` 和许可证（如果存在）作为 JSON 文件写入 `dataset_info_dir`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.info.write_to_directory("/path/to/directory/")
```

## 数据集[[数据集.数据集]]

基类 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 实现由 Apache Arrow 表支持的数据集。

#### datasets.Dataset[[datasets.Dataset]]

```python
datasets.Dataset(arrow_table: Table, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, indices_table: typing.Optional[datasets.table.Table] = None, fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L709)

由箭头表支持的数据集。

#### add_column[[datasets.Dataset.add_column]]

```python
add_column(name: str, column: typing.Union[list, numpy.ndarray], new_fingerprint: typing.Optional[str] = None, feature: typing.Union[dict, list, tuple, datasets.features.features.Value, datasets.features.features.ClassLabel, datasets.features.translation.Translation, datasets.features.translation.TranslationVariableLanguages, datasets.features.features.LargeList, datasets.features.features.List, datasets.features.features.Array2D, datasets.features.features.Array3D, datasets.features.features.Array4D, datasets.features.features.Array5D, datasets.features.audio.Audio, datasets.features.image.Image, datasets.features.mesh.Mesh, datasets.features.video.Video, datasets.features.pdf.Pdf, datasets.features.nifti.Nifti, datasets.features.bio_sequence.BioSequence, datasets.features.bio_structure.BioStructure, NoneType] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6284)**参数：**

名称 (`str`) ：列名称。

列（`list`或`np.array`）：要添加的列数据。

功能（`FeatureType`或`None`，默认为`None`）：列数据类型。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

将列添加到数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> more_text = ds["text"]
>>> ds = ds.add_column(name="text_2", column=more_text)
>>> ds
Dataset({
    features: ['text', 'label', 'text_2'],
    num_rows: 1066
})
```

#### add_item[[datasets.Dataset.add_item]]

```python
add_item(item: dict, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6546)

**参数：**

item (`dict`) ：要添加的项目数据。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

将项目添加到数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> new_review = {'label': 0, 'text': 'this movie is the absolute worst thing I have ever seen'}
>>> ds = ds.add_item(new_review)
>>> ds[-1]
{'label': 0, 'text': 'this movie is the absolute worst thing I have ever seen'}
```

#### from_file[[datasets.Dataset.from_file]]

```python
from_file(filename: str, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, indices_filename: typing.Optional[str] = None, in_memory: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L792)

**参数：**

filename (`str`) ：数据集的文件名。

info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。

indexs_filename（`str`，*可选*）：索引的文件名。

in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

实例化由文件名处的箭头表支持的数据集。

#### from_buffer[[datasets.Dataset.from_buffer]]

```python
from_buffer(buffer: Buffer, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, indices_buffer: typing.Optional[pyarrow.lib.Buffer] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L832)

**参数：**

buffer (`pyarrow.Buffer`) ：箭头缓冲区。

info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。indexs_buffer（`pyarrow.Buffer`，*可选*）：索引箭头缓冲区。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

实例化由 Arrow 缓冲区支持的数据集。

#### from_pandas[[datasets.Dataset.from_pandas]]

```python
from_pandas(df: DataFrame, features: typing.Optional[datasets.features.features.Features] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, preserve_index: typing.Optional[bool] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L864)

**参数：**

df (`pandas.DataFrame`) ：包含数据集的数据框。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。

keep_index (`bool`, *可选*) ：是否将索引存储为结果数据集中的附加列。默认情况下，`None` 会将索引存储为列，`RangeIndex` 除外，它仅存储为元数据。使用`preserve_index=True`强制将其存储为列。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

将 `pandas.DataFrame` 转换为 `pyarrow.Table` 以创建 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)。

生成的箭头表中的列类型是从 `pandas.Series` 的数据类型推断出来的
数据框。对于非对象 Series，NumPy dtype 将转换为其等效的 Arrow。在
`object`的情况，我们需要通过查看本系列中的Python对象来猜测数据类型。请注意，`object` dtype 的系列没有携带足够的信息来始终导致有意义的箭头
类型。在我们无法推断类型的情况下，例如因为 DataFrame 的长度为 0 或仅是 Series
包含`None/nan`对象，类型设置为`null`。可以通过构造显式的方法来避免这种行为
功能并将其传递给此函数。

重要提示：使用 from_pandas() 创建的数据集存在于内存中
因此没有关联的缓存目录。
这将来可能会改变，但与此同时，如果您
想要减少内存使用量，您应该将其写回到磁盘上
并使用例如重新加载保存到磁盘/从磁盘加载。

示例：

```py
>>> ds = Dataset.from_pandas(df)
```

#### from_dict[[datasets.Dataset.from_dict]]

```python
from_dict(mapping: dict, features: typing.Optional[datasets.features.features.Features] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, on_mixed_types: typing.Optional[typing.Literal['use_json']] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L982)

**参数：**

映射（`Mapping`）：将字符串映射到数组或Python列表。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。on_mixed_types（`Literal["use_json"]`，*可选*，默认为`None`）：如果“use_json”，则对混合类型字段使用 Json() 类型，即包含没有预定义模式的数据的非结构化字段。在本例中，混合类型的字段设置为 Json()。  例如，这允许加载具有字符串/整数/浮点数混合的列表，或具有任意值类型的字典。  

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

将 `dict` 转换为 `pyarrow.Table` 以创建 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)。

重要提示：使用 from_dict() 创建的数据集存在于内存中
因此没有关联的缓存目录。
这将来可能会改变，但与此同时，如果您
想要减少内存使用量，您应该将其写回到磁盘上
并使用例如重新加载保存到磁盘/从磁盘加载。

示例：

从每列包含一个列表的字典中获取数据集：

```py
>>> ds = Dataset.from_dict({"text": ["hello there !", "general kenobi !"]})
```

通过功能来设置列类型，例如对于图像数据集：

```py
>>> features = Features({"image": Image()})
>>> ds = Dataset.from_dict({"image": ["path/to/image.png"]}, features=features)
```数据集基于 Arrow，这是一种柱状格式，因此他们希望每个示例都具有相同的
类型和子类型以及字典具有相同的键和值类型。
当字段类型不匹配时，加载数据集会出错，并用 None 填充字典中缺失的字段，以便所有字典都具有相同的键和值类型。

为了避免这种情况并允许混合类型而不会出现错误，您可以使用 `on_mixed_types="use_json"` 或使用 [Json](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.Json) 类型指定 `features=`：

```py
>>> ds = Dataset.from_dict({"a": [0, "foo", {"subfield": "bar"}]})
Traceback (most recent call last):
  ...
  File "pyarrow/error.pxi", line 92, in pyarrow.lib.check_status
pyarrow.lib.ArrowInvalid: Could not convert 'foo' with type str: tried to convert to int64

>>> ds = Dataset.from_dict({"a": [0, "foo", {"subfield": "bar"}]}, on_mixed_types="use_json")
>>> ds.features
{'a': Json()}
>>> list(ds["a"])
[0, "foo", {"subfield": "bar"}]

>>> features = Features({"a": Json()})
>>> ds = Dataset.from_dict({"a": [0, "foo", {"subfield": "bar"}]}, features=features)
>>> ds.features
{'a': Json()}
>>> list(ds["a"])
[0, "foo", {"subfield": "bar"}]
```

这对于具有任意键和值的字典列表也很有用，以避免用 None 填充缺失的字段：

```py
>>> ds = Dataset.from_dict({"a": [[{"b": 0}, {"c": 0}]]})
>>> ds.features
{'a': List({'b': Value('int64'), 'c': Value('int64')})}
>>> list(ds["a"])
[[{'b': 0, 'c': None}, {'b': None, 'c': 0}]]  # missing fields are filled with None

>>> features = Features({"a": List(Json())})
>>> ds = Dataset.from_dict({"a": [[{"b": 0}, {"c": 0}]]}, features=features)
>>> ds.features
{'a': List(Json())}
>>> list(ds["a"])
[[{'b': 0}, {'c': 0}]]  # OK

>>> ds = Dataset.from_dict({"a": [[{"b": 0}, {"c": 0}]]}, on_mixed_types="use_json")
>>> ds.features
{'a': List(Json())}
>>> list(ds["a"])
[[{'b': 0}, {'c': 0}]]  # OK
```

工具调用数据的另一个示例：

```py
>>> messages = [
...     {"role": "user", "content": "Turn on the living room lights and play my electronic music playlist."},
...     {"role": "assistant", "tool_calls": [
...         {"type": "function", "function": {
...             "name": "control_light",
...             "arguments": {"room": "living room", "state": "on"}
...         }},
...         {"type": "function", "function": {
...             "name": "play_music",
...             "arguments": {"playlist": "electronic"}  # mixed-type here since keys ["playlist"] and ["room", "state"] are different
...         }}]
...     },
...     {"role": "tool", "name": "control_light", "content": "The lights in the living room are now on."},
...     {"role": "tool", "name": "play_music", "content": "The music is now playing."},
...     {"role": "assistant", "content": "Done!"}
... ]
>>> ds = Dataset.from_dict({"messages": [messages]}, on_mixed_types="use_json")
>>> ds.features
{'messages': List({'role': Value('string'), 'content': Value('string'), 'tool_calls': List(Json()), 'name': Value('string')})}
>>> ds[0]["messages"][1]["tool_calls"][0]["function"]["arguments"]
{"room": "living room", "state": "on"}
```

#### from_list[[datasets.Dataset.from_list]]

```python
from_list(mapping: list, features: typing.Optional[datasets.features.features.Features] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, on_mixed_types: typing.Optional[typing.Literal['use_json']] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1148)

**参数：**

映射 (`List[dict]`) ：字符串到行值的映射列表。

features (`Features`，可选)：数据集特征。

info (`DatasetInfo`，可选)：数据集信息，如描述、引用等。

split (`NamedSplit`，可选)：数据集拆分的名称。on_mixed_types（`Literal["use_json"]`，*可选*，默认为`None`）：如果“use_json”，则对混合类型字段使用 Json() 类型，即包含没有预定义模式的数据的非结构化字段。在本例中，混合类型的字段设置为 Json()。  例如，这允许加载具有字符串/整数/浮点数混合的列表，或具有任意值类型的字典。  

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

将字典列表转换为 `pyarrow.Table` 以创建 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)`。

请注意，第一个条目的键将用于确定数据集列，
无论传递给功能的是什么。

重要提示：使用 from_list() 创建的数据集存在于内存中
因此没有关联的缓存目录。
这将来可能会改变，但与此同时，如果您
想要减少内存使用量，您应该将其写回到磁盘上
并使用例如重新加载保存到磁盘/从磁盘加载。

示例：

从包含示例的列表中获取数据集：

```py
>>> ds = Dataset.from_list([{"text": "hello there !"}, {"text": "general kenobi !"}]})
```

通过功能来设置列类型，例如对于图像数据集：

```py
>>> features = Features({"image": Image()})
>>> ds = Dataset.from_list([{"image": "path/to/image.png"}], features=features)
```数据集基于 Arrow，这是一种柱状格式，因此他们希望每个示例都具有相同的
类型和子类型以及字典具有相同的键和值类型。
当字段类型不匹配时，加载数据集会出错，并用 None 填充字典中缺失的字段，以便所有字典都具有相同的键和值类型。

为了避免这种情况并允许混合类型而不会出现错误，您可以使用 `on_mixed_types="use_json"` 或使用 [Json](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.Json) 类型指定 `features=`：

```py
>>> ds = Dataset.from_list([{"a": 0}, {"a": "foo"}, {"a": {"subfield": "bar"}}])
Traceback (most recent call last):
  ...
  File "pyarrow/error.pxi", line 92, in pyarrow.lib.check_status
pyarrow.lib.ArrowInvalid: Could not convert 'foo' with type str: tried to convert to int64

>>> ds = Dataset.from_list([{"a": 0}, {"a": "foo"}, {"a": {"subfield": "bar"}}], on_mixed_types="use_json")
>>> ds.features
{'a': Json()}
>>> list(ds["a"])
[0, "foo", {"subfield": "bar"}]

>>> features = Features({"a": Json()})
>>> ds = Dataset.from_list([{"a": 0}, {"a": "foo"}, {"a": {"subfield": "bar"}}], features=features)
>>> ds.features
{'a': Json()}
>>> list(ds["a"])
[0, "foo", {"subfield": "bar"}]
```

这对于具有任意键和值的字典列表也很有用，以避免用 None 填充缺失的字段：

```py
>>> ds = Dataset.from_list([{"a": [{"b": 0}, {"c": 0}]}])
>>> ds.features
{'a': List({'b': Value('int64'), 'c': Value('int64')})}
>>> list(ds["a"])
[[{'b': 0, 'c': None}, {'b': None, 'c': 0}]]  # missing fields are filled with None

>>> features = Features({"a": List(Json())})
>>> ds = Dataset.from_list([{"a": [{"b": 0}, {"c": 0}]}], features=features)
>>> ds.features
{'a': List(Json())}
>>> list(ds["a"])
[[{'b': 0}, {'c': 0}]]  # OK

>>> ds = Dataset.from_list([{"a": [{"b": 0}, {"c": 0}]}], on_mixed_types="use_json")
>>> ds.features
{'a': List(Json())}
>>> list(ds["a"])
[[{'b': 0}, {'c': 0}]]  # OK
```

工具调用数据的另一个示例：

```py
>>> messages = [
...     {"role": "user", "content": "Turn on the living room lights and play my electronic music playlist."},
...     {"role": "assistant", "tool_calls": [
...         {"type": "function", "function": {
...             "name": "control_light",
...             "arguments": {"room": "living room", "state": "on"}
...         }},
...         {"type": "function", "function": {
...             "name": "play_music",
...             "arguments": {"playlist": "electronic"}  # mixed-type here since keys ["playlist"] and ["room", "state"] are different
...         }}]
...     },
...     {"role": "tool", "name": "control_light", "content": "The lights in the living room are now on."},
...     {"role": "tool", "name": "play_music", "content": "The music is now playing."},
...     {"role": "assistant", "content": "Done!"}
... ]
>>> ds = Dataset.from_list([{"messages": messages}], on_mixed_types="use_json")
>>> ds.features
{'messages': List({'role': Value('string'), 'content': Value('string'), 'tool_calls': List(Json()), 'name': Value('string')})}
>>> ds[0]["messages"][1]["tool_calls"][0]["function"]["arguments"]
{"room": "living room", "state": "on"}
```

#### from_generator[[datasets.Dataset.from_generator]]

```python
from_generator(generator: typing.Callable, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, gen_kwargs: typing.Optional[dict] = None, num_proc: typing.Optional[int] = None, split: NamedSplit = NamedSplit('train'), fingerprint: typing.Optional[str] = None, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1337)

**参数：**

生成器（--`Callable`）：`yields`示例的生成器函数。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`)：缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。gen_kwargs(`dict`, *可选*) ：要传递给 `generator` 可调用的关键字参数。您可以通过传递`gen_kwargs`中的分片列表并将`num_proc`设置为大于1来定义分片数据集。

num_proc (`int`, *可选*, 默认为`None`) : 本地下载和生成数据集时的进程数。如果数据集由多个文件组成，这会很有帮助。默认情况下禁用多处理。如果 `num_proc` 大于 1，则 `gen_kwargs` 中的所有列表值必须具有相同的长度。这些值将在对生成器的调用之间分割。分片数量将是`gen_kwargs`和`num_proc`中最短列表中的最小值。  

split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit)，默认为`Split.TRAIN`)：要分配给数据集的拆分名称。  

指纹（`str`，*可选*）：将用于生成数据集 ID 的指纹。默认情况下，`fingerprint`是通过对生成器函数和所有参数进行散列生成的，如果它使用人工智能模型等大型对象，则可能会很慢。  

- ****kwargs** （附加关键字参数）：要传递给 :`GeneratorConfig` 的关键字参数。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

从生成器创建数据集。从生成器加载数据，将数据以 Arrow 格式缓存在磁盘上，并从磁盘上的内存映射 Arrow 数据返回数据集。

示例：

```py
>>> def gen():
...     yield {"text": "Good", "label": 0}
...     yield {"text": "Bad", "label": 1}
...
>>> ds = Dataset.from_generator(gen)
```

```py
>>> def gen(shards):
...     for shard in shards:
...         with open(shard) as f:
...             for line in f:
...                 yield {"line": line}
...
>>> shards = [f"data{i}.txt" for i in range(32)]
>>> ds = Dataset.from_generator(gen, gen_kwargs={"shards": shards})
```

#### 数据[[数据集.数据集.数据]]

```python
data()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2110)

支持数据集的 Apache Arrow 表。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.data
MemoryMappedTable
text: string
label: int64
----
text: [["compassionately explores the seemingly irreconcilable situation between conservative christian parents and their estranged gay and lesbian children .","the soundtrack alone is worth the price of admission .","rodriguez does a splendid job of racial profiling hollywood style--casting excellent latin actors of all ages--a trend long overdue .","beneath the film's obvious determination to shock at any cost lies considerable skill and determination , backed by sheer nerve .","bielinsky is a filmmaker of impressive talent .","so beautifully acted and directed , it's clear that washington most certainly has a new career ahead of him if he so chooses .","a visual spectacle full of stunning images and effects .","a gentle and engrossing character study .","it's enough to watch huppert scheming , with her small , intelligent eyes as steady as any noir villain , and to enjoy the perfectly pitched web of tension that chabrol spins .","an engrossing portrait of uncompromising artists trying to create something original against the backdrop of a corporate music industry that only seems to care about the bottom line .",...,"ultimately , jane learns her place as a girl , softens up and loses some of the intensity that made her an interesting character to begin with .","ah-nuld's action hero days might be over .","it's clear why deuces wild , which was shot two years ago , has been gathering dust on mgm's shelf .","feels like nothing quite so much as a middle-aged moviemaker's attempt to surround himself with beautiful , half-naked women .","when the precise nature of matthew's predicament finally comes into sharp focus , the revelation fails to justify the build-up .","this picture is murder by numbers , and as easy to be bored by as your abc's , despite a few whopping shootouts .","hilarious musical comedy though stymied by accents thick as mud .","if you are into splatter movies , then you will probably have a reasonably good time with the salton sea .","a dull , simple-minded and stereotypical tale of drugs , death and mind-numbing indifference on the inner-city streets .","the feature-length stretch . . . strains the show's concept ."]]
label: [[1,1,1,1,1,1,1,1,1,1,...,0,0,0,0,0,0,0,0,0,0]]
```

#### cache_files[[datasets.Dataset.cache_files]]

```python
cache_files()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2130)

包含支持数据集的 Apache Arrow 表的缓存文件。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.cache_files
[{'filename': '/root/.cache/huggingface/datasets/rotten_tomatoes_movie_review/default/1.0.0/40d411e45a6ce3484deed7cc15b82a53dad9a72aafd9f86f8f227134bec5ca46/rotten_tomatoes_movie_review-validation.arrow'}]
```

#### num_columns[[数据集.Dataset.num_columns]]

```python
num_columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2148)

数据集中的列数。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.num_columns
2
```

#### num_rows[[数据集.Dataset.num_rows]]

```python
num_rows()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2163)

数据集中的行数（与[Dataset.__len__()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.__len__)相同）。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.num_rows
1066
```

#### 列名[[数据集.数据集.列名]]

```python
column_names()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2180)

数据集中的列的名称。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.column_names
['text', 'label']
```

#### 形状[[数据集.数据集.形状]]

```python
shape()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2195)

数据集的形状（列数、行数）。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.shape
(1066, 2)
```

#### 唯一[[数据集.数据集.唯一]]

```python
unique(column: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2212)

**参数：**

column (`str`) ：列名称（列出所有带有[column_names](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.column_names)的列名称）。

**返回：** `list`

给定列中唯一元素的列表。

返回列中唯一元素的列表。这是在低级后端中实现的，因此速度非常快。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.unique('label')
[1, 0]
```

#### 展平[[数据集.数据集.展平]]

```python
flatten(new_fingerprint: typing.Optional[str] = None, max_depth = 16)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2318)

**参数：**

new_fingerprint (`str`, *可选*) ：转换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

**返回：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

具有展平列的数据集的副本。

把桌子压平。
具有结构类型的每一列都被展平为每个结构字段一列。
其他列保持不变。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("rajpurkar/squad", split="train")
>>> ds.features
{'id': Value('string'),
 'title': Value('string'),
 'context': Value('string'),
 'question': Value('string'),
 'answers': {'text': List(Value('string')),
 'answer_start': List(Value('int32'))}}
>>> ds = ds.flatten()
>>> ds
Dataset({
    features: ['id', 'title', 'context', 'question', 'answers.text', 'answers.answer_start'],
    num_rows: 87599
})
```

#### 演员[[数据集.数据集.演员]]

```python
cast(features: Features, batch_size: typing.Optional[int] = 1000, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, num_proc: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2365)

**参数：**

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)) ：将数据集投射到的新功能。要素中的字段名称必须与当前列名称匹配。数据的类型还必须可以从一种类型转换为另一种类型。对于重要的转换，例如`str` <-> `ClassLabel` 您应该使用[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 来更新数据集。

batch_size (`int`，默认为 `1000`) ：每批次提供的示例数量。如果 `batch_size <= 0` 或 `batch_size == None`，则将完整数据集作为单个批次提供以进行投射。keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

load_from_cache_file（`bool`，如果启用缓存，则默认为`True`）：如果可以识别存储`function`当前计算的缓存文件，则使用它而不是重新计算。

cache_file_name (`str`，*可选*，默认为`None`)：提供缓存文件的路径名称。它用于存储计算结果，而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)时消耗更少的临时内存。

num_proc (`int`，*可选*，默认为`None`)：多处理的进程数。默认情况下，它不使用多处理。

**退货：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

具有投射特征的数据集的副本。

将数据集转换为一组新的特征。

示例：

```py
>>> from datasets import load_dataset, ClassLabel, Value
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> new_features = ds.features.copy()
>>> new_features['label'] = ClassLabel(names=['bad', 'good'])
>>> new_features['text'] = Value('large_string')
>>> ds = ds.cast(new_features)
>>> ds.features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('large_string')}
```

####cast_column[[数据集.Dataset.cast_column]]

```python
cast_column(column: str, feature: typing.Union[dict, list, tuple, datasets.features.features.Value, datasets.features.features.ClassLabel, datasets.features.translation.Translation, datasets.features.translation.TranslationVariableLanguages, datasets.features.features.LargeList, datasets.features.features.List, datasets.features.features.Array2D, datasets.features.features.Array3D, datasets.features.features.Array4D, datasets.features.features.Array5D, datasets.features.audio.Audio, datasets.features.image.Image, datasets.features.mesh.Mesh, datasets.features.video.Video, datasets.features.pdf.Pdf, datasets.features.nifti.Nifti, datasets.features.bio_sequence.BioSequence, datasets.features.bio_structure.BioStructure], new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2449)

**参数：**

列 (`str`) ：列名称。特征（`FeatureType`）：目标特征。

new_fingerprint (`str`, *可选*) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

将列转换为特征以进行解码。

示例：

```py
>>> from datasets import load_dataset, ClassLabel
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> ds = ds.cast_column('label', ClassLabel(names=['bad', 'good']))
>>> ds.features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('string')}
```

#### 删除列[[数据集.数据集.删除列]]

```python
remove_columns(column_names: typing.Union[str, list[str]], new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2492)

**参数：**

column_names (`Union[str, List[str]]`) ：要删除的列的名称。

new_fingerprint (`str`, *可选*) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

**退货：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

没有要删除的列的数据集对象的副本。

删除数据集中的一列或多列以及与其关联的特征。

您还可以使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 和 `remove_columns` 删除列，但目前的方法
不复制剩余列的数据，因此速度更快。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.remove_columns('label')
Dataset({
    features: ['text'],
    num_rows: 1066
})
>>> ds = ds.remove_columns(column_names=ds.column_names) # Removing all the columns returns an empty dataset with the `num_rows` property set to 0
Dataset({
    features: [],
    num_rows: 0
})
```

#### rename_column[[datasets.Dataset.rename_column]]

```python
rename_column(original_column_name: str, new_column_name: str, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2547)

**参数：**

Original_column_name (`str`) ：要重命名的列的名称。new_column_name (`str`) ：列的新名称。

new_fingerprint (`str`, *可选*) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

**退货：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

具有重命名列的数据集的副本。

重命名数据集中的列，并将与原始列关联的特征移动到新列下
名字。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.rename_column('label', 'label_new')
Dataset({
    features: ['text', 'label_new'],
    num_rows: 1066
})
```

#### rename_columns[[datasets.Dataset.rename_columns]]

```python
rename_columns(column_mapping: dict, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2613)

**参数：**

column_mapping (`Dict[str, str]`) ：要重命名为新名称的列的映射

new_fingerprint (`str`, *可选*) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

**退货：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

具有重命名列的数据集的副本

重命名数据集中的几列，并将与原始列关联的特征移到下面
新的列名称。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.rename_columns({'text': 'text_new', 'label': 'label_new'})
Dataset({
    features: ['text_new', 'label_new'],
    num_rows: 1066
})
```

#### select_columns[[datasets.Dataset.select_columns]]

```python
select_columns(column_names: typing.Union[str, list[str]], new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2680)

**参数：**

column_names (`Union[str, List[str]]`) ：要保留的列的名称。new_fingerprint (`str`, *可选*) ：转换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

**退货：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

数据集对象的副本，仅包含
选定的列。

选择数据集中的一列或多列以及特征
与他们相关。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.select_columns(['text'])
>>> ds
Dataset({
    features: ['text'],
    num_rows: 1066
})
```

#### class_encode_column[[datasets.Dataset.class_encode_column]]

```python
class_encode_column(column: str, include_nulls: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2243)

**参数：**

column (`str`) : 要转换的列的名称（列出所有带有 [column_names](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.column_names) 的列名称）

include_nulls（`bool`，默认为`False`）：是否在类标签中包含空值。如果`True`，空值将被编码为`"None"`类标签。  

将给定列转换为 [ClassLabel](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.ClassLabel) 并更新表。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("google/boolq", split="validation")
>>> ds.features
{'answer': Value('bool'),
 'passage': Value('string'),
 'question': Value('string')}
>>> ds = ds.class_encode_column('answer')
>>> ds.features
{'answer': ClassLabel(num_classes=2, names=['False', 'True']),
 'passage': Value('string'),
 'question': Value('string')}
```

#### __len__[[数据集.Dataset.__len__]]

```python
__len__()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2736)

数据集中的行数。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.__len__
<bound method Dataset.__len__ of Dataset({
    features: ['text', 'label'],
    num_rows: 1066
})>
```

#### __iter__[[数据集.Dataset.__iter__]]

```python
__iter__()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2753)

迭代示例。

如果使用 [Dataset.set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format) 设置格式，则行将返回
选定的格式。

#### iter[[数据集.Dataset.iter]]

```python
iter(batch_size: int, drop_last_batch: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2782)

**参数：**batch_size (`int`) ：每个批次的产量大小。

drop_last_batch (`bool`, 默认*False*) ：是否应删除小于batch_size的最后一个批次

迭代大小为 *batch_size* 的批次。

如果使用 [*~datasets.Dataset.set_format*] 设置格式，则行将返回
选定的格式。

#### formatted_as[[datasets.Dataset.formatted_as]]

```python
formatted_as(type: typing.Optional[str] = None, columns: typing.Optional[list] = None, output_all_columns: bool = False, **format_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2826)

**参数：**

type (`str`, *可选*) : 在 `[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']` 中选择的任一输出类型。 `None` 表示 `__getitem__`` 返回 python 对象（默认）。

columns (`List[str]`，*可选*)：要在输出中格式化的列。 `None` 表示 `__getitem__` 返回所有列（默认）。

output_all_columns（`bool`，默认为`False`）：在输出中保留未格式化的列（作为Python对象）。

- ****format_kwargs** （附加关键字参数）：传递给转换函数的关键字参数，如 `np.array`、`torch.tensor` 或 `tensorflow.ragged.constant`。

用于 `with` 语句中。设置`__getitem__`返回格式（类型和列）。

#### set_format[[datasets.Dataset.set_format]]

```python
set_format(type: typing.Optional[str] = None, columns: typing.Optional[list] = None, output_all_columns: bool = False, **format_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2858)

**参数：**

type (`str`, *可选*) : 在`[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']`中选择的任一输出类型。 `None` 表示 `__getitem__` 返回 python 对象（默认）。columns (`List[str]`，*可选*)：要在输出中格式化的列。 `None` 表示 `__getitem__` 返回所有列（默认）。

output_all_columns（`bool`，默认为`False`）：在输出中也保留未格式化的列（作为Python对象）。

- ****format_kwargs** （附加关键字参数）：传递给转换函数的关键字参数，例如 `np.array`、`torch.tensor` 或 `tensorflow.ragged.constant`。

设置`__getitem__`返回格式（类型和列）。数据格式是即时应用的。
格式 `type`（例如“numpy”）用于在使用 `__getitem__` 时格式化批次。
还可以使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 使用自定义转换进行格式化。

拨打`set_format`后可以拨打[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)。由于`map`可能会添加新列，那么格式化列的列表

得到更新。在这种情况下，如果您在数据集上应用`map`来添加新列，则该列的格式将如下：

```
new formatted columns = (all columns - previously unformatted columns)
```

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding=True), batched=True)
>>> ds.set_format(type='numpy', columns=['text', 'label'])
>>> ds.format
{'type': 'numpy',
'format_kwargs': {},
'columns': ['text', 'label'],
'output_all_columns': False}
```

#### set_transform[[datasets.Dataset.set_transform]]

```python
set_transform(transform: typing.Optional[typing.Callable], columns: typing.Optional[list] = None, output_all_columns: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2966)

**参数：**变换（`Callable`，*可选*）：用户定义的格式转换，替换[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)定义的格式。格式化函数是一个可调用函数，它接受一个批次（作为`dict`）作为输入并返回一个批次。该函数在返回 `__getitem__` 中的对象之前应用。

columns (`List[str]`，*可选*)：要在输出中格式化的列。如果指定，则转换的输入批次仅包含这些列。

output_all_columns（`bool`，默认为`False`）：在输出中也保留未格式化的列（作为Python对象）。如果设置为 True，则其他未格式化的列将与转换的输出一起保留。

使用此转换设置 `__getitem__` 返回格式。当调用 `__getitem__` 时，转换会即时应用于批次。
与[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)一样，可以使用[reset_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.reset_format)重置。

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
>>> def encode(batch):
...     return tokenizer(batch['text'], padding=True, truncation=True, return_tensors='pt')
>>> ds.set_transform(encode)
>>> ds[0]
{'attention_mask': tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
 1, 1]),
 'input_ids': tensor([  101, 29353,  2135, 15102,  1996,  9428, 20868,  2890,  8663,  6895,
         20470,  2571,  3663,  2090,  4603,  3017,  3008,  1998,  2037, 24211,
         5637,  1998, 11690,  2336,  1012,   102]),
 'token_type_ids': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         0, 0])}
```

####重置格式[[数据集.数据集.重置格式]]

```python
reset_format()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L2937)

重置 `__getitem__` 返回格式为 python 对象和所有列。

与`self.set_format()`相同

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding=True), batched=True)
>>> ds.set_format(type='numpy', columns=['input_ids', 'token_type_ids', 'attention_mask', 'label'])
>>> ds.format
{'columns': ['input_ids', 'token_type_ids', 'attention_mask', 'label'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': 'numpy'}
>>> ds.reset_format()
>>> ds.format
{'columns': ['text', 'label', 'input_ids', 'token_type_ids', 'attention_mask'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': None}
```

#### with_format[[datasets.Dataset.with_format]]

```python
with_format(type: typing.Optional[str] = None, columns: typing.Optional[list] = None, output_all_columns: bool = False, **format_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L3009)

**参数：**

type (`str`, *可选*) : 在 `[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']` 中选择的任一输出类型。 `None` 表示 `__getitem__` 返回 python 对象（默认）。columns (`List[str]`, *可选*) ：要在输出中格式化的列。 `None` 表示 `__getitem__` 返回所有列（默认）。

output_all_columns（`bool`，默认为`False`）：在输出中也保留未格式化的列（作为Python对象）。

- ****format_kwargs** （附加关键字参数）：传递给转换函数的关键字参数，如 `np.array`、`torch.tensor` 或 `tensorflow.ragged.constant`。

设置`__getitem__`返回格式（类型和列）。数据格式是即时应用的。
格式 `type`（例如“numpy”）用于在使用 `__getitem__` 时格式化批次。

还可以使用 [with_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_transform) 使用自定义转换进行格式化。

与[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)相反，`with_format`返回一个新的[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)对象。

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding=True), batched=True)
>>> ds.format
{'columns': ['text', 'label', 'input_ids', 'token_type_ids', 'attention_mask'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': None}
>>> ds = ds.with_format("torch")
>>> ds.format
{'columns': ['text', 'label', 'input_ids', 'token_type_ids', 'attention_mask'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': 'torch'}
>>> ds[0]
{'text': 'compassionately explores the seemingly irreconcilable situation between conservative christian parents and their estranged gay and lesbian children .',
 'label': tensor(1),
 'input_ids': tensor([  101, 18027, 16310, 16001,  1103,  9321,   178, 11604,  7235,  6617,
        1742,  2165,  2820,  1206,  6588, 22572, 12937,  1811,  2153,  1105,
        1147, 12890, 19587,  6463,  1105, 15026,  1482,   119,   102,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0]),
 'token_type_ids': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
 'attention_mask': tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])}
```

#### with_transform[[datasets.Dataset.with_transform]]

```python
with_transform(transform: typing.Optional[typing.Callable], columns: typing.Optional[list] = None, output_all_columns: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L3080)

**参数：**

Transform (`Callable`, `optional`) ：用户定义的格式转换，替换[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)定义的格式。格式化函数是一个可调用函数，它接受一个批次（作为`dict`）作为输入并返回一个批次。该函数在返回 `__getitem__` 中的对象之前应用。columns (`List[str]`, `optional`) ：要在输出中格式化的列。如果指定，则转换的输入批次仅包含这些列。

output_all_columns（`bool`，默认为`False`）：在输出中保留未格式化的列（作为Python对象）。如果设置为 `True`，则其他未格式化的列将与转换的输出一起保留。

使用此转换设置 `__getitem__` 返回格式。当调用 `__getitem__` 时，转换会即时应用于批次。

与[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)一样，可以使用[reset_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.reset_format)重置。

与 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 相反，`with_transform` 返回一个新的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象。

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> def encode(example):
...     return tokenizer(example["text"], padding=True, truncation=True, return_tensors='pt')
>>> ds = ds.with_transform(encode)
>>> ds[0]
{'attention_mask': tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
 1, 1, 1, 1, 1]),
 'input_ids': tensor([  101, 18027, 16310, 16001,  1103,  9321,   178, 11604,  7235,  6617,
         1742,  2165,  2820,  1206,  6588, 22572, 12937,  1811,  2153,  1105,
         1147, 12890, 19587,  6463,  1105, 15026,  1482,   119,   102]),
 'token_type_ids': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         0, 0, 0, 0, 0])}
```

#### __getitem__[[数据集.Dataset.__getitem__]]

```python
__getitem__(key)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L3156)

可用于索引列（通过字符串名称）或行（通过整数索引或可迭代的索引或布尔值）。

#### cleanup_cache_files[[datasets.Dataset.cleanup_cache_files]]

```python
cleanup_cache_files()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L3169)

**退货：** `int`

已删除的文件数。

清理数据集缓存目录下的所有缓存文件，除了当前使用的缓存文件（如果有）
一。

运行此命令时请小心，当前没有其他进程正在使用其他缓存文件。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds.cleanup_cache_files()
10
```

#### 地图[[数据集.数据集.地图]]

```python
map(function: typing.Optional[typing.Callable] = None, with_indices: bool = False, with_rank: bool = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, drop_last_batch: bool = False, remove_columns: typing.Union[str, list[str], NoneType] = None, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, features: typing.Optional[datasets.features.features.Features] = None, disable_nullable: bool = False, fn_kwargs: typing.Optional[dict] = None, num_proc: typing.Optional[int] = None, suffix_template: str = '_{rank:05d}_of_{num_proc:05d}', new_fingerprint: typing.Optional[str] = None, desc: typing.Optional[str] = None, try_original_type: typing.Optional[bool] = True, on_mixed_types: typing.Optional[typing.Literal['use_json']] = 'use_json')
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L3216)

**参数：**function (`Callable`) ：具有以下签名之一的函数： - `function(example: Dict[str, Any]) -> Dict[str, Any]` if `batched=False` 和 `with_indices=False` 和 `with_rank=False` - `function(example: Dict[str, Any], *extra_args) -> Dict[str, Any]` if `batched=False` 和 `with_indices=True` 和/或`with_rank=True`（每个额外参数） - `function(batch: Dict[str, List]) -> Dict[str, List]`，如果 `batched=True` 和 `with_indices=False` 和 `with_rank=False` - `function(batch: Dict[str, List], *extra_args) -> Dict[str, List]`，如果 `batched=True` 和 `with_indices=True` 和/或 `with_rank=True` （每个额外的参数）对于高级用法，该函数还可以返回 `pyarrow.Table`。如果函数是异步的，那么`map`将并行运行你的函数。此外，如果您的函数没有返回任何内容（`None`），那么`map`将运行您的函数并返回不变的数据集。如果没有提供函数，则默认为恒等函数：`lambda x: x`。

with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx[, rank]): ...`。

with_rank (`bool`，默认为`False`) ：为`function`提供进程等级。请注意，在这种情况下`function`的签名应该是`def function(example[, idx], rank): ...`。

input_columns（`Optional[Union[str, List[str]]]`，默认为`None`）：要作为位置参数传递到`function`的列。如果 `None`，则将映射到所有格式化列的 `dict` 作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。batch_size（`int`，*可选*，默认为`1000`）：如果`batched=True`，则每批提供给`function`的示例数。如果`batch_size <= 0`或`batch_size == None`，请将完整数据集作为单个批次提供给`function`。

drop_last_batch (`bool`，默认为`False`)：是否应删除小于batch_size的最后一个批次，而不是由函数处理。

remove_columns（`Optional[Union[str, List[str]]]`，默认为`None`）：在进行映射时删除选定的列。在使用 `function` 的输出更新示例之前，将删除列，即，如果 `function` 添加名称为 `remove_columns` 的列，这些列将被保留。

keep_in_memory（`bool`，默认为`False`）：将数据集保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储`function`当前计算的缓存文件，则使用它而不是重新计算。

cache_file_name (`str`，*可选*，默认为`None`)：提供缓存文件的路径名称。它用于存储计算结果，而不是自动生成的缓存文件名。writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

features (`Optional[datasets.Features]`，默认为`None`) ：使用特定的Features来存储缓存文件，而不是自动生成的。

disable_nullable（`bool`，默认为`False`）：不允许表中存在空值。

fn_kwargs（`Dict`，*可选*，默认为`None`）：要传递给`function`的关键字参数。num_proc (`int`，*可选*，默认为`None`)：用于多处理的进程数。 - 如果`None`或`0`，则不使用多处理并且操作在主进程中运行。 - 如果大于`1`，则使用一个或多个工作进程并行处理数据。注意：传递给 `map()` 的函数必须是可挑选的，多重处理才能正常工作（即，更喜欢在模块顶层定义的函数，而不是在另一个函数或类中定义的函数）。 suffix_template (`str`)：如果指定了`cache_file_name`，则此后缀将添加在每个基本名称的末尾。默认为`"_{rank:05d}_of_{num_proc:05d}"`。例如，如果 `cache_file_name` 是“processed.arrow”，则对于 `rank=1` 和 `num_proc=4`，默认后缀的结果文件将为 `"processed_00001_of_00004.arrow"`。

new_fingerprint (`str`, *可选*, 默认为`None`) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

desc (`str`，*可选*，默认为 `None`) ：在映射示例时与进度条一起显示的有意义的描述。try_original_type (`Optional[bool]`, 默认为`True`) ：尝试保留原始列的类型（例如 int32 -> int32）。如果您想始终推断新类型，请设置为 False。

on_mixed_types（`Literal["use_json"]`，*可选*，默认为`None`）：如果“use_json”，则对混合类型字段使用 Json() 类型，即包含没有预定义模式的数据的非结构化字段。在本例中，混合类型的字段设置为 Json()。  例如，这允许加载具有字符串/整数/浮点数混合的列表，或具有任意值类型的字典。  

将函数应用于表中的所有示例（单独或批量）并更新表。
如果您的函数返回已存在的列，则会覆盖它。

您可以使用 `batched` 参数指定函数是否应进行批处理：- 如果批处理为`False`，则该函数接受 1 个示例并应返回 1 个示例。
  一个例子是字典，例如`{"text": "Hello there !"}`。
- 如果 batched 为 `True` 并且 `batch_size` 为 1，则该函数将一批 1 个示例作为输入，并且可以返回一批包含 1 个或更多示例的批次。
  批次是一本字典，例如一批 1 个示例是`{"text": ["Hello there !"]}`。
- 如果批处理为`True`且`batch_size`为`n > 1`，则该函数将一批`n`示例作为输入，并可以返回包含`n`示例或任意数量示例的批次。
  请注意，最后一批的示例可能少于`n`。
  批次是一本字典，例如一批`n`示例是`{"text": ["Hello there !"] * n}`。

如果函数是异步的，那么`map`将并行运行您的函数，最多可同时调用一千个。
如果您想设置可以同时运行的最大操作数，建议在您的函数中使用`asyncio.Semaphore`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> def add_prefix(example):
...     example["text"] = "Review: " + example["text"]
...     return example
>>> ds = ds.map(add_prefix)
>>> ds[0:3]["text"]
['Review: compassionately explores the seemingly irreconcilable situation between conservative christian parents and their estranged gay and lesbian children .',
 'Review: the soundtrack alone is worth the price of admission .',
 'Review: rodriguez does a splendid job of racial profiling hollywood style--casting excellent latin actors of all ages--a trend long overdue .']

# process a batch of examples
>>> ds = ds.map(lambda example: tokenizer(example["text"]), batched=True)
# set number of processors
>>> ds = ds.map(add_prefix, num_proc=4)
```

#### 过滤器[[数据集.数据集.过滤器]]

```python
filter(function: typing.Optional[typing.Callable] = None, with_indices: bool = False, with_rank: bool = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, fn_kwargs: typing.Optional[dict] = None, num_proc: typing.Optional[int] = None, suffix_template: str = '_{rank:05d}_of_{num_proc:05d}', new_fingerprint: typing.Optional[str] = None, desc: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4149)

**参数：**函数 (`Callable`) ：可使用以下签名之一进行调用： - `function(example: Dict[str, Any]) -> bool` if `batched=False` 和 `with_indices=False` 和 `with_rank=False` - `function(example: Dict[str, Any], *extra_args) -> bool` if `batched=False` 和 `with_indices=True` 和/或`with_rank=True`（每个额外参数） - `function(batch: Dict[str, List]) -> List[bool]`，如果 `batched=True` 和 `with_indices=False` 和 `with_rank=False` - `function(batch: Dict[str, List], *extra_args) -> List[bool]`，如果 `batched=True` 和 `with_indices=True` 和/或 `with_rank=True` （每个额外的参数）如果函数是异步的，那么`filter`将并行运行你的函数。如果未提供函数，则默认为始终`True`函数：`lambda x: True`。

with_indices (`bool`，默认为 `False`) ：为 `function` 提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx[, rank]): ...`。

with_rank (`bool`, 默认为`False`) : 为`function`提供进程等级。请注意，在这种情况下`function`的签名应该是`def function(example[, idx], rank): ...`。

input_columns（`str`或`List[str]`，*可选*）：要作为位置参数传递到`function`的列。如果 `None`，则将映射到所有格式化列的 `dict` 作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。batch_size（`int`，*可选*，默认为`1000`）：如果`batched = True`，则每批提供给`function`的示例数。如果`batched = False`，则每批一个示例将传递给`function`。如果`batch_size <= 0`或`batch_size == None`，请将完整数据集作为单个批次提供给`function`。

keep_in_memory（`bool`，默认为`False`）：将数据集保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储`function`中当前计算的缓存文件，则使用它而不是重新计算。

cache_file_name (`str`, *可选*) ：提供缓存文件的路径名称。它用于存储计算结果，而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

fn_kwargs (`dict`, *可选*) ：要传递给`function`的关键字参数。num_proc (`int`，*可选*，默认为`None`)：用于多处理的进程数。 - 如果`None`或`0`，则不使用多处理并且操作在主进程中运行。 - 如果大于`1`，则使用一个或多个工作进程并行处理数据。注意：传递给 `map()` 的函数必须是可挑选的，多重处理才能正常工作（即，更喜欢在模块顶层定义的函数，而不是在另一个函数或类中定义的函数）。

suffix_template (`str`) ：如果指定了`cache_file_name`，则此后缀将添加在每个基本名称的末尾。例如，如果 `cache_file_name` 为 `"processed.arrow"`，则对于 `rank = 1` 和 `num_proc = 4`，默认后缀的结果文件将为 `"processed_00001_of_00004.arrow"`（默认为 `_{rank:05d}_of_{num_proc:05d}`）。

new_fingerprint (`str`, *可选*) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

desc (`str`，*可选*，默认为`None`) ：在过滤示例时与进度条一起显示的有意义的描述。批量对表中所有元素应用过滤功能
并更新表，使数据集仅包含根据过滤函数的示例。

如果函数是异步的，那么`filter`将并行运行您的函数，最多可同时调用一千个（可配置）。
如果您想设置可以同时运行的最大操作数，建议在您的函数中使用`asyncio.Semaphore`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.filter(lambda x: x["label"] == 1)
>>> ds
Dataset({
    features: ['text', 'label'],
    num_rows: 533
})
```

#### 选择[[数据集.数据集.选择]]

```python
select(indices: Iterable, keep_in_memory: bool = False, indices_cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4376)

**参数：**

索引（`range`，`list`，`iterable`，`ndarray`或`Series`）：用于索引的整数索引的范围，列表或一维数组。如果索引对应于连续范围，则箭头表将被简单地切片。然而，传递不连续的索引列表会创建索引映射，效率低得多，但仍然比重新创建由请求的行组成的 Arrow 表更快。

keep_in_memory（`bool`，默认为`False`）：将索引映射保留在内存中，而不是将其写入缓存文件。indexs_cache_file_name（`str`，*可选*，默认为`None`）：提供缓存文件的路径名称。它用于存储索引映射而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

new_fingerprint (`str`, *可选*, 默认为`None`) : 变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

创建一个新数据集，其中在索引列表/数组之后选择行。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.select(range(4))
>>> ds
Dataset({
    features: ['text', 'label'],
    num_rows: 4
})
```

#### 排序[[数据集.数据集.排序]]

```python
sort(column_names: typing.Union[str, collections.abc.Sequence[str]], reverse: typing.Union[bool, collections.abc.Sequence[bool]] = False, null_placement: str = 'at_end', keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, indices_cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4717)

**参数：**

column_names (`Union[str, Sequence[str]]`) ：排序依据的列名称。反向（`Union[bool, Sequence[bool]]`，默认为`False`）：如果`True`，则按降序而不是升序排序。如果提供单个布尔值，则该值将应用于所有列名称的排序。否则，必须提供与 column_names 具有相同长度和顺序的布尔列表。

null_placement（`str`，默认为`at_end`）：如果`at_start`或`first`，则将`None`值放在开头；如果`at_end`或`last`，则将`None`值放在末尾  

keep_in_memory (`bool`，默认为`False`)：将排序后的索引保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储排序索引的缓存文件，则使用它而不是重新计算。

indexs_cache_file_name（`str`，*可选*，默认为`None`）：提供缓存文件的路径名称。它用于存储排序后的索引，而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。较高的值提供较小的缓存文件，较低的值消耗较少的临时内存。new_fingerprint (`str`, *可选*, 默认为`None`) : 变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹

创建根据单列或多列排序的新数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset('cornell-movie-review-data/rotten_tomatoes', split='validation')
>>> ds['label'][:10]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
>>> sorted_ds = ds.sort('label')
>>> sorted_ds['label'][:10]
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
>>> another_sorted_ds = ds.sort(['label', 'text'], reverse=[True, False])
>>> another_sorted_ds['label'][:10]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

#### 随机播放[[数据集.数据集.随机播放]]

```python
shuffle(seed: typing.Optional[int] = None, generator: typing.Optional[numpy.random._generator.Generator] = None, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, indices_cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4845)

**参数：**

种子（`int`，*可选*）：如果`generator=None`，则用于初始化默认 BitGenerator 的种子。如果`None`，那么将从操作系统中提取新鲜的、不可预测的熵。如果传递了`int`或`array_like[ints]`，那么它将被传递到SeedSequence以派生初始BitGenerator状态。

生成器（`numpy.random.Generator`，*可选*）：Numpy 随机生成器，用于计算数据集行的排列。如果`generator=None`（默认），则使用`np.random.default_rng`（NumPy 的默认 BitGenerator (PCG64)）。

keep_in_memory (`bool`，默认`False`) ：将打乱后的索引保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储混洗索引的缓存文件，则使用它而不是重新计算。indexs_cache_file_name (`str`, *可选*) ：提供缓存文件的路径名称。它用于存储打乱后的索引，而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

new_fingerprint (`str`, *可选*, 默认为`None`) : 变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹。

创建一个新的数据集，其中的行已打乱。

目前洗牌使用 numpy 随机生成器。
您可以提供要使用的 NumPy BitGenerator，或提供种子来启动 NumPy 的默认随机生成器 (PCG64)。混洗获取索引列表 `[0:len(my_dataset)]` 并将其混洗以创建索引映射。
然而，一旦您的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 有了索引映射，速度就会变慢 10 倍。
这是因为需要一个额外的步骤来使用索引映射来读取要读取的行索引，最重要的是，您不再读取连续的数据块。
要恢复速度，您需要使用 [Dataset.flatten_indices()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.flatten_indices) 再次重写磁盘上的整个数据集，这会删除索引映射。

不过，这可能需要很长时间，具体取决于数据集的大小：

```python
my_dataset[0]  # fast
my_dataset = my_dataset.shuffle(seed=42)
my_dataset[0]  # up to 10x slower
my_dataset = my_dataset.flatten_indices()  # rewrite the shuffled dataset on disk as contiguous chunks of data
my_dataset[0]  # fast again
```

在这种情况下，我们建议切换到[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)并利用其快速近似洗牌方法[IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle)。

它仅打乱分片顺序并向数据集添加打乱缓冲区，从而使数据集的速度保持最佳：

```python
my_iterable_dataset = my_dataset.to_iterable_dataset(num_shards=128)
for example in enumerate(my_iterable_dataset):  # fast
    pass

shuffled_iterable_dataset = my_iterable_dataset.shuffle(seed=42, buffer_size=100)

for example in enumerate(shuffled_iterable_dataset):  # as fast as before
    pass
```

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds['label'][:10]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

# set a seed
>>> shuffled_ds = ds.shuffle(seed=42)
>>> shuffled_ds['label'][:10]
[1, 0, 1, 1, 0, 0, 0, 0, 0, 0]
```

#### 跳过[[数据集.数据集.跳过]]

```python
skip(n: int)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4629)

**参数：**

n (`int`) ：要跳过的元素数。

创建一个新的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 并跳过前一个 `n` 元素。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> list(ds.take(3))
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'}]
>>> ds = ds.skip(1)
>>> list(ds.take(3))
[{'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'},
 {'label': 1,
 'text': 'if you sometimes like to go to the movies to have fun , wasabi is a good place to start .'}]
```

#### take[[datasets.Dataset.take]]

```python
take(n: int)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4691)

**参数：**

n (`int`) ：要获取的元素数量。

仅使用前 `n` 元素创建一个新的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)。

例子：```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> small_ds = ds.take(2)
>>> list(small_ds)
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'}]
```

#### train_test_split[[datasets.Dataset.train_test_split]]

```python
train_test_split(test_size: typing.Union[float, int, NoneType] = None, train_size: typing.Union[float, int, NoneType] = None, shuffle: bool = True, stratify_by_column: typing.Optional[str] = None, seed: typing.Optional[int] = None, generator: typing.Optional[numpy.random._generator.Generator] = None, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, train_indices_cache_file_name: typing.Optional[str] = None, test_indices_cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, train_new_fingerprint: typing.Optional[str] = None, test_new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4982)

**参数：**

test_size (`Union[float, int, None]`, *可选*) ：测试分割的大小如果`float`，应介于`0.0`和`1.0`之间，并表示要包含在测试分割中的数据集的比例。如果`int`，代表测试样本的绝对数量。如果`None`，则该值设置为列车大小的补数。如果 `train_size` 也是 `None`，则会设置为 `0.25`。

train_size (`Union[float, int, None]`, *可选*) ：火车分割的大小如果`float`，应在`0.0`和`1.0`之间，并表示要包含在火车分割中的数据集的比例。如果`int`，表示训练样本的绝对数量。如果`None`，该值将自动设置为测试尺寸的补数。

shuffle (`bool`，*可选*，默认为`True`)：是否在分割之前对数据进行打乱。

stratify_by_column (`str`，*可选*，默认为`None`)：用于对数据进行分层分割的标签的列名称。种子（`int`，*可选*）：如果`generator=None`，则用于初始化默认 BitGenerator 的种子。如果`None`，那么将从操作系统中提取新鲜的、不可预测的熵。如果传递了`int`或`array_like[ints]`，那么它将被传递到SeedSequence以派生初始BitGenerator状态。

生成器（`numpy.random.Generator`，*可选*）：Numpy 随机生成器，用于计算数据集行的排列。如果`generator=None`（默认），则使用`np.random.default_rng`（NumPy 的默认 BitGenerator (PCG64)）。

keep_in_memory (`bool`，默认为`False`)：将分割索引保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储分割索引的缓存文件，则使用它而不是重新计算。

train_cache_file_name (`str`, *可选*) ：提供缓存文件的路径名称。它用于存储列车分割索引，而不是自动生成的缓存文件名。

test_cache_file_name (`str`, *可选*) ：提供缓存文件的路径名称。它用于存储测试分割索引，而不是自动生成的缓存文件名。writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

train_new_fingerprint (`str`, *可选*, 默认为`None`) : 变换后训练集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹

test_new_fingerprint (`str`, *可选*, 默认为`None`) : 测试集变换后的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹

返回一个字典（[datasets.DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)），其中包含两个随机训练和测试子集（`train`和`test``Dataset`分割）。
根据 `test_size`、`train_size` 和 `shuffle` 从数据集创建分割。

该方法与 scikit-learn `train_test_split` 类似。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds = ds.train_test_split(test_size=0.2, shuffle=True)
DatasetDict({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 852
    })
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 214
    })
})

# set a seed
>>> ds = ds.train_test_split(test_size=0.2, seed=42)

# stratified split
>>> ds = load_dataset("stanfordnlp/imdb",split="train")
Dataset({
    features: ['text', 'label'],
    num_rows: 25000
})
>>> ds = ds.train_test_split(test_size=0.2, stratify_by_column="label")
DatasetDict({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 20000
    })
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 5000
    })
})
```

#### 分片[[数据集.数据集.分片]]

```python
shard(num_shards: int, index: int, contiguous: bool = True, keep_in_memory: bool = False, indices_cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5265)

**参数：**

num_shards (`int`) ：将数据集分割成多少个分片。index (`int`) ：选择并返回哪个分片。

contigious ：（`bool`，默认为`True`）：是否为分片选择连续的索引块。

keep_in_memory（`bool`，默认为`False`）：将数据集保留在内存中，而不是将其写入缓存文件。

indexs_cache_file_name (`str`, *可选*) ：提供缓存文件的路径名称。它用于存储每个分片的索引，而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：这只涉及索引映射。缓存文件写入器每次写入操作的索引数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

返回数据集中的第 `index`-n 个分片，并将其拆分为 `num_shards` 块。这是确定性的分片。 `dataset.shard(n, i)` 将数据集分割成连续的块，
因此在处理后可以轻松地将其连接在一起。如果`len(dataset) % n == l`，那么
第一个`l`数据集的长度为`(len(dataset) // n) + 1`，其余数据集的长度为`(len(dataset) // n)`。
`datasets.concatenate_datasets([dset.shard(n, i) for i in range(n)])` 返回与原始顺序相同的数据集。

注意：n 应小于或等于数据集中的元素数量`len(dataset)`。

另一方面，`dataset.shard(n, i, contiguous=False)`包含索引模`n = i`的数据集的所有元素。

请务必在使用任何随机化运算符（例如`shuffle`）之前进行分片。
最好在数据集管道的早期使用分片运算符。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation")
>>> ds
Dataset({
    features: ['text', 'label'],
    num_rows: 1066
})
>>> ds = ds.shard(num_shards=2, index=0)
>>> ds
Dataset({
    features: ['text', 'label'],
    num_rows: 533
})
```

#### 重复[[数据集.数据集.重复]]

```python
repeat(num_times: int)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4659)

**参数：**

num_times (`int`) ：重复数据集的次数。

创建一个新的[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)，重复基础数据集`num_times`次。

与 itertools.repeat 一样，重复一次只会返回完整的数据集。

示例：
```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> ds = ds.take(2).repeat(2)
>>> list(ds)
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'},
 {'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'}]
```

#### to_tf_dataset[[datasets.Dataset.to_tf_dataset]]

```python
to_tf_dataset(batch_size: typing.Optional[int] = None, columns: typing.Union[str, list[str], NoneType] = None, shuffle: bool = False, collate_fn: typing.Optional[typing.Callable] = None, drop_remainder: bool = False, collate_fn_args: typing.Optional[dict[str, typing.Any]] = None, label_cols: typing.Union[str, list[str], NoneType] = None, prefetch: bool = True, num_workers: int = 0, num_test_batches: int = 20)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L336)

**参数：**batch_size (`int`, *可选*) ：从数据集中加载的批次大小。默认为`None`，这意味着数据集不会被批处理，但返回的数据集可以稍后使用`tf_dataset.batch(batch_size)`进行批处理。

columns（`List[str]`或`str`，*可选*）：要加载到`tf.data.Dataset`中的数据集列。可以使用由 `collate_fn` 创建且原始数据集中不存在的列名称。

shuffle(`bool`，默认为`False`)：加载时打乱数据集顺序。建议使用 `True` 进行培训，使用 `False` 进行验证/评估。

drop_remainder(`bool`, 默认为`False`) ：加载时删除最后一个不完整的批次。确保数据集生成的所有批次在批次维度上具有相同的长度。

collat​​e_fn(`Callable`, *可选*) ：将样本列表整理成批次的函数或可调用对象（例如`DataCollator`）。

collat​​e_fn_args (`Dict`, *可选*) ：要传递给`collate_fn`的可选关键字参数`dict`。label_cols（`List[str]`或`str`，默认为`None`）：要加载为标签的数据集列。请注意，许多模型在内部计算损失，而不是让 Keras 来计算，在这种情况下，在此处传递标签是可选的，只要它们位于输入`columns` 中即可。

prefetch (`bool`，默认为`True`) ：是否在单独的线程中运行数据加载器并维护一个小的批次缓冲区用于训练。通过允许在模型训练时在后台加载数据来提高性能。

num_workers（`int`，默认为`0`）：用于加载数据集的工作人员数量。

num_test_batches（`int`，默认为`20`）：用于推断数据集输出签名的批次数。该数字越高，签名越准确，但创建数据集所需的时间越长。

**退货：**

`tf.data.Dataset`

从底层数据集创建一个`tf.data.Dataset`。这个`tf.data.Dataset`将从中加载和整理批次
数据集，适合传递给 `model.fit()` 或 `model.predict()` 等方法。数据集将产生
`dicts` 对于输入和标签，除非 `dict` 仅包含单个键，在这种情况下是原始
相反，生成了`tf.Tensor`。示例：

```py
>>> ds_train = ds["train"].to_tf_dataset(
...    columns=['input_ids', 'token_type_ids', 'attention_mask', 'label'],
...    shuffle=True,
...    batch_size=16,
...    collate_fn=data_collator,
... )
```

#### Push_to_hub[[数据集.Dataset.push_to_hub]]

```python
push_to_hub(repo_id: str, config_name: str = 'default', set_default: typing.Optional[bool] = None, split: typing.Optional[str] = None, data_dir: typing.Optional[str] = None, commit_message: typing.Optional[str] = None, commit_description: typing.Optional[str] = None, private: typing.Optional[bool] = None, token: typing.Optional[str] = None, revision: typing.Optional[str] = None, create_pr: typing.Optional[bool] = False, max_shard_size: typing.Union[str, int, NoneType] = None, num_shards: typing.Optional[int] = None, embed_external_files: bool = True, num_proc: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6092)

**参数：**

repo_id (`str`) ：要推送到的存储库的 ID，格式如下：`<user>/<dataset_name>` 或 `<org>/<dataset_name>`。还接受 `<dataset_name>`，它将默认为登录用户的命名空间。  它也可以是桶内的位置，例如`buckets/<user_or_org>/<bucket_name>/...`

config_name（`str`，默认为“default”）：数据集的配置名称（或子集）。默认为“默认”。

set_default (`bool`, *可选*) : 是否将此配置设置为默认配置。否则，默认配置是名为“default”的配置。

split (`str`, *可选*) ：将赋予该数据集的拆分名称。默认为`self.split`。

data_dir (`str`, *可选*) ：将包含上传的数据文件的目录名称。如果与“默认”不同，则默认为`config_name`，否则为“数据”。  

commit_message (`str`, *可选*) ：推送时提交的消息。默认为`"Upload dataset"`。

commit_description (`str`, *可选*) ：将创建的提交的描述。此外，PR 的描述（如果创建了 PR）（`create_pr` 为 True）。private (`bool`, *可选*) ：是否将存储库设为私有。如果`None`（默认），则存储库将是公开的，除非组织默认为私有。如果存储库已存在，则忽略该值。

令牌（`str`，*可选*）：Hugging Face Hub 的可选身份验证令牌。如果没有传递token，则默认使用`hf auth login`登录时本地保存的token。如果没有传递令牌且用户未登录，将引发错误。

revision (`str`, *可选*) : 将上传的文件推送到的分支。默认为 `"main"` 分支。  

create_pr (`bool`, *可选*, 默认为`False`) : 是否使用上传的文件创建PR或直接提交。  

max_shard_size（`int`或`str`，*可选*，默认为`"500MB"`）：要上传到集线器的数据集分片的最大大小。如果表示为字符串，则需要是数字后跟单位（如`"5MB"`）。

num_shards (`int`, *可选*) ：要写入的分片数量。默认情况下，分片数量取决于`max_shard_size`。embed_external_files (`bool`，默认为`True`)：是否在分片中嵌入文件字节。特别是，这将在推送类型字段之前执行以下操作： - [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 和 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)：删除本地路径信息并将文件内容嵌入到 Parquet 文件中。

num_proc (`int`，*可选*，默认为`None`)：准备和上传数据集时的进程数。如果数据集由许多要嵌入的样本或媒体文件组成，这会很有帮助。我使用“spawn”上下文来使用 hf_xet，这是一个用于快速上传到 HF 的 Rust 客户端。默认情况下禁用多处理。  

**退货：**

Huggingface_hub.CommitInfo

将数据集作为 Parquet 数据集推送到中心。
数据集使用 HTTP 请求推送，不需要安装 git 或 git-lfs。

默认情况下，生成的 Parquet 文件是独立的。如果您的数据集包含 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)、[Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 或 [Video](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Video)
数据，Parquet 文件将存储图像或音频文件的字节。
您可以通过将 `embed_external_files` 设置为 `False` 来禁用此功能。

示例：

```python
>>> dataset.push_to_hub("<organization>/<dataset_id>")
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", private=True)
>>> dataset.push_to_hub("<organization>/<dataset_id>", max_shard_size="1GB")
>>> dataset.push_to_hub("<organization>/<dataset_id>", num_shards=1024)
```

如果您的数据集有多个分割（例如训练/验证/测试）：

```python
>>> train_dataset.push_to_hub("<organization>/<dataset_id>", split="train")
>>> val_dataset.push_to_hub("<organization>/<dataset_id>", split="validation")
>>> # later
>>> dataset = load_dataset("<organization>/<dataset_id>")
>>> train_dataset = dataset["train"]
>>> val_dataset = dataset["validation"]
```如果您想向数据集添加新配置（或子集）（例如，如果数据集具有多个任务/版本/语言）：

```python
>>> english_dataset.push_to_hub("<organization>/<dataset_id>", "en")
>>> french_dataset.push_to_hub("<organization>/<dataset_id>", "fr")
>>> # later
>>> english_dataset = load_dataset("<organization>/<dataset_id>", "en")
>>> french_dataset = load_dataset("<organization>/<dataset_id>", "fr")
```

#### save_to_disk[[数据集.Dataset.save_to_disk]]

```python
save_to_disk(dataset_path: typing.Union[str, bytes, os.PathLike], max_shard_size: typing.Union[str, int, NoneType] = None, num_shards: typing.Optional[int] = None, num_proc: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1781)

**参数：**

dataset_path (`path-like`) ：保存数据集的数据集目录的路径（例如`dataset/train`）或远程URI（例如`s3://my-bucket/dataset/train`）。

max_shard_size（`int`或`str`，*可选*，默认为`"500MB"`）：要保存到文件系统的数据集分片的最大大小。如果表示为字符串，则需要是数字后跟单位（如`"50MB"`）。

num_shards (`int`, *可选*) ：要写入的分片数量。默认情况下，分片数量取决于`max_shard_size`和`num_proc`。  

num_proc (`int`, *可选*) ：本地下载和生成数据集时的进程数。默认情况下禁用多处理。  

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

使用 `fsspec.spec.AbstractFileSystem` 的任何实现将数据集保存到数据集目录或文件系统中。

对于 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)、[Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 和 [Video](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Video) 数据：所有图像（）、音频（）和视频（）数据都存储在箭头文件中。
如果要存储路径或网址，请使用 Value("string") 类型。

示例：

```py
>>> ds.save_to_disk("path/to/dataset/directory")
>>> ds.save_to_disk("path/to/dataset/directory", max_shard_size="1GB")
>>> ds.save_to_disk("path/to/dataset/directory", num_shards=1024)
```

#### load_from_disk[[datasets.Dataset.load_from_disk]]

```python
load_from_disk(dataset_path: typing.Union[str, bytes, os.PathLike], keep_in_memory: typing.Optional[bool] = None, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1989)

**参数：**

dataset_path (`path-like`) ：将从中加载数据集的数据集目录的路径（例如`"dataset/train"`）或远程URI（例如`"s3//my-bucket/dataset/train"`）。

keep_in_memory (`bool`, 默认为`None`) ：是否将数据集复制到内存中。如果`None`，则数据集不会复制到内存中，除非通过将`datasets.config.IN_MEMORY_MAX_SIZE`设置为非零来显式启用。请参阅[improve performance](../cache#improve-performance)部分了解更多详细信息。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

**返回：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

- 如果`dataset_path`是数据集目录的路径，则请求数据集。
- 如果`dataset_path`是数据集字典目录的路径，则每个分割都有一个`datasets.DatasetDict`。

加载之前使用 `save_to_disk` 从数据集目录或从
使用`fsspec.spec.AbstractFileSystem`的任何实现的文件系统。

示例：

```py
>>> ds = load_from_disk("path/to/dataset/directory")
```

#### flatten_indices[[datasets.Dataset.flatten_indices]]

```python
flatten_indices(keep_in_memory: bool = False, cache_file_name: typing.Optional[str] = None, writer_batch_size: typing.Optional[int] = 1000, features: typing.Optional[datasets.features.features.Features] = None, disable_nullable: bool = False, num_proc: typing.Optional[int] = None, new_fingerprint: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L4297)

**参数：**keep_in_memory (`bool`，默认为`False`)：将数据集保留在内存中，而不是将其写入缓存文件。

cache_file_name (`str`，*可选*，默认`None`) ：提供缓存文件的路径名称。它用于存储计算结果，而不是自动生成的缓存文件名。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

特点（`Optional[datasets.Features]`，默认为`None`）：使用特定的[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)来存储缓存文件，而不是自动生成的。

disable_nullable (`bool`, 默认为`False`) : 允许表中存在空值。

num_proc (`int`，可选，默认`None`) ：生成缓存时的最大进程数。已经缓存的分片会按顺序加载new_fingerprint (`str`，*可选*，默认为`None`) ：变换后数据集的新指纹。如果`None`，则使用前一个指纹的哈希值和变换参数来计算新指纹

通过展平索引映射来创建并缓存新的数据集。

#### to_csv[[数据集.数据集.to_csv]]

```python
to_csv(path_or_buf: typing.Union[str, bytes, os.PathLike, typing.BinaryIO], batch_size: typing.Optional[int] = None, num_proc: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **to_csv_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5342)

**参数：**

path_or_buf（`PathLike`或`FileOrBuffer`）：文件路径（例如`file.csv`）、远程URI（例如`hf://datasets/username/my_dataset_name/data.csv`）或BinaryIO，数据集将以指定格式保存到其中。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

num_proc (`int`, *可选*) ：多处理的进程数。默认情况下，它不使用多处理。在这种情况下，`batch_size`默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`，但如果您有足够的计算能力，可以随意将其设为默认值的 5 倍或 10 倍。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。- ****to_csv_kwargs** （附加关键字参数）：传递给 pandas 的 [⟦T1132⟧](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html) 的参数。    现在，如果未指定，`index` 默认为 `False`。  如果您想编写索引，请传递`index=True`，并通过传递`index_label`为索引列设置名称。  

**返回：** `int`

写入的字符或字节数。

将数据集导出为 csv

示例：

```py
>>> ds.to_csv("path/to/dataset/directory")
```

#### to_pandas[[datasets.Dataset.to_pandas]]

```python
to_pandas(batch_size: typing.Optional[int] = None, batched: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5541)

**参数：**

batch_size (`int`, *可选*) ：如果`batched`为`True`，则批次的大小（行数）。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

batched (`bool`) ：设置为 `True` 返回一个生成器，该生成器以 `batch_size` 行的批次形式生成数据集。默认为`False`（返回整个数据集一次）。

**退货：**

`pandas.DataFrame` 或 `Iterator[pandas.DataFrame]`

以 `pandas.DataFrame` 形式返回数据集。还可以返回大型数据集的生成器。

示例：

```py
>>> ds.to_pandas()
```

#### to_dict[[数据集.Dataset.to_dict]]

```python
to_dict(batch_size: typing.Optional[int] = None, batched: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5401)

**参数：**

batch_size (`int`, *可选*) ：如果`batched`是`True`，则批次的大小（行数）。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。batched (`bool`) ：设置为 `True` 返回一个生成器，该生成器以 `batch_size` 行的批次形式生成数据集。默认为`False`（返回整个数据集一次）。

**退货：**

`dict` 或 `Iterator[dict]`

以 Python 字典形式返回数据集。还可以返回大型数据集的生成器。

示例：

```py
>>> ds.to_dict()
```

#### to_json[[数据集.Dataset.to_json]]

```python
to_json(path_or_buf: typing.Union[str, bytes, os.PathLike, typing.BinaryIO], batch_size: typing.Optional[int] = None, num_proc: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **to_json_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5466)

**参数：**

path_or_buf（`PathLike`或`FileOrBuffer`）：文件路径（例如`file.json`）、远程URI（例如`hf://datasets/username/my_dataset_name/data.json`）或BinaryIO，数据集将以指定格式保存到其中。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

num_proc (`int`, *可选*) ：多处理的进程数。默认情况下，它不使用多处理。在这种情况下，`batch_size`默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`，但如果您有足够的计算能力，可以随意将其设为默认值的 5 倍或 10 倍。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。- ****to_json_kwargs** （附加关键字参数）：传递给 pandas 的 [⟦T1169⟧](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_json.html) 的参数。默认参数为 `lines=True` 和 `orient="records".  <Changed version="2.11.0">  The parameter `index` defaults to `False` if `orient` is `"split"` or `"table"`.  If you would like to write the index, pass `index=True`。  

**返回：** `int`

写入的字符或字节数。

将数据集导出为 JSON Line 或 JSON。

默认输出格式为[JSON Lines](https://jsonlines.org/)。
要导出到 [JSON](https://www.json.org)，请传递 `lines=False` 参数和所需的 `orient`。

示例：

```py
>>> ds.to_json("path/to/dataset/directory/filename.jsonl")
```

#### to_parquet[[数据集.Dataset.to_parquet]]

```python
to_parquet(path_or_buf: typing.Union[str, bytes, os.PathLike, typing.BinaryIO], batch_size: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **parquet_writer_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5643)

**参数：**

path_or_buf（`PathLike`或`FileOrBuffer`）：文件路径（例如`file.parquet`）、远程URI（例如`hf://datasets/username/my_dataset_name/data.parquet`）或BinaryIO，数据集将以指定格式保存到其中。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认情况下，它的目标是最大未压缩字节大小为“100MB”的行组，由`datasets.config.MAX_ROW_GROUP_SIZE`定义。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

- **parquet_writer_kwargs**（附加关键字参数）：传递给 PyArrow 的 `pyarrow.parquet.ParquetWriter` 的参数。

**返回：** `int`

写入的字符或字节数。将数据集导出到 parquet

示例：

```py
>>> ds.to_parquet("path/to/dataset/directory")
```

#### to_sql[[数据集.Dataset.to_sql]]

```python
to_sql(name: str, con: typing.Union[str, ForwardRef('sqlalchemy.engine.Connection'), ForwardRef('sqlalchemy.engine.Engine'), ForwardRef('sqlite3.Connection')], batch_size: typing.Optional[int] = None, num_proc: typing.Optional[int] = None, **sql_writer_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5683)

**参数：**

name (`str`) : SQL 表的名称。

con (`str` 或 `sqlite3.Connection` 或 `sqlalchemy.engine.Connection` 或 `sqlalchemy.engine.Connection`) ：用于写入数据库的 [URI string](https://docs.sqlalchemy.org/en/13/core/engines.html#database-urls) 或 SQLite3/SQLAlchemy 连接对象。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

num_proc (`int`, *可选*) ：多处理的进程数。默认情况下，它不使用多处理。在这种情况下，`batch_size`默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`，但如果您有足够的计算能力，可以随意将其设为默认值的 5 倍或 10 倍。

- ****sql_writer_kwargs** （附加关键字参数）：传递给 pandas 的 [⟦T1199⟧](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_sql.html) 的参数。    现在，如果未指定，`index` 默认为 `False`。  如果您想编写索引，请传递`index=True`，并通过传递`index_label`为索引列设置名称。  

**返回：** `int`

写入的记录数。

将数据集导出到 SQL 数据库。

示例：

```py
>>> # con provided as a connection URI string
>>> ds.to_sql("data", "sqlite:///my_own_db.sql")
>>> # con provided as a sqlite3 connection object
>>> import sqlite3
>>> con = sqlite3.connect("my_own_db.sql")
>>> with con:
...     ds.to_sql("data", con)
```

#### to_iterable_dataset[[datasets.Dataset.to_iterable_dataset]]

```python
to_iterable_dataset(num_shards: typing.Optional[int] = 1)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L5781)

**参数：**num_shards（`int`，默认为`1`）：实例化可迭代数据集时要定义的分片数量。这对于能够正确洗牌的大数据集特别有用，并且还可以使用 PyTorch DataLoader 或在分布式设置中实现快速并行加载。分片是使用[datasets.Dataset.shard()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.shard)定义的：它只是对数据进行切片，而不在磁盘上写入任何内容。

**退货：**

[datasets.IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从地图样式 [datasets.Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 获取[datasets.IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。
这相当于使用 [datasets.load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 以流模式加载数据集，但速度要快得多，因为数据是从本地文件流式传输的。

与地图样式数据集相反，可迭代数据集是惰性的，只能迭代（例如使用 for 循环）。
由于它们在训练循环中按顺序读取，因此可迭代数据集比地图式数据集要快得多。
当您开始迭代数据集时，应用于可迭代数据集的所有转换（例如过滤或处理）都会即时完成。

尽管如此，仍然可以使用 [datasets.IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle) 来打乱可迭代数据集。
这是一种快速的近似混洗，如果您有多个分片并且指定了足够大的缓冲区大小，则效果最佳。为了获得最佳速度性能，请确保您的数据集没有索引映射。
如果是这种情况，数据不会连续读取，有时会很慢。
您可以使用 `ds = ds.flatten_indices()` 将数据集写入连续的数据块中，并在切换到可迭代数据集之前获得最佳速度。

示例：

基本用法：
```python
>>> ids = ds.to_iterable_dataset()
>>> for example in ids:
...     pass
```

通过惰性过滤和处理：
```python
>>> ids = ds.to_iterable_dataset()
>>> ids = ids.filter(filter_fn).map(process_fn)  # will filter and process on-the-fly when you start iterating over the iterable dataset
>>> for example in ids:
...     pass
```

通过分片来实现高效的洗牌：
```python
>>> ids = ds.to_iterable_dataset(num_shards=64)  # the dataset is split into 64 shards to be iterated over
>>> ids = ids.shuffle(buffer_size=10_000)  # will shuffle the shards order and use a shuffle buffer for fast approximate shuffling when you start iterating
>>> for example in ids:
...     pass
```

使用 PyTorch DataLoader：
```python
>>> import torch
>>> ids = ds.to_iterable_dataset(num_shards=64)
>>> ids = ids.filter(filter_fn).map(process_fn)
>>> dataloader = torch.utils.data.DataLoader(ids, num_workers=4)  # will assign 64 / 4 = 16 shards to each worker to load, filter and process when you start iterating
>>> for example in ids:
...     pass
```

使用 PyTorch DataLoader 和改组：
```python
>>> import torch
>>> ids = ds.to_iterable_dataset(num_shards=64)
>>> ids = ids.shuffle(buffer_size=10_000)  # will shuffle the shards order and use a shuffle buffer when you start iterating
>>> dataloader = torch.utils.data.DataLoader(ids, num_workers=4)  # will assign 64 / 4 = 16 shards from the shuffled list of shards to each worker when you start iterating
>>> for example in ids:
...     pass
```

在分布式设置中，例如带有 PyTorch DataLoader 和 shuffle 的 PyTorch DDP

```python
>>> from datasets.distributed import split_dataset_by_node
>>> ids = ds.to_iterable_dataset(num_shards=512)
>>> ids = ids.shuffle(buffer_size=10_000, seed=42)  # will shuffle the shards order and use a shuffle buffer when you start iterating
>>> ids = split_dataset_by_node(ds, world_size=8, rank=0)  # will keep only 512 / 8 = 64 shards from the shuffled lists of shards when you start iterating
>>> dataloader = torch.utils.data.DataLoader(ids, num_workers=4)  # will assign 64 / 4 = 16 shards from this node's list of shards to each worker when you start iterating
>>> for example in ids:
...     pass
```

通过洗牌和多个纪元：
```python
>>> ids = ds.to_iterable_dataset(num_shards=64)
>>> ids = ids.shuffle(buffer_size=10_000, seed=42)  # will shuffle the shards order and use a shuffle buffer when you start iterating
>>> for epoch in range(n_epochs):
...     ids.set_epoch(epoch)  # will use effective_seed = seed + epoch to shuffle the shards and for the shuffle buffer when you start iterating
...     for example in ids:
...         pass
```

在使用 PyTorch DataLoader 或分布式设置时，也可以随意使用 `IterableDataset.set_epoch()`。

#### add_faiss_index[[datasets.Dataset.add_faiss_index]]

```python
add_faiss_index(column: str, index_name: typing.Optional[str] = None, device: typing.Optional[int] = None, string_factory: typing.Optional[str] = None, metric_type: typing.Optional[int] = None, custom_index: typing.Optional[ForwardRef('faiss.Index')] = None, batch_size: int = 1000, train_size: typing.Optional[int] = None, faiss_verbose: bool = False, dtype = <class 'numpy.float32'>)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6339)

**参数：**

列 (`str`) ：要添加到索引的向量的列。

index_name (`str`, *可选*) : 索引的`index_name`/标识符。这是用于调用 [get_nearest_examples()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.get_nearest_examples) 或 [search()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.search) 的`index_name`。默认情况下它对应于`column`。device (`Union[int, List[int]]`, *可选*) ：如果是正整数，则这是要使用的 GPU 的索引。如果是负整数，则使用所有 GPU。如果传入正整数列表，则仅在这些 GPU 上运行。默认情况下它使用CPU。

string_factory (`str`, *可选*) ：这会传递给 Faiss 的索引工厂来创建索引。默认索引类别为`IndexFlat`。

metric_type (`int`, *可选*) ：指标类型。例如：`faiss.METRIC_INNER_PRODUCT` 或 `faiss.METRIC_L2`。

custom_index (`faiss.Index`, *可选*) ：您已经根据需要实例化和配置的自定义 Faiss 索引。

batch_size (`int`) ：将向量添加到`FaissIndex`时使用的批次大小。默认值为`1000`。 

train_size (`int`, *可选*) ：如果索引需要训练步骤，指定将使用多少个向量来训练索引。

faiss_verbose (`bool`，默认为`False`) ：启用 Faiss 索引的详细程度。

dtype (`data-type`) ：索引的 numpy 数组的 dtype。默认为`np.float32`。使用 Faiss 添加密集索引以实现快速检索。
默认情况下，索引是在指定列的向量上完成的。
如果你想在GPU上运行，你可以指定`device`（`device`必须是GPU索引）。
您可以在这里找到有关 Faiss 的更多信息：

- 对于[string factory](https://github.com/facebookresearch/faiss/wiki/The-index-factory)

示例：

```python
>>> ds = datasets.load_dataset('community-datasets/crime_and_punish', split='train')
>>> ds_with_embeddings = ds.map(lambda example: {'embeddings': embed(example['line']}))
>>> ds_with_embeddings.add_faiss_index(column='embeddings')
>>> # query
>>> scores, retrieved_examples = ds_with_embeddings.get_nearest_examples('embeddings', embed('my new query'), k=10)
>>> # save index
>>> ds_with_embeddings.save_faiss_index('embeddings', 'my_index.faiss')

>>> ds = datasets.load_dataset('community-datasets/crime_and_punish', split='train')
>>> # load index
>>> ds.load_faiss_index('embeddings', 'my_index.faiss')
>>> # query
>>> scores, retrieved_examples = ds.get_nearest_examples('embeddings', embed('my new query'), k=10)
```

#### add_faiss_index_from_external_arrays[[datasets.Dataset.add_faiss_index_from_external_arrays]]

```python
add_faiss_index_from_external_arrays(external_arrays: array, index_name: str, device: typing.Optional[int] = None, string_factory: typing.Optional[str] = None, metric_type: typing.Optional[int] = None, custom_index: typing.Optional[ForwardRef('faiss.Index')] = None, batch_size: int = 1000, train_size: typing.Optional[int] = None, faiss_verbose: bool = False, dtype = <class 'numpy.float32'>)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6419)

**参数：**

external_arrays (`np.array`) ：如果你想使用lib外部的数组作为索引，你可以设置`external_arrays`。它将使用 `external_arrays` 创建 Faiss 索引，而不是给定 `column` 中的数组。

index_name (`str`) ：索引的`index_name`/标识符。这是用于调用 [get_nearest_examples()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.get_nearest_examples) 或 [search()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.search) 的`index_name`。

device（可选`Union[int, List[int]]`，*可选*）：如果是正整数，则这是要使用的 GPU 的索引。如果是负整数，则使用所有 GPU。如果传入正整数列表，则仅在这些 GPU 上运行。默认情况下它使用CPU。

string_factory (`str`, *可选*) ：这会传递给 Faiss 的索引工厂来创建索引。默认索引类别为`IndexFlat`。

metric_type (`int`, *可选*) ：指标类型。例如：`faiss.faiss.METRIC_INNER_PRODUCT`或`faiss.METRIC_L2`。custom_index (`faiss.Index`, *可选*) ：您已经根据需要实例化并配置的自定义 Faiss 索引。

batch_size (`int`, *可选*) ：将向量添加到 FaissIndex 时使用的批次大小。默认值为 1000。 

train_size (`int`, *可选*) ：如果索引需要训练步骤，指定将使用多少个向量来训练索引。

faiss_verbose (`bool`, 默认为 False) : 启用 Faiss 索引的详细程度。

dtype (`numpy.dtype`) ：索引的 numpy 数组的 dtype。默认为 np.float32。

使用 Faiss 添加密集索引以实现快速检索。
该索引是使用 `external_arrays` 的向量创建的。
如果你想在GPU上运行，你可以指定`device`（`device`必须是GPU索引）。
您可以在这里找到有关 Faiss 的更多信息：

- 对于[string factory](https://github.com/facebookresearch/faiss/wiki/The-index-factory)

#### save_faiss_index[[datasets.Dataset.save_faiss_index]]

```python
save_faiss_index(index_name: str, file: typing.Union[str, pathlib.PurePath], storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L535)

**参数：**

index_name (`str`) ：索引的index_name/标识符。这是用于调用`.get_nearest`或`.search`的index_name。

file (`str`) ：磁盘或远程 URI 上序列化 faiss 索引的路径（例如 `"s3://my-bucket/index.faiss"`）。storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

将 FaissIndex 保存在磁盘上。

#### load_faiss_index[[datasets.Dataset.load_faiss_index]]

```python
load_faiss_index(index_name: str, file: typing.Union[str, pathlib.PurePath], device: typing.Union[int, list[int], NoneType] = None, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L553)

**参数：**

index_name (`str`) : 索引的index_name/标识符。这是用于调用`.get_nearest`或`.search`的index_name。

file (`str`) ：磁盘或远程 URI 上序列化 faiss 索引的路径（例如 `"s3://my-bucket/index.faiss"`）。

device（可选`Union[int, List[int]]`）：如果是正整数，则这是要使用的GPU的索引。如果是负整数，则使用所有 GPU。如果传入正整数列表，则仅在这些 GPU 上运行。默认情况下它使用CPU。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

从磁盘加载 FaissIndex。

如果您想做其他配置，您可以通过执行以下操作来访问 faiss 索引对象
`.get_index(index_name).faiss_index` 使其满足您的需求。

#### add_elasticsearch_index[[datasets.Dataset.add_elasticsearch_index]]

```python
add_elasticsearch_index(column: str, index_name: typing.Optional[str] = None, host: typing.Optional[str] = None, port: typing.Optional[int] = None, es_client: typing.Optional[ForwardRef('elasticsearch.Elasticsearch')] = None, es_index_name: typing.Optional[str] = None, es_index_config: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6478)

**参数：**

column (`str`) ：要添加到索引的文档的列。index_name (`str`, *可选*) : 索引的`index_name`/标识符。这是用于调用[get_nearest_examples()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.get_nearest_examples)或[search()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.search)的索引名称。默认情况下它对应于`column`。

host (`str`，*可选*，默认为`localhost`) ：运行 ElasticSearch 的主机。

port (`str`，*可选*，默认为`9200`) ：ElasticSearch 运行的端口。

es_client (`elasticsearch.Elasticsearch`, *可选*) ：如果主机和端口为`None`，则用于创建索引的elasticsearch客户端。

es_index_name (`str`, *可选*) ：用于创建索引的elasticsearch索引名称。

es_index_config (`dict`, *可选*) ：elasticsearch 索引的配置。默认配置是：``` { "settings": { "number_of_shards": 1, "analysis": {"analyzer": {"stop_standard": {"type": "standard", " stopwords": "_english_"}}}, }, "mappings": { "properties": { "text": { "type": "text", "analyzer": "standard", "similarity": "BM25" }, } }, } ```

使用 ElasticSearch 添加文本索引以实现快速检索。这是就地完成的。

示例：

```python
>>> es_client = elasticsearch.Elasticsearch()
>>> ds = datasets.load_dataset('community-datasets/crime_and_punish', split='train')
>>> ds.add_elasticsearch_index(column='line', es_client=es_client, es_index_name="my_es_index")
>>> scores, retrieved_examples = ds.get_nearest_examples('line', 'my new query', k=10)
```

#### load_elasticsearch_index[[datasets.Dataset.load_elasticsearch_index]]

```python
load_elasticsearch_index(index_name: str, es_index_name: str, host: typing.Optional[str] = None, port: typing.Optional[int] = None, es_client: typing.Optional[ForwardRef('Elasticsearch')] = None, es_index_config: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L637)

**参数：**

index_name (`str`) ：索引的`index_name`/标识符。这是用于调用`get_nearest`或`search`的索引名称。

es_index_name (`str`) ：要加载的elasticsearch索引的名称。

host (`str`，*可选*，默认为`localhost`) ：运行 ElasticSearch 的主机。port (`str`，*可选*，默认为`9200`) ：ElasticSearch 运行的端口。

es_client (`elasticsearch.Elasticsearch`, *可选*) ：如果主机和端口为`None`，则用于创建索引的elasticsearch客户端。

es_index_config (`dict`, *可选*) ：elasticsearch 索引的配置。默认配置为：``` { "settings": { "number_of_shards": 1, "analysis": {"analyzer": {"stop_standard": {"type": "standard", " stopwords": "_english_"}}}, }, "mappings": { "properties": { "text": { "type": "text", "analyzer": "standard", "similarity": "BM25" }, } }, } ```

使用 ElasticSearch 加载现有文本索引以实现快速检索。

#### list_indexes[[datasets.Dataset.list_indexes]]

```python
list_indexes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L438)

列出所有附加索引的`colindex_nameumns`/标识符。

#### get_index[[datasets.Dataset.get_index]]

```python
get_index(index_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L442)

**参数：**

index_name (`str`) ：索引名称。

**退货：**

`BaseIndex`

列出所有附加索引的`index_name`/标识符。

#### drop_index[[datasets.Dataset.drop_index]]

```python
drop_index(index_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L684)

**参数：**

index_name (`str`) ：索引的`index_name`/标识符。

删除指定列的索引。

#### 搜索[[数据集.数据集.搜索]]

```python
search(index_name: str, query: typing.Union[str, <built-in function array>], k: int = 10, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L693)

**参数：**

index_name (`str`) ：索引的名称/标识符。

query (`Union[str, np.ndarray]`) ：如果 `index_name` 是文本索引，则查询为字符串；如果 `index_name` 是向量索引，则查询为 numpy 数组。k (`int`) ：要检索的示例数。

**退货：** `(scores, indices)`

`(scores, indices)` 的元组，其中：
- **分数** (`List[List[float]`)：检索到的示例的来自 FAISS（默认为`IndexFlatL2`）或 ElasticSearch 的检索分数
- **indices** (`List[List[int]]`)：检索到的示例的索引

查找数据集中最接近查询的示例索引。

#### search_batch[[数据集.Dataset.search_batch]]

```python
search_batch(index_name: str, queries: typing.Union[list[str], <built-in function array>], k: int = 10, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L713)

**参数：**

index_name (`str`) ：索引的`index_name`/标识符。

查询 (`Union[List[str], np.ndarray]`) ：如果 `index_name` 是文本索引，则查询为字符串列表；如果 `index_name` 是向量索引，则查询为 numpy 数组。

k (`int`) ：每个查询要检索的示例数。

**返回：** `(total_scores, total_indices)`

`(total_scores, total_indices)` 的元组，其中：
- **total_scores** (`List[List[float]`)：来自 FAISS（默认为`IndexFlatL2`）或 ElasticSearch 的每个查询检索到的示例的检索分数
- **total_indices** (`List[List[int]]`)：每个查询检索到的示例的索引

查找数据集中最接近查询的示例索引。

#### get_nearest_examples[[datasets.Dataset.get_nearest_examples]]

```python
get_nearest_examples(index_name: str, query: typing.Union[str, <built-in function array>], k: int = 10, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L735)

**参数：**

index_name (`str`) : 索引的index_name/标识符。query (`Union[str, np.ndarray]`) ：如果 `index_name` 是文本索引，则查询为字符串；如果 `index_name` 是向量索引，则查询为 numpy 数组。

k (`int`) ：要检索的示例数。

**返回：** `(scores, examples)`

`(scores, examples)` 的元组，其中：
- **分数** (`List[float]`)：检索到的示例的来自 FAISS（默认为`IndexFlatL2`）或 ElasticSearch 的检索分数
- **examples** (`dict`)：检索到的示例

查找数据集中最接近查询的示例。

#### get_nearest_examples_batch[[datasets.Dataset.get_nearest_examples_batch]]

```python
get_nearest_examples_batch(index_name: str, queries: typing.Union[list[str], <built-in function array>], k: int = 10, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/search.py#L759)

**参数：**

index_name (`str`) ：索引的`index_name`/标识符。

查询 (`Union[List[str], np.ndarray]`) ：如果 `index_name` 是文本索引，则查询为字符串列表；如果 `index_name` 是向量索引，则查询为 numpy 数组。

k (`int`) ：每个查询要检索的示例数。

**返回：** `(total_scores, total_examples)`

`(total_scores, total_examples)` 的元组，其中：
- **total_scores** (`List[List[float]`)：来自 FAISS（默认为`IndexFlatL2`）或 ElasticSearch 的每个查询检索到的示例的检索分数
- **total_examples** (`List[dict]`)：每个查询检索到的示例

查找数据集中最接近查询的示例。

#### 信息[[数据集.数据集.信息]]

```python
info()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L172)[DatasetInfo](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetInfo) 包含数据集中所有元数据的对象。

#### split[[数据集.数据集.split]]

```python
split()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L177)

[NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit) 对应于命名数据集分割的对象。

#### builder_name[[datasets.Dataset.builder_name]]

```python
builder_name()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L182)

#### 引文[[数据集.数据集.引文]]

```python
citation()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L186)

#### 配置名称[[数据集.数据集.配置名称]]

```python
config_name()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L190)

#### dataset_size[[datasets.Dataset.dataset_size]]

```python
dataset_size()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L194)

#### 描述[[数据集.数据集.描述]]

```python
description()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L198)

#### download_checksums[[datasets.Dataset.download_checksums]]

```python
download_checksums()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L202)

#### download_size[[datasets.Dataset.download_size]]

```python
download_size()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L206)

#### 特征[[数据集.数据集.特征]]

```python
features()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L785)

#### 主页[[datasets.Dataset.homepage]]

```python
homepage()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L214)

#### 许可证[[数据集.数据集.许可证]]

```python
license()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L218)

#### size_in_bytes[[datasets.Dataset.size_in_bytes]]

```python
size_in_bytes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L222)

####supervised_keys[[datasets.Dataset.supervised_keys]]

```python
supervised_keys()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L226)

#### 版本[[数据集.数据集.版本]]

```python
version()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L230)

#### from_csv[[datasets.Dataset.from_csv]]

```python
from_csv(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, num_proc: typing.Optional[int] = None, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1282)

**参数：**

path_or_paths（`path-like`或`path-like`列表）：CSV文件的路径。split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit), *可选*) ：要分配给数据集的拆分名称。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`) ：缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

num_proc (`int`, *可选*, 默认为`None`) : 本地下载和生成数据集时的进程数。如果数据集由多个文件组成，这会很有帮助。默认情况下禁用多处理。  

- ****kwargs**（附加关键字参数）：要传递给`pandas.read_csv`的关键字参数。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

从 CSV 文件创建数据集。

读取 CSV 文件，将数据以 Arrow 格式缓存在磁盘上，并从磁盘上内存映射的 Arrow 数据返回数据集。

示例：

```py
>>> ds = Dataset.from_csv('path/to/dataset.csv')
```

#### from_json[[datasets.Dataset.from_json]]

```python
from_json(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, field: typing.Optional[str] = None, num_proc: typing.Optional[int] = None, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1422)

**参数：**

path_or_paths（`path-like`或`path-like`列表）：JSON或JSON Lines文件的路径。

split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit), *可选*) ：要分配给数据集的拆分名称。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`)：缓存数据的目录。keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

field (`str`, *可选*) ：包含数据集的 JSON 文件的字段名称。

num_proc (`int`，*可选*默认为`None`)：本地下载和生成数据集时的进程数。如果数据集由多个文件组成，这会很有帮助。默认情况下禁用多处理。  

- ****kwargs**（附加关键字参数）：要传递给`JsonConfig`的关键字参数。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

从 JSON 或 JSON Lines 文件创建数据集。

读取 JSON 文件，将数据以 Arrow 格式缓存在磁盘上，并从磁盘上内存映射的 Arrow 数据返回数据集。

示例：

```py
>>> ds = Dataset.from_json('path/to/dataset.json')
```

#### from_parquet[[datasets.Dataset.from_parquet]]

```python
from_parquet(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, columns: typing.Optional[list[str]] = None, num_proc: typing.Optional[int] = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, fragment_scan_options: typing.Optional[pyarrow._dataset_parquet.ParquetFragmentScanOptions] = None, on_bad_files: typing.Literal['error', 'warn', 'skip'] = 'error', **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1481)

**参数：**

path_or_paths（`path-like` 或`path-like` 列表）：Parquet 文件的路径。

split (`NamedSplit`, *可选*) ：要分配给数据集的拆分名称。

features (`Features`, *可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`)：缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。columns (`List[str]`, *可选*) ：如果不是`None`，则只会从文件中读取这些列。列名可以是嵌套字段的前缀，例如'a' 将选择 'a.b'、'a.c' 和 'a.d.e'。

num_proc (`int`, *可选*, 默认为`None`) : 本地下载和生成数据集时的进程数。如果数据集由多个文件组成，这会很有帮助。默认情况下禁用多处理。  

过滤器（`Union[pyarrow.dataset.Expression, list[tuple], list[list[tuple]]]`，*可选*）：仅返回与过滤器匹配的行。如果可能，谓词将被下推以利用数据源中找到的分区信息或内部元数据，例如镶木地板统计。否则，在生成之前过滤加载的 RecordBatches。

fragment_scan_options（`pyarrow.dataset.ParquetFragmentScanOptions`，*可选*）：Parquet 片段的扫描特定选项。这对于配置缓冲和缓存特别有用。on_bad_files (`Literal["error", "warn", "skip"]`，*可选*，默认为“错误”) ：指定遇到坏文件（无法读取的文件）时执行的操作。允许的值为： *“错误”，遇到错误文件时引发异常。 *“警告”，遇到坏文件时发出警告并跳过该文件。 *“跳过”，跳过坏文件，遇到坏文件时不会引发或警告。  

- ****kwargs**（附加关键字参数）：要传递给`ParquetConfig`的关键字参数。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

从 Parquet 文件创建数据集。

读取 Parquet 文件，将数据以 Arrow 格式缓存在磁盘上，并从磁盘上的内存映射 Arrow 数据返回数据集。

示例：

```py
>>> ds = Dataset.from_parquet('path/to/dataset.parquet')
```

加载列的子集：

```python
>>> ds = Dataset.from_parquet('path/to/dataset.parquet', columns=["col_0", "col_1"])
```

有效过滤数据，可能会跳过整个文件或行组：

```python
>>> filters = [("col_0", "==", 0)]
>>> ds = Dataset.from_parquet(parquet_files_list, filters=filters)
```

#### from_text[[datasets.Dataset.from_text]]

```python
from_text(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, num_proc: typing.Optional[int] = None, keep_linebreaks: bool = False, sample_by: typing.Literal['line', 'paragraph', 'document'] = 'line', **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1578)

**参数：**

path_or_paths（`path-like`或`path-like`列表）：文本文件的路径。

split (`NamedSplit`, *可选*) ：要分配给数据集的拆分名称。

features (`Features`, *可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`)：缓存数据的目录。keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

num_proc (`int`, *可选*, 默认为`None`) : 本地下载和生成数据集时的进程数。如果数据集由多个文件组成，这会很有帮助。默认情况下禁用多处理。  

keep_linebreaks : (`bool`,默认为False)：是否保留换行符。

Sample_by (⟦T1384​​⟧, 默认为 "line") : 是否按行、段落或文档加载数据。默认情况下，数据集中的一行 = 一行。

- ****kwargs**（附加关键字参数）：要传递给`TextConfig`的关键字参数。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

从文本文件创建数据集。

读取文本文件，将数据以 Arrow 格式缓存在磁盘上，并从磁盘上的内存映射 Arrow 数据返回数据集。

示例：

```py
>>> ds = Dataset.from_text('path/to/dataset.txt')
```

#### from_sql[[数据集.Dataset.from_sql]]

```python
from_sql(sql: typing.Union[str, ForwardRef('sqlalchemy.sql.Selectable')], con: typing.Union[str, ForwardRef('sqlalchemy.engine.Connection'), ForwardRef('sqlalchemy.engine.Engine'), ForwardRef('sqlite3.Connection')], features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L1706)

**参数：**

sql (`str` 或 `sqlalchemy.sql.Selectable`) ：要执行的 SQL 查询或表名称。

con (`str` 或 `sqlite3.Connection` 或 `sqlalchemy.engine.Connection` 或 `sqlalchemy.engine.Connection`) ：[URI string](https://docs.sqlalchemy.org/en/13/core/engines.html#database-urls) 用于实例化数据库连接或 SQLite3/SQLAlchemy 连接对象。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`)：缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

- ****kwargs**（附加关键字参数）：要传递给`SqlConfig`的关键字参数。

**退货：**

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)

从 SQL 查询或数据库表创建数据集。

查询 SQL 数据库，将数据以 Arrow 格式缓存在磁盘上，并从磁盘上内存映射的 Arrow 数据返回数据集。

示例：

```py
>>> # Fetch a database table
>>> ds = Dataset.from_sql("test_data", "postgres:///db_name")
>>> # Execute a SQL query on the table
>>> ds = Dataset.from_sql("SELECT sentence FROM test_data", "postgres:///db_name")
>>> # Use a Selectable object to specify the query
>>> from sqlalchemy import select, text
>>> stmt = select([text("sentence")]).select_from(text("test_data"))
>>> ds = Dataset.from_sql(stmt, "postgres:///db_name")
```

> [!提示]
> 仅当指定 `con` 作为 URI 字符串时，才能缓存返回的数据集。

####align_labels_with_mapping[[datasets.Dataset.align_labels_with_mapping]]

```python
align_labels_with_mapping(label2id: dict, label_column: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L6600)

**参数：**

label2id (`dict`) ：用于对齐数据集的标签名称到 ID 映射。

label_column (`str`) ：要对齐的标签的列名称。

对齐数据集的标签 ID 和标签名称映射以匹配输入 `label2id` 映射。
当您想要确保模型的预测标签与数据集一致时，这非常有用。
使用小写标签名称完成对齐。

示例：

```python
>>> # dataset with mapping {'entailment': 0, 'neutral': 1, 'contradiction': 2}
>>> ds = load_dataset("nyu-mll/glue", "mnli", split="train")
>>> # mapping to align with
>>> label2id = {'CONTRADICTION': 0, 'NEUTRAL': 1, 'ENTAILMENT': 2}
>>> ds_aligned = ds.align_labels_with_mapping(label2id, "label")
```

#### datasets.concatenate_datasets[[datasets.concatenate_datasets]]

```python
datasets.concatenate_datasets(dsets: list, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, axis: int = 0)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/combine.py#L168)

**参数：**dsets（`List[datasets.Dataset]`或`List[datasets.IterableDataset]`）：要连接的数据集列表。

info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。

axis (`{0, 1}`，默认为`0`)：要连接的轴，其中`0`表示在行上（垂直），`1`表示在列上（水平）。  

将多个数据集（源）连接成一个数据集。

使用 axis=0 垂直连接（默认），或 axis=1 水平连接。

可迭代数据集的注意事项：

* 如果axis=0，则结果数据集的`num_shards`是每个数据集的`num_shards`之和。
* 如果 axis=1，则生成的数据集具有一 (1) 个分片，以避免数据错位。
* 如果数据集使用[datasets.distributed.split_dataset_by_node()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.distributed.split_dataset_by_node)分割，则它们必须以相同的方式分割，
  并且生成的数据集保持这种分割。

示例：

```py
>>> ds3 = concatenate_datasets([ds1, ds2])
```

#### datasets.interleave_datasets[[datasets.interleave_datasets]]

```python
datasets.interleave_datasets(datasets: list, probabilities: typing.Optional[list[float]] = None, seed: typing.Optional[int] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, stopping_strategy: typing.Literal['first_exhausted', 'all_exhausted', 'all_exhausted_without_replacement'] = 'first_exhausted')
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/combine.py#L18)

**参数：**

datasets (`List[Dataset]` 或 `List[IterableDataset]`) ：要交错的数据集列表。

概率（`List[float]`，*可选*，默认为`None`）：如果指定，则根据这些概率一次从一个源采样示例来构造新数据集。种子（`int`，*可选*，默认为`None`）：用于为每个示例选择源的随机种子。

info ([DatasetInfo](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetInfo), *可选*) ：数据集信息，如描述、引用等。 

split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit), *可选*) ：数据集拆分的名称。 

stop_strategy (`str`，默认为`first_exhausted`)：目前提出了三种策略，`first_exhausted`、`all_exhausted`和`all_exhausted_without_replacement`。默认情况下，`first_exhausted`是一种欠采样策略，即一旦一个数据集用完样本，数据集构建就会停止。如果策略是`all_exhausted`，我们使用过采样策略，即一旦每个数据集的每个样本被添加至少一次，数据集构建就停止。当策略为`all_exhausted_without_replacement`时，我们确保每个数据集中的每个样本仅采样一次。请注意，如果策略为 `all_exhausted`，则交错数据集大小可能会变得巨大： - 在没有概率的情况下，生成的数据集将具有 `max_length_datasets*nb_dataset` 样本。 - 在给定的概率下，如果某些数据集的访问概率非常低，则生成的数据集将具有更多样本。

**返回：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)返回类型取决于输入`datasets`
参数。 `Dataset` 如果输入是`Dataset`的列表，`IterableDataset`如果输入是`IterableDataset`的列表
`IterableDataset`。

将多个数据集（源）交错成一个数据集。
新的数据集是通过在源之间交替获取示例来构建的。

您可以在 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象列表或 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 对象列表上使用此函数。

- 如果`probabilities`是`None`（默认），则通过在每个源之间循环来获取示例来构造新数据集。
- 如果`probabilities`不是`None`，则根据提供的概率，通过一次从随机源获取示例来构建新数据集。

当源数据集之一用完示例时，生成的数据集结束，除非 `oversampling` 为 `True`，
在这种情况下，当所有数据集至少一次用完示例时，生成的数据集结束。

可迭代数据集的注意事项：* 生成的数据集的`num_shards`是每个数据集的`num_shards`的最小值，以确保良好的并行性。
  如果您的某些数据集的分片数量非常少，您可以使用[IterableDataset.reshard()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.reshard)。
* 在分布式设置或 PyTorch DataLoader 工作线程中，停止策略适用于每个进程。
  因此，分片可迭代数据集上的“first_exhausted”策略总共可以生成较少的样本（每个工作人员每个子数据集最多 1 个缺失样本）。

示例：

对于常规数据集（地图样式）：

```python
>>> from datasets import Dataset, interleave_datasets
>>> d1 = Dataset.from_dict({"a": [0, 1, 2]})
>>> d2 = Dataset.from_dict({"a": [10, 11, 12]})
>>> d3 = Dataset.from_dict({"a": [20, 21, 22]})
>>> dataset = interleave_datasets([d1, d2, d3], probabilities=[0.7, 0.2, 0.1], seed=42, stopping_strategy="all_exhausted")
>>> dataset["a"]
[10, 0, 11, 1, 2, 20, 12, 10, 0, 1, 2, 21, 0, 11, 1, 2, 0, 1, 12, 2, 10, 0, 22]
>>> dataset = interleave_datasets([d1, d2, d3], probabilities=[0.7, 0.2, 0.1], seed=42)
>>> dataset["a"]
[10, 0, 11, 1, 2]
>>> dataset = interleave_datasets([d1, d2, d3])
>>> dataset["a"]
[0, 10, 20, 1, 11, 21, 2, 12, 22]
>>> dataset = interleave_datasets([d1, d2, d3], stopping_strategy="all_exhausted")
>>> dataset["a"]
[0, 10, 20, 1, 11, 21, 2, 12, 22]
>>> d1 = Dataset.from_dict({"a": [0, 1, 2]})
>>> d2 = Dataset.from_dict({"a": [10, 11, 12, 13]})
>>> d3 = Dataset.from_dict({"a": [20, 21, 22, 23, 24]})
>>> dataset = interleave_datasets([d1, d2, d3])
>>> dataset["a"]
[0, 10, 20, 1, 11, 21, 2, 12, 22]
>>> dataset = interleave_datasets([d1, d2, d3], stopping_strategy="all_exhausted")
>>> dataset["a"]
[0, 10, 20, 1, 11, 21, 2, 12, 22, 0, 13, 23, 1, 10, 24]
>>> dataset = interleave_datasets([d1, d2, d3], probabilities=[0.7, 0.2, 0.1], seed=42)
>>> dataset["a"]
[10, 0, 11, 1, 2]
>>> dataset = interleave_datasets([d1, d2, d3], probabilities=[0.7, 0.2, 0.1], seed=42, stopping_strategy="all_exhausted")
>>> dataset["a"]
[10, 0, 11, 1, 2, 20, 12, 13, ..., 0, 1, 2, 0, 24]
For datasets in streaming mode (iterable):

>>> from datasets import interleave_datasets
>>> d1 = load_dataset('allenai/c4', 'es', split='train', streaming=True)
>>> d2 = load_dataset('allenai/c4', 'fr', split='train', streaming=True)
>>> dataset = interleave_datasets([d1, d2])
>>> iterator = iter(dataset)
>>> next(iterator)
{'text': 'Comprar Zapatillas para niña en chancla con goma por...'}
>>> next(iterator)
{'text': 'Le sacre de philippe ier, 23 mai 1059 - Compte Rendu...'
```

#### datasets.distributed.split_dataset_by_node[[datasets.distributed.split_dataset_by_node]]

```python
datasets.distributed.split_dataset_by_node(dataset: ~DatasetType, rank: int, world_size: int, strategy: typing.Literal['auto', 'shards', 'examples'] = 'auto')
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/distributed.py#L10)

**参数：**

dataset ([Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) or [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)) : 按节点分割的数据集。

rank (`int`) ：当前节点的排名。

world_size (`int`) ：节点总数。

策略（`str`，默认为`"auto"`）：如何分割可迭代数据集。必须是 `"auto"`、`"shards"` 或 `"examples"` 之一。地图式数据集仅支持`"auto"`。

**返回：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

要在等级为 `rank` 的节点上使用的数据集。

将排名为 `rank` 的节点的数据集拆分到大小为 `world_size` 的节点池中。

对于地图样式数据集：每个节点都被分配了一块数据，例如排名 0 被赋予数据集的第一个块。
为了最大化数据加载吞吐量，如果可能的话，块由磁盘上的连续数据组成。

对于可迭代数据集：

分裂`strategy`可以是`"auto"`、`"shards"`或`"examples"`：

* `"shards"`：分片在节点之间均匀分配
* `"examples"`：每个节点在`world_size`中保留1个示例，跳过其他示例
* `"auto"`（默认）：如果数据集的分片数量是`world_size`的因子，则使用`"shards"`
（即如果`dataset.num_shards % world_size == 0`），这是最优化的。否则使用`"examples"`。

> [!警告]
> 如果您在分布式设置中打乱可迭代数据集，请确保在 [IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle) 中设置固定的 `seed`
因此，每个节点上都使用相同的分片混洗列表来了解节点应该跳过哪些分片。

#### datasets.enable_caching[[datasets.enable_caching]]

```python
datasets.enable_caching()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/fingerprint.py#L120)

对数据集应用转换时，数据存储在缓存文件中。
缓存机制允许重新加载现有的缓存文件（如果已经计算过）。

可以重新加载数据集，因为缓存文件是使用更新的数据集指纹命名的
每次变换后。如果禁用，当将转换应用于数据集时，库将不再重新加载缓存的数据集文件。
更准确地说，如果禁用缓存：
- 缓存文件总是被重新创建
- 缓存文件被写入临时目录，会话关闭时该临时目录将被删除
- 缓存文件使用随机散列而不是数据集指纹来命名
- 使用[save_to_disk()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.save_to_disk)保存转换后的数据集，否则会话关闭时它将被删除
- 缓存不影响[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)。如果你想从头开始重新生成数据集，你应该使用
[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中的`download_mode` 参数。

#### datasets.disable_caching[[datasets.disable_caching]]

```python
datasets.disable_caching()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/fingerprint.py#L141)

对数据集应用转换时，数据存储在缓存文件中。
缓存机制允许重新加载现有的缓存文件（如果已经计算过）。

可以重新加载数据集，因为缓存文件是使用更新的数据集指纹命名的
每次变换后。如果禁用，当将转换应用于数据集时，库将不再重新加载缓存的数据集文件。
更准确地说，如果禁用缓存：
- 缓存文件总是被重新创建
- 缓存文件被写入临时目录，会话关闭时该临时目录将被删除
- 缓存文件使用随机散列而不是数据集指纹来命名
- 使用[save_to_disk()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.save_to_disk)保存转换后的数据集，否则会话关闭时它将被删除
- 缓存不影响[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)。如果你想从头开始重新生成数据集，你应该使用
[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中的`download_mode` 参数。

#### datasets.is_caching_enabled[[datasets.is_caching_enabled]]

```python
datasets.is_caching_enabled()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/fingerprint.py#L162)

对数据集应用转换时，数据存储在缓存文件中。
缓存机制允许重新加载现有的缓存文件（如果已经计算过）。

可以重新加载数据集，因为缓存文件是使用更新的数据集指纹命名的
每次变换后。如果禁用，当将转换应用于数据集时，库将不再重新加载缓存的数据集文件。
更准确地说，如果禁用缓存：
- 缓存文件总是被重新创建
- 缓存文件被写入临时目录，会话关闭时该临时目录将被删除
- 缓存文件使用随机散列而不是数据集指纹来命名
- 使用[save_to_disk()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.save_to_disk)]保存转换后的数据集，否则会话关闭时它将被删除
- 缓存不影响[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)。如果你想从头开始重新生成数据集，你应该使用
[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中的`download_mode` 参数。

#### datasets.Column[[datasets.Column]]

```python
datasets.Column(source: typing.Union[ForwardRef('Dataset'), ForwardRef('Column')], column_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L638)

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 的特定列的可迭代。

示例：

迭代数据集“text”列的文本：

```python
for text in dataset["text"]:
    ...
```

它也适用于嵌套列：

```python
for source in dataset["metadata"]["source"]:
    ...
```

## DatasetDict[[datasets.DatasetDict]]

以分割名称作为键（例如“train”、“test”）和 `Dataset` 对象作为值的字典。
它还具有数据集转换方法，例如映射或过滤器，可以一次处理所有拆分。

#### datasets.DatasetDict[[datasets.DatasetDict]]

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L53)

具有数据集转换方法（映射、过滤器等）的字典（str 的字典：datasets.Dataset）#### 数据[[datasets.DatasetDict.data]]

```python
data()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L94)

支持每个拆分的 Apache Arrow 表。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.data
```

#### cache_files[[datasets.DatasetDict.cache_files]]

```python
cache_files()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L109)

包含支持每个拆分的 Apache Arrow 表的缓存文件。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.cache_files
{'test': [{'filename': '/root/.cache/huggingface/datasets/rotten_tomatoes_movie_review/default/1.0.0/40d411e45a6ce3484deed7cc15b82a53dad9a72aafd9f86f8f227134bec5ca46/rotten_tomatoes_movie_review-test.arrow'}],
 'train': [{'filename': '/root/.cache/huggingface/datasets/rotten_tomatoes_movie_review/default/1.0.0/40d411e45a6ce3484deed7cc15b82a53dad9a72aafd9f86f8f227134bec5ca46/rotten_tomatoes_movie_review-train.arrow'}],
 'validation': [{'filename': '/root/.cache/huggingface/datasets/rotten_tomatoes_movie_review/default/1.0.0/40d411e45a6ce3484deed7cc15b82a53dad9a72aafd9f86f8f227134bec5ca46/rotten_tomatoes_movie_review-validation.arrow'}]}
```

#### num_columns[[datasets.DatasetDict.num_columns]]

```python
num_columns()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L127)

数据集每个分割中的列数。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.num_columns
{'test': 2, 'train': 2, 'validation': 2}
```

#### num_rows[[datasets.DatasetDict.num_rows]]

```python
num_rows()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L143)

数据集每个分割中的行数。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.num_rows
{'test': 1066, 'train': 8530, 'validation': 1066}
```

#### 列名[[datasets.DatasetDict.column_names]]

```python
column_names()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L159)

数据集每个分割中的列的名称。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.column_names
{'test': ['text', 'label'],
 'train': ['text', 'label'],
 'validation': ['text', 'label']}
```

#### 形状[[datasets.DatasetDict.shape]]

```python
shape()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L177)

数据集每个分割的形状（行数、列数）。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.shape
{'test': (1066, 2), 'train': (8530, 2), 'validation': (1066, 2)}
```

#### 唯一[[datasets.DatasetDict.unique]]

```python
unique(column: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L226)

**参数：**

column (`str`) : 列名（列出所有带有[column_names](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.column_names)的列名）

**返回：** 字典[`str`, `list`]

给定列中唯一元素的字典。

返回每个拆分的列中唯一元素的列表。这是在低级后端中实现的，因此速度非常快。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.unique("label")
{'test': [1, 0], 'train': [1, 0], 'validation': [1, 0]}
```

#### cleanup_cache_files[[datasets.DatasetDict.cleanup_cache_files]]

```python
cleanup_cache_files()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L250)

**退货：**

`Dict` 每个分割删除的文件数

清理数据集缓存目录下的所有缓存文件，当前使用的缓存文件（如果有）除外。
运行此命令时请小心，当前没有其他进程正在使用其他缓存文件。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.cleanup_cache_files()
{'test': 0, 'train': 0, 'validation': 0}
```

#### 地图[[datasets.DatasetDict.map]]

```python
map(function: typing.Optional[typing.Callable] = None, with_indices: bool = False, with_rank: bool = False, with_split: bool = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, drop_last_batch: bool = False, remove_columns: typing.Union[str, list[str], NoneType] = None, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, cache_file_names: typing.Optional[dict[str, typing.Optional[str]]] = None, writer_batch_size: typing.Optional[int] = 1000, features: typing.Optional[datasets.features.features.Features] = None, disable_nullable: bool = False, fn_kwargs: typing.Optional[dict] = None, num_proc: typing.Optional[int] = None, desc: typing.Optional[str] = None, try_original_type: typing.Optional[bool] = True, on_mixed_types: typing.Optional[typing.Literal['use_json']] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L814)

**参数：**

函数 (`callable`) ：具有以下签名之一： - `function(example: Dict[str, Any]) -> Dict[str, Any]` if `batched=False` 和 `with_indices=False` - `function(example: Dict[str, Any], indices: int) -> Dict[str, Any]` if `batched=False` 和 `with_indices=True` - `function(batch: Dict[str, list]) -> Dict[str, list]` if `batched=True` 和 `with_indices=False` - `function(batch: Dict[str, list], indices: list[int]) -> Dict[str, list]` 如果 `batched=True` 和 `with_indices=True` 对于高级用法，该函数还可以返回 `pyarrow.Table`。如果函数是异步的，那么`map`将并行运行你的函数。此外，如果您的函数没有返回任何内容（`None`），那么`map`将运行您的函数并返回不变的数据集。如果没有提供函数，则默认为恒等函数：`lambda x: x`。with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx): ...`。

with_rank (`bool`，默认为`False`) ：为`function`提供进程等级。请注意，在这种情况下`function`的签名应该是`def function(example[, idx], rank): ...`。

with_split (`bool`, 默认为`False`) : 提供进程拆分到`function`。请注意，在这种情况下`function`的签名应该是`def function(example[, idx], split): ...`。

input_columns（`[Union[str, list[str]]]`，*可选*，默认为`None`）：要作为位置参数传递到`function`的列。如果`None`，映射到所有格式化列的字典将作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。

batch_size（`int`，*可选*，默认为`1000`）：每批次提供给`function`的示例数量，如果`batched=True`，`batch_size <= 0`或`batch_size == None`，则将完整数据集作为单个批次提供给`function`。

drop_last_batch（`bool`，默认为`False`）：是否应删除小于batch_size的最后一个批次，而不是由函数处理。remove_columns（`[Union[str, list[str]]]`，*可选*，默认为`None`）：在进行映射时删除选定的列。在使用 `function` 的输出更新示例之前，将删除列，即，如果 `function` 添加名称在 `remove_columns` 中的列，这些列将被保留。

keep_in_memory (`bool`，默认为`False`)：将数据集保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储`function`中当前计算的缓存文件，则使用它而不是重新计算。

cache_file_names（`[Dict[str, str]]`，*可选*，默认为`None`）：提供缓存文件的路径名称。它用于存储计算结果，而不是自动生成的缓存文件名。您必须为数据集字典中的每个数据集提供一个 `cache_file_name`。

writer_batch_size（`int`，默认`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。功能（`[datasets.Features]`，*可选*，默认为`None`）：使用特定的[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)来存储缓存文件，而不是自动生成的。

disable_nullable (`bool`，默认为`False`)：不允许表中存在空值。

fn_kwargs（`Dict`，*可选*，默认为`None`）：要传递给`function`的关键字参数

num_proc (`int`，*可选*，默认为`None`)：用于多处理的进程数。 - 如果`None`或`0`，则不使用多处理并且操作在主进程中运行。 - 如果大于`1`，则使用一个或多个工作进程并行处理数据。注意：传递给 `map()` 的函数必须是可挑选的，多重处理才能正常工作（即，更喜欢在模块顶层定义的函数，而不是在另一个函数或类中定义的函数）。

desc (`str`，*可选*，默认为 `None`) ：在映射示例时与进度条一起显示的有意义的描述。

try_original_type (`Optional[bool]`, 默认为`True`) ：尝试保留原始列的类型（例如 int32 -> int32）。如果您想始终推断新类型，请设置为 False。on_mixed_types（`Literal["use_json"]`，*可选*，默认为`None`）：如果“use_json”，则对混合类型字段使用 Json() 类型，即包含没有预定义模式的数据的非结构化字段。在本例中，混合类型的字段设置为 Json()。  例如，这允许加载具有字符串/整数/浮点数混合的列表，或具有任意值类型的字典。  

将函数应用于表中的所有示例（单独或批量）并更新表。
如果您的函数返回已存在的列，则会覆盖它。
该转换适用于数据集字典的所有数据集。

您可以使用 `batched` 参数指定函数是否应进行批处理：- 如果批处理为`False`，则该函数接受 1 个示例并应返回 1 个示例。
  一个例子是字典，例如`{"text": "Hello there !"}`。
- 如果 batched 为 `True` 并且 `batch_size` 为 1，则该函数将一批包含 1 个示例的示例作为输入，并且可以返回包含 1 个或更多示例的批次。
  批次是一本字典，例如一批 1 个示例是`{"text": ["Hello there !"]}`。
- 如果批处理为`True`且`batch_size`为`n > 1`，则该函数将一批`n`示例作为输入，并可以返回包含`n`示例或任意数量示例的批次。
  请注意，最后一批的示例可能少于`n`。
  批次是一本字典，例如一批`n`示例是`{"text": ["Hello there !"] * n}`。

如果函数是异步的，那么`map`将并行运行您的函数，最多可同时调用一千个。
如果您想设置可以同时运行的最大操作数，建议在您的函数中使用`asyncio.Semaphore`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> def add_prefix(example):
...     example["text"] = "Review: " + example["text"]
...     return example
>>> ds = ds.map(add_prefix)
>>> ds["train"][0:3]["text"]
['Review: the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .',
 'Review: the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .',
 'Review: effective but too-tepid biopic']

# process a batch of examples
>>> ds = ds.map(lambda example: tokenizer(example["text"]), batched=True)
# set number of processors
>>> ds = ds.map(add_prefix, num_proc=4)
```

#### 过滤器[[datasets.DatasetDict.filter]]

```python
filter(function: typing.Optional[typing.Callable] = None, with_indices: bool = False, with_rank: bool = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, cache_file_names: typing.Optional[dict[str, typing.Optional[str]]] = None, writer_batch_size: typing.Optional[int] = 1000, fn_kwargs: typing.Optional[dict] = None, num_proc: typing.Optional[int] = None, desc: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L986)

**参数：**函数 (`Callable`) ：可使用以下签名之一进行调用： - `function(example: Dict[str, Any]) -> bool` if `batched=False` and `with_indices=False` and `with_rank=False` - `function(example: Dict[str, Any], *extra_args) -> bool` if `batched=False` and `with_indices=True`和/或 `with_rank=True`（每个额外参数） - `function(batch: Dict[str, list]) -> list[bool]`，如果 `batched=True` 和 `with_indices=False` 和 `with_rank=False` - `function(batch: Dict[str, list], *extra_args) -> list[bool]`，如果 `batched=True` 和 `with_indices=True` 和/或`with_rank=True`（每个额外的参数）如果未提供函数，则默认为始终`True`函数：`lambda x: True`。

with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx[, rank]): ...`。

with_rank (`bool`，默认为`False`) ：为`function`提供进程等级。请注意，在这种情况下`function`的签名应该是`def function(example[, idx], rank): ...`。

input_columns（`[Union[str, list[str]]]`，*可选*，默认为`None`）：要作为位置参数传递到`function`的列。如果`None`，映射到所有格式化列的字典将作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。

batch_size（`int`，*可选*，默认为`1000`）：每批次提供给`function`的示例数量，如果`batched=True``batch_size <= 0`或`batch_size == None`则将完整数据集作为单个批次提供给`function`。keep_in_memory（`bool`，默认为`False`）：将数据集保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储`function`中当前计算的缓存文件，则使用它而不是重新计算。

cache_file_names（`[Dict[str, str]]`，*可选*，默认为`None`）：提供缓存文件的路径名称。它用于存储计算结果，而不是自动生成的缓存文件名。您必须为数据集字典中的每个数据集提供一个 `cache_file_name`。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

fn_kwargs（`Dict`，*可选*，默认为`None`）：要传递给`function`的关键字参数num_proc (`int`，*可选*，默认为`None`)：用于多处理的进程数。 - 如果`None`或`0`，则不使用多处理并且操作在主进程中运行。 - 如果大于`1`，则使用一个或多个工作进程并行处理数据。注意：传递给 `map()` 的函数必须是可挑选的，多重处理才能正常工作（即，更喜欢在模块顶层定义的函数，而不是在另一个函数或类中定义的函数）。

desc (`str`，*可选*，默认为`None`) ：在过滤示例时与进度条一起显示的有意义的描述。

批量对表中所有元素应用过滤功能
并更新表，使数据集仅包含根据过滤函数的示例。
该转换适用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.filter(lambda x: x["label"] == 1)
DatasetDict({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 4265
    })
    validation: Dataset({
        features: ['text', 'label'],
        num_rows: 533
    })
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 533
    })
})
```

#### 排序[[datasets.DatasetDict.sort]]

```python
sort(column_names: typing.Union[str, collections.abc.Sequence[str]], reverse: typing.Union[bool, collections.abc.Sequence[bool]] = False, null_placement: str = 'at_end', keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, indices_cache_file_names: typing.Optional[dict[str, typing.Optional[str]]] = None, writer_batch_size: typing.Optional[int] = 1000)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1151)

**参数：**

column_names (`Union[str, Sequence[str]]`) ：排序依据的列名称。反向（`Union[bool, Sequence[bool]]`，默认为`False`）：如果`True`，则按降序而不是升序排序。如果提供单个布尔值，则该值将应用于所有列名称的排序。否则，必须提供与 column_names 具有相同长度和顺序的布尔列表。

null_placement（`str`，默认为`at_end`）：如果`at_start`或`first`，则将`None`值放在开头；如果`at_end`或`last`，则将`None`值放在末尾

keep_in_memory (`bool`，默认为`False`)：将排序后的索引保留在内存中，而不是将其写入缓存文件。

load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储排序索引的缓存文件，则使用它而不是重新计算。

index_cache_file_names（`[Dict[str, str]]`，*可选*，默认为`None`）：提供缓存文件的路径名称。它用于存储索引映射而不是自动生成的缓存文件名。您必须为数据集字典中的每个数据集提供一个`cache_file_name`。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。较高的值提供较小的缓存文件，较低的值消耗较少的临时内存。创建根据单列或多列排序的新数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset('cornell-movie-review-data/rotten_tomatoes')
>>> ds['train']['label'][:10]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
>>> sorted_ds = ds.sort('label')
>>> sorted_ds['train']['label'][:10]
[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
>>> another_sorted_ds = ds.sort(['label', 'text'], reverse=[True, False])
>>> another_sorted_ds['train']['label'][:10]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
```

#### 洗牌[[datasets.DatasetDict.shuffle]]

```python
shuffle(seeds: typing.Union[int, dict[str, typing.Optional[int]], NoneType] = None, seed: typing.Optional[int] = None, generators: typing.Optional[dict[str, numpy.random._generator.Generator]] = None, keep_in_memory: bool = False, load_from_cache_file: typing.Optional[bool] = None, indices_cache_file_names: typing.Optional[dict[str, typing.Optional[str]]] = None, writer_batch_size: typing.Optional[int] = 1000)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1218)

**参数：**

种子（`Dict[str, int]`或`int`，*可选*）：如果`generator=None`，则用于初始化默认BitGenerator的种子。如果`None`，那么将从操作系统中提取新鲜的、不可预测的熵。如果传递了`int`或`array_like[ints]`，那么它将被传递到SeedSequence以派生初始BitGenerator状态。您可以在数据集字典中为每个数据集提供一个`seed`。

种子（`int`，*可选*）：如果`generator=None`，则用于初始化默认 BitGenerator 的种子。种子的别名（如果两者都提供，则会引发 `ValueError`）。

生成器 (`Dict[str, *optional*, np.random.Generator]`) ：Numpy 随机生成器，用于计算数据集行的排列。如果`generator=None`（默认），则使用`np.random.default_rng`（NumPy 的默认 BitGenerator (PCG64)）。您必须为数据集字典中的每个数据集提供一个 `generator`。

keep_in_memory (`bool`，默认为`False`)：将数据集保留在内存中，而不是将其写入缓存文件。load_from_cache_file（`Optional[bool]`，如果启用缓存，则默认为`True`）：如果可以识别存储`function`中当前计算的缓存文件，则使用它而不是重新计算。

index_cache_file_names (`Dict[str, str]`, *可选*) ：提供缓存文件的路径名称。它用于存储索引映射而不是自动生成的缓存文件名。您必须为数据集字典中的每个数据集提供一个 `cache_file_name`。

writer_batch_size（`int`，默认为`1000`）：缓存文件写入器每次写入操作的行数。该值是处理期间的内存使用量和处理速度之间的良好权衡。较高的值使处理执行更少的查找，较低的值在运行`map`时消耗更少的临时内存。

创建一个新的数据集，其中的行已打乱。

该转换适用于数据集字典的所有数据集。

目前洗牌使用 numpy 随机生成器。
您可以提供要使用的 NumPy BitGenerator，或提供种子来启动 NumPy 的默认随机生成器 (PCG64)。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds["train"]["label"][:10]
[1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

# set a seed
>>> shuffled_ds = ds.shuffle(seed=42)
>>> shuffled_ds["train"]["label"][:10]
[0, 1, 0, 1, 0, 0, 0, 0, 0, 0]
```

#### set_format[[datasets.DatasetDict.set_format]]

```python
set_format(type: typing.Optional[str] = None, columns: typing.Optional[list] = None, output_all_columns: bool = False, **format_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L571)

**参数：**type (`str`, *可选*) : 在 `[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']` 中选择的任一输出类型。 `None` 表示 `__getitem__` 返回 python 对象（默认）。

columns (`list[str]`，*可选*)：要在输出中格式化的列。 `None` 表示 `__getitem__` 返回所有列（默认）。

output_all_columns (`bool`，默认为 False) ：在输出中保留未格式化的列（作为 python 对象），

- ****format_kwargs** （附加关键字参数）：传递给转换函数的关键字参数，如 `np.array`、`torch.tensor` 或 `tensorflow.ragged.constant`。

设置`__getitem__`返回格式（类型和列）。
为数据集字典中的每个数据集设置格式。

拨打`set_format`后可以拨打`map`。由于`map`可能会添加新列，那么格式化列的列表
得到更新。在这种情况下，如果您在数据集上应用`map`来添加新列，则该列将被格式化：

`new formatted columns = (all columns - previously unformatted columns)`

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x["text"], truncation=True, padding=True), batched=True)
>>> ds.set_format(type="numpy", columns=['input_ids', 'token_type_ids', 'attention_mask', 'label'])
>>> ds["train"].format
{'columns': ['input_ids', 'token_type_ids', 'attention_mask', 'label'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': 'numpy'}
```

#### Reset_format[[datasets.DatasetDict.reset_format]]

```python
reset_format()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L622)

重置 `__getitem__` 返回格式为 python 对象和所有列。
该转换适用于数据集字典的所有数据集。

与`self.set_format()`相同

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x["text"], truncation=True, padding=True), batched=True)
>>> ds.set_format(type="numpy", columns=['input_ids', 'token_type_ids', 'attention_mask', 'label'])
>>> ds["train"].format
{'columns': ['input_ids', 'token_type_ids', 'attention_mask', 'label'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': 'numpy'}
>>> ds.reset_format()
>>> ds["train"].format
{'columns': ['text', 'label', 'input_ids', 'token_type_ids', 'attention_mask'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': None}
```

#### formatted_as[[datasets.DatasetDict.formatted_as]]

```python
formatted_as(type: typing.Optional[str] = None, columns: typing.Optional[list] = None, output_all_columns: bool = False, **format_kwargs)
```[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L531)

**参数：**

type（`str`，*可选*）：在`[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']`中选择的任一输出类型。 `None` 表示 `__getitem__` 返回 python 对象（默认）。

columns (`list[str]`，*可选*)：要在输出中格式化的列。 `None` 表示 `__getitem__` 返回所有列（默认）。

output_all_columns（`bool`，默认为 False）：在输出中也保留未格式化的列（作为 python 对象）。

- ****format_kwargs** （附加关键字参数）：传递给转换函数的关键字参数，如 `np.array`、`torch.tensor` 或 `tensorflow.ragged.constant`。

用于 `with` 语句。设置`__getitem__`返回格式（类型和列）。
该转换适用于数据集字典的所有数据集。

#### with_format[[datasets.DatasetDict.with_format]]

```python
with_format(type: typing.Optional[str] = None, columns: typing.Optional[list] = None, output_all_columns: bool = False, **format_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L683)

**参数：**

type (`str`, *可选*) : 在 `[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']` 中选择的任一输出类型。 `None` 表示 `__getitem__` 返回 python 对象（默认）。

columns (`list[str]`，*可选*)：要在输出中格式化的列。 `None` 表示 `__getitem__` 返回所有列（默认）。

output_all_columns（`bool`，默认为`False`）：在输出中也保留未格式化的列（作为Python对象）。- ****format_kwargs** （附加关键字参数）：传递给转换函数的关键字参数，如 `np.array`、`torch.tensor` 或 `tensorflow.ragged.constant`。

设置`__getitem__`返回格式（类型和列）。数据格式是即时应用的。
格式 `type`（例如“numpy”）用于在使用 `__getitem__` 时格式化批次。
为数据集字典中的每个数据集设置格式。

还可以使用 [with_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_transform) 使用自定义转换进行格式化。

与 [set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.set_format) 相反，`with_format` 返回一个新的 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict) 对象以及新的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象。

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding=True), batched=True)
>>> ds["train"].format
{'columns': ['text', 'label', 'input_ids', 'token_type_ids', 'attention_mask'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': None}
>>> ds = ds.with_format("torch")
>>> ds["train"].format
{'columns': ['text', 'label', 'input_ids', 'token_type_ids', 'attention_mask'],
 'format_kwargs': {},
 'output_all_columns': False,
 'type': 'torch'}
>>> ds["train"][0]
{'text': 'compassionately explores the seemingly irreconcilable situation between conservative christian parents and their estranged gay and lesbian children .',
 'label': tensor(1),
 'input_ids': tensor([  101, 18027, 16310, 16001,  1103,  9321,   178, 11604,  7235,  6617,
        1742,  2165,  2820,  1206,  6588, 22572, 12937,  1811,  2153,  1105,
        1147, 12890, 19587,  6463,  1105, 15026,  1482,   119,   102,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0]),
 'token_type_ids': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
 'attention_mask': tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])}
```

#### with_transform[[datasets.DatasetDict.with_transform]]

```python
with_transform(transform: typing.Optional[typing.Callable], columns: typing.Optional[list] = None, output_all_columns: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L760)

**参数：**

变换（`Callable`，*可选*）：用户定义的格式转换，替换[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)定义的格式。格式化函数是一个可调用函数，它将批处理（作为字典）作为输入并返回批处理。该函数在返回 `__getitem__` 中的对象之前应用。

columns (`list[str]`，*可选*)：要在输出中格式化的列。如果指定，则转换的输入批次仅包含这些列。output_all_columns（`bool`，默认为 False）：在输出中也保留未格式化的列（作为 python 对象）。如果设置为 `True`，则其他未格式化的列将与转换的输出一起保留。

使用此转换设置 `__getitem__` 返回格式。当调用 `__getitem__` 时，转换会即时应用于批次。
为数据集字典中的每个数据集设置变换

与[set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format)一样，可以使用[reset_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.reset_format)重置。

与 `set_transform()` 相反，`with_transform` 返回一个新的 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict) 对象以及新的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象。

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> def encode(example):
...     return tokenizer(example['text'], truncation=True, padding=True, return_tensors="pt")
>>> ds = ds.with_transform(encode)
>>> ds["train"][0]
{'attention_mask': tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
 1, 1, 1, 1, 1, 1, 1, 1, 1]),
 'input_ids': tensor([  101,  1103,  2067,  1110, 17348,  1106,  1129,  1103,  6880,  1432,
        112,   188,  1207,   107, 14255,  1389,   107,  1105,  1115,  1119,
        112,   188,  1280,  1106,  1294,   170, 24194,  1256,  3407,  1190,
        170, 11791,  5253,   188,  1732,  7200, 10947, 12606,  2895,   117,
        179,  7766,   118,   172, 15554,  1181,  3498,  6961,  3263,  1137,
        188,  1566,  7912, 14516,  6997,   119,   102]),
 'token_type_ids': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0])}
```

#### 展平[[datasets.DatasetDict.flatten]]

```python
flatten(max_depth = 16)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L193)

展平每个分割的 Apache Arrow Table（嵌套特征展平）。
具有结构类型的每一列都被展平为每个结构字段一列。
其他列保持不变。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("rajpurkar/squad")
>>> ds["train"].features
{'id': Value('string'),
 'title': Value('string'),
 'context': Value('string'),
 'question': Value('string'),
 'answers.text': List(Value('string')),
 'answers.answer_start': List(Value('int32'))}
>>> ds.flatten()
DatasetDict({
    train: Dataset({
        features: ['id', 'title', 'context', 'question', 'answers.text', 'answers.answer_start'],
        num_rows: 87599
    })
    validation: Dataset({
        features: ['id', 'title', 'context', 'question', 'answers.text', 'answers.answer_start'],
        num_rows: 10570
    })
})
```

####cast[[datasets.DatasetDict.cast]]

```python
cast(features: Features)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L274)

**参数：**features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)) ：将数据集投射到的新功能。要素中字段的名称和顺序必须与当前列名称匹配。数据的类型还必须可以从一种类型转换为另一种类型。对于重要的转换，例如`string` <-> `ClassLabel` 您应该使用[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.map) 来更新数据集。

将数据集转换为一组新的特征。
该转换适用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset, ClassLabel, Value
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds["train"].features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> new_features = ds["train"].features.copy()
>>> new_features['label'] = ClassLabel(names=['bad', 'good'])
>>> new_features['text'] = Value('large_string')
>>> ds = ds.cast(new_features)
>>> ds["train"].features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('large_string')}
```

####cast_column[[datasets.DatasetDict.cast_column]]

```python
cast_column(column: str, feature)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L306)

**参数：**

列 (`str`) ：列名称。

特征（`Feature`）：目标特征。

**退货：**

[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

将列转换为特征以进行解码。

示例：

```py
>>> from datasets import load_dataset, ClassLabel
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds["train"].features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> ds = ds.cast_column('label', ClassLabel(names=['bad', 'good']))
>>> ds["train"].features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('string')}
```

#### 删除列[[datasets.DatasetDict.remove_columns]]

```python
remove_columns(column_names: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L335)

**参数：**

column_names (`Union[str, list[str]]`) ：要删除的列的名称。

**返回：** [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

没有要删除的列的数据集对象的副本。

从数据集中的每个拆分中删除一列或多列
以及与列相关的特征。

该转换应用于数据集字典的所有分割。您还可以使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.map) 和 `remove_columns` 删除列，但目前的方法
不复制剩余列的数据，因此速度更快。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds = ds.remove_columns("label")
DatasetDict({
    train: Dataset({
        features: ['text'],
        num_rows: 8530
    })
    validation: Dataset({
        features: ['text'],
        num_rows: 1066
    })
    test: Dataset({
        features: ['text'],
        num_rows: 1066
    })
})
```

#### rename_column[[datasets.DatasetDict.rename_column]]

```python
rename_column(original_column_name: str, new_column_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L377)

**参数：**

Original_column_name (`str`) ：要重命名的列的名称。

new_column_name (`str`) ：列的新名称。

重命名数据集中的列，并将与原始列关联的要素移动到新列名称下。
该转换适用于数据集字典的所有数据集。

您还可以使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.map) 和 `remove_columns` 重命名列，但现在的方法是：
- 负责将原始特征移动到新的列名称下。
- 不将数据复制到新的数据集，因此速度更快。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds = ds.rename_column("label", "label_new")
DatasetDict({
    train: Dataset({
        features: ['text', 'label_new'],
        num_rows: 8530
    })
    validation: Dataset({
        features: ['text', 'label_new'],
        num_rows: 1066
    })
    test: Dataset({
        features: ['text', 'label_new'],
        num_rows: 1066
    })
})
```

#### rename_columns[[datasets.DatasetDict.rename_columns]]

```python
rename_columns(column_mapping: dict)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L425)

**参数：**

column_mapping (`Dict[str, str]`) ：要重命名为其新名称的列的映射。

**退货：** [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

具有重命名列的数据集的副本。重命名数据集中的几列，并将与原始列关联的特征移到下面
新的列名称。
该转换适用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.rename_columns({'text': 'text_new', 'label': 'label_new'})
DatasetDict({
    train: Dataset({
        features: ['text_new', 'label_new'],
        num_rows: 8530
    })
    validation: Dataset({
        features: ['text_new', 'label_new'],
        num_rows: 1066
    })
    test: Dataset({
        features: ['text_new', 'label_new'],
        num_rows: 1066
    })
})
```

#### select_columns[[datasets.DatasetDict.select_columns]]

```python
select_columns(column_names: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L463)

**参数：**

column_names (`Union[str, list[str]]`) ：要保留的列的名称。

从数据集中的每个分割中选择一列或多列，然后
与列相关的特征。

转换应用于数据集的所有分割
字典。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
>>> ds.select_columns("text")
DatasetDict({
    train: Dataset({
        features: ['text'],
        num_rows: 8530
    })
    validation: Dataset({
        features: ['text'],
        num_rows: 1066
    })
    test: Dataset({
        features: ['text'],
        num_rows: 1066
    })
})
```

#### class_encode_column[[datasets.DatasetDict.class_encode_column]]

```python
class_encode_column(column: str, include_nulls: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L499)

**参数：**

column (`str`) ：要投射的列的名称。

include_nulls (`bool`, 默认为`False`) ：是否在类标签中包含空值。如果`True`，则空值将被编码为`"None"`类标签。  

将给定列转换为 [ClassLabel](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.ClassLabel) 并更新表。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("google/boolq")
>>> ds["train"].features
{'answer': Value('bool'),
 'passage': Value('string'),
 'question': Value('string')}
>>> ds = ds.class_encode_column("answer")
>>> ds["train"].features
{'answer': ClassLabel(num_classes=2, names=['False', 'True']),
 'passage': Value('string'),
 'question': Value('string')}
```

####push_to_hub[[datasets.DatasetDict.push_to_hub]]

```python
push_to_hub(repo_id: str, config_name: str = 'default', set_default: typing.Optional[bool] = None, data_dir: typing.Optional[str] = None, commit_message: typing.Optional[str] = None, commit_description: typing.Optional[str] = None, private: typing.Optional[bool] = None, token: typing.Optional[str] = None, revision: typing.Optional[str] = None, create_pr: typing.Optional[bool] = False, max_shard_size: typing.Union[str, int, NoneType] = None, num_shards: typing.Optional[dict[str, int]] = None, embed_external_files: bool = True, num_proc: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1623)

**参数：**repo_id (`str`) ：要推送到的存储库的 ID，格式如下：`<user>/<dataset_name>` 或 `<org>/<dataset_name>`。还接受 `<dataset_name>`，它将默认为登录用户的命名空间。  它也可以是桶内的位置，例如`buckets/<user_or_org>/<bucket_name>/...`

config_name (`str`) ：数据集的配置名称。默认为“默认”。

set_default (`bool`, *可选*) : 是否将此配置设置为默认配置。否则，默认配置是名为“default”的配置。

data_dir (`str`, *可选*) ：将包含上传的数据文件的目录名称。如果与“默认”不同，则默认为 `config_name`，否则为“数据”。  

commit_message (`str`, *可选*) ：推送时提交的消息。默认为`"Upload dataset"`。

commit_description (`str`, *可选*) ：将创建的提交的描述。此外，PR 的描述（如果创建了 PR）（`create_pr` 为 True）。  

private (`bool`, *可选*) ：是否将存储库设为私有。如果`None`（默认），则存储库将是公开的，除非组织默认为私有。如果存储库已存在，则忽略该值。令牌（`str`，*可选*）：Hugging Face Hub 的可选身份验证令牌。如果没有传递token，则默认使用`hf auth login`登录时本地保存的token。如果没有传递令牌且用户未登录，将引发错误。

revision (`str`, *可选*) : 将上传的文件推送到的分支。默认为 `"main"` 分支。  

create_pr (`bool`, *可选*, 默认为`False`) : 是否使用上传的文件创建PR或直接提交。  

max_shard_size（`int`或`str`，*可选*，默认为`"500MB"`）：要上传到集线器的数据集分片的最大大小。如果表示为字符串，则需要是数字后跟单位（如`"500MB"`或`"1GB"`）。

num_shards (`Dict[str, int]`, *可选*) ：要写入的分片数量。默认情况下，分片数量取决于`max_shard_size`。使用字典为每个 split 定义不同的 num_shards。  

embed_external_files (`bool`，默认为`True`)：是否在分片中嵌入文件字节。特别是，这将在推送类型字段之前执行以下操作： - [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 和 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 删除本地路径信息并将文件内容嵌入到 Parquet 文件中。num_proc (`int`，*可选*，默认为`None`)：准备和上传数据集时的进程数。如果数据集由许多要嵌入的样本或媒体文件组成，这会很有帮助。我使用“spawn”上下文来使用 hf_xet，这是一个用于快速上传到 HF 的 Rust 客户端。默认情况下禁用多处理。  

**退货：**

Huggingface_hub.CommitInfo

将 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict) 作为 Parquet 数据集推送到集线器。
[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict) 使用 HTTP 请求推送，不需要安装 git 或 git-lfs。

每个数据集拆分将独立推送。推送的数据集将保留原始拆分名称。

默认情况下，生成的 Parquet 文件是独立的：如果您的数据集包含 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 或 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio)
数据，Parquet 文件将存储图像或音频文件的字节。
您可以通过将 `embed_external_files` 设置为 False 来禁用此功能。

示例：

```python
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>")
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", private=True)
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", max_shard_size="1GB")
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", num_shards={"train": 1024, "test": 8})
```

如果您想向数据集添加新配置（或子集）（例如，如果数据集具有多个任务/版本/语言）：

```python
>>> english_dataset.push_to_hub("<organization>/<dataset_id>", "en")
>>> french_dataset.push_to_hub("<organization>/<dataset_id>", "fr")
>>> # later
>>> english_dataset = load_dataset("<organization>/<dataset_id>", "en")
>>> french_dataset = load_dataset("<organization>/<dataset_id>", "fr")
```

#### save_to_disk[[datasets.DatasetDict.save_to_disk]]

```python
save_to_disk(dataset_dict_path: typing.Union[str, bytes, os.PathLike], max_shard_size: typing.Union[str, int, NoneType] = None, num_shards: typing.Optional[dict[str, int]] = None, num_proc: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1301)

**参数：**dataset_dict_path (`path-like`) ：数据集字典将保存到的数据集字典目录的路径（例如`dataset/train`）或远程URI（例如`s3://my-bucket/dataset/train`）。

max_shard_size（`int`或`str`，*可选*，默认为`"500MB"`）：要保存到文件系统的数据集分片的最大大小。如果表示为字符串，则需要是数字后跟单位（如`"50MB"`）。

num_shards (`Dict[str, int]`, *可选*) ：要写入的分片数量。默认情况下，分片数量取决于`max_shard_size`和`num_proc`。您需要提供数据集字典中每个数据集的分片数量。使用字典为每个 split 定义不同的 num_shards。  

num_proc (`int`, *可选*, 默认`None`) : 本地下载和生成数据集时的进程数。默认情况下禁用多处理。  

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

使用 `fsspec.spec.AbstractFileSystem` 将数据集字典保存到文件系统。

对于 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)、[Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 和 [Video](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Video) 数据：

所有图像（）、音频（）和视频（）数据都存储在箭头文件中。
如果要存储路径或网址，请使用 Value("string") 类型。

示例：

```python
>>> dataset_dict.save_to_disk("path/to/dataset/directory")
>>> dataset_dict.save_to_disk("path/to/dataset/directory", max_shard_size="1GB")
>>> dataset_dict.save_to_disk("path/to/dataset/directory", num_shards={"train": 1024, "test": 8})
```#### load_from_disk[[datasets.DatasetDict.load_from_disk]]

```python
load_from_disk(dataset_dict_path: typing.Union[str, bytes, os.PathLike], keep_in_memory: typing.Optional[bool] = None, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1375)

**参数：**

dataset_dict_path (`path-like`) ：将从中加载数据集字典的数据集字典目录的路径（例如`"dataset/train"`）或远程URI（例如`"s3//my-bucket/dataset/train"`）。

keep_in_memory (`bool`, 默认为`None`) ：是否将数据集复制到内存中。如果`None`，则数据集不会复制到内存中，除非通过将`datasets.config.IN_MEMORY_MAX_SIZE`设置为非零来显式启用。请参阅[improve performance](../cache#improve-performance)部分了解更多详细信息。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

**退货：**

[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

使用 `fsspec.spec.AbstractFileSystem` 从文件系统加载之前使用 `save_to_disk` 保存的数据集。

示例：

```py
>>> ds = load_from_disk('path/to/dataset/directory')
```

#### from_csv[[datasets.DatasetDict.from_csv]]

```python
from_csv(path_or_paths: dict, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1435)

**参数：**

path_or_paths（类似路径的`dict`）：CSV 文件的路径。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

cache_dir (str, *可选*, 默认为 `"~/.cache/huggingface/datasets"`) : 缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

- ****kwargs**（附加关键字参数）：要传递给`pandas.read_csv`的关键字参数。

**退货：**[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

从 CSV 文件创建 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)。

示例：

```py
>>> from datasets import DatasetDict
>>> ds = DatasetDict.from_csv({'train': 'path/to/dataset.csv'})
```

#### from_json[[datasets.DatasetDict.from_json]]

```python
from_json(path_or_paths: dict, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1478)

**参数：**

path_or_paths（`path-like`或`path-like`列表）：JSON行文件的路径。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

cache_dir (str, *可选*, 默认为 `"~/.cache/huggingface/datasets"`) : 缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

- ****kwargs**（附加关键字参数）：要传递给`JsonConfig`的关键字参数。

**退货：**

[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

从 JSON Lines 文件创建 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)。

示例：

```py
>>> from datasets import DatasetDict
>>> ds = DatasetDict.from_json({'train': 'path/to/dataset.json'})
```

#### from_parquet[[datasets.DatasetDict.from_parquet]]

```python
from_parquet(path_or_paths: dict, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, columns: typing.Optional[list[str]] = None, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1521)

**参数：**

path_or_paths（类似路径的`dict`）：CSV 文件的路径。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)，*可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`)：缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

columns (`list[str]`, *可选*) ：如果不是`None`，则只会从文件中读取这些列。列名可以是嵌套字段的前缀，例如'a' 将选择 'a.b'、'a.c' 和 'a.d.e'。- ****kwargs**（附加关键字参数）：要传递给`ParquetConfig`的关键字参数。

**退货：**

[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

从 Parquet 文件创建 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)。

示例：

```py
>>> from datasets import DatasetDict
>>> ds = DatasetDict.from_parquet({'train': 'path/to/dataset/parquet'})
```

#### from_text[[datasets.DatasetDict.from_text]]

```python
from_text(path_or_paths: dict, features: typing.Optional[datasets.features.features.Features] = None, cache_dir: str = None, keep_in_memory: bool = False, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1570)

**参数：**

path_or_paths（类似路径的`dict`）：文本文件的路径。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

cache_dir (`str`，*可选*，默认为`"~/.cache/huggingface/datasets"`) ：缓存数据的目录。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

- ****kwargs**（附加关键字参数）：要传递给`TextConfig`的关键字参数。

**退货：**

[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

从文本文件创建[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)。

示例：

```py
>>> from datasets import DatasetDict
>>> ds = DatasetDict.from_text({'train': 'path/to/dataset.txt'})
```

## IterableDataset[[datasets.IterableDataset]]

基类[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)实现了由Python生成器支持的可迭代数据集。

#### datasets.IterableDataset[[datasets.IterableDataset]]

```python
datasets.IterableDataset(ex_iterable: _BaseExamplesIterable, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, formatting: typing.Optional[datasets.iterable_dataset.FormattingConfig] = None, distributed: typing.Optional[datasets.iterable_dataset.DistributedConfig] = None, token_per_repo_id: typing.Optional[dict[str, typing.Union[str, bool, NoneType]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L2690)

由可迭代支持的数据集。

#### from_file[[datasets.IterableDataset.from_file]]

```python
from_file(filename: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3188)

**参数：**

filename (`str`) ：数据集的文件名。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从文件名处的 Arrow 表实例化 IterableDataset。#### from_pandas[[datasets.IterableDataset.from_pandas]]

```python
from_pandas(df: DataFrame, features: typing.Optional[datasets.features.features.Features] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, preserve_index: typing.Optional[bool] = None, num_shards: typing.Optional[int] = 1)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3204)

**参数：**

df (`pandas.DataFrame`) ：包含数据集的数据框。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。

keep_index (`bool`, *可选*) ：是否将索引存储为结果数据集中的附加列。默认值 `None` 会将索引存储为列，`RangeIndex` 除外，它仅存储为元数据。使用`preserve_index=True`强制将其存储为列。

num_shards（`int`，默认为`1`）：实例化可迭代数据集时要定义的分片数量。这对于能够正确洗牌的大数据集特别有用，并且还可以使用 PyTorch DataLoader 或在分布式设置中实现快速并行加载。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

将 `pandas.DataFrame` 转换为 `pyarrow.Table` 以创建 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。生成的箭头表中的列类型是从 `pandas.Series` 的 dtypes 推断出来的
数据框。对于非对象 Series，NumPy dtype 将转换为其等效的 Arrow。在
`object`的情况，我们需要通过查看本系列中的Python对象来猜测数据类型。

请注意，`object` dtype 的系列没有携带足够的信息来始终导致有意义的箭头
类型。在我们无法推断类型的情况下，例如因为 DataFrame 的长度为 0 或仅是 Series
包含`None/nan`对象，类型设置为`null`。可以通过构造显式的方法来避免这种行为
功能并将其传递给此函数。

重要提示：使用 from_pandas() 创建的数据集位于内存中。
这将来可能会改变，但与此同时，如果您
想要减少内存使用，您应该将其写入磁盘
并使用例如重新加载to_parquet / from_parquet。

示例：

```py
>>> ds = IterableDataset.from_pandas(df)
```

#### from_dict[[datasets.IterableDataset.from_dict]]

```python
from_dict(mapping: dict, features: typing.Optional[datasets.features.features.Features] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, num_shards: typing.Optional[int] = 1)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3316)

**参数：**

映射（`Mapping`）：将字符串映射到数组或Python列表。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。info (`DatasetInfo`, *可选*) ：数据集信息，如描述、引用等。

split (`NamedSplit`, *可选*) ：数据集拆分的名称。

num_shards（`int`，默认为`1`）：实例化可迭代数据集时要定义的分片数量。这对于能够正确洗牌的大数据集特别有用，并且还可以使用 PyTorch DataLoader 或在分布式设置中实现快速并行加载。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

将 `dict` 转换为 `pyarrow.Table` 以创建 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。

重要提示：使用 from_dict() 创建的数据集位于内存中。
这将来可能会改变，但与此同时，如果您
想要减少内存使用量，您应该将其写回到磁盘上
并使用例如重新加载to_parquet / from_parquet。

#### from_list[[datasets.IterableDataset.from_list]]

```python
from_list(mapping: list, features: typing.Optional[datasets.features.features.Features] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, split: typing.Optional[datasets.splits.NamedSplit] = None, num_shards: typing.Optional[int] = 1)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3353)

**参数：**

映射 (`List[dict]`) ：字符串到行值的映射列表。

features (`Features`，可选)：数据集特征。

info (`DatasetInfo`，可选)：数据集信息，如描述、引用等。

split (`NamedSplit`，可选)：数据集拆分的名称。num_shards（`int`，默认为`1`）：实例化可迭代数据集时要定义的分片数量。这对于能够正确洗牌的大数据集特别有用，并且还可以使用 PyTorch DataLoader 或在分布式设置中实现快速并行加载。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

将字典列表转换为 `pyarrow.Table` 以创建 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)`。

请注意，第一个条目的键将用于确定数据集列，
无论传递给功能的是什么。

重要提示：使用 from_list() 创建的数据集位于内存中。
这将来可能会改变，但与此同时，如果您
想要减少内存使用量，您应该将其写回到磁盘上
并使用例如重新加载from_parquet / to_parquet。

#### from_generator[[datasets.IterableDataset.from_generator]]

```python
from_generator(generator: typing.Callable, features: typing.Optional[datasets.features.features.Features] = None, gen_kwargs: typing.Optional[dict] = None, split: NamedSplit = NamedSplit('train'))
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3090)

**参数：**

生成器（`Callable`）：`yields`示例的生成器函数。

features (`Features`, *可选*)：数据集特征。gen_kwargs(`dict`, *可选*) ：要传递给 `generator` 可调用的关键字参数。您可以通过传递`gen_kwargs`中的分片列表来定义分片的可迭代数据集。这可用于改进洗牌以及使用多个工作人员迭代数据集时。

split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit)，默认为`Split.TRAIN`) ：要分配给数据集的拆分名称。  

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从生成器创建可迭代数据集。

示例：

```py
>>> def gen():
...     yield {"text": "Good", "label": 0}
...     yield {"text": "Bad", "label": 1}
...
>>> ds = IterableDataset.from_generator(gen)
```

```py
>>> def gen(shards):
...     for shard in shards:
...         with open(shard) as f:
...             for line in f:
...                 yield {"line": line}
...
>>> shards = [f"data{i}.txt" for i in range(32)]
>>> ds = IterableDataset.from_generator(gen, gen_kwargs={"shards": shards})
>>> ds = ds.shuffle(seed=42, buffer_size=10_000)  # shuffles the shards order + uses a shuffle buffer
>>> from torch.utils.data import DataLoader
>>> dataloader = DataLoader(ds.with_format("torch"), num_workers=4)  # give each worker a subset of 32/4=8 shards
```

####remove_columns[[datasets.IterableDataset.remove_columns]]

```python
remove_columns(column_names: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4343)

**参数：**

column_names (`Union[str, List[str]]`) ：要删除的列的名称。

**退货：** `IterableDataset`

没有要删除的列的数据集对象的副本。

删除数据集中的一列或多列以及与其关联的特征。
当迭代数据集时，删除是在示例中即时完成的。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> next(iter(ds))
{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .', 'label': 1}
>>> ds = ds.remove_columns("label")
>>> next(iter(ds))
{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

#### select_columns[[datasets.IterableDataset.select_columns]]

```python
select_columns(column_names: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4378)

**参数：**

column_names (`Union[str, List[str]]`) ：要选择的列的名称。

**退货：** `IterableDataset`

具有选定列的数据集对象的副本。选择数据集中的一列或多列以及特征
与他们相关。选择是在示例中即时完成的
迭代数据集时。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> next(iter(ds))
{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .', 'label': 1}
>>> ds = ds.select_columns("text")
>>> next(iter(ds))
{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

####cast_column[[datasets.IterableDataset.cast_column]]

```python
cast_column(column: str, feature: typing.Union[dict, list, tuple, datasets.features.features.Value, datasets.features.features.ClassLabel, datasets.features.translation.Translation, datasets.features.translation.TranslationVariableLanguages, datasets.features.features.LargeList, datasets.features.features.List, datasets.features.features.Array2D, datasets.features.features.Array3D, datasets.features.features.Array4D, datasets.features.features.Array5D, datasets.features.audio.Audio, datasets.features.image.Image, datasets.features.mesh.Mesh, datasets.features.video.Video, datasets.features.pdf.Pdf, datasets.features.nifti.Nifti, datasets.features.bio_sequence.BioSequence, datasets.features.bio_structure.BioStructure])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4428)

**参数：**

列 (`str`) ：列名称。

特征（`Feature`）：目标特征。

**退货：** `IterableDataset`

将列转换为特征以进行解码。

示例：

```py
>>> from datasets import load_dataset, Audio
>>> ds = load_dataset("PolyAI/minds14", name="en-US", split="train", streaming=True)
>>> ds.features
{'audio': Audio(sampling_rate=8000, mono=True, decode=True, id=None),
 'english_transcription': Value('string'),
 'intent_class': ClassLabel(num_classes=14, names=['abroad', 'address', 'app_error', 'atm_limit', 'balance', 'business_loan',  'card_issues', 'cash_deposit', 'direct_debit', 'freeze', 'high_value_payment', 'joint_account', 'latest_transactions', 'pay_bill']),
 'lang_id': ClassLabel(num_classes=14, names=['cs-CZ', 'de-DE', 'en-AU', 'en-GB', 'en-US', 'es-ES', 'fr-FR', 'it-IT', 'ko-KR',  'nl-NL', 'pl-PL', 'pt-PT', 'ru-RU', 'zh-CN']),
 'path': Value('string'),
 'transcription': Value('string')}
>>> ds = ds.cast_column("audio", Audio(sampling_rate=16000))
>>> ds.features
{'audio': Audio(sampling_rate=16000, mono=True, decode=True, id=None),
 'english_transcription': Value('string'),
 'intent_class': ClassLabel(num_classes=14, names=['abroad', 'address', 'app_error', 'atm_limit', 'balance', 'business_loan',  'card_issues', 'cash_deposit', 'direct_debit', 'freeze', 'high_value_payment', 'joint_account', 'latest_transactions', 'pay_bill']),
 'lang_id': ClassLabel(num_classes=14, names=['cs-CZ', 'de-DE', 'en-AU', 'en-GB', 'en-US', 'es-ES', 'fr-FR', 'it-IT', 'ko-KR',  'nl-NL', 'pl-PL', 'pt-PT', 'ru-RU', 'zh-CN']),
 'path': Value('string'),
 'transcription': Value('string')}
```

####cast[[datasets.IterableDataset.cast]]

```python
cast(features: Features)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4474)

**参数：**

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)) ：将数据集投射到的新功能。要素中的字段名称必须与当前列名称匹配。数据的类型还必须可以从一种类型转换为另一种类型。对于重要的转换，例如`string` <-> `ClassLabel` 您应该使用[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 来更新数据集。

**退货：** `IterableDataset`

具有投射特征的数据集的副本。

将数据集转换为一组新的特征。

示例：

```py
>>> from datasets import load_dataset, ClassLabel, Value
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> ds.features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> new_features = ds.features.copy()
>>> new_features["label"] = ClassLabel(names=["bad", "good"])
>>> new_features["text"] = Value("large_string")
>>> ds = ds.cast(new_features)
>>> ds.features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('large_string')}
```

#### 解码[[datasets.IterableDataset.decode]]

```python
decode(enable: bool = True, num_threads: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4520)

**参数：**

启用（`bool`，默认为`True`）：启用或禁用功能解码。num_threads (`int`，*可选*，默认为`None`)：启用多线程进行特征解码。请注意，在具有可解码功能的 HF 上传输数据集时，[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 默认情况下已经使用了一些线程。默认情况下，如果至少有一项功能需要解码，则`num_threads` 设置为 32，否则设置为 0。

**退货：** `IterableDataset`

具有投射特征的数据集的副本。

启用或禁用数据集功能对音频、图像、视频的解码。

启用后（默认），媒体类型将被解码：

* 音频 -> “数组”、“采样率”和“路径”的字典
* 图像 -> PIL.Image
* 视频 -> torchcodec.decoders.VideoDecoder可以使用 `num_threads` 启用多线程：然后在工作线程中读取和解码每个媒体文件
线程，以便连续示例的网络往返重叠。这对于加快速度特别有用
启用远程数据流，并且 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 在流远程数据集时已默认启用它
具有可解码功能（请参阅`HF_DATASETS_DECODE_NUM_THREADS`）。从本地磁盘读取的数据集为
使用`num_threads=0`进行流式传输，因为多线程可能比本地主线程中的解码速度慢
快速磁盘上的数据。由于示例是提前解码的，因此运行中的每个线程都可以在其中保留一个示例
内存：降低`num_threads`以使用更少的内存。

如果您想迭代媒体文件的路径或字节，禁用解码非常有用
而不实际解码其内容。要禁用解码，您可以使用`.decode(False)`，它
相当于使用所有音频、图像和视频类型调用 `.cast()` 或 `.cast_column()`
设置为`decode=False`。

示例：

禁用解码：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("sshh12/planet-textures", split="train", streaming=True)
>>> next(iter(ds))
{'image': <PIL.PngImagePlugin.PngImageFile image mode=RGB size=2048x1024>,
'text': 'A distant celestial object with an icy crust, displaying a light blue shade, covered with round pits and rugged terrains.'}
>>> ds = ds.decode(False)
>>> ds.features
{'image': Image(mode=None, decode=False, id=None),
'text': Value('string')}
>>> next(iter(ds))
{
  'image': {
    'path': 'hf://datasets/sshh12/planet-textures@69dc4cef7a5c4b2cfe387727ec8ea73d4bff7302/train/textures/0000.png',
    'bytes': None
  },
  'text': 'A distant celestial object with an icy crust, displaying a light blue shade, covered with round pits and rugged terrains.'
}
```

使用多线程加速流式传输：

```py
>>> import os
>>> from datasets import load_dataset
>>> from tqdm import tqdm
>>> ds = load_dataset("sshh12/planet-textures", split="train", streaming=True)
>>> # already threaded by default with 32 threads, but more threads can help going even faster
>>> ds = ds.decode(num_threads=64)
>>> for _ in tqdm(ds):  # 2 times faster !
...     ...
```

#### __iter__[[datasets.IterableDataset.__iter__]]

```python
__iter__()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3035)

#### iter[[datasets.IterableDataset.iter]]

```python
iter(batch_size: int, drop_last_batch: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3056)

**参数：**batch_size (`int`) ：每个批次的产量大小。

drop_last_batch (`bool`, 默认*False*) ：是否应删除小于batch_size的最后一个批次

迭代大小为 *batch_size* 的批次。

#### 映射[[数据集.IterableDataset.map]]

```python
map(function: typing.Optional[typing.Callable] = None, with_indices: bool = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, drop_last_batch: bool = False, remove_columns: typing.Union[str, list[str], NoneType] = None, features: typing.Optional[datasets.features.features.Features] = None, fn_kwargs: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3676)

**参数：**

function (`Callable`，*可选*，默认为`None`)：当您迭代数据集时，动态应用于示例的函数。它必须具有以下签名之一： - `function(example: Dict[str, Any]) -> Dict[str, Any]`（如果 `batched=False` 和 `with_indices=False`） - `function(example: Dict[str, Any], idx: int) -> Dict[str, Any]`（如果 `batched=False` 和 `with_indices=True`） - `function(batch: Dict[str, List]) -> Dict[str, List]`（如果 `batched=True` 和） `with_indices=False` - `function(batch: Dict[str, List], indices: List[int]) -> Dict[str, List]` 如果 `batched=True` 和 `with_indices=True` 对于高级用法，该函数还可以返回 `pyarrow.Table`。如果函数是异步的，那么`map`将并行运行你的函数。此外，如果您的函数没有返回任何内容（`None`），那么`map`将运行您的函数并返回不变的数据集。如果没有提供函数，则默认为恒等函数：`lambda x: x`。

with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx[, rank]): ...`。input_columns（`Optional[Union[str, List[str]]]`，默认为`None`）：要作为位置参数传递到`function`的列。如果`None`，映射到所有格式化列的字典将作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。

batch_size（`int`，*可选*，默认为`1000`）：如果`batched=True`，则每批提供给`function`的示例数。然后，`batch_size <= 0` 或 `batch_size == None` 将完整数据集作为单个批次提供给`function`。

drop_last_batch（`bool`，默认为`False`）：是否应删除小于batch_size的最后一个批次，而不是由函数处理。

remove_columns（`[List[str]]`，*可选*，默认为`None`）：在进行映射时删除选定的列。在使用 `function` 的输出更新示例之前，将删除列，即，如果 `function` 添加名称在 `remove_columns` 中的列，这些列将被保留。

features (`[Features]`，*可选*，默认为`None`)：结果数据集的特征类型。

fn_kwargs (`Dict`，*可选*，默认`None`)：要传递给`function`的关键字参数。将函数应用于可迭代数据集中的所有示例（单独或批量）并更新它们。
如果您的函数返回已存在的列，则会覆盖它。
当迭代数据集时，该函数会即时应用于示例。

您可以使用 `batched` 参数指定函数是否应进行批处理：

- 如果批处理为`False`，则该函数接受 1 个示例并应返回 1 个示例。
  一个例子是字典，例如`{"text": "Hello there !"}`。
- 如果 batched 为 `True` 且 `batch_size` 为 1，则该函数将一批包含 1 个示例的示例作为输入，并且可以返回包含 1 个或更多示例的批次。
  批次是一本字典，例如一批 1 个示例是 {"text": ["Hello there !"]}。
- 如果 batched 为 `True` 并且 `batch_size` 为 `n` > 1，则该函数将一批 `n` 示例作为输入，并且可以返回包含 `n` 示例或任意数量示例的批次。
  请注意，最后一批的示例可能少于 `n`。
  批次是一本字典，例如一批`n`示例是`{"text": ["Hello there !"] * n}`。如果函数是异步的，那么 `map` 将并行运行您的函数，最多可进行一千次模拟调用。
如果您想设置可以同时运行的最大操作数，建议在函数中使用`asyncio.Semaphore`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> def add_prefix(example):
...     example["text"] = "Review: " + example["text"]
...     return example
>>> ds = ds.map(add_prefix)
>>> list(ds.take(3))
[{'label': 1,
 'text': 'Review: the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'Review: the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'Review: effective but too-tepid biopic'}]
```

#### rename_column[[datasets.IterableDataset.rename_column]]

```python
rename_column(original_column_name: str, new_column_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4288)

**参数：**

Original_column_name (`str`) ：要重命名的列的名称。

new_column_name (`str`) ：列的新名称。

**退货：** `IterableDataset`

具有重命名列的数据集的副本。

重命名数据集中的列，并将与原始列关联的特征移动到新列下
名字。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> next(iter(ds))
{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
>>> ds = ds.rename_column("text", "movie_review")
>>> next(iter(ds))
{'label': 1,
 'movie_review': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

#### 过滤器[[datasets.IterableDataset.filter]]

```python
filter(function: typing.Optional[typing.Callable] = None, with_indices = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, fn_kwargs: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3858)

**参数：**

函数 (`Callable`) ：可使用以下签名之一调用： - `function(example: Dict[str, Any]) -> bool` if `with_indices=False, batched=False` - `function(example: Dict[str, Any], indices: int) -> bool` if `with_indices=True, batched=False` - `function(example: Dict[str, List]) -> List[bool]` if `with_indices=False, batched=True` - `function(example: Dict[str, List], indices: List[int]) -> List[bool]` if `with_indices=True, batched=True` 如果该函数是异步的，那么 `filter` 将并行运行您的函数。如果未提供函数，则默认为始终为 True 的函数：`lambda x: True`。with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx): ...`。

input_columns（`str`或`List[str]`，*可选*）：要作为位置参数传递到`function`的列。如果`None`，映射到所有格式化列的字典将作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。

batch_size（`int`，*可选*，默认`1000`）：如果`batched=True`，则提供给`function`的每批次示例数。

fn_kwargs (`Dict`，*可选*，默认`None`)：要传递给`function`的关键字参数。

对所有元素应用过滤函数，以便数据集仅包含根据过滤函数的示例。
当迭代数据集时，过滤是即时完成的。

如果函数是异步的，那么 `filter` 将并行运行您的函数，最多可进行一千次模拟调用（可配置）。
如果您想设置可以同时运行的最大操作数，建议在函数中使用`asyncio.Semaphore`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> ds = ds.filter(lambda x: x["label"] == 0)
>>> list(ds.take(3))
[{'label': 0, 'movie_review': 'simplistic , silly and tedious .'},
 {'label': 0,
 'movie_review': "it's so laddish and juvenile , only teenage boys could possibly find it funny ."},
 {'label': 0,
 'movie_review': 'exploitative and largely devoid of the depth or sophistication that would make watching such a graphic treatment of the crimes bearable .'}]
```

#### 洗牌[[datasets.IterableDataset.shuffle]]

```python
shuffle(seed = None, generator: typing.Optional[numpy.random._generator.Generator] = None, buffer_size: int = 1000, max_buffer_input_shards: int = 10)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3961)

**参数：**种子（`int`，*可选*，默认为`None`）：将用于洗牌数据集的随机种子。它用于从洗牌缓冲区中进行采样，也用于对数据分片进行洗牌。

生成器（`numpy.random.Generator`，*可选*）：Numpy 随机生成器，用于计算数据集行的排列。如果`generator=None`（默认），则使用`np.random.default_rng`（NumPy 的默认 BitGenerator (PCG64)）。

buffer_size (`int`，默认为`1000`)：缓冲区的大小。

max_buffer_input_shards（`int`，默认为`10`）：一次用于输入缓冲区的最大分片数量。

随机打乱该数据集的元素。

该数据集用 `buffer_size` 元素填充缓冲区，然后从该缓冲区中随机采样元素，
用新元素替换所选元素。为了完美的洗牌，缓冲区大小大于或
需要等于数据集的完整大小。

例如，如果您的数据集包含 10,000 个元素，但 `buffer_size` 设置为 1000，则 `shuffle` 将
最初仅从缓冲区中的前 1000 个元素中选择一个随机元素。一旦一个元素被
选择后，其在缓冲区中的空间将被下一个（即第 1,001 个）元素替换，
维护 1000 个元素的缓冲区。如果数据集由多个分片组成，则最多使用 `max_buffer_input_shards` 分片填充缓冲区
同时也会打乱分片的顺序。这极大地提高了洗牌的质量。
输入分片在每个节点和工作线程内交错，保留可用分片的数量
用于并行数据加载。

但是，如果使用 [skip()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.skip) 修复了顺序
或 [take()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.take) 则分片的顺序保持不变，并且只有一个分片
一个时间用于填充缓冲区。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> list(ds.take(3))
[{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .',
 'label': 1},
 {'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .',
 'label': 1},
 {'text': 'effective but too-tepid biopic', 'label': 1}]
>>> shuffled_ds = ds.shuffle(seed=42)
>>> list(shuffled_ds.take(3))
[{'text': "a sports movie with action that's exciting on the field and a story you care about off it .",
 'label': 1},
 {'text': 'at its best , the good girl is a refreshingly adult take on adultery . . .',
 'label': 1},
 {'text': "sam jones became a very lucky filmmaker the day wilco got dropped from their record label , proving that one man's ruin may be another's fortune .",
 'label': 1}]
>>> resharded_ds = ds.reshard()  # useful to shard Parquet datasets by row group instead of by file, improving shuffling quality on dataset with one or few files.
>>> shuffled_resharded_ds = resharded_ds.shuffle(seed=42)
>>> list(shuffled_resharded_ds.take(3))
[{'text': 'this mistaken-identity picture is so film-culture referential that the final product is a ghost .',
 'label': 0},
 {'text': 'woody allen used to ridicule movies like hollywood ending . now he makes them .',
 'label': 0},
 {'text': "not only is undercover brother as funny , if not more so , than both austin powers films , but it's also one of the smarter , savvier spoofs to come along in some time .",
 'label': 1}]
```

#### 批处理[[数据集.IterableDataset.batch]]

```python
batch(batch_size: typing.Optional[int] = None, by_column: typing.Union[str, list[str], NoneType] = None, drop_last_batch: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4657)

**参数：**

batch_size (`int`, 可选) : 每个批次中的样本数量。

by_column（`Union[str, list[str]`，可选）：用于将示例一起批处理的列。该列具有相同值的连续示例被分组为同一批次。如果您想按多列进行批处理，这也可以是列列表。如果按列批处理，则batch_size仅用于控制在累加期间分组或切片的批次的大小。  

drop_last_batch (`bool`, 默认为`False`) : 是否删除最后一个不完整的批次。

将数据集中的样本分组。

例子：固定批量大小：

```py
>>> ds = load_dataset("some_dataset", streaming=True, split="train")
>>> batched_ds = ds.batch(batch_size=32)
```

“my_column”具有相同值的连续样本批次：

```py
>>> ds = load_dataset("some_dataset", streaming=True, split="train")
>>> batched_ds = ds.batch(by_column="my_column")
```

#### 跳过[[数据集.IterableDataset.skip]]

```python
skip(n: int)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4058)

**参数：**

n (`int`) ：要跳过的元素数。

创建一个新的 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 并跳过第一个 `n` 元素。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> list(ds.take(3))
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'}]
>>> ds = ds.skip(1)
>>> list(ds.take(3))
[{'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'},
 {'label': 1,
 'text': 'if you sometimes like to go to the movies to have fun , wasabi is a good place to start .'}]
```

#### take[[datasets.IterableDataset.take]]

```python
take(n: int)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4144)

**参数：**

n (`int`) ：要获取的元素数量。

仅使用前一个 `n` 元素创建一个新的 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train", streaming=True)
>>> small_ds = ds.take(2)
>>> list(small_ds)
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'}]
```

#### 分片[[datasets.IterableDataset.shard]]

```python
shard(num_shards: int, index: int, contiguous: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4179)

**参数：**

num_shards (`int`) ：将数据集分割成多少个分片。

index (`int`) ：选择并返回哪个分片。

contigious ：（`bool`，默认为`True`）：是否为分片选择连续的索引块。

返回数据集中的第 `index`-n 个分片，并将其拆分为 `num_shards` 块。这是确定性的分片。 `dataset.shard(n, i)` 将数据集分割成连续的块，
因此在处理后可以轻松地将其连接在一起。如果 `dataset.num_shards % n == l`，则
第一个`l`数据集每个都有`(dataset.num_shards // n) + 1`分片，其余数据集有`(dataset.num_shards // n)`分片。
`datasets.concatenate_datasets([dset.shard(n, i) for i in range(n)])` 返回与原始顺序相同的数据集。
特别是，`dataset.shard(dataset.num_shards, i)`返回具有1个分片的数据集。

注意：n 应小于或等于数据集中的分片数量`dataset.num_shards`。

另一方面，`dataset.shard(n, i, contiguous=False)`包含索引模为`n = i`的数据集的所有分片。

请务必在使用任何随机化运算符（例如`shuffle`）之前进行分片。
最好在数据集管道的早期使用分片运算符。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("fancyzhx/amazon_polarity", split="train", streaming=True)
>>> ds
IterableDataset({
    features: ['label', 'title', 'content'],
    num_shards: 4
})
>>> ds.shard(num_shards=2, index=0)
IterableDataset({
    features: ['label', 'title', 'content'],
    num_shards: 2
})
```

#### reshard[[datasets.IterableDataset.reshard]]

```python
reshard()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4235)

如果可能的话，对数据集进行重新分片，即将当前分片进一步分割成更多分片。
这会增加分片数量，并且生成的数据集具有 num_shards >= previous_num_shards。
如果没有分片可以进一步分裂，则可能会发生平等。

重新分片机制取决于数据集文件格式：* Parquet：按行组而不是按文件分片
* Vortex：按连续块范围（每个块约 64MB 的文件数据）而不是按文件进行分片
* 其他：尚未实现（欢迎贡献！）

在使用任何随机化运算符（例如`shuffle`）之前，请务必重新分片/分片。
最好在数据集管道的早期使用分片运算符。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("fancyzhx/amazon_polarity", split="train", streaming=True)
>>> ds
IterableDataset({
    features: ['label', 'title', 'content'],
    num_shards: 4
})
>>> ds.reshard()
IterableDataset({
    features: ['label', 'title', 'content'],
    num_shards: 3600
})
```

#### 重复[[数据集.IterableDataset.repeat]]

```python
repeat(num_times: typing.Optional[int])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4100)

**参数：**

num_times (`int`) 或 (`None`) ：重复数据集的次数。如果`None`，数据集将无限重复。

创建一个新的 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)，重复基础数据集 `num_times` 次。

即使 `num_times` 为 `None`，空输入也会终止。注意：在repeat之后调用shuffle的效果很大程度上取决于缓冲区大小。
当 buffer_size 为 1 时，即使在打乱之后，在同一次迭代中也不会出现重复数据：
ds.repeat(n).shuffle(seed=42, buffer_size=1) 等价于 ds.shuffle(seed=42, buffer_size=1).repeat(n),
并且只在每次迭代中打乱分片顺序。
当缓冲区大小 >=（数据集中的样本数 * num_times）时，我们可以对重复数据进行完全洗牌，即我们可以观察到重复数据
相同的迭代。

示例：
```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> ds = ds.take(2).repeat(2)
>>> list(ds)
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'},
 {'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'}]
```

#### to_csv[[数据集.IterableDataset.to_csv]]

```python
to_csv(path_or_buf: typing.Union[str, bytes, os.PathLike, typing.BinaryIO], batch_size: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **to_csv_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4856)

**参数：**

path_or_buf（`PathLike`或`FileOrBuffer`）：文件路径（例如`file.csv`）、远程URI（例如`hf://datasets/username/my_dataset_name/data.csv`）或BinaryIO，数据集将以指定格式保存到其中。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为 `datasets.config.DEFAULT_MAX_BATCH_SIZE`。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。- ****to_csv_kwargs** （附加关键字参数）：传递给 pandas 的 [⟦T2052⟧](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_csv.html) 的参数。如果不指定，参数`index`默认为`False`。如果您想编写索引，请传递`index=True`，并通过传递`index_label`为索引列设置名称。

**返回：** `int`

写入的字符或字节数。

将数据集导出为 csv。

这会迭代数据集并将其完全加载到内存中，然后再写入。

示例：

```py
>>> ds.to_csv("path/to/dataset/directory")
```

#### to_pandas[[datasets.IterableDataset.to_pandas]]

```python
to_pandas(batch_size: typing.Optional[int] = None, batched: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4777)

**参数：**

batch_size (`int`, *可选*) ：如果`batched`为`True`，则批次的大小（行数）。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

batched (`bool`) ：设置为 `True` 返回一个生成器，该生成器以 `batch_size` 行的批次形式生成数据集。默认为`False`（返回整个数据集一次）。

**退货：**

`pandas.DataFrame` 或 `Iterator[pandas.DataFrame]`

以 `pandas.DataFrame` 形式返回数据集。还可以返回大型数据集的生成器。

示例：

```py
>>> ds.to_pandas()
```

#### to_dict[[datasets.IterableDataset.to_dict]]

```python
to_dict(batch_size: typing.Optional[int] = None, batched: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4737)

**参数：**

batch_size (`int`, *可选*) ：如果`batched`为`True`，则批次的大小（行数）。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

**退货：**`dict` 或 `Iterator[dict]`

以 Python 字典形式返回数据集。还可以返回大型数据集的生成器。

示例：

```py
>>> ds.to_dict()
```

#### to_json[[datasets.IterableDataset.to_json]]

```python
to_json(path_or_buf: typing.Union[str, bytes, os.PathLike, typing.BinaryIO], batch_size: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **to_json_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4899)

**参数：**

path_or_buf（`PathLike`或`FileOrBuffer`）：文件路径（例如`file.json`）、远程URI（例如`hf://datasets/username/my_dataset_name/data.json`）或BinaryIO，数据集将以指定格式保存到其中。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为 `datasets.config.DEFAULT_MAX_BATCH_SIZE`。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。

- ****to_json_kwargs** （附加关键字参数）：传递给 pandas 的 [⟦T2082⟧](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_json.html) 的参数。默认参数为 `lines=True` 和 `orient="records". The parameter `index` defaults to `False` if `orient` is `"split"` or `"table"`. If you would like to write the index, pass `index=True`。

**退货：** `int`

写入的字符或字节数。

将数据集导出为 JSON Line 或 JSON。

这会迭代数据集并将其完全加载到内存中，然后再写入。

默认输出格式为[JSON Lines](https://jsonlines.org/)。
要导出到 [JSON](https://www.json.org)，请传递 `lines=False` 参数和所需的 `orient`。

示例：

```py
>>> ds.to_json("path/to/dataset/directory/filename.jsonl")
```

```py
>>> num_shards = dataset.num_shards
>>> for index in range(num_shards):
...     shard = dataset.shard(index, num_shards)
...     shard.to_json(f"path/of/my/dataset/data-{index:05d}.jsonl")
```#### to_parquet[[datasets.IterableDataset.to_parquet]]

```python
to_parquet(path_or_buf: typing.Union[str, bytes, os.PathLike, typing.BinaryIO], batch_size: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **parquet_writer_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4995)

**参数：**

path_or_buf（`PathLike`或`FileOrBuffer`）：文件路径（例如`file.parquet`）、远程URI（例如`hf://datasets/username/my_dataset_name/data.parquet`）或BinaryIO，数据集将以指定格式保存到其中。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。

storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

- **parquet_writer_kwargs**（附加关键字参数）：传递给 PyArrow 的 `pyarrow.parquet.ParquetWriter` 的参数。

**退货：** `int`

写入的字符或字节数。

将数据集导出到 parquet

示例：

```py
>>> ds.to_parquet("path/to/dataset/directory")
```

```py
>>> num_shards = dataset.num_shards
>>> for index in range(num_shards):
...     shard = dataset.shard(index, num_shards)
...     shard.to_parquet(f"path/of/my/dataset/data-{index:05d}.parquet")
```

#### to_sql[[数据集.IterableDataset.to_sql]]

```python
to_sql(name: str, con: typing.Union[str, ForwardRef('sqlalchemy.engine.Connection'), ForwardRef('sqlalchemy.engine.Engine'), ForwardRef('sqlite3.Connection')], batch_size: typing.Optional[int] = None, **sql_writer_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L4953)

**参数：**

name (`str`) : SQL 表的名称。

con (`str` 或 `sqlite3.Connection` 或 `sqlalchemy.engine.Connection` 或 `sqlalchemy.engine.Connection`) ：用于写入数据库的 [URI string](https://docs.sqlalchemy.org/en/13/core/engines.html#database-urls) 或 SQLite3/SQLAlchemy 连接对象。

batch_size (`int`, *可选*) ：要加载到内存中并立即写入的批次的大小。默认为`datasets.config.DEFAULT_MAX_BATCH_SIZE`。- ****sql_writer_kwargs** （附加关键字参数）：传递给 pandas 的 [⟦T2109⟧](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_sql.html) 的参数。如果不指定，参数`index`默认为`False`。如果您想编写索引，请传递`index=True`，并通过传递`index_label`为索引列设置名称。

**返回：** `int`

写入的记录数。

将数据集导出到 SQL 数据库。

示例：

```py
>>> # con provided as a connection URI string
>>> ds.to_sql("data", "sqlite:///my_own_db.sql")
>>> # con provided as a sqlite3 connection object
>>> import sqlite3
>>> con = sqlite3.connect("my_own_db.sql")
>>> with con:
...     ds.to_sql("data", con)
```

#### push_to_hub[[datasets.IterableDataset.push_to_hub]]

```python
push_to_hub(repo_id: str, config_name: str = 'default', set_default: typing.Optional[bool] = None, split: typing.Optional[str] = None, data_dir: typing.Optional[str] = None, commit_message: typing.Optional[str] = None, commit_description: typing.Optional[str] = None, private: typing.Optional[bool] = None, token: typing.Optional[str] = None, revision: typing.Optional[str] = None, create_pr: typing.Optional[bool] = False, max_shard_size: typing.Union[str, int, NoneType] = None, num_shards: typing.Optional[int] = None, embed_external_files: bool = True, num_proc: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L5330)

**参数：**

repo_id (`str`) ：要推送到的存储库的 ID，格式如下：`<user>/<dataset_name>` 或 `<org>/<dataset_name>`。还接受 `<dataset_name>`，它将默认为登录用户的命名空间。  它也可以是桶内的位置，例如`buckets/<user_or_org>/<bucket_name>/...`

config_name（`str`，默认为“default”）：数据集的配置名称（或子集）。默认为“默认”。

set_default (`bool`, *可选*) : 是否将此配置设置为默认配置。否则，默认配置是名为“default”的配置。

split (`str`, *可选*) ：将赋予该数据集的拆分名称。默认为`self.split`。data_dir (`str`, *可选*) ：将包含上传的数据文件的目录名称。如果与“默认”不同，则默认为 `config_name`，否则为“数据”。

commit_message (`str`, *可选*) ：推送时提交的消息。默认为`"Upload dataset"`。

commit_description (`str`, *可选*) ：将创建的提交的描述。此外，PR 的描述（如果创建了 PR）（`create_pr` 为 True）。

private (`bool`, *可选*) ：是否将存储库设为私有。如果`None`（默认），则存储库将是公开的，除非组织默认为私有。如果存储库已存在，则忽略该值。

令牌（`str`，*可选*）：Hugging Face Hub 的可选身份验证令牌。如果没有传递token，则默认使用`hf auth login`登录时本地保存的token。如果没有传递令牌且用户未登录，将引发错误。

revision (`str`, *可选*) : 将上传的文件推送到的分支。默认为 `"main"` 分支。

create_pr (`bool`, *可选*, 默认为`False`) : 是否使用上传的文件创建PR或直接提交。max_shard_size（`int`或`str`，*可选*）：要上传到集线器的数据集分片的可选最大大小。如果表示为字符串，则需要是数字后跟单位（如`"5MB"`）。如果未提供，分片计数默认为此数据集的`.num_shards`。

num_shards (`int`, *可选*) ：要写入的分片数量。如果提供了`max_shard_size`而未提供`num_shards`，则分片数量根据`max_shard_size`进行估算。可以大于此数据集的 `.num_shards`：然后通过以循环方式将其示例写入多个输出分片，将每个输入分片分布到多个输出分片上。

embed_external_files（`bool`，默认为`True`）：是否在分片中嵌入文件字节。特别是，这将在推送类型字段之前执行以下操作： - [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 和 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)：删除本地路径信息并将文件内容嵌入到 Parquet 文件中。

num_proc (`int`，*可选*，默认为`None`)：准备和上传数据集时的进程数。如果数据集由许多样本和转换组成，这会很有帮助。我使用“spawn”上下文来使用 hf_xet，这是一个用于快速上传到 HF 的 Rust 客户端。默认情况下禁用多处理。

**退货：**Huggingface_hub.CommitInfo

将数据集作为 Parquet 数据集推送到中心。
数据集使用 HTTP 请求推送，不需要安装 git 或 git-lfs。

默认情况下，生成的 Parquet 文件是独立的。如果您的数据集包含 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)、[Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 或 [Video](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Video)
数据，Parquet 文件将存储图像或音频文件的字节。
您可以通过将 `embed_external_files` 设置为 `False` 来禁用此功能。

示例：

```python
>>> dataset.push_to_hub("<organization>/<dataset_id>")
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", private=True)
>>> dataset.push_to_hub("<organization>/<dataset_id>", max_shard_size="1GB")
>>> dataset.push_to_hub("<organization>/<dataset_id>", num_shards=1024)
```

如果您的数据集有多个分割（例如训练/验证/测试）：

```python
>>> train_dataset.push_to_hub("<organization>/<dataset_id>", split="train")
>>> val_dataset.push_to_hub("<organization>/<dataset_id>", split="validation")
>>> # later
>>> dataset = load_dataset("<organization>/<dataset_id>")
>>> train_dataset = dataset["train"]
>>> val_dataset = dataset["validation"]
```

如果您想向数据集添加新配置（或子集）（例如，如果数据集具有多个任务/版本/语言）：

```python
>>> english_dataset.push_to_hub("<organization>/<dataset_id>", "en")
>>> french_dataset.push_to_hub("<organization>/<dataset_id>", "fr")
>>> # later
>>> english_dataset = load_dataset("<organization>/<dataset_id>", "en")
>>> french_dataset = load_dataset("<organization>/<dataset_id>", "fr")
```

#### load_state_dict[[datasets.IterableDataset.load_state_dict]]

```python
load_state_dict(state_dict: dict)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L2800)

加载数据集的state_dict。
迭代将从保存状态时开始的下一个示例中重新开始。

恢复会准确返回保存检查点的位置，但以下两种情况除外：

1. 恢复时，shuffle 缓冲区中的示例会丢失，并且缓冲区会被新数据重新填充
2. `.with_format(arrow)`和批量`.map()`的组合可能会跳过一批。

示例：

```py
>>> from datasets import Dataset, concatenate_datasets
>>> ds = Dataset.from_dict({"a": range(6)}).to_iterable_dataset(num_shards=3)
>>> for idx, example in enumerate(ds):
...     print(example)
...     if idx == 2:
...         state_dict = ds.state_dict()
...         print("checkpoint")
...         break
>>> ds.load_state_dict(state_dict)
>>> print(f"restart from checkpoint")
>>> for example in ds:
...     print(example)
```

返回：
```
{'a': 0}
{'a': 1}
{'a': 2}
checkpoint
restart from checkpoint
{'a': 3}
{'a': 4}
{'a': 5}
```

```py
>>> from torchdata.stateful_dataloader import StatefulDataLoader
>>> ds = load_dataset("deepmind/code_contests", streaming=True, split="train")
>>> dataloader = StatefulDataLoader(ds, batch_size=32, num_workers=4)
>>> # checkpoint
>>> state_dict = dataloader.state_dict()  # uses ds.state_dict() under the hood
>>> # resume from checkpoint
>>> dataloader.load_state_dict(state_dict)  # uses ds.load_state_dict() under the hood
```

#### state_dict[[datasets.IterableDataset.state_dict]]```python
state_dict()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L2747)

**返回：** `dict`

获取数据集当前的state_dict。
它对应于它生成的最新示例的状态。

恢复会准确返回保存检查点的位置，但以下两种情况除外：

1. 恢复时，shuffle 缓冲区中的示例会丢失，并且缓冲区会被新数据重新填充
2. `.with_format(arrow)`和批量`.map()`的组合可能会跳过一批。

示例：

```py
>>> from datasets import Dataset, concatenate_datasets
>>> ds = Dataset.from_dict({"a": range(6)}).to_iterable_dataset(num_shards=3)
>>> for idx, example in enumerate(ds):
...     print(example)
...     if idx == 2:
...         state_dict = ds.state_dict()
...         print("checkpoint")
...         break
>>> ds.load_state_dict(state_dict)
>>> print(f"restart from checkpoint")
>>> for example in ds:
...     print(example)
```

返回：
```
{'a': 0}
{'a': 1}
{'a': 2}
checkpoint
restart from checkpoint
{'a': 3}
{'a': 4}
{'a': 5}
```

```py
>>> from torchdata.stateful_dataloader import StatefulDataLoader
>>> ds = load_dataset("deepmind/code_contests", streaming=True, split="train")
>>> dataloader = StatefulDataLoader(ds, batch_size=32, num_workers=4)
>>> # checkpoint
>>> state_dict = dataloader.state_dict()  # uses ds.state_dict() under the hood
>>> # resume from checkpoint
>>> dataloader.load_state_dict(state_dict)  # uses ds.load_state_dict() under the hood
```

#### 信息[[数据集.IterableDataset.info]]

```python
info()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L172)

[DatasetInfo](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetInfo) 包含数据集中所有元数据的对象。

#### split[[datasets.IterableDataset.split]]

```python
split()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L177)

[NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit) 对应于命名数据集分割的对象。

#### builder_name[[datasets.IterableDataset.builder_name]]

```python
builder_name()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L182)

#### 引用[[数据集.IterableDataset.引用]]

```python
citation()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L186)

#### config_name[[datasets.IterableDataset.config_name]]

```python
config_name()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L190)

#### dataset_size[[datasets.IterableDataset.dataset_size]]

```python
dataset_size()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L194)

#### 描述[[datasets.IterableDataset.description]]

```python
description()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L198)

#### download_checksums[[datasets.IterableDataset.download_checksums]]

```python
download_checksums()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L202)#### download_size[[datasets.IterableDataset.download_size]]

```python
download_size()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L206)

#### 特征[[datasets.IterableDataset.features]]

```python
features()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L210)

#### 主页[[datasets.IterableDataset.homepage]]

```python
homepage()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L214)

#### 许可证[[datasets.IterableDataset.license]]

```python
license()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L218)

#### size_in_bytes[[datasets.IterableDataset.size_in_bytes]]

```python
size_in_bytes()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L222)

####supervised_keys[[datasets.IterableDataset.supervised_keys]]

```python
supervised_keys()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L226)

#### 版本[[datasets.IterableDataset.version]]

```python
version()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_dataset.py#L230)

#### from_csv[[datasets.IterableDataset.from_csv]]

```python
from_csv(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, keep_in_memory: bool = False, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3392)

**参数：**

path_or_paths（`path-like` 或`path-like` 列表）：CSV 文件的路径。

split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit), *可选*) ：要分配给数据集的拆分名称。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

- ****kwargs**（附加关键字参数）：要传递给`pandas.read_csv`的关键字参数。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从 CSV 文件创建 IterableDataset。

示例：

```py
>>> ds = IterableDataset.from_csv('path/to/dataset.csv')
```

#### from_json[[datasets.IterableDataset.from_json]]

```python
from_json(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, keep_in_memory: bool = False, field: typing.Optional[str] = None, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3435)

**参数：**path_or_paths（`path-like`或`path-like`列表）：JSON或JSON行文件的路径。

split ([NamedSplit](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.NamedSplit), *可选*) ：要分配给数据集的拆分名称。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：数据集特征。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

field (`str`, *可选*) ：包含数据集的 JSON 文件的字段名称。

- ****kwargs**（附加关键字参数）：要传递给`JsonConfig`的关键字参数。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从 JSON 或 JSON Lines 文件创建 IterableDataset。

示例：

```py
>>> ds = IterableDataset.from_json('path/to/dataset.json')
```

#### from_parquet[[datasets.IterableDataset.from_parquet]]

```python
from_parquet(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, keep_in_memory: bool = False, columns: typing.Optional[list[str]] = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, fragment_scan_options: typing.Optional[pyarrow._dataset_parquet.ParquetFragmentScanOptions] = None, on_bad_files: typing.Literal['error', 'warn', 'skip'] = 'error', **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3482)

**参数：**

path_or_paths（`path-like` 或`path-like` 列表）：Parquet 文件的路径。

split (`NamedSplit`, *可选*) ：要分配给数据集的拆分名称。

features (`Features`, *可选*)：数据集特征。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

columns (`List[str]`, *可选*) ：如果不是`None`，则只会从文件中读取这些列。列名可以是嵌套字段的前缀，例如'a' 将选择 'a.b'、'a.c' 和 'a.d.e'。过滤器（`Union[pyarrow.dataset.Expression, list[tuple], list[list[tuple]]]`，*可选*）：仅返回与过滤器匹配的行。如果可能，谓词将被下推以利用数据源中找到的分区信息或内部元数据，例如镶木地板统计。否则，在生成之前过滤加载的 RecordBatches。

fragment_scan_options（`pyarrow.dataset.ParquetFragmentScanOptions`，*可选*）：Parquet 片段的扫描特定选项。这对于配置缓冲和缓存特别有用。  

on_bad_files (`Literal["error", "warn", "skip"]`，*可选*，默认为“错误”) ：指定遇到坏文件（无法读取的文件）时执行的操作。允许的值为： *“错误”，遇到错误文件时引发异常。 *“警告”，遇到坏文件时发出警告并跳过该文件。 *“跳过”，跳过坏文件，遇到坏文件时不会引发或警告。  

- ****kwargs**（附加关键字参数）：要传递给`ParquetConfig`的关键字参数。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从 Parquet 文件创建 IterableDataset。

示例：

```py
>>> ds = IterableDataset.from_parquet('path/to/dataset.parquet')
```

加载列的子集：

```python
>>> ds = IterableDataset.from_parquet('path/to/dataset.parquet', columns=["col_0", "col_1"])
```

有效过滤数据，可能会跳过整个文件或行组：

```python
>>> filters = [("col_0", "==", 0)]
>>> ds = IterableDataset.from_parquet(parquet_files_list, filters=filters)
```

#### from_text[[datasets.IterableDataset.from_text]]

```python
from_text(path_or_paths: typing.Union[str, bytes, os.PathLike, list[typing.Union[str, bytes, os.PathLike]]], split: typing.Optional[datasets.splits.NamedSplit] = None, features: typing.Optional[datasets.features.features.Features] = None, keep_in_memory: bool = False, keep_linebreaks: bool = False, sample_by: typing.Literal['line', 'paragraph', 'document'] = 'line', **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L3567)**参数：**

path_or_paths（`path-like`或`path-like`列表）：文本文件的路径。

split (`NamedSplit`, *可选*) ：要分配给数据集的拆分名称。

features (`Features`, *可选*)：数据集特征。

keep_in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

keep_linebreaks : (`bool`,默认为False)：是否保留换行符。

Sample_by (`Literal["line", "paragraph", "document"]`, 默认为 "line") : 是否按行、段落或文档加载数据。默认情况下，数据集中的一行 = 一行。

- ****kwargs**（附加关键字参数）：要传递给`TextConfig`的关键字参数。

**退货：**

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)

从文本文件创建 IterableDataset。

示例：

```py
>>> ds = IterableDataset.from_text('path/to/dataset.txt')
```

#### datasets.IterableColumn[[datasets.IterableColumn]]

```python
datasets.IterableColumn(source: typing.Union[ForwardRef('IterableDataset'), ForwardRef('IterableColumn')], column_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/iterable_dataset.py#L2657)

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 的特定列的可迭代。

示例：

迭代数据集“text”列的文本：

```python
for text in dataset["text"]:
    ...
```

它也适用于嵌套列：

```python
for source in dataset["metadata"]["source"]:
    ...
```

## IterableDatasetDict[[datasets.IterableDatasetDict]]

以分割名称作为键（例如“train”、“test”）和 `IterableDataset` 对象作为值的字典。

#### datasets.IterableDatasetDict[[datasets.IterableDatasetDict]]

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1810)#### 地图[[datasets.IterableDatasetDict.map]]

```python
map(function: typing.Optional[typing.Callable] = None, with_indices: bool = False, with_split: bool = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: int = 1000, drop_last_batch: bool = False, remove_columns: typing.Union[str, list[str], NoneType] = None, fn_kwargs: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1911)

**参数：**

function (`Callable`，*可选*，默认为`None`)：当您迭代数据集时，动态应用于示例的函数。它必须具有以下签名之一： - `function(example: Dict[str, Any]) -> Dict[str, Any]`（如果 `batched=False` 和 `with_indices=False`） - `function(example: Dict[str, Any], idx: int) -> Dict[str, Any]`（如果 `batched=False` 和 `with_indices=True`） - `function(batch: Dict[str, list]) -> Dict[str, list]`（如果 `batched=True` 和） `with_indices=False` - `function(batch: Dict[str, list], indices: list[int]) -> Dict[str, list]` 如果 `batched=True` 和 `with_indices=True` 对于高级用法，该函数还可以返回 `pyarrow.Table`。如果函数是异步的，那么`map`将并行运行你的函数。此外，如果您的函数没有返回任何内容（`None`），那么`map`将运行您的函数并返回不变的数据集。如果没有提供函数，则默认为恒等函数：`lambda x: x`。

with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx[, rank]): ...`。

input_columns（`[Union[str, list[str]]]`，*可选*，默认为`None`）：要作为位置参数传递到`function`的列。如果`None`，映射到所有格式化列的字典将作为一个参数传递。

批量（`bool`，默认为`False`）：向`function`提供批量示例。batch_size（`int`，*可选*，默认为`1000`）：如果`batched=True`，则每批提供给`function`的示例数。

drop_last_batch（`bool`，默认为`False`）：是否应删除小于`batch_size`的最后一个批次，而不是由函数处理。

remove_columns（`[list[str]]`，*可选*，默认为`None`）：在进行映射时删除选定的列。在使用 `function` 的输出更新示例之前，将删除列，即，如果 `function` 添加名称在 `remove_columns` 中的列，这些列将被保留。

fn_kwargs（`Dict`，*可选*，默认为`None`）：要传递给`function`的关键字参数

将函数应用于可迭代数据集中的所有示例（单独或批量）并更新它们。
如果您的函数返回已存在的列，则会覆盖它。
当迭代数据集时，该函数会即时应用于示例。
该转换适用于数据集字典的所有数据集。

您可以使用 `batched` 参数指定函数是否应进行批处理：- 如果批处理为`False`，则该函数接受 1 个示例并应返回 1 个示例。
  一个例子是字典，例如`{"text": "Hello there !"}`。
- 如果 batched 为 `True` 并且 `batch_size` 为 1，则该函数将一批包含 1 个示例的示例作为输入，并且可以返回包含 1 个或更多示例的批次。
  批次是一本字典，例如一批 1 个示例是`{"text": ["Hello there !"]}`。
- 如果 batched 为 `True` 并且 `batch_size` 为 `n` > 1，则该函数将一批 `n` 示例作为输入，并且可以返回包含 `n` 示例或任意数量示例的批次。
  请注意，最后一批的示例可能少于`n`。
  批次是一本字典，例如一批`n`示例是`{"text": ["Hello there !"] * n}`。

如果函数是异步的，那么`map`将并行运行您的函数，最多可同时调用一千个。
如果您想设置可以同时运行的最大操作数，建议在您的函数中使用`asyncio.Semaphore`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> def add_prefix(example):
...     example["text"] = "Review: " + example["text"]
...     return example
>>> ds = ds.map(add_prefix)
>>> next(iter(ds["train"]))
{'label': 1,
 'text': 'Review: the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

#### 过滤器[[datasets.IterableDatasetDict.filter]]

```python
filter(function: typing.Optional[typing.Callable] = None, with_indices = False, input_columns: typing.Union[str, list[str], NoneType] = None, batched: bool = False, batch_size: typing.Optional[int] = 1000, fn_kwargs: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2011)

**参数：**函数 (`Callable`) ：可使用以下签名之一进行调用： - `function(example: Dict[str, Any]) -> bool` if `with_indices=False, batched=False` - `function(example: Dict[str, Any], indices: int) -> bool` if `with_indices=True, batched=False` - `function(example: Dict[str, list]) -> list[bool]` if `with_indices=False, batched=True` - `function(example: Dict[str, list], indices: list[int]) -> list[bool]` if `with_indices=True, batched=True` 如果未提供函数，则默认为始终为 True 的函数：`lambda x: True`。

with_indices (`bool`，默认为`False`)：为`function`提供示例索引。请注意，在这种情况下`function`的签名应该是`def function(example, idx): ...`。

input_columns (`str` 或 `list[str]`, *可选*) ：要作为位置参数传递到 `function` 的列。如果`None`，映射到所有格式化列的字典将作为一个参数传递。

batched (`bool`, 默认为`False`) : 向`function`提供一批示例

batch_size（`int`，*可选*，默认为`1000`）：如果`batched=True`，则每批提供给`function`的示例数。

fn_kwargs（`Dict`，*可选*，默认为`None`）：要传递给`function`的关键字参数

对所有元素应用过滤函数，以便数据集仅包含根据过滤函数的示例。
当迭代数据集时，过滤是即时完成的。
过滤应用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds = ds.filter(lambda x: x["label"] == 0)
>>> list(ds["train"].take(3))
[{'label': 0, 'text': 'Review: simplistic , silly and tedious .'},
 {'label': 0,
 'text': "Review: it's so laddish and juvenile , only teenage boys could possibly find it funny ."},
 {'label': 0,
 'text': 'Review: exploitative and largely devoid of the depth or sophistication that would make watching such a graphic treatment of the crimes bearable .'}]
```

#### 洗牌[[datasets.IterableDatasetDict.shuffle]]```python
shuffle(seed = None, generator: typing.Optional[numpy.random._generator.Generator] = None, buffer_size: int = 1000, max_buffer_input_shards: int = 10)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2074)

**参数：**

种子（`int`，*可选*，默认为`None`）：将用于洗牌数据集的随机种子。它用于从洗牌缓冲区中进行采样，也用于对数据分片进行洗牌。

生成器（`numpy.random.Generator`，*可选*）：Numpy 随机生成器，用于计算数据集行的排列。如果`generator=None`（默认），则使用`np.random.default_rng`（NumPy 的默认 BitGenerator (PCG64)）。

buffer_size（`int`，默认为`1000`）：缓冲区的大小。

max_buffer_input_shards（`int`，默认为`10`）：一次用于输入缓冲区的最大分片数量。

随机打乱该数据集的元素。
改组应用于数据集字典的所有数据集。

该数据集用 buffer_size 元素填充缓冲区，然后从该缓冲区中随机采样元素，
用新元素替换所选元素。为了完美的洗牌，缓冲区大小大于或
需要等于数据集的完整大小。例如，如果您的数据集包含 10,000 个元素，但 `buffer_size` 设置为 1000，则 `shuffle` 将
最初仅从缓冲区中的前 1000 个元素中选择一个随机元素。一旦一个元素被
选择后，其在缓冲区中的空间将被下一个（即第 1,001 个）元素替换，
维护 1000 个元素的缓冲区。

如果数据集由多个分片组成，它也会执行 `shuffle` 分片的顺序。
但是，如果使用 [skip()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.skip) 或 [take()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.take) 固定了顺序
那么分片的顺序保持不变。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> list(ds["train"].take(3))
[{'label': 1,
 'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'},
 {'label': 1,
 'text': 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson's expanded vision of j . r . r . tolkien's middle-earth .'},
 {'label': 1, 'text': 'effective but too-tepid biopic'}]
>>> ds = ds.shuffle(seed=42)
>>> list(ds["train"].take(3))
[{'label': 1,
 'text': "a sports movie with action that's exciting on the field and a story you care about off it ."},
 {'label': 1,
 'text': 'at its best , the good girl is a refreshingly adult take on adultery . . .'},
 {'label': 1,
 'text': "sam jones became a very lucky filmmaker the day wilco got dropped from their record label , proving that one man's ruin may be another's fortune ."}]
```

#### with_format[[datasets.IterableDatasetDict.with_format]]

```python
with_format(type: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L1865)

**参数：**

type (`str`, *可选*) : 在 `[None, 'numpy', 'torch', 'tensorflow', 'jax', 'arrow', 'pandas', 'polars']` 中选择的任一输出类型。 `None` 表示它返回 python 对象（默认）。

返回具有指定格式的数据集。

示例：

```py
>>> from datasets import load_dataset
>>> from transformers import AutoTokenizer
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="validation", streaming=True)
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
>>> ds = ds.map(lambda x: tokenizer(x['text'], truncation=True, padding=True), batched=True)
>>> ds = ds.with_format("torch")
>>> next(iter(ds))
{'text': 'compassionately explores the seemingly irreconcilable situation between conservative christian parents and their estranged gay and lesbian children .',
 'label': tensor(1),
 'input_ids': tensor([  101, 18027, 16310, 16001,  1103,  9321,   178, 11604,  7235,  6617,
        1742,  2165,  2820,  1206,  6588, 22572, 12937,  1811,  2153,  1105,
        1147, 12890, 19587,  6463,  1105, 15026,  1482,   119,   102,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0,     0,     0,     0,     0,     0,     0,
            0,     0,     0,     0]),
 'token_type_ids': tensor([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
 'attention_mask': tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])}
```

####cast[[datasets.IterableDatasetDict.cast]]

```python
cast(features: Features)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2290)

**参数：**features (`Features`) ：将数据集投射到的新特征。要素中的字段名称必须与当前列名称匹配。数据的类型还必须可以从一种类型转换为另一种类型。对于重要的转换，例如`string` <-> `ClassLabel` 您应该使用`map` 来更新数据集。

**返回：** [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)

具有投射特征的数据集的副本。

将数据集转换为一组新的特征。
类型转换应用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds["train"].features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> new_features = ds["train"].features.copy()
>>> new_features['label'] = ClassLabel(names=['bad', 'good'])
>>> new_features['text'] = Value('large_string')
>>> ds = ds.cast(new_features)
>>> ds["train"].features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('large_string')}
```

####cast_column[[datasets.IterableDatasetDict.cast_column]]

```python
cast_column(column: str, feature: typing.Union[dict, list, tuple, datasets.features.features.Value, datasets.features.features.ClassLabel, datasets.features.translation.Translation, datasets.features.translation.TranslationVariableLanguages, datasets.features.features.LargeList, datasets.features.features.List, datasets.features.features.Array2D, datasets.features.features.Array3D, datasets.features.features.Array4D, datasets.features.features.Array5D, datasets.features.audio.Audio, datasets.features.image.Image, datasets.features.mesh.Mesh, datasets.features.video.Video, datasets.features.pdf.Pdf, datasets.features.nifti.Nifti, datasets.features.bio_sequence.BioSequence, datasets.features.bio_structure.BioStructure])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2259)

**参数：**

列 (`str`) ：列名称。

特征（`Feature`）：目标特征。

**退货：**

[IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)

将列转换为特征以进行解码。
类型转换应用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset, ClassLabel
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds["train"].features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
>>> ds = ds.cast_column('label', ClassLabel(names=['bad', 'good']))
>>> ds["train"].features
{'label': ClassLabel(names=['bad', 'good']),
 'text': Value('string')}
```

#### 删除列[[datasets.IterableDatasetDict.remove_columns]]

```python
remove_columns(column_names: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2207)

**参数：**

column_names (`Union[str, list[str]]`) ：要删除的列的名称。

**返回：** [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)

没有要删除的列的数据集对象的副本。删除数据集中的一列或多列以及与其关联的特征。
当迭代数据集时，删除是在示例中即时完成的。
删除操作适用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds = ds.remove_columns("label")
>>> next(iter(ds["train"]))
{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

#### rename_column[[datasets.IterableDatasetDict.rename_column]]

```python
rename_column(original_column_name: str, new_column_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2143)

**参数：**

Original_column_name (`str`) ：要重命名的列的名称。

new_column_name (`str`) ：列的新名称。

**返回：** [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)

具有重命名列的数据集的副本。

重命名数据集中的列，并将与原始列关联的特征移动到新列下
名字。
重命名适用于数据集字典的所有数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds = ds.rename_column("text", "movie_review")
>>> next(iter(ds["train"]))
{'label': 1,
 'movie_review': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

#### rename_columns[[datasets.IterableDatasetDict.rename_columns]]

```python
rename_columns(column_mapping: dict)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2179)

**参数：**

column_mapping (`Dict[str, str]`) ：要重命名为其新名称的列的映射。

**返回：** [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)

具有重命名列的数据集的副本

重命名数据集中的几列，并将与原始列关联的特征移到下面
新的列名称。
重命名适用于数据集字典的所有数据集。

例子：```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds = ds.rename_columns({"text": "movie_review", "label": "rating"})
>>> next(iter(ds["train"]))
{'movie_review': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .',
 'rating': 1}
```

#### select_columns[[datasets.IterableDatasetDict.select_columns]]

```python
select_columns(column_names: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2233)

**参数：**

column_names (`Union[str, list[str]]`) ：要保留的列的名称。

**返回：** [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)

仅包含选定列的数据集对象的副本。

选择数据集中的一列或多列以及特征
与他们相关。选择是在示例中即时完成的
迭代数据集时。该选择适用于所有
数据集字典的数据集。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", streaming=True)
>>> ds = ds.select("text")
>>> next(iter(ds["train"]))
{'text': 'the rock is destined to be the 21st century's new " conan " and that he's going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

####push_to_hub[[datasets.IterableDatasetDict.push_to_hub]]

```python
push_to_hub(repo_id: str, config_name: str = 'default', set_default: typing.Optional[bool] = None, data_dir: typing.Optional[str] = None, commit_message: typing.Optional[str] = None, commit_description: typing.Optional[str] = None, private: typing.Optional[bool] = None, token: typing.Optional[str] = None, revision: typing.Optional[str] = None, create_pr: typing.Optional[bool] = False, max_shard_size: typing.Union[str, int, NoneType] = None, num_shards: typing.Optional[dict[str, int]] = None, embed_external_files: bool = True, num_proc: typing.Optional[int] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/dataset_dict.py#L2327)

**参数：**

repo_id (`str`) ：要推送到的存储库的 ID，格式如下：`<user>/<dataset_name>` 或 `<org>/<dataset_name>`。还接受 `<dataset_name>`，它将默认为登录用户的命名空间。  它也可以是桶内的位置，例如`buckets/<user_or_org>/<bucket_name>/...`

config_name (`str`) ：数据集的配置名称。默认为“默认”。

set_default (`bool`, *可选*) : 是否将此配置设置为默认配置。否则，默认配置是名为“default”的配置。data_dir (`str`, *可选*) ：将包含上传的数据文件的目录名称。如果与“default”不同，则默认为`config_name`，否则为“data”。  

commit_message (`str`, *可选*) ：推送时提交的消息。默认为`"Upload dataset"`。

commit_description (`str`, *可选*) ：将创建的提交的描述。此外，PR 的描述（如果创建了 PR）（`create_pr` 为 True）。  

private (`bool`, *可选*) ：是否将存储库设为私有。如果`None`（默认），则存储库将是公开的，除非组织默认为私有。如果存储库已存在，则忽略该值。

令牌（`str`，*可选*）：Hugging Face Hub 的可选身份验证令牌。如果没有传递token，则默认使用`hf auth login`登录时本地保存的token。如果没有传递令牌且用户未登录，将引发错误。

revision (`str`, *可选*) : 将上传的文件推送到的分支。默认为 `"main"` 分支。

create_pr (`bool`, *可选*, 默认为`False`) : 是否使用上传的文件创建PR或直接提交。max_shard_size（`int` 或 `str`，*可选*）：要上传到集线器的数据集分片的可选最大大小。如果表示为字符串，则需要是数字后跟单位（如`"500MB"`或`"1GB"`）。如果未提供，每个拆分都会保留其数据集本机分片计数。

num_shards (`Dict[str, int]`, *可选*) ：要写入的分片数量。使用字典为每个分割定义不同的`num_shards`。如果提供了 `max_shard_size` 而未提供分片的 `num_shards`，则该分片的分片数量根据 `max_shard_size` 进行估计。

embed_external_files (`bool`，默认为`True`) ：是否在分片中嵌入文件字节。特别是，这将在推送类型字段之前执行以下操作： - [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 和 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 删除本地路径信息并将文件内容嵌入到 Parquet 文件中。

num_proc (`int`，*可选*，默认为`None`)：准备和上传数据集时的进程数。如果数据集由许多要嵌入的样本或媒体文件组成，这会很有帮助。我使用“spawn”上下文来使用 hf_xet，这是一个用于快速上传到 HF 的 Rust 客户端。默认情况下禁用多处理。  

**退货：**

Huggingface_hub.CommitInfo将 [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 作为 Parquet 数据集推送到集线器。
[IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict) 使用 HTTP 请求推送，不需要安装 git 或 git-lfs。

每个数据集拆分将独立推送。推送的数据集将保留原始拆分名称。

默认情况下，生成的 Parquet 文件是独立的：如果您的数据集包含 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 或 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio)
数据，Parquet 文件将存储图像或音频文件的字节。
您可以通过将 `embed_external_files` 设置为 False 来禁用此功能。

示例：

```python
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>")
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", private=True)
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", max_shard_size="1GB")
>>> dataset_dict.push_to_hub("<organization>/<dataset_id>", num_shards={"train": 1024, "test": 8})
```

如果您想向数据集添加新配置（或子集）（例如，如果数据集具有多个任务/版本/语言）：

```python
>>> english_dataset.push_to_hub("<organization>/<dataset_id>", "en")
>>> french_dataset.push_to_hub("<organization>/<dataset_id>", "fr")
>>> # later
>>> english_dataset = load_dataset("<organization>/<dataset_id>", "en")
>>> french_dataset = load_dataset("<organization>/<dataset_id>", "fr")
```

## 特征[[数据集.特征]]

#### datasets.Features[[datasets.Features]]

```python
datasets.Features(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1931)

定义数据集内部结构的特殊字典。

使用`dict[str, FieldType]`类型的字典实例化，其中键是所需的列名称，
值是该列的类型。`FieldType` 可以是以下之一：
- [Value](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Value) 功能指定单个数据类型值，例如`int64` 或 `string`。
- [ClassLabel](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.ClassLabel) 功能指定一组预定义的类，这些类可以具有与其关联的标签，并且
  将作为整数存储在数据集中。
- Python `dict` 指定包含子字段到子特征的映射的复合特征。
  可以以任意方式拥有嵌套字段的嵌套字段。
- [List](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.List) 或 [LargeList](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.LargeList) 指定包含一系列的复合特征
  子特征，全部具有相同的特征类型。
- 多维数组的[Array2D](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Array2D)、[Array3D](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Array3D)、[Array4D](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Array4D) 或 [Array5D](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Array5D) 功能。
- [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能可使用相对路径存储音频文件或字典的绝对路径
  音频文件（“path”键）及其字节内容（“bytes”键）。
  此功能使用解码器延迟加载音频。
- [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 功能可存储图像文件的绝对路径、`np.ndarray` 对象、`PIL.Image.Image` 对象
  或具有图像文件相对路径（“path”键）及其字节内容（“bytes”键）的字典。
  此功能提取图像数据。
- [Video](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Video) 功能可存储视频文件的绝对路径，`torchcodec.decoders.VideoDecoder` 对象或包含视频文件相对路径（“path”键）及其字节内容（“bytes”键）的字典。
  此功能使用解码器延迟加载视频。
- [Pdf](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Pdf) 功能可存储 PDF 文件的绝对路径，即 `pdfplumber.pdf.PDF` 对象
  或包含 PDF 文件相对路径（“path”键）及其字节内容（“bytes”键）的字典。
  此功能使用 PDF 阅读器延迟加载 PDF。
- [Nifti](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Nifti) 功能可存储 NIfTI 神经成像文件的绝对路径，即 `nibabel.Nifti1Image` 对象
  或包含 NIfTI 文件相对路径（“path”键）及其字节内容（“bytes”键）的字典。
  此功能使用 nibabel 延迟加载 NIfTI 文件。
- [Translation](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Translation) 或 [TranslationVariableLanguages](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.TranslationVariableLanguages) 特定于机器翻译的功能。
- [Json](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.Json) 存储非结构化数据的功能，例如包含混合/任意类型。在引擎盖下

#### 复制[[数据集.Features.copy]]

```python
copy()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2364)

**退货：**

[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)

制作 [Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features) 的深层副本。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> copy_of_features = ds.features.copy()
>>> copy_of_features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
```

####decode_batch[[datasets.Features.decode_batch]]

```python
decode_batch(batch: dict, token_per_repo_id: typing.Optional[dict[str, typing.Union[str, bool, NoneType]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2337)

**参数：**

batch (`dict[str, list[Any]]`) ：数据集批次数据。token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码音频或图像文件，您可以传递字典 repo_id (str) -> token (bool 或 str)

**退货：**

`dict[str, list[Any]]`

使用自定义特征解码批量解码。

####decode_column[[datasets.Features.decode_column]]

```python
decode_column(column: list, column_name: str, token_per_repo_id: typing.Optional[dict[str, typing.Union[str, bool, NoneType]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2312)

**参数：**

列 (`list[Any]`) ：数据集列数据。

column_name (`str`) ：数据集列名称。

**退货：**

`list[Any]`

使用自定义特征解码来解码列。

#### 解码示例[[数据集.Features.解码示例]]

```python
decode_example(example: dict, token_per_repo_id: typing.Optional[dict[str, typing.Union[str, bool, NoneType]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2289)

**参数：**

示例 (`dict[str, Any]`) ：数据集行数据。

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码音频或图像文件，您可以传递字典 `repo_id (str) -> token (bool or str)`。

**退货：**

`dict[str, Any]`

使用自定义特征解码的解码示例。

####encode_batch[[datasets.Features.encode_batch]]

```python
encode_batch(batch)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2270)

**参数：**

批次（`dict[str, list[Any]]`）：数据集中批次中的数据。

**退货：**

`dict[str, list[Any]]`

将批处理编码为 Arrow 的格式。

#### 编码列[[数据集.Features.encode_column]]

```python
encode_column(column, column_name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2254)

**参数：**

列 (`list[Any]`) ：数据集列中的数据。column_name (`str`) ：数据集列名称。

**退货：**

`list[Any]`

将列编码为箭头格式。

#### 编码示例[[datasets.Features.encode_example]]

```python
encode_example(example)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2240)

**参数：**

示例 (`dict[str, Any]`)：数据集行中的数据。

**退货：**

`dict[str, Any]`

将示例编码为 Arrow 的格式。

#### 展平[[数据集.Features.展平]]

```python
flatten(max_depth = 16)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2437)

**退货：** [Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)

扁平化特征。

扁平化特征。每个字典列都被删除并替换为
它包含的所有子字段。新字段通过连接来命名
原始列的名称和子字段名称如下：`<original>.<subfield>`。

如果列包含嵌套字典，则所有较低级别的子字段名称都是
也连接形成新列：`<original>.<subfield>.<subsubfield>`等。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("rajpurkar/squad", split="train")
>>> ds.features.flatten()
{'answers.answer_start': List(Value('int32'), id=None),
 'answers.text': List(Value('string'), id=None),
 'context': Value('string'),
 'id': Value('string'),
 'question': Value('string'),
 'title': Value('string')}
```

#### from_arrow_schema[[datasets.Features.from_arrow_schema]]

```python
from_arrow_schema(pa_schema: Schema)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2023)

**参数：**

pa_schema (`pyarrow.Schema`)：箭头模式。

**退货：**

[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)

从箭头模式构造[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)。
它还检查拥抱面部数据集功能的架构元数据。
不支持不可为 null 的字段，并将其设置为可为 null。此外，不支持 pa.dictionary，它使用其基础类型。
因此，数据集将 DictionaryArray 对象转换为其实际值。

#### from_dict[[datasets.Features.from_dict]]

```python
from_dict(dic)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2057)

**参数：**

dic (*dict[str, Any]*) ：Python 字典。

**返回：** `*Features*`

从 dict 构造 [*Features*]。

从反序列化字典重新生成嵌套特征对象。
我们使用 *_type* 键来推断特征 *FieldType* 的数据类名称。

它允许方便的构造函数语法
定义反序列化 JSON 字典中的特征。该函数特别在反序列化时使用
转储到 JSON 对象的 [*DatasetInfo*]。这类似于
[*Features.from_arrow_schema*] 并处理递归逐字段实例化，但不需要
与 pyarrow 之间的任何映射，除了它利用 pyarrow 原语的映射这一事实
[*Value*] 自动执行的数据类型。

示例：

```python
>>> Features.from_dict(&amp;lcub;'_type': &amp;lcub;'dtype': 'string', 'id': None, '_type': 'Value'}})
&amp;lcub;'_type': Value('string')}
```

#### reorder_fields_as[[datasets.Features.reorder_fields_as]]

```python
reorder_fields_as(other: Features)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L2384)

**参数：**

other ([*Features*]) ：要对齐的其他 [*Features*]。

**退货：**

[*特点*]对功能字段重新排序以匹配其他[*功能*]的字段顺序。

字段的顺序很重要，因为它对于基础箭头数据很重要。
对字段重新排序可以使基础箭头数据类型匹配。

示例：

```python
>>> from datasets import Features, List, Value
>>> # let's say we have two features with a different order of nested fields (for a and b for example)
>>> f1 = Features(&amp;lcub;"root": &amp;lcub;"a": Value("string"), "b": Value("string")}})
>>> f2 = Features(&amp;lcub;"root": &amp;lcub;"b": Value("string"), "a": Value("string")}})
>>> assert f1.type != f2.type
>>> # re-ordering keeps the base structure (here List is defined at the root level), but makes the fields order match
>>> f1.reorder_fields_as(f2)
&amp;lcub;'root': List(&amp;lcub;'b': Value('string'), 'a': Value('string')})}
>>> assert f1.reorder_fields_as(f2).type == f2.type
```

### 标量[[数据集.Value]]

#### datasets.Value[[datasets.Value]]

```python
datasets.Value(dtype: str, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L511)

**参数：**

dtype (`str`) ：数据类型的名称。

特定数据类型的标量特征值。

`Value`可能的数据类型如下：
- `null`
- `bool`
- `int8`
- `int16`
- `int32`
- `int64`
- `uint8`
- `uint16`
- `uint32`
- `uint64`
- `float16`
- `float32`（别名浮动）
- `float64`（别名双）
- `time32[(s|ms)]`
- `time64[(us|ns)]`
- `timestamp[(s|ms|us|ns)]`
- `timestamp[(s|ms|us|ns), tz=(tzstring)]`
- `date32`
- `date64`
- `duration[(s|ms|us|ns)]`
- `decimal128(precision, scale)`
- `decimal256(precision, scale)`
- `binary`
- `large_binary`
- `binary_view`
- `string`
- `large_string`
- `string_view`

示例：

```py
>>> from datasets import Features
>>> features = Features({'stars': Value('int32')})
>>> features
{'stars': Value('int32')}
```

#### datasets.ClassLabel[[datasets.ClassLabel]]

```python
datasets.ClassLabel(num_classes: dataclasses.InitVar[typing.Optional[int]] = None, names: list = None, names_file: dataclasses.InitVar[typing.Optional[str]] = None, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1052)

**参数：**

num_classes (`int`, *可选*) ：类的数量。所有标签必须是< ⟦T2405⟧.

names (⟦T2406⟧ of ⟦T2407⟧, *optional*) : String names for the integer classes. The order in which the names are provided is kept.

names_file (⟦T2408⟧, *optional*) : Path to a file with names for the integer classes, one per line.

Feature type for integer class labels.

There are 3 ways to define a ⟦T2409⟧, which correspond to the 3 arguments:

* ⟦T2410⟧: Create 0 to (num_classes-1) labels.
* ⟦T2411⟧: List of label strings.
* ⟦T2412⟧: File containing the list of labels.

Under the hood the labels are stored as integers.
You can use -1 to represent unknown/missing labels.

Example:

⟦T391⟧

#### cast_storage[[datasets.ClassLabel.cast_storage]]

⟦T392⟧

⟦T3309⟧

**Parameters:**

storage (⟦T2413⟧) : PyArrow array to cast.

**Returns:** ⟦T2414⟧

Array in the ⟦T2415⟧ arrow storage type.

Cast an Arrow array to the ⟦T2416⟧ arrow storage type.
The Arrow types that can be converted to the ⟦T2417⟧ pyarrow storage type are:

- ⟦T2418⟧
- ⟦T2419⟧

#### int2str[[datasets.ClassLabel.int2str]]

⟦T393⟧

⟦T3310⟧

Conversion ⟦T2420⟧ =>类名`string`。

关于未知/缺失的标签：传递负整数会引发 `ValueError`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> ds.features["label"].int2str(0)
'neg'
```

#### str2int[[数据集.ClassLabel.str2int]]

```python
str2int(values: typing.Union[str, collections.abc.Iterable])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1126)转换类名称`string` => `integer`。

示例：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> ds.features["label"].str2int('neg')
0
```

### 复合[[datasets.LargeList]]

#### datasets.LargeList[[datasets.LargeList]]

```python
datasets.LargeList(feature: typing.Any, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1414)

**参数：**

feature (`FeatureType`) ：大列表中每个项目的子特征数据类型。

由子特征数据类型组成的大型列表数据的特征类型。

它由 `pyarrow.LargeListType` 支持，类似于 `pyarrow.ListType`，但具有 64 位而不是 32 位偏移量。

#### 数据集.List[[数据集.List]]

```python
datasets.List(feature: typing.Any, length: int = -1, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1386)

**参数：**

feature (`FeatureType`) ：大列表中每个项目的子特征数据类型。

length （可选 `int`，默认为 -1）：列表的长度（如果它是固定的）。默认为-1，表示任意长度。

由子特征数据类型组成的大型列表数据的特征类型。

它由 `pyarrow.ListType` 支持，它使用 32 位偏移量或固定长度。

#### 数据集.序列[[数据集.序列]]

```python
datasets.Sequence(feature = None, length = -1, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1352)

**参数：**

feature (`FeatureType`) ：大列表中每个项目的子特征数据类型。

length （可选 `int`，默认为 -1）：列表的长度（如果是固定的）。默认为-1，表示任意长度。

**退货：**指定特征的[List](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.List)，子特征的`dict`除外
为了与 TFDS 兼容，它们被转换为子功能列表`dict`。

`Sequence`是一个实用程序，可以自动将内部字典特征转换为字典
列表。实现此行为是为了与 TensorFlow 数据集库具有兼容层，但可能会
在某些情况下是不需要的。如果您不希望出现此行为，可以使用 [List](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.List) 或 [LargeList](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.LargeList)
而不是[Sequence](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Sequence)。

### 翻译[[数据集.翻译]]

#### datasets.Translation[[datasets.Translation]]

```python
datasets.Translation(languages: list, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/translation.py#L12)

**参数：**

languages (`dict`) ：每个示例的字典，将字符串语言代码映射到字符串翻译。

`Feature` 用于每个示例使用固定语言的翻译。
这里是为了与 tfds 兼容。

示例：

```python
>>> # At construction time:
>>> datasets.features.Translation(languages=['en', 'fr', 'de'])
>>> # During data generation:
>>> yield {
...         'en': 'the cat',
...         'fr': 'le chat',
...         'de': 'die katze'
... }
```

#### 展平[[数据集.Translation.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/translation.py#L44)

将翻译功能扁平化为字典。

#### datasets.TranslationVariableLanguages[[datasets.TranslationVariableLanguages]]

```python
datasets.TranslationVariableLanguages(languages: typing.Optional[list] = None, num_languages: typing.Optional[int] = None, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/translation.py#L52)

**参数：**languages (`dict`) ：每个示例的字典，将字符串语言代码映射到一个或多个字符串翻译。所呈现的语言可能因示例而异。

**返回：** - `language` 或 `translation`（`tf.string` 的可变长度 1D `tf.Tensor`）

按升序排序的语言代码或按与语言代码对齐的纯文本翻译排序。

`Feature` 用于每个示例的可变语言翻译。
这里是为了与 tfds 兼容。

示例：

```python
>>> # At construction time:
>>> datasets.features.TranslationVariableLanguages(languages=['en', 'fr', 'de'])
>>> # During data generation:
>>> yield {
...         'en': 'the cat',
...         'fr': ['le chat', 'la chatte,']
...         'de': 'die katze'
... }
>>> # Tensor returned :
>>> {
...         'language': ['en', 'de', 'fr', 'fr'],
...         'translation': ['the cat', 'die katze', 'la chatte', 'le chat'],
... }
```

#### 展平[[datasets.TranslationVariableLanguages.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/translation.py#L122)

将 TranslationVariableLanguages 功能扁平化为字典。

### 数组[[datasets.Array2D]]

#### datasets.Array2D[[datasets.Array2D]]

```python
datasets.Array2D(shape: tuple, dtype: str, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L608)

**参数：**

shape (`tuple`) ：每个维度的大小。

dtype (`str`) ：数据类型的名称。

创建一个二维数组。

示例：

```py
>>> from datasets import Features
>>> features = Features({'x': Array2D(shape=(1, 3), dtype='int32')})
```

#### datasets.Array3D[[datasets.Array3D]]

```python
datasets.Array3D(shape: tuple, dtype: str, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L633)

**参数：**

shape (`tuple`) ：每个维度的大小。

dtype (`str`) ：数据类型的名称。

创建一个三维数组。

示例：

```py
>>> from datasets import Features
>>> features = Features({'x': Array3D(shape=(1, 2, 3), dtype='int32')})
```

#### datasets.Array4D[[datasets.Array4D]]

```python
datasets.Array4D(shape: tuple, dtype: str, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L658)

**参数：**shape (`tuple`) ：每个维度的大小。

dtype (`str`) ：数据类型的名称。

创建一个四维数组。

示例：

```py
>>> from datasets import Features
>>> features = Features({'x': Array4D(shape=(1, 2, 2, 3), dtype='int32')})
```

#### datasets.Array5D[[datasets.Array5D]]

```python
datasets.Array5D(shape: tuple, dtype: str, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L683)

**参数：**

shape (`tuple`) ：每个维度的大小。

dtype (`str`) ：数据类型的名称。

创建一个五维数组。

示例：

```py
>>> from datasets import Features
>>> features = Features({'x': Array5D(shape=(1, 2, 2, 3, 3), dtype='int32')})
```

### 音频[[数据集.音频]]

#### 数据集.音频[[数据集.音频]]

```python
datasets.Audio(sampling_rate: typing.Optional[int] = None, decode: bool = True, num_channels: typing.Optional[int] = None, stream_index: typing.Optional[int] = None, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/audio.py#L24)

**参数：**

采样率（`int`，*可选*）：目标采样率。如果`None`，则使用本机采样率。

num_channels (`int`, *可选*) ：所需的样本通道数。默认情况下，使用源的通道数。音频解码将返回形状为 (num_channels, num_samples) 的样本。目前支持`None`（源通道数，默认）、`1`（单声道）或`2`（立体声）通道。 `num_channels` 参数传递给`torchcodec.decoders.AudioDecoder`。  

解码（`bool`，默认为`True`）：是否解码音频数据。如果`False`，则以`{"path": audio_path, "bytes": audio_bytes}`格式返回底层字典。Stream_index (`int`, *可选*) ：文件中要使用的流索引。如果 `None` 默认为“最佳”索引。

音频 `Feature` 从音频文件中提取音频数据。

输入：音频功能接受以下输入：
- A `str`：音频文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：音频文件的路径（即允许随机访问）。
- `dict`，带有钥匙：

  - `path`：包含音频文件到存档文件相对路径的字符串。
  - `bytes`：音频文件的字节内容。

  这对于嵌入音频文件的 parquet 或 webdataset 文件非常有用。

- 一个`dict`，带有钥匙：

  - `array`：包含音频样本的数组
  - `sampling_rate`：对应音频样本采样率的整数。

- `torchcodec.decoders.AudioDecoder`：torchcodec 音频解码器对象。

输出：音频将输出数据作为 `torchcodec.decoders.AudioDecoder` 对象，并带有附加键：

- `array`：包含音频样本的数组
- `sampling_rate`：对应音频样本采样率的整数。

示例：

```py
>>> from datasets import load_dataset, Audio
>>> ds = load_dataset("PolyAI/minds14", name="en-US", split="train")
>>> ds = ds.cast_column("audio", Audio(sampling_rate=44100, num_channels=2))
>>> ds[0]["audio"]
<datasets.features._torchcodec.AudioDecoder object at 0x11642b6a0>
>>> audio = ds[0]["audio"]
>>> audio.get_samples_played_in_range(0, 10)
AudioSamples:
    data (shape): torch.Size([2, 110592])
    pts_seconds: 0.0
    duration_seconds: 2.507755102040816
    sample_rate: 44100
```

####cast_storage[[datasets.Audio.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/audio.py#L237)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray]`) ：要转换的 PyArrow 数组。

**退货：** `pa.StructArray`Audio箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`

将 Arrow 数组转换为音频箭头存储类型。
可以转换为 Audio pyarrow 存储类型的 Arrow 类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.binary()` - 它必须包含音频字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要

#### 解码示例[[数据集.音频.解码示例]]

```python
decode_example(value: dict, token_per_repo_id: typing.Optional[dict[str, typing.Union[str, bool, NoneType]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/audio.py#L164)

**参数：**

value (`dict`) ：带有键的字典： - `path`：带有相对音频文件路径的字符串。 - `bytes`：音频文件的字节数。

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码音频文件，您可以传递字典 repo_id (`str`) -> token (`bool` 或 `str`)

**退货：**

`torchcodec.decoders.AudioDecoder`

将示例音频文件解码为音频数据。

#### embed_storage[[datasets.Audio.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/audio.py#L283)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。

token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) : 是否在数组中嵌入本地文件数据remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。例如。路径以 hf:// 或 https:// 开头的文件  

**退货：** `pa.StructArray`

Audio箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将音频文件嵌入到 Arrow 数组中。

#### 编码示例[[数据集.音频.编码示例]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, ForwardRef('AudioDecoder')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/audio.py#L96)

**参数：**

value (`str`, `bytes`,`bytearray`,`dict`, `AudioDecoder`) ：作为音频功能输入传递的数据。

**退货：** `dict`

将示例编码为 Arrow 的格式。

#### 扁平化[[数据集.音频.扁平化]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/audio.py#L226)

如果处于可解码状态，则引发错误，否则将特征平铺到字典中。

### 图像[[数据集.图像]]

#### datasets.Image[[datasets.Image]]

```python
datasets.Image(mode: typing.Optional[str] = None, decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/image.py#L47)

**参数：**

mode (`str`, *可选*) : 将图像转换为的模式。如果`None`，则使用图像的本机模式。

解码（`bool`，默认为`True`）：是否对图像数据进行解码。如果`False`，则以`{"path": image_path, "bytes": image_bytes}`格式返回底层字典。

Image `Feature` 从图像文件中读取图像数据。输入：图像功能接受以下输入：
- A `str`：图像文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：图像文件的路径（即允许随机访问）。
- `dict`，带钥匙：

  - `path`：图像文件到存档文件的相对路径的字符串。
  - `bytes`：图像文件的字节数。

  这对于嵌入图像文件的 parquet 或 webdataset 文件非常有用。

- `np.ndarray`：表示图像的 NumPy 数组。
- `PIL.Image.Image`：PIL 图像对象。

输出：图像将输出数据作为`PIL.Image.Image`对象。

示例：

```py
>>> from datasets import load_dataset, Image
>>> ds = load_dataset("AI-Lab-Makerere/beans", split="train")
>>> ds.features["image"]
Image(decode=True, id=None)
>>> ds[0]["image"]
<PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=500x500 at 0x15E52E7F0>
>>> ds = ds.cast_column('image', Image(decode=False))
{'bytes': None,
 'path': '/root/.cache/huggingface/datasets/downloads/extracted/b0a21163f78769a2cf11f58dfc767fb458fc7cea5c05dccc0144a2c0f0bc1292/train/healthy/healthy_train.85.jpg'}
```

####cast_storage[[datasets.Image.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray, pyarrow.lib.ListArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/image.py#L216)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray, pa.ListArray]`) ：要转换的 PyArrow 数组。

**退货：** `pa.StructArray`

Image箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将 Arrow 数组转换为 Image 箭头存储类型。
可以转换为Image pyarrow存储类型的Arrow类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.large_string()` - 它必须包含“路径”数据（如果可能的话将转换为字符串）
- `pa.binary()` - 它必须包含图像字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要
- `pa.list(*)` - 它必须包含图像数组数据#### 解码示例[[datasets.Image.decode_example]]

```python
decode_example(value: dict, token_per_repo_id = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/image.py#L139)

**参数：**

value (`str` 或 `dict`) ：带有绝对图像文件路径的字符串，带有键的字典： - `path`：带有绝对或相对图像文件路径的字符串。 - `bytes`：图像文件的字节数。

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码图像文件，您可以传递字典 repo_id (`str`) -> token (`bool` 或 `str`)。

**退货：**

`PIL.Image.Image`

将示例图像文件解码为图像数据。

#### embed_storage[[datasets.Image.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/image.py#L278)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。

token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) : 是否在数组中嵌入本地文件数据  

remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。例如。路径以 hf:// 或 https:// 开头的文件  

**退货：** `pa.StructArray`

Image箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将图像文件嵌入到 Arrow 数组中。

#### 编码示例[[数据集.Image.encode_example]]```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, numpy.ndarray, ForwardRef('PIL.Image.Image')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/image.py#L98)

**参数：**

value (`str`、`np.ndarray`、`PIL.Image.Image` 或 `dict`) ：作为图像特征的输入传递的数据。

**退货：**

`dict` 带有“路径”和“字节”字段

将示例编码为 Arrow 的格式。

#### 展平[[数据集.Image.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/image.py#L203)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

### 视频[[数据集.视频]]

#### datasets.Video[[datasets.Video]]

```python
datasets.Video(decode: bool = True, stream_index: typing.Optional[int] = None, dimension_order: typing.Literal['NCHW', 'NHWC'] = 'NCHW', num_ffmpeg_threads: int = 1, device: typing.Union[str, ForwardRef('torch.device'), NoneType] = 'cpu', seek_mode: typing.Literal['exact', 'approximate'] = 'exact', id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/video.py#L29)

**参数：**

解码（`bool`，默认为`True`）：是否对视频数据进行解码。如果`False`，则以`{"path": video_path, "bytes": video_bytes}`格式返回底层字典。

Stream_index (`int`, *可选*) ：文件中要使用的流索引。如果 `None` 默认为“最佳”索引。

Dimension_order（`str`，默认为`NCHW`）：解码帧的维度顺序。其中 N 是批量大小，C 是通道数，H 是高度，W 是帧的宽度。

num_ffmpeg_threads（`int`，默认为`1`）：用于解码视频的线程数。 （建议保持为1）

device（`str`或`torch.device`，默认为`cpu`）：用于解码视频的设备。eek_mode（`str`，默认为`exact`）：确定帧访问是“精确”还是“近似”。 Exact 保证请求帧 i 始终返回帧 i，但这样做需要对文件进行初始扫描。近似速度更快，因为它避免了扫描文件，但不太准确，因为它使用文件的元数据来计算 i 可能在哪里。了解更多[here](https://docs.pytorch.org/torchcodec/stable/generated_examples/approximate_mode.html#sphx-glr-generated-examples-approximate-mode-py)

视频 `Feature` 从视频文件中读取视频数据。

输入：视频功能接受以下输入：
- A `str`：视频文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：视频文件的路径（即允许随机访问）。
- 一个`dict`，带有钥匙：

  - `path`：数据集存储库中视频文件相对路径的字符串。
  - `bytes`：视频文件的字节数。

  这对于嵌入视频文件的 parquet 或 webdataset 文件非常有用。

- `torchcodec.decoders.VideoDecoder`：torchcodec 视频解码器对象。

输出：视频将输出数据作为`torchcodec.decoders.VideoDecoder`对象。

示例：

```py
>>> from datasets import Dataset, Video
>>> ds = Dataset.from_dict({"video":["path/to/Screen Recording.mov"]}).cast_column("video", Video())
>>> ds.features["video"]
Video(decode=True, id=None)
>>> ds[0]["video"]
<torchcodec.decoders._video_decoder.VideoDecoder object at 0x14a61e080>
>>> video = ds[0]["video"]
>>> video.get_frames_in_range(0, 10)
FrameBatch:
data (shape): torch.Size([10, 3, 50, 66])
pts_seconds: tensor([0.4333, 0.4333, 0.4333, 0.4333, 0.4333, 0.4333, 0.4333, 0.4333, 0.4333,
        0.4333], dtype=torch.float64)
duration_seconds: tensor([0.0167, 0.0167, 0.0167, 0.0167, 0.0167, 0.0167, 0.0167, 0.0167, 0.0167,
        0.0167], dtype=torch.float64)
>>> ds.cast_column('video', Video(decode=False))[0]["video]
{'bytes': None,
 'path': 'path/to/Screen Recording.mov'}
```

####cast_storage[[datasets.Video.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray, pyarrow.lib.ListArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/video.py#L242)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray, pa.ListArray]`) ：要转换的 PyArrow 数组。

**退货：** `pa.StructArray`

Video箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。将 Arrow 数组转换为 Video 箭头存储类型。
可以转换为Video pyarrow存储类型的Arrow类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.binary()` - 它必须包含视频字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要
- `pa.list(*)` - 它必须包含视频数组数据

#### 解码示例[[数据集.视频.解码示例]]

```python
decode_example(value: typing.Union[str, datasets.features.video.Example], token_per_repo_id: typing.Optional[dict[str, typing.Union[bool, str]]] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/video.py#L153)

**参数：**

value (`str` 或 `dict`) ：带有绝对视频文件路径的字符串，带有键的字典： - `path`：带有绝对或相对视频文件路径的字符串。 - `bytes`：视频文件的字节数。

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码视频文件，您可以传递字典 repo_id (`str`) -> 令牌（`bool` 或 `str`）。

**退货：**

`torchcodec.decoders.VideoDecoder`

将示例视频文件解码为视频数据。

#### embed_storage[[datasets.Video.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/video.py#L294)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。

token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) : 是否在数组中嵌入本地文件数据remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。例如。路径以 hf:// 或 https:// 开头的文件  

**返回：** `pa.StructArray`

Video箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将图像文件嵌入到 Arrow 数组中。

#### 编码示例[[数据集.Video.encode_example]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, datasets.features.video.Example, numpy.ndarray, ForwardRef('VideoDecoder')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/video.py#L105)

**参数：**

value (`str`、`np.ndarray`、`bytes`、`bytearray`、`VideoDecoder` 或 `dict`) ：作为视频功能输入传递的数据。

**退货：**

`dict` 带有“路径”和“字节”字段

将示例编码为 Arrow 的格式。

#### 展平[[数据集.Video.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/video.py#L229)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

### 网格[[数据集.网格]]

#### 数据集.Mesh[[数据集.Mesh]]

```python
datasets.Mesh(decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/mesh.py#L23)

**参数：**

解码（`bool`，默认为`True`）：是否解码网格数据。如果`False`，则以`{"path": mesh_path, "bytes": mesh_bytes}`格式返回底层字典。 Mesh 解码使用`trimesh`，支持`.glb`、`.gltf`、`.ply`、`.stl` 文件。

网格 `Feature` 从文件中读取 3D 网格数据。输入：网格功能接受以下输入：
- A `str`：网格文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：网格文件的路径（即允许随机访问）。
- 一个`dict`，带有钥匙：

  - `path`：网格文件到存档文件的相对路径的字符串。
  - `bytes`：网格文件的字节数。

  这对于嵌入网格文件的 parquet 或 webdataset 文件非常有用。

- `trimesh.Trimesh` 或 `trimesh.Scene`：3D 网格或场景对象。

输出：网格功能将数据输出为 `trimesh.Trimesh` 或 `trimesh.Scene` 对象。

####cast_storage[[datasets.Mesh.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/mesh.py#L162)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray]`) ：要转换的 PyArrow 数组。

**返回：** `pa.StructArray`

Mesh箭头存储类型中的Array，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将 Arrow 数组转换为 Mesh 箭头存储类型。
可以转换为 Mesh pyarrow 存储类型的 Arrow 类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.large_string()` - 它必须包含“路径”数据（如果可能的话将转换为字符串）
- `pa.binary()` - 它必须包含网格字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要

#### 解码示例[[datasets.Mesh.decode_example]]

```python
decode_example(value: dict, token_per_repo_id = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/mesh.py#L91)

**参数：**value (`dict`) ：带有键的字典： - `path`：带有绝对或相对网格文件路径的字符串。 - `bytes`：网格文件的字节数。

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码网格文件，您可以传递字典 repo_id (`str`) -> token (`bool` 或 `str`)。

**退货：**

`trimesh.Trimesh` 或 `trimesh.Scene`

解码示例网格文件。

#### embed_storage[[datasets.Mesh.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/mesh.py#L215)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。

token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) ：是否将本地文件数据嵌入到数组中。

remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。

**返回：** `pa.StructArray`

Mesh箭头存储类型中的Array，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将网格文件嵌入到 Arrow 数组中。

#### 编码示例[[datasets.Mesh.encode_example]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, ForwardRef('trimesh.Trimesh'), ForwardRef('trimesh.Scene')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/mesh.py#L57)

**参数：**

value (`str`、`bytes`、`dict`、`trimesh.Trimesh`或`trimesh.Scene`)：作为网格功能的输入传递的数据。

**退货：**

`dict` 带有“路径”和“字节”字段将示例编码为 Arrow 的格式。

#### 展平[[数据集.Mesh.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/mesh.py#L149)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

### Json[[数据集.Json]]

#### datasets.Json[[datasets.Json]]

```python
datasets.Json(decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1258)

JSON 对象的特征类型。

在底层，对象存储为 JSON 编码的字符串。

示例：

```py
>>> from datasets import Features, Json
>>> features = Features({'json': Json()})
>>> features
{'json': Json()}
```

```py
>>> from datasets import Dataset, Features, Json, List
>>> features = Features({"a": List(Json())})
>>> ds = Dataset.from_dict({"a": [[{"b": 0}, {"c": 0}]]}, features=features)
>>> # OR
>>> ds = Dataset.from_dict({"a": [[{"b": 0}, {"c": 0}]]}, on_mixed_types="use_json")
>>> ds.features
{'a': List(Json())}
>>> ds[0]
{'a': [{'b': 0}, {'c': 0}]}
>>> def f(x):
...     for y in x["a"]:
...         y["d"] = "foo"
...     return x
>>> ds = ds.map(f)
>>> ds.features
>>> ds[0]
{'a': [{'b': 0, 'd': 'foo'}, {'c': 0, 'd': 'foo'}]}
```

####cast_storage[[datasets.Json.cast_storage]]

```python
cast_storage(storage: Array)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/features.py#L1321)

**参数：**

storage (`Union[pa.StringArray, pa.IntegerArray]`) ：要转换的 PyArrow 数组。

**返回：** `pa.JsonArray`

`Json`箭头存储类型的数组。

将 Arrow 数组转换为 `Json` 箭头存储类型。

### Pdf[[数据集.Pdf]]

#### 数据集.Pdf[[数据集.Pdf]]

```python
datasets.Pdf(decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/pdf.py#L31)

**参数：**

解码（`bool`，默认为`True`）：是否解码pdf数据。如果`False`，则返回格式为`{"path": pdf_path, "bytes": pdf_bytes}`的底层字典。

**实验性的。**
Pdf `Feature` 从 pdf 文件中读取 pdf 文档。输入：Pdf 功能接受以下输入：
- A `str`：pdf 文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：pdf 文件的路径（即允许随机访问）。
- 一个`dict`，带有钥匙：
  - `path`：包含数据集存储库中 pdf 文件相对路径的字符串。
  - `bytes`：pdf 文件的字节数。
  这对于具有顺序访问的归档文件很有用。

- `pdfplumber.pdf.PDF`：pdfplumber pdf 对象。

示例：

```py
>>> from datasets import Dataset, Pdf
>>> ds = Dataset.from_dict({"pdf": ["path/to/pdf/file.pdf"]}).cast_column("pdf", Pdf())
>>> ds.features["pdf"]
Pdf(decode=True, id=None)
>>> ds[0]["pdf"]
<pdfplumber.pdf.PDF object at 0x7f8a1c2d8f40>
>>> ds = ds.cast_column("pdf", Pdf(decode=False))
>>> ds[0]["pdf"]
{'bytes': None,
'path': 'path/to/pdf/file.pdf'}
```

####cast_storage[[datasets.Pdf.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray, pyarrow.lib.ListArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/pdf.py#L183)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray, pa.ListArray]`) ：要转换的 PyArrow 数组。

**返回：** `pa.StructArray`

pdf中的数组箭头存储类型，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将 Arrow 数组转换为 Pdf 箭头存储类型。
可以转换为Pdf pyarrow存储类型的Arrow类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.binary()` - 它必须包含图像字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要
- `pa.list(*)` - 它必须包含pdf数组数据

#### 解码示例[[数据集.Pdf.解码示例]]

```python
decode_example(value: dict, token_per_repo_id = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/pdf.py#L113)

**参数：**value (`str` 或 `dict`) ：带有绝对 pdf 文件路径的字符串，带有键的字典： - `path`：带有绝对或相对 pdf 文件路径的字符串。 - `bytes`：pdf 文件的字节数。 

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码 pdf 文件，您可以传递字典 repo_id (`str`) -> 令牌（`bool` 或 `str`）。

**退货：**

`pdfplumber.pdf.PDF`

将示例 pdf 文件解码为 pdf 数据。

#### embed_storage[[数据集.Pdf.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/pdf.py#L220)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。

token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) : 是否在数组中嵌入本地文件数据  

remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。例如。路径以 hf:// 或 https:// 开头的文件  

**退货：** `pa.StructArray`

PDF箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将 PDF 文件嵌入到 Arrow 数组中。

#### 编码示例[[datasets.Pdf.encode_example]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, ForwardRef('pdfplumber.pdf.PDF')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/pdf.py#L78)

**参数：**value (`str`、`bytes`、`pdfplumber.pdf.PDF` 或 `dict`) ：作为 Pdf 功能的输入传递的数据。

**退货：**

`dict` 带有“路径”和“字节”字段

将示例编码为 Arrow 的格式。

#### 展平[[数据集.Pdf.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/pdf.py#L170)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

### Nifti[[数据集.Nifti]]

#### 数据集.Nifti[[数据集.Nifti]]

```python
datasets.Nifti(decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/nifti.py#L64)

**参数：**

解码（`bool`，默认为`True`）：是否解码NIfTI数据。如果`False`返回带有字节的字符串。解码示例时不支持`decode=False`。

**实验性的。**
Nifti `Feature` 读取 NIfTI 神经影像文件。

输入：Nifti 功能接受以下输入：
- A `str`：NIfTI 文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：NIfTI 文件的路径（即允许随机访问）。
- 一个`dict`，带有钥匙：
  - `path`：包含数据集存储库中 NIfTI 文件相对路径的字符串。
  - `bytes`：NIfTI 文件的字节数。
  这对于具有顺序访问的归档文件很有用。

- `nibabel` 图像对象（例如，`nibabel.nifti1.Nifti1Image`）。

示例：

```py
>>> from datasets import Dataset, Nifti
>>> ds = Dataset.from_dict({"nifti": ["path/to/file.nii.gz"]}).cast_column("nifti", Nifti())
>>> ds.features["nifti"]
Nifti(decode=True, id=None)
>>> ds[0]["nifti"]
<nibabel.nifti1.Nifti1Image object at 0x7f8a1c2d8f40>
>>> ds = ds.cast_column("nifti", Nifti(decode=False))
>>> ds[0]["nifti"]
{'bytes': None,
'path': 'path/to/file.nii.gz'}
```

####cast_storage[[datasets.Nifti.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray, pyarrow.lib.BinaryArray])
```[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/nifti.py#L298)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray, pa.BinaryArray]`) ：要转换的 PyArrow 数组。

**返回：** `pa.StructArray`

Nifti箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将 Arrow 数组转换为 Nifti 箭头存储类型。
可以转换为 Nifti pyarrow 存储类型的 Arrow 类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.binary()` - 它必须包含 NIfTI 字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要

#### 解码示例[[datasets.Nifti.decode_example]]

```python
decode_example(value: dict, token_per_repo_id = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/nifti.py#L150)

**参数：**

value (`str` 或 `dict`) ：具有绝对 NIfTI 文件路径的字符串，带有键的字典： - `path`：具有绝对或相对 NIfTI 文件路径的字符串。 - `bytes`：NIfTI 文件的字节数。 

token_per_repo_id (`dict`, *可选*) ：要从 Hub 上的私有存储库访问和解码 NIfTI 文件，您可以传递字典 repo_id (`str`) -> 令牌（`bool` 或 `str`）。

**退货：**

`nibabel.Nifti1Image` 对象

将示例 NIfTI 文件解码为 nibabel 图像对象。

#### embed_storage[[datasets.Nifti.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/nifti.py#L216)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) : 是否在数组中嵌入本地文件数据  

remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。例如。路径以 hf:// 或 https:// 开头的文件  

**返回：** `pa.StructArray`

NifTI箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。

将 NifTI 文件嵌入到 Arrow 数组中。

#### 编码示例[[datasets.Nifti.encode_example]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, ForwardRef('nib.Nifti1Image')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/nifti.py#L110)

**参数：**

value (`str`、`bytes`、`nibabel.Nifti1Image` 或 `dict`) ：作为 Nifti 功能的输入传递的数据。

**退货：**

`dict` 带有“路径”和“字节”字段

将示例编码为 Arrow 的格式。

#### 展平[[datasets.Nifti.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/nifti.py#L285)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

### BioSequence[[数据集.BioSequence]]

#### 数据集.BioSequence[[数据集.BioSequence]]

```python
datasets.BioSequence(format: str = 'fasta', decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_sequence.py#L44)

**参数：**

format (`str`，默认为`"fasta"`)：序列格式的名称，如`Bio.SeqIO`所理解。常见值为 `"fasta"`、`"fastq"` 和 `"genbank"`。解码（`bool`，默认为`True`）：是否对序列数据进行解码。如果`False`，则以`{"path": path, "bytes": bytes}`格式返回底层字典。

**实验性的。**
BioSequence `Feature` 从序列文件中读取生物序列记录。

序列文件保存一个或多个残基记录及其标识符和
注释。 FASTA、FASTQ 和 GenBank 在这个级别上形状相同，不同之处
仅在使用的解析器中，因此 `format` 选择解析器而不是类型。

输入：BioSequence 功能接受以下输入：
- A `str`：序列文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：序列文件的路径（即允许随机访问）。
- `dict`，带有钥匙：
  - `path`：数据集存储库中序列文件相对路径的字符串。
  - `bytes`：序列文件的字节数。
  这对于具有顺序访问的归档文件很有用。

- A`Bio.SeqRecord.SeqRecord`：biopython序列记录。

示例：

```py
>>> from datasets import Dataset, BioSequence
>>> ds = Dataset.from_dict({"seq": ["path/to/sequences.fasta"]}).cast_column("seq", BioSequence())
>>> ds.features["seq"]
BioSequence(format='fasta', decode=True)
>>> ds[0]["seq"]
SeqRecord(seq=Seq('ACGT'), id='seq1', name='seq1', description='seq1', dbxrefs=[])
>>> ds = ds.cast_column("seq", BioSequence(decode=False))
>>> ds[0]["seq"]
{'bytes': None,
'path': 'path/to/sequences.fasta'}
```

####cast_storage[[datasets.BioSequence.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_sequence.py#L199)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray]`) ：要转换的 PyArrow 数组。

**退货：** `pa.StructArray`

BioSequence箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。将 Arrow 数组转换为 BioSequence 箭头存储类型。
可以转换为 BioSequence pyarrow 存储类型的 Arrow 类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.binary()` - 它必须包含文件字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要

#### 解码示例[[数据集.BioSequence.解码示例]]

```python
decode_example(value: dict, token_per_repo_id = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_sequence.py#L132)

**参数：**

value (`str` 或 `dict`) ：具有绝对文件路径的字符串，或具有键的字典： - `path`：具有绝对或相对文件路径的字符串。 - `bytes`：文件的字节数。 

token_per_repo_id (`dict`, *可选*) ：要访问和解码 Hub 上的私有存储库中的文件，您可以传递字典 repo_id (`str`) -> 令牌（`bool` 或 `str`）。

**退货：**

`Bio.SeqRecord.SeqRecord`

将示例序列文件解码为 biopython 记录。

一个文件可能包含许多记录；这返回第一个，因为一行是一个
记录。使用打包的序列加载器将多记录文件扩展为
每条记录一行。

#### embed_storage[[datasets.BioSequence.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_sequence.py#L219)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) ：是否将本地文件数据嵌入到数组中。

remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。

**返回：** `pa.StructArray`

BioSequence 箭头存储类型中的数组。

将序列文件嵌入到 Arrow 数组中。

#### 编码示例[[datasets.BioSequence.encode_example]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, ForwardRef('SeqRecord')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_sequence.py#L99)

**参数：**

value (`str`、`bytes`、`Bio.SeqRecord.SeqRecord` 或 `dict`) ：作为输入传递到 BioSequence 功能的数据。

**退货：**

`dict` 带有“路径”和“字节”字段

将示例编码为 Arrow 的格式。

#### 展平[[datasets.BioSequence.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_sequence.py#L186)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

### BioStructure[[数据集.BioStructure]]

#### 数据集.BioStructure[[数据集.BioStructure]]

```python
datasets.BioStructure(format: str = 'pdb', decode: bool = True, id: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_structure.py#L48)

**参数：**

format (`str`，默认为`"pdb"`)：结构格式，`"pdb"`或`"mmcif"`。解码（`bool`，默认为`True`）：是否解码结构数据。如果`False`，则以`{"path": path, "bytes": bytes}`格式返回底层字典。

**实验性的。**
BioStructure `Feature` 从结构文件中读取大分子结构。

结构文件保存分子原子的三维坐标，
分为链和残基。 PDB 和 mmCIF 描述相同的对象并且
仅使用的解析器不同，因此 `format` 选择解析器而不是类型。

输入：BioStructure 功能接受以下输入：
- A `str`：结构文件的绝对路径（即允许随机访问）。
- A `pathlib.Path`：结构文件的路径（即允许随机访问）。
- 一个`dict`，带有钥匙：
  - `path`：数据集存储库中结构文件相对路径的字符串。
  - `bytes`：结构文件的字节数。
  这对于具有顺序访问的归档文件很有用。

- A `Bio.PDB.Structure.Structure`：biopython 结构。

示例：

```py
>>> from datasets import Dataset, BioStructure
>>> ds = Dataset.from_dict({"st": ["path/to/1abc.pdb"]}).cast_column("st", BioStructure())
>>> ds.features["st"]
BioStructure(format='pdb', decode=True)
>>> ds[0]["st"]
<Structure id=1abc>
>>> ds = ds.cast_column("st", BioStructure(decode=False))
>>> ds[0]["st"]
{'bytes': None,
'path': 'path/to/1abc.pdb'}
```

####cast_storage[[datasets.BioStructure.cast_storage]]

```python
cast_storage(storage: typing.Union[pyarrow.lib.StringArray, pyarrow.lib.StructArray])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_structure.py#L204)

**参数：**

storage (`Union[pa.StringArray, pa.StructArray]`) ：要转换的 PyArrow 数组。

**退货：** `pa.StructArray`

BioStructure箭头存储类型中的数组，即
`pa.struct({"bytes": pa.binary(), "path": pa.string()})`。将 Arrow 数组转换为 BioStructure 箭头存储类型。
可以转换为 BioStructure pyarrow 存储类型的 Arrow 类型有：

- `pa.string()` - 它必须包含“路径”数据
- `pa.binary()` - 它必须包含文件字节
- `pa.struct({"bytes": pa.binary()})`
- `pa.struct({"path": pa.string()})`
- `pa.struct({"bytes": pa.binary(), "path": pa.string()})` - 顺序并不重要

#### 解码示例[[数据集.BioStructure.解码示例]]

```python
decode_example(value: dict, token_per_repo_id = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_structure.py#L138)

**参数：**

value (`str` 或 `dict`) ：具有绝对文件路径的字符串，或具有键的字典： - `path`：具有绝对或相对文件路径的字符串。 - `bytes`：文件的字节数。 

token_per_repo_id (`dict`, *可选*) ：要访问和解码 Hub 上的私有存储库中的文件，您可以传递字典 repo_id (`str`) -> 令牌（`bool` 或 `str`）。

**退货：**

`Bio.PDB.Structure.Structure`

将示例结构文件解码为 biopython 结构。

#### embed_storage[[datasets.BioStructure.embed_storage]]

```python
embed_storage(storage: StructArray, token_per_repo_id = None, local_files: bool = True, remote_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_structure.py#L224)

**参数：**

storage (`pa.StructArray`) ：要嵌入的 PyArrow 数组。

token_per_repo_id (`dict`，可选)：字典 repo_id -> 用于获取文件字节的令牌。

local_files (`bool`, 默认为`True`) ：是否将本地文件数据嵌入到数组中。remote_files (`bool`, 默认为`True`) : 是否在数组中嵌入远程文件数据。

**返回：** `pa.StructArray`

BioStructure 箭头存储类型中的数组。

将结构文件嵌入到 Arrow 数组中。

#### 编码示例[[数据集.BioStructure.encode_example]]

```python
encode_example(value: typing.Union[str, bytes, bytearray, dict, ForwardRef('Structure')])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_structure.py#L105)

**参数：**

value (`str`、`bytes`、`Bio.PDB.Structure.Structure` 或 `dict`) ：作为输入传递到 BioStructure 功能的数据。

**退货：**

`dict` 带有“路径”和“字节”字段

将示例编码为 Arrow 的格式。

#### 展平[[datasets.BioStructure.展平]]

```python
flatten()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/features/bio_structure.py#L191)

如果处于可解码状态，则返回特征本身，否则将特征平铺到字典中。

## 文件系统[[datasets.filesystems.is_remote_filesystem]]

#### datasets.filesystems.is_remote_filesystem[[datasets.filesystems.is_remote_filesystem]]

```python
datasets.filesystems.is_remote_filesystem(fs: AbstractFileSystem)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/filesystems/__init__.py#L33)

**参数：**

fs (`fsspec.spec.AbstractFileSystem`) ：Python 文件系统的抽象超类，例如`fsspec.filesystem('file')` 或 `s3fs.S3FileSystem`。

检查 `fs` 是否是远程文件系统。

## 指纹[[datasets.fingerprint.Hasher]]

#### datasets.fingerprint.Hasher[[datasets.fingerprint.Hasher]]

```python
datasets.fingerprint.Hasher()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/fingerprint.py#L196)

接受 python 对象作为输入的哈希器。### 加载方法
https://huggingface.co/docs/datasets/v5.2.0/package_reference/loading_methods.md