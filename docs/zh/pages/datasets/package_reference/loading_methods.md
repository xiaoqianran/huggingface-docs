<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加载方法

列出和加载数据集的方法：

## 数据集[[datasets.load_dataset]]

#### datasets.load_dataset[[datasets.load_dataset]]

```python
datasets.load_dataset(path: str, name: typing.Optional[str] = None, data_dir: typing.Optional[str] = None, data_files: typing.Union[str, collections.abc.Sequence[str], collections.abc.Mapping[str, typing.Union[str, collections.abc.Sequence[str]]], NoneType] = None, split: typing.Union[str, datasets.splits.Split, list[str], list[datasets.splits.Split], NoneType] = None, cache_dir: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, download_mode: typing.Union[datasets.download.download_manager.DownloadMode, str, NoneType] = None, verification_mode: typing.Union[datasets.utils.info_utils.VerificationMode, str, NoneType] = None, keep_in_memory: typing.Optional[bool] = None, save_infos: bool = False, revision: typing.Union[datasets.utils.version.Version, str, NoneType] = None, token: typing.Union[bool, str, NoneType] = None, streaming: bool = False, num_proc: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/load.py#L1446)

**参数：**

path (`str`) ：数据集的路径或名称。  - 如果 `path` 是 HF hub 上的数据集存储库（使用 `huggingface_hub.list_datasets` 列出所有可用数据集） -> 从存储库中支持的文件（csv、json、parquet 等）加载数据集，例如`'username/dataset_name'`，HF 集线器上包含数据文件的数据集存储库。  - 如果 `path` 是 HF Hub 上存储桶中的目录（使用 `huggingface_hub.list_buckets` 列出您的存储桶） -> 从目录中支持的文件（csv、json、parquet 等）加载数据集，例如`'buckets/username/bucket_name/my_dataset'`。  - 如果 `path` 是本地目录 -> 从目录中支持的文件（csv、json、parquet 等）加载数据集，例如`'./path/to/directory/with/my/csv/data'`。  - 如果 `path` 是数据集构建器的名称，并且指定了 `data_files` 或 `data_dir`（可用构建器为“json”、“csv”、“parquet”、“arrow”、“text”、“xml”、“webdataset”、“imagefolder”、“audiofolder”、“videofolder”、“meshfolder”） -> 从文件加载数据集在 `data_files` 或 `data_dir` 例如`'parquet'`。  使用像 `'hf://datasets/username/dataset_name'` 这样的 `hf://` 路径仅允许远程。使用绝对路径仅允许本地。name (`str`, *可选*) ：定义数据集配置的名称。

data_dir (`str`, *可选*) ：定义数据集配置的`data_dir`。如果为通用构建器（csv、文本等）或 Hub 数据集指定且 `data_files` 为 `None`，则行为等同于将 `os.path.join(data_dir, **)` 作为 `data_files` 传递以引用目录中的所有文件。

data_files（`str`或`Sequence`或`Mapping`，*可选*）：源数据文件的路径。

split (`Split` 或 `str`) ：要加载数据的哪个分割。如果`None`，将返回包含所有分割的`dict`（通常是`datasets.Split.TRAIN`和`datasets.Split.TEST`）。如果给出，将返回单个数据集。可以像张量流数据集中一样组合和指定分割。

cache_dir (`str`, *可选*) : 读取/写入数据的目录。默认为 `"~/.cache/huggingface/datasets"`。

features (`Features`, *可选*) ：设置用于此数据集的特征类型。

download_config ([DownloadConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadConfig), *可选*) : 具体下载配置参数。

download_mode（[DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode)或`str`，默认为`REUSE_DATASET_IF_EXISTS`）：下载/生成模式。

verify_mode（[VerificationMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.VerificationMode)或`str`，默认为`BASIC_CHECKS`）：验证模式确定对下载/处理的数据集信息运行的检查（校验和/大小/分割/...）。keep_in_memory (`bool`, 默认为`None`) ：是否将数据集复制到内存中。如果`None`，则数据集不会复制到内存中，除非通过将`datasets.config.IN_MEMORY_MAX_SIZE`设置为非零来显式启用。请参阅[improve performance](../cache#improve-performance)部分了解更多详细信息。

revision（[Version](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.Version)或`str`，*可选*）：要加载的数据集的版本。由于数据集在数据集中心上有自己的 git 存储库，因此默认版本“main”对应于它们的“main”分支。您可以使用数据集存储库的提交 SHA 或 git 标签来指定与默认“main”不同的版本。

令牌（`str` 或 `bool`，*可选*）：可选字符串或布尔值，用作数据集中心上远程文件的承载令牌。如果`True`，或者不指定，将从`"~/.huggingface"`获取token。Streaming（`bool`，默认为`False`）：如果设置为`True`，则不下载数据文件。相反，它在迭代数据集时逐步流式传输数据。在这种情况下，会返回 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 或 [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)。  请注意，流式处理适用于使用支持迭代的数据格式的数据集，例如 txt、csv、jsonl。 Json文件可以完整下载。还支持从远程 zip 或 gzip 文件进行流式传输，但尚不支持 rar 和 xz 等其他压缩格式。 tgz 格式不允许流式传输。

num_proc (`int`, *可选*, 默认为`None`) : 本地下载和生成数据集时的进程数。默认情况下禁用多处理。  

storage_options（`dict`，*可选*，默认为`None`）：**实验性**。要传递到数据集文件系统后端的键/值对（如果有）。  

- ****config_kwargs** （附加关键字参数）：要传递到 `BuilderConfig` 并在 [DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder) 中使用的关键字参数。

**退货：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

- 如果`split`不是`None`：请求的数据集，
- 如果 `split` 是 `None`，则每次拆分都有 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)。

或 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 或 [IterableDatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)：如果 `streaming=True`- 如果`split`不是`None`，则请求数据集
- 如果 `split` 是 `None`，则每次拆分都有 `~datasets.streaming.IterableDatasetDict`。

从 Hugging Face Hub 或本地数据集加载数据集。

您可以在[Hub](https://huggingface.co/datasets)或`huggingface_hub.list_datasets`上找到数据集列表。

数据集是一个目录，其中包含一些通用格式（JSON、CSV、Parquet 等）的数据文件，并且可能包含
通用结构（Webdataset、ImageFolder、AudioFolder、VideoFolder、MeshFolder 等）

该函数在底层执行以下操作：

1. 加载数据集生成器：

   * 查找数据集中最常见的数据格式并选择其关联的构建器（JSON、CSV、Parquet、Webdataset、ImageFolder、AudioFolder、MeshFolder 等）
   * 根据文件和目录名称或 YAML 配置查找哪个文件进入哪个分割（例如训练/测试）
   * 也可以手动指定 `data_files` 以及要使用的数据集构建器（例如“parquet”）。

2. 运行数据集生成器：

   一般情况下：

   * 如果本地或缓存中尚未提供数据文件，则从数据集中下载数据文件。
   * 处理并缓存类型化箭头表中的数据集以进行缓存。箭头表是任意长的类型表，可以存储嵌套对象并映射到 numpy/pandas/python 泛型类型。
     它们可以直接从磁盘访问、加载到 RAM 中甚至通过网络进行流式传输。

   在流媒体情况下：

   * 不要下载或缓存任何东西。相反，数据集是延迟加载的，并且在迭代时会实时流式传输。

3. 返回根据`split`中请求的分割构建的数据集（默认：全部）。

示例：

从 Hugging Face Hub 加载数据集：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset('cornell-movie-review-data/rotten_tomatoes', split='train')

# Load a subset or dataset configuration (here 'sst2')
>>> from datasets import load_dataset
>>> ds = load_dataset('nyu-mll/glue', 'sst2', split='train')

# Manual mapping of data files to splits
>>> data_files = {'train': 'train.csv', 'test': 'test.csv'}
>>> ds = load_dataset('namespace/your_dataset_name', data_files=data_files)

# Manual selection of a directory to load
>>> ds = load_dataset('namespace/your_dataset_name', data_dir='folder_name')
```

从 Hugging Face Hub 上的存储桶加载数据集：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset('buckets/username/bucket_name/rotten_tomatoes', split='train')
```

加载本地数据集：

```py
# Load a CSV file
>>> from datasets import load_dataset
>>> ds = load_dataset('csv', data_files='path/to/local/my_dataset.csv')

# Load a JSON file
>>> from datasets import load_dataset
>>> ds = load_dataset('json', data_files='path/to/local/my_dataset.json')
```

加载[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset('cornell-movie-review-data/rotten_tomatoes', split='train', streaming=True)
```

使用 `ImageFolder` 数据集生成器加载图像数据集：

```py
>>> from datasets import load_dataset
>>> ds = load_dataset('imagefolder', data_dir='/path/to/images', split='train')
```

#### datasets.load_from_disk[[datasets.load_from_disk]]

```python
datasets.load_from_disk(dataset_path: typing.Union[str, bytes, os.PathLike], keep_in_memory: typing.Optional[bool] = None, storage_options: typing.Optional[dict] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/load.py#L1704)

**参数：**

dataset_path (`path-like`) ：[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)目录的路径（例如`"dataset/train"`）或远程URI（例如`"s3://my-bucket/dataset/train"`），将从中加载数据集/数据集字典。

keep_in_memory (`bool`, 默认为`None`) ：是否将数据集复制到内存中。如果`None`，则数据集不会复制到内存中，除非通过将`datasets.config.IN_MEMORY_MAX_SIZE`设置为非零来显式启用。请参阅[improve performance](../cache#improve-performance)部分了解更多详细信息。storage_options (`dict`, *可选*) ：要传递到文件系统后端的键/值对（如果有）。  

**返回：** [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

- 如果`dataset_path`是数据集目录的路径：请求的数据集。
- 如果`dataset_path`是数据集字典目录的路径，则每个分割都有一个[DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)。

从数据集目录加载之前使用[save_to_disk()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.save_to_disk)保存的数据集，或者
来自使用`fsspec.spec.AbstractFileSystem`的任何实现的文件系统。

示例：

```py
>>> from datasets import load_from_disk
>>> ds = load_from_disk('path/to/dataset/directory')
```

#### datasets.load_dataset_builder[[datasets.load_dataset_builder]]

```python
datasets.load_dataset_builder(path: str, name: typing.Optional[str] = None, data_dir: typing.Optional[str] = None, data_files: typing.Union[str, collections.abc.Sequence[str], collections.abc.Mapping[str, typing.Union[str, collections.abc.Sequence[str]]], NoneType] = None, cache_dir: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, download_mode: typing.Union[datasets.download.download_manager.DownloadMode, str, NoneType] = None, revision: typing.Union[datasets.utils.version.Version, str, NoneType] = None, token: typing.Union[bool, str, NoneType] = None, storage_options: typing.Optional[dict] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/load.py#L1187)

**参数：**path (`str`) ：数据集的路径或名称。  - 如果 `path` 是 HF hub 上的数据集存储库（使用 `huggingface_hub.list_datasets` 列出所有可用数据集） -> 从存储库中支持的文件（csv、json、parquet 等）加载数据集构建器，例如`'username/dataset_name'`，HF 集线器上包含数据文件的数据集存储库。  - 如果 `path` 是 HF Hub 上存储桶中的目录（使用 `huggingface_hub.list_buckets` 列出您的存储桶） -> 从目录中支持的文件（csv、json、parquet 等）加载数据集，例如`'buckets/username/bucket_name/my_dataset'`。  - 如果 `path` 是本地目录 -> 从目录中支持的文件（csv、json、parquet 等）加载数据集构建器，例如`'./path/to/directory/with/my/csv/data'`。  - 如果 `path` 是数据集构建器的名称，并且指定了 `data_files` 或 `data_dir`（可用构建器为“json”、“csv”、“parquet”、“arrow”、“text”、“xml”、“webdataset”、“imagefolder”、“audiofolder”、“videofolder”、“meshfolder”） -> 加载数据集来自 `data_files` 或 `data_dir` 中的文件的构建器，例如`'parquet'`。  使用像 `'hf://datasets/username/dataset_name'` 这样的 `hf://` 路径仅允许远程。使用绝对路径仅允许本地。 

name (`str`, *可选*) ：定义数据集配置的名称。data_dir (`str`, *可选*) ：定义数据集配置的`data_dir`。如果为通用构建器（csv、文本等）或 Hub 数据集指定且 `data_files` 为 `None`，则行为等同于将 `os.path.join(data_dir, **)` 作为 `data_files` 传递以引用目录中的所有文件。

data_files（`str`或`Sequence`或`Mapping`，*可选*）：源数据文件的路径。

cache_dir (`str`, *可选*) : 读取/写入数据的目录。默认为`"~/.cache/huggingface/datasets"`。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*) ：设置用于此数据集的特征类型。

download_config ([DownloadConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadConfig), *可选*) : 具体下载配置参数。

download_mode（[DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode)或`str`，默认为`REUSE_DATASET_IF_EXISTS`）：下载/生成模式。

revision（[Version](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.Version)或`str`，*可选*）：要加载的数据集的版本。由于数据集在数据集中心上有自己的 git 存储库，因此默认版本“main”对应于它们的“main”分支。您可以使用数据集存储库的提交 SHA 或 git 标签来指定与默认“main”不同的版本。

token（`str` 或 `bool`，*可选*）：可选字符串或布尔值，用作数据集中心上远程文件的承载令牌。如果`True`，或者不指定，将从`"~/.huggingface"`获取token。storage_options（`dict`，*可选*，默认为`None`）：**实验性**。要传递到数据集文件系统后端的键/值对（如果有）。   

- ****config_kwargs** （附加关键字参数）：要传递到 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 并在 [DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder) 中使用的关键字参数。

**退货：**

[DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder)

加载数据集生成器，可用于：

- 检查构建数据集所需的一般信息（缓存目录、配置、数据集信息、功能、数据文件等）
- 下载数据集并将其准备为缓存中的 Arrow 文件
- 无需下载或缓存任何内容即可获取流数据集

您可以在[Hub](https://huggingface.co/datasets)或`huggingface_hub.list_datasets`上找到数据集列表。

数据集是一个目录，其中包含一些通用格式（JSON、CSV、Parquet 等）的数据文件，并且可能包含
通用结构（Webdataset、ImageFolder、AudioFolder、VideoFolder、MeshFolder 等）

示例：

```py
>>> from datasets import load_dataset_builder
>>> ds_builder = load_dataset_builder('cornell-movie-review-data/rotten_tomatoes')
>>> ds_builder.info.features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
```

#### datasets.get_dataset_config_names[[datasets.get_dataset_config_names]]

```python
datasets.get_dataset_config_names(path: str, revision: typing.Union[datasets.utils.version.Version, str, NoneType] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, download_mode: typing.Union[datasets.download.download_manager.DownloadMode, str, NoneType] = None, data_files: typing.Union[str, list, dict, NoneType] = None, **download_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/inspect.py#L109)

**参数：**path (`str`) ：数据集存储库的路径。可以是： - 包含数据文件的数据集目录的本地路径，例如`'./dataset/squad'` - Hugging Face Hub 上的数据集标识符（列出带有 `huggingface_hub.list_datasets` 的所有可用数据集和 ID），例如`'rajpurkar/squad'`、`'nyu-mll/glue'` 或``'openai/webtext'`

revision (`Union[str, datasets.Version]`, *可选*) ：如果指定，数据集模块将从该版本的数据集存储库加载。默认情况下： - 它设置为库的本地版本。 - 如果本地版本的库不可用，它也会尝试从主分支加载它。指定与本地库版本不同的版本可能会导致兼容性问题。

download_config ([DownloadConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadConfig), *可选*) : 具体下载配置参数。

download_mode（[DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode)或`str`，默认为`REUSE_DATASET_IF_EXISTS`）：下载/生成模式。

data_files (`Union[Dict, List, str]`, *可选*) ：定义数据集配置的data_files。

- ****download_kwargs**（附加关键字参数）：[DownloadConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadConfig)的可选属性，如果提供，它将覆盖`download_config`中的属性，例如`token`。

获取特定数据集的可用配置名称列表。

示例：

```py
>>> from datasets import get_dataset_config_names
>>> get_dataset_config_names("nyu-mll/glue")
['cola',
 'sst2',
 'mrpc',
 'qqp',
 'stsb',
 'mnli',
 'mnli_mismatched',
 'mnli_matched',
 'qnli',
 'rte',
 'wnli',
 'ax']
```#### datasets.get_dataset_infos[[datasets.get_dataset_infos]]

```python
datasets.get_dataset_infos(path: str, data_files: typing.Union[str, list, dict, NoneType] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, download_mode: typing.Union[datasets.download.download_manager.DownloadMode, str, NoneType] = None, revision: typing.Union[datasets.utils.version.Version, str, NoneType] = None, token: typing.Union[bool, str, NoneType] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/inspect.py#L42)

**参数：**

path (`str`) ：数据集存储库的路径。可以是： - 包含数据文件的数据集目录的本地路径，例如`'./dataset/squad'` - Hugging Face Hub 上的数据集标识符（列出带有 `huggingface_hub.list_datasets` 的所有可用数据集和 ID），例如`'rajpurkar/squad'`、`'nyu-mll/glue'` 或``'openai/webtext'`

revision (`Union[str, datasets.Version]`, *可选*) ：如果指定，数据集模块将从该版本的数据集存储库加载。默认情况下： - 它设置为库的本地版本。 - 如果本地版本的库不可用，它也会尝试从主分支加载它。指定与本地库版本不同的版本可能会导致兼容性问题。

download_config ([DownloadConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadConfig), *可选*) : 具体下载配置参数。

download_mode（[DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode)或`str`，默认为`REUSE_DATASET_IF_EXISTS`）：下载/生成模式。

data_files (`Union[Dict, List, str]`, *可选*) ：定义数据集配置的data_files。令牌（`str` 或 `bool`，*可选*）：可选字符串或布尔值，用作数据集中心上远程文件的承载令牌。如果`True`，或者不指定，将从`"~/.huggingface"`获取token。

- ****config_kwargs** （附加关键字参数）：构建器类的可选属性，如果提供，它将覆盖这些属性。

获取有关数据集的元信息，以将配置名称映射到 DatasetInfoDict 的字典形式返回。

示例：

```py
>>> from datasets import get_dataset_infos
>>> get_dataset_infos('cornell-movie-review-data/rotten_tomatoes')
{'default': DatasetInfo(description="Movie Review Dataset.
 is a dataset of containing 5,331 positive and 5,331 negative processed
ences from Rotten Tomatoes movie reviews...), ...}
```

#### datasets.get_dataset_split_names[[datasets.get_dataset_split_names]]

```python
datasets.get_dataset_split_names(path: str, config_name: typing.Optional[str] = None, data_files: typing.Union[str, collections.abc.Sequence[str], collections.abc.Mapping[str, typing.Union[str, collections.abc.Sequence[str]]], NoneType] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, download_mode: typing.Union[datasets.download.download_manager.DownloadMode, str, NoneType] = None, revision: typing.Union[datasets.utils.version.Version, str, NoneType] = None, token: typing.Union[bool, str, NoneType] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/inspect.py#L295)

**参数：**

path (`str`) ：数据集存储库的路径。可以是： - 包含数据文件的数据集目录的本地路径，例如`'./dataset/squad'` - Hugging Face Hub 上的数据集标识符（列出所有可用的数据集和带有 `huggingface_hub.list_datasets` 的 id），例如`'rajpurkar/squad'`、`'nyu-mll/glue'` 或``'openai/webtext'`

config_name (`str`, *可选*) ：定义数据集配置的名称。

data_files（`str`或`Sequence`或`Mapping`，*可选*）：源数据文件的路径。

download_config ([DownloadConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadConfig), *可选*) : 具体下载配置参数。

download_mode（[DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode)或`str`，默认为`REUSE_DATASET_IF_EXISTS`）：下载/生成模式。revision（[Version](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.Version)或`str`，*可选*）：要加载的数据集的版本。由于数据集在数据集中心上有自己的 git 存储库，因此默认版本“main”对应于它们的“main”分支。您可以使用数据集存储库的提交 SHA 或 git 标签来指定与默认“main”不同的版本。

令牌（`str` 或 `bool`，*可选*）：可选字符串或布尔值，用作数据集中心上远程文件的承载令牌。如果`True`，或者不指定，将从`"~/.huggingface"`获取token。

- ****config_kwargs** （附加关键字参数）：构建器类的可选属性，如果提供，它将覆盖这些属性。

获取特定配置和数据集的可用拆分列表。

示例：

```py
>>> from datasets import get_dataset_split_names
>>> get_dataset_split_names('cornell-movie-review-data/rotten_tomatoes')
['train', 'validation', 'test']
```

## 来自文件

用于加载数据文件的配置。
它们在加载本地文件或数据集存储库时使用：

- 本地文件：`load_dataset("parquet", data_dir="path/to/data/dir")`
- 数据集存储库：`load_dataset("allenai/c4")`

您可以将参数传递给`load_dataset`来配置数据加载。
例如，您可以指定 `sep` 参数来定义用于加载数据的 [CsvConfig](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.csv.CsvConfig)：

```python
load_dataset("csv", data_dir="path/to/data/dir", sep="\t")
```

### 文本[[datasets.packaged_modules.text.TextConfig]]#### datasets.packaged_modules.text.TextConfig[[datasets.packaged_modules.text.TextConfig]]

```python
datasets.packaged_modules.text.TextConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, encoding: str = 'utf-8', encoding_errors: typing.Optional[str] = None, chunksize: int = 10485760, keep_linebreaks: bool = False, sample_by: typing.Literal['line', 'paragraph', 'document'] = 'line')
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/text/text.py#L17)

**参数：**

功能：（`Features`，*可选*）：将数据投射到`features`。

编码：（`str`，默认为“utf-8”）：解码文件的编码。

coding_errors ：（`str`，*可选*）：定义在编码错误时要执行的操作的参数。这与`open()`中的`error`参数相同。

chunksize ：（`Features`，*可选*，默认为“10MB”）：读取数据的块大小。

keep_linebreaks : (`bool`,默认为False)：是否保留换行符。

Sample_by (`Literal["line", "paragraph", "document"]`, 默认为 "line") : 是否按行、段落或文档加载数据。默认情况下，数据集中的一行 = 一行。

文本文件的 BuilderConfig。

#### datasets.packaged_modules.text.Text[[datasets.packaged_modules.text.Text]]

```python
datasets.packaged_modules.text.Text(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/text/text.py#L45)

### CSV[[datasets.packaged_modules.csv.CsvConfig]]

#### datasets.packaged_modules.csv.CsvConfig[[datasets.packaged_modules.csv.CsvConfig]]

```python
datasets.packaged_modules.csv.CsvConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, sep: str = ',', delimiter: typing.Optional[str] = None, header: typing.Union[int, list[int], str, NoneType] = 'infer', names: typing.Optional[list[str]] = None, column_names: typing.Optional[list[str]] = None, index_col: typing.Union[int, str, list[int], list[str], NoneType] = None, usecols: typing.Union[list[int], list[str], NoneType] = None, prefix: typing.Optional[str] = None, mangle_dupe_cols: bool = True, engine: typing.Optional[typing.Literal['c', 'python', 'pyarrow']] = None, converters: dict = None, true_values: typing.Optional[list] = None, false_values: typing.Optional[list] = None, skipinitialspace: bool = False, skiprows: typing.Union[int, list[int], NoneType] = None, nrows: typing.Optional[int] = None, na_values: typing.Union[str, list[str], NoneType] = None, keep_default_na: bool = True, na_filter: bool = True, verbose: bool = False, skip_blank_lines: bool = True, thousands: typing.Optional[str] = None, decimal: str = '.', lineterminator: typing.Optional[str] = None, quotechar: str = '"', quoting: int = 0, escapechar: typing.Optional[str] = None, comment: typing.Optional[str] = None, encoding: typing.Optional[str] = None, dialect: typing.Optional[str] = None, error_bad_lines: bool = True, warn_bad_lines: bool = True, skipfooter: int = 0, doublequote: bool = True, memory_map: bool = False, float_precision: typing.Optional[str] = None, chunksize: int = 10000, features: typing.Optional[datasets.features.features.Features] = None, encoding_errors: typing.Optional[str] = 'strict', on_bad_lines: typing.Literal['error', 'warn', 'skip'] = 'error', date_format: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/csv/csv.py#L25)

CSV 的 BuilderConfig。

#### datasets.packaged_modules.csv.Csv[[datasets.packaged_modules.csv.Csv]]

```python
datasets.packaged_modules.csv.Csv(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/csv/csv.py#L145)

### JSON[[datasets.packaged_modules.json.JsonConfig]]#### datasets.packaged_modules.json.JsonConfig[[datasets.packaged_modules.json.JsonConfig]]

```python
datasets.packaged_modules.json.JsonConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, encoding: str = 'utf-8', encoding_errors: typing.Optional[str] = None, field: typing.Optional[str] = None, use_threads: bool = True, block_size: typing.Optional[int] = None, chunksize: int = 10485760, newlines_in_values: typing.Optional[bool] = None, on_mixed_types: typing.Optional[typing.Literal['use_json']] = 'use_json', parse_agent_traces: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/json/json.py#L46)

JSON 的 BuilderConfig。

#### datasets.Json[[datasets.Json]]

```python
datasets.Json(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/json/json.py#L64)

### XML[[datasets.packaged_modules.xml.XmlConfig]]

#### datasets.packaged_modules.xml.XmlConfig[[datasets.packaged_modules.xml.XmlConfig]]

```python
datasets.packaged_modules.xml.XmlConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, encoding: str = 'utf-8', encoding_errors: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/xml/xml.py#L15)

xml 文件的 BuilderConfig。

#### datasets.packaged_modules.xml.Xml[[datasets.packaged_modules.xml.Xml]]

```python
datasets.packaged_modules.xml.Xml(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/xml/xml.py#L23)

### Parquet[[datasets.packaged_modules.parquet.ParquetConfig]]

#### datasets.packaged_modules.parquet.ParquetConfig[[datasets.packaged_modules.parquet.ParquetConfig]]

```python
datasets.packaged_modules.parquet.ParquetConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, batch_size: typing.Optional[int] = None, columns: typing.Optional[list[str]] = None, features: typing.Optional[datasets.features.features.Features] = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, fragment_scan_options: typing.Optional[pyarrow._dataset_parquet.ParquetFragmentScanOptions] = None, on_bad_files: typing.Literal['error', 'warn', 'skip'] = 'error')
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/parquet/parquet.py#L20)

**参数：**

batch_size (`int`, *可选*) ：要迭代的 RecordBatches 的大小。默认值是行组大小（由第一个行组定义）。

columns (`list[str]`, *可选*) ：要加载的列列表，其他列将被忽略。默认情况下加载所有列。

功能：（`Features`，*可选*）：将数据投射到`features`。过滤器（`Union[pyarrow.dataset.Expression, list[tuple], list[list[tuple]]]`，*可选*）：仅返回与过滤器匹配的行。如果可能，谓词将被下推以利用数据源中找到的分区信息或内部元数据，例如镶木地板统计。否则，在生成之前过滤加载的 RecordBatches。

fragment_scan_options（`pyarrow.dataset.ParquetFragmentScanOptions`，*可选*）：Parquet 片段的扫描特定选项。这对于配置缓冲和缓存特别有用。  

on_bad_files (`Literal["error", "warn", "skip"]`，*可选*，默认为“错误”) ：指定遇到坏文件（无法读取的文件）时执行的操作。允许的值为： *“错误”，遇到错误文件时引发异常。 *“警告”，遇到坏文件时发出警告并跳过该文件。 *“跳过”，跳过坏文件，遇到坏文件时不会引发或警告。  

Parquet 的 BuilderConfig。

示例：

加载列的子集：

```python
>>> ds = load_dataset(parquet_dataset_id, columns=["col_0", "col_1"])
```

流式传输数据并有效过滤数据，可能会跳过整个文件或行组：

```python
>>> filters = [("col_0", "==", 0)]
>>> ds = load_dataset(parquet_dataset_id, streaming=True, filters=filters)
```

将流式传输时的最小请求大小从 32MiB（默认）增加到 128MiB 并启用预取：

```python
>>> import pyarrow
>>> import pyarrow.dataset
>>> fragment_scan_options = pyarrow.dataset.ParquetFragmentScanOptions(
...     cache_options=pyarrow.CacheOptions(
...         prefetch_limit=1,
...         range_size_limit=128 << 20
...     ),
... )
>>> ds = load_dataset(parquet_dataset_id, streaming=True, fragment_scan_options=fragment_scan_options)
```

#### datasets.packaged_modules.parquet.Parquet[[datasets.packaged_modules.parquet.Parquet]]```python
datasets.packaged_modules.parquet.Parquet(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/parquet/parquet.py#L93)

### 箭头[[datasets.packaged_modules.arrow.ArrowConfig]]

#### datasets.packaged_modules.arrow.ArrowConfig[[datasets.packaged_modules.arrow.ArrowConfig]]

```python
datasets.packaged_modules.arrow.ArrowConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/arrow/arrow.py#L15)

Arrow 的 BuilderConfig。

#### datasets.packaged_modules.arrow.Arrow[[datasets.packaged_modules.arrow.Arrow]]

```python
datasets.packaged_modules.arrow.Arrow(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/arrow/arrow.py#L24)

### Vortex[[datasets.packaged_modules.vortex.VortexConfig]]

#### datasets.packaged_modules.vortex.VortexConfig[[datasets.packaged_modules.vortex.VortexConfig]]

```python
datasets.packaged_modules.vortex.VortexConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, batch_size: typing.Optional[int] = None, columns: typing.Optional[list[str]] = None, features: typing.Optional[datasets.features.features.Features] = None, filters: typing.Union[ForwardRef('vortex.expr.Expr'), list[tuple], list[list[tuple]], NoneType] = None, on_bad_files: typing.Literal['error', 'warn', 'skip'] = 'error')
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/vortex/vortex.py#L54)

**参数：**

batch_size (`int`, *可选*) ：要迭代的 RecordBatches 的大小。默认值由涡流扫描仪定义。

columns (`list[str]`, *可选*) ：要加载的列列表，其他列将被忽略。默认情况下加载所有列。

功能：（`Features`，*可选*）：将数据投射到`features`。过滤器（`Union[vortex.expr.Expr, list[tuple], list[list[tuple]]]`，*可选*）：仅返回与过滤器匹配的行。谓词被下推到 Vortex 扫描中，因此仅读取匹配的行。以元组列表形式给出的过滤器（DNF，如 Parquet 加载器接受的）将转换为 Vortex 表达式。 Null 遵循 SQL 语义：null 不满足比较，因此永远不会返回过滤列为 null 的行。请注意，`not in` 因此会丢弃 null，而 Parquet 加载程序会保留它们，因为它构建了 `~field.isin(values)` 并且 null 不在集合中。

on_bad_files (`Literal["error", "warn", "skip"]`，*可选*，默认为“错误”) ：指定遇到坏文件（无法读取的文件）时执行的操作。允许的值为： *“错误”，遇到错误文件时引发异常。 *“警告”，遇到坏文件时发出警告并跳过该文件。 *“跳过”，跳过坏文件，遇到坏文件时不会引发或警告。

Vortex 的 BuilderConfig。

示例：

加载列的子集：

```python
>>> ds = load_dataset(vortex_dataset_id, columns=["col_0", "col_1"])
```

流式传输数据并有效过滤数据，尽可能跳过整个文件或块：

```python
>>> filters = [("col_0", "==", 0)]
>>> ds = load_dataset(vortex_dataset_id, streaming=True, filters=filters)
```

#### datasets.packaged_modules.vortex.Vortex[[datasets.packaged_modules.vortex.Vortex]]

```python
datasets.packaged_modules.vortex.Vortex(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/vortex/vortex.py#L226)### SQL[[datasets.packaged_modules.sql.SqlConfig]]

#### datasets.packaged_modules.sql.SqlConfig[[datasets.packaged_modules.sql.SqlConfig]]

```python
datasets.packaged_modules.sql.SqlConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, sql: typing.Union[str, ForwardRef('sqlalchemy.sql.Selectable')] = None, con: typing.Union[str, ForwardRef('sqlalchemy.engine.Connection'), ForwardRef('sqlalchemy.engine.Engine'), ForwardRef('sqlite3.Connection')] = None, index_col: typing.Union[str, list[str], NoneType] = None, coerce_float: bool = True, params: typing.Union[list, tuple, dict, NoneType] = None, parse_dates: typing.Union[list, dict, NoneType] = None, columns: typing.Optional[list[str]] = None, chunksize: typing.Optional[int] = 10000, features: typing.Optional[datasets.features.features.Features] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/sql/sql.py#L25)

SQL 的 BuilderConfig。

#### datasets.packaged_modules.sql.Sql[[datasets.packaged_modules.sql.Sql]]

```python
datasets.packaged_modules.sql.Sql(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/sql/sql.py#L92)

### 图片[[datasets.packaged_modules.imagefolder.ImageFolderConfig]]

#### datasets.packaged_modules.imagefolder.ImageFolderConfig[[datasets.packaged_modules.imagefolder.ImageFolderConfig]]

```python
datasets.packaged_modules.imagefolder.ImageFolderConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, drop_labels: bool = None, drop_metadata: bool = None, metadata_filenames: list = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, decode_num_threads: int = 32)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/imagefolder/imagefolder.py#L9)

ImageFolder 的 BuilderConfig。

#### datasets.packaged_modules.imagefolder.ImageFolder[[datasets.packaged_modules.imagefolder.ImageFolder]]

```python
datasets.packaged_modules.imagefolder.ImageFolder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/imagefolder/imagefolder.py#L19)

### 音频[[datasets.packaged_modules.audiofolder.AudioFolderConfig]]

#### datasets.packaged_modules.audiofolder.AudioFolderConfig[[datasets.packaged_modules.audiofolder.AudioFolderConfig]]

```python
datasets.packaged_modules.audiofolder.AudioFolderConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, drop_labels: bool = None, drop_metadata: bool = None, metadata_filenames: list = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, decode_num_threads: int = 32)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/audiofolder/audiofolder.py#L9)

AudioFolder 的生成器配置。

#### datasets.packaged_modules.audiofolder.AudioFolder[[datasets.packaged_modules.audiofolder.AudioFolder]]

```python
datasets.packaged_modules.audiofolder.AudioFolder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/audiofolder/audiofolder.py#L19)

### 视频[[datasets.packaged_modules.videofolder.VideoFolderConfig]]

#### datasets.packaged_modules.videofolder.VideoFolderConfig[[datasets.packaged_modules.videofolder.VideoFolderConfig]]

```python
datasets.packaged_modules.videofolder.VideoFolderConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, drop_labels: bool = None, drop_metadata: bool = None, metadata_filenames: list = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, decode_num_threads: int = 32)
```[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/videofolder/videofolder.py#L9)

ImageFolder 的 BuilderConfig。

#### datasets.packaged_modules.videofolder.VideoFolder[[datasets.packaged_modules.videofolder.VideoFolder]]

```python
datasets.packaged_modules.videofolder.VideoFolder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/videofolder/videofolder.py#L19)

### HDF5[[datasets.packaged_modules.hdf5.HDF5Config]]

#### datasets.packaged_modules.hdf5.HDF5Config[[datasets.packaged_modules.hdf5.HDF5Config]]

```python
datasets.packaged_modules.hdf5.HDF5Config(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, batch_size: typing.Optional[int] = None, features: typing.Optional[datasets.features.features.Features] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/hdf5/hdf5.py#L33)

HDF5 的 BuilderConfig。

#### datasets.packaged_modules.hdf5.HDF5[[datasets.packaged_modules.hdf5.HDF5]]

```python
datasets.packaged_modules.hdf5.HDF5(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/hdf5/hdf5.py#L40)

ArrowBasedBuilder，使用 HF 扩展类型将 HDF5 文件转换为 Arrow 表。

### TsFile[[datasets.packaged_modules.tsfile.TsFileConfig]]

#### datasets.packaged_modules.tsfile.TsFileConfig[[datasets.packaged_modules.tsfile.TsFileConfig]]

```python
datasets.packaged_modules.tsfile.TsFileConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, table_name: Optional[str] = None, columns: Optional[list[str]] = None, start_time: Optional[Any] = None, end_time: Optional[Any] = None, input_batch_size: int = 65536, output_batch_size: int = 32, features: Optional[datasets.Features] = None, on_bad_files: Literal['error', 'warn', 'skip'] = 'error', timestamp_unit: Literal['s', 'ms', 'us', 'ns'] = 'ms', timestamp_tz: Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/tsfile/tsfile.py#L143)

**参数：**

table_name (*str*, *可选*) ：要读取的表的名称。取消设置时，将使用在第一个有效文件中找到的第一个表。查找不区分大小写。columns (*list[str]*, *可选*) ：要保留的 FIELD 列的子集。标签列和时间列*总是*返回（它们标识设备/其时间线并且不能被排除）。引用 TAG 或 TIME 列或每个文件中不存在的字段的名称会安静地解析：TAG/TIME 照常发出，从未见过的字段将变为全空列表列。取消设置时，将返回所有字段。

start_time、end_time（*datetime*、*date*、*pa.TimestampScalar*、ISO-8601 *str* 或 *int*、*可选*）：包含时间戳范围。任一边界都可以省略。 `datetime` 值取自自己的 tz（如果天真，则为 UTC）； `int` 被解释为 `timestamp_unit` 中的原始纪元。

input_batch_size (*int*, *可选*, 默认为 65_536) : 每个 Arrow 批次从 `TsFileReader.query_table` 获取的最大行数。在流式传输单个设备时控制峰值内存。

output_batch_size（*int*，*可选*，默认为 32）：打包到生成给编写器的每个 Arrow 记录批次中的设备（输出数据集行）数量。还有数据集进度条前进的粒度；较小的值可以对每台设备的缓慢读取提供更灵敏的反馈，较大的值可以减少每批的开销。features（*功能*，*可选*）：最终功能架构。提供后，将跳过对输入文件的元数据扫描。

on_bad_files (*Literal["error", "warn", "skip"]*, *可选*, 默认为 "error") ：如果文件无法打开或缺少请求的表，该怎么办。

timestamp_unit (*Literal["s", "ms", "us", "ns"]*, *可选*, 默认为 "ms") : 时间戳列的时间单位。 IoTDB 默认为毫秒。

timestamp_tz (*str*, *可选*) ：时间戳列的时区。 `None` 表示时区天真。

BuilderConfig for TsFile（表模型）——每设备宽格式。

#### datasets.packaged_modules.tsfile.TsFile[[datasets.packaged_modules.tsfile.TsFile]]

```python
datasets.packaged_modules.tsfile.TsFile(*args, **kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/tsfile/tsfile.py#L233)

TsFile（表模型）的每设备宽格式构建器。

### Pdf[[datasets.packaged_modules.pdffolder.PdfFolderConfig]]

#### datasets.packaged_modules.pdffolder.PdfFolderConfig[[datasets.packaged_modules.pdffolder.PdfFolderConfig]]

```python
datasets.packaged_modules.pdffolder.PdfFolderConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, drop_labels: bool = None, drop_metadata: bool = None, metadata_filenames: list = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, decode_num_threads: int = 32)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/pdffolder/pdffolder.py#L9)

ImageFolder 的 BuilderConfig。

#### datasets.packaged_modules.pdffolder.PdfFolder[[datasets.packaged_modules.pdffolder.PdfFolder]]

```python
datasets.packaged_modules.pdffolder.PdfFolder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/pdffolder/pdffolder.py#L19)

### Nifti[[datasets.packaged_modules.niftifolder.NiftiFolderConfig]]#### datasets.packaged_modules.niftifolder.NiftiFolderConfig[[datasets.packaged_modules.niftifolder.NiftiFolderConfig]]

```python
datasets.packaged_modules.niftifolder.NiftiFolderConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, drop_labels: bool = None, drop_metadata: bool = None, metadata_filenames: list = None, filters: typing.Union[pyarrow._compute.Expression, list[tuple], list[list[tuple]], NoneType] = None, decode_num_threads: int = 32)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/niftifolder/niftifolder.py#L9)

NiftiFolder 的 BuilderConfig。

#### datasets.packaged_modules.niftifolder.NiftiFolder[[datasets.packaged_modules.niftifolder.NiftiFolder]]

```python
datasets.packaged_modules.niftifolder.NiftiFolder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/niftifolder/niftifolder.py#L20)

### WebDataset[[datasets.packaged_modules.webdataset.WebDataset]]

#### datasets.packaged_modules.webdataset.WebDataset[[datasets.packaged_modules.webdataset.WebDataset]]

```python
datasets.packaged_modules.webdataset.WebDataset(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/webdataset/webdataset.py#L20)

### Harbor[[datasets.packaged_modules.harbor.HarborConfig]]

#### datasets.packaged_modules.harbor.HarborConfig[[datasets.packaged_modules.harbor.HarborConfig]]

```python
datasets.packaged_modules.harbor.HarborConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None, features: typing.Optional[datasets.features.features.Features] = None, strip_canary: bool = True, include_files: bool = True)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/harbor/harbor.py#L95)

**参数：**

features (`Features`, *可选*) ：设置用于转换生成的行的特征。默认情况下，使用Harbor任务的功能（参见`Harbor`）。

strip_canary（`bool`，*可选*，默认为`True`）：从`instruction.md`和步骤说明中删除前导的“基准数据金丝雀”注释行，就像Harbor将它们发送给代理时所做的那样。include_files (`bool`, *可选*, 默认为`True`) : 列出`files`列中每个任务的所有文件(`environment/`, `tests/`, `solution/`...)。将其设置为 `False` 以跳过列出任务目录，当数据集位于远程文件系统上时，速度会更快。

Harbor 任务存储库的 BuilderConfig。

#### datasets.packaged_modules.harbor.Harbor[[datasets.packaged_modules.harbor.Harbor]]

```python
datasets.packaged_modules.harbor.Harbor(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/packaged_modules/harbor/harbor.py#L116)

Harbor 任务存储库的构建器：每个任务目录一行。

它产生以下特征：

- **name** (`str`) -- 任务名称，如 `task.toml` 的 `[task].name` 中的 `org/name`，或者
  当`task.toml`没有`[task]`节时任务目录的名称。
- **描述** (`str`) -- `task.toml` 的 `[task].description`。
- **说明** (`str`) -- `instruction.md` 的内容。
- **关键字**（`str`的`list`）--`task.toml`的`[task].keywords`。
- **schema_version** (`str`) -- `task.toml` 声明的 `schema_version`。
- **config** (`dict`) -- 整个`task.toml`，作为一个 JSON 对象。
- **元数据** (`dict`) -- `task.toml` 的自由格式 `[metadata]` 部分。
- **文件** (`list` of `str`) -- 任务的所有文件，相对于任务目录。
- **location** (`str`) -- 任务目录的路径，相对于数据集的根目录。### 实用程序
https://huggingface.co/docs/datasets/v5.2.0/package_reference/utilities.md