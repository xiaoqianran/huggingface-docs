<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 构建器类

## 构建器[[datasets.DatasetBuilder]]

🤗 Datasets 在数据集构建过程中依赖于两个主要类：[DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder) 和 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)。

#### datasets.DatasetBuilder[[datasets.DatasetBuilder]]

```python
datasets.DatasetBuilder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L214)

**参数：**

cache_dir (`str`, *可选*) : 缓存数据的目录。默认为 `"~/.cache/huggingface/datasets"`。

dataset_name (`str`, *可选*) ：数据集的名称（如果与构建器名称不同）。对于 csv、imagefolder、audiofolder 等打包构建器很有用，可反映使用相同打包构建器的数据集之间的差异。

config_name (`str`, *可选*) ：数据集配置的名称。它会影响磁盘上生成的数据。不同的配置将有自己的子目录和版本。如果未提供，则使用默认配置（如果存在）。    参数`name`已重命名为`config_name`。  

hash (`str`, *可选*) ：特定于数据集生成器代码的哈希。用于在更新数据集构建器代码时更新缓存目录（以避免重复使用旧数据）。典型的缓存目录（在`self._relative_data_dir`中定义）是`name/version/hash/`。base_path (`str`, *可选*) ：用于下载文件的相对路径的基本路径。这可以是远程 URL。

features ([Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features), *可选*)：用于此数据集的特征类型。例如，它可用于更改数据集的 [Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features) 类型。

token（`str` 或 `bool`，*可选*）：用作数据集中心上远程文件的承载令牌的字符串或布尔值。如果`True`，将从`"~/.huggingface"`获取token。

repo_id (`str`, *可选*) ：数据集存储库的 ID。用于区分具有相同名称但不来自同一命名空间的构建器，例如“rajpurkar/squad”和“lhoestq/squad”存储库 ID。在后者中，构建者名称将是“lhoestq___squad”。

data_files（`str`或`Sequence`或`Mapping`，*可选*）：源数据文件的路径。对于像“csv”或“json”这样需要用户指定数据文件的构建器。它们可以是本地文件或远程文件。为了方便起见，您可以使用`DataFilesDict`。data_dir (`str`, *可选*)：包含源数据文件的目录路径。仅当未传递 `data_files` 时才使用，在这种情况下，相当于将 `os.path.join(data_dir, "**")` 作为 `data_files` 传递。对于需要手动下载的构建器，它必须是包含手动下载数据的本地目录的路径。

storage_options (`dict`, *可选*) ：要传递到数据集文件系统后端的键/值对（如果有）。

writer_batch_size (`int`, *可选*) ：ArrowWriter 使用的批量大小。它定义了写入之前保存在内存中的样本数量以及箭头块的长度。 None 表示 ArrowWriter 将使用其默认值。

- ****config_kwargs** （附加关键字参数）：要传递给相应构建器配置类的关键字参数，在类属性[DatasetBuilder.BUILDER_CONFIG_CLASS](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)上设置。构建器配置类是[BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)或其子类。

所有数据集的抽象基类。

`DatasetBuilder`有3个关键方法：

- `DatasetBuilder.info`：记录数据集，包括特征
  名称、类型、形状、版本、拆分、引用等。
- [DatasetBuilder.download_and_prepare()](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder.download_and_prepare)：下载源数据
  并将其写入磁盘。
- [DatasetBuilder.as_dataset()](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder.as_dataset)：生成[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)。一些`DatasetBuilder`暴露了多种变体
数据集通过定义 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 子类并接受
构造时的配置对象（或名称）。可配置的数据集公开了
`DatasetBuilder.builder_configs()` 中预定义的一组配置。

#### as_dataset[[datasets.DatasetBuilder.as_dataset]]

```python
as_dataset(split: typing.Union[str, datasets.splits.Split, list[str], list[datasets.splits.Split], NoneType] = None, in_memory = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L991)

**参数：**

split (`datasets.Split`) ：返回数据的哪个子集。

verify_mode（[VerificationMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.VerificationMode)或`str`，默认为`BASIC_CHECKS`）：验证模式确定对下载/处理的数据集信息运行的检查（校验和/大小/分割/...）。  

in_memory (`bool`, 默认为`False`) ：是否将数据复制到内存中。

**退货：**

数据集.Dataset

返回指定分割的数据集。

示例：

```py
>>> from datasets import load_dataset_builder
>>> builder = load_dataset_builder('cornell-movie-review-data/rotten_tomatoes')
>>> builder.download_and_prepare()
>>> ds = builder.as_dataset(split='train')
>>> ds
Dataset({
    features: ['text', 'label'],
    num_rows: 8530
})
```

#### download_and_prepare[[datasets.DatasetBuilder.download_and_prepare]]

```python
download_and_prepare(output_dir: typing.Optional[str] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, download_mode: typing.Union[datasets.download.download_manager.DownloadMode, str, NoneType] = None, verification_mode: typing.Union[datasets.utils.info_utils.VerificationMode, str, NoneType] = None, dl_manager: typing.Optional[datasets.download.download_manager.DownloadManager] = None, base_path: typing.Optional[str] = None, file_format: str = 'arrow', max_shard_size: typing.Union[str, int, NoneType] = None, num_proc: typing.Optional[int] = None, storage_options: typing.Optional[dict] = None, **download_and_prepare_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L702)

**参数：**

output_dir (`str`, *可选*) ：数据集的输出目录。默认为此构建器的 `cache_dir`，默认情况下位于 `~/.cache/huggingface/datasets` 内部。  

download_config (`DownloadConfig`, *可选*) : 具体下载配置参数。

download_mode ([DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode) 或 `str`, *可选*) : 选择下载/生成模式，默认为`REUSE_DATASET_IF_EXISTS`。verify_mode（[VerificationMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.VerificationMode)或`str`，默认为`BASIC_CHECKS`）：验证模式确定对下载/处理的数据集信息运行的检查（校验和/大小/分割/...）。  

dl_manager (`DownloadManager`, *可选*) : 具体使用`DownloadManger`。

base_path (`str`, *可选*) ：用于下载文件的相对路径的基本路径。这可以是远程 URL。如果未指定，则将使用 `base_path` 属性 (`self.base_path`) 的值。

file_format (`str`, *可选*) ：将写入数据集的数据文件的格式。支持的格式：“箭头”、“镶木地板”。默认为“箭头”格式。如果格式为“parquet”，则图像和音频数据将嵌入到 Parquet 文件中，而不是指向本地文件。  

max_shard_size (`Union[str, int]`, *可选*) ：每个分片写入的最大字节数，默认为“500MB”。该大小基于未压缩的数据大小，因此实际上，由于 Parquet 压缩，您的分片文件可能小于`max_shard_size`。  

num_proc (`int`, *可选*, 默认为`None`) : 本地下载和生成数据集时的进程数。默认情况下禁用多处理。storage_options (`dict`, *可选*) ：要传递到缓存文件系统后端的键/值对（如果有）。  

- **download_and_prepare_kwargs**（附加关键字参数）：关键字参数。

下载并准备数据集以供阅读。

示例：

下载数据集并将其准备为 Arrow 文件，可以使用 `builder.as_dataset()` 作为数据集加载：

```py
>>> from datasets import load_dataset_builder
>>> builder = load_dataset_builder("cornell-movie-review-data/rotten_tomatoes")
>>> builder.download_and_prepare()
```

下载数据集并将其准备为本地分片 Parquet 文件：

```py
>>> from datasets import load_dataset_builder
>>> builder = load_dataset_builder("cornell-movie-review-data/rotten_tomatoes")
>>> builder.download_and_prepare("./output_dir", file_format="parquet")
```

下载数据集并将其准备为云存储中的分片 Parquet 文件：

```py
>>> from datasets import load_dataset_builder
>>> storage_options = {"key": aws_access_key_id, "secret": aws_secret_access_key}
>>> builder = load_dataset_builder("cornell-movie-review-data/rotten_tomatoes")
>>> builder.download_and_prepare("s3://my-bucket/my_rotten_tomatoes", storage_options=storage_options, file_format="parquet")
```

#### get_imported_module_dir[[datasets.DatasetBuilder.get_imported_module_dir]]

```python
get_imported_module_dir()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L694)

返回该类或子类的模块的路径。

#### datasets.GeneratorBasedBuilder[[datasets.GeneratorBasedBuilder]]

```python
datasets.GeneratorBasedBuilder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L1292)

基于字典生成器生成数据的数据集的基类。

`GeneratorBasedBuilder` 是一个方便的类，抽象了很多
`DatasetBuilder`的数据写入和读取。它期望子类
跨数据集分割实现特征字典生成器
（`_split_generators`）。有关详细信息，请参阅方法文档字符串。

#### datasets.ArrowBasedBuilder[[datasets.ArrowBasedBuilder]]

```python
datasets.ArrowBasedBuilder(cache_dir: typing.Optional[str] = None, dataset_name: typing.Optional[str] = None, config_name: typing.Optional[str] = None, hash: typing.Optional[str] = None, base_path: typing.Optional[str] = None, info: typing.Optional[datasets.info.DatasetInfo] = None, features: typing.Optional[datasets.features.features.Features] = None, token: typing.Union[bool, str, NoneType] = None, repo_id: typing.Optional[str] = None, data_files: typing.Union[str, list, dict, datasets.data_files.DataFilesDict, NoneType] = None, data_dir: typing.Optional[str] = None, storage_options: typing.Optional[dict] = None, writer_batch_size: typing.Optional[int] = None, config_id: typing.Optional[str] = None, **config_kwargs)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L1610)基于 Arrow 加载函数 (CSV/JSON/Parquet) 生成数据的数据集的基类。

#### datasets.BuilderConfig[[datasets.BuilderConfig]]

```python
datasets.BuilderConfig(name: str = 'default', version: typing.Union[datasets.utils.version.Version, str, NoneType] = 0.0.0, data_dir: typing.Optional[str] = None, data_files: typing.Union[datasets.data_files.DataFilesDict, datasets.data_files.DataFilesPatternsDict, NoneType] = None, description: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L101)

**参数：**

name (`str`, 默认为`default`) : 配置的名称。

version (`Version` 或 `str`, 默认为 `0.0.0`) ：配置的版本。

data_dir (`str`, *可选*) ：包含源数据的目录路径。

data_files（`str`或`Sequence`或`Mapping`，*可选*）：源数据文件的路径。

描述（`str`，*可选*）：配置的人工描述。

`DatasetBuilder`数据配置的基类。

`DatasetBuilder` 具有数据配置选项的子类应该子类化
`BuilderConfig` 并添加自己的属性。

#### create_config_id[[datasets.BuilderConfig.create_config_id]]

```python
create_config_id(config_kwargs: dict, custom_features: typing.Optional[datasets.features.features.Features] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/builder.py#L144)配置id用于构建缓存目录。
默认情况下它等于配置名称。
但是，配置的名称不足以为正在生成的数据集提供唯一标识符
因为它没有考虑到：
- 可用于覆盖属性的配置 kwargs
- 用于编写数据集的自定义功能
- json/text/csv/pandas 数据集的 data_files

因此，配置 ID 只是配置名称，带有基于这些的可选后缀。

## 下载[[datasets.DownloadManager]]

#### datasets.DownloadManager[[datasets.DownloadManager]]

```python
datasets.DownloadManager(dataset_name: typing.Optional[str] = None, data_dir: typing.Optional[str] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, base_path: typing.Optional[str] = None, record_checksums = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L71)

#### 下载[[datasets.DownloadManager.download]]

```python
download(url_or_urls)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L131)

**参数：**

url_or_urls（`str`或`list`或`dict`）：要下载的URL或`list`或`dict`。每个 URL 都是一个`str`。

**返回：** `str` 或 `list` 或 `dict`

与给定输入`url_or_urls`匹配的下载路径。

下载给定的 URL。

默认情况下，只有一个进程用于下载。通过自定义的`download_config.num_proc`来改变这种行为。

示例：

```py
>>> downloaded_files = dl_manager.download('https://storage.googleapis.com/seldon-datasets/sentence_polarity_v1/rt-polaritydata.tar.gz')
```

#### download_and_extract[[datasets.DownloadManager.download_and_extract]]

```python
download_and_extract(url_or_urls)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L310)

**参数：**url_or_urls（`str`或`list`或`dict`）：要下载和提取的URL或`list`或`dict`。每个 URL 都是一个 `str`。

**返回：** `extracted_path(s)`

`str`，提取给定 URL 的路径。

下载并解压给定的`url_or_urls`。

大致相当于：

```
extracted_paths = dl_manager.extract(dl_manager.download(url_or_urls))
```

#### 提取[[datasets.DownloadManager.extract]]

```python
extract(path_or_paths)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L278)

**参数：**

path_or_paths（路径或`list`或`dict`）：要提取的文件的路径。每条路径都是一个`str`。

**返回：** `extracted_path(s)`

`str`，提取的与给定输入匹配的路径
路径或路径。

提取给定路径。

示例：

```py
>>> downloaded_files = dl_manager.download('https://storage.googleapis.com/seldon-datasets/sentence_polarity_v1/rt-polaritydata.tar.gz')
>>> extracted_files = dl_manager.extract(downloaded_files)
```

#### iter_archive[[datasets.DownloadManager.iter_archive]]

```python
iter_archive(path_or_buf: typing.Union[str, _io.BufferedReader])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L234)

**参数：**

path_or_buf（`str`或`io.BufferedReader`）：存档路径或存档二进制文件对象。

**产量：** `tuple[str, io.BufferedReader]`

2 元组（存档内的路径、文件对象）。
文件对象以二进制模式打开。

迭代存档中的文件。

示例：

```py
>>> archive = dl_manager.download('https://storage.googleapis.com/seldon-datasets/sentence_polarity_v1/rt-polaritydata.tar.gz')
>>> files = dl_manager.iter_archive(archive)
```

#### iter_files[[datasets.DownloadManager.iter_files]]

```python
iter_files(paths: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L259)

**参数：**

paths (`str` or `list` of `str`) : 根路径。

**产量：** `str`

文件路径。

迭代文件路径。

示例：

```py
>>> files = dl_manager.download_and_extract('https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/train.zip')
>>> files = dl_manager.iter_files(files)
```

#### datasets.StreamingDownloadManager[[datasets.StreamingDownloadManager]]

```python
datasets.StreamingDownloadManager(dataset_name: typing.Optional[str] = None, data_dir: typing.Optional[str] = None, download_config: typing.Optional[datasets.download.download_config.DownloadConfig] = None, base_path: typing.Optional[str] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/streaming_download_manager.py#L47)使用“::”分隔符浏览（可能是远程）压缩档案的下载管理器。
与常规 `DownloadManager` 相反，`download` 和 `extract` 方法实际上并不下载或解压
数据，但它们返回可以使用扩展了 `xopen` 函数打开的路径或 url
内置`open`功能可从远程文件传输数据。

#### 下载[[datasets.StreamingDownloadManager.download]]

```python
download(url_or_urls)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/streaming_download_manager.py#L75)

**参数：**

url_or_urls（`str`或`list`或`dict`）：从中传输数据的文件的URL。每个 url 都是一个 `str`。

**返回：** `url(s)`

（`str` 或 `list` 或 `dict`），用于从匹配给定输入 url_or_urls 流式传输数据的 URL。

标准化要从中传输数据的文件的 URL。
这是用于流媒体的`DownloadManager.download`的惰性版本。

示例：

```py
>>> downloaded_files = dl_manager.download('https://storage.googleapis.com/seldon-datasets/sentence_polarity_v1/rt-polaritydata.tar.gz')
```

#### download_and_extract[[datasets.StreamingDownloadManager.download_and_extract]]

```python
download_and_extract(url_or_urls)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/streaming_download_manager.py#L151)

**参数：**

url_or_urls (`str` 或 `list` 或 `dict`) ：从数据流中传输的 URL。每个 url 都是一个 `str`。

**返回：** `url(s)`

（`str` 或 `list` 或 `dict`），用于从匹配给定输入 `url_or_urls` 流式传输数据的 URL。

准备给定的`url_or_urls`进行流式传输（添加提取协议）。这是用于流媒体的`DownloadManager.download_and_extract`的懒惰版本。

相当于：

```
urls = dl_manager.extract(dl_manager.download(url_or_urls))
```

#### 提取[[datasets.StreamingDownloadManager.extract]]

```python
extract(url_or_urls)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/streaming_download_manager.py#L102)

**参数：**

url_or_urls（`str`或`list`或`dict`）：从中传输数据的文件的URL。每个 url 都是一个`str`。

**退货：** `url(s)`

（`str`或`list`或`dict`），用于从匹配给定输入`url_or_urls`流式传输数据的URL。

为给定的流媒体 URL 添加提取协议。

这是用于流媒体的`DownloadManager.extract`的懒惰版本。

示例：

```py
>>> downloaded_files = dl_manager.download('https://storage.googleapis.com/seldon-datasets/sentence_polarity_v1/rt-polaritydata.tar.gz')
>>> extracted_files = dl_manager.extract(downloaded_files)
```

#### iter_archive[[datasets.StreamingDownloadManager.iter_archive]]

```python
iter_archive(urlpath_or_buf: typing.Union[str, _io.BufferedReader])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/streaming_download_manager.py#L171)

**参数：**

urlpath_or_buf (`str` 或 `io.BufferedReader`) ：存档路径或存档二进制文件对象。

**产量：** `tuple[str, io.BufferedReader]`

2 元组（存档内的路径、文件对象）。
文件对象以二进制模式打开。

迭代存档中的文件。

示例：

```py
>>> archive = dl_manager.download('https://storage.googleapis.com/seldon-datasets/sentence_polarity_v1/rt-polaritydata.tar.gz')
>>> files = dl_manager.iter_archive(archive)
```

#### iter_files[[datasets.StreamingDownloadManager.iter_files]]

```python
iter_files(urlpaths: typing.Union[str, list[str]])
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/streaming_download_manager.py#L196)

**参数：**

urlpaths（`str`或`list`或`str`）：根路径。

**产量：** `str`

文件 URL 路径。

迭代文件。

示例：

```py
>>> files = dl_manager.download_and_extract('https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/train.zip')
>>> files = dl_manager.iter_files(files)
```

#### datasets.DownloadConfig[[datasets.DownloadConfig]]

```python
datasets.DownloadConfig(cache_dir: typing.Union[str, pathlib.Path, NoneType] = None, force_download: bool = False, resume_download: bool = False, local_files_only: bool = False, proxies: typing.Optional[dict] = None, user_agent: typing.Optional[str] = None, extract_compressed_file: bool = False, force_extract: bool = False, delete_extracted: bool = False, extract_on_the_fly: bool = False, use_etag: bool = True, num_proc: typing.Optional[int] = None, max_retries: int = 1, token: typing.Union[str, bool, NoneType] = None, storage_options: dict = <factory>, download_desc: typing.Optional[str] = None, disable_tqdm: bool = False)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_config.py#L10)

**参数：**cache_dir (`str` 或 `Path`, *可选*) : 指定保存文件的缓存目录（覆盖默认缓存目录）。

force_download（`bool`，默认为`False`）：如果`True`，则重新下载文件，即使它已经缓存在缓存目录中。

resume_download（`bool`，默认为`False`）：如果`True`，如果发现未完整接收的文件，则恢复下载。

代理（`dict`，*可选*）：已弃用并忽略。设置 `HTTP_PROXY` / `HTTPS_PROXY` 环境变量或使用 [huggingface_hub.set_client_factory](https://huggingface.co/docs/huggingface_hub/v2.4.0/en/package_reference/utilities#huggingface_hub.set_client_factory) 配置 HTTP 客户端。

user_agent (`str`, *可选*) ：可选字符串或字典，将在远程请求时附加到用户代理。

extract_compressed_file（`bool`，默认为`False`）：如果`True`和路径指向zip或tar文件，则将压缩文件解压到存档中的文件夹中。

force_extract（`bool`，默认为`False`）：如果当`extract_compressed_file`为`True`时`True`且存档已经解压，则重新解压存档并覆盖解压所在的文件夹。

delete_extracted (`bool`, 默认为`False`) : 是否删除（或保留）提取的文件。extract_on_the_fly (`bool`，默认为`False`)：如果是`True`，则在读取压缩文件时解压它们。

use_etag (`bool`，默认为`True`) ：是否使用 ETag HTTP 响应头来验证缓存文件。

num_proc (`int`, *可选*) ：启动并行下载文件的进程数。

max_retries (`int`，默认为`1`)：HTTP 请求失败时重试的次数。

令牌（`str` 或 `bool`，*可选*）：可选字符串或布尔值，用作数据集中心上远程文件的承载令牌。如果`True`，或者不指定，将从`~/.huggingface`获取token。

storage_options (`dict`, *可选*) ：要传递到数据集文件系统后端的键/值对（如果有）。

download_desc (`str`, *可选*) ：下载文件时与进度条一起显示的描述。

disable_tqdm (`bool`, 默认为`False`) : 是否禁用单个文件下载进度条

我们的缓存路径管理器的配置。

#### datasets.DownloadMode[[datasets.DownloadMode]]

```python
datasets.DownloadMode(value, names = None, module = None, qualname = None, type = None, start = 1)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/download/download_manager.py#L50)

`Enum` 了解如何处理预先存在的下载和数据。默认模式是`REUSE_DATASET_IF_EXISTS`，它将重用两者
原始下载和准备好的数据集（如果存在）。

世代模式：

|                                     |下载 |数据集 |
|------------------------------------------------|------------------------|---------|
| `REUSE_DATASET_IF_EXISTS`（默认）|重复利用|重复利用|
| `REUSE_CACHE_IF_EXISTS` |重复利用|新鲜|
| `FORCE_REDOWNLOAD` |新鲜|新鲜|

## 验证[[数据集.VerificationMode]]

#### datasets.VerificationMode[[datasets.VerificationMode]]

```python
datasets.VerificationMode(value, names = None, module = None, qualname = None, type = None, start = 1)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/info_utils.py#L22)

`Enum` 指定要运行哪些验证检查。

默认模式是`BASIC_CHECKS`，它将仅执行基本检查以避免速度减慢
第一次生成/下载数据集时。

验证方式：|                           |验证检查|
|----------------------------|------------------------------------------------------------------------------------------ |
| `ALL_CHECKS` |下载文件的分割检查和有效性（文件数量、校验和）|
| `BASIC_CHECKS`（默认）|与`ALL_CHECKS`相同，但不检查下载的文件 |
| `NO_CHECKS` |无 |

## 分割[[datasets.SplitGenerator]]

#### 数据集.SplitGenerator[[数据集.SplitGenerator]]

```python
datasets.SplitGenerator(name: str, gen_kwargs: dict = <factory>)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/splits.py#L624)

**参数：**

name (`str`) ：生成器将为其创建示例的 `Split` 的名称。

- ****gen_kwargs** （附加关键字参数）：转发到构建器的 `DatasetBuilder._generate_examples` 方法的关键字参数。

定义生成器的分割信息。

这应该用作返回值
`GeneratorBasedBuilder._split_generators`。
有关更多信息和示例，请参阅`GeneratorBasedBuilder._split_generators`
使用情况。

示例：

```py
>>> datasets.SplitGenerator(
...     name=datasets.Split.TRAIN,
...     gen_kwargs={"split_key": "train", "files": dl_manager.download_and_extract(url)},
... )
```

#### 数据集.Split[[数据集.Split]]

```python
datasets.Split(name)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/splits.py#L417)

`Enum` 用于数据集分割。数据集通常分为不同的子集以用于不同的用途
培训和评估阶段。

- `TRAIN`：训练数据。
- `VALIDATION`：验证数据。如果存在，通常用作
  在模型上迭代时评估数据（例如更改超参数，
  模型架构等）。
- `TEST`：测试数据。这是报告指标的数据。通常
  您不想在模型迭代期间使用它，因为您可能会过度拟合它。
- `ALL`：所有定义的数据集分割的并集。

所有分割，包括合成都继承自`datasets.SplitBase`。

有关详细信息，请参阅有关拆分的[guide](../load_hub#splits)。

示例：

```py
>>> datasets.SplitGenerator(
...     name=datasets.Split.TRAIN,
...     gen_kwargs={"split_key": "train", "files": dl_manager.download_and extract(url)},
... ),
... datasets.SplitGenerator(
...     name=datasets.Split.VALIDATION,
...     gen_kwargs={"split_key": "validation", "files": dl_manager.download_and extract(url)},
... ),
... datasets.SplitGenerator(
...     name=datasets.Split.TEST,
...     gen_kwargs={"split_key": "test", "files": dl_manager.download_and extract(url)},
... )
```

#### datasets.NamedSplit[[datasets.NamedSplit]]

```python
datasets.NamedSplit(name: str)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/splits.py#L325)

对应于命名分割的描述符（训练、测试……）。

示例：

每个描述符可以使用加法或切片与其他描述符组成：

```py
split = datasets.Split.TRAIN.subsplit(datasets.percent[0:25]) + datasets.Split.TEST
```

由此产生的分割将对应于与合并的列车分割的 25%
100% 的测试分割。

分割不能添加两次，因此以下操作将失败：

```py
split = (
        datasets.Split.TRAIN.subsplit(datasets.percent[:25]) +
        datasets.Split.TRAIN.subsplit(datasets.percent[75:])
)  # Error
split = datasets.Split.TEST + datasets.Split.ALL  # Error
```

这些切片只能使用一次。所以以下内容是有效的：

```py
split = (
        datasets.Split.TRAIN.subsplit(datasets.percent[:25]) +
        datasets.Split.TEST.subsplit(datasets.percent[:50])
)
split = (datasets.Split.TRAIN + datasets.Split.TEST).subsplit(datasets.percent[:50])
```

但这是无效的：

```py
train = datasets.Split.TRAIN
test = datasets.Split.TEST
split = train.subsplit(datasets.percent[:25]).subsplit(datasets.percent[:25])
split = (train.subsplit(datasets.percent[:25]) + test).subsplit(datasets.percent[:50])
```

#### datasets.NamedSplitAll[[datasets.NamedSplitAll]]

```python
datasets.NamedSplitAll()
```[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/splits.py#L402)

对应于所有定义的数据集分割的并集的分割。

#### datasets.ReadInstruction[[datasets.ReadInstruction]]

```python
datasets.ReadInstruction(split_name, rounding = None, from_ = None, to = None, unit = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_reader.py#L456)

数据集的读取指令。

示例：

```python
# The following lines are equivalent:
ds = datasets.load_dataset('ylecun/mnist', split='test[:33%]')
ds = datasets.load_dataset('ylecun/mnist', split=datasets.ReadInstruction.from_spec('test[:33%]'))
ds = datasets.load_dataset('ylecun/mnist', split=datasets.ReadInstruction('test', to=33, unit='%'))
ds = datasets.load_dataset('ylecun/mnist', split=datasets.ReadInstruction(
'test', from_=0, to=33, unit='%'))

# The following lines are equivalent:
ds = datasets.load_dataset('ylecun/mnist', split='test[:33%]+train[1:-1]')
ds = datasets.load_dataset('ylecun/mnist', split=datasets.ReadInstruction.from_spec(
'test[:33%]+train[1:-1]'))
ds = datasets.load_dataset('ylecun/mnist', split=(
datasets.ReadInstruction('test', to=33, unit='%') +
datasets.ReadInstruction('train', from_=1, to=-1, unit='abs')))

# The following lines are equivalent:
ds = datasets.load_dataset('ylecun/mnist', split='test[:33%](pct1_dropremainder)')
ds = datasets.load_dataset('ylecun/mnist', split=datasets.ReadInstruction.from_spec(
'test[:33%](pct1_dropremainder)'))
ds = datasets.load_dataset('ylecun/mnist', split=datasets.ReadInstruction(
'test', from_=0, to=33, unit='%', rounding="pct1_dropremainder"))

# 10-fold validation:
tests = datasets.load_dataset(
'ylecun/mnist',
[datasets.ReadInstruction('train', from_=k, to=k+10, unit='%')
for k in range(0, 100, 10)])
trains = datasets.load_dataset(
'ylecun/mnist',
[datasets.ReadInstruction('train', to=k, unit='%') + datasets.ReadInstruction('train', from_=k+10, unit='%')
for k in range(0, 100, 10)])
```

#### from_spec[[datasets.ReadInstruction.from_spec]]

```python
from_spec(spec)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_reader.py#L536)

**参数：**

规范（`str`）：分割+要读取的可选切片+可选舍入（如果使用百分比作为切片单位）。可以使用绝对数字 (`int`) 或百分比 (`int`) 指定切片。

**退货：**

ReadInstruction实例。

根据字符串规范创建一个 `ReadInstruction` 实例。

示例：

```
test: test split.
test + validation: test split + validation split.
test[10:]: test split, minus its first 10 records.
test[:10%]: first 10% records of test split.
test[:20%](pct1_dropremainder): first 10% records, rounded with the pct1_dropremainder rounding.
test[:-5%]+train[40%:60%]: first 95% of test + middle 20% of train.
```

#### to_absolute[[datasets.ReadInstruction.to_absolute]]

```python
to_absolute(name2len)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/arrow_reader.py#L608)

**参数：**

name2len (`dict`) ：将拆分名称与示例数量相关联。

**退货：**

_AbsoluteInstruction 实例列表（对应于规范中的 +）。

将指令翻译成绝对指令列表。

然后将这些绝对指令加在一起。

## 版本[[数据集.版本]]

#### 数据集.版本[[数据集.版本]]

```python
datasets.Version(version_str: str, description: typing.Optional[str] = None, major: typing.Union[str, int, NoneType] = None, minor: typing.Union[str, int, NoneType] = None, patch: typing.Union[str, int, NoneType] = None)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/version.py#L30)

**参数：**

version_str (`str`) ：数据集版本。

描述 (`str`) ：此版本中新增内容的描述。

主要 (`str`) --次要 (`str`) --

补丁（`str`）--

数据集版本`MAJOR.MINOR.PATCH`。

示例：

```py
>>> VERSION = datasets.Version("1.0.0")
```

### 表类
https://huggingface.co/docs/datasets/v5.2.0/package_reference/table_classes.md