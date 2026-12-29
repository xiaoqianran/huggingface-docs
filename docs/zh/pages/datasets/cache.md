<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 缓存管理

当您从 Hugging Face 下载数据集时，数据会本地存储在您的计算机上。
Hugging Face 中的文件照常存储在 `huggingface_hub` 缓存中，默认情况下位于 `~/.cache/huggingface/hub`。
有关更多详细信息以及如何更改其位置，请参阅[Hub cache documentation](https://huggingface.co/docs/huggingface_hub/guides/manage-cache)。

Hub 缓存允许 🤗 数据集避免每次使用时从 Hugging Face 重新下载数据集文件。 

🤗 数据集也有自己的缓存来存储以 Arrow 格式（[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象使用的格式）转换的数据集。

本指南重点介绍 🤗 数据集缓存，并将向您展示如何：

- 更改缓存目录。
- 控制如何从缓存加载数据集。
- 清理目录中的缓存文件。
- 启用或禁用缓存。

## 缓存目录

默认的🤗数据集缓存目录是`~/.cache/huggingface/datasets`。通过将 shell 环境变量 `HF_HOME` 设置为另一个目录来更改缓存位置：

```
$ export HF_HOME="/path/to/another/directory"
```

或者，您可以设置 `HF_DATASETS_CACHE` 环境变量来仅控制数据集特定的缓存目录：

```
$ export HF_DATASETS_CACHE="/path/to/datasets_cache"
```⚠️ 这只适用于由 `datasets` 库编写的文件（例如 Arrow 文件和索引）。  
它**不会**影响从 Hugging Face Hub 下载的文件（例如模型、分词器或原始数据集源），这些文件默认位于 `~/.cache/huggingface/hub` 中，并通过 `HF_HUB_CACHE` 变量单独控制：

```
$ export HF_HUB_CACHE="/path/to/hub_cache"
```

💡 如果您想重新定位所有 Hugging Face 缓存（包括数据集和中心下载），请改用 `HF_HOME` 变量：

```
$ export HF_HOME="/path/to/cache_root"
```

这导致：
- 数据集缓存 → `/path/to/cache_root/datasets`
- 集线器缓存 → `/path/to/cache_root/hub`

当在共享环境或网络文件系统（例如 NFS）中工作时，这些区别特别有用。  
有关当 `HF_HUB_CACHE` 未与 `HF_DATASETS_CACHE` 一起设置时用户如何遇到意外缓存位置的讨论，请参阅 [issue #7480](https://github.com/huggingface/datasets/issues/7480)。

加载数据集时，您还可以选择更改数据的缓存位置。将`cache_dir`参数更改为您想要的路径：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset('username/dataset', cache_dir="/path/to/another/directory/datasets")
```

## 下载模式

使用`download_mode`参数控制[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中下载的源文件和准备的数据集的重用。默认情况下，🤗 数据集将重用它们（如果存在）。要再次下载源文件并重建数据集，请使用`force_redownload`：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset('rajpurkar/squad', download_mode='force_redownload')
```

有关下载模式的完整列表，请参阅[DownloadMode](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadMode)。## 缓存文件

使用[Dataset.cleanup_cache_files()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cleanup_cache_files)清理目录下的Arrow缓存文件：

```py
# Returns the number of removed cache files
>>> dataset.cleanup_cache_files()
2
```

## 启用或禁用缓存

如果您在本地使用缓存文件，它将自动重新加载数据集以及您之前应用于数据集的任何转换。通过在 [Dataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 中设置参数 `load_from_cache_file=False` 禁用此行为：

```py
>>> updated_dataset = small_dataset.map(add_prefix, load_from_cache_file=False)
```

在上面的示例中，🤗 Datasets 将再次对整个数据集执行函数 `add_prefix`，而不是从之前的状态加载数据集。

使用 [disable_caching()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.disable_caching) 在全局范围内禁用缓存：

```py
>>> from datasets import disable_caching
>>> disable_caching()
```

当您禁用缓存时，🤗 在将转换应用于数据集时，数据集将不再重新加载缓存的文件。您对数据集应用的任何转换都需要重新应用。

> [!提示]
> 如果您想从头开始重用数据集，请尝试在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中设置 `download_mode` 参数。

## 提高性能

禁用缓存并在内存中复制数据集将加快数据集操作的速度。有两种用于在内存中复制数据集的选项：

1. 将 `datasets.config.IN_MEMORY_MAX_SIZE` 设置为适合 RAM 内存的非零值（以字节为单位）。

2. 将环境变量 `HF_DATASETS_IN_MEMORY_MAX_SIZE` 设置为非零值。请注意，第一种方法具有更高的优先级。### 与 JAX 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_jax.md