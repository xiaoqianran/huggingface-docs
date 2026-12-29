<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 云存储

## 拥抱人脸数据集

拥抱脸部数据集中心拥有越来越多的数据集，这些数据集涵盖各种领域和任务。

它不仅仅是一个云存储：Dataset Hub 是一个通过 git 提供数据版本控制的平台，以及用于探索数据的数据集查看器，使其成为存储 AI 就绪数据集的好地方。

本指南展示了如何使用 `fsspec` 的文件系统实现从其他云存储导入数据。

## 抱脸储物桶

存储桶是 Hugging Face Hub 上的一种存储库类型，提供类似 S3 的对象存储，由 Xet 存储后端提供支持。与基于 Git 的数据集存储库不同，存储桶是无版本且可变的，专为需要简单、快速存储（例如日志、中间工件或任何不需要版本控制的大型文件集合）的用例而设计。

## 从云存储导入数据

大多数云存储提供商都有 `fsspec` 文件系统实现，这对于使用相同代码从任何云提供商导入数据非常有用。
这对于在 Hugging Face 上发布数据集特别有用。请查看下表，了解受支持的云存储提供商的一些示例：

|存储提供商|文件系统实现 |
|----------------------------------|--------------------------------------------------------------------------|
|亚马逊S3 | [s3fs](https://s3fs.readthedocs.io/en/latest/) |
|谷歌云存储 | [gcsfs](https://gcsfs.readthedocs.io/en/latest/) |
| Azure Blob/DataLake | [adlfs](https://github.com/fsspec/adlfs) |
| Oracle 云存储 | [ocifs](https://ocifs.readthedocs.io/en/latest/) |

本指南将向您展示如何从任何云存储导入数据文件并将数据集保存在 Hugging Face 上。

假设我们想要从云存储中的 Parquet 文件发布 Hugging Face 上的数据集。

首先，实例化您的云存储文件系统并列出您要导入的文件：

```python
>>> import fsspec
>>> fs = fsspec.filesystem("...")  # s3 / gcs / abfs / adl / oci / ...
>>> data_dir = "path/to/my/data/"
>>> pattern = "*.parquet"
>>> data_files = fs.glob(data_dir + pattern)
["path/to/my/data/0001.parquet", "path/to/my/data/0001.parquet", ...]
```

### 发布数据集

然后，您可以在 Hugging Face 上创建数据集并导入数据文件，例如使用：

```python
>>> from huggingface_hub import create_repo, upload_folder
>>> from tqdm.auto import tqdm
>>> destination_dataset = "username/my-dataset"
>>> create_repo(destination_dataset, repo_type="dataset")
>>> batch_size = 100
>>> for data_files in batched(tqdm(fs.glob(data_dir + pattern)), batch_size):
...     with TemporaryDirectory() as tmp_dir:
...         tmp_files = [os.path.join(tmp_dir, x[len(data_dir):]) for x in data_files]
...         fs.download(data_files, tmp_files)
...         upload_folder(
...             repo_id=destination_dataset,
...             folder_path=tmp_dir,
...             repo_type="dataset",
...         )
```

如果您正在寻找更多上传选项，请查看有关文件上传 [here](https://huggingface.co/docs/huggingface_hub/en/guides/upload) 的 [huggingface_hub](https://huggingface.co/docs/huggingface_hub) 文档。

最后，您现在可以使用 🤗 数据集加载数据集：

```python
>>> from datasets import load_dataset
>>> ds = load_dataset("username/my-dataset")
```

### 将原始数据导入存储桶或者，如果您不想发布数据集，而只是在 Hugging Face [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets) 中导入原始数据文件，您可以使用：

```python
>>> from huggingface_hub import create_bucket, sync_bucket
>>> from tqdm.auto import tqdm
>>> from itertools import batched
>>> from tempfile import TemporaryDirectory
>>> import os
>>> create_bucket("username/my-bucket")
>>> bucket_files_location = "hf://buckets/username/my-bucket/path/to/raw/files"
>>> batch_size = 100
>>> for data_files in batched(tqdm(fs.glob(data_dir + pattern)), batch_size):
...     with TemporaryDirectory() as tmp_dir:
...         tmp_files = [os.path.join(tmp_dir, x[len(data_dir):]) for x in data_files]
...         fs.download(data_files, tmp_files)
...         sync_bucket(tmp_dir, bucket_files_location)
```

如果您正在寻找更多上传选项，请查看有关存储桶 [here](https://huggingface.co/docs/hub/storage-buckets) 的 [huggingface_hub](https://huggingface.co/docs/huggingface_hub) 文档。

然后，您可以使用 🤗 数据集加载原始文件，对其进行转换并上传最终的 AI 就绪数据集，例如以流式传输的方式：

如果文件采用🤗数据集支持的格式：

```python
>>> from datasets import load_dataset
>>> ds = load_dataset(bucket_files_location, streaming=True)
>>> ds = ds.map(...).filter(...)
>>> ds.push_to_hub("username/my-dataset", num_proc=4)
>>> # and later
>>> ds = load_dataset("username/my-dataset")
```

否则你可以使用你自己的文件解析函数：

```python
>>> from datasets import IterableDataset
>>> from huggingface_hub import hffs
>>> data_files = hffs.find(bucket_files_location)
>>> num_shards = 1024  # For parallelism. PS: every shard should fit in RAM
>>> ds = IterableDataset.from_dict({"data_file": data_files}, num_shards=num_shards)
>>> def parse_data_files(data_files):
...     ...
...     return {"col_1": [...], "col_2": [...]}
>>> ds = ds.map(parse_data_files, batched=True, input_column=["data_file"])
>>> ds.push_to_hub("username/my-dataset", num_proc=4)
>>> # and later
>>> ds = load_dataset("username/my-dataset")
```

### 加载图像数据
https://huggingface.co/docs/datasets/v5.2.0/image_load.md