<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加载

您的数据可以存储在不同的地方；它们可以位于本地计算机的磁盘上、Github 存储库中以及内存中的数据结构（例如 Python 字典和 Pandas DataFrames）中。无论数据集存储在何处，🤗 数据集都可以帮助您加载它。

本指南将向您展示如何从以下位置加载数据集：

- 拥抱脸中心
- 本地文件
- 内存数据
- 离线
- 分割的特定切片

有关加载其他数据集模式的更多详细信息，请查看加载音频数据集指南、加载图像数据集指南、加载视频数据集指南、加载网格数据集指南、加载文本数据集指南或加载代理评估任务指南。

## 拥抱脸部中心

您还可以从 Hub 上的任何数据集存储库加载数据集！从[creating a dataset repository](share#create-the-repository)开始并上传您的数据文件。现在您可以使用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)函数加载数据集。 

例如，尝试通过提供存储库命名空间和数据集名称来从此 [demo repository](https://huggingface.co/datasets/lhoestq/demo1) 加载文件。该数据集存储库包含 CSV 文件，下面的代码从 CSV 文件加载数据集：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("lhoestq/demo1")
```某些数据集可能有多个基于 Git 标签、分支或提交的版本。使用 `revision` 参数指定要加载的数据集版本：

```py
>>> dataset = load_dataset(
...   "lhoestq/custom_squad",
...   revision="main"  # tag name, or branch name, or commit hash
... )
```

> [!提示]
> 有关如何在 Hub 上创建数据集存储库以及如何上传数据文件的更多详细信息，请参阅 [Upload a dataset to the Hub](./upload_dataset) 教程。

默认情况下，数据集将所有数据加载到`train`拆分中，或检查数据文件名称中的提及或拆分名称（例如“train”、“test”和“validation”）。使用 `data_files` 参数将数据文件映射到`train`、`validation` 和 `test` 等拆分：

```py
>>> data_files = {"train": "train.csv", "test": "test.csv"}
>>> dataset = load_dataset("namespace/your_dataset_name", data_files=data_files)
```

> [!警告]
> 如果不指定使用哪些数据文件，[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)将返回所有数据文件。如果加载像 C4 这样的大型数据集（大约有 13TB 的数据），这可能需要很长时间。

您还可以使用 `data_files` 或 `data_dir` 参数加载特定的文件子集。这些参数可以接受相对路径，该相对路径解析为与数据集加载位置相对应的基本路径。

```py
>>> from datasets import load_dataset

# load files that match the grep pattern
>>> c4_subset = load_dataset("allenai/c4", data_files="en/c4-train.0000*-of-01024.json.gz")

# load dataset from the en directory on the Hub
>>> c4_subset = load_dataset("allenai/c4", data_dir="en")
```

`split`参数还可以将数据文件映射到特定的分割：

```py
>>> data_files = {"validation": "en/c4-validation.*.json.gz"}
>>> c4_validation = load_dataset("allenai/c4", data_files=data_files, split="validation")
```

## 本地和远程文件可以从计算机上存储的本地文件和远程文件加载数据集。数据集很可能存储为 `csv`、`json`、`txt`、`parquet` 或 `tsfile` 文件。 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数可以加载每种文件类型。

### CSV

🤗 数据集可以读取由一个或多个 CSV 文件组成的数据集（在本例中，将 CSV 文件作为列表传递）：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("csv", data_files="my_file.csv")
```

> [!提示]
> 欲了解更多详情，请查看[how to load tabular datasets from CSV files](tabular_load#csv-files)指南。

### JSON

JSON文件直接用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)加载，如下图：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("json", data_files="my_file.json")
```

JSON 文件有多种格式，但我们认为最有效的格式是拥有多个 JSON 对象；每行代表一行数据。例如：

```json
{"a": 1, "b": 2.0, "c": "foo", "d": false}
{"a": 4, "b": -5.5, "c": null, "d": true}
```

您可能遇到的另一种 JSON 格式是嵌套字段，在这种情况下，您需要指定 `field` 参数，如下所示：

```py
{"version": "0.1.0",
 "data": [{"a": 1, "b": 2.0, "c": "foo", "d": false},
          {"a": 4, "b": -5.5, "c": null, "d": true}]
}

>>> from datasets import load_dataset
>>> dataset = load_dataset("json", data_files="my_file.json", field="data")
```

要通过 HTTP 加载远程 JSON 文件，请传递 URL：

```py
>>> base_url = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
>>> dataset = load_dataset("json", data_files={"train": base_url + "train-v1.1.json", "validation": base_url + "dev-v1.1.json"}, field="data")
```

虽然这些是最常见的 JSON 格式，但您会看到其他格式不同的数据集。 🤗 数据集可识别这些其他格式，并将相应地回退到 Python JSON 加载方法来处理它们。

### 镶木地板Parquet 文件以列格式存储，与 CSV 等基于行的文件不同。大型数据集可以存储在 Parquet 文件中，因为它在返回查询时更高效、更快速。 

要加载 Parquet 文件：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("parquet", data_files={'train': 'train.parquet', 'test': 'test.parquet'})
```

要通过 HTTP 加载远程 Parquet 文件，请传递 URL：

```py
>>> base_url = "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.ab/"
>>> data_files = {"train": base_url + "train-00000-of-00001.parquet"}
>>> wiki = load_dataset("parquet", data_files=data_files, split="train")
```

### 箭头

与基于行的格式（如 CSV）和未压缩格式（如 Parquet）不同，Arrow 文件以内存中的列格式存储。

要加载 Arrow 文件：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("arrow", data_files={'train': 'train.arrow', 'test': 'test.arrow'})
```

要通过 HTTP 加载远程 Arrow 文件，请传递 URL：

```py
>>> base_url = "https://huggingface.co/datasets/croissantllm/croissant_dataset/resolve/main/english_660B_11/"
>>> data_files = {"train": base_url + "train/data-00000-of-00080.arrow"}
>>> wiki = load_dataset("arrow", data_files=data_files, split="train")
```

Arrow 是 🤗 数据集底层使用的文件格式，因此您可以直接使用 [Dataset.from_file()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_file) 加载本地 Arrow 文件：

```py
>>> from datasets import Dataset
>>> dataset = Dataset.from_file("data.arrow")
```

与 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 不同，[Dataset.from_file()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_file) 内存映射 Arrow 文件，无需在缓存中准备数据集，从而节省磁盘空间。
在这种情况下，存储中间处理结果的缓存目录将是 Arrow 文件目录。

目前仅支持 Arrow 流格式。不支持 Arrow IPC 文件格式（也称为 Feather V2）。

### 兰斯[Lance](https://lance.org) 是一种面向 AI 的开放式多模式 Lakehouse 表格式。 Lance 表不仅可以本地存储文本和标量值，还可以存储大型二进制对象（blob），例如图像、音频和视频以及表格数据。

```py
>>> from datasets import load_dataset
>>> lance_base_url = "lance-format/laion-1m"
```

要流式传输数据集而不将其复制到本地计算机，请指定 `streaming=True` 参数：

```py
ds = load_dataset(lance_base_url, split="train", streaming=True)
# Take first three rows
for row in ds.take(3):
    print(row["caption"], row["image"])
```

这将在单个请求中返回图像标题和图像字节。

### 漩涡

[Vortex](https://docs.vortex.dev) 是一种柱状文件格式，专为快速扫描压缩数据而构建。使用 `pip install vortex-data` 安装它，然后像任何其他打包格式一样加载 `.vortex` 文件：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("vortex", data_files="data.vortex", split="train")
```

列和过滤器被下推到涡旋扫描中，因此仅读取您要求的行和列。这在流式传输时也有效，它允许您过滤集线器上的数据集，而无需下载不匹配的部分：

```py
>>> filters = [("label", "==", 1)]
>>> dataset = load_dataset(vortex_dataset_id, columns=["text", "label"], filters=filters, streaming=True, split="train")
```

过滤器采用与 Parquet 加载器相同的析取范式：`(column, operator, value)` 谓词列表是一个合取，而这些谓词的列表是一个析取。 Null 遵循 SQL 语义 — null 不满足任何比较，因此永远不会返回过滤列为 null 的行，包括 `not in`。对于任何形式无法表达的内容，请改为传递 Vortex 表达式：

```py
>>> import vortex.expr as ve
>>> dataset = load_dataset(vortex_dataset_id, filters=ve.column("score") >= 0.5, split="train")
```Vortex 自行打开文件，而不是通过 fsspec，因此 `data_files` 可以指向本地路径、Hub 数据集和 Vortex 本地读取的远程位置（HTTP 和常见对象存储），但不能在档案 (`zip://...`) 或其他仅限 fsspec 的协议中读取。

### HDF5 文件

[HDF5](https://www.hdfgroup.org/solutions/hdf5/) 文件通常用于存储科学计算和机器学习中的大量数值数据。使用 🤗 数据集加载 HDF5 文件与加载 CSV 文件类似：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("hdf5", data_files="data.h5")
```

请注意，HDF5 加载程序假定文件具有“表格”结构，即文件中的所有数据集在其第一维度上具有（相同数量的）行。

### TsFile

[TsFile](https://tsfile.apache.org/)是一种专为时序数据设计的列式文件格式，用作[Apache IoTDB](https://iotdb.apache.org/)的原生存储层。它本身表示时间戳、设备标签和测量字段，并维护内部时间索引，以实现高效的时间范围修剪。

结果数据集中的每一行对应一个**设备**（由其标签列标识）； `time` 列和每个 FIELD 列都是包含该设备的完整时间序列的列表列，按升序时间顺序排序。

加载 TsFile：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("tsfile", data_files="my_data.tsfile")
```按时间范围过滤 - 边界被下推到 TsFile 的内部时间索引并接受 `int` 纪元、`datetime`、`date`、ISO-8601 字符串或 `pyarrow` 时间戳标量：

```py
>>> from datetime import datetime
>>> dataset = load_dataset(
...     "tsfile",
...     data_files="my_data.tsfile",
...     start_time=datetime(2023, 11, 14),
...     end_time=datetime(2023, 11, 15),
... )
```

> [!提示]
> 欲了解更多详情，请查看[how to load TsFile data](tsfile_load)指南。

### 港口

[Harbor](https://harborframework.com/docs) 数据集是用于评估人工智能代理的*任务*的集合。
它们由目录而不是数据文件组成：每个任务都是一个带有 `task.toml` 的目录
配置文件和`instruction.md`文件，以及它的环境、验证器和解决方案。

结果数据集的每一行描述一个任务（它的指令、它的`task.toml`、它附带的文件），
并且加载它永远不会运行任何东西：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("harborframework/terminal-bench")
>>> dataset["train"][0]["task_id"]
'tasks/atrx-vep-crispr'
```

> [!提示]
> 欲了解更多详情，请查看[how to load agent evaluation tasks](harbor_load)指南。

### 数据库

[PDB](https://www.wwpdb.org/documentation/file-format)（蛋白质数据库）是用于表示 3D 大分子结构的传统固定宽度格式。虽然 mmCIF 是现代标准，但 PDB 仍然被广泛使用，并且许多历史数据集都采用这种格式。每一行都是一个结构文件，遵循相同的文件夹布局
as `ImageFolder`：子文件夹名称成为标签和`metadata.csv`/`metadata.jsonl`
文件添加每个结构的元数据。 `structure` 列使用 [BioStructure](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.BioStructure) 以及
`format="pdb"` 并解码为包含以下内容的 `Bio.PDB.Structure.Structure` 对象
文件的模型、链、残基和原子。解码需要`biopython`；没有它，
访问解码的结构会引发 `ImportError`。

要从目录加载 PDB 文件：

```py
>>> from datasets import BioStructure, load_dataset
>>> dataset = load_dataset("pdb", data_dir="path/to/structures")
>>> dataset["train"].features["structure"]
BioStructure(format='pdb', decode=True)
```

无需解码即可访问底层`{"bytes": ..., "path": ...}`字典
或者需要 biopython，使用 `decode=False` 转换列：

```py
>>> dataset = dataset.cast_column("structure", BioStructure(format="pdb", decode=False))
```

支持扩展 `.pdb` 和 `.ent`。

### SQL

通过指定连接数据库的 URI，使用 [from_sql()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_sql) 读取数据库内容。您可以读取表名和查询：

```py
>>> from datasets import Dataset
# load entire table
>>> dataset = Dataset.from_sql("data_table_name", con="sqlite:///sqlite_file.db")
# load from query
>>> dataset = Dataset.from_sql("SELECT text FROM table WHERE length(text) > 100 LIMIT 10", con="sqlite:///sqlite_file.db")
```

> [!提示]
> 欲了解更多详情，请查看[how to load tabular datasets from SQL databases](tabular_load#databases)指南。

### Web数据集

[WebDataset](https://github.com/webdataset/webdataset)格式基于TAR档案，适用于大图像数据集。
由于其大小，WebDatasets 通常以流模式加载（使用`streaming=True`）。

您可以像这样加载 WebDataset：

```python
>>> from datasets import load_dataset
>>>
>>> path = "path/to/train/*.tar"
>>> dataset = load_dataset("webdataset", data_files={"train": path}, split="train", streaming=True)
```

要通过 HTTP 加载远程 WebDataset，请改为传递 URL：

```python
>>> from datasets import load_dataset
>>>
>>> base_url = "https://huggingface.co/datasets/lhoestq/small-publaynet-wds/resolve/main/publaynet-train-{i:06d}.tar"
>>> urls = [base_url.format(i=i) for i in range(4)]
>>> dataset = load_dataset("webdataset", data_files={"train": urls}, split="train", streaming=True)
```

### mmCIF[mmCIF](https://mmcif.wwpdb.org/)（大分子晶体信息文件）是表示 3D 大分子结构的现代标准格式，自 2014 年起被蛋白质数据库 (PDB) 使用。

每一行都是一个结构文件，遵循相同的文件夹布局
as `ImageFolder`：子文件夹名称成为标签和`metadata.csv`/`metadata.jsonl`
文件添加每个结构的元数据。 `structure` 列使用 [BioStructure](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.BioStructure) 以及
`format="mmcif"` 并解码为包含以下内容的 `Bio.PDB.Structure.Structure` 对象
文件的模型、链、残基和原子。解码需要`biopython`；没有它，
访问解码的结构会引发 `ImportError`。

要从目录加载 mmCIF 文件：

```py
>>> from datasets import BioStructure, load_dataset
>>> dataset = load_dataset("mmcif", data_dir="path/to/structures")
>>> dataset["train"].features["structure"]
BioStructure(format='mmcif', decode=True)
```

无需解码即可访问底层`{"bytes": ..., "path": ...}`字典
或者需要biopython，使用 `decode=False` 转换列：

```py
>>> dataset = dataset.cast_column("structure", BioStructure(format="mmcif", decode=False))
```

支持扩展 `.cif` 和 `.mmcif`。

### 基因库

[GenBank](https://www.ncbi.nlm.nih.gov/genbank/) 是 NCBI 的一种基于文本的格式，用于核苷酸和蛋白质序列及其注释。文件使用 `.gb`、`.gbk` 或 `.genbank` 扩展名（可选压缩），并且每个记录的 `FEATURES` 部分被解码为结构化对象。除了轻量级解析列之外，每行还包含一个类型为 `BioSequence(format="genbank")` 的 `record` 列，当安装 `biopython` 时，它会解码为 `Bio.SeqRecord.SeqRecord`。将此列转换为 `BioSequence(format="genbank", decode=False)` 以将原始记录字节作为 `{"bytes": ..., "path": None}` 进行访问，或者使用 `columns=[...]` 省略它以仅使用不带 `biopython` 的解析列。

加载 GenBank 文件：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("genbank", data_files="*.gb", split="train")
```

您可以在真实 NCBI 记录的小型示例数据集上尝试（其中一个经过 gzip 压缩以显示压缩文件可以透明加载）：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("ermiaazarkhalili/datasets-genbank-test", data_files="*.gb*", split="train")
>>> dataset[0]["locus_name"], dataset[0]["organism"], dataset[0]["length"]
```

### 快问

[FASTQ](https://en.wikipedia.org/wiki/FASTQ_format) 是一种基于文本的格式，用于存储核苷酸序列及其质量分数，广泛用于高通量测序数据。

加载 FASTQ 文件：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("fastq", data_files="reads.fq")
```

加载器返回五列：

|专栏 |类型 |描述 |
|--------|------|-------------|
| `id` |字符串|序列标识符（`@`之后的第一个单词）|
| `description` |字符串|完整描述行（id 之后的所有内容）|
| `sequence` |大字符串|核苷酸序列|
| `quality` |大字符串| ASCII 编码的质量分数 |
| `record` | [BioSequence](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.BioSequence) |使用`format="fastq"`，存储每个记录的原始字节，在访问时解码为 Biopython `SeqRecord`。 |读取解析的列不需要 Biopython；使用`columns`排除`record`，或使用`dataset.cast_column("record", BioSequence(decode=False))`（从`datasets`导入）访问其`{"bytes": ..., "path": None}`存储而不解码。

仅加载特定列：

```py
>>> dataset = load_dataset("fastq", data_files="reads.fq", columns=["sequence", "quality"])
```

自动检测并解压缩压缩文件（.fq.gz、.fastq.gz、.fq.bz2、.fq.xz）。

### 法斯塔

[FASTA](https://en.wikipedia.org/wiki/FASTA_format) 是一种基于文本的格式，用于表示核苷酸序列（DNA/RNA）或肽序列（蛋白质），广泛应用于生物信息学。

要加载 FASTA 文件：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("fasta", data_files="sequences.fasta")
```

这将返回包含以下列的数据集：
- `id`：序列标识符（`>`之后的第一个单词）
- `description`：完整描述行（id 之后的所有内容）
- `sequence`：生物序列（DNA/RNA/蛋白质）
- `record`：一个[BioSequence](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.BioSequence)，其中`format="fasta"`存储每个记录的原始字节，在访问时解码为 Biopython `SeqRecord`。

读取解析的列不需要 Biopython；使用`columns`排除`record`，或使用`dataset.cast_column("record", BioSequence(decode=False))`（从`datasets`导入）访问其`{"bytes": ..., "path": None}`存储而不解码。

您还可以仅加载特定列：

```py
>>> dataset = load_dataset("fasta", data_files="sequences.fa", columns=["id", "sequence"])
```支持具有各种扩展名的 FASTA 文件：`.fa`、`.fasta`、`.fna`（核酸）、`.ffn`（基因区域的核苷酸）、`.faa`（氨基酸）和`.frn`（非编码 RNA）。自动检测并解压缩压缩文件（gzip、bzip2、xz）。

## 远程文件

如果您的远程文件可能存储为 `csv`、`json`、`txt`、`parquet` 或任何受支持的格式，则 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数可以在您指定其远程路径时加载它们：

- `https://` 公共在线文件的 URL，例如`data_files=["https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json"]`
- Hugging Face 上任何 [Dataset repository](https://huggingface.co/docs/hub/datasets-overview) 或 [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets) 中的文件的`hf://` URL，例如`data_files=["hf://datasets/karpathy/tinystories-gpt4-clean/tinystories_gpt4_clean.parquet"]` 或 `data_files=["hf://buckets/julien-c/my-training-bucket/julien/affluence.csv"]`

## 多处理

当数据集由多个文件（我们称为“分片”）组成时，可以显着加快数据集下载和准备步骤。

您可以使用 `num_proc` 选择要使用多少个进程来并行准备数据集。
在这种情况下，每个进程都会获得一个要准备的分片子集：

```python
from datasets import load_dataset

imagenet = load_dataset("timm/imagenet-1k-wds", num_proc=8)
ml_librispeech_spanish = load_dataset("facebook/multilingual_librispeech", "spanish", num_proc=8)
```

## 内存数据

🤗 数据集还允许您直接从内存数据结构（如 Python 字典和 Pandas DataFrames）创建 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)。

### Python 字典

使用 [from_dict()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_dict) 加载 Python 字典：

```py
>>> from datasets import Dataset
>>> my_dict = {"a": [1, 2, 3]}
>>> dataset = Dataset.from_dict(my_dict)
```

### Python 字典列表使用 [from_list()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_list) 加载 Python 字典列表：

```py
>>> from datasets import Dataset
>>> my_list = [{"a": 1}, {"a": 2}, {"a": 3}]
>>> dataset = Dataset.from_list(my_list)
```

### Python 生成器

使用 [from_generator()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_generator) 从 Python 生成器创建数据集：

```py
>>> from datasets import Dataset
>>> def my_gen():
...     for i in range(1, 4):
...         yield {"a": i}
...
>>> dataset = Dataset.from_generator(my_gen)
```

此方法支持加载大于可用内存的数据。

您还可以通过将列表传递给`gen_kwargs`来定义分片数据集：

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

### 熊猫数据框

使用 [from_pandas()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_pandas) 加载 Pandas DataFrame：

```py
>>> from datasets import Dataset
>>> import pandas as pd
>>> df = pd.DataFrame({"a": [1, 2, 3]})
>>> dataset = Dataset.from_pandas(df)
```

> [!提示]
> 欲了解更多详情，请查看[how to load tabular datasets from Pandas DataFrames](tabular_load#pandas-dataframes)指南。

## 离线

即使您没有互联网连接，仍然可以加载数据集。只要您之前从 Hub 存储库下载过数据集，就应该对其进行缓存。这意味着您可以从缓存中重新加载数据集并离线使用。

如果您知道自己无法访问互联网，则可以在完全离线模式下运行 🤗 数据集。这可以节省时间，因为数据集将直接在缓存中查找，而不是等待数据集生成器下载超时。将环境变量`HF_HUB_OFFLINE`设置为`1`以启用完全离线模式。

## 切片分割您还可以选择仅加载拆分的特定切片。有两种选项可用于分割：使用字符串或 [ReadInstruction](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.ReadInstruction) API。对于简单情况，字符串更加紧凑和可读，而 [ReadInstruction](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.ReadInstruction) 更易于与可变切片参数一起使用。

连接 `train` 和 `test` 分割：

```py
>>> train_test_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train+test")
===STRINGAPI-READINSTRUCTION-SPLIT===
>>> ri = datasets.ReadInstruction("train") + datasets.ReadInstruction("test")
>>> train_test_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=ri)
```

选择 `train` 拆分的特定行：

```py
>>> train_10_20_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[10:20]")
===STRINGAPI-READINSTRUCTION-SPLIT===
>>> train_10_20_ds = datasets.load_dataset("rojagtap/bookcorpus", split=datasets.ReadInstruction("train", from_=10, to=20, unit="abs"))
```

或者选择分割的百分比：

```py
>>> train_10pct_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[:10%]")
===STRINGAPI-READINSTRUCTION-SPLIT===
>>> train_10_20_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=datasets.ReadInstruction("train", to=10, unit="%"))
```

从每个拆分中选择百分比组合：

```py
>>> train_10_80pct_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[:10%]+train[-80%:]")
===STRINGAPI-READINSTRUCTION-SPLIT===
>>> ri = (datasets.ReadInstruction("train", to=10, unit="%") + datasets.ReadInstruction("train", from_=-80, unit="%"))
>>> train_10_80pct_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=ri)
```

最后，您甚至可以创建交叉验证的分割。下面的示例创建 10 倍交叉验证的分割。每个验证数据集都是 10% 的块，训练数据集构成剩余的补充 90% 的块：

```py
>>> val_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=[f"train[{k}%:{k+10}%]" for k in range(0, 100, 10)])
>>> train_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=[f"train[:{k}%]+train[{k+10}%:]" for k in range(0, 100, 10)])
===STRINGAPI-READINSTRUCTION-SPLIT===
>>> val_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", [datasets.ReadInstruction("train", from_=k, to=k+10, unit="%") for k in range(0, 100, 10)])
>>> train_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", [(datasets.ReadInstruction("train", to=k, unit="%") + datasets.ReadInstruction("train", from_=k+10, unit="%")) for k in range(0, 100, 10)])
```

### 切片和舍入百分比

对于请求的切片边界未整除 100 的数据集，默认行为是将边界舍入为最接近的整数。如下所示，某些切片可能比其他切片包含更多示例。例如，如果以下列车分割包含 999 条记录，则：

```py
# 19 records, from 500 (included) to 519 (excluded).
>>> train_50_52_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[50%:52%]")
# 20 records, from 519 (included) to 539 (excluded).
>>> train_52_54_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[52%:54%]")
```

如果您想要大小相等的分割，请使用 `pct1_dropremainder` 舍入。这将指定的百分比边界视为 1% 的倍数。 

```py
# 18 records, from 450 (included) to 468 (excluded).
>>> train_50_52pct1_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=datasets.ReadInstruction("train", from_=50, to=52, unit="%", rounding="pct1_dropremainder"))
# 18 records, from 468 (included) to 486 (excluded).
>>> train_52_54pct1_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split=datasets.ReadInstruction("train",from_=52, to=54, unit="%", rounding="pct1_dropremainder"))
# Or equivalently:
>>> train_50_52pct1_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[50%:52%](pct1_dropremainder)")
>>> train_52_54pct1_ds = datasets.load_dataset("ajibawa-2023/General-Stories-Collection", split="train[52%:54%](pct1_dropremainder)")
```> [!警告]
> 如果数据集中的示例数量不能被 100 整除，`pct1_dropremainder` 舍入可能会截断数据集中的最后一个示例。

## 故障排除

有时，加载数据集时您可能会得到意想不到的结果。您可能遇到的两个最常见的问题是手动下载数据集和指定数据集的特征。

### 指定功能

当您从本地文件创建数据集时，[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features) 会自动由 [Apache Arrow](https://arrow.apache.org/docs/) 推断。但是，数据集的功能可能并不总是符合您的期望，或者您可能希望自己定义这些功能。以下示例展示了如何使用 [ClassLabel](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.ClassLabel) 功能添加自定义标签。 

首先使用 [Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features) 类定义您自己的标签：

```py
>>> class_names = ["sadness", "joy", "love", "anger", "fear", "surprise"]
>>> emotion_features = Features({'text': Value('string'), 'label': ClassLabel(names=class_names)})
```

接下来，使用您刚刚创建的功能指定 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中的 `features` 参数：

```py
>>> dataset = load_dataset('csv', data_files=file_dict, delimiter=';', column_names=['text', 'label'], features=emotion_features)
```

现在，当您查看数据集功能时，您可以看到它使用您定义的自定义标签：

```py
>>> dataset['train'].features
{'text': Value('string'),
'label': ClassLabel(names=['sadness', 'joy', 'love', 'anger', 'fear', 'surprise'])}
```

### 创建 NIfTI 数据集
https://huggingface.co/docs/datasets/v5.2.0/nifti_dataset.md