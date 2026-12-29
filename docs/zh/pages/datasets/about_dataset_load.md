<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 构建并加载

几乎每个深度学习工作流程都从加载数据集开始，这使其成为最重要的步骤之一。 🤗 数据集提供了超过 900 个数据集，可帮助您开始 NLP 任务。您所要做的就是拨打：[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 迈出第一步。从任何意义上讲，该函数都是真正的主力，因为它构建并加载您使用的每个数据集。

## ELI5：`load_dataset`

让我们从像我五岁一样的基本解释开始。

数据集是一个包含以下内容的目录：

- 一些通用格式的数据文件（JSON、CSV、Parquet、文本等）
- 名为 `README.md` 的数据集卡，其中包含有关数据集的文档以及用于定义数据集标签和配置的 YAML 标头

[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数在本地或从 Hugging Face Hub 获取请求的数据集。
该中心是一个中央存储库，其中存储了所有 Hugging Face 数据集和模型。如果数据集仅包含数据文件，则 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 自动推断如何从扩展名（json、csv、parquet、tsfile、txt 等）加载数据文件。
在底层，🤗 数据集将根据数据文件格式使用适当的 [DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder)。 🤗 数据集中每种数据文件格式都存在一个构建器：

* [datasets.packaged_modules.text.Text](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.text.Text) 用于文本
* [datasets.packaged_modules.csv.Csv](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.csv.Csv) 适用于 CSV 和 TSV
* [datasets.packaged_modules.json.Json](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.Json) 用于 JSON 和 JSONL
* [datasets.packaged_modules.parquet.Parquet](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.parquet.Parquet) 用于镶木地板
* [datasets.packaged_modules.arrow.Arrow](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.arrow.Arrow) 用于 Arrow（流文件格式）
* [datasets.packaged_modules.sql.Sql](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.sql.Sql) 用于 SQL 数据库
* [datasets.packaged_modules.tsfile.TsFile](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.tsfile.TsFile) 用于 TsFile（时间序列数据）
* [datasets.packaged_modules.imagefolder.ImageFolder](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.imagefolder.ImageFolder) 用于图像文件夹
* [datasets.packaged_modules.audiofolder.AudioFolder](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.audiofolder.AudioFolder) 用于音频文件夹

> [!提示]
> 阅读 [Share](./upload_dataset) 部分以了解有关如何共享数据集的更多信息。

🤗 Datasets 从原始 URL 下载数据集文件，生成数据集并将其缓存在驱动器上的 Arrow 表中。
如果您之前下载过数据集，那么🤗 Datasets 会从缓存中重新加载它，省去您再次下载的麻烦。

现在您已经对数据集的构建方式有了较高的了解，让我们仔细看看这一切的工作原理。

## 构建数据集当您第一次加载数据集时，🤗 数据集会获取原始数据文件并将其构建为行和类型列的表。有两个主要类负责构建数据集：[BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)和[DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder)。

   

### BuilderConfig[[数据集-builderconfig]]

[BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)是[DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder)的配置类。 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)包含数据集的以下基本属性：

|属性|描述 |
|--------------|--------------------------------------------------------------------------|
| `name` |数据集的简称。                                   |
| `version` |数据集版本标识符。                                  |
| `data_dir` |存储包含数据文件的本地文件夹的路径。 |
| `data_files` |存储本地数据文件的路径。                            |
| `description` |数据集的描述。                                  |

如果您想向数据集添加其他属性（例如类标签），您可以对基 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 类进行子类化。有两种方法可以填充 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 类或子类的属性：- 提供数据集 `DatasetBuilder.BUILDER_CONFIGS()` 属性中预定义 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 类（或子类）实例的列表。

- 当您调用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)时，任何非特定于该方法的关键字参数都将用于设置[BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig)类的关联属性。如果选择了特定配置，这将覆盖预定义的属性。

您还可以将 [DatasetBuilder.BUILDER_CONFIG_CLASS](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 设置为 [BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 的任何自定义子类。

### DatasetBuilder[[数据集-datasetbuilder]]

[DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder) 访问[BuilderConfig](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.BuilderConfig) 中的所有属性来构建实际数据集。

   

[DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder)中主要有3个方法：

1. `DatasetBuilder._info()`负责定义数据集属性。当您调用 `dataset.info` 时，🤗 Datasets 返回此处存储的信息。同样，这里也指定了[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features)。请记住，[Features](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Features) 就像数据集的骨架。它提供每列的名称和类型。2. `DatasetBuilder._split_generator` 下载或检索请求的数据文件，将它们组织成片段，并定义生成过程的特定参数。此方法有一个 [DownloadManager](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadManager) 下载文件或从本地文件系统获取文件。在 [DownloadManager](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadManager) 中，有一个 [DownloadManager.download_and_extract()](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DownloadManager.download_and_extract) 方法，它接受原始数据文件的 URL 字典，并下载所请求的文件。接受的输入包括：单个 URL 或路径，或者 URL 或路径的列表/字典。任何压缩文件类型（例如 TAR、GZIP 和 ZIP 存档）都会自动解压。

   下载文件后，[SplitGenerator](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.SplitGenerator) 将它们组织成多个片段。 [SplitGenerator](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.SplitGenerator) 包含拆分的名称以及提供给 `DatasetBuilder._generate_examples` 方法的任何关键字参数。关键字参数可以特定于每个分割，并且通常至少包括每个分割的数据文件的本地路径。

3. `DatasetBuilder._generate_examples` 读取并解析数据文件进行拆分。然后它根据`features`中指定的格式从`DatasetBuilder._info()`生成数据集示例。 `DatasetBuilder._generate_examples`的输入实际上是最后一个方法的关键字参数中提供的`filepath`。数据集是使用 Python 生成器生成的，它不会将所有数据加载到内存中。因此，生成器可以处理大型数据集。然而，在生成的样本刷新到磁盘上的数据集文件之前，它们存储在`ArrowWriter`缓冲区中。这意味着生成的样本是批量写入的。如果您的数据集样本消耗大量内存（图像或视频），请确保为 [DatasetBuilder](/docs/datasets/v5.2.0/en/package_reference/builder_classes#datasets.DatasetBuilder) 中的 `DEFAULT_WRITER_BATCH_SIZE` 属性指定较低的值。我们建议大小不要超过 200 MB。

## 保持诚信

为了确保数据集完整，[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)将对下载的文件执行一系列测试以确保一切都在那里。这样，当您请求的数据集未按预期生成时，您就不会遇到任何意外。 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 验证：

- 生成的`DatasetDict`中的分割数。
- 生成的`DatasetDict`的每个分割中的样本数量。
- 下载文件的列表。
- 下载文件的 SHA256 校验和（默认禁用）。

如果数据集未通过验证，则数据集作者可能对数据文件进行了一些更改。在这种情况下，会引发错误以警告数据集已更改。
要忽略该错误，需要在[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中指定`verification_mode="no_checks"`。
每当您看到验证错误时，请随时在相应数据集的“社区”选项卡中打开讨论或拉取请求，以便更新该数据集的完整性检查。

## 安全

Hub 上的数据集存储库经过恶意软件扫描，请参阅更多信息[here](https://huggingface.co/docs/hub/security#malware-scanning)。

### 将数据集与 TensorFlow 结合使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_tensorflow.md