<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建文档数据集

本指南将向您展示如何使用 `PdfFolder` 和一些元数据创建文档数据集。这是一个无代码解决方案，用于快速创建包含数千个 PDF 的文档数据集。

> [!提示]
> 您可以通过要求用户首先共享其联系信息来控制对数据集的访问。查看 [Gated datasets](https://huggingface.co/docs/hub/datasets-gated) 指南​​，了解有关如何在集线器上启用此功能的更多信息。

## Pdf文件夹

`PdfFolder` 是一个数据集生成器，旨在快速加载包含数千个 PDF 的文档数据集，而无需您编写任何代码。

> [!提示]
> 💡 查看 [Split pattern hierarchy](repository_structure#split-pattern-hierarchy) 以了解有关 `PdfFolder` 如何根据数据集存储库结构创建数据集拆分的更多信息。

`PdfFolder` 根据目录名称自动推断数据集的类标签。将数据集存储在如下目录结构中：

```
folder/train/resume/0001.pdf
folder/train/resume/0002.pdf
folder/train/resume/0003.pdf

folder/train/invoice/0001.pdf
folder/train/invoice/0002.pdf
folder/train/invoice/0003.pdf
```

如果数据集遵循`PdfFolder`结构，则可以直接使用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)加载：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("path/to/folder")
```

这相当于在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中手动传递 `pdffolder` 以及在 `data_dir` 中的目录：

```py
>>> dataset = load_dataset("pdffolder", data_dir="/path/to/folder")
```

您还可以使用`pdffolder`加载涉及多个分割的数据集。为此，您的数据集目录应具有以下结构：

```
folder/train/resume/0001.pdf
folder/train/resume/0002.pdf
folder/test/invoice/0001.pdf
folder/test/invoice/0002.pdf
```> [!警告]
> 如果所有 PDF 文件都包含在一个目录中或者不在同一级别的目录结构中，则不会自动添加`label` 列。如果需要，请显式设置 `drop_labels=False`。

如果您想要包含有关数据集的其他信息（例如文本标题或边界框），请将其作为 `metadata.csv` 文件添加到您的文件夹中。这使您可以快速为不同的计算机视觉任务（例如文本字幕或对象检测）创建数据集。您还可以使用 JSONL 文件 `metadata.jsonl` 或 Parquet 文件 `metadata.parquet`。

```
folder/train/metadata.csv
folder/train/0001.pdf
folder/train/0002.pdf
folder/train/0003.pdf
```

您的 `metadata.csv` 文件必须有一个 `file_name` 或 `*_file_name` 字段，用于链接 PDF 文件及其元数据：

```csv
file_name,additional_feature
0001.pdf,This is a first value of a text feature you added to your pdfs
0002.pdf,This is a second value of a text feature you added to your pdfs
0003.pdf,This is a third value of a text feature you added to your pdfs
```

或使用`metadata.jsonl`：

```jsonl
{"file_name": "0001.pdf", "additional_feature": "This is a first value of a text feature you added to your PDFs"}
{"file_name": "0002.pdf", "additional_feature": "This is a second value of a text feature you added to your PDFs"}
{"file_name": "0003.pdf", "additional_feature": "This is a third value of a text feature you added to your PDFs"}
```

这里的`file_name`必须是元数据文件旁边的PDF文件的名称。更一般地说，它必须是从包含元数据的目录到 PDF 文件的相对路径。

可以在数据集中的每一行中指向多个 PDF，例如，如果您的输入和输出都是 pdf：

```jsonl
{"input_file_name": "0001.pdf", "output_file_name": "0001_output.pdf"}
{"input_file_name": "0002.pdf", "output_file_name": "0002_output.pdf"}
{"input_file_name": "0003.pdf", "output_file_name": "0003_output.pdf"}
```

您还可以定义 PDF 列表。在这种情况下，您需要将字段命名为 `file_names` 或 `*_file_names`。这是一个例子：

```jsonl
{"pdfs_file_names": ["0001_part1.pdf", "0001_part2.pdf"], "label": "urgent"}
{"pdfs_file_names": ["0002_part1.pdf", "0002_part2.pdf"], "label": "urgent"}
{"pdfs_file_names": ["0003_part1.pdf", "0002_part2.pdf"], "label": "normal"}
```

### OCR（光学字符识别）OCR 数据集包含 PDF 中包含的文本。示例 `metadata.csv` 可能如下所示：

```csv
file_name,text
0001.pdf,Invoice 1234 from 01/01/1970...
0002.pdf,Software Engineer Resume. Education: ...
0003.pdf,Attention is all you need. Abstract. The ...
```

使用 `PdfFolder` 加载数据集，它将为 PDF 标题创建一个 `text` 列：

```py
>>> dataset = load_dataset("pdffolder", data_dir="/path/to/folder", split="train")
>>> dataset[0]["text"]
"Invoice 1234 from 01/01/1970..."
```

### 将数据集上传到 Hub

创建数据集后，您可以使用 `huggingface_hub` 将其共享给其他人。确保您已安装 [huggingface_hub](https://huggingface.co/docs/huggingface_hub/index) 库并且已登录您的 Hugging Face 帐户（有关更多详细信息，请参阅 [Upload with Python tutorial](upload_dataset#upload-with-python)）。

使用 `huggingface_hub.HfApi.upload_folder` 上传数据集：

```py
from huggingface_hub import HfApi
api = HfApi()

api.upload_folder(
    folder_path="/path/to/local/dataset",
    repo_id="username/my-cool-dataset",
    repo_type="dataset",
)
```

### 语义分割
https://huggingface.co/docs/datasets/v5.2.0/semantic_segmentation.md