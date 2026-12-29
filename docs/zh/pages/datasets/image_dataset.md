<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建图像数据集

有两种创建和共享图像数据集的方法。本指南将向您展示如何：

* 使用[Dataset.push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.push_to_hub)从Python中的本地文件创建图像数据集。这是一个简单的方法，只需要在 python 中执行几个步骤。

* 使用`ImageFolder`和一些元数据创建图像数据集。这是一个无代码解决方案，用于快速创建包含数千张图像的图像数据集。

> [!提示]
> 您可以通过要求用户首先共享其联系信息来控制对数据集的访问。查看 [Gated datasets](https://huggingface.co/docs/hub/datasets-gated) 指南，了解有关如何在集线器上启用此功能的更多信息。

## 图像文件夹

`ImageFolder` 是一个数据集生成器，旨在快速加载包含数千张图像的图像数据集，而无需您编写任何代码。

> [!提示]
> 💡 查看 [Split pattern hierarchy](repository_structure#split-pattern-hierarchy) 了解有关 `ImageFolder` 如何根据数据集存储库结构创建数据集拆分的更多信息。

`ImageFolder` 根据目录名称自动推断数据集的类标签。将数据集存储在如下目录结构中：

```
folder/train/dog/golden_retriever.png
folder/train/dog/german_shepherd.png
folder/train/dog/chihuahua.png

folder/train/cat/maine_coon.png
folder/train/cat/bengal.png
folder/train/cat/birman.png
```

如果数据集遵循`ImageFolder`结构，则可以直接使用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)加载：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("path/to/folder")
```这相当于在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中手动传递 `imagefolder` 以及在 `data_dir` 中的目录：

```py
>>> dataset = load_dataset("imagefolder", data_dir="/path/to/folder")
```

您还可以使用`imagefolder`加载涉及多个分割的数据集。为此，您的数据集目录应具有以下结构：

```
folder/train/dog/golden_retriever.png
folder/train/cat/maine_coon.png
folder/test/dog/german_shepherd.png
folder/test/cat/bengal.png
```

> [!警告]
> 如果所有图像文件都包含在一个目录中或者不在同一级别的目录结构中，则不会自动添加`label` 列。如果需要，请显式设置 `drop_labels=False`。

如果您想要包含有关数据集的其他信息（例如文本标题或边界框），请将其作为 `metadata.csv` 文件添加到您的文件夹中。这使您可以快速为不同的计算机视觉任务（例如文本字幕或对象检测）创建数据集。您还可以使用 JSONL 文件 `metadata.jsonl` 或 Parquet 文件 `metadata.parquet`。

```
folder/train/metadata.csv
folder/train/0001.png
folder/train/0002.png
folder/train/0003.png
```

您还可以压缩图像，在这种情况下，每个 zip 都应包含图像和元数据

```
folder/train.zip
folder/test.zip
folder/validation.zip
```

您的 `metadata.csv` 文件必须有一个 `file_name` 或 `*_file_name` 字段，用于将图像文件与其元数据链接起来：

```csv
file_name,additional_feature
0001.png,This is a first value of a text feature you added to your images
0002.png,This is a second value of a text feature you added to your images
0003.png,This is a third value of a text feature you added to your images
```

或使用`metadata.jsonl`：

```jsonl
{"file_name": "0001.png", "additional_feature": "This is a first value of a text feature you added to your images"}
{"file_name": "0002.png", "additional_feature": "This is a second value of a text feature you added to your images"}
{"file_name": "0003.png", "additional_feature": "This is a third value of a text feature you added to your images"}
```这里的`file_name`必须是元数据文件旁边的图像文件的名称。更一般地说，它必须是从包含元数据的目录到图像文件的相对路径。

可以在数据集中的每一行中指向多个图像，例如，如果您的输入和输出都是图像：

```jsonl
{"input_file_name": "0001.png", "output_file_name": "0001_output.png"}
{"input_file_name": "0002.png", "output_file_name": "0002_output.png"}
{"input_file_name": "0003.png", "output_file_name": "0003_output.png"}
```

您还可以定义图像列表。在这种情况下，您需要将字段命名为 `file_names` 或 `*_file_names`。这是一个例子：

```jsonl
{"frames_file_names": ["0001_t0.png", "0001_t1.png"], label: "moving_up"}
{"frames_file_names": ["0002_t0.png", "0002_t1.png"], label: "moving_down"}
{"frames_file_names": ["0003_t0.png", "0003_t1.png"], label: "moving_right"}
```

### 图像字幕

图像字幕数据集包含描述图像的文本。示例 `metadata.csv` 可能如下所示：

```csv
file_name,text
0001.png,This is a golden retriever playing with a ball
0002.png,A german shepherd
0003.png,One chihuahua
```

使用 `ImageFolder` 加载数据集，它将为图像标题创建一个 `text` 列：

```py
>>> dataset = load_dataset("imagefolder", data_dir="/path/to/folder", split="train")
>>> dataset[0]["text"]
"This is a golden retriever playing with a ball"
```

### 物体检测

对象检测数据集具有识别图像中对象的边界框和类别。示例 `metadata.jsonl` 可能如下所示：

```jsonl
{"file_name": "0001.png", "objects": {"bbox": [[302.0, 109.0, 73.0, 52.0]], "categories": [0]}}
{"file_name": "0002.png", "objects": {"bbox": [[810.0, 100.0, 57.0, 28.0]], "categories": [1]}}
{"file_name": "0003.png", "objects": {"bbox": [[160.0, 31.0, 248.0, 616.0], [741.0, 68.0, 202.0, 401.0]], "categories": [2, 2]}}
```

使用 `ImageFolder` 加载数据集，它将创建一个包含边界框和类别的 `objects` 列：

```py
>>> dataset = load_dataset("imagefolder", data_dir="/path/to/folder", split="train")
>>> dataset[0]["objects"]
{"bbox": [[302.0, 109.0, 73.0, 52.0]], "categories": [0]}
```

### 将数据集上传到 Hub

创建数据集后，您可以使用 [push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.push_to_hub) 方法将其共享到 Hub。确保您已安装 [huggingface_hub](https://huggingface.co/docs/huggingface_hub/index) 库并且已登录您的 Hugging Face 帐户（有关更多详细信息，请参阅 [Upload with Python tutorial](upload_dataset#upload-with-python)）。使用 [push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.push_to_hub) 上传数据集：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("imagefolder", data_dir="/path/to/folder", split="train")
>>> dataset.push_to_hub("stevhliu/my-image-captioning-dataset")
```

## 网络数据集

[WebDataset](https://github.com/webdataset/webdataset)格式基于TAR档案，适用于大图像数据集。
事实上，您可以将图像分组到 TAR 存档中（例如，每个 TAR 存档 1GB 的图像）并拥有数千个 TAR 存档：

```
folder/train/00000.tar
folder/train/00001.tar
folder/train/00002.tar
...
```

在档案中，每个示例都由共享相同前缀的文件组成：

```
e39871fd9fd74f55.jpg
e39871fd9fd74f55.json
f18b91585c4d3f3e.jpg
f18b91585c4d3f3e.json
ede6e66b2fb59aab.jpg
ede6e66b2fb59aab.json
ed600d57fcee4f94.jpg
ed600d57fcee4f94.json
...
```

例如，您可以使用 JSON 或文本文件放置图像标签/标题/边界框。

加载您的 WebDataset，它将在每个文件后缀的列上创建（此处为“jpg”和“json”）：

```python
>>> from datasets import load_dataset

>>> dataset = load_dataset("webdataset", data_dir="/path/to/folder", split="train")
>>> dataset[0]["json"]
{"bbox": [[302.0, 109.0, 73.0, 52.0]], "categories": [0]}
```

每个示例也可以有多个图像，如下所示：

```
e39871fd9fd74f55.input.jpg
e39871fd9fd74f55.output.jpg
e39871fd9fd74f55.json
f18b91585c4d3f3e.input.jpg
f18b91585c4d3f3e.output.jpg
f18b91585c4d3f3e.json
...
```

有关 WebDataset 格式和 python 库的更多详细信息，请查看[WebDataset documentation](https://webdataset.github.io/webdataset)。

## 兰斯

[Lance](https://lance.org) 是一种开放式多式联运 Lakehouse 桌子格式。 Lance 表不仅可以本地存储文本和标量值，
还包括大型二进制对象（blob），例如图像、音频和视频以及表格数据。从磁盘上的图像文件加上关联的元数据（例如标题和尺寸）开始，您可以将独立的 Lance 数据集写入
本地`*.lance`目录。生成的表可以将元数据列与包含编码图像字节的 `image` 列一起存储。

例如，您可以从以下元数据开始：

```text
{'caption': 'Cordelia and Dudley on their wedding  day last year', 'height': 315, 'width': 233}
{'caption': 'Statistics on challenges for automation in 2021', 'height': 299, 'width': 701}
```

您可以为元数据和图像字节定义一个 `pyarrow` 模式，构建一个表，并将其写入 Lance 数据集：

```python
import lance
import pyarrow as pa

schema = pa.schema(
    [
        pa.field("caption", pa.utf8()),
        pa.field("height", pa.int32()),
        pa.field("width", pa.int32()),
        # ... add any additional metadata columns you want here ...
        pa.field("image", pa.binary()),
    ]
)

# Provide image files alongside metadata
rows = [
    {
        "image_path": "/path/to/images/0001.jpg",
        "caption": "Cordelia and Dudley on their wedding  day last year",
        "height": 315,
        "width": 233,
    },
    {
        "image_path": "/path/to/images/0002.jpg",
        "caption": "Statistics on challenges for automation in 2021",
        "height": 299,
        "width": 701,
    },
]

image_bytes = []
for r in rows:
    with open(r["image_path"], "rb") as f:
        image_bytes.append(f.read())

table = pa.table(
    {
        "caption": [r["caption"] for r in rows],
        "height": [r["height"] for r in rows],
        "width": [r["width"] for r in rows],
        "image": image_bytes,
    },
    schema=schema,
)

ds = lance.write_dataset(
    table,
    "./images.lance",
    schema=schema,
    mode="create",
)
```

以下是存储图像的 Lance 表的代表性视图（`image` 列包含编码字节）：

```text
+-----------------------------------------------+--------+-------+-----+------------------------------+
| caption                                       | height | width | ... | image                        |
+-----------------------------------------------+--------+-------+-----+------------------------------+
| "Cordelia and Dudley on their wedding ..."    | 315    | 233   | ... | b"\\xff\\xd8\\xff...\\xd9"   |
| "Statistics on challenges for automation ..." | 299    | 701   | ... | b"\\xff\\xd8\\xff...\\xd9"   |
+-----------------------------------------------+--------+-------+-----+------------------------------+
```

使用这种方法，您可以在 Lance 中存储任意大的图像数据集。生成的 `images.lance/` 目录
它的 `*.lance` 文件可以上传到 Hugging Face Hub，就像上面的其他示例一样。参见`lance-format/laion-1m`
[on the Hub](https://huggingface.co/datasets/lance-format/laion-1m) 数据集，用于 Lance 图像数据集的示例。

有关使用 Lance 数据集的更多详细信息，请参阅 [Lance documentation](https://lance.org)。

### 流
https://huggingface.co/docs/datasets/v5.2.0/stream.md