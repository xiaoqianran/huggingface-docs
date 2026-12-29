<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建音频数据集

您可以通过在 Hugging Face Hub 上创建数据集存储库来与您的团队或社区中的任何人共享数据集：

```py
from datasets import load_dataset

dataset = load_dataset("<username>/my_dataset")
```

创建和共享音频数据集的方法有多种：

- 使用 [Dataset.push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.push_to_hub) 从 python 中的本地文件创建音频数据集。这是一个简单的方法，只需要在 python 中执行几个步骤。

- 使用 `AudioFolder` 构建器创建音频数据集存储库。这是一个无代码解决方案，用于快速创建包含数千个音频文件的音频数据集。

> [!提示]
> 您可以通过要求用户首先共享其联系信息来控制对数据集的访问。查看 [Gated datasets](https://huggingface.co/docs/hub/datasets-gated) 指南，了解有关如何在集线器上启用此功能的更多信息。

## 本地文件

您可以使用音频文件的路径加载自己的数据集。使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数获取一列音频文件路径，并将其转换为 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能：

```py
>>> audio_dataset = Dataset.from_dict({"audio": ["path/to/audio_1", "path/to/audio_2", ..., "path/to/audio_n"]}).cast_column("audio", Audio())
>>> audio_dataset[0]["audio"]
<datasets.features._torchcodec.AudioDecoder object at 0x11642b6a0>
```

然后使用 [Dataset.push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.push_to_hub) 将数据集上传到 Hugging Face Hub：

```py
audio_dataset.push_to_hub("<username>/my_dataset")
```

这将创建一个包含您的音频数据集的数据集存储库：

```
my_dataset/
├── README.md
└── data/
    └── train-00000-of-00001.parquet
```

## 音频文件夹`AudioFolder` 是一个数据集生成器，旨在快速加载包含数千个音频文件的音频数据集，而无需您编写任何代码。

> [!提示]
> 💡 查看 [Split pattern hierarchy](repository_structure#split-pattern-hierarchy) 以了解有关 `AudioFolder` 如何根据数据集存储库结构创建数据集拆分的更多信息。

`AudioFolder` 根据目录名称自动推断数据集的类标签。将数据集存储在如下目录结构中：

```
folder/train/dog/golden_retriever.mp3
folder/train/dog/german_shepherd.mp3
folder/train/dog/chihuahua.mp3

folder/train/cat/maine_coon.mp3
folder/train/cat/bengal.mp3
folder/train/cat/birman.mp3
```

如果数据集遵循`AudioFolder`结构，则可以直接使用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)加载：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_name")
```

这相当于在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中手动传递 `audiofolder` 以及在 `data_dir` 中的目录：

```py
>>> dataset = load_dataset("audiofolder", data_dir="/path/to/folder")
```

您还可以使用`audiofolder`加载涉及多个分割的数据集。为此，您的数据集目录应具有以下结构：

```
folder/train/dog/golden_retriever.mp3
folder/train/cat/maine_coon.mp3
folder/test/dog/german_shepherd.mp3
folder/test/cat/bengal.mp3
```

> [!警告]
> 如果所有音频文件都包含在一个目录中或者不在同一级别的目录结构中，则不会自动添加`label` 列。如果需要，请显式设置 `drop_labels=False`。如果您想要包含有关数据集的其他信息（例如文本标题或边界框），请将其作为 `metadata.csv` 文件添加到您的文件夹中。这使您可以快速为不同的计算机视觉任务（例如文本字幕或对象检测）创建数据集。您还可以使用 JSONL 文件 `metadata.jsonl` 或 Parquet 文件 `metadata.parquet`。

```
folder/train/metadata.csv
folder/train/0001.mp3
folder/train/0002.mp3
folder/train/0003.mp3
```

您还可以压缩音频文件，在这种情况下，每个 zip 都应包含音频文件和元数据

```
folder/train.zip
folder/test.zip
folder/validation.zip
```

您的 `metadata.csv` 文件必须有一个 `file_name` 或 `*_file_name` 字段，用于将音频文件与其元数据链接起来：

```csv
file_name,additional_feature
0001.mp3,This is a first value of a text feature you added to your audio files
0002.mp3,This is a second value of a text feature you added to your audio files
0003.mp3,This is a third value of a text feature you added to your audio files
```

或使用`metadata.jsonl`：

```jsonl
{"file_name": "0001.mp3", "additional_feature": "This is a first value of a text feature you added to your audio files"}
{"file_name": "0002.mp3", "additional_feature": "This is a second value of a text feature you added to your audio files"}
{"file_name": "0003.mp3", "additional_feature": "This is a third value of a text feature you added to your audio files"}
```

这里的`file_name`必须是元数据文件旁边的音频文件的名称。更一般地说，它必须是从包含元数据的目录到音频文件的相对路径。

可以在数据集中的每一行中指向多个音频，例如，如果您的输入和输出都是音频文件：

```jsonl
{"input_file_name": "0001.mp3", "output_file_name": "0001_output.mp3"}
{"input_file_name": "0002.mp3", "output_file_name": "0002_output.mp3"}
{"input_file_name": "0003.mp3", "output_file_name": "0003_output.mp3"}
```

您还可以定义音频文件列表。在这种情况下，您需要将字段命名为 `file_names` 或 `*_file_names`。这是一个例子：

```jsonl
{"recordings_file_names": ["0001_r0.mp3", "0001_r1.mp3"], label: "same_person"}
{"recordings_file_names": ["0002_r0.mp3", "0002_r1.mp3"], label: "same_person"}
{"recordings_file_names": ["0003_r0.mp3", "0003_r1.mp3"], label: "different_person"}
```

## 网络数据集[WebDataset](https://github.com/webdataset/webdataset) 格式基于 TAR 档案，适用于大型音频数据集。
事实上，您可以将音频文件分组到 TAR 存档中（例如每个 TAR 存档 1GB 的音频文件）并拥有数千个 TAR 存档：

```
folder/train/00000.tar
folder/train/00001.tar
folder/train/00002.tar
...
```

在档案中，每个示例都由共享相同前缀的文件组成：

```
e39871fd9fd74f55.mp3
e39871fd9fd74f55.json
f18b91585c4d3f3e.mp3
f18b91585c4d3f3e.json
ede6e66b2fb59aab.mp3
ede6e66b2fb59aab.json
ed600d57fcee4f94.mp3
ed600d57fcee4f94.json
...
```

例如，您可以使用 JSON 或文本文件来放置音频文件标签/标题/边界框。

加载您的 WebDataset，它将在每个文件后缀的列上创建（此处为“mp3”和“json”）：

```python
>>> from datasets import load_dataset

>>> dataset = load_dataset("webdataset", data_dir="/path/to/folder", split="train")
>>> dataset[0]["json"]
{"transcript": "Hello there !", "speaker": "Obi-Wan Kenobi"}
```

每个示例也可以有多个音频文件，如下所示：

```
e39871fd9fd74f55.input.mp3
e39871fd9fd74f55.output.mp3
e39871fd9fd74f55.json
f18b91585c4d3f3e.input.mp3
f18b91585c4d3f3e.output.mp3
f18b91585c4d3f3e.json
...
```

有关 WebDataset 格式和 python 库的更多详细信息，请查看[WebDataset documentation](https://webdataset.github.io/webdataset)。

### 批量映射
https://huggingface.co/docs/datasets/v5.2.0/about_map_batch.md