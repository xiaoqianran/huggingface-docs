<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建数据集

有时，如果您使用自己的数据，则可能需要创建数据集。使用 🤗 Datasets 创建数据集可为您的数据集赋予该库的所有优势：快速加载和处理、[stream enormous datasets](stream)、[memory-mapping](https://huggingface.co/course/chapter5/4?fw=pt#the-magic-of-memory-mapping) 等等。您可以使用 🤗 数据集低代码方法轻松快速地创建数据集，从而减少开始训练模型所需的时间。在许多情况下，就像[dragging and dropping](upload_dataset#upload-with-the-hub-ui) 将数据文件放入 Hub 上的数据集存储库一样简单。

在本教程中，您将学习如何使用 🤗 数据集低代码方法从您自己的数据创建数据集。

> **注意**
>
> 如果您想了解如何加载现有数据集，或者如何加载本地和远程文件（CSV、JSON、Parquet 等），请参阅[Load guide](https://huggingface.co/docs/datasets/loading)。

本教程涵盖：

- 基于文件夹的构建器，用于快速创建图像或音频数据集
- `from_` 从本地Python对象创建数据集的方法

## 基于文件的构建器

🤗 数据集支持`csv`、`json/jsonl`、`parquet`、`txt`等多种常见格式。

例如，它可以读取由一个或多个 CSV 文件组成的数据集（在本例中，将 CSV 文件作为列表传递）：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("csv", data_files="my_file.csv")
```要获取支持的格式和代码示例的列表，请遵循本指南[here](https://huggingface.co/docs/datasets/loading#local-and-remote-files)。

## 基于文件夹的构建器

有两个基于文件夹的构建器：`ImageFolder` 和 `AudioFolder`。这些是低代码方法，用于快速创建包含数千个示例的图像或语音和音频数据集。它们非常适合在扩展到更大的数据集之前快速构建计算机视觉和语音模型原型。基于文件夹的构建器获取您的数据并自动生成数据集的特征、分割和标签。在引擎盖下：

- `ImageFolder` 使用[Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 功能来解码图像文件。支持许多图像扩展格式，例如 jpg 和 png，但也支持其他格式。您可以查看支持的图像扩展的完整[list](https://github.com/huggingface/datasets/blob/b5672a956d5de864e6f5550e493527d962d6ae55/src/datasets/packaged_modules/imagefolder/imagefolder.py#L39)。
- `AudioFolder` 使用[Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能来解码音频文件。支持 wav、mp3 甚至 mp4 等扩展，您可以查看支持的音频扩展的完整[list](https://ffmpeg.org/ffmpeg-formats.html)。解码是通过ffmpeg完成的。

数据集分割是从存储库结构生成的，标签名称是从目录名称自动推断出来的。

例如，如果您的图像数据集（与音频数据集相同）存储如下：

```
pokemon/train/grass/bulbasaur.png
pokemon/train/fire/charmander.png
pokemon/train/water/squirtle.png

pokemon/test/grass/ivysaur.png
pokemon/test/fire/charmeleon.png
pokemon/test/water/wartortle.png
```然后，这就是基于文件夹的构建器生成示例的方式：

  

通过在[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中指定`imagefolder`来创建图像数据集：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("imagefolder", data_dir="/path/to/pokemon")
```

音频数据集的创建方式相同，只不过您在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中指定了 `audiofolder`：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("audiofolder", data_dir="/path/to/folder")
```

有关数据集的任何其他信息（例如文本标题或转录）都可以包含在包含数据集的文件夹中的 `metadata.csv` 文件中。元数据文件需要有一个 `file_name` 列，将图像或音频文件链接到其相应的元数据：

```
file_name, text
bulbasaur.png, There is a plant seed on its back right from the day this Pokémon is born.
charmander.png, It has a preference for hot things.
squirtle.png, When it retracts its long neck into its shell, it squirts out water with vigorous force.
```

要了解有关每个基于文件夹的构建器的更多信息，请查看 ImageFolder、AudioFolder 或 MeshFolder 指南。

## 来自 Python 字典

您还可以根据 Python 字典中的数据创建数据集。您可以通过两种方式使用 `from_` 方法创建数据集：

    * 由于生成器的迭代行为，[from_generator()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_generator) 方法是从 [generator](https://wiki.python.org/moin/Generators) 创建数据集的最节省内存的方法。当您处理可能无法放入内存的非常大的数据集时，这尤其有用，因为数据集是在磁盘上逐步生成的，然后进行内存映射。

    ```py
    >>> from datasets import Dataset
    >>> def gen():
    ...     yield {"pokemon": "bulbasaur", "type": "grass"}
    ...     yield {"pokemon": "squirtle", "type": "water"}
    >>> ds = Dataset.from_generator(gen)
    >>> ds[0]
    {"pokemon": "bulbasaur", "type": "grass"}
    ```

    基于生成器的 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 需要使用 `for` 循环进行迭代，例如：```py
    >>> from datasets import IterableDataset
    >>> ds = IterableDataset.from_generator(gen)
    >>> for example in ds:
    ...     print(example)
    {"pokemon": "bulbasaur", "type": "grass"}
    {"pokemon": "squirtle", "type": "water"}
    ```

    * [from_dict()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_dict) 方法是从字典创建数据集的直接方法：

    ```py
    >>> from datasets import Dataset
    >>> ds = Dataset.from_dict({"pokemon": ["bulbasaur", "squirtle"], "type": ["grass", "water"]})
    >>> ds[0]
    {"pokemon": "bulbasaur", "type": "grass"}
    ```

    要创建图像或音频数据集，请将 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 方法与 [from_dict()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.from_dict) 链接起来，并指定列和要素类型。例如，要创建音频数据集：

    ```py
    >>> audio_dataset = Dataset.from_dict({"audio": ["path/to/audio_1", ..., "path/to/audio_n"]}).cast_column("audio", Audio())
    ```

现在您已经知道如何创建数据集，请考虑在 Hub 上共享它，以便社区也可以从您的工作中受益！继续下一部分，了解如何共享数据集。

### 从 Hub 加载数据集
https://huggingface.co/docs/datasets/v5.2.0/load_hub.md