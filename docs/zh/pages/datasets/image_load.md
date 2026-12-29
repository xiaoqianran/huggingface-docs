<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加载图像数据

图像数据集具有[Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)类型列，其中包含PIL对象。 

> [!提示]
> 要使用图像数据集，您需要安装 `vision` 依赖项。查看 [installation](./installation#vision) 指南以了解如何安装它。

当您加载图像数据集并调用图像列时，图像将被解码为 PIL 图像：

```py
>>> from datasets import load_dataset, Image

>>> dataset = load_dataset("AI-Lab-Makerere/beans", split="train")
>>> dataset[0]["image"]
```

> [!警告]
> 首先使用行索引，然后使用 `image` 列 - `dataset[0]["image"]` 对图像数据集进行索引，以避免对数据集中的所有图像对象进行解码和重新采样。否则，如果您有大量数据集，这可能是一个缓慢且耗时的过程。

有关如何加载任何类型的数据集的指南，请查看一般加载指南。

## 本地文件

您可以从图像路径加载数据集。使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数接受一列图像文件路径，并使用 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 功能将其解码为 PIL 图像：
```py
>>> from datasets import Dataset, Image

>>> dataset = Dataset.from_dict({"image": ["path/to/image_1", "path/to/image_2", ..., "path/to/image_n"]}).cast_column("image", Image())
>>> dataset[0]["image"]
<PIL.PngImagePlugin.PngImageFile image mode=RGBA size=1200x215 at 0x15E6D7160>]
```

如果您只想加载图像数据集的底层路径而不解码图像对象，请在[Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image)功能中设置`decode=False`：

```py
>>> dataset = load_dataset("AI-Lab-Makerere/beans", split="train").cast_column("image", Image(decode=False))
>>> dataset[0]["image"]
{'bytes': None,
 'path': '/root/.cache/huggingface/datasets/downloads/extracted/b0a21163f78769a2cf11f58dfc767fb458fc7cea5c05dccc0144a2c0f0bc1292/train/bean_rust/bean_rust_train.29.jpg'}
```

## 图像文件夹您还可以使用 `ImageFolder` 数据集构建器加载数据集，该构建器不需要编写自定义数据加载器。这使得 `ImageFolder` 非常适合快速创建和加载包含数千张图像的图像数据集，用于不同的视觉任务。您的图像数据集结构应如下所示：

```
folder/train/dog/golden_retriever.png
folder/train/dog/german_shepherd.png
folder/train/dog/chihuahua.png

folder/train/cat/maine_coon.png
folder/train/cat/bengal.png
folder/train/cat/birman.png
```

或者它应该有元数据，例如：

```
folder/train/metadata.csv
folder/train/0001.png
folder/train/0002.png
folder/train/0003.png
```

如果数据集遵循`ImageFolder`结构，则可以直接使用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)加载：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_name")
>>> # OR locally:
>>> dataset = load_dataset("/path/to/folder")
```

对于本地数据集，这相当于在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中手动传递 `imagefolder` 以及在 `data_dir` 中的目录：

```py
>>> dataset = load_dataset("imagefolder", data_dir="/path/to/folder")
```

然后您可以将视频作为 `PIL.Image` 对象访问：

```
>>> dataset["train"][0]
{"image": <PIL.PngImagePlugin.PngImageFile image mode=RGBA size=1200x215 at 0x15E6D7160>, "label": 0}

>>> dataset["train"][-1]
{"image": <PIL.PngImagePlugin.PngImageFile image mode=RGBA size=1200x215 at 0x15E8DAD30>, "label": 1}
```

要忽略元数据文件中的信息，请在[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中设置`drop_metadata=True`：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_with_metadata", drop_metadata=True)
```

如果您没有元数据文件，`ImageFolder`会自动从目录名称推断标签名称。
如果要删除自动创建的标签，请设置`drop_labels=True`。
在这种情况下，您的数据集将仅包含图像列：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_without_metadata", drop_labels=True)
```最后，`filters`参数允许您根据标签或元数据上的条件仅加载数据集的子集。如果元数据采用 Parquet 格式，这尤其有用，因为这种格式可以实现快速过滤。还建议将此参数与`streaming=True`一起使用，因为默认情况下数据集在过滤之前已完全下载。

```python
>>> filters = [("label", "=", 0)]
>>> dataset = load_dataset("username/dataset_name", streaming=True, filters=filters)
```

> [!提示]
> 有关创建您自己的 `ImageFolder` 数据集的更多信息，请查看 [Create an image dataset](./image_dataset) 指南。

## 网络数据集

[WebDataset](https://github.com/webdataset/webdataset) 格式基于 TAR 档案文件夹，适用于大型图像数据集。
由于其大小，WebDatasets 通常以流模式加载（使用`streaming=True`）。

您可以像这样加载 WebDataset：

```python
>>> from datasets import load_dataset

>>> dataset = load_dataset("webdataset", data_dir="/path/to/folder", streaming=True)
```

## 兰斯

[Lance](https://lance.org) 是一种开放式多式联运 Lakehouse 桌子格式。 Lance 表不仅可以本地存储文本和标量值，
还包括大型二进制对象（blob），例如图像、音频和视频以及表格数据。Lance 将您的元数据和图像 blob 保存在一个位置，同时仍然允许您高效地仅扫描您关心的元数据列
无需加载图像字节。准备好后，您可以获取一小部分行（包括图像 blob）并将它们直接写入
你的本地文件系统。

```python
from datasets import load_dataset

# Return as a Hugging Face dataset
ds = load_dataset(
    "lance-format/laion-1m",
    split="train",
    streaming=True
)

dir_name = "laion_samples"
Path(dir_name).mkdir(exist_ok=True)

for idx, row in enumerate(ds.take(3)):
    with open(f"{dir_name}/{idx}.jpg", "wb") as f:
        f.write(row["image"])
```

在此示例中，`image`列包含编码的图像字节，因此您可以将它们直接写入`.jpg`文件。

> [!注意] `datasets` API 目前不会将操作下推到 Lance 表，因此对于较大的数据集，它可能会很慢。
> 现在，直接使用 `lance` Python 包将获得更好的性能。请参阅
> [the Hub](https://huggingface.co/docs/datasets-lance) 的文档，了解使用示例。

## 图像解码

默认情况下，当您迭代数据集时，图像将按顺序解码为 `PIL.Images`。
然而，使用多线程解码可以显着加速数据集：

```python
>>> import os
>>> num_threads = num_threads = min(32, (os.cpu_count() or 1) + 4)
>>> dataset = dataset.decode(num_threads=num_threads)
>>> for example in dataset:  # up to 20 times faster !
...     ...
```

您可以使用`num_threads`启用多线程。这对于加速远程数据流特别有用。
但是，对于快速磁盘上的本地数据，它可能比 `num_threads=0` 慢。如果您对解码为 `PIL.Images` 的图像不感兴趣并且想访问路径/字节，则可以禁用解码：

```python
>>> dataset = dataset.decode(False)
```

注意：[IterableDataset.decode()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.decode)目前仅适用于流数据集。

### 与 PyTorch 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_pytorch.md