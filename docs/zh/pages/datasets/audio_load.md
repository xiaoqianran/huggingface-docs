<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加载音频数据

您可以使用 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能加载音频数据集，该功能在您访问示例时会自动解码和重新采样音频文件。
音频解码基于 [⟦T10⟧](https://github.com/pytorch/torchcodec) python 包，它在底层使用 [⟦T11⟧](https://www.ffmpeg.org/) C 库。

## 安装

要使用音频数据集，您需要安装 `audio` 依赖项。
查看 [installation](./installation#audio) 指南以了解如何安装它。

## 本地文件

您可以使用音频文件的路径加载自己的数据集。使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数获取一列音频文件路径，并将其转换为 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能：

```py
>>> audio_dataset = Dataset.from_dict({"audio": ["path/to/audio_1", "path/to/audio_2", ..., "path/to/audio_n"]}).cast_column("audio", Audio())
>>> audio_dataset[0]["audio"]
<datasets.features._torchcodec.AudioDecoder object at 0x11642b6a0>
```

## 音频文件夹

您还可以使用 `AudioFolder` 数据集生成器加载数据集。它不需要编写自定义数据加载器，因此对于快速创建和加载包含数千个音频文件的音频数据集非常有用。

## 带有元数据的音频文件夹

要将音频文件与元数据信息链接，请确保您的数据集具有 `metadata.csv` 文件。您的数据集结构可能如下所示：

```
folder/train/metadata.csv
folder/train/first_audio_file.mp3
folder/train/second_audio_file.mp3
folder/train/third_audio_file.mp3
```

您的 `metadata.csv` 文件必须有一个 `file_name` 列，用于链接音频文件及其元数据。示例 `metadata.csv` 文件可能如下所示：

```text
file_name,transcription
first_audio_file.mp3,znowu się duch z ciałem zrośnie w młodocianej wstaniesz wiosnie i możesz skutkiem tych leków umierać wstawać wiek wieków dalej tam były przestrogi jak siekać głowę jak nogi
second_audio_file.mp3,już u źwierzyńca podwojów król zasiada przy nim książęta i panowie rada a gdzie wzniosły krążył ganek rycerze obok kochanek król skinął palcem zaczęto igrzysko
third_audio_file.mp3,pewnie kędyś w obłędzie ubite minęły szlaki zaczekajmy dzień jaki poślemy szukać wszędzie dziś jutro pewnie będzie posłali wszędzie sługi czekali dzień i drugi gdy nic nie doczekali z płaczem chcą jechać dali
````AudioFolder` 将加载音频数据并创建一个 `transcription` 列，其中包含来自 `metadata.csv` 的文本：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_name")
>>> # OR locally:
>>> dataset = load_dataset("/path/to/folder")
```

对于本地数据集，这相当于在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中手动传递 `audiofolder` 以及在 `data_dir` 中的目录：

```py
>>> dataset = load_dataset("audiofolder", data_dir="/path/to/folder")
```

元数据也可以指定为 JSON 行，在这种情况下，使用 `metadata.jsonl` 作为元数据文件的名称。这种格式在其中一列很复杂的情况下很有用，例如浮点数列表，以避免解析错误或将复杂值读取为字符串。

要忽略元数据文件中的信息，请在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中设置 `drop_metadata=True`：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_with_metadata", drop_metadata=True)
```

如果您没有元数据文件，`AudioFolder`会自动从目录名称推断标签名称。
如果要删除自动创建的标签，请设置`drop_labels=True`。
在这种情况下，您的数据集将仅包含音频列：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_without_metadata", drop_labels=True)
```

最后，`filters`参数允许您根据标签或元数据上的条件仅加载数据集的子集。如果元数据采用 Parquet 格式，这尤其有用，因为这种格式可以实现快速过滤。还建议将此参数与`streaming=True`一起使用，因为默认情况下数据集在过滤之前已完全下载。

```python
>>> filters = [("label", "=", 0)]
>>> dataset = load_dataset("username/dataset_name", streaming=True, filters=filters)
```> [!提示]
> 有关创建您自己的 `AudioFolder` 数据集的更多信息，请查看 [Create an audio dataset](./audio_dataset) 指南。

有关如何加载任何类型的数据集的指南，请查看一般加载指南。

## 音频解码

默认情况下，当您迭代数据集时，音频文件将按顺序解码为 torchcodec [⟦T30⟧](https://meta-pytorch.org/torchcodec/stable/generated/torchcodec.decoders.AudioDecoder.html#torchcodec.decoders.AudioDecoder) 对象。
然而，使用多线程解码可以显着加速数据集：

```python
>>> import os
>>> num_threads = num_threads = min(32, (os.cpu_count() or 1) + 4)
>>> dataset = dataset.decode(num_threads=num_threads)
>>> for example in dataset:  # up to 20 times faster !
...     ...
```

您可以使用`num_threads`启用多线程。这对于加速远程数据流特别有用。
但是，对于快速磁盘上的本地数据，它可能比 `num_threads=0` 慢。

如果您对解码为 NumPy 数组的图像不感兴趣，并且想访问路径/字节，则可以禁用解码：

```python
>>> dataset = dataset.decode(False)
```

注意：[IterableDataset.decode()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.decode)目前仅适用于流数据集。

### 数据集🤝 箭头
https://huggingface.co/docs/datasets/v5.2.0/about_arrow.md