<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 从 Hub 加载数据集

寻找可重复且可访问的高质量数据集可能很困难。 🤗 数据集的主要目标之一是提供一种简单的方法来加载任何格式或类型的数据集。最简单的入门方法是在 [Hugging Face Hub](https://huggingface.co/datasets)（社区驱动的 NLP、计算机视觉和音频任务数据集集合）上发现现有数据集，并使用 🤗 数据集下载和生成数据集。

本教程使用 [rotten_tomatoes](https://huggingface.co/datasets/rotten_tomatoes) 和 [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14) 数据集，但请随意加载您想要的任何数据集并继续操作。现在前往中心并找到适合您任务的数据集！

## 加载数据集

在花时间下载数据集之前，快速获取有关数据集的一些一般信息通常会很有帮助。数据集的信息存储在[DatasetInfo](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetInfo)内，可以包括数据集描述、特征和数据集大小等信息。 

使用 [load_dataset_builder()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset_builder) 函数加载数据集生成器并检查数据集的属性，而无需承诺下载它：

```py
>>> from datasets import load_dataset_builder
>>> ds_builder = load_dataset_builder("cornell-movie-review-data/rotten_tomatoes")

# Inspect dataset description
>>> ds_builder.info.description
Movie Review Dataset. This is a dataset of containing 5,331 positive and 5,331 negative processed sentences from Rotten Tomatoes movie reviews. This data was first used in Bo Pang and Lillian Lee, ``Seeing stars: Exploiting class relationships for sentiment categorization with respect to rating scales.'', Proceedings of the ACL, 2005.

# Inspect dataset features
>>> ds_builder.info.features
{'label': ClassLabel(names=['neg', 'pos']),
 'text': Value('string')}
```

如果您对数据集感到满意，请使用 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 加载它：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
```

## 分裂分割是数据集的特定子集，例如 `train` 和 `test`。使用 [get_dataset_split_names()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.get_dataset_split_names) 函数列出数据集的拆分名称：

```py
>>> from datasets import get_dataset_split_names

>>> get_dataset_split_names("cornell-movie-review-data/rotten_tomatoes")
['train', 'validation', 'test']
```

然后您可以使用 `split` 参数加载特定的分割。加载数据集`split`返回一个[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)对象：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> dataset
Dataset({
    features: ['text', 'label'],
    num_rows: 8530
})
```

如果您不指定 `split`，🤗 Datasets 将返回一个 [DatasetDict](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict) 对象：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes")
DatasetDict({
    train: Dataset({
        features: ['text', 'label'],
        num_rows: 8530
    })
    validation: Dataset({
        features: ['text', 'label'],
        num_rows: 1066
    })
    test: Dataset({
        features: ['text', 'label'],
        num_rows: 1066
    })
})
```

## 配置

一些数据集包含多个子数据集。例如，[MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)数据集有多个子数据集，每个子​​数据集包含不同语言的音频数据。这些子数据集称为“配置”或“子集”，加载数据集时必须明确选择一个。如果您不提供配置名称，🤗 Datasets 将引发 `ValueError` 并提醒您选择配置。

使用 [get_dataset_config_names()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.get_dataset_config_names) 函数检索数据集可用的所有可能配置的列表：

```py
>>> from datasets import get_dataset_config_names

>>> configs = get_dataset_config_names("PolyAI/minds14")
>>> print(configs)
['cs-CZ', 'de-DE', 'en-AU', 'en-GB', 'en-US', 'es-ES', 'fr-FR', 'it-IT', 'ko-KR', 'nl-NL', 'pl-PL', 'pt-PT', 'ru-RU', 'zh-CN', 'all']
```

然后加载你想要的配置：

```py
>>> from datasets import load_dataset

>>> mindsFR = load_dataset("PolyAI/minds14", "fr-FR", split="train")
```

### 加载表格数据
https://huggingface.co/docs/datasets/v5.2.0/tabular_load.md