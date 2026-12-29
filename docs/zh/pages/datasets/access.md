<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 了解你的数据集

有两种类型的数据集对象，常规 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 和 ✨ [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) ✨。 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 提供对行的快速随机访问和内存映射，以便加载大型数据集仅使用相对少量的设备内存。但对于非常非常大的数据集，甚至无法容纳在磁盘或内存中，[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 允许您访问和使用数据集，而无需等待它完全下载！

本教程将向您展示如何加载和访问 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 和 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。

## 数据集

当您加载数据集拆分时，您将获得一个 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象。您可以使用 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象做很多事情，这就是为什么学习如何操作存储在其中的数据并与之交互非常重要。 
 
本教程使用 [rotten_tomatoes](https://huggingface.co/datasets/rotten_tomatoes) 数据集，但请随意加载您想要的任何数据集并继续操作！

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
```

### 索引

[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 包含数据列，每列可以是不同类型的数据。 *索引*或轴标签用于访问数据集中的示例。例如，按行索引会返回数据集中示例的字典：

```py
# Get the first row in the dataset
>>> dataset[0]
{'label': 1,
 'text': 'the rock is destined to be the 21st century\'s new " conan " and that he\'s going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'}
```

使用 `-` 运算符从数据集的末尾开始：

```py
# Get the last row in the dataset
>>> dataset[-1]
{'label': 0,
 'text': 'things really get weird , though not particularly scary : the movie is all portent and no content .'}
```按列名索引会返回该列中所有值的列表：

```py
>>> dataset["text"]
['the rock is destined to be the 21st century\'s new " conan " and that he\'s going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .',
 'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson\'s expanded vision of j . r . r . tolkien\'s middle-earth .',
 'effective but too-tepid biopic',
 ...,
 'things really get weird , though not particularly scary : the movie is all portent and no content .']
```

您可以组合行和列名称索引以返回某个位置的特定值：

```py
>>> dataset[0]["text"]
'the rock is destined to be the 21st century\'s new " conan " and that he\'s going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .'
```

索引顺序并不重要。按列名索引首先返回一个 [Column](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Column) 对象，您可以像往常一样使用行索引对其进行索引：

```py
>>> import time

>>> start_time = time.time()
>>> text = dataset[0]["text"]
>>> end_time = time.time()
>>> print(f"Elapsed time: {end_time - start_time:.4f} seconds")
Elapsed time: 0.0031 seconds

>>> start_time = time.time()
>>> text = dataset["text"][0]
>>> end_time = time.time()
>>> print(f"Elapsed time: {end_time - start_time:.4f} seconds")
Elapsed time: 0.0042 seconds
```

### 切片

切片返回数据集的切片或子集，这对于一次查看多行很有用。要对数据集进行切片，请使用 `:` 运算符指定位置范围。 

```py
# Get the first three rows
>>> dataset[:3]
{'label': [1, 1, 1],
 'text': ['the rock is destined to be the 21st century\'s new " conan " and that he\'s going to make a splash even greater than arnold schwarzenegger , jean-claud van damme or steven segal .',
  'the gorgeously elaborate continuation of " the lord of the rings " trilogy is so huge that a column of words cannot adequately describe co-writer/director peter jackson\'s expanded vision of j . r . r . tolkien\'s middle-earth .',
  'effective but too-tepid biopic']}

# Get rows between three and six
>>> dataset[3:6]
{'label': [1, 1, 1],
 'text': ['if you sometimes like to go to the movies to have fun , wasabi is a good place to start .',
  "emerges as something rare , an issue movie that's so honest and keenly observed that it doesn't feel like one .",
  'the film provides some great insight into the neurotic mindset of all comics -- even those who have reached the absolute top of the game .']}
```

## 可迭代数据集

当您将[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中的`streaming`参数设置为`True`时，会加载[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)：

```py
>>> from datasets import load_dataset

>>> iterable_dataset = load_dataset("ethz/food101", split="train", streaming=True)
>>> for example in iterable_dataset:
...     print(example)
...     break
{'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=384x512 at 0x7F0681F5C520>, 'label': 6}
```

您还可以从*现有* [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 创建[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)，但它比流模式更快，因为数据集是从本地文件流式传输的：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("cornell-movie-review-data/rotten_tomatoes", split="train")
>>> iterable_dataset = dataset.to_iterable_dataset()
```

[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 一次一个示例地逐步迭代数据集，因此您无需等待整个数据集下载完毕即可使用它。正如您可以想象的，这对于您想要立即使用的大型数据集非常有用！

### 索引[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 的行为与常规 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 不同。您无法随机访问 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 中的示例。相反，您应该迭代其元素，例如，通过调用 `next(iter())` 或使用 `for` 循环来返回 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 中的下一项：

```py
>>> next(iter(iterable_dataset))
{'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=384x512 at 0x7F0681F59B50>,
 'label': 6}

>>> for example in iterable_dataset:
...     print(example)
...     break
{'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=384x512 at 0x7F7479DE82B0>, 'label': 6}
```

但是 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 支持列索引，该索引返回列值的可迭代对象：

```py
>>> next(iter(iterable_dataset["label"]))
6
```

### 创建子集

您可以使用 [IterableDataset.take()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.take) 返回数据集的子集，其中包含特定数量的示例：

```py
# Get first three examples
>>> list(iterable_dataset.take(3))
[{'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=384x512 at 0x7F7479DEE9D0>,
  'label': 6},
 {'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x512 at 0x7F7479DE8190>,
  'label': 6},
 {'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=512x383 at 0x7F7479DE8310>,
  'label': 6}]
```

但与 [slicing](access/#slicing) 不同，[IterableDataset.take()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.take) 创建了一个新的 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。 

## 后续步骤

有兴趣了解更多关于这两类数据集之间的差异吗？在 [Differences between ⟦T18⟧ and ⟦T19⟧](about_mapstyle_vs_iterable) 概念指南中了解有关它们的更多信息。

要更多地实践这些数据集类型，请查看 [Process](process) 指南以了解如何预处理 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [Stream](stream) 指南以了解如何预处理 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。

### 处理音频数据
https://huggingface.co/docs/datasets/v5.2.0/audio_process.md