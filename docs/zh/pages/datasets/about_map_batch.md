<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 批量映射

将[Dataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)的实用性与批处理模式结合起来非常强大。它允许您加快处理速度，并自由控制生成的数据集的大小。 

## 需要速度

批量映射的主要目标是加快处理速度。很多时候，处理批量数据比处理单个示例更快。当然，批量映射适合标记化。例如，🤗 [Tokenizers](https://huggingface.co/docs/tokenizers/python/latest/) 库在批处理方面工作得更快，因为它并行化了批处理中所有示例的标记化。

## 输入大小！= 输出大小

控制生成的数据集大小的能力可用于许多有趣的用例。在操作方法 [map](#map) 部分中，提供了使用批量映射来执行以下操作的示例：

- 将长句子分成较短的块。
- 使用额外的标记来扩充数据集。

了解其工作原理很有帮助，因此您可以想出自己的方法来使用批量映射。此时，您可能想知道如何控制生成的数据集的大小。答案是：**映射函数不必返回相同大小的输出批次**。换句话说，您的映射函数输入可以是一批大小`N`，并返回一批大小`M`。输出`M`可以大于或小于`N`。这意味着您可以连接示例、分割示例，甚至添加更多示例！

但是，请记住，输出字典中的所有值必须包含与输出字典中其他字段**相同数量的元素**。否则，无法定义映射函数返回的输出中的示例数量。映射函数处理的连续批次之间的数量可能会有所不同。但对于单个批次，输出字典的所有值应具有相同的长度（即元素数量）。

例如，在 1 列 3 行的数据集中，如果使用 `map` 返回行数是两倍的新列，则会出现错误。
在本例中，您最终会得到一列 3 行，以及一列 6 行。如您所见，该表无效：

```py
>>> from datasets import Dataset
>>> dataset = Dataset.from_dict({"a": [0, 1, 2]})
>>> dataset.map(lambda batch: {"b": batch["a"] * 2}, batched=True)  # new column with 6 elements: [0, 1, 2, 0, 1, 2]
'ArrowInvalid: Column 1 named b expected length 3 but got length 6'
```

要使其有效，您必须删除其中一列：```py
>>> from datasets import Dataset
>>> dataset = Dataset.from_dict({"a": [0, 1, 2]})
>>> dataset_with_duplicates = dataset.map(lambda batch: {"b": batch["a"] * 2}, remove_columns=["a"], batched=True)
>>> len(dataset_with_duplicates)
6
```
或者，您可以覆盖现有列以获得相同的结果。
例如，以下是如何通过覆盖列 `"a"` 来复制数据集中的每一行：

```py
>>> from datasets import Dataset
>>> dataset = Dataset.from_dict({"a": [0, 1, 2]})
# overwrites the existing "a" column with duplicated values
>>> duplicated_dataset = dataset.map(
...     lambda batch: {"a": [x for x in batch["a"] for _ in range(2)]},
...     batched=True
... )
>>> duplicated_dataset
Dataset({
    features: ['a'],
    num_rows: 6
})
>>> duplicated_dataset["a"]
[0, 0, 1, 1, 2, 2]
```

### 与 Panda 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_pandas.md