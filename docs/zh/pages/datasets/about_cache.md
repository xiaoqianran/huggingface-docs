<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 缓存

缓存是🤗数据集如此高效的原因之一。它存储以前下载和处理的数据集，因此当您需要再次使用它们时，它们会直接从缓存中重新加载。这避免了必须重新下载数据集或重新应用处理功能。即使您关闭并启动另一个 Python 会话后，🤗 数据集也会直接从缓存重新加载您的数据集！

## 指纹

缓存如何跟踪应用于数据集的转换？嗯，🤗 数据集为缓存文件分配指纹。指纹跟踪数据集的当前状态。初始指纹是使用 Arrow 表中的哈希值计算的，如果数据集位于磁盘上，则使用 Arrow 文件的哈希值计算。后续指纹是通过组合先前状态的指纹和所应用的最新变换的散列来计算的。 

> [!提示]
> 变换是[How-to Process](./process)指南中的任何处理方法，例如[Dataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)或[Dataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.shuffle)。

以下是实际指纹的样子：

```py
>>> from datasets import Dataset
>>> dataset1 = Dataset.from_dict({"a": [0, 1, 2]})
>>> dataset2 = dataset1.map(lambda x: {"a": x["a"] + 1})
>>> print(dataset1._fingerprint, dataset2._fingerprint)
d19493523d95e2dc 5b86abacd4b42434
```

为了使转换可哈希，它需要通过 [dill](https://dill.readthedocs.io/en/latest/) 或 [pickle](https://docs.python.org/3/library/pickle) 进行挑选。当您使用不可哈希转换时，🤗 数据集会使用随机指纹并发出警告。不可散列变换被认为与之前的变换不同。因此，🤗 数据集将重新计算所有转换。确保您的转换可以使用 pickle 或 dill 进行序列化，以避免这种情况！

🤗 数据集重新计算所有内容的一个例子是禁用缓存时。发生这种情况时，每次都会生成缓存文件并将它们写入临时目录。 Python 会话结束后，临时目录中的缓存文件将被删除。为这些缓存文件分配随机散列，而不是指纹。 

> [!提示]
> 禁用缓存时，请使用[Dataset.save_to_disk()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.save_to_disk)保存转换后的数据集，否则会话结束后它将被删除。

## 哈希

通过对传递给 `map` 的函数以及 `map` 参数（`batch_size`、`remove_columns` 等）进行哈希处理来更新数据集的指纹。

您可以使用 [fingerprint.Hasher](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.fingerprint.Hasher) 检查任何 Python 对象的哈希值：

```py
>>> from datasets.fingerprint import Hasher
>>> my_func = lambda example: {"length": len(example["text"])}
>>> print(Hasher.hash(my_func))
'3d35e2b3e94c81d6'
```哈希值是通过使用 `dill` pickler 转储对象并哈希转储的字节来计算的。
pickler 递归地转储函数中使用的所有变量，因此您对函数中使用的对象所做的任何更改都将导致哈希值更改。

如果您的某个函数在会话之间似乎没有相同的哈希值，则意味着它的至少一个变量包含一个不确定的 Python 对象。
发生这种情况时，请随意对您发现可疑的任何对象进行散列，以尝试找到导致散列更改的对象。
例如，如果您使用的列表的元素顺序在会话中不确定，则哈希在会话中也不会相同。

### 加载pdf数据
https://huggingface.co/docs/datasets/v5.2.0/document_load.md