<!-- huggingface-docs: machine-translated zh-CN from English source -->

# Dataset 和 IterableDataset 之间的区别

有两种类型的数据集对象，[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)和[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。
您选择使用或创建哪种类型的数据集取决于数据集的大小。
一般来说，由于其惰性行为和速度优势，[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)非常适合大型数据集（想想数百GB！），而[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)则适合其他所有数据集。
本页面将比较 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 和 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 之间的差异，以帮助您选择适合您的数据集对象。

## 下载和流式传输

当您拥有常规 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 时，您可以使用 `my_dataset[0]` 访问它。这提供了对行的随机访问。
此类数据集也称为“地图式”数据集。
例如，您可以像这样下载 ImageNet-1k 并访问任意行：

```python
from datasets import load_dataset

imagenet = load_dataset("timm/imagenet-1k-wds", split="train")  # downloads the full dataset
print(imagenet[0])
```但需要注意的是，您必须将整个数据集存储在磁盘或内存中，这会阻止您访问大于磁盘的数据集。
因为对于大数据集可能会变得不方便，所以存在另一种类型的数据集，[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)。
当您拥有 `IterableDataset` 时，您可以使用 `for` 循环访问它，以便在迭代数据集时逐步加载数据。
这样，只有一小部分示例会加载到内存中，并且您不会在磁盘上写入任何内容。

例如，您可以流式传输 ImageNet-1k 数据集，而无需将其下载到磁盘上：

```python
from datasets import load_dataset

imagenet = load_dataset("timm/imagenet-1k-wds", split="train", streaming=True)  # will start loading the data when iterated over
for example in imagenet:
    print(example)
    break
```

流式传输可以读取在线数据，而无需将任何文件写入磁盘。
例如，您可以流式传输由多个分片组成的数据集，每个分片都有数百 GB，例如 [C4](https://huggingface.co/datasets/c4) 或 [LAION-2B](https://huggingface.co/datasets/laion/laion2B-en)。
了解有关如何在 [Dataset Streaming Guide](./stream) 中流式传输数据集的更多信息。

但这并不是唯一的区别，因为在数据集创建和处理方面也存在 `IterableDataset` 的“惰性”行为。

## 创建地图式数据集和可迭代数据集

您可以使用列表或字典创建[Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)，并且数据完全转换为箭头，以便您可以轻松访问任何行：
```python
my_dataset = Dataset.from_dict({"col_1": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]})
print(my_dataset[0])
```另一方面，要创建 `IterableDataset`，您必须提供一种“惰性”方式来加载数据。
在Python中，我们一般使用生成器函数。这些函数 `yield` 一次一个示例，这意味着您无法像常规 `Dataset` 一样通过切片来访问一行：
```python
def my_generator(n):
    for i in range(n):
        yield {"col_1": i}

my_iterable_dataset = IterableDataset.from_generator(my_generator, gen_kwargs={"n": 10})
for example in my_iterable_dataset:
    print(example)
    break
```

## 完整、渐进地加载本地文件

可以使用 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 将本地或远程数据文件转换为 Arrow [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)：
```python
data_files = {"train": ["path/to/data.csv"]}
my_dataset = load_dataset("csv", data_files=data_files, split="train")
print(my_dataset[0])
```

但是，这需要从 CSV 到 Arrow 格式的转换步骤，如果数据集很大，则需要时间和磁盘空间。

为了节省磁盘空间并跳过转换步骤，您可以通过直接从本地文件流式传输来定义`IterableDataset`。
这样，当您迭代数据集时，会逐渐从本地文件中读取数据：

```python
data_files = {"train": ["path/to/data.csv"]}
my_iterable_dataset = load_dataset("csv", data_files=data_files, split="train", streaming=True)
for example in my_iterable_dataset:  # this reads the CSV file progressively as you iterate over the dataset
    print(example)
    break
```

支持多种文件格式，例如 CSV、JSONL 和 Parquet，以及图像和音频文件。
您可以在相应的指南中找到有关加载[tabular](./tabular_load)、[text](./nlp_load)、[vision](./image_load)和[audio](./audio_load])数据集的更多信息。

## 热切数据处理和惰性数据处理

当您使用 [Dataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 处理 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象时，会立即处理并返回整个数据集。
例如，这类似于 `pandas` 的工作原理。

```python
my_dataset = my_dataset.map(process_fn)  # process_fn is applied on all the examples of the dataset
print(my_dataset[0])
```另一方面，由于 `IterableDataset` 的“惰性”本质，调用 [IterableDataset.map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.map) 不会将 `map` 函数应用于整个数据集。
相反，您的 `map` 函数是即时应用的。

因此，您可以链接多个处理步骤，并且当您开始迭代数据集时，它们将同时运行：

```python
my_iterable_dataset = my_iterable_dataset.map(process_fn_1)
my_iterable_dataset = my_iterable_dataset.filter(filter_fn)
my_iterable_dataset = my_iterable_dataset.map(process_fn_2)

# process_fn_1, filter_fn and process_fn_2 are applied on-the-fly when iterating over the dataset
for example in my_iterable_dataset:  
    print(example)
    break
```

## 精确且快速的近似洗牌

当您使用 [Dataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.shuffle) 打乱 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 时，您将应用数据集的精确打乱。
它的工作原理是获取一个索引列表 `[0, 1, 2, ... len(my_dataset) - 1]` 并打乱该列表。
然后，访问 `my_dataset[0]` 返回由已打乱的索引映射的第一个元素定义的行和索引：
```python
my_dataset = my_dataset.shuffle(seed=42)
print(my_dataset[0])
```

由于在 `IterableDataset` 的情况下我们无法随机访问行，因此我们无法使用索引的打乱列表并访问任意位置的行。
这阻止了精确洗牌的使用。
相反，[IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle) 中使用了快速近似洗牌。
它使用随机缓冲区从数据集中迭代地采样随机示例。
由于数据集仍然是迭代读取的，因此它提供了出色的速度性能：
```python
my_iterable_dataset = my_iterable_dataset.shuffle(seed=42, buffer_size=100)
for example in my_iterable_dataset:
    print(example)
    break
```但使用混洗缓冲区不足以为机器学习模型训练提供令人满意的混洗。因此，如果您的数据集由多个文件或源组成，[IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle) 还会对数据集分片进行打乱。此外，它一次最多使用 `max_buffer_input_shards` 分片（默认为 10）填充缓冲区，这极大地提高了混洗质量：

```python
# Stream from the internet
my_iterable_dataset = load_dataset("deepmind/code_contests", split="train", streaming=True)
my_iterable_dataset.num_shards  # 39

# Stream from local files
data_files = {"train": [f"path/to/data_{i}.csv" for i in range(1024)]}
my_iterable_dataset = load_dataset("csv", data_files=data_files, split="train", streaming=True)
my_iterable_dataset.num_shards  # 1024

# From a generator function
def my_generator(n, sources):
    for source in sources:
        for example_id_for_current_source in range(n):
            yield {"example_id": f"{source}_{example_id_for_current_source}"}

gen_kwargs = {"n": 10, "sources": [f"path/to/data_{i}" for i in range(1024)]}
my_iterable_dataset = IterableDataset.from_generator(my_generator, gen_kwargs=gen_kwargs)
my_iterable_dataset.num_shards  # 1024
```

> [!提示]
>
> 如果您的数据集文件较少，您可以通过在洗牌前调用[reshard()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.reshard)来提高洗牌质量。例如，对于 Parquet 数据集，此数据集使用行组进行重新分片，而不是每个分片一个文件，从而为您提供更多的分片进行洗牌。

## 速度差异

常规 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 对象基于 Arrow，它提供对行的快速随机访问。
由于内存映射以及 Arrow 是内存格式这一事实，从磁盘读取数据不会执行昂贵的系统调用和反序列化。
当使用 `for` 循环迭代连续的 Arrow 记录批次时，它可以提供更快的数据加载。然而，一旦您的 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 有了索引映射（例如通过 [Dataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.shuffle)），速度就会变慢 10 倍。
这是因为需要一个额外的步骤来使用索引映射来读取要读取的行索引，最重要的是，您不再读取连续的数据块。
要恢复速度，您需要使用 [Dataset.flatten_indices()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.flatten_indices) 再次重写磁盘上的整个数据集，这会删除索引映射。
不过，这可能需要很长时间，具体取决于数据集的大小：

```python
my_dataset[0]  # fast
my_dataset = my_dataset.shuffle(seed=42)
my_dataset[0]  # up to 10x slower
my_dataset = my_dataset.flatten_indices()  # rewrite the shuffled dataset on disk as contiguous chunks of data
my_dataset[0]  # fast again
```

在这种情况下，我们建议切换到[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)并利用其快速近似洗牌方法[IterableDataset.shuffle()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.shuffle)。
它仅打乱分片顺序并向数据集添加打乱缓冲区，从而使数据集的速度保持最佳。
您还可以轻松重新整理数据集：

```python
for example in enumerate(my_iterable_dataset):  # fast
    pass

shuffled_iterable_dataset = my_iterable_dataset.shuffle(seed=42, buffer_size=100)

for example in enumerate(shuffled_iterable_dataset):  # as fast as before
    pass

shuffled_iterable_dataset = my_iterable_dataset.shuffle(seed=1337, buffer_size=100)  # reshuffling using another seed is instantaneous

for example in enumerate(shuffled_iterable_dataset):  # still as fast as before
    pass
```

如果您在多个时期使用数据集，则在洗牌缓冲区中洗牌分片顺序的有效种子是 `seed + epoch`。
它可以轻松地在纪元之间重新整理数据集：
```python
for epoch in range(n_epochs):
    my_iterable_dataset.set_epoch(epoch)
    for example in my_iterable_dataset:  # fast + reshuffled at each epoch using `effective_seed = seed + epoch`
        pass
```

要重新启动地图样式数据集的迭代，您可以简单地跳过第一个示例：

```python
my_dataset = my_dataset.select(range(start_index, len(dataset)))
```但是，如果您将 `DataLoader` 与 `Sampler` 一起使用，则应该保存采样器的状态（您可能已经编写了一个允许恢复的自定义采样器）。

另一方面，可迭代数据集不提供对特定示例索引的随机访问以从中恢复。但是您可以使用 [IterableDataset.state_dict()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.state_dict) 和 [IterableDataset.load_state_dict()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.load_state_dict) 从检查点恢复，类似于对模型和优化器执行的操作：

```python
>>> iterable_dataset = Dataset.from_dict({"a": range(6)}).to_iterable_dataset(num_shards=3)
>>> # save in the middle of training
>>> state_dict = iterable_dataset.state_dict()
>>> # and resume later
>>> iterable_dataset.load_state_dict(state_dict)
```

在底层，可迭代数据集跟踪当前正在读取的分片以及当前分片中的示例索引，并将此信息存储在 `state_dict` 中。

要从检查点恢复，数据集会跳过之前读取的所有分片，从当前分片重新启动。 
然后它读取分片并跳过示例，直到到达检查点的确切示例。

因此，重新启动数据集非常快，因为它不会重新读取已经迭代过的分片。尽管如此，恢复数据集通常不是即时的，因为它必须从当前分片的开头重新开始读取并跳过示例，直到到达检查点位置。

这可以与 `torchdata` 中的 `StatefulDataLoader` 一起使用，请参阅 [streaming with a PyTorch DataLoader](./use_with_pytorch#stream-data)。

## 从地图样式切换到可迭代样式如果您想受益于 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 的“懒惰”行为或其速度优势，您可以将地图样式 [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 切换为 [IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)：
```python
my_iterable_dataset = my_dataset.to_iterable_dataset()
```

如果您想打乱数据集或[use it with a PyTorch DataLoader](./use_with_pytorch#stream-data)，我们建议生成分片[IterableDataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)：
```python
my_iterable_dataset = my_dataset.to_iterable_dataset(num_shards=1024)
my_iterable_dataset.num_shards  # 1024
```

### 与 PyArrow 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_pyarrow.md