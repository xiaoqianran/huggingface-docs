<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加载网格数据

网格数据集具有[Mesh](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Mesh)类型列，其中包含`trimesh.Trimesh`或`trimesh.Scene`对象。

> [!提示]
> 要使用网格数据集，您需要安装 `mesh` 依赖项。查看 [installation](./installation#mesh) 指南以了解如何安装它。

当您加载网格数据集并调用网格列时，网格将使用 `trimesh` 进行解码：

```py
>>> from datasets import load_dataset, Mesh

>>> dataset = load_dataset("VINAY-UMRETHE/My-Mesh-Dataset", split="train")
>>> dataset[0]["mesh"]
<trimesh.Scene(len(geometry)=33)>
```

根据文件内容，`trimesh`可能返回`trimesh.Trimesh`对象或`trimesh.Scene`对象。

> [!警告]
> 首先使用行索引，然后使用 `mesh` 列 - `dataset[0]["mesh"]` 对网格数据集进行索引，以避免解码数据集中的所有网格文件。否则，如果您有大量数据集，这可能是一个缓慢且耗时的过程。

有关如何加载任何类型的数据集的指南，请查看一般加载指南。

## 本地文件

您可以从网格路径加载数据集。使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数接受一列网格文件路径，并使用 [Mesh](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Mesh) 功能将其解码为 `trimesh` 对象：

```py
>>> from datasets import Dataset, Mesh

>>> dataset = Dataset.from_dict({"mesh": ["path/to/model_1.glb", "path/to/model_2.ply", "path/to/model_3.stl"]}).cast_column("mesh", Mesh())
>>> dataset[0]["mesh"]
<trimesh.Scene(len(geometry)=33)>
```

如果您只想加载网格数据集的底层路径或字节而不解码网格对象，请在[Mesh](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Mesh)功能中设置`decode=False`：

```py
>>> dataset = load_dataset("VINAY-UMRETHE/My-Mesh-Dataset", split="train").cast_column("mesh", Mesh(decode=False))
>>> dataset[0]["mesh"]
{'bytes': b'...',
 'path': '00001.glb'}
```[Mesh](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Mesh) 功能支持 `.glb`、`.ply` 和 `.stl` 文件。根据文件内容，`trimesh`可能返回`trimesh.Trimesh`对象或`trimesh.Scene`对象。

## 网格文件夹

您还可以使用 `MeshFolder` 数据集生成器加载数据集，这不需要编写自定义数据加载器。这使得 `MeshFolder` 对于快速创建和加载具有数千个 3D 文件的网格数据集非常有用。您的网格数据集结构应如下所示：

```text
folder/train/diya/brass_diya.glb
folder/train/diya/clay_diya.ply
folder/train/diya/festival_diya.stl

folder/train/kalash/copper_kalash.glb
folder/train/kalash/pooja_kalash.ply
folder/train/kalash/temple_kalash.stl
```

如果数据集遵循`MeshFolder`结构，则可以直接使用[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)加载：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_name")
>>> # OR locally:
>>> dataset = load_dataset("/path/to/folder")
```

对于本地数据集，这相当于在[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中手动传递`meshfolder`以及`data_dir`中的目录：

```py
>>> dataset = load_dataset("meshfolder", data_dir="/path/to/folder")
```

然后您可以将网格作为 `trimesh` 对象访问：

```py
>>> dataset["train"][0]
{"mesh": <trimesh.Scene(len(geometry)=33)>, "label": 0}
```

要忽略元数据文件中的信息，请在[load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)中设置`drop_metadata=True`：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_with_metadata", drop_metadata=True)
```

如果您没有元数据文件，`MeshFolder`会自动从目录名称推断标签名称。
如果要删除自动创建的标签，请设置`drop_labels=True`。
在这种情况下，您的数据集将仅包含网格列：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("username/dataset_without_metadata", drop_labels=True)
```最后，`filters`参数允许您根据标签或元数据上的条件仅加载数据集的子集。如果元数据采用 Parquet 格式，这尤其有用，因为这种格式可以实现快速过滤。还建议将此参数与`streaming=True`一起使用，因为默认情况下数据集在过滤之前已完全下载。

```python
>>> filters = [("label", "=", 0)]
>>> dataset = load_dataset("username/dataset_name", streaming=True, filters=filters)
```

> [!提示]
> 有关创建您自己的 `MeshFolder` 数据集的更多信息，请查看 [Create a mesh dataset](./mesh_dataset) 指南。

## 网格解码

默认情况下，当您迭代数据集时，网格会按顺序解码为 `trimesh.Trimesh` 或 `trimesh.Scene` 对象。

如果您对解码为 `trimesh` 对象的网格不感兴趣，并且想访问路径或字节，则可以禁用解码：

```python
>>> dataset = dataset.decode(False)
```

注意：[IterableDataset.decode()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset.decode)目前仅适用于流数据集。

### Dataset 和 IterableDataset 之间的区别
https://huggingface.co/docs/datasets/v5.2.0/about_mapstyle_vs_iterable.md