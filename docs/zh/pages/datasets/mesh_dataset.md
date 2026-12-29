<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 创建网格数据集

有两种创建和共享网格数据集的方法。本指南将向您展示如何：

* 使用 [Dataset.push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.push_to_hub) 从 python 中的本地文件创建网格数据集。这是一个简单的方法，只需要在 python 中执行几个步骤。

* 使用`MeshFolder`和一些元数据创建网格数据集。这是一个无代码解决方案，用于快速创建包含数千个 3D 文件的网格数据集。

> [!提示]
> 您可以通过要求用户首先共享其联系信息来控制对数据集的访问。查看 [Gated datasets](https://huggingface.co/docs/hub/datasets-gated) 指南，了解有关如何在集线器上启用此功能的更多信息。

## 本地文件

您可以使用网格文件的路径加载自己的数据集。使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数获取一列网格文件路径，并将其转换为 [Mesh](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Mesh) 功能：

```py
>>> from datasets import Dataset, Mesh

>>> mesh_dataset = Dataset.from_dict({"mesh": ["path/to/model_1.glb", "path/to/model_2.ply", "path/to/model_3.stl"]}).cast_column("mesh", Mesh())
>>> mesh_dataset[0]["mesh"]
<trimesh.Scene(len(geometry)=33)>
```

然后使用 [Dataset.push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.push_to_hub) 将数据集上传到 Hugging Face Hub：

```py
mesh_dataset.push_to_hub("<username>/my_dataset")
```

这将创建一个包含网格数据集的数据集存储库：

```text
my_dataset/README.md
my_dataset/data/train-00000-of-00001.parquet
```

## 网格文件夹

`MeshFolder` 是一个数据集生成器，旨在快速加载包含数千个网格文件的网格数据集，而无需您编写任何代码。> [!提示]
> 查看 [Split pattern hierarchy](repository_structure#split-pattern-hierarchy) 以了解有关 `MeshFolder` 如何根据数据集存储库结构创建数据集拆分的更多信息。

`MeshFolder` 根据目录名称自动推断数据集的类标签。将数据集存储在如下目录结构中：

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

>>> dataset = load_dataset("path/to/folder")
```

这相当于在 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 中手动传递 `meshfolder` 以及在 `data_dir` 中的目录：

```py
>>> dataset = load_dataset("meshfolder", data_dir="/path/to/folder")
```

您还可以使用`meshfolder`加载涉及多个分割的数据集。为此，您的数据集目录应具有以下结构：

```text
folder/train/diya/brass_diya.glb
folder/train/kalash/copper_kalash.glb
folder/test/diya/clay_diya.ply
folder/test/kalash/temple_kalash.stl
```

> [!警告]
> 如果所有网格文件都包含在一个目录中或者不在同一级别的目录结构中，则不会自动添加 `label` 列。如果需要，请明确设置`drop_labels=False`。

如果您想要包含有关数据集的其他信息（例如文本标题或 3D 资产元数据），请将其作为 `metadata.csv` 文件添加到您的文件夹中。您还可以使用 JSONL 文件 `metadata.jsonl` 或 Parquet 文件 `metadata.parquet`。

```text
folder/train/metadata.csv
folder/train/0001.glb
folder/train/0002.ply
folder/train/0003.stl
```

您还可以压缩网格文件，在这种情况下，每个 zip 都应包含网格文件和元数据。

```text
folder/train.zip
folder/test.zip
folder/validation.zip
```您的 `metadata.csv` 文件必须有一个 `file_name` 或 `*_file_name` 字段，用于将网格文件与其元数据链接起来：

```csv
file_name,caption
0001.glb,A brass diya with a small bowl and raised wick holder
0002.ply,A copper kalash with a rounded body and narrow neck
0003.stl,A carved jharokha window with an arched frame
```

或使用`metadata.jsonl`：

```jsonl
{"file_name": "0001.glb", "caption": "A brass diya with a small bowl and raised wick holder"}
{"file_name": "0002.ply", "caption": "A copper kalash with a rounded body and narrow neck"}
{"file_name": "0003.stl", "caption": "A carved jharokha window with an arched frame"}
```

这里的`file_name`必须是元数据文件旁边的网格文件的名称。更一般地说，它必须是从包含元数据的目录到网格文件的相对路径。

可以在数据集中的每一行中指向多个网格，例如，如果您的输入和输出都是网格文件：

```jsonl
{"input_file_name": "0001.glb", "output_file_name": "0001_output.glb"}
{"input_file_name": "0002.ply", "output_file_name": "0002_output.ply"}
{"input_file_name": "0003.stl", "output_file_name": "0003_output.stl"}
```

您还可以定义网格列表。在这种情况下，您需要将字段命名为 `file_names` 或 `*_file_names`。这是一个例子：

```jsonl
{"parts_file_names": ["0001_bowl.glb", "0001_wick_holder.glb"], "label": "diya"}
{"parts_file_names": ["0002_body.ply", "0002_neck.ply"], "label": "kalash"}
{"parts_file_names": ["0003_frame.stl", "0003_arch.stl"], "label": "jharokha"}
```

### 网格字幕

网格字幕数据集具有描述 3D 网格的文本。一个示例 `metadata.csv` 可能如下所示：

```csv
file_name,text
0001.glb,A brass diya with a small bowl and raised wick holder
0002.ply,A copper kalash with a rounded body and narrow neck
0003.stl,A carved jharokha window with an arched frame
```

使用 `MeshFolder` 加载数据集，它将为网格标题创建一个 `text` 列：

```py
>>> dataset = load_dataset("meshfolder", data_dir="/path/to/folder", split="train")
>>> dataset[0]["text"]
"A brass diya with a small bowl and raised wick holder"
```

### 将数据集上传到 Hub

创建数据集后，您可以使用 [push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.push_to_hub) 方法将其共享到 Hub。确保您已安装 [huggingface_hub](https://huggingface.co/docs/huggingface_hub/index) 库并且已登录您的 Hugging Face 帐户（有关更多详细信息，请参阅 [Upload with Python tutorial](upload_dataset#upload-with-python)）。

使用 [push_to_hub()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict.push_to_hub) 上传数据集：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("meshfolder", data_dir="/path/to/folder", split="train")
>>> dataset.push_to_hub("username/my-mesh-captioning-dataset")
```

### 处理文本数据
https://huggingface.co/docs/datasets/v5.2.0/nlp_process.md