<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 处理图像数据

本指南展示了处理图像数据集的具体方法。了解如何：

- 将[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)与图像数据集一起使用。
- 使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 将数据增强应用于数据集。

有关如何处理任何类型的数据集的指南，请查看一般流程指南。

## 地图

[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数可以对整个数据集应用变换。

例如，创建一个基本的 [⟦T5⟧](https://pytorch.org/vision/stable/generated/torchvision.transforms.Resize.html) 函数：

```py
>>> def transforms(examples):
...     examples["pixel_values"] = [image.convert("RGB").resize((100,100)) for image in examples["image"]]
...     return examples
```

现在使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数调整整个数据集的大小，并设置 `batched=True` 通过接受批量示例来加速该过程。转换返回 `pixel_values` 作为可缓存的 `PIL.Image` 对象：

```py
>>> dataset = dataset.map(transforms, remove_columns=["image"], batched=True)
>>> dataset[0]
{'label': 6,
 'pixel_values': <PIL.PngImagePlugin.PngImageFile image mode=RGB size=100x100 at 0x7F058237BB10>}
```

缓存文件可以节省时间，因为您不必执行相同的转换两次。 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数最适合每次训练只运行一次的操作（例如调整图像大小），而不是将其用于每个时期执行的操作（例如数据增强）。

[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 会占用一些内存，但您可以通过以下参数减少其内存需求：

- [⟦T9⟧](./package_reference/main_classes#datasets.DatasetDict.map.batch_size) 确定一次调用变换函数时处理的示例数量。
- [⟦T10⟧](./package_reference/main_classes#datasets.DatasetDict.map.writer_batch_size) 确定在存储之前保存在内存中的已处理示例的数量。这两个参数值都默认为 1000，如果您要存储图像，这可能会很昂贵。使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 时，降低这些值可使用更少的内存。

## 应用变换

🤗 数据集将任何库或包中的数据增强应用到您的数据集。可以使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 对批量数据即时应用转换，这会消耗更少的磁盘空间。

> [!提示]
> 以下示例使用 [torchvision](https://pytorch.org/vision/stable/index.html)，但请随意使用其他数据增强库，例如 [Albumentations](https://albumentations.ai/docs/)、[Kornia](https://kornia.readthedocs.io/en/latest/) 和 [imgaug](https://imgaug.readthedocs.io/en/latest/)。

例如，如果您想随机更改图像的颜色属性：

```py
>>> from torchvision.transforms import Compose, ColorJitter, ToTensor

>>> jitter = Compose(
...     [
...          ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.7),
...          ToTensor(),
...     ]
... )
```

创建一个函数来应用 `ColorJitter` 变换：

```py
>>> def transforms(examples):
...     examples["pixel_values"] = [jitter(image.convert("RGB")) for image in examples["image"]]
...     return examples
```

使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 函数应用变换：

```py
>>> dataset.set_transform(transforms)
```

### 预处理
https://huggingface.co/docs/datasets/v5.2.0/use_dataset.md