<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 深度估计

深度估计数据集用于训练模型来近似估计图像中每个像素的相对距离。
来自相机的图像，也称为深度。这些数据集支持的应用主要集中在视觉机器等领域
机器人技术中的感知和感知。示例应用包括为自动驾驶汽车绘制街道地图。本指南将向您展示如何应用转换
到深度估计数据集。

在开始之前，请确保您安装了最新版本的 `albumentations`：

```bash
pip install -U albumentations 
```

[Albumentations](https://albumentations.ai/)是一个用于执行数据增强的Python库
用于计算机视觉。它支持各种计算机视觉任务，例如图像分类、对象
检测、分割和关键点估计。

本指南使用 [NYU Depth V2](https://huggingface.co/datasets/sayakpaul/nyu_depth_v2) 数据集 
由来自各种室内场景的视频序列组成，由 RGB 和深度相机记录。该数据集由来自 3 个城市的场景组成，并提供图像和
他们的深度图作为标签。

加载数据集的 `train` 分割并看一个示例：

```py
>>> from datasets import load_dataset

>>> train_dataset = load_dataset("sayakpaul/nyu_depth_v2", split="train")
>>> index = 17
>>> example = train_dataset[index]
>>> example
{'image': <PIL.PngImagePlugin.PngImageFile image mode=RGB size=640x480>,
 'depth_map': <PIL.TiffImagePlugin.TiffImageFile image mode=F size=640x480>}
```

数据集有两个字段：* `image`：具有`uint8`数据类型的PIL PNG图像对象。
* `depth_map`：一个具有`float32`数据类型的PIL Tiff图像对象，它是图像的深度图。

这里的深度图使用 TIFF 格式，因为它支持多种数据类型，包括 `float32` 数据。
但值得一提的是，JPEG/PNG 格式只能存储`uint8` 或`uint16` 数据。
因此，如果您将深度图保存为 JPEG/PNG，请使用 `Image(mode="F")` 类型将它们作为单通道 `float32` 加载，就像普通深度图一样：

```python
>>> from datasets import Image

>>> train_dataset = train_dataset.cast_column("depth_map", Image(mode="F"))
```

接下来，使用以下命令检查图像：

```py
>>> example["image"]
```

    

在查看深度图之前，我们需要首先使用`.convert('RGB')`将其数据类型转换为`uint8`，因为PIL无法显示`float32`图像。现在看一下它对应的深度图：

```py
>>> example["depth_map"].convert("RGB")
```

    

都是黑的！您需要向深度图添加一些颜色才能正确显示它。为此，我们可以使用 `plt.imshow()` 在显示过程中自动应用颜色，或者使用 `plt.cm` 创建彩色深度图，然后显示它。在此示例中，我们使用了后一种，因为我们可以稍后保存/写入彩色深度图。 （下面的实用程序取自[FastDepth repository](https://github.com/dwofk/fast-depth/blob/master/utils.py)）。

```py 
>>> import numpy as np
>>> import matplotlib.pyplot as plt

>>> cmap = plt.cm.viridis

>>> def colored_depthmap(depth, d_min=None, d_max=None):
...     if d_min is None:
...         d_min = np.min(depth)
...     if d_max is None:
...         d_max = np.max(depth)
...     depth_relative = (depth - d_min) / (d_max - d_min)
...     return 255 * cmap(depth_relative)[:,:,:3]

>>> def show_depthmap(depth_map):
...    if not isinstance(depth_map, np.ndarray):
...        depth_map = np.array(depth_map)
...    if depth_map.ndim == 3:
...        depth_map = depth_map.squeeze()

...    d_min = np.min(depth_map)
...    d_max = np.max(depth_map)
...    depth_map = colored_depthmap(depth_map, d_min, d_max)

...    plt.imshow(depth_map.astype("uint8"))
...    plt.axis("off")
...    plt.show()

>>> show_depthmap(example["depth_map"])
```

    

您还可以可视化几个不同的图像及其相应的深度图。

```py
>>> def merge_into_row(input_image, depth_target):
...     if not isinstance(input_image, np.ndarray):
...         input_image = np.array(input_image)
...
...     d_min = np.min(depth_target)
...     d_max = np.max(depth_target)
...     depth_target_col = colored_depthmap(depth_target, d_min, d_max)
...     img_merge = np.hstack([input_image, depth_target_col])
...
...     return img_merge

>>> random_indices = np.random.choice(len(train_dataset), 9).tolist()
>>> plt.figure(figsize=(15, 6))
>>> for i, idx in enumerate(random_indices):
...     example = train_dataset[idx]
...     ax = plt.subplot(3, 3, i + 1)
...     image_viz = merge_into_row(
...         example["image"], example["depth_map"]
...     )
...     plt.imshow(image_viz.astype("uint8"))
...     plt.axis("off")
```现在使用`albumentations`应用一些增强。增强变换包括：

* 随机水平翻转
* 随机裁剪 
* 随机亮度和对比度 
* 随机伽玛校正 
* 随机色调饱和度

```py 
>>> import albumentations as A

>>> crop_size = (448, 576)
>>> transforms = [
...     A.HorizontalFlip(p=0.5),
...     A.RandomCrop(crop_size[0], crop_size[1]),
...     A.RandomBrightnessContrast(),
...     A.RandomGamma(),
...     A.HueSaturationValue()
... ]
```

此外，定义映射以更好地反映目标键名称。

```py 
>>> additional_targets = {"depth": "mask"}
>>> aug = A.Compose(transforms=transforms, additional_targets=additional_targets)
```

定义了 `additional_targets` 后，您可以将目标深度图传递给 `aug` 的 `depth` 参数，而不是 `mask`。你会注意到这个变化
在下面定义的`apply_transforms()`函数中。

创建一个函数以将变换应用于图像及其深度图：

```py 
>>> def apply_transforms(examples):
...     transformed_images, transformed_maps = [], []
...     for image, depth_map in zip(examples["image"], examples["depth_map"]):
...         image, depth_map = np.array(image), np.array(depth_map)
...         transformed = aug(image=image, depth=depth_map)
...         transformed_images.append(transformed["image"])
...         transformed_maps.append(transformed["depth"])
...
...     examples["pixel_values"] = transformed_images
...     examples["labels"] = transformed_maps
...     return examples
```

使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 函数将转换即时应用于数据集批次，以消耗更少的磁盘空间：

```py
>>> train_dataset.set_transform(apply_transforms)
```

您可以通过索引示例图像的 `pixel_values` 和 `labels` 来验证转换是否有效：

```py
>>> example = train_dataset[index]

>>> plt.imshow(example["pixel_values"])
>>> plt.axis("off")
>>> plt.show()
```

    

在图像相应的深度图上可视化相同的变换：

```py 
>>> show_depthmap(example["labels"])
```

    

您还可以重复使用之前的`random_indices`来可视化多个训练样本： 

```py 
>>> plt.figure(figsize=(15, 6))

>>> for i, idx in enumerate(random_indices):
...     ax = plt.subplot(3, 3, i + 1)
...     example = train_dataset[idx]
...     image_viz = merge_into_row(
...         example["pixel_values"], example["labels"]
...     )
...     plt.imshow(image_viz.astype("uint8"))
...     plt.axis("off")
```

### 与 Spark 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_spark.md