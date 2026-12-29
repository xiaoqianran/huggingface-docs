<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 图像分类

图像分类数据集用于训练模型以对整个图像进行分类。这些数据集支持多种应用，例如识别濒危野生动物物种或在医学图像中筛查疾病。本指南将向您展示如何将转换应用于图像分类数据集。

在开始之前，请确保您安装了最新版本的 `albumentations` 和 `cv2`：

```bash
pip install -U albumentations opencv-python
```

本指南使用 [Beans](https://huggingface.co/datasets/beans) 数据集根据叶子图像识别豆类植物病害的类型。

加载数据集并看一个示例：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("AI-Lab-Makerere/beans")
>>> dataset["train"][10]
{'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=500x500 at 0x7F8D2F4D7A10>,
 'image_file_path': '/root/.cache/huggingface/datasets/downloads/extracted/b0a21163f78769a2cf11f58dfc767fb458fc7cea5c05dccc0144a2c0f0bc1292/train/angular_leaf_spot/angular_leaf_spot_train.204.jpg',
 'labels': 0}
```

数据集包含三个字段：

* `image`：PIL图像对象。
* `image_file_path`：图像文件的路径。
* `labels`：图像的标签或类别。

接下来，查看图像：

    

现在使用`albumentations`应用一些增强。您将随机裁剪图像、水平翻转并调整其亮度。

```py
>>> import cv2
>>> import albumentations
>>> import numpy as np

>>> transform = albumentations.Compose([
...     albumentations.RandomCrop(width=256, height=256),
...     albumentations.HorizontalFlip(p=0.5),
...     albumentations.RandomBrightnessContrast(p=0.2),
... ])
```

创建一个函数以将变换应用于图像：

```py
>>> def transforms(examples):
...     examples["pixel_values"] = [
...         transform(image=np.array(image))["image"] for image in examples["image"]
...     ]
... 
...     return examples
```

使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 函数将转换即时应用于数据集批次，以消耗更少的磁盘空间：

```py
>>> dataset.set_transform(transforms)
```您可以通过索引第一个示例的 `pixel_values` 来验证转换是否有效：

```py
>>> import numpy as np
>>> import matplotlib.pyplot as plt

>>> img = dataset["train"][0]["pixel_values"]
>>> plt.imshow(img)
```

    
    

> [!提示]
> 现在您已经了解了如何处理图像分类数据集，接下来学习
> [how to train an image classification model](https://colab.research.google.com/github/huggingface/notebooks/blob/main/examples/image_classification.ipynb)
> 并用它进行推理。

### 与 NumPy 一起使用
https://huggingface.co/docs/datasets/v5.2.0/use_with_numpy.md