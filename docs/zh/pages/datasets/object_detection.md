<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 物体检测

对象检测模型识别图像中的某些内容，对象检测数据集用于自动驾驶和检测野火等自然灾害等应用。本指南将向您展示如何将转换应用于从 [Albumentations](https://albumentations.ai/docs/) 到 [tutorial](https://albumentations.ai/docs/examples/example_bboxes/) 的对象检测数据集。

要运行这些示例，请确保您安装了最新版本的 [albumentations](https://albumentations.ai/docs/) 和 [cv2](https://docs.opencv.org/4.10.0/)：

```bash
pip install -U albumentations opencv-python
```

在此示例中，您将使用 [⟦T8⟧](https://huggingface.co/datasets/rishitdagli/cppe-5) 数据集来识别 COVID-19 大流行背景下的医疗个人防护装备 (PPE)。

加载数据集并看一个示例：

```py
>>> from datasets import load_dataset

>>> ds = load_dataset("rishitdagli/cppe-5")
>>> example = ds['train'][0]
>>> example
{'height': 663,
 'image': <PIL.JpegImagePlugin.JpegImageFile image mode=RGB size=943x663 at 0x7FC3DC756250>,
 'image_id': 15,
 'objects': {'area': [3796, 1596, 152768, 81002],
  'bbox': [[302.0, 109.0, 73.0, 52.0],
   [810.0, 100.0, 57.0, 28.0],
   [160.0, 31.0, 248.0, 616.0],
   [741.0, 68.0, 202.0, 401.0]],
  'category': [4, 4, 0, 0],
  'id': [114, 115, 116, 117]},
 'width': 943}
```

数据集具有以下字段：

- `image`：包含图像的 PIL.Image.Image 对象。
- `image_id`：图像 ID。
- `height`：图像高度。
- `width`：图像宽度。
- `objects`：包含图像中对象的边界框元数据的字典：
  - `id`：注释ID。
  - `area`：边界框的面积。
  - `bbox`：对象的边界框（[coco](https://albumentations.ai/docs/3-basic-usage/bounding-boxes-augmentations/#understanding-bounding-box-formats) 格式）。
  - `category`：对象的类别，可能的值包括`Coverall (0)`、`Face_Shield (1)`、`Gloves (2)`、`Goggles (3)` 和`Mask (4)`。您可以使用一些内部火炬实用程序在图像上可视化 `bboxes`。为此，您需要引用与类别 ID 关联的 [ClassLabel](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.ClassLabel) 功能，以便您可以查找字符串标签：

```py
>>> import torch
>>> from torchvision.ops import box_convert
>>> from torchvision.utils import draw_bounding_boxes
>>> from torchvision.transforms.functional import pil_to_tensor, to_pil_image

>>> categories = ds['train'].features['objects'].feature['category']

>>> boxes_xywh = torch.tensor(example['objects']['bbox'])
>>> boxes_xyxy = box_convert(boxes_xywh, 'xywh', 'xyxy')
>>> labels = [categories.int2str(x) for x in example['objects']['category']]
>>> to_pil_image(
...     draw_bounding_boxes(
...         pil_to_tensor(example['image']),
...         boxes_xyxy,
...         colors="red",
...         labels=labels,
...     )
... )
```

    

使用`albumentations`，您可以应用会影响图像的变换，同时也相应地更新`bboxes`。在本例中，图像大小调整为 (480, 480)，水平翻转并加亮。 

```py
>>> import albumentations
>>> import numpy as np

>>> transform = albumentations.Compose([
...     albumentations.Resize(480, 480),
...     albumentations.HorizontalFlip(p=1.0),
...     albumentations.RandomBrightnessContrast(p=1.0),
... ], bbox_params=albumentations.BboxParams(format='coco',  label_fields=['category']))

>>> image = np.array(example['image'])
>>> out = transform(
...     image=image,
...     bboxes=example['objects']['bbox'],
...     category=example['objects']['category'],
... )
```

现在，当您可视化结果时，图像应该翻转，但 `bboxes` 应该仍然位于正确的位置。

```py
>>> image = torch.tensor(out['image']).permute(2, 0, 1)
>>> boxes_xywh = torch.stack([torch.tensor(x) for x in out['bboxes']])
>>> boxes_xyxy = box_convert(boxes_xywh, 'xywh', 'xyxy')
>>> labels = [categories.int2str(x) for x in out['category']]
>>> to_pil_image(
...     draw_bounding_boxes(
...         image,
...         boxes_xyxy,
...         colors='red',
...         labels=labels
...     )
... )
```

    

创建一个函数以将转换应用于一批示例：

```py
>>> def transforms(examples):
...     images, bboxes, categories = [], [], []
...     for image, objects in zip(examples['image'], examples['objects']):
...         image = np.array(image.convert("RGB"))
...         out = transform(
...             image=image,
...             bboxes=objects['bbox'],
...             category=objects['category']
...         )
...         images.append(torch.tensor(out['image']).permute(2, 0, 1))
...         bboxes.append(torch.tensor(out['bboxes']))
...         categories.append(out['category'])
...     return {'image': images, 'bbox': bboxes, 'category': categories}
```

使用 [set_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_transform) 函数即时应用转换，这会消耗更少的磁盘空间。如果您两次访问同一示例，数据增强的随机性可能会返回不同的图像。在训练多个时期的模型时，它特别有用。

```py
>>> ds['train'].set_transform(transforms)
```

您可以通过可视化第 10 个示例来验证转换是否有效：

```py
>>> example = ds['train'][10]
>>> to_pil_image(
...     draw_bounding_boxes(
...         example['image'],
...         box_convert(example['bbox'], 'xywh', 'xyxy'),
...         colors='red',
...         labels=[categories.int2str(x) for x in example['category']]
...     )
... )
```

    

> [!提示]
> 现在您已经了解了如何处理数据集以进行对象检测，接下来学习
> [how to train an object detection model](https://colab.research.google.com/github/NielsRogge/Transformers-Tutorials/blob/master/YOLOS/Fine_tuning_YOLOS_for_object_detection_on_custom_dataset_(balloon).ipynb)
> 并用它进行推理。

### 创建音频数据集
https://huggingface.co/docs/datasets/v5.2.0/audio_dataset.md