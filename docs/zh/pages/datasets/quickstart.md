<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 快速入门

本快速入门适用于准备深入研究代码并查看如何将 🤗 数据集集成到模型训练工作流程中的示例的开发人员。如果您是初学者，我们建议您从我们的[tutorials](./tutorial)开始，在这里您将获得更全面的介绍。

每个数据集都是唯一的，并且根据任务的不同，某些数据集可能需要额外的步骤来准备训练。但您始终可以使用 🤗 数据集工具来加载和处理数据集。最快、最简单的入门方法是从 [Hugging Face Hub](https://huggingface.co/datasets) 加载现有数据集。有数千个数据集可供选择，涵盖许多任务。选择您想要使用的数据集类型，然后开始吧！<a
      class="!no-underline border dark:border-gray-700 p-5 rounded-lg shadow hover:shadow-lg"
      href="#audio"
    >
      
        音频
      
      
        对音频数据集重新采样并准备好让模型对内容进行分类
        发言者致电询问的银行问题类型。
      
    
    <a
      class="!no-underline border dark:border-gray-700 p-5 rounded-lg shadow hover:shadow-lg"
      href="#vision"
    >
      
        愿景
      
      
        将数据增强应用于图像数据集并为模型做好准备
        诊断豆类植物的疾病。
      
    
    <a
      class="!no-underline border dark:border-gray-700 p-5 rounded-lg shadow hover:shadow-lg"
      href="#nlp"
    >
      
        自然语言处理
      
      
        对数据集进行标记并为模型做好准备，以确定是否
        一对句子具有相同的含义。
      
    
  

> [!提示]
> 查看 Hugging Face 课程的 [Chapter 5](https://huggingface.co/course/chapter5/1?fw=pt)，了解有关其他重要主题的更多信息，例如加载远程或本地数据集、清理数据集的工具以及创建您自己的数据集。

首先安装🤗数据集：

```bash
pip install datasets
```

🤗 数据集还支持音频和图像数据格式：

- 要使用音频数据集，请安装 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能：

  ```bash
  pip install datasets[audio]
  ```

- 要使用图像数据集，请安装 [Image](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Image) 功能：

  ```bash
  pip install datasets[vision]
  ```

除了🤗数据集之外，请确保安装了您首选的机器学习框架：

  ```bash pip install torch ```
  ```bash pip install tensorflow ```

## 音频音频数据集的加载方式与文本数据集一样。然而，音频数据集的预处理有点不同。您需要一个[feature extractor](https://huggingface.co/docs/transformers/main_classes/feature_extractor#feature-extractor)，而不是分词器。音频输入可能还需要重新采样其采样率，以匹配您正在使用的预训练模型的采样率。在本快速入门中，您将为模型训练准备 [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14) 数据集，并对客户遇到的银行问题进行分类。

**1**。通过向 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数提供数据集名称、数据集配置（并非所有数据集都有配置）和数据集拆分来加载 MInDS-14 数据集：

```py
>>> from datasets import load_dataset, Audio

>>> dataset = load_dataset("PolyAI/minds14", "en-US", split="train")
```

**2**。接下来，从 [🤗 Transformers](https://huggingface.co/transformers/) 库加载预训练的 [Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base) 模型及其相应的特征提取器。加载模型后看到有关某些权重未初始化的警告是完全正常的。这是预期的，因为您正在加载此模型检查点以用于另一任务的训练。

```py
>>> from transformers import AutoModelForAudioClassification, AutoFeatureExtractor

>>> model = AutoModelForAudioClassification.from_pretrained("facebook/wav2vec2-base")
>>> feature_extractor = AutoFeatureExtractor.from_pretrained("facebook/wav2vec2-base")
```

**3**。 [MInDS-14](https://huggingface.co/datasets/PolyAI/minds14)数据集卡指示采样率为8kHz，但Wav2Vec2模型是在16kHZ采样率上预训练的。您需要使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数和 [Audio](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Audio) 功能对 `audio` 列进行上采样，以匹配模型的采样率。

```py
>>> dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
>>> dataset[0]["audio"]
<datasets.features._torchcodec.AudioDecoder object at 0x11642b6a0>
```**4**。创建一个函数来使用特征提取器预处理音频`array`，并将序列截断并填充为整齐的矩形张量。要记住的最重要的事情是在特征提取器中调用音频`array`，因为`array`（实际的语音信号）是模型输入。

拥有预处理函数后，可以使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数将该函数应用于数据集中的批量示例来加快处理速度。

```py
>>> def preprocess_function(examples):
...     audio_arrays = [x.get_all_samples().data for x in examples["audio"]]
...     inputs = feature_extractor(
...         audio_arrays,
...         sampling_rate=16000,
...         padding=True,
...         max_length=100000,
...         truncation=True,
...     )
...     return inputs

>>> dataset = dataset.map(preprocess_function, batched=True)
```

**5**。使用 [rename_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.rename_column) 函数将 `intent_class` 列重命名为 `labels`，这是 [Wav2Vec2ForSequenceClassification](https://huggingface.co/docs/transformers/main/en/model_doc/wav2vec2#transformers.Wav2Vec2ForSequenceClassification) 中的预期输入名称：

```py
>>> dataset = dataset.rename_column("intent_class", "labels")
```

**6**。根据您使用的机器学习框架设置数据集格式。

使用 [set_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.set_format) 函数将数据集格式设置为 `torch` 并指定要设置格式的列。此函数即时应用格式。转换为 PyTorch 张量后，将数据集包装在 [⟦T33⟧](https://alband.github.io/doc_view/data.html?highlight=torch%20utils%20data%20dataloader#torch.utils.data.DataLoader) 中：

```py
>>> from torch.utils.data import DataLoader

>>> dataset.set_format(type="torch", columns=["input_values", "labels"])
>>> dataloader = DataLoader(dataset, batch_size=4)
```

使用 🤗 Transformers 中的 `prepare_tf_dataset` 方法准备兼容的数据集
TensorFlow，并准备好训练/微调模型，因为它将 HuggingFace [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 包装为 `tf.data.Dataset`
具有排序和批处理功能，因此可以将其直接传递给 Keras 方法，例如 `fit()` ，而无需进一步修改。

```py
>>> import tensorflow as tf

>>> tf_dataset = model.prepare_tf_dataset(
...     dataset,
...     batch_size=4,
...     shuffle=True,
... )
```**7**。开始使用您的机器学习框架进行训练！查看 🤗 Transformers [audio classification guide](https://huggingface.co/docs/transformers/tasks/audio_classification)，了解如何在音频数据集上训练模型的端到端示例。

## 愿景

图像数据集的加载就像文本数据集一样。但是，您需要一个 [feature extractor](https://huggingface.co/docs/transformers/main_classes/feature_extractor#feature-extractor) 来预处理数据集，而不是分词器。将数据增强应用于图像在计算机视觉中很常见，以使模型更稳健地防止过度拟合。您可以自由使用任何您想要的数据增强库，然后您可以通过🤗 数据集应用增强。在本快速入门中，您将加载 [Beans](https://huggingface.co/datasets/beans) 数据集并准备好让模型训练并从叶子图像中识别疾病。

**1**。通过向 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数提供数据集名称和数据集拆分来加载 Beans 数据集：

```py
>>> from datasets import load_dataset, Image

>>> dataset = load_dataset("AI-Lab-Makerere/beans", split="train")
```

大多数图像模型都适用于 RBG 图像。如果您的数据集包含不同模式的图像，您可以使用 [cast_column()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.cast_column) 函数将模式设置为 RGB：

```py
>>> dataset = dataset.cast_column("image", Image(mode="RGB"))
```

Beans 数据集仅包含 RGB 图像，因此这里不需要此步骤。**2**。现在，您可以使用您喜欢的任何库（[Albumentations](https://albumentations.ai/)、[imgaug](https://imgaug.readthedocs.io/en/latest/)、[Kornia](https://kornia.readthedocs.io/en/latest/)）添加一些数据增强。在这里，您将使用 [torchvision](https://pytorch.org/vision/stable/transforms.html) 随机更改图像的颜色属性：

```py
>>> from torchvision.transforms import Compose, ColorJitter, ToTensor

>>> jitter = Compose(
...     [ColorJitter(brightness=0.5, hue=0.5), ToTensor()]
... )
```

**3**。创建一个函数以将转换应用到数据集并生成模型输入：`pixel_values`。

```python
>>> def transforms(examples):
...     examples["pixel_values"] = [jitter(image.convert("RGB")) for image in examples["image"]]
...     return examples
```

**4**。使用 [with_transform()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_transform) 函数即时应用数据增强：

```py
>>> dataset = dataset.with_transform(transforms)
```

**5**。根据您使用的机器学习框架设置数据集格式。

将数据集包装在[⟦T38⟧](https://alband.github.io/doc_view/data.html?highlight=torch%20utils%20data%20dataloader#torch.utils.data.DataLoader)中。您还需要创建一个整理函数来将样本整理成批次：

```py
>>> from torch.utils.data import DataLoader

>>> def collate_fn(examples):
...     images = []
...     labels = []
...     for example in examples:
...         images.append((example["pixel_values"]))
...         labels.append(example["labels"])
...
...     pixel_values = torch.stack(images)
...     labels = torch.tensor(labels)
...     return {"pixel_values": pixel_values, "labels": labels}
>>> dataloader = DataLoader(dataset, collate_fn=collate_fn, batch_size=4)
```

使用 🤗 Transformers 中的 `prepare_tf_dataset` 方法准备兼容的数据集
TensorFlow，准备训练/微调模型，因为它将 HuggingFace [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 包装为 `tf.data.Dataset`
具有排序和批处理功能，因此可以将其直接传递给 Keras 方法，例如 `fit()` ，而无需进一步修改。

在开始之前，请确保您安装了最新版本的 `albumentations` 和 `cv2`：

```bash
pip install -U albumentations opencv-python
```

```py
>>> import albumentations
>>> import numpy as np

>>> transform = albumentations.Compose([
...     albumentations.RandomCrop(width=256, height=256),
...     albumentations.HorizontalFlip(p=0.5),
...     albumentations.RandomBrightnessContrast(p=0.2),
... ])

>>> def transforms(examples):
...     examples["pixel_values"] = [
...         transform(image=np.array(image))["image"] for image in examples["image"]
...     ]
...     return examples

>>> dataset.set_transform(transforms)
>>> tf_dataset = model.prepare_tf_dataset(
...     dataset,
...     batch_size=4,
...     shuffle=True,
... )
```

**6**。开始使用您的机器学习框架进行训练！查看 🤗 Transformers [image classification guide](https://huggingface.co/docs/transformers/tasks/image_classification)，了解如何在图像数据集上训练模型的端到端示例。

## 自然语言处理文本需要通过 [tokenizer](https://huggingface.co/docs/transformers/main_classes/tokenizer) 将其标记为单独的标记。在快速入门中，您将加载 [Microsoft Research Paraphrase Corpus (MRPC)](https://huggingface.co/datasets/nyu-mll/glue/viewer/mrpc) 训练数据集来训练模型，以确定一对句子是否表示相同的意思。

**1**。通过向 [load_dataset()](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数提供数据集名称、数据集配置（并非所有数据集都有配置）和数据集分割来加载 MRPC 数据集：

```py
>>> from datasets import load_dataset

>>> dataset = load_dataset("nyu-mll/glue", "mrpc", split="train")
```

**2**。接下来，从 [🤗 Transformers](https://huggingface.co/transformers/) 库加载预训练的 [BERT](https://huggingface.co/bert-base-uncased) 模型及其相应的分词器。加载模型后看到有关某些权重未初始化的警告是完全正常的。这是预期的，因为您正在加载此模型检查点以用于另一任务的训练。

```py
>>> from transformers import AutoModelForSequenceClassification, AutoTokenizer

>>> model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
===PT-TF-SPLIT===
>>> from transformers import TFAutoModelForSequenceClassification, AutoTokenizer

>>> model = TFAutoModelForSequenceClassification.from_pretrained("bert-base-uncased")
>>> tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
```

**3**。创建一个函数来标记数据集，您还应该截断文本并将其填充为整齐的矩形张量。分词器在数据集中生成三个新列：`input_ids`、`token_type_ids` 和`attention_mask`。这些是模型输入。

使用 [map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map) 函数通过将标记化函数应用于数据集中的批量示例来加快处理速度：

```py
>>> def encode(examples):
...     return tokenizer(examples["sentence1"], examples["sentence2"], truncation=True, padding="max_length")

>>> dataset = dataset.map(encode, batched=True)
>>> dataset[0]
{'sentence1': 'Amrozi accused his brother , whom he called " the witness " , of deliberately distorting his evidence .',
'sentence2': 'Referring to him as only " the witness " , Amrozi accused his brother of deliberately distorting his evidence .',
'label': 1,
'idx': 0,
'input_ids': [  101,  7277,  2180,  5303,  4806,  1117,  1711,   117,  2292, 1119,  1270,   107,  1103,  7737,   107,   117,  1104,  9938, 4267, 12223, 21811,  1117,  2554,   119,   102, 11336,  6732, 3384,  1106,  1140,  1112,  1178,   107,  1103,  7737,   107, 117,  7277,  2180,  5303,  4806,  1117,  1711,  1104,  9938, 4267, 12223, 21811,  1117,  2554,   119,   102, 0, 0, ...],
'token_type_ids': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, ...],
'attention_mask': [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, ...]}
```

**4**。将 `label` 列重命名为 `labels`，这是 [BertForSequenceClassification](https://huggingface.co/docs/transformers/main/en/model_doc/bert#transformers.BertForSequenceClassification) 中的预期输入名称：

```py
>>> dataset = dataset.map(lambda examples: {"labels": examples["label"]}, batched=True)
```**5**。根据您使用的机器学习框架设置数据集格式。

使用 [with_format()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.with_format) 函数将数据集格式设置为 `torch` 并指定要设置格式的列。此函数即时应用格式。转换为 PyTorch 张量后，将数据集包装在 [⟦T50⟧](https://alband.github.io/doc_view/data.html?highlight=torch%20utils%20data%20dataloader#torch.utils.data.DataLoader) 中：

```py
>>> import torch

>>> dataset = dataset.select_columns(["input_ids", "token_type_ids", "attention_mask", "labels"])
>>> dataset = dataset.with_format(type="torch")
>>> dataloader = torch.utils.data.DataLoader(dataset, batch_size=32)
```

使用 🤗 Transformers 中的 `prepare_tf_dataset` 方法准备兼容的数据集
TensorFlow，准备训练/微调模型，因为它将 HuggingFace [Dataset](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 包装为 `tf.data.Dataset`
具有排序和批处理功能，因此可以将其直接传递给 Keras 方法，例如 `fit()` ，而无需进一步修改。

```py
>>> import tensorflow as tf

>>> tf_dataset = model.prepare_tf_dataset(
...     dataset,
...     batch_size=4,
...     shuffle=True,
... )
```

**6**。开始使用您的机器学习框架进行训练！查看 🤗 Transformers [text classification guide](https://huggingface.co/docs/transformers/tasks/sequence_classification)，了解如何在文本数据集上训练模型的端到端示例。

## 接下来是什么？

🤗 数据集快速入门到此结束！您可以使用单个函数加载任何文本、音频或图像数据集，并为模型训练做好准备。对于下一步，请查看我们的 [How-to guides](./how_to) 并了解如何执行更具体的操作，例如加载不同的数据集格式、对齐标签和流式传输大型数据集。如果您有兴趣了解更多有关 🤗 数据集核心概念的信息，请喝杯咖啡并阅读我们的 [Conceptual Guides](./about_arrow)！

### 搜索索引
https://huggingface.co/docs/datasets/v5.2.0/faiss_es.md