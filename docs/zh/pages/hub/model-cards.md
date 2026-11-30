<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 模型卡

## 什么是模型卡？

模型卡是模型随附的文件，可提供方便的信息。在底层，模型卡是带有附加元数据的简单 Markdown 文件。模型卡对于可发现性、可重复性和共享至关重要！您可以在任何模型存储库中找到模型卡作为 `README.md` 文件。

型号卡应描述：
- 模型
- 其预期用途和潜在限制，包括偏见和道德考虑，详见[Mitchell, 2018](https://arxiv.org/abs/1810.03993)
- 训练参数和实验信息（您可以嵌入或链接到实验跟踪平台以供参考）
- 使用哪些数据集来训练您的模型
- 模型的评估结果

模型卡模板可用[here](https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/templates/modelcard_template.md)。

型号卡各部分的填写方法详见[the Annotated Model Card](https://huggingface.co/docs/hub/model-card-annotated)。

集线器上的模型卡有两个关键部分，并且信息重叠：
- [Metadata](#model-card-metadata)
- [Text descriptions](#model-card-text)

## 模型卡元数据

模型存储库会将其 `README.md` 渲染为模型卡。模型卡是一个 [Markdown](https://en.wikipedia.org/wiki/Markdown) 文件，顶部有一个 [YAML](https://en.wikipedia.org/wiki/YAML) 部分，其中包含有关模型的元数据。

添加到模型卡的元数据支持发现和更轻松地使用模型。例如：* 允许用户在 https://huggingface.co/models 上过滤模型。
* 显示模型的许可证。
* 将数据集添加到元数据将向您的模型页面添加一条消息“`Datasets used to train:`”，并链接相关数据集（如果 Hub 上提供）。

数据集和语言标识符在[Datasets](https://huggingface.co/datasets)和[Languages](https://huggingface.co/languages)页面上列出。

### 将元数据添加到模型卡

有几种不同的方法可以将元数据添加到模型卡，包括：
- 使用元数据用户界面
- 直接编辑`README.md`文件的YAML部分
- 通过 [⟦T21⟧](https://huggingface.co/docs/huggingface_hub) Python 库，请参阅 [docs](https://huggingface.co/docs/huggingface_hub/guides/model-cards#update-metadata) 了解更多详细信息。

许多带有 [Hub integration](./models-libraries) 的库会在您上传模型时自动将元数据添加到模型卡中。

#### 使用元数据 UI

您可以使用元数据 UI 将元数据添加到模型卡。要访问元数据 UI，请转到模型页面并单击模型卡右上角的 `Edit model card` 按钮。这将打开一个显示模型卡 `README.md` 文件的编辑器，以及用于编辑元数据的 UI。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/metadata-ui-editor.png)此 UI 将允许您将关键元数据添加到模型卡中，并且许多字段将根据您提供的信息自动完成。使用 UI 是将元数据添加到模型卡的最简单方法，但它不支持所有元数据字段。如果要添加 UI 不支持的元数据，可以直接编辑 `README.md` 文件的 YAML 部分。

#### 编辑 `README.md` 文件的 YAML 部分

您还可以直接编辑 `README.md` 文件的 YAML 部分。如果模型卡还没有 YAML 部分，您可以通过在文件顶部添加三个 `---` 来添加一个 YAML 部分，然后包含所有相关元数据，并使用另一组 `---` 关闭该部分，如下例所示：

```yaml
---
language:
  - "List of ISO 639-1 code for your language"
  - lang1
  - lang2
thumbnail: "url to a thumbnail used in social sharing"
tags:
- tag1
- tag2
license: "any valid license identifier"
datasets:
- dataset1
- dataset2
base_model: "base model Hub identifier"
---
```

您可以找到详细的型号卡元数据规范[here](https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1)。

### 指定一个库

您可以在模型卡元数据部分指定支持的库。了解有关我们支持的库[here](./models-libraries)的更多信息。库将按以下优先级顺序指定：

1. 在型号卡中指定`library_name`（如果您的型号不是`transformers`型号，建议使用）。此信息可以通过元数据 UI 添加或直接在模型卡 YAML 部分中添加：```yaml
library_name: flair
```

2. 拥有一个带有支持的库名称的标签

```yaml
tags:
- flair
```

如果未指定，Hub 将尝试自动检测库类型。但是，不鼓励这种方法，存储库创建者应尽可能使用显式的 `library_name`。

1. 通过查看`*.nemo`或`*.mlmodel`等文件的存在，Hub可以确定模型是否来自NeMo或CoreML。
2. 以前，如果没有检测到任何内容并且存在`config.json`文件，则认为该库是`transformers`。对于 2024 年 8 月之后创建的模型存储库，情况不再如此，因此您需要显式设置 `library_name: transformers`。

### 指定基本模型

如果您的模型是基本模型的微调、适配器或量化版本，您可以在模型卡元数据部分指定基本模型。此信息还可用于指示您的模型是否是多个现有模型的合并。因此，`base_model`字段可以是单个模型ID，也可以是一个或多个base_models的列表（由它们的Hub标识符指定）。

```yaml
base_model: HuggingFaceH4/zephyr-7b-beta
```此元数据将用于在模型页面上显示基本模型。用户还可以使用此信息按基本模型过滤模型或查找从特定基本模型派生的模型：

对于微调模型：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/base-model-ui.png)

对于适配器（LoRA、PEFT 等）：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/base_model_adapter.png)

对于另一个模型的量化版本：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/base_model_quantized.png)

对于两个或多个模型的合并：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/base_model_merge.png)

在合并情况下，您指定两个或多个基本模型的列表：

```yaml
base_model:
- Endevor/InfinityRP-v1-7B
- l3utterfly/mistral-7b-v0.1-layla-v4
```

Hub 将推断从当前模型到基本模型 (`"adapter", "merge", "quantized", "finetune"`) 的关系类型，但您也可以根据需要显式设置它：例如 `base_model_relation: quantized`。

### 指定新版本

如果中心中有新版本的模型可用，您可以在 `new_version` 字段中指定它。

例如，在`l3utterfly/mistral-7b-v0.1-layla-v3`上：

```yaml
new_version: l3utterfly/mistral-7b-v0.1-layla-v4
```

此元数据将用于在模型页面上显示模型最新版本的链接。如果`new_version`中链接的模型也有`new_version`字段，则将始终显示最新版本。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/new_version.png)

### 宣布即将发布的版本企业计划或以上计划的组织可以在其权重公开之前宣布即将推出的模型。将 `release_date` 字段添加到 **私有** 模型的模型卡元数据中，会将模型页面变成带有倒计时和 **发布时点赞和通知** 按钮的 [pre-release page](./models-release-announcements)。公开发布模型：

```yaml
release_date: 2026-07-27
```

该字段接受 YAML 日期或引用的 ISO 8601 时间戳（例如 `"2026-07-27T15:00:00Z"`）。有关更多详细信息，请参阅 [Pre-Release Model Pages](./models-release-announcements) 文档。

### 指定数据集

您可以在模型卡元数据部分指定用于训练模型的数据集。数据集将显示在模型页面上，用户将能够按数据集过滤模型。您应该使用 Hub 数据集标识符，它与数据集的存储库名称相同作为标识符：

```yaml
datasets:
- stanfordnlp/imdb
- HuggingFaceFW/fineweb
```

### 指定一个桶

您可以在模型卡元数据部分指定链接到您的模型的[storage buckets](./storage-buckets)。这些存储桶将在模型页面上显示为标签，并且链接的存储桶页面将反过来显示该模型。您应该使用 Hub 存储桶标识符，它与存储桶的存储库名称相同：

```yaml
buckets:
- my-org/my-bucket
- my-org/another-bucket
```

### 指定任务 (`pipeline_tag`)您可以在模型卡元数据中指定 `pipeline_tag`。 `pipeline_tag` 表示模型适用的任务类型。该标签将显示在模型页面上，用户可以按任务过滤 Hub 上的模型。此标签还用于确定模型使用哪个 [widget](./models-widgets#enabling-a-widget) 以及在后台使用哪些 API。

对于 `transformers` 模型，管道标记是从模型的 `config.json` 文件中自动推断的，但如果需要，您可以在模型卡元数据中覆盖它。在元数据 UI 中编辑此字段将确保管道标记有效。其他一些具有 Hub 集成的库也会自动将管道标签添加到模型卡元数据中。

### 指定许可证

您可以在模型卡元数据部分指定许可证。许可证将显示在模型页面上，用户将能够按许可证过滤模型。使用元数据 UI，您将看到最常见许可证的下拉列表。

如果需要，您还可以通过添加 `other` 作为许可证值并在元数据中指定名称和许可证链接来指定自定义许可证。

```yaml
# Example from https://huggingface.co/coqui/XTTS-v1
---
license: other
license_name: coqui-public-model-license
license_link: https://coqui.ai/cpml
---
```

如果许可证无法通过 URL 获得，您可以链接到模型存储库中存储的许可证。### 评估结果

您可以在模型卡元数据中以结构化方式指定**模型的评估结果**。结果由中心解析并显示在模型页面上的小部件中。以下是 [bigcode/starcoder](https://huggingface.co/bigcode/starcoder) 型号的示例：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/eval-results-v2.png)

最初的元数据规范基于代码为 [model-index specification](https://github.com/paperswithcode/model-index) 的论文。这使我们能够在适当的时候直接将结果索引到带有代码排行榜的论文中。您还可以链接计算评估结果的源。

> [!提示]
> 新功能：我们为评估结果提供了一种新的、更简单的元数据格式。请在[the dedicated doc page](./eval-results)查看。

以下是模型索引的部分示例，用于描述 [01-ai/Yi-34B](https://huggingface.co/01-ai/Yi-34B) 在 ARC 基准测试中的得分。结果来自[Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)，其定义为`source`：

```yaml
---
model-index:
  - name: Yi-34B
    results:
      - task:
          type: text-generation
        dataset:
          name: ai2_arc
          type: ai2_arc
        metrics:
          - name: AI2 Reasoning Challenge (25-Shot)
            type: AI2 Reasoning Challenge (25-Shot)
            value: 64.59
        source:
          name: Open LLM Leaderboard
          url: https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard
---
```

有关如何格式化此数据的更多详细信息，请查看[Model Card specifications](https://github.com/huggingface/hub-docs/blob/main/modelcard.md?plain=1)。

### 二氧化碳排放量

模型卡也是显示有关模型的二氧化碳影响信息的好地方。请访问我们的[guide on tracking and reporting CO2 emissions](./model-cards-co2)了解更多信息。

### 链接论文如果模型卡包含指向 Paper 页面的链接（在 HF 或 Arxiv 摘要/PDF 上），Hugging Face Hub 将提取 arXiv ID 并将其包含在格式为 `arxiv:<PAPER ID>` 的模型标签中。单击该标签将使您：

* 访问论文页面。
* 过滤 Hub 上引用同一论文的其他模型。

![arxiv:2609.19969 tag on a model page, expanded to show the paper title, View paper page and List models citing this paper](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-arxiv-tag.png)

该中心还在模型页面的右侧边栏中列出了最多五篇链接的论文：

![Papers for victor/Flash-8B-GGUF section in the right sidebar of a model page, listing two linked papers with their arXiv ID, publication date and upvotes](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-linked-papers.png)

阅读有关链接论文的更多信息[here](./paper-pages#linking-a-paper-to-a-model-dataset-or-space)。

## 模型卡文本

有关如何填写模型卡的人类可读部分（以便可以打印、剪切+粘贴等）的详细信息，请参阅[Annotated Model Card](./model-card-annotated)。

## 常见问题解答

### 模型标签是如何确定的？

每个模型页面在页面标题中模型名称下方列出了所有模型的标签。这些主要是根据模型卡元数据计算的，尽管有些是自动添加的，如[Enabling a Widget](./models-widgets#enabling-a-widget)中所述。

### 我可以向我的模型添加自定义标签吗？

是的，您可以将自定义标签添加到模型中，方法是将它们添加到模型卡元数据中的 `tags` 字段。元数据 UI 会建议一些流行的标签，但您可以添加任何您想要的标签。例如，您可以通过添加 `finance` 标签来表明您的模型专注于金融。### 如何表明我的模型并不适合所有受众

您可以将 `not-for-all-audiences` 标签添加到模型卡元数据中。当此标签存在时，模型页面上将显示一条消息，指示该模型并不适合所有受众。用户可以点击此消息来查看型号卡。

### 如何在深色和浅色模式下显示不同的图像？

您可以显示针对每个主题优化的图像的不同版本。这对于需要不同配色方案来保持明暗模式下的可见性和美观性的徽标、图表或屏幕截图特别有用。要使用此功能，您需要提供图像的两个版本。

**对于通过 Markdown 编辑器上传的图像**

当您直接从 Markdown 编辑器（使用拖放）上传图像时，请将 URI 片段 `#hf-light-mode-only` 或 `#hf-dark-mode-only` 附加到图像 URL 的末尾，以指定它应在哪个主题中显示：

```markdown
Image only displays when viewing in light mode
![Logo](https://cdn-uploads.huggingface.co/production/uploads/logo-light.png#hf-light-mode-only)

Image only displays when viewing in dark mode
![Logo](https://cdn-uploads.huggingface.co/production/uploads/logo-dark.png#hf-dark-mode-only)
```

**对于已经托管的图像**

如果您想引用已托管的图像而不重新上传它们，请使用 HTML `<img>` 标签和以下 Tailwind CSS 类来指定它应显示在哪个主题中：

```html
// Image only displays when viewing in dark mode
<img class="hidden dark:block" src="https://hf.co/logo-dark.png" alt="Logo" />

// Image only displays when viewing in light mode
<img class="dark:hidden" src="https://hf.co/logo-light.png" alt="Logo" />
```### 我可以在模型卡中写入 LaTeX 吗？

是的！ Hub 使用 [KaTeX](https://katex.org/) 数学排版库在解析 Markdown 之前在服务器端渲染数学公式。

您必须使用以下分隔符：
- `$$ ... $$` 显示模式
- `&#92;&#92;(...\\)` 用于内联模式（斜杠和括号之间没有空格）。

然后你就可以写：

$$
\乳胶
$$

$$
\mathrm{MSE} = \left(\frac{1}{n}\right)\sum_{i=1}^{n}(y_{i} - x_{i})^{2}
$$

$$ E=mc^2 $$

### 碳排放
https://huggingface.co/docs/hub/model-cards-co2.md

# 显示您模型的碳排放量

## 为什么计算我的模型的碳排放量是有益的？

训练 ML 模型通常是能源密集型的，并且会产生大量的碳足迹，如[Strubell et al.](https://arxiv.org/abs/1906.02243)所述。因此，“跟踪”和“报告”模型的排放量以更好地了解我们领域的环境影响非常重要。

## 关于我的模型的碳足迹，我应该包含哪些信息？如果可以的话，您应该包含以下信息：
- 模型的训练地点（就位置而言）
- 使用的硬件——例如GPU、TPU 或 CPU，以及多少个
- 训练类型：预训练或微调
- 模型的估计碳足迹，使用[Code Carbon](https://github.com/mlco2/codecarbon)包实时计算或使用[ML CO2 Calculator](https://mlco2.github.io/impact/)训练后计算。

## 碳足迹元数据

您可以将碳足迹数据添加到模型卡元数据（在 README.md 文件中）。元数据的结构应该是：

```yaml
---
co2_eq_emissions:
  emissions: number (in grams of CO2)
  source: "source of the information, either directly from AutoTrain, code carbon or from a scientific article documenting the model"
  training_type: "pre-training or fine-tuning"
  geographical_location: "as granular as possible, for instance Quebec, Canada or Brooklyn, NY, USA. To check your compute's electricity grid, you can check out https://app.electricitymap.org."
  hardware_used: "how much compute and what kind, e.g. 8 v100 GPUs"
---
```

## 我的模型的碳足迹是如何计算的？ 🌎

考虑到计算硬件、位置、使用情况和训练时间，您可以估算模型产生的二氧化碳量。

数学很简单！ ➕

首先，您获取用于培训的电网的“碳强度”——这是每千瓦时电力产生的二氧化碳量。碳强度取决于硬件的位置以及该位置使用的[energy mix](https://electricitymap.org/)——无论是太阳能🌞、风能🌬️和水力💧等可再生能源，还是煤炭⚫和天然气💨等不可再生能源。用于训练的可再生能源越多，碳强度就越低！然后，您可以使用 `pynvml` 库获取训练期间 GPU 的功耗。

最后，将功耗和碳强度乘以模型的训练时间，即可估算出二氧化碳排放量。

请记住，这不是一个确切的数字，因为其他因素也会发挥作用，例如用于数据中心加热和冷却的能源，这会增加碳排放。但这会让您很好地了解您的模型产生的二氧化碳排放规模！

要将 **碳排放** 元数据添加到您的模型中：

1. 如果您使用 **AutoTrain**，我们会为您跟踪 🔥
2. 否则，在训练代码中使用 Code Carbon 等跟踪器，然后指定
```yaml
co2_eq_emissions: 
  emissions: 1.2345
```
在模型卡元数据中，其中 `1.2345` 是以 **克** 为单位的排放值。 

要了解有关变形金刚的碳足迹的更多信息，请查看[video](https://www.youtube.com/watch?v=ftWlj4FBHTg)，拥抱脸部课程的一部分！

### 卡组件
https://huggingface.co/docs/hub/model-cards-components.md

# 模型卡组件**模型卡组件**是特殊元素，您可以将其直接注入到模型卡降价中，以在模型页面中显示强大的自定义组件。这些组件是我们编写的，请随时分享关于[this discussion](https://huggingface.co/spaces/huggingface/HuggingDiscussions/discussions/17)中新模型卡组件的想法。

## 图库组件

`<Gallery />` 组件可在模型卡中使用来展示生成的图像和视频。

### 如何使用它？

1. 更新您的模型卡[widget metadata](/docs/hub/models-widgets-examples#text-to-image)以添加您想要展示的媒体。 

```yaml
widget:
  - text: a girl wandering through the forest
    output:
      url: images/6CD03C101B7F6545EB60E9F48D60B8B3C2D31D42D20F8B7B9B149DD0C646C0C2.jpeg
  - text: a tiny witch child
    output:
      url: images/7B482E1FDB39DA5A102B9CD041F4A2902A8395B3835105C736C5AD9C1D905157.jpeg
  - text: an artist leaning over to draw something
    output:
      url: images/7CCEA11F1B74C8D8992C47C1C5DEA9BD6F75940B380E9E6EC7D01D85863AF718.jpeg
```

2. 将 `<Gallery />` 组件添加到您的卡中。 `<Gallery />` 组件将使用小部件元数据来显示带有每个关联提示的媒体。
```md

<Gallery />

## Model description

A very classic hand drawn cartoon style.

```

[⟦T77⟧](https://huggingface.co/alvdansen/littletinies#little-tinies)

查看结果[here](https://huggingface.co/alvdansen/littletinies#little-tinies)。

> 提示：通过 GUI 编辑器对卡组件的支持即将推出...

### 综合库
https://huggingface.co/docs/hub/models-libraries.md

# 图书馆

该中心支持开源生态系统中的数十个库。借助 `huggingface_hub` Python 库，可以轻松在 Hub 上共享模型。该中心支持许多库，我们正在努力扩展这种支持。我们很高兴欢迎来到该中心的一组开源库，这些库正在推动机器学习的发展。下表总结了支持的库及其集成级别。在 [the model-libraries.ts file](https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/src/model-libraries.ts) 中查找我们所有支持的库。

|图书馆 |描述 |推理提供商 |小部件 |从集线器下载 |推送到集线器 |
|----------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|---|---:|---|---|
| [Adapters](./adapters) |统一的 Transformers 附加组件，用于参数高效和模块化微调。                                                | ✅ | ✅ | ✅ | ✅ |
| [AllenNLP](./allennlp) |一个基于 PyTorch 构建的开源 NLP 研究库。                               | ✅ | ✅ | ✅ | ❌ |
| [Asteroid](./asteroid) |基于PyTorch的音频源分离工具包 | ✅ | ✅ | ✅ | ❌ |
| [BERTopic](./bertopic) | BERTopic 是一个文本和图像主题建模库 | ✅ | ✅ | ✅ | ✅ || [Diffusers](./diffusers) |用于扩散模型推理和训练的模块化工具箱 | ✅ | ✅ | ✅ | ✅ |
| [docTR](https://github.com/mindee/doctr) | PyTorch 和 TensorFlow 中 OCR 相关任务的模型和数据集 | ✅ | ✅ | ✅ | ❌ |
| [ESPnet](./espnet) |端到端语音处理工具包（例如 TTS）| ✅ | ✅ | ✅ | ❌ |
| [fastai](./fastai) |用于训练具有最先进输出的快速、准确模型的库。             | ✅ | ✅ | ✅ | ✅ |
| [Keras](./keras) |开源多后端深度学习框架，支持 JAX、TensorFlow 和 PyTorch。 | ❌ | ❌ | ✅ | ✅ |
| [KerasNLP](https://keras.io/guides/keras_nlp/upload/) |自然语言处理库构建在 Keras 之上，可与 TensorFlow、JAX 或 PyTorch 原生配合使用。 | ❌ | ❌ | ✅ | ✅ |
| [TF-Keras](./tf-keras)（旧版）|旧库使用一致且简单的 API 来构建利用 TensorFlow 及其生态系统的模型。 | ❌ | ❌ | ✅ | ✅ || [Flair](./flair) |最先进的 NLP 的非常简单的框架。                                      | ✅ | ✅ | ✅ | ✅ |
| [MBRL-Lib](https://github.com/facebookresearch/mbrl-lib) | MBRL 算法的 PyTorch 实现。                                          | ❌ | ❌ | ✅ | ✅ |
| [MidiTok](https://github.com/Natooz/MidiTok) |符号音乐/MIDI 文件的标记器。                                          | ❌ | ❌ | ✅ | ✅ |
| [ML-Agents](./ml-agents) |使使用 Unity 制作的游戏和模拟能够作为训练智能代理的环境。 | ❌ | ❌ | ✅ | ✅ |
| [MLX](./mlx) |苹果公司在苹果芯片上进行模型训练和服务框架。 | ❌ | ❌ | ✅ | ✅ |
| [NeMo](https://github.com/NVIDIA/NeMo) |为研究人员构建的对话式人工智能工具包 | ✅ | ✅ | ✅ | ❌ |
| [OpenCLIP](./open_clip) |用于 OpenAI 的 CLIP 开源实现的库 | ❌ | ❌ | ✅ | ✅ |  
| [PaddleNLP](./paddlenlp) |基于 PaddlePaddle 构建的易于使用且功能强大的 NLP 库 | ✅ | ✅ | ✅ | ✅ || [PEFT](./peft) |尖端参数高效微调库 | ✅ | ✅ | ✅ | ✅ |
| [Pyannote](https://github.com/pyannote/pyannote-audio) |用于说话人二值化的神经构建模块。                                      | ❌ | ❌ | ✅ | ❌ |
| [PyCTCDecode](https://github.com/kensho-technologies/pyctcdecode) |语言模型支持语音识别的 CTC 解码 | ❌ | ❌ | ✅ | ❌ |
| [Pythae](https://github.com/clementchadebec/benchmark_VAE) | Python 生成自动编码器的统一框架 | ❌ | ❌ | ✅ | ✅ |
| [RL-Baselines3-Zoo](./rl-baselines3-zoo) |强化学习的训练框架，使用[Stable Baselines3](https://github.com/DLR-RM/stable-baselines3)。| ❌ | ✅ | ✅ | ✅ |
| [Sample Factory](./sample-factory) |高吞吐量异步强化学习的代码库。                    | ❌ | ✅ | ✅ | ✅ |
| [Sentence Transformers](./sentence-transformers) |计算句子、段落和图像的密集向量表示。          | ✅ | ✅ | ✅ | ✅ |
| [SetFit](./setfit) |使用 Sentence Transformers 进行高效的少量文本分类 | ✅ | ✅ | ✅ | ✅ |
| [spaCy](./spacy) | Python 和 Cython 中的高级自然语言处理。                           | ✅ | ✅ | ✅ | ✅ || [SpanMarker](./span_marker) |熟悉、简单且最先进的命名实体识别。                      | ✅ | ✅ | ✅ | ✅ |
| [Scikit Learn (using skops)](https://skops.readthedocs.io/en/stable/) | Python 中的机器学习。                                                          | ✅ | ✅ | ✅ | ✅ |
| [Speechbrain](./speechbrain) | PyTorch 支持的语音工具包。                                                    | ✅ | ✅ | ✅ | ❌ |
| [Stable-Baselines3](./stable-baselines3) | PyTorch 中深度强化学习算法的一组可靠实现 | ❌ | ✅ | ✅ | ✅ |
| [TensorFlowTTS](https://github.com/TensorSpeech/TensorFlowTTS) |最先进的实时语音合成架构。                           | ❌ | ❌ | ✅ | ❌ |
| [Timm](./timm) |图像模型、脚本、预训练权重等集合 | ✅ | ✅ | ✅ | ✅ |
| [Transformers](./transformers) |适用于 PyTorch、TensorFlow 和 JAX 的最先进自然语言处理 | ✅ | ✅ | ✅ | ✅ |
| [Transformers.js](./transformers-js) |最先进的网络机器学习。直接在浏览器中运行 🤗 Transformers，无需服务器！ | ❌ | ❌ | ✅ | ❌ |
| [Unity Sentis](./unity-sentis) | Unity 3D 游戏引擎的推理引擎 | ❌ | ❌ | ❌ | ❌ |### 如何添加对新库的支持？

如果您有兴趣添加您的图书馆，请联系我们！请阅读[Adding a Library Guide](./models-adding-libraries)了解相关内容。

### 适配器
https://huggingface.co/docs/hub/adapters.md