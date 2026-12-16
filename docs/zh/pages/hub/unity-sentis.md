<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 使用 Hugging Face 中的 Unity Sentis 模型

[Unity 3D](https://unity.com/)是世界上最受欢迎的游戏引擎之一。 [Unity Sentis](https://unity.com/products/sentis)是在Unity 2023或更高版本上运行的推理引擎。它是一个 API，可让您利用硬件加速在游戏或应用程序中轻松集成和运行神经网络模型。由于 Unity 可以导出到许多不同的外形尺寸，包括 PC、移动设备和控制台，这意味着这是在许多不同类型的硬件上运行神经网络模型的简单方法。

## 探索 Hub 中的 Sentis 模型
通过[models page](https://huggingface.co/models?library=unity-sentis)左侧筛选，您将找到`unity-sentis`型号。

Hub 中的所有 Sentis 模型都附带代码和说明，可帮助您轻松开始在 Unity 中使用模型。 `unity`命名空间下的所有Sentis模型（例如，[unity/sentis-yolotinyv7](https://huggingface.co/unity/sentis-yolotinyv7)）都经过验证可以工作，因此您可以确定它们将在Unity中运行。

要了解有关使用 Sentis 的更多详细信息，您可以阅读其[documentation](https://docs.unity3d.com/Packages/com.unity.sentis@latest)。要获得使用 Sentis 的其他人的帮助，您可以在其[discussion forum](https://discussions.unity.com/c/ai-and-machine-learning/ai-inference-engine/83)中询问

## 文件类型
每个存储库将包含多种类型的文件：* ``sentis`` 文件：这些是包含在 Unity 上运行的神经网络的主要模型文件。
* ``ONNX`` 文件：这是一种替代格式，您可以添加到 Sentis 文件中，或者代替 Sentis 文件。它对于使用第三方工具（例如 [Netron](https://github.com/lutzroeder/netron)）进行可视化非常有用。
* ``cs`` 文件：这些是 C# 文件，包含在 Unity 上运行模型的代码。
* ``info.json``：该文件包含有关存储库中文件的信息。
* 数据文件。这些是运行模型所需的其他文件。它们可以包括词汇文件、类名列表等。一些典型的文件将具有扩展名``json`` or ``txt``。
* ``README.md``。这是型号卡。它包含如何使用模型的说明和其他相关信息。

## 运行模型
请务必参阅型号卡上的说明。希望您具备一些 Unity 知识和一些 C# 基础知识。

1.打开Unity 2023或以上版本并创建一个新场景。

2. 从 [package manager](https://docs.unity3d.com/Manual/upm-ui-quick.html) 安装 ``com.unity.sentis`` 软件包。3. 下载模型文件（``*.sentis``）和数据文件，并将它们放入 StreamingAssets 文件夹中，该文件夹是 Assets 文件夹内的子文件夹。 （如果该文件夹不存在，您可以创建它）。

4. 将 C# 文件放置在场景中的对象上，例如主摄像机。 

5. 请参阅模型卡，查看场景中是否还有需要创建的其他对象。

在大多数情况下，我们只提供基本的实现来帮助您启动和运行。找到创造性的用途取决于您。例如，您可能想要组合两个或多个模型来完成有趣的事情。

## 分享您自己的 Sentis 模型
我们鼓励您在 Hugging Face 上分享您自己的 Sentis 模型。这些可能是您自己训练的模型，也可能是您已转换为 [Sentis format](https://docs.unity3d.com/Packages/com.unity.sentis@1.3/manual/serialize-a-model.html) 并经过测试可在 Unity 中运行的模型。 

请为您上传的每个存储库提供 Sentis 格式的模型。这提供了额外的检查，确保它们将在 Unity 中运行，也是大型模型的首选格式。您还可以包含模型文件的原始 ONNX 版本。提供具有最小实现的 C# 文件。例如，图像处理模型应该具有显示如何为输入准备图像并从输出构建图像的代码。或者，您可以链接到一些外部示例代码。这将使其他人可以轻松地在 Unity 中下载和使用该模型。

提供运行模型所需的任何数据文件。例如，词汇文件。

最后，请提供``info.json`` file, which lists your project's files. This helps in counting the downloads. Some examples of the contents of ``info.json``分别是：

```
{
   "code": [ "mycode.cs"], 
   "models": [ "model1.sentis", "model2.sentis"],
   "data": [ "vocab.txt" ]
}
```

或者，如果您的代码示例是外部的：

```
{
   "sampleURL": [ "http://sampleunityproject"], 
   "models": [ "model1.sentis", "model2.sentis"]
}
```

## 附加信息
我们还有一些完整的 [sample projects](https://github.com/Unity-Technologies/sentis-samples) 来帮助您开始使用 Sentis。

### 模型小部件
https://huggingface.co/docs/hub/models-widgets.md

# 小部件

## 什么是小部件？

许多模型存储库都有一个小部件，允许任何人直接在浏览器中运行推理。这些小部件由 [Inference Providers](https://huggingface.co/docs/inference-providers) 提供支持，在我们的无服务器推理合作伙伴的支持下，它为开发人员提供了对数百种机器学习模型的简化、统一的访问。

以下是当前流行型号的一些示例：- [DeepSeek V3](https://huggingface.co/deepseek-ai/DeepSeek-V3-0324) - 最先进的开放权重对话模型
- [Flux Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) - 用于图像编辑的开放权重变压器模型
- [Falconsai's NSFW Detection](https://huggingface.co/Falconsai/nsfw_image_detection) - 图像内容审核
- [ResembleAI's Chatterbox](https://huggingface.co/ResembleAI/chatterbox) - 生产级开源文本转语音模型。

您可以在 [models page](https://huggingface.co/models?inference_provider=all&sort=trending) 上探索更多模型及其小部件，或在 [Inference Playground](https://huggingface.co/playground) 中交互式尝试它们。

## 启用小部件

当模型由至少一个推理提供程序托管时，会显示小部件，以确保模型推理的最佳性能和可靠性。提供商自主选择和控制他们部署的模型。

显示的小部件类型（文本到图像、自动语音识别等）是从模型的 `pipeline_tag` 推断出来的，这是 Hub 尝试为所有模型自动计算的特殊标签。唯一的例外是 `conversational` 小部件，它显示在 `pipeline_tag` 为 `text-generation` 或 `image-text-to-text` 的所有型号上。为了简单起见，我们选择每个模型**仅公开一个**小部件。

对于某些库，例如`transformers`，可以根据配置文件（`config.json`）自动推断模型类型。架构可以确定类型：例如，`AutoModelForTokenClassification`对应于`token-classification`。如果您对此感兴趣，可以在[this gist](https://gist.github.com/julien-c/857ba86a6c6a895ecd90e7f7cab48046)中查看伪代码。对于大多数其他用例，我们使用模型标签来确定模型任务类型。例如，如果[model card metadata](./model-cards)中有`tag: text-classification`，则推断出的`pipeline_tag`将是`text-classification`。

**您始终可以在 [model card metadata](./model-cards#model-card-metadata) 中使用 `pipeline_tag: xxx` 手动覆盖管道类型。**（您也可以使用元数据 GUI 编辑器来执行此操作）。

### 如何控制模型的小部件示例输入？

您可以在模型卡元数据部分指定小部件输入：

```yaml
widget:
  - text: "This new restaurant has amazing food and great service!"
    example_title: "Positive Review"
  - text: "I'm really disappointed with this product. Poor quality and overpriced."
    example_title: "Negative Review"
  - text: "The weather is nice today."
    example_title: "Neutral Statement"
```

您可以提供多个示例输入。在小部件的示例下拉菜单中，它们将显示为 `Example 1`、`Example 2` 等。您也可以选择提供 `example_title`。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/widget_input_examples.gif)

```yaml
widget:
  - text: "Is this review positive or negative? Review: Best cast iron skillet you will ever buy."
    example_title: "Sentiment analysis"
  - text: "Barack Obama nominated Hilary Clinton as his secretary of state on Monday. He chose her because she had ..."
    example_title: "Coreference resolution"
  - text: "On a shelf, there are five books: a gray book, a red book, a purple book, a blue book, and a black book ..."
    example_title: "Logic puzzles"
  - text: "The two men running to become New York City's next mayor will face off in their first debate Wednesday night ..."
    example_title: "Reading comprehension"
```

此外，您可以在模型卡元数据中指定非文本示例输入。有关所有小部件类型的示例输入格式的完整列表，请参阅[here](./models-widgets-examples)。对于视觉和音频小部件类型，请使用 `src` 而不是 `text` 提供示例输入。

例如，允许用户通过以下方式从两个示例音频文件中进行选择以执行自动语音识别任务：

```yaml
widget:
  - src: https://example.org/somewhere/speech_samples/sample1.flac
    example_title: Speech sample 1
  - src: https://example.org/somewhere/speech_samples/sample2.flac
    example_title: Speech sample 2
```

请注意，您还可以在模型存储库中包含示例文件并使用
他们是：

```yaml
widget:
  - src: https://huggingface.co/username/model_repo/resolve/main/sample1.flac
    example_title: Custom Speech Sample 1
```但更方便的是，如果文件位于相应的模型存储库中，您可以仅使用存储库中的文件名或文件路径：

```yaml
widget:
  - src: sample1.flac
    example_title: Custom Speech Sample 1
```

或者如果它嵌套在存储库中：

```yaml
widget:
  - src: nested/directory/sample1.flac
```

我们在 [default-widget-inputs.ts file](https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/src/default-widget-inputs.ts) 中提供了某些语言和大多数小部件类型的示例输入。如果缺少一些示例，我们欢迎社区 PR 补充！

## 输出示例

作为示例输入的扩展，对于每个小部件示例，您还可以选择直接在 `output` 属性中描述相应的模型输出。

当推理提供程序尚不支持模型时，这非常有用，以便模型页面仍然可以展示模型的工作原理及其给出的结果。

例如，对于 [automatic-speech-recognition](./models-widgets-examples#automatic-speech-recognition) 型号：

```yaml
widget:
  - src: sample1.flac
    output:
      text: "Hello my name is Julien"
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/infrence-examples-asr-light.png)

`output` 属性应该是一个 YAML 字典，表示推理提供程序的输出格式。

对于输出文本的模型，请参见上面的示例。

对于输出标签的模型（例如 [text-classification](./models-widgets-examples#text-classification) 模型），输出应如下所示：

```yaml
widget:
  - text: "I liked this movie"
    output:
      - label: POSITIVE
        score: 0.8
      - label: NEGATIVE
        score: 0.2
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/infrence-examples-textcls-light.png)最后，对于输出图像、音频或任何其他类型资产的模型，输出应包含链接到存储库内的文件名或路径或远程 URL 的 `url` 属性。例如，对于文本到图像模型：

```yaml
widget:
  - text: "picture of a futuristic tiger, artstation"
    output:
      url: images/tiger.jpg
```

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/infrence-examples-text2img-light.png)

我们还可以在 Hugging Face UI 中显示示例输出，例如，用于文本到图像模型来显示酷图像生成的图库。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-gallery.png)

## 小部件可用性和提供商支持

并非所有型号都有可用的小部件。小部件的可用性取决于：

1. **任务支持**：模型的任务必须得到推理提供商网络中至少一个提供商的支持
2. **提供商可用性**：至少有一个提供商必须为特定模型提供服务
3. **模型配置**：模型必须具有正确的元数据和配置文件

要查看支持任务的完整列表，请查看[our dedicated documentation page](https://huggingface.co/docs/inference-providers/tasks/index)。

所有提供者及其支持的任务的列表可在 [this documentation page](https://huggingface.co/docs/inference-providers/providers) 中找到。

对于没有提供商支持的模型，您仍然可以在模型卡中使用 [example outputs](#example-outputs) 展示功能。如果社区有足够的兴趣，您还可以直接在模型页面上单击_请求提供商支持_，以鼓励提供商为模型提供服务。

## 使用推理游乐场探索模型

在将模型集成到您的应用程序之前，您可以使用[Inference Playground](https://huggingface.co/playground)以交互方式测试它们。游乐场允许您：

- 使用自定义提示测试不同的[chat completion models](https://huggingface.co/models?inference_provider=all&sort=trending&other=conversational)
- 比较不同模型的响应
- 试验温度、最大令牌等推理参数
- 找到适合您特定用例的完美型号

Playground 使用为小部件提供支持的相同推理提供程序基础设施，因此当您将模型集成到自己的应用程序中时，您可以期待类似的性能和功能。

[⟦T52⟧](https://huggingface.co/playground)

### 小部件示例
https://huggingface.co/docs/hub/models-widgets-examples.md