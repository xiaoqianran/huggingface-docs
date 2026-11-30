<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 使用小行星拥抱脸部

`asteroid` 是一个用于音频源分离的 PyTorch 工具包。它可以在常见数据集上进行快速实验，并支持大量数据集和重现论文的方法。

## 探索中心的小行星

您可以通过[models page](https://huggingface.co/models?filter=asteroid)左侧筛选找到`asteroid`型号。 

Hub 上的所有型号均具有以下功能：
1. 自动生成的模型卡，其中包含描述、训练配置、指标等。
2. 元数据标签有助于发现并包含许可证和数据集等信息。
3. 一个交互式小部件，您可以使用它直接在浏览器中玩模型。
4. 推理提供程序小部件，允许发出推理请求。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/libraries-transformers_widget.png)

## 使用现有模型

有关加载预训练模型的完整指南，我们建议查看[official guide](https://github.com/asteroid-team/asteroid/blob/master/docs/source/readmes/pretrained_models.md)。 

所有模型类（`BaseModel`、`ConvTasNet` 等）都有一个 `from_pretrained` 方法，允许您从 Hub 加载模型。

```py
from asteroid.models import ConvTasNet
model = ConvTasNet.from_pretrained('mpariente/ConvTasNet_WHAM_sepclean')
```

如果您想了解如何加载特定模型，可以单击`Use in Adapter Transformers`，您将获得一个可以加载它的工作片段！ 

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/libraries-transformers_snippet.png)

## 分享你的模型目前没有自动方法将模型上传到 Hub，但上传模型的过程记录在 [official guide](https://github.com/asteroid-team/asteroid/blob/master/docs/source/readmes/pretrained_models.md#share-your-models) 中。

所有配方都会创建将模型上传到集线器所需的所有文件。该过程通常涉及以下步骤：
1. 创建并克隆模型存储库。
2. 将文件从配方输出移动到存储库（模型卡、模型过滤器、TensorBoard 跟踪）。
3. 推送文件（`git add` + `git commit` + `git push`）。

完成此操作后，您可以直接在浏览器中尝试您的模型并与社区其他成员共享。

## 其他资源

* 小行星[website](https://asteroid-team.github.io/)。
* 小行星[library](https://github.com/asteroid-team/asteroid)。
* 集成[docs](https://github.com/asteroid-team/asteroid/blob/master/docs/source/readmes/pretrained_models.md)。

### 扩散器
https://huggingface.co/docs/hub/diffusers.md

# 在抱脸时使用 🧨 `diffusers`

Diffusers 是最先进的预训练扩散模型的首选库，用于生成图像、音频甚至分子的 3D 结构。无论您是在寻找简单的推理解决方案还是想要训练自己的扩散模型，Diffusers 都是一个支持两者的模块化工具箱。该库的设计重点是可用性而非性能、简单而非简单、可定制性而非抽象。

## 探索中心的扩散器Hub上有超过10,000个`diffusers`兼容管道，您可以通过[the models page](https://huggingface.co/models?library=diffusers&sort=downloads)左侧的过滤找到它们。扩散系统通常由文本编码器、UNet、VAE 和调度器等多个组件组成。尽管它们不是独立的模型，但管道抽象使得可以轻松地将它们用于推理或训练。

您可以找到用于许多不同任务的扩散管道：

* 根据自然语言文本提示生成图像（[text-to-image](https://huggingface.co/models?library=diffusers&pipeline_tag=text-to-image&sort=downloads)）。
* 使用自然语言文本提示转换图像 ([image-to-image](https://huggingface.co/models?library=diffusers&pipeline_tag=image-to-image&sort=downloads))。
* 根据自然语言描述生成视频 ([text-to-video](https://huggingface.co/models?library=diffusers&pipeline_tag=text-to-video&sort=downloads))。

如果您想在不下载模型的情况下测试它们，您可以直接在浏览器中试用这些模型，这要归功于浏览器内的小部件！ 

## Diffusers 存储库文件

[Diffusers](https://hf.co/docs/diffusers/index) 模型存储库包含所有必需的模型子组件，例如用于编码图像和解码潜在变量的变分自动编码器、文本编码器、变压器模型等。这些子组件被组织成多文件夹布局。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/diffusers-model-files-repo.png)

每个子文件夹包含类似于 [Transformers](./transformers) 模型的每个组件的权重和配置（如果适用）。权重通常存储为安全张量文件，配置通常是包含模型架构信息的 json 文件。

## 使用现有管道

所有`diffusers`管道距离使用仅一线之遥！要运行生成，我们建议始终从 `DiffusionPipeline` 开始： 

```py
from diffusers import DiffusionPipeline

pipeline = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0")
```

如果要加载特定的管道组件（例如 UNet），可以通过以下方式执行：

```py
from diffusers import UNet2DConditionModel

unet = UNet2DConditionModel.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", subfolder="unet")
```

## 共享您的管道和模型

所有[pipeline classes](https://huggingface.co/docs/diffusers/main/api/pipelines/overview)、[model classes](https://huggingface.co/docs/diffusers/main/api/models/overview)和[scheduler classes](https://huggingface.co/docs/diffusers/main/api/schedulers/overview)均与集线器完全兼容。更具体地说，它们可以使用 `from_pretrained()` 方法轻松地从 Hub 加载，并可以使用 `push_to_hub()` 方法与其他人共享。

欲了解更多详情，请查看[documentation](https://huggingface.co/docs/diffusers/main/en/using-diffusers/push_to_hub)。 

## 其他资源

* 扩散器[library](https://github.com/huggingface/diffusers)。
* 扩散器[docs](https://huggingface.co/docs/diffusers/index)。

### ESPnet
https://huggingface.co/docs/hub/espnet.md