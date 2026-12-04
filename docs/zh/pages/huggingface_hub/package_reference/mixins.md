<!-- huggingface-docs: machine-translated zh-CN from English source -->

# Mixins 和序列化方法

## 混合

`huggingface_hub` 库提供了一系列 mixin，可以用作对象的父类，以便
提供简单的上传和下载功能。查看我们的[integration guide](../guides/integrations)来学习
如何将任何 ML 框架与 Hub 集成。

### 通用[[huggingface_hub.ModelHubMixin]]

#### Huggingface_hub.ModelHubMixin[[huggingface_hub.ModelHubMixin]]

```python
huggingface_hub.ModelHubMixin(*args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L66)

**参数：**

repo_url (`str`, *可选*) ：库存储库的 URL。用于生成模型卡。

paper_url (`str`, *可选*) : 图书馆论文的 URL。用于生成模型卡。

docs_url (`str`, *可选*) ：库文档的 URL。用于生成模型卡。

model_card_template (`str`, *可选*) ：模型卡的模板。用于生成模型卡。默认为通用模板。

语言（`str`或`list[str]`，*可选*）：库支持的语言。用于生成模型卡。

library_name (`str`, *可选*) : 集成 ModelHubMixin 的库的名称。用于生成模型卡。

许可证（`str`，*可选*）：集成 ModelHubMixin 的库的许可证。用于生成模型卡。例如：“apache-2.0”license_name (`str`, *可选*) : 集成 ModelHubMixin 的库的名称。用于生成模型卡。仅在 `license` 设置为 `other` 时使用。例如：“coqui-public-model-license”。

license_link (`str`, *可选*) ：集成 ModelHubMixin 的库的许可证的 URL。用于生成模型卡。仅当 `license` 设置为 `other` 并且设置了 `license_name` 时才使用。例如：“https://coqui.ai/cpml”。

pipeline_tag (`str`, *可选*) ：管道的标签。用于生成模型卡。例如。 “文本分类”。

标签（`list[str]`，*可选*）：要添加到模型卡的标签。用于生成模型卡。例如。 [“计算机视觉”]

coders (`dict[Type, tuple[Callable, Callable]]`，*可选*)：自定义类型及其编码器/解码器的字典。用于对默认情况下不可 jsonable 的参数进行编码/解码。例如。数据类、argparse.Namespace、OmegaConf 等。

一个通用 mixin，用于将任何机器学习框架与 Hub 集成。

要集成您的框架，您的模型类必须继承自此类。用于保存/加载模型的自定义逻辑
必须在`_from_pretrained`和`_save_pretrained`中被覆盖。 [PyTorchModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.PyTorchModelHubMixin)就是一个很好的例子
mixin 与 Hub 的集成。查看我们的[integration guide](../guides/integrations)以获取更多说明。当继承[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)时，可以定义类级别的属性。这些属性不会传递给
`__init__` 但对于类定义本身。这对于定义有关库集成的元数据很有用
[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)。

有关如何将 mixin 与您的库集成的更多详细信息，请查看 [integration guide](../guides/integrations)。

示例：

```python
>>> from huggingface_hub import ModelHubMixin

# Inherit from ModelHubMixin
>>> class MyCustomModel(
...         ModelHubMixin,
...         library_name="my-library",
...         tags=["computer-vision"],
...         repo_url="https://github.com/huggingface/my-cool-library",
...         paper_url="https://arxiv.org/abs/2304.12244",
...         docs_url="https://huggingface.co/docs/my-cool-library",
...         # ^ optional metadata to generate model card
...     ):
...     def __init__(self, size: int = 512, device: str = "cpu"):
...         # define how to initialize your model
...         super().__init__()
...         ...
...
...     def _save_pretrained(self, save_directory: Path) -> None:
...         # define how to serialize your model
...         ...
...
...     @classmethod
...     def from_pretrained(
...         cls: type[T],
...         pretrained_model_name_or_path: Union[str, Path],
...         *,
...         force_download: bool = False,
...         token: Optional[Union[str, bool]] = None,
...         cache_dir: Optional[Union[str, Path]] = None,
...         local_files_only: bool = False,
...         revision: Optional[str] = None,
...         **model_kwargs,
...     ) -> T:
...         # define how to deserialize your model
...         ...

>>> model = MyCustomModel(size=256, device="gpu")

# Save model weights to local directory
>>> model.save_pretrained("my-awesome-model")

# Push model weights to the Hub
>>> model.push_to_hub("my-awesome-model")

# Download and initialize weights from the Hub
>>> reloaded_model = MyCustomModel.from_pretrained("username/my-awesome-model")
>>> reloaded_model.size
256

# Model card has been correctly populated
>>> from huggingface_hub import ModelCard
>>> card = ModelCard.load("username/my-awesome-model")
>>> card.data.tags
["x-custom-tag", "pytorch_model_hub_mixin", "model_hub_mixin"]
>>> card.data.library_name
"my-library"
```

#### _save_pretrained[[huggingface_hub.ModelHubMixin._save_pretrained]]

```python
_save_pretrained(save_directory: Path)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L440)

**参数：**

save_directory（`str`或`Path`）：保存模型权重和配置的目录路径。

在子类中覆盖此方法来定义如何保存模型。
查看我们的[integration guide](../guides/integrations)以获取说明。

#### _from_pretrained[[huggingface_hub.ModelHubMixin._from_pretrained]]

```python
_from_pretrained(model_id: str, revision: str | None, cache_dir: str | pathlib.Path | None, force_download: bool, local_files_only: bool, token: str | bool | None, **model_kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L567)

**参数：**

model_id (`str`) ：从 Huggingface Hub 加载的模型的 ID（例如 `bigscience/bloom`）。

修订版（`str`，*可选*）：集线器上模型的修订版。可以是分支名称、git 标签或任何提交 ID。默认为 `main` 分支上的最新提交。

force_download（`bool`，*可选*，默认为`False`）：是否强制（重新）从集线器下载模型权重和配置文件，覆盖现有缓存。令牌（`str` 或 `bool`，*可选*）：用作远程文件的 HTTP 承载授权的令牌。默认情况下，它将使用运行`hf auth login`时缓存的令牌。

cache_dir (`str`, `Path`, *可选*) ：存储缓存文件的文件夹路径。

local_files_only (`bool`，*可选*，默认为`False`)：如果`True`，则避免下载文件，并返回本地缓存文件的路径（如果存在）。

model_kwargs ：传递给 [_from_pretrained()](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin._from_pretrained) 方法的附加关键字参数。

在子类中覆盖此方法以定义如何从预训练中加载模型。

在加载文件之前，请使用 [hf_hub_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.hf_hub_download) 或 [snapshot_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.snapshot_download) 从集线器下载文件。大多数
作为输入的 args 可以直接传递给这两个方法。如果需要，您可以为此添加更多参数
使用“model_kwargs”的方法。例如 `PyTorchModelHubMixin._from_pretrained()` 将 `map_location` 作为输入
参数来设置模型应加载到哪个设备上。

查看我们的 [integration guide](../guides/integrations) 了解更多说明。

#### from_pretrained[[huggingface_hub.ModelHubMixin.from_pretrained]]

```python
from_pretrained(pretrained_model_name_or_path: str | pathlib.Path, force_download: bool = False, token: str | bool | None = None, cache_dir: str | pathlib.Path | None = None, local_files_only: bool = False, revision: str | None = None, **model_kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L451)

**参数：**pretrained_model_name_or_path (`str`, `Path`) ：- Hub 上托管的模型的 `model_id`（字符串），例如`bigscience/bloom`。 - 或者包含使用 [save_pretrained](https://huggingface.co/docs/transformers/v5.26.0/en/main_classes/model#transformers.PreTrainedModel.save_pretrained) 保存的模型权重的 `directory` 路径，例如 `../path/to/my_model_directory/`。

修订版（`str`，*可选*）：集线器上模型的修订版。可以是分支名称、git 标签或任何提交 ID。默认为 `main` 分支上的最新提交。

force_download（`bool`，*可选*，默认为`False`）：是否强制（重新）从 Hub 下载模型权重和配置文件，覆盖现有缓存。

令牌（`str` 或 `bool`，*可选*）：用作远程文件的 HTTP 承载授权的令牌。默认情况下，它将使用运行`hf auth login`时缓存的令牌。

cache_dir (`str`, `Path`, *可选*) ：存储缓存文件的文件夹路径。

local_files_only (`bool`，*可选*，默认为`False`)：如果`True`，则避免下载文件，并返回本地缓存文件的路径（如果存在）。

model_kwargs (`dict`, *可选*) ：在初始化期间传递给模型的附加 kwargs。

从 Huggingface Hub 下载模型并实例化它。

####push_to_hub[[huggingface_hub.ModelHubMixin.push_to_hub]]

```python
push_to_hub(repo_id: str, config: dict | huggingface_hub.hub_mixin.DataclassInstance | None = None, commit_message: str = 'Push model using huggingface_hub.', private: bool | None = None, token: str | None = None, branch: str | None = None, create_pr: bool | None = None, allow_patterns: list[str] | str | None = None, ignore_patterns: list[str] | str | None = None, delete_patterns: list[str] | str | None = None, model_card_kwargs: dict[str, typing.Any] | None = None)
```[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L609)

**参数：**

repo_id (`str`) ：要推送到的存储库的 ID（例如：`"username/my-model"`）。

config（`dict`或`DataclassInstance`，*可选*）：指定为键/值字典或数据类实例的模型配置。

commit_message (`str`, *可选*) ：推送时提交的消息。

private (`bool`, *可选*) : 创建的存储库是否应该是私有的。如果`None`（默认），则存储库将是公开的，除非组织默认为私有。

token（`str`，*可选*）：用作远程文件的 HTTP 承载授权的令牌。默认情况下，它将使用运行`hf auth login`时缓存的令牌。

分支（`str`，*可选*）：要推送模型的 git 分支。默认为`"main"`。

create_pr (`boolean`, *可选*) ：是否使用该提交从 `branch` 创建拉取请求。默认为`False`。

allowed_pa​​tterns (`list[str]` 或 `str`, *可选*) ：如果提供，则仅推送至少匹配一种模式的文件。

ignore_patterns（`list[str]` 或 `str`，*可选*）：如果提供，则不会推送与任何模式匹配的文件。delete_patterns（`list[str]`或`str`，*可选*）：如果提供，匹配任何模式的远程文件将从存储库中删除。

model_card_kwargs (`dict[str, Any]`, *可选*) ：传递给模型卡模板以自定义模型卡的附加参数。

**退货：**

给定存储库中模型提交的 URL。

将模型检查点上传到 Hub。

使用 `allow_patterns` 和 `ignore_patterns` 精确过滤哪些文件应推送到集线器。使用
`delete_patterns` 在同一提交中删除现有的远程文件。更多信息请参见[upload_folder()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_folder)参考
详细信息。

#### save_pretrained[[huggingface_hub.ModelHubMixin.save_pretrained]]

```python
save_pretrained(save_directory: str | pathlib.Path, config: dict | huggingface_hub.hub_mixin.DataclassInstance | None = None, repo_id: str | None = None, push_to_hub: bool = False, model_card_kwargs: dict[str, typing.Any] | None = None, **push_to_hub_kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L372)

**参数：**

save_directory（`str`或`Path`）：保存模型权重和配置的目录路径。

config（`dict`或`DataclassInstance`，*可选*）：指定为键/值字典或数据类实例的模型配置。

Push_to_hub（`bool`，*可选*，默认为`False`）：保存模型后是否将其推送到 Huggingface Hub。

repo_id（`str`，*可选*）：Hub 上存储库的 ID。仅当`push_to_hub=True`时使用。如果未提供，将默认为文件夹名称。model_card_kwargs (`dict[str, Any]`, *可选*) ：传递给模型卡模板以自定义模型卡的附加参数。

Push_to_hub_kwargs ：传递给 [push_to_hub()](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin.push_to_hub) 方法的附加关键字参数。

**返回：** `str` 或 `None`

如果 `push_to_hub=True`，则为 Hub 上提交的 url，否则为 `None`。

将权重保存在本地目录中。

### PyTorch[[huggingface_hub.PyTorchModelHubMixin]]

#### Huggingface_hub.PyTorchModelHubMixin[[huggingface_hub.PyTorchModelHubMixin]]

```python
huggingface_hub.PyTorchModelHubMixin(*args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hub_mixin.py#L692)

实现[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)，为 PyTorch 模型提供模型 Hub 上传/下载功能。型号
默认情况下使用`model.eval()`设置为评估模式（辍学模块已停用）。为了训练模型，
您应该首先使用 `model.train()` 将其设置回训练模式。

有关如何使用 mixin 的更多详细信息，请参阅[ModelHubMixin](/docs/huggingface_hub/v2.6.0/en/package_reference/mixins#huggingface_hub.ModelHubMixin)。

示例：

```python
>>> import torch
>>> import torch.nn as nn
>>> from huggingface_hub import PyTorchModelHubMixin

>>> class MyModel(
...         nn.Module,
...         PyTorchModelHubMixin,
...         library_name="keras-nlp",
...         repo_url="https://github.com/keras-team/keras-nlp",
...         paper_url="https://arxiv.org/abs/2304.12244",
...         docs_url="https://keras.io/keras_nlp/",
...         # ^ optional metadata to generate model card
...     ):
...     def __init__(self, hidden_size: int = 512, vocab_size: int = 30000, output_size: int = 4):
...         super().__init__()
...         self.param = nn.Parameter(torch.rand(hidden_size, vocab_size))
...         self.linear = nn.Linear(output_size, vocab_size)

...     def forward(self, x):
...         return self.linear(x + self.param)
>>> model = MyModel(hidden_size=256)

# Save model weights to local directory
>>> model.save_pretrained("my-awesome-model")

# Push model weights to the Hub
>>> model.push_to_hub("my-awesome-model")

# Download and initialize weights from the Hub
>>> model = MyModel.from_pretrained("username/my-awesome-model")
>>> model.hidden_size
256
```

### Fastai[[huggingface_hub.from_pretrained_fastai]]

#### Huggingface_hub.from_pretrained_fastai[[huggingface_hub.from_pretrained_fastai]]

```python
huggingface_hub.from_pretrained_fastai(repo_id: str, revision: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/fastai_utils.py#L286)

**参数：**repo_id (`str`) ：pickled fastai.Learner 的位置。它可以是以下两者之一： - 托管在 Hugging Face Hub 上。例如：“espejelomar/fatai-pet-breeds-classification”或“distilgpt2”。您可以通过在 `repo_id` 末尾附加 `@` 来添加 `revision`。例如：`dbmdz/bert-base-german-cased@main`。修订版是要使用的特定模型版本。由于我们使用基于 git 的系统在 Hugging Face Hub 上存储模型和其他工件，因此它可以是分支名称、标签名称或提交 ID。 - 本地托管。 `repo_id` 将是一个包含 pickle 和 pyproject.toml 的目录，指示用于构建 `fastai.Learner` 的 fastai 和 fastcore 版本。例如：`./my_model_directory/`。

revision (`str`, *可选*) ：下载存储库文件的修订版本。请参阅`snapshot_download`的文档。

**退货：**

`repo_id` 存储库中的 `fastai.Learner` 模型。

从 Hub 或本地目录加载预训练的 fastai 模型。

#### Huggingface_hub.push_to_hub_fastai[[huggingface_hub.push_to_hub_fastai]]

```python
huggingface_hub.push_to_hub_fastai(learner, repo_id: str, commit_message: str = 'Push FastAI model using huggingface_hub.', private: bool | None = None, token: str | None = None, config: dict | None = None, branch: str | None = None, create_pr: bool | None = None, allow_patterns: list[str] | str | None = None, ignore_patterns: list[str] | str | None = None, delete_patterns: list[str] | str | None = None, api_endpoint: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/fastai_utils.py#L331)

**参数：**

learner (*Learner*) ：您想要推送到中心的 *fastai.Learner'。repo_id (*str*) ：Hub 中模型的存储库 ID，格式为“namespace/repo_name”。命名空间可以是您的个人帐户或您具有写入权限的组织（例如“stanfordnlp/stanza-de”）。

commit_message (*str`, *optional*) : Message to commit while pushing. Will default to `"添加模型"`.

private (*bool*, *可选*) ：创建的存储库是否应该是私有的。如果“无”（默认），则默认为公开，除非组织的默认设置为私有。

token (*str*, *可选*) ：用作远程文件的 HTTP 承载授权的 Hugging Face 帐户令牌。如果`None`，将通过提示询问令牌。

config (*dict*, *可选*) ：与模型权重一起保存的配置对象。

分支 (*str*, *可选*) ：要推送模型的 git 分支。这默认为存储库中指定的默认分支，默认为*“main”*。

create_pr (*boolean*, *可选*) ：是否使用该提交从 *branch* 创建拉取请求。默认为*假*。

api_endpoint (*str*, *可选*) ：将模型推送到中心时使用的 API 端点。allow_patterns (*list[str]* 或 *str*, *可选*) ：如果提供，则仅推送至少匹配一种模式的文件。

ignore_patterns (*list[str]* 或 *str*, *可选*) ：如果提供，则不会推送与任何模式匹配的文件。

delete_patterns (*list[str]* 或 *str*, *可选*) ：如果提供，匹配任何模式的远程文件将从存储库中删除。

**退货：**

给定存储库中模型提交的 URL。

将学习者检查点文件上传到中心。

使用 *allow_patterns* 和 *ignore_patterns* 精确过滤哪些文件应推送到集线器。使用
*delete_patterns* 删除同一提交中现有的远程文件。有关更多信息，请参阅 [*upload_folder*] 参考
详细信息。

> [!提示]
> 引发以下错误：
>
> - [*ValueError*](https://docs.python.org/3/library/exceptions.html#ValueError)
> 如果用户未登录 Hugging Face Hub。

### 推理类型
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/inference_types.md

# 推理类型此页面列出了 Hugging Face Hub 支持的每个任务可用的类型（例如数据类）。
每个任务都使用 JSON 模式指定，并且类型是从这些模式生成的 - 通过一些自定义
由于Python 的要求。
访问[@huggingface.js/tasks](https://github.com/huggingface/huggingface.js/tree/main/packages/tasks/src/tasks)
查找每个任务的 JSON 模式。

这部分库仍在开发中，并将在未来的版本中得到改进。

## audio_classification[[huggingface_hub.AudioClassificationInput]]

#### Huggingface_hub.AudioClassificationInput[[huggingface_hub.AudioClassificationInput]]

```python
huggingface_hub.AudioClassificationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.audio_classification.AudioClassificationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/audio_classification.py#L25)

音频分类推理的输入

#### Huggingface_hub.AudioClassificationOutputElement[[huggingface_hub.AudioClassificationOutputElement]]

```python
huggingface_hub.AudioClassificationOutputElement(label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/audio_classification.py#L37)

用于音频分类推理的输出

#### Huggingface_hub.AudioClassificationParameters[[huggingface_hub.AudioClassificationParameters]]

```python
huggingface_hub.AudioClassificationParameters(function_to_apply: typing.Optional[ForwardRef('AudioClassificationOutputTransform')] = None, top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/audio_classification.py#L15)

音频分类的附加推理参数

## audio_to_audio[[huggingface_hub.AudioToAudioInput]]

#### Huggingface_hub.AudioToAudioInput[[huggingface_hub.AudioToAudioInput]]

```python
huggingface_hub.AudioToAudioInput(inputs: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/audio_to_audio.py#L12)

音频到音频推理的输入#### Huggingface_hub.AudioToAudioOutputElement[[huggingface_hub.AudioToAudioOutputElement]]

```python
huggingface_hub.AudioToAudioOutputElement(blob: typing.Any, content_type: str, label: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/audio_to_audio.py#L20)

音频到音频任务的推理输出
生成的音频文件及其标签。

## 自动语音识别[[huggingface_hub.AutomaticSpeechRecognitionGenerationParameters]]

#### Huggingface_hub.AutomaticSpeechRecognitionGenerationParameters[[huggingface_hub.AutomaticSpeechRecognitionGenerationParameters]]

```python
huggingface_hub.AutomaticSpeechRecognitionGenerationParameters(do_sample: bool | None = None, early_stopping: typing.Union[bool, ForwardRef('AutomaticSpeechRecognitionEarlyStoppingEnum'), NoneType] = None, epsilon_cutoff: float | None = None, eta_cutoff: float | None = None, max_length: int | None = None, max_new_tokens: int | None = None, min_length: int | None = None, min_new_tokens: int | None = None, num_beam_groups: int | None = None, num_beams: int | None = None, penalty_alpha: float | None = None, temperature: float | None = None, top_k: int | None = None, top_p: float | None = None, typical_p: float | None = None, use_cache: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/automatic_speech_recognition.py#L15)

文本生成过程的参数化

#### Huggingface_hub.AutomaticSpeechRecognitionInput[[huggingface_hub.AutomaticSpeechRecognitionInput]]

```python
huggingface_hub.AutomaticSpeechRecognitionInput(inputs: str, parameters: huggingface_hub.inference._generated.types.automatic_speech_recognition.AutomaticSpeechRecognitionParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/automatic_speech_recognition.py#L85)

自动语音识别推理的输入

#### Huggingface_hub.AutomaticSpeechRecognitionOutput[[huggingface_hub.AutomaticSpeechRecognitionOutput]]

```python
huggingface_hub.AutomaticSpeechRecognitionOutput(text: str, chunks: list[huggingface_hub.inference._generated.types.automatic_speech_recognition.AutomaticSpeechRecognitionOutputChunk] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/automatic_speech_recognition.py#L105)

自动语音识别任务的推理输出

#### Huggingface_hub.AutomaticSpeechRecognitionOutputChunk[[huggingface_hub.AutomaticSpeechRecognitionOutputChunk]]

```python
huggingface_hub.AutomaticSpeechRecognitionOutputChunk(text: str, timestamp: list[float])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/automatic_speech_recognition.py#L97)

#### Huggingface_hub.AutomaticSpeechRecognitionParameters[[huggingface_hub.AutomaticSpeechRecognitionParameters]]

```python
huggingface_hub.AutomaticSpeechRecognitionParameters(generation_parameters: huggingface_hub.inference._generated.types.automatic_speech_recognition.AutomaticSpeechRecognitionGenerationParameters | None = None, return_timestamps: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/automatic_speech_recognition.py#L75)

自动语音识别的附加推理参数## chat_completion[[huggingface_hub.ChatCompletionInput]]

#### Huggingface_hub.ChatCompletionInput[[huggingface_hub.ChatCompletionInput]]

```python
huggingface_hub.ChatCompletionInput(messages: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputMessage], frequency_penalty: float | None = None, logit_bias: list[float] | None = None, logprobs: bool | None = None, max_tokens: int | None = None, model: str | None = None, n: int | None = None, presence_penalty: float | None = None, response_format: typing.Union[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputResponseFormatText, huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputResponseFormatJSONSchema, huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputResponseFormatJSONObject, NoneType] = None, seed: int | None = None, stop: list[str] | None = None, stream: bool | None = None, stream_options: huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputStreamOptions | None = None, temperature: float | None = None, tool_choice: typing.Union[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputToolChoiceClass, ForwardRef('ChatCompletionInputToolChoiceEnum'), NoneType] = None, tool_prompt: str | None = None, tools: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputTool] | None = None, top_logprobs: int | None = None, top_p: float | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L125)

聊天完成输入。
根据 TGI 规范自动生成。
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tgi-import.ts。

#### Huggingface_hub.ChatCompletionInputFunctionDefinition[[huggingface_hub.ChatCompletionInputFunctionDefinition]]

```python
huggingface_hub.ChatCompletionInputFunctionDefinition(name: str, parameters: typing.Any, description: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L27)

#### Huggingface_hub.ChatCompletionInputFunctionName[[huggingface_hub.ChatCompletionInputFunctionName]]

```python
huggingface_hub.ChatCompletionInputFunctionName(name: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L106)

#### Huggingface_hub.ChatCompletionInputJSONSchema[[huggingface_hub.ChatCompletionInputJSONSchema]]

```python
huggingface_hub.ChatCompletionInputJSONSchema(name: str, description: str | None = None, schema: dict[str, object] | None = None, strict: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L49)

#### Huggingface_hub.ChatCompletionInputMessage[[huggingface_hub.ChatCompletionInputMessage]]

```python
huggingface_hub.ChatCompletionInputMessage(role: str, content: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputMessageChunk] | str | None = None, name: str | None = None, tool_calls: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputToolCall] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L41)

#### Huggingface_hub.ChatCompletionInputMessageChunk[[huggingface_hub.ChatCompletionInputMessageChunk]]

```python
huggingface_hub.ChatCompletionInputMessageChunk(type: ChatCompletionInputMessageChunkType, image_url: huggingface_hub.inference._generated.types.chat_completion.ChatCompletionInputURL | None = None, text: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L20)

#### Huggingface_hub.ChatCompletionInputResponseFormatJSONObject[[huggingface_hub.ChatCompletionInputResponseFormatJSONObject]]

```python
huggingface_hub.ChatCompletionInputResponseFormatJSONObject(type: typing.Literal['json_object'])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L84)#### Huggingface_hub.ChatCompletionInputResponseFormatJSONSchema[[huggingface_hub.ChatCompletionInputResponseFormatJSONSchema]]

```python
huggingface_hub.ChatCompletionInputResponseFormatJSONSchema(type: typing.Literal['json_schema'], json_schema: ChatCompletionInputJSONSchema)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L78)

#### Huggingface_hub.ChatCompletionInputResponseFormatText[[huggingface_hub.ChatCompletionInputResponseFormatText]]

```python
huggingface_hub.ChatCompletionInputResponseFormatText(type: typing.Literal['text'])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L73)

#### Huggingface_hub.ChatCompletionInputStreamOptions[[huggingface_hub.ChatCompletionInputStreamOptions]]

```python
huggingface_hub.ChatCompletionInputStreamOptions(include_usage: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L96)

#### Huggingface_hub.ChatCompletionInputTool[[huggingface_hub.ChatCompletionInputTool]]

```python
huggingface_hub.ChatCompletionInputTool(function: ChatCompletionInputFunctionDefinition, type: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L119)

#### Huggingface_hub.ChatCompletionInputToolCall[[huggingface_hub.ChatCompletionInputToolCall]]

```python
huggingface_hub.ChatCompletionInputToolCall(function: ChatCompletionInputFunctionDefinition, id: str, type: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L34)

#### Huggingface_hub.ChatCompletionInputToolChoiceClass[[huggingface_hub.ChatCompletionInputToolChoiceClass]]

```python
huggingface_hub.ChatCompletionInputToolChoiceClass(function: ChatCompletionInputFunctionName)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L111)

#### Huggingface_hub.ChatCompletionInputURL[[huggingface_hub.ChatCompletionInputURL]]

```python
huggingface_hub.ChatCompletionInputURL(url: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L12)

#### Huggingface_hub.ChatCompletionOutput[[huggingface_hub.ChatCompletionOutput]]

```python
huggingface_hub.ChatCompletionOutput(choices: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionOutputComplete], created: int, id: str, model: str, system_fingerprint: str, usage: ChatCompletionOutputUsage)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L263)

聊天完成输出。
根据 TGI 规范自动生成。
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tgi-import.ts。#### Huggingface_hub.ChatCompletionOutputComplete[[huggingface_hub.ChatCompletionOutputComplete]]

```python
huggingface_hub.ChatCompletionOutputComplete(finish_reason: str, index: int, message: ChatCompletionOutputMessage, logprobs: huggingface_hub.inference._generated.types.chat_completion.ChatCompletionOutputLogprobs | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L248)

#### Huggingface_hub.ChatCompletionOutputFunctionDefinition[[huggingface_hub.ChatCompletionOutputFunctionDefinition]]

```python
huggingface_hub.ChatCompletionOutputFunctionDefinition(arguments: str, name: str, description: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L225)

#### Huggingface_hub.ChatCompletionOutputLogprob[[huggingface_hub.ChatCompletionOutputLogprob]]

```python
huggingface_hub.ChatCompletionOutputLogprob(logprob: float, token: str, top_logprobs: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionOutputTopLogprob])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L213)

#### Huggingface_hub.ChatCompletionOutputLogprobs[[huggingface_hub.ChatCompletionOutputLogprobs]]

```python
huggingface_hub.ChatCompletionOutputLogprobs(content: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionOutputLogprob])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L220)

#### Huggingface_hub.ChatCompletionOutputMessage[[huggingface_hub.ChatCompletionOutputMessage]]

```python
huggingface_hub.ChatCompletionOutputMessage(role: str, content: str | None = None, reasoning: str | None = None, tool_call_id: str | None = None, tool_calls: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionOutputToolCall] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L239)

#### Huggingface_hub.ChatCompletionOutputToolCall[[huggingface_hub.ChatCompletionOutputToolCall]]

```python
huggingface_hub.ChatCompletionOutputToolCall(function: ChatCompletionOutputFunctionDefinition, id: str, type: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L232)

#### Huggingface_hub.ChatCompletionOutputTopLogprob[[huggingface_hub.ChatCompletionOutputTopLogprob]]

```python
huggingface_hub.ChatCompletionOutputTopLogprob(logprob: float, token: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L207)

#### Huggingface_hub.ChatCompletionOutputUsage[[huggingface_hub.ChatCompletionOutputUsage]]

```python
huggingface_hub.ChatCompletionOutputUsage(completion_tokens: int, prompt_tokens: int, total_tokens: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L256)

#### Huggingface_hub.ChatCompletionStreamOutput[[huggingface_hub.ChatCompletionStreamOutput]]

```python
huggingface_hub.ChatCompletionStreamOutput(choices: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionStreamOutputChoice], created: int, id: str, model: str, system_fingerprint: str, usage: huggingface_hub.inference._generated.types.chat_completion.ChatCompletionStreamOutputUsage | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L335)聊天完成流输出。
根据 TGI 规范自动生成。
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tgi-import.ts。

#### Huggingface_hub.ChatCompletionStreamOutputChoice[[huggingface_hub.ChatCompletionStreamOutputChoice]]

```python
huggingface_hub.ChatCompletionStreamOutputChoice(delta: ChatCompletionStreamOutputDelta, index: int, finish_reason: str | None = None, logprobs: huggingface_hub.inference._generated.types.chat_completion.ChatCompletionStreamOutputLogprobs | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L320)

#### Huggingface_hub.ChatCompletionStreamOutputDelta[[huggingface_hub.ChatCompletionStreamOutputDelta]]

```python
huggingface_hub.ChatCompletionStreamOutputDelta(role: str, content: str | None = None, reasoning: str | None = None, tool_call_id: str | None = None, tool_calls: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionStreamOutputDeltaToolCall] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L293)

#### Huggingface_hub.ChatCompletionStreamOutputDeltaToolCall[[huggingface_hub.ChatCompletionStreamOutputDeltaToolCall]]

```python
huggingface_hub.ChatCompletionStreamOutputDeltaToolCall(function: ChatCompletionStreamOutputFunction, id: str, index: int, type: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L285)

#### Huggingface_hub.ChatCompletionStreamOutputFunction[[huggingface_hub.ChatCompletionStreamOutputFunction]]

```python
huggingface_hub.ChatCompletionStreamOutputFunction(arguments: str, name: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L279)

#### Huggingface_hub.ChatCompletionStreamOutputLogprob[[huggingface_hub.ChatCompletionStreamOutputLogprob]]

```python
huggingface_hub.ChatCompletionStreamOutputLogprob(logprob: float, token: str, top_logprobs: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionStreamOutputTopLogprob])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L308)

#### Huggingface_hub.ChatCompletionStreamOutputLogprobs[[huggingface_hub.ChatCompletionStreamOutputLogprobs]]

```python
huggingface_hub.ChatCompletionStreamOutputLogprobs(content: list[huggingface_hub.inference._generated.types.chat_completion.ChatCompletionStreamOutputLogprob])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L315)

#### Huggingface_hub.ChatCompletionStreamOutputTopLogprob[[huggingface_hub.ChatCompletionStreamOutputTopLogprob]]

```python
huggingface_hub.ChatCompletionStreamOutputTopLogprob(logprob: float, token: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L302)

#### Huggingface_hub.ChatCompletionStreamOutputUsage[[huggingface_hub.ChatCompletionStreamOutputUsage]]

```python
huggingface_hub.ChatCompletionStreamOutputUsage(completion_tokens: int, prompt_tokens: int, total_tokens: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/chat_completion.py#L328)## 深度估计[[huggingface_hub.DepthEstimationInput]]

#### Huggingface_hub.DepthEstimationInput[[huggingface_hub.DepthEstimationInput]]

```python
huggingface_hub.DepthEstimationInput(inputs: typing.Any, parameters: dict[str, typing.Any] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/depth_estimation.py#L12)

深度估计推理的输入

#### Huggingface_hub.DepthEstimationOutput[[huggingface_hub.DepthEstimationOutput]]

```python
huggingface_hub.DepthEstimationOutput(depth: typing.Any, predicted_depth: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/depth_estimation.py#L22)

深度估计任务的推理输出

## document_question_answering[[huggingface_hub.DocumentQuestionAnsweringInput]]

#### Huggingface_hub.DocumentQuestionAnsweringInput[[huggingface_hub.DocumentQuestionAnsweringInput]]

```python
huggingface_hub.DocumentQuestionAnsweringInput(inputs: DocumentQuestionAnsweringInputData, parameters: huggingface_hub.inference._generated.types.document_question_answering.DocumentQuestionAnsweringParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/document_question_answering.py#L56)

文档问答推理的输入

#### Huggingface_hub.DocumentQuestionAnsweringInputData[[huggingface_hub.DocumentQuestionAnsweringInputData]]

```python
huggingface_hub.DocumentQuestionAnsweringInputData(image: typing.Any, question: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/document_question_answering.py#L12)

一对（文档、问题）要回答

#### Huggingface_hub.DocumentQuestionAnsweringOutputElement[[huggingface_hub.DocumentQuestionAnsweringOutputElement]]

```python
huggingface_hub.DocumentQuestionAnsweringOutputElement(answer: str, end: int, score: float, start: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/document_question_answering.py#L66)

文档问答任务的推理输出

#### Huggingface_hub.DocumentQuestionAnsweringParameters[[huggingface_hub.DocumentQuestionAnsweringParameters]]

```python
huggingface_hub.DocumentQuestionAnsweringParameters(doc_stride: int | None = None, handle_impossible_answer: bool | None = None, lang: str | None = None, max_answer_len: int | None = None, max_question_len: int | None = None, max_seq_len: int | None = None, top_k: int | None = None, word_boxes: list[list[float] | str] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/document_question_answering.py#L22)

文档问答的附加推理参数## feature_extraction[[huggingface_hub.FeatureExtractionInput]]

#### Huggingface_hub.FeatureExtractionInput[[huggingface_hub.FeatureExtractionInput]]

```python
huggingface_hub.FeatureExtractionInput(inputs: list[str] | str, normalize: bool | None = None, prompt_name: str | None = None, truncate: bool | None = None, truncation_direction: typing.Optional[ForwardRef('FeatureExtractionInputTruncationDirection')] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/feature_extraction.py#L15)

特征提取输入。
Auto-generated from TEI specs.
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tei-import.ts。

## fill_mask[[huggingface_hub.FillMaskInput]]

#### Huggingface_hub.FillMaskInput[[huggingface_hub.FillMaskInput]]

```python
huggingface_hub.FillMaskInput(inputs: str, parameters: huggingface_hub.inference._generated.types.fill_mask.FillMaskParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/fill_mask.py#L26)

填充蒙版推理的输入

#### Huggingface_hub.FillMaskOutputElement[[huggingface_hub.FillMaskOutputElement]]

```python
huggingface_hub.FillMaskOutputElement(score: float, sequence: str, token: int, token_str: typing.Any, fill_mask_output_token_str: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/fill_mask.py#L36)

填充蒙版任务的推理输出

#### Huggingface_hub.FillMaskParameters[[huggingface_hub.FillMaskParameters]]

```python
huggingface_hub.FillMaskParameters(targets: list[str] | None = None, top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/fill_mask.py#L12)

填充蒙版的附加推理参数

## image_classification[[huggingface_hub.ImageClassificationInput]]

#### Huggingface_hub.ImageClassificationInput[[huggingface_hub.ImageClassificationInput]]

```python
huggingface_hub.ImageClassificationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.image_classification.ImageClassificationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_classification.py#L25)

图像分类推理的输入

#### Huggingface_hub.ImageClassificationOutputElement[[huggingface_hub.ImageClassificationOutputElement]]

```python
huggingface_hub.ImageClassificationOutputElement(label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_classification.py#L37)图像分类任务的推理输出

#### Huggingface_hub.ImageClassificationParameters[[huggingface_hub.ImageClassificationParameters]]

```python
huggingface_hub.ImageClassificationParameters(function_to_apply: typing.Optional[ForwardRef('ImageClassificationOutputTransform')] = None, top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_classification.py#L15)

图像分类的附加推理参数

## image_segmentation[[huggingface_hub.ImageSegmentationInput]]

#### Huggingface_hub.ImageSegmentationInput[[huggingface_hub.ImageSegmentationInput]]

```python
huggingface_hub.ImageSegmentationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.image_segmentation.ImageSegmentationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_segmentation.py#L29)

图像分割推理的输入

#### Huggingface_hub.ImageSegmentationOutputElement[[huggingface_hub.ImageSegmentationOutputElement]]

```python
huggingface_hub.ImageSegmentationOutputElement(label: str, mask: str, score: float | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_segmentation.py#L41)

图像分割任务的推理输出
预测掩模/段

#### Huggingface_hub.ImageSegmentationParameters[[huggingface_hub.ImageSegmentationParameters]]

```python
huggingface_hub.ImageSegmentationParameters(mask_threshold: float | None = None, overlap_mask_area_threshold: float | None = None, subtask: typing.Optional[ForwardRef('ImageSegmentationSubtask')] = None, threshold: float | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_segmentation.py#L15)

图像分割的附加推理参数

## image_text_to_image[[huggingface_hub.ImageTextToImageInput]]

#### Huggingface_hub.ImageTextToImageInput[[huggingface_hub.ImageTextToImageInput]]

```python
huggingface_hub.ImageTextToImageInput(inputs: str | None = None, parameters: huggingface_hub.inference._generated.types.image_text_to_image.ImageTextToImageParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_image.py#L48)

图像文本到图像推理的输入。输入（图像）或提示（参数中）
必须提供，或两者都提供。

#### Huggingface_hub.ImageTextToImageOutput[[huggingface_hub.ImageTextToImageOutput]]

```python
huggingface_hub.ImageTextToImageOutput(image: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_image.py#L63)图像文本到图像任务的推理输出

#### Huggingface_hub.ImageTextToImageParameters[[huggingface_hub.ImageTextToImageParameters]]

```python
huggingface_hub.ImageTextToImageParameters(guidance_scale: float | None = None, negative_prompt: str | None = None, num_inference_steps: int | None = None, prompt: str | None = None, seed: int | None = None, target_size: huggingface_hub.inference._generated.types.image_text_to_image.ImageTextToImageTargetSize | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_image.py#L22)

图像文本到图像的附加推理参数

#### Huggingface_hub.ImageTextToImageTargetSize[[huggingface_hub.ImageTextToImageTargetSize]]

```python
huggingface_hub.ImageTextToImageTargetSize(height: int, width: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_image.py#L12)

输出图像的大小（以像素为单位）。该参数仅部分支持
提供商和特定型号。当不支持时它将被忽略。

## image_text_to_video[[huggingface_hub.ImageTextToVideoInput]]

#### Huggingface_hub.ImageTextToVideoInput[[huggingface_hub.ImageTextToVideoInput]]

```python
huggingface_hub.ImageTextToVideoInput(inputs: str | None = None, parameters: huggingface_hub.inference._generated.types.image_text_to_video.ImageTextToVideoParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_video.py#L46)

图像文本到视频推理的输入。输入（图像）或提示（参数中）
必须提供，或两者都提供。

#### Huggingface_hub.ImageTextToVideoOutput[[huggingface_hub.ImageTextToVideoOutput]]

```python
huggingface_hub.ImageTextToVideoOutput(video: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_video.py#L61)

图像文本转视频任务的推理输出

#### Huggingface_hub.ImageTextToVideoParameters[[huggingface_hub.ImageTextToVideoParameters]]

```python
huggingface_hub.ImageTextToVideoParameters(guidance_scale: float | None = None, negative_prompt: str | None = None, num_frames: float | None = None, num_inference_steps: int | None = None, prompt: str | None = None, seed: int | None = None, target_size: huggingface_hub.inference._generated.types.image_text_to_video.ImageTextToVideoTargetSize | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_video.py#L20)

图像文本到视频的附加推理参数

#### Huggingface_hub.ImageTextToVideoTargetSize[[huggingface_hub.ImageTextToVideoTargetSize]]

```python
huggingface_hub.ImageTextToVideoTargetSize(height: int, width: int)
```[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_text_to_video.py#L12)

输出视频帧的像素大小。

## image_to_image[[huggingface_hub.ImageToImageInput]]

#### Huggingface_hub.ImageToImageInput[[huggingface_hub.ImageToImageInput]]

```python
huggingface_hub.ImageToImageInput(inputs: str, parameters: huggingface_hub.inference._generated.types.image_to_image.ImageToImageParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_image.py#L44)

图像到图像推理的输入

#### Huggingface_hub.ImageToImageOutput[[huggingface_hub.ImageToImageOutput]]

```python
huggingface_hub.ImageToImageOutput(image: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_image.py#L56)

图像到图像任务的推理输出

#### Huggingface_hub.ImageToImageParameters[[huggingface_hub.ImageToImageParameters]]

```python
huggingface_hub.ImageToImageParameters(guidance_scale: float | None = None, negative_prompt: str | None = None, num_inference_steps: int | None = None, prompt: str | None = None, target_size: huggingface_hub.inference._generated.types.image_to_image.ImageToImageTargetSize | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_image.py#L22)

图像到图像的附加推理参数

#### Huggingface_hub.ImageToImageTargetSize[[huggingface_hub.ImageToImageTargetSize]]

```python
huggingface_hub.ImageToImageTargetSize(height: int, width: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_image.py#L12)

输出图像的大小（以像素为单位）。该参数仅部分支持
提供商和特定型号。当不支持时它将被忽略。

## image_to_text[[huggingface_hub.ImageToTextGenerationParameters]]

#### Huggingface_hub.ImageToTextGenerationParameters[[huggingface_hub.ImageToTextGenerationParameters]]

```python
huggingface_hub.ImageToTextGenerationParameters(do_sample: bool | None = None, early_stopping: typing.Union[bool, ForwardRef('ImageToTextEarlyStoppingEnum'), NoneType] = None, epsilon_cutoff: float | None = None, eta_cutoff: float | None = None, max_length: int | None = None, max_new_tokens: int | None = None, min_length: int | None = None, min_new_tokens: int | None = None, num_beam_groups: int | None = None, num_beams: int | None = None, penalty_alpha: float | None = None, temperature: float | None = None, top_k: int | None = None, top_p: float | None = None, typical_p: float | None = None, use_cache: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_text.py#L15)

文本生成过程的参数化

#### Huggingface_hub.ImageToTextInput[[huggingface_hub.ImageToTextInput]]

```python
huggingface_hub.ImageToTextInput(inputs: typing.Any, parameters: huggingface_hub.inference._generated.types.image_to_text.ImageToTextParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_text.py#L85)

图像到文本推理的输入#### Huggingface_hub.ImageToTextOutput[[huggingface_hub.ImageToTextOutput]]

```python
huggingface_hub.ImageToTextOutput(generated_text: typing.Any, image_to_text_output_generated_text: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_text.py#L95)

图像到文本任务的推理输出

#### Huggingface_hub.ImageToTextParameters[[huggingface_hub.ImageToTextParameters]]

```python
huggingface_hub.ImageToTextParameters(generation_parameters: huggingface_hub.inference._generated.types.image_to_text.ImageToTextGenerationParameters | None = None, max_new_tokens: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_text.py#L75)

图像到文本的附加推理参数

## image_to_video[[huggingface_hub.ImageToVideoInput]]

#### Huggingface_hub.ImageToVideoInput[[huggingface_hub.ImageToVideoInput]]

```python
huggingface_hub.ImageToVideoInput(inputs: str, parameters: huggingface_hub.inference._generated.types.image_to_video.ImageToVideoParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_video.py#L44)

图像到视频推理的输入

#### Huggingface_hub.ImageToVideoOutput[[huggingface_hub.ImageToVideoOutput]]

```python
huggingface_hub.ImageToVideoOutput(video: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_video.py#L56)

图像到视频任务的推理输出

#### Huggingface_hub.ImageToVideoParameters[[huggingface_hub.ImageToVideoParameters]]

```python
huggingface_hub.ImageToVideoParameters(guidance_scale: float | None = None, negative_prompt: str | None = None, num_frames: float | None = None, num_inference_steps: int | None = None, prompt: str | None = None, seed: int | None = None, target_size: huggingface_hub.inference._generated.types.image_to_video.ImageToVideoTargetSize | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_video.py#L20)

图像到视频的附加推理参数

#### Huggingface_hub.ImageToVideoTargetSize[[huggingface_hub.ImageToVideoTargetSize]]

```python
huggingface_hub.ImageToVideoTargetSize(height: int, width: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/image_to_video.py#L12)

输出视频帧的像素大小。

## object_detection[[huggingface_hub.ObjectDetectionBoundingBox]]

#### Huggingface_hub.ObjectDetectionBoundingBox[[huggingface_hub.ObjectDetectionBoundingBox]]

```python
huggingface_hub.ObjectDetectionBoundingBox(xmax: int, xmin: int, ymax: int, ymin: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/object_detection.py#L30)

预测的边界框。坐标相对于输入的左上角
图像。#### Huggingface_hub.ObjectDetectionInput[[huggingface_hub.ObjectDetectionInput]]

```python
huggingface_hub.ObjectDetectionInput(inputs: str, parameters: huggingface_hub.inference._generated.types.object_detection.ObjectDetectionParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/object_detection.py#L18)

对象检测推理的输入

#### Huggingface_hub.ObjectDetectionOutputElement[[huggingface_hub.ObjectDetectionOutputElement]]

```python
huggingface_hub.ObjectDetectionOutputElement(box: ObjectDetectionBoundingBox, label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/object_detection.py#L46)

对象检测任务的推理输出

#### Huggingface_hub.ObjectDetectionParameters[[huggingface_hub.ObjectDetectionParameters]]

```python
huggingface_hub.ObjectDetectionParameters(threshold: float | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/object_detection.py#L10)

用于对象检测的附加推理参数

## Question_answering[[huggingface_hub.QuestionAnsweringInput]]

#### Huggingface_hub.QuestionAnsweringInput[[huggingface_hub.QuestionAnsweringInput]]

```python
huggingface_hub.QuestionAnsweringInput(inputs: QuestionAnsweringInputData, parameters: huggingface_hub.inference._generated.types.question_answering.QuestionAnsweringParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/question_answering.py#L52)

问答推理的输入

#### Huggingface_hub.QuestionAnsweringInputData[[huggingface_hub.QuestionAnsweringInputData]]

```python
huggingface_hub.QuestionAnsweringInputData(context: str, question: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/question_answering.py#L10)

一对（上下文、问题）要回答

#### Huggingface_hub.QuestionAnsweringOutputElement[[huggingface_hub.QuestionAnsweringOutputElement]]

```python
huggingface_hub.QuestionAnsweringOutputElement(answer: str, end: int, score: float, start: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/question_answering.py#L62)

问答任务的推理输出

#### Huggingface_hub.QuestionAnsweringParameters[[huggingface_hub.QuestionAnsweringParameters]]

```python
huggingface_hub.QuestionAnsweringParameters(align_to_words: bool | None = None, doc_stride: int | None = None, handle_impossible_answer: bool | None = None, max_answer_len: int | None = None, max_question_len: int | None = None, max_seq_len: int | None = None, top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/question_answering.py#L20)

用于问答的附加推理参数## 句子相似度[[huggingface_hub.SentenceSimilarityInput]]

#### Huggingface_hub.SentenceSimilarityInput[[huggingface_hub.SentenceSimilarityInput]]

```python
huggingface_hub.SentenceSimilarityInput(inputs: SentenceSimilarityInputData, parameters: dict[str, typing.Any] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/sentence_similarity.py#L22)

句子相似度推断的输入

#### Huggingface_hub.SentenceSimilarityInputData[[huggingface_hub.SentenceSimilarityInputData]]

```python
huggingface_hub.SentenceSimilarityInputData(sentences: list[str], source_sentence: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/sentence_similarity.py#L12)

## 总结[[huggingface_hub.SummarizationInput]]

#### Huggingface_hub.SummarizationInput[[huggingface_hub.SummarizationInput]]

```python
huggingface_hub.SummarizationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.summarization.SummarizationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/summarization.py#L27)

汇总推理的输入

#### Huggingface_hub.SummarizationOutput[[huggingface_hub.SummarizationOutput]]

```python
huggingface_hub.SummarizationOutput(summary_text: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/summarization.py#L37)

总结任务的推理输出

#### Huggingface_hub.SummarizationParameters[[huggingface_hub.SummarizationParameters]]

```python
huggingface_hub.SummarizationParameters(clean_up_tokenization_spaces: bool | None = None, generate_parameters: dict[str, typing.Any] | None = None, truncation: typing.Optional[ForwardRef('SummarizationTruncationStrategy')] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/summarization.py#L15)

用于总结的附加推理参数。

## table_question_answering[[huggingface_hub.TableQuestionAnsweringInput]]

#### Huggingface_hub.TableQuestionAnsweringInput[[huggingface_hub.TableQuestionAnsweringInput]]

```python
huggingface_hub.TableQuestionAnsweringInput(inputs: TableQuestionAnsweringInputData, parameters: huggingface_hub.inference._generated.types.table_question_answering.TableQuestionAnsweringParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/table_question_answering.py#L40)

表问答推理的输入

#### Huggingface_hub.TableQuestionAnsweringInputData[[huggingface_hub.TableQuestionAnsweringInputData]]

```python
huggingface_hub.TableQuestionAnsweringInputData(question: str, table: dict[str, list[str]])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/table_question_answering.py#L12)一对（表格、问题）要回答

#### Huggingface_hub.TableQuestionAnsweringOutputElement[[huggingface_hub.TableQuestionAnsweringOutputElement]]

```python
huggingface_hub.TableQuestionAnsweringOutputElement(answer: str, cells: list[str], coordinates: list[list[int]], aggregator: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/table_question_answering.py#L50)

表问答任务的推理输出

#### Huggingface_hub.TableQuestionAnsweringParameters[[huggingface_hub.TableQuestionAnsweringParameters]]

```python
huggingface_hub.TableQuestionAnsweringParameters(padding: typing.Optional[ForwardRef('Padding')] = None, sequential: bool | None = None, truncation: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/table_question_answering.py#L25)

表问答的附加推理参数

## text2text_ Generation[[huggingface_hub.Text2TextGenerationInput]]

#### Huggingface_hub.Text2TextGenerationInput[[huggingface_hub.Text2TextGenerationInput]]

```python
huggingface_hub.Text2TextGenerationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text2text_generation.Text2TextGenerationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text2text_generation.py#L27)

Text2text 生成推理的输入

#### Huggingface_hub.Text2TextGenerationOutput[[huggingface_hub.Text2TextGenerationOutput]]

```python
huggingface_hub.Text2TextGenerationOutput(generated_text: typing.Any, text2_text_generation_output_generated_text: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text2text_generation.py#L37)

Text2text Generation 任务的推理输出

#### Huggingface_hub.Text2TextGenerationParameters[[huggingface_hub.Text2TextGenerationParameters]]

```python
huggingface_hub.Text2TextGenerationParameters(clean_up_tokenization_spaces: bool | None = None, generate_parameters: dict[str, typing.Any] | None = None, truncation: typing.Optional[ForwardRef('Text2TextGenerationTruncationStrategy')] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text2text_generation.py#L15)

Text2text 生成的附加推理参数

## 文本分类[[huggingface_hub.TextClassificationInput]]

#### Huggingface_hub.TextClassificationInput[[huggingface_hub.TextClassificationInput]]

```python
huggingface_hub.TextClassificationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text_classification.TextClassificationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_classification.py#L25)

文本分类推理的输入#### Huggingface_hub.TextClassificationOutputElement[[huggingface_hub.TextClassificationOutputElement]]

```python
huggingface_hub.TextClassificationOutputElement(label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_classification.py#L35)

文本分类任务的推理输出

#### Huggingface_hub.TextClassificationParameters[[huggingface_hub.TextClassificationParameters]]

```python
huggingface_hub.TextClassificationParameters(function_to_apply: typing.Optional[ForwardRef('TextClassificationOutputTransform')] = None, top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_classification.py#L15)

文本分类的附加推理参数

## text_ Generation[[huggingface_hub.TextGenerationInput]]

#### Huggingface_hub.TextGenerationInput[[huggingface_hub.TextGenerationInput]]

```python
huggingface_hub.TextGenerationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text_generation.TextGenerationInputGenerateParameters | None = None, stream: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L76)

文本生成输入。
根据 TGI 规范自动生成。
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tgi-import.ts。

#### Huggingface_hub.TextGenerationInputGenerateParameters[[huggingface_hub.TextGenerationInputGenerateParameters]]

```python
huggingface_hub.TextGenerationInputGenerateParameters(adapter_id: str | None = None, best_of: int | None = None, decoder_input_details: bool | None = None, details: bool | None = None, do_sample: bool | None = None, frequency_penalty: float | None = None, grammar: huggingface_hub.inference._generated.types.text_generation.TextGenerationInputGrammarType | None = None, max_new_tokens: int | None = None, repetition_penalty: float | None = None, return_full_text: bool | None = None, seed: int | None = None, stop: list[str] | None = None, temperature: float | None = None, top_k: int | None = None, top_n_tokens: int | None = None, top_p: float | None = None, truncate: int | None = None, typical_p: float | None = None, watermark: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L25)

#### Huggingface_hub.TextGenerationInputGrammarType[[huggingface_hub.TextGenerationInputGrammarType]]

```python
huggingface_hub.TextGenerationInputGrammarType(type: TypeEnum, value: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L15)

#### Huggingface_hub.TextGenerationOutput[[huggingface_hub.TextGenerationOutput]]

```python
huggingface_hub.TextGenerationOutput(generated_text: str, details: huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputDetails | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L129)文本生成输出。
根据 TGI 规范自动生成。
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tgi-import.ts。

#### Huggingface_hub.TextGenerationOutputBestOfSequence[[huggingface_hub.TextGenerationOutputBestOfSequence]]

```python
huggingface_hub.TextGenerationOutputBestOfSequence(finish_reason: TextGenerationOutputFinishReason, generated_text: str, generated_tokens: int, prefill: list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputPrefillToken], tokens: list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputToken], seed: int | None = None, top_tokens: list[list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputToken]] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L107)

#### Huggingface_hub.TextGenerationOutputDetails[[huggingface_hub.TextGenerationOutputDetails]]

```python
huggingface_hub.TextGenerationOutputDetails(finish_reason: TextGenerationOutputFinishReason, generated_tokens: int, prefill: list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputPrefillToken], tokens: list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputToken], best_of_sequences: list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputBestOfSequence] | None = None, seed: int | None = None, top_tokens: list[list[huggingface_hub.inference._generated.types.text_generation.TextGenerationOutputToken]] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L118)

#### Huggingface_hub.TextGenerationOutputPrefillToken[[huggingface_hub.TextGenerationOutputPrefillToken]]

```python
huggingface_hub.TextGenerationOutputPrefillToken(id: int, logprob: float, text: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L92)

#### Huggingface_hub.TextGenerationOutputToken[[huggingface_hub.TextGenerationOutputToken]]

```python
huggingface_hub.TextGenerationOutputToken(id: int, logprob: float, special: bool, text: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L99)

#### Huggingface_hub.TextGenerationStreamOutput[[huggingface_hub.TextGenerationStreamOutput]]

```python
huggingface_hub.TextGenerationStreamOutput(index: int, token: REDACTED, details: huggingface_hub.inference._generated.types.text_generation.TextGenerationStreamOutputStreamDetails | None = None, generated_text: str | None = None, top_tokens: list[huggingface_hub.inference._generated.types.text_generation.TextGenerationStreamOutputToken] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L157)

文本生成流输出。
根据 TGI 规范自动生成。
欲了解更多详情，请查看
https://github.com/huggingface/huggingface.js/blob/main/packages/tasks/scripts/inference-tgi-import.ts。

#### Huggingface_hub.TextGenerationStreamOutputStreamDetails[[huggingface_hub.TextGenerationStreamOutputStreamDetails]]

```python
huggingface_hub.TextGenerationStreamOutputStreamDetails(finish_reason: TextGenerationOutputFinishReason, generated_tokens: int, input_length: int, seed: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L141)#### Huggingface_hub.TextGenerationStreamOutputToken[[huggingface_hub.TextGenerationStreamOutputToken]]

```python
huggingface_hub.TextGenerationStreamOutputToken(id: int, logprob: float, special: bool, text: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_generation.py#L149)

## text_to_audio[[huggingface_hub.TextToAudioGenerationParameters]]

#### Huggingface_hub.TextToAudioGenerationParameters[[huggingface_hub.TextToAudioGenerationParameters]]

```python
huggingface_hub.TextToAudioGenerationParameters(do_sample: bool | None = None, early_stopping: typing.Union[bool, ForwardRef('TextToAudioEarlyStoppingEnum'), NoneType] = None, epsilon_cutoff: float | None = None, eta_cutoff: float | None = None, max_length: int | None = None, max_new_tokens: int | None = None, min_length: int | None = None, min_new_tokens: int | None = None, num_beam_groups: int | None = None, num_beams: int | None = None, penalty_alpha: float | None = None, temperature: float | None = None, top_k: int | None = None, top_p: float | None = None, typical_p: float | None = None, use_cache: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_audio.py#L15)

文本生成过程的参数化

#### Huggingface_hub.TextToAudioInput[[huggingface_hub.TextToAudioInput]]

```python
huggingface_hub.TextToAudioInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text_to_audio.TextToAudioParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_audio.py#L83)

文本到音频推理的输入

#### Huggingface_hub.TextToAudioOutput[[huggingface_hub.TextToAudioOutput]]

```python
huggingface_hub.TextToAudioOutput(audio: typing.Any, sampling_rate: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_audio.py#L93)

文本转音频任务的推理输出

#### Huggingface_hub.TextToAudioParameters[[huggingface_hub.TextToAudioParameters]]

```python
huggingface_hub.TextToAudioParameters(generation_parameters: huggingface_hub.inference._generated.types.text_to_audio.TextToAudioGenerationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_audio.py#L75)

文本转音频的附加推理参数

## 文本到图像[[huggingface_hub.TextToImageInput]]

#### Huggingface_hub.TextToImageInput[[huggingface_hub.TextToImageInput]]

```python
huggingface_hub.TextToImageInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text_to_image.TextToImageParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_image.py#L36)

文本到图像推理的输入

#### Huggingface_hub.TextToImageOutput[[huggingface_hub.TextToImageOutput]]

```python
huggingface_hub.TextToImageOutput(image: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_image.py#L46)

文本到图像任务的推理输出

#### Huggingface_hub.TextToImageParameters[[huggingface_hub.TextToImageParameters]]

```python
huggingface_hub.TextToImageParameters(guidance_scale: float | None = None, height: int | None = None, negative_prompt: str | None = None, num_inference_steps: int | None = None, scheduler: str | None = None, seed: int | None = None, width: int | None = None)
```[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_image.py#L12)

文本到图像的附加推理参数

## text_to_speech[[huggingface_hub.TextToSpeechGenerationParameters]]

#### Huggingface_hub.TextToSpeechGenerationParameters[[huggingface_hub.TextToSpeechGenerationParameters]]

```python
huggingface_hub.TextToSpeechGenerationParameters(do_sample: bool | None = None, early_stopping: typing.Union[bool, ForwardRef('TextToSpeechEarlyStoppingEnum'), NoneType] = None, epsilon_cutoff: float | None = None, eta_cutoff: float | None = None, max_length: int | None = None, max_new_tokens: int | None = None, min_length: int | None = None, min_new_tokens: int | None = None, num_beam_groups: int | None = None, num_beams: int | None = None, penalty_alpha: float | None = None, temperature: float | None = None, top_k: int | None = None, top_p: float | None = None, typical_p: float | None = None, use_cache: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_speech.py#L15)

文本生成过程的参数化

#### Huggingface_hub.TextToSpeechInput[[huggingface_hub.TextToSpeechInput]]

```python
huggingface_hub.TextToSpeechInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text_to_speech.TextToSpeechParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_speech.py#L83)

文本转语音推理的输入

#### Huggingface_hub.TextToSpeechOutput[[huggingface_hub.TextToSpeechOutput]]

```python
huggingface_hub.TextToSpeechOutput(audio: typing.Any, sampling_rate: float | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_speech.py#L93)

文本转语音任务的推理输出

#### Huggingface_hub.TextToSpeechParameters[[huggingface_hub.TextToSpeechParameters]]

```python
huggingface_hub.TextToSpeechParameters(generation_parameters: huggingface_hub.inference._generated.types.text_to_speech.TextToSpeechGenerationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_speech.py#L75)

文本转语音的附加推理参数

## 文本到视频[[huggingface_hub.TextToVideoInput]]

#### Huggingface_hub.TextToVideoInput[[huggingface_hub.TextToVideoInput]]

```python
huggingface_hub.TextToVideoInput(inputs: str, parameters: huggingface_hub.inference._generated.types.text_to_video.TextToVideoParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_video.py#L32)

文本到视频推理的输入

#### Huggingface_hub.TextToVideoOutput[[huggingface_hub.TextToVideoOutput]]

```python
huggingface_hub.TextToVideoOutput(video: typing.Any)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_video.py#L42)

文本转视频任务的推理输出

#### Huggingface_hub.TextToVideoParameters[[huggingface_hub.TextToVideoParameters]]

```python
huggingface_hub.TextToVideoParameters(guidance_scale: float | None = None, negative_prompt: list[str] | None = None, num_frames: float | None = None, num_inference_steps: int | None = None, seed: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/text_to_video.py#L12)文本转视频的附加推理参数

## token_classification[[huggingface_hub.TokenClassificationInput]]

#### Huggingface_hub.TokenClassificationInput[[huggingface_hub.TokenClassificationInput]]

```python
huggingface_hub.TokenClassificationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.token_classification.TokenClassificationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/token_classification.py#L27)

令牌分类推理的输入

#### Huggingface_hub.TokenClassificationOutputElement[[huggingface_hub.TokenClassificationOutputElement]]

```python
huggingface_hub.TokenClassificationOutputElement(end: int, score: float, start: int, word: str, entity: str | None = None, entity_group: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/token_classification.py#L37)

令牌分类任务的推理输出

#### Huggingface_hub.TokenClassificationParameters[[huggingface_hub.TokenClassificationParameters]]

```python
huggingface_hub.TokenClassificationParameters(aggregation_strategy: typing.Optional[ForwardRef('TokenClassificationAggregationStrategy')] = None, ignore_labels: list[str] | None = None, stride: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/token_classification.py#L15)

令牌分类的附加推理参数

## 翻译[[huggingface_hub.TranslationInput]]

#### Huggingface_hub.TranslationInput[[huggingface_hub.TranslationInput]]

```python
huggingface_hub.TranslationInput(inputs: str, parameters: huggingface_hub.inference._generated.types.translation.TranslationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/translation.py#L35)

翻译推理的输入

#### Huggingface_hub.TranslationOutput[[huggingface_hub.TranslationOutput]]

```python
huggingface_hub.TranslationOutput(translation_text: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/translation.py#L45)

翻译任务的推理输出

#### Huggingface_hub.TranslationParameters[[huggingface_hub.TranslationParameters]]

```python
huggingface_hub.TranslationParameters(clean_up_tokenization_spaces: bool | None = None, generate_parameters: dict[str, typing.Any] | None = None, src_lang: str | None = None, tgt_lang: str | None = None, truncation: typing.Optional[ForwardRef('TranslationTruncationStrategy')] = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/translation.py#L15)

翻译的附加推理参数

## video_classification[[huggingface_hub.VideoClassificationInput]]#### Huggingface_hub.VideoClassificationInput[[huggingface_hub.VideoClassificationInput]]

```python
huggingface_hub.VideoClassificationInput(inputs: typing.Any, parameters: huggingface_hub.inference._generated.types.video_classification.VideoClassificationParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/video_classification.py#L29)

视频分类推理的输入

#### Huggingface_hub.VideoClassificationOutputElement[[huggingface_hub.VideoClassificationOutputElement]]

```python
huggingface_hub.VideoClassificationOutputElement(label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/video_classification.py#L39)

视频分类任务的推理输出

#### Huggingface_hub.VideoClassificationParameters[[huggingface_hub.VideoClassificationParameters]]

```python
huggingface_hub.VideoClassificationParameters(frame_sampling_rate: int | None = None, function_to_apply: typing.Optional[ForwardRef('VideoClassificationOutputTransform')] = None, num_frames: int | None = None, top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/video_classification.py#L15)

视频分类的附加推理参数

## Visual_question_answering[[huggingface_hub.VisualQuestionAnsweringInput]]

#### Huggingface_hub.VisualQuestionAnsweringInput[[huggingface_hub.VisualQuestionAnsweringInput]]

```python
huggingface_hub.VisualQuestionAnsweringInput(inputs: VisualQuestionAnsweringInputData, parameters: huggingface_hub.inference._generated.types.visual_question_answering.VisualQuestionAnsweringParameters | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/visual_question_answering.py#L33)

视觉问答推理的输入

#### Huggingface_hub.VisualQuestionAnsweringInputData[[huggingface_hub.VisualQuestionAnsweringInputData]]

```python
huggingface_hub.VisualQuestionAnsweringInputData(image: typing.Any, question: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/visual_question_answering.py#L12)

一对（图像、问题）要回答

#### Huggingface_hub.VisualQuestionAnsweringOutputElement[[huggingface_hub.VisualQuestionAnsweringOutputElement]]

```python
huggingface_hub.VisualQuestionAnsweringOutputElement(score: float, answer: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/visual_question_answering.py#L43)

视觉问答任务的推理输出#### Huggingface_hub.VisualQuestionAnsweringParameters[[huggingface_hub.VisualQuestionAnsweringParameters]]

```python
huggingface_hub.VisualQuestionAnsweringParameters(top_k: int | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/visual_question_answering.py#L22)

视觉问答的附加推理参数

## Zero_shot_classification[[huggingface_hub.ZeroShotClassificationInput]]

#### Huggingface_hub.ZeroShotClassificationInput[[huggingface_hub.ZeroShotClassificationInput]]

```python
huggingface_hub.ZeroShotClassificationInput(inputs: str, parameters: ZeroShotClassificationParameters)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_classification.py#L27)

零样本分类推理的输入

#### Huggingface_hub.ZeroShotClassificationOutputElement[[huggingface_hub.ZeroShotClassificationOutputElement]]

```python
huggingface_hub.ZeroShotClassificationOutputElement(label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_classification.py#L37)

零样本分类任务的推理输出

#### Huggingface_hub.ZeroShotClassificationParameters[[huggingface_hub.ZeroShotClassificationParameters]]

```python
huggingface_hub.ZeroShotClassificationParameters(candidate_labels: list[str], hypothesis_template: str | None = None, multi_label: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_classification.py#L10)

零样本分类的附加推理参数

## Zero_shot_image_classification[[huggingface_hub.ZeroShotImageClassificationInput]]

#### Huggingface_hub.ZeroShotImageClassificationInput[[huggingface_hub.ZeroShotImageClassificationInput]]

```python
huggingface_hub.ZeroShotImageClassificationInput(inputs: str, parameters: ZeroShotImageClassificationParameters)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_image_classification.py#L22)

零镜头图像分类推理的输入

#### Huggingface_hub.ZeroShotImageClassificationOutputElement[[huggingface_hub.ZeroShotImageClassificationOutputElement]]

```python
huggingface_hub.ZeroShotImageClassificationOutputElement(label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_image_classification.py#L32)零样本图像分类任务的推理输出

#### Huggingface_hub.ZeroShotImageClassificationParameters[[huggingface_hub.ZeroShotImageClassificationParameters]]

```python
huggingface_hub.ZeroShotImageClassificationParameters(candidate_labels: list[str], hypothesis_template: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_image_classification.py#L10)

零样本图像分类的附加推理参数

## Zero_shot_object_detection[[huggingface_hub.ZeroShotObjectDetectionBoundingBox]]

#### Huggingface_hub.ZeroShotObjectDetectionBoundingBox[[huggingface_hub.ZeroShotObjectDetectionBoundingBox]]

```python
huggingface_hub.ZeroShotObjectDetectionBoundingBox(xmax: int, xmin: int, ymax: int, ymin: int)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_object_detection.py#L28)

预测的边界框。坐标相对于输入的左上角
图像。

#### Huggingface_hub.ZeroShotObjectDetectionInput[[huggingface_hub.ZeroShotObjectDetectionInput]]

```python
huggingface_hub.ZeroShotObjectDetectionInput(inputs: str, parameters: ZeroShotObjectDetectionParameters)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_object_detection.py#L18)

零射击对象检测推理的输入

#### Huggingface_hub.ZeroShotObjectDetectionOutputElement[[huggingface_hub.ZeroShotObjectDetectionOutputElement]]

```python
huggingface_hub.ZeroShotObjectDetectionOutputElement(box: ZeroShotObjectDetectionBoundingBox, label: str, score: float)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_object_detection.py#L40)

零射击目标检测任务的推理输出

#### Huggingface_hub.ZeroShotObjectDetectionParameters[[huggingface_hub.ZeroShotObjectDetectionParameters]]

```python
huggingface_hub.ZeroShotObjectDetectionParameters(candidate_labels: list[str])
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/inference/_generated/types/zero_shot_object_detection.py#L10)

用于零射击物体检测的附加推理参数### 推理客户端
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/inference_client.md