<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 数据实用程序

## is_conversational[[trl.is_conversational]]

#### trl.is_conversational[[trl.is_conversational]]

```python
trl.is_conversational(example: dict[str, typing.Any])
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/data_utils.py#L126)

**参数：**

示例 (`dict[str, Any]`)：数据集的单个数据条目。根据数据集类型，该示例可以具有不同的键。

**返回：** `bool`

如果数据是会话格式，则为`True`，否则为`False`。

检查示例是否采用对话格式。

示例：

```python
>>> example = {"prompt": [{"role": "user", "content": "What color is the sky?"}]}
>>> is_conversational(example)
True

>>> example = {"prompt": "The sky is"}
>>> is_conversational(example)
False
```

## Maybe_convert_to_chatml[[trl.maybe_convert_to_chatml]]

#### trl.maybe_convert_to_chatml[[trl.maybe_convert_to_chatml]]

```python
trl.maybe_convert_to_chatml(example: dict[str, list])
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/data_utils.py#L967)

**参数：**

示例 (`dict[str, list]`)：包含消息列表的单个数据条目。

**返回：** `dict[str, list]`

示例重新格式化为 ChatML 样式。

将包含字段 `from` 和 `value` 的对话数据集转换为 ChatML 格式。

此函数修改对话数据以符合 OpenAI 的 ChatML 格式：
- 将消息字典中的键 `"from"` 替换为 `"role"`。
- 将消息字典中的键 `"value"` 替换为 `"content"`。
- 将 `"conversations"` 重命名为 `"messages"` 以与 ChatML 保持一致。

示例：
```python
>>> from trl import maybe_convert_to_chatml

>>> example = {
...     "conversations": [
...         {"from": "user", "value": "What color is the sky?"},
...         {"from": "assistant", "value": "It is blue."},
...     ]
... }
>>> maybe_convert_to_chatml(example)
{'messages': [{'role': 'user', 'content': 'What color is the sky?'},
              {'role': 'assistant', 'content': 'It is blue.'}]}
```

## extract_prompt[[trl.extract_prompt]]

#### trl.extract_prompt[[trl.extract_prompt]]

```python
trl.extract_prompt(example: dict[str, collections.abc.Sequence])
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/data_utils.py#L548)

**参数：**示例 (`dict[str, list]`)：表示偏好数据集中单个数据条目的字典。它必须包含键 `"chosen"` 和 `"rejected"`，其中每个值都是会话值或标准值 (`str`)。

**返回：** `dict[str, list]`

字典包含：
- `"prompt"`：“选择”和“拒绝”补全之间的最长公共前缀。
- `"chosen"`：“选择”完成的剩余部分，已删除提示。
- `"rejected"`：“拒绝”完成的剩余部分，并删除提示。

从首选项数据示例中提取共享提示，其中提示隐含在所选和
拒绝完成。

该函数识别“选择的”和“选择的”之间对话轮次的最长公共序列（前缀）
“拒绝”完成并将其提取为提示。然后它会从相应的“选择”中删除此提示
并“拒绝”完成。

示例：

```python
>>> example = {
...     "chosen": [
...         {"role": "user", "content": "What color is the sky?"},
...         {"role": "assistant", "content": "It is blue."},
...     ],
...     "rejected": [
...         {"role": "user", "content": "What color is the sky?"},
...         {"role": "assistant", "content": "It is green."},
...     ],
... }
>>> extract_prompt(example)
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
 'chosen': [{'role': 'assistant', 'content': 'It is blue.'}],
 'rejected': [{'role': 'assistant', 'content': 'It is green.'}]}
```

或者，使用 [Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 的 `map` 方法：

```python
>>> from trl import extract_prompt
>>> from datasets import Dataset

>>> dataset_dict = {
...     "chosen": [
...         [
...             {"role": "user", "content": "What color is the sky?"},
...             {"role": "assistant", "content": "It is blue."},
...         ],
...         [
...             {"role": "user", "content": "Where is the sun?"},
...             {"role": "assistant", "content": "In the sky."},
...         ],
...     ],
...     "rejected": [
...         [
...             {"role": "user", "content": "What color is the sky?"},
...             {"role": "assistant", "content": "It is green."},
...         ],
...         [
...             {"role": "user", "content": "Where is the sun?"},
...             {"role": "assistant", "content": "In the sea."},
...         ],
...     ],
... }
>>> dataset = Dataset.from_dict(dataset_dict)
>>> dataset = dataset.map(extract_prompt)
>>> dataset[0]
{'prompt': [{'role': 'user', 'content': 'What color is the sky?'}],
 'chosen': [{'role': 'assistant', 'content': 'It is blue.'}],
 'rejected': [{'role': 'assistant', 'content': 'It is green.'}]}
```

## 取消配对偏好数据集[[trl.取消配对偏好数据集]]

#### trl.unpair_preference_dataset[[trl.unpair_preference_dataset]]

```python
trl.unpair_preference_dataset(dataset: typing.Union[~DatasetType, ~IterableDatasetType], **map_kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/data_utils.py#L445)

**参数：**数据集（[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset)或[DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)或[IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset)或[IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)）：要取消配对的首选数据集。数据集必须包含列 `"chosen"`、`"rejected"` 以及可选的 `"prompt"`。

- ****map_kwargs** （`dict`，*可选*）：在取消首选项配对时传递给数据集的映射方法的附加关键字参数。

**退货：**

[Dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset) 或 [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict) 或 [IterableDataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDataset) 或
[IterableDatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.IterableDatasetDict)：
未配对的偏好数据集。

取消配对首选项数据集。

输出包含 `"prompt"`、`"completion"` 和 `"label"` 以及任何额外的列，这些列对于每个列都是重复的
选择和拒绝的行。

示例：

```python
>>> from datasets import Dataset

>>> dataset_dict = {
...     "prompt": ["The sky is", "The sun is"],
...     "chosen": [" blue.", "in the sky."],
...     "rejected": [" green.", " in the sea."],
... }
>>> dataset = Dataset.from_dict(dataset_dict)
>>> dataset = unpair_preference_dataset(dataset)
>>> dataset
Dataset({
    features: ['prompt', 'completion', 'label'],
    num_rows: 4
})

>>> dataset[0]
{'prompt': 'The sky is', 'completion': ' blue.', 'label': True}
```

### 脚本实用程序
https://huggingface.co/docs/trl/v1.20.0/script_utils.md

# 脚本实用程序

## ScriptArguments[[trl.ScriptArguments]]

#### trl.ScriptArguments[[trl.ScriptArguments]]

```python
trl.ScriptArguments(dataset_name: str | None = None, dataset_config: str | None = None, dataset_train_split: str = 'train', dataset_test_split: str = 'test', dataset_streaming: bool = False, ignore_bias_buffers: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L146)

**参数：**

dataset_name (`str`, *可选*) ：要加载的数据集的路径或名称。如果提供了`datasets`，则会被忽略。

dataset_config (`str`, *可选*) ：数据集配置名称。对应于 [load_dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset) 函数的 `name` 参数。如果提供了`datasets`，则会被忽略。

dataset_train_split（`str`，*可选*，默认为`"train"`）：用于训练的数据集拆分。如果提供了`datasets`，则会被忽略。dataset_test_split（`str`，*可选*，默认为`"test"`）：用于评估的数据集拆分。如果提供了`datasets`，则会被忽略。

dataset_streaming (`bool`, *可选*, 默认为`False`) : 是否流式传输数据集。如果为 True，则数据集将以流模式加载。如果提供了`datasets`，则会被忽略。

ignore_bias_buffers（`bool`，*可选*，默认为`False`）：分布式训练的调试参数。修复了 LM 偏置/掩码缓冲区的 DDP 问题 - 标量类型无效、就地操作。请参阅 https://github.com/huggingface/transformers/issues/22482#issuecomment-1595790992。

所有脚本共有的参数。

## TrlParser[[trl.TrlParser]]

#### trl.TrlParser[[trl.TrlParser]]

```python
trl.TrlParser(dataclass_types: typing.Union[trl.scripts._hf_argparser.DataClassType, collections.abc.Iterable[trl.scripts._hf_argparser.DataClassType], NoneType] = None, **kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L234)

**参数：**

dataclass_types (`DataClassType | Iterable[DataClassType]`, *可选*) ：用于参数解析的数据类类型。

- ****kwargs** ：传递给 [transformers.HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser) 构造函数的附加关键字参数。

[transformers.HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser) 的子类，设计用于解析具有数据类支持的命令行参数
配置，同时还支持配置文件加载和环境变量管理。

示例：

```yaml
# config.yaml
env:
    VAR1: value1
arg1: 23
```

```python
# main.py
import os
from dataclasses import dataclass
from trl import TrlParser


@dataclass
class MyArguments:
    arg1: int
    arg2: str = "alpha"


parser = TrlParser(dataclass_types=[MyArguments])
training_args = parser.parse_args_and_config()

print(training_args, os.environ.get("VAR1"))
```

```bash
$ python main.py --config config.yaml
(MyArguments(arg1=23, arg2='alpha'),) value1

$ python main.py --arg1 5 --arg2 beta
(MyArguments(arg1=5, arg2='beta'),) None
```

#### parse_args_and_config[[trl.TrlParser.parse_args_and_config]]```python
parse_args_and_config(args: collections.abc.Iterable[str] | None = None, return_remaining_strings: bool = False, fail_with_unknown_args: bool = True, separate_remaining_strings: bool = False)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L303)

将命令行参数和配置文件解析为指定数据类类型的实例。

该方法包装[transformers.HfArgumentParser.parse_args_into_dataclasses](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser.parse_args_into_dataclasses)并解析配置文件
用 `--config` 标志指定。配置文件（YAML 格式）提供了替换
数据类中的默认值。命令行参数可以覆盖配置文件设置的值。的
方法还设置配置文件的 `env` 字段中指定的任何环境变量。

#### parse_args_into_dataclasses[[trl.TrlParser.parse_args_into_dataclasses]]

```python
parse_args_into_dataclasses(args = None, return_remaining_strings = False, look_for_args_file = True, args_filename = None, args_file_flag = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/_hf_argparser.py#L298)

**参数：**

args ：要解析的字符串列表。默认值取自 sys.argv。 （与 argparse.ArgumentParser 相同）

return_remaining_strings ：如果为 true，还返回剩余参数字符串的列表。

Look_for_args_file ：如果为 true，将查找与此进程的入口点脚本具有相同基本名称的“.args”文件，并将其潜在内容附加到命令行参数中。

args_filename ：如果不是 None，将使用此文件而不是上一个参数中指定的“.args”文件。args_file_flag ：如果不是 None，将在使用此标志指定的命令行参数中查找文件。该标志可以多次指定，优先级由顺序决定（最后一个获胜）。

**返回：** `Tuple consisting of`

- 数据类实例的顺序与传递给initializer.abspath的顺序相同
- 如果适用，将更多（非数据类支持的）参数添加到解析器的附加命名空间
  初始化后。
- 剩余参数字符串的潜在列表。 （与 argparse.ArgumentParser.parse_known_args 相同）

将命令行参数解析为指定数据类类型的实例。

这依赖于argparse的`ArgumentParser.parse_known_args`。请参阅以下位置的文档：
docs.python.org/3/library/argparse.html#argparse.ArgumentParser.parse_args

#### set_defaults_with_config[[trl.TrlParser.set_defaults_with_config]]

```python
set_defaults_with_config(**kwargs)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L361)

使用通过关键字参数提供的默认值覆盖解析器的默认值，包括子解析器的默认值。

如果以前需要，任何具有更新默认值的参数也将被标记为不需要。

返回解析器未使用的字符串列表。

## get_dataset[[trl.get_dataset]]

#### trl.get_dataset[[trl.get_dataset]]

```python
trl.get_dataset(mixture_config: DatasetMixtureConfig)
```[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L414)

**参数：**

mix_config ([DatasetMixtureConfig](/docs/trl/v1.20.0/en/script_utils#trl.DatasetMixtureConfig)) ：包含数据集配置的脚本参数。

**返回：** [DatasetDict](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.DatasetDict)

来自混合配置的组合数据集，如果 `test_split_size` 为，则可选择训练/测试分割
设置。

根据配置加载混合数据集。

示例：
```python
>>> from trl import DatasetMixtureConfig, get_dataset
>>> from trl.scripts.utils import DatasetConfig

>>> mixture_config = DatasetMixtureConfig(datasets=[DatasetConfig(path="trl-lib/tldr")])
>>> get_dataset(mixture_config)
DatasetDict({
    train: Dataset({
        features: ['prompt', 'completion'],
        num_rows: 116722
    })
})
```

## DatasetConfig[[trl.scripts.utils.DatasetConfig]]

#### trl.scripts.utils.DatasetConfig[[trl.scripts.utils.DatasetConfig]]

```python
trl.scripts.utils.DatasetConfig(path: str, name: str | None = None, data_dir: str | None = None, data_files: str | list[str] | dict[str, str] | None = None, split: str = 'train', columns: list[str] | None = None, fraction: float | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L40)

**参数：**

path (`str`) ：数据集的路径或名称。

name (`str`, *可选*) ：定义数据集配置的名称。

data_dir (`str`, *可选*) ：定义数据集配置的`data_dir`。如果为通用构建器（csv、文本等）或 Hub 数据集指定且 `data_files` 为 `None`，则行为等同于将 `os.path.join(data_dir, **)` 作为 `data_files` 传递以引用目录中的所有文件。

data_files（`str`或`Sequence`或`Mapping`，*可选*）：源数据文件的路径。

split (`str`，*可选*，默认为`"train"`) ：要加载数据的哪个拆分。

columns (`list[str]`，*可选*)：要从数据集中选择的列名称列表。如果`None`，则选择所有列。fraction (`float`，*可选*)：此数据集在最终混合物中的目标份额。所有数据集中的分数被标准化为总和为 1，并且混合大小受到限制，以便不会对数据集进行过采样：保留每个数据集的前 `round(fraction * N)` 行，其中 `N` 是避免过采样的最大混合大小。必须为混合中的所有数据集进行设置，或者都不进行设置。不支持流数据集。未设置时，将连接完整数据集。

数据集的配置。

该类与[load_dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)的签名匹配，并且参数直接在
[load_dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)功能。更多内容可以参考[load_dataset](https://huggingface.co/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.load_dataset)文档
详细信息。

## DatasetMixtureConfig[[trl.DatasetMixtureConfig]]

#### trl.DatasetMixtureConfig[[trl.DatasetMixtureConfig]]

```python
trl.DatasetMixtureConfig(datasets: list[trl.scripts.utils.DatasetConfig] = <factory>, streaming: bool = False, test_split_size: float | None = None)
```

[Source](https://github.com/huggingface/trl/blob/v1.20.0/trl/scripts/utils.py#L81)

**参数：**

datasets (`list[DatasetConfig]`) ：要包含在混合物中的数据集配置列表。

Streaming (`bool`，*可选*，默认为`False`)：是否流式传输数据集。如果`True`，数据集将以流模式加载。test_split_size (`float`, *可选*) ：测试拆分的大小。更多详情请参考`train_test_split`函数中的`test_size`参数。如果`None`，数据集将不会分为训练集和测试集。

混合数据集的配置类。

使用[HfArgumentParser](https://huggingface.co/docs/transformers/v5.27.0/en/internal/trainer_utils#transformers.HfArgumentParser)我们可以将这个类变成
[argparse](https://docs.python.org/3/library/argparse#module-argparse) 可以在
命令行。

用途：

使用 CLI 时，您可以将以下部分添加到 YAML 配置文件中：

```yaml
datasets:
- path: ...
    name: ...
    data_dir: ...
    data_files: ...
    split: ...
    columns: ...
    fraction: ...
- path: ...
    name: ...
    data_dir: ...
    data_files: ...
    split: ...
    columns: ...
streaming: ...
test_split_size: ...
```

### 实验概述
https://huggingface.co/docs/trl/v1.20.0/experimental_overview.md