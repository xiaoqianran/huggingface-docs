<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 实用程序

## 配置日志记录[[datasets.utils.logging.get_verbosity]]

🤗 数据集努力使其工作方式透明且明确，但这有时可能非常冗长。我们提供了一系列日志记录方法，使您可以轻松调整整个库的详细程度。目前库的默认详细程度设置为`WARNING`。

要更改详细级别，请使用直接设置器之一。例如，以下是将详细程度更改为 `INFO` 级别的方法：

```py
import datasets
datasets.logging.set_verbosity_info()
```

您还可以使用环境变量 `DATASETS_VERBOSITY` 覆盖默认详细程度，并将其设置为以下之一：`debug`、`info`、`warning`、`error`、`critical`：

```bash
DATASETS_VERBOSITY=error ./myprogram.py
```

下面记录了该日志模块的所有方法。主要有：

- [logging.get_verbosity()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.utils.logging.get_verbosity) 获取记录器中当前的详细级别
- [logging.set_verbosity()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.utils.logging.set_verbosity) 将详细程度设置为您选择的级别

按照从最简单到最详细的顺序（及其相应的 `int` 值）：1. `logging.CRITICAL`或`logging.FATAL`（int值，50）：仅报告最严重的错误。
2. `logging.ERROR`(int value, 40)：仅报告错误。
3. `logging.WARNING`或`logging.WARN`（int值，30）：仅报告错误和警告。这是库使用的默认级别。
4. `logging.INFO` (int value, 20)：报告错误、警告和基本信息。
5. `logging.DEBUG`(int value, 10)：上报所有信息。

#### datasets.utils.logging.get_verbosity[[datasets.utils.logging.get_verbosity]]

```python
datasets.utils.logging.get_verbosity()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L94)

**退货：**

日志记录级别，例如 `datasets.logging.DEBUG` 和 `datasets.logging.INFO`。

返回 HuggingFace 数据集库的根记录器的当前级别。

> [!提示]
> HuggingFace 数据集库具有以下日志记录级别：
> - `datasets.logging.CRITICAL`, `datasets.logging.FATAL`
> - `datasets.logging.ERROR`
> - `datasets.logging.WARNING`, `datasets.logging.WARN`
> - `datasets.logging.INFO`
> - `datasets.logging.DEBUG`

#### datasets.utils.logging.set_verbosity[[datasets.utils.logging.set_verbosity]]

```python
datasets.utils.logging.set_verbosity(verbosity: int)
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L110)

**参数：**

verbosity ：记录级别，例如 `datasets.logging.DEBUG` 和 `datasets.logging.INFO`。

设置拥抱脸部数据集库的根记录器的级别。

#### datasets.utils.logging.set_verbosity_info[[datasets.utils.logging.set_verbosity_info]]

```python
datasets.utils.logging.set_verbosity_info()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L119)

将 Hugging Face 数据集库的根记录器的级别设置为 `INFO`。这将显示大部分日志信息和 tqdm 栏。

通往`datasets.logging.set_verbosity(datasets.logging.INFO)`的捷径。

#### datasets.utils.logging.set_verbosity_warning[[datasets.utils.logging.set_verbosity_warning]]

```python
datasets.utils.logging.set_verbosity_warning()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L129)

将 Hugging Face 数据集库的根记录器的级别设置为 `WARNING`。

这将仅显示警告和错误日志信息以及 tqdm 栏。

`datasets.logging.set_verbosity(datasets.logging.WARNING)` 的捷径。

#### datasets.utils.logging.set_verbosity_debug[[datasets.utils.logging.set_verbosity_debug]]

```python
datasets.utils.logging.set_verbosity_debug()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L139)

将 Hugging Face 数据集库的根记录器的级别设置为 `DEBUG`。

这将显示所有日志记录信息和 tqdm 栏。

通往`datasets.logging.set_verbosity(datasets.logging.DEBUG)`的捷径。

#### datasets.utils.logging.set_verbosity_error[[datasets.utils.logging.set_verbosity_error]]

```python
datasets.utils.logging.set_verbosity_error()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L149)

将 Hugging Face 数据集库的根记录器的级别设置为 `ERROR`。

这将仅显示错误日志信息和 tqdm 栏。

通往`datasets.logging.set_verbosity(datasets.logging.ERROR)`的捷径。

#### datasets.utils.logging.disable_propagation[[datasets.utils.logging.disable_propagation]]

```python
datasets.utils.logging.disable_propagation()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L159)

禁用库日志输出的传播。
请注意，默认情况下禁用日志传播。#### datasets.utils.logging.enable_propagation[[datasets.utils.logging.enable_propagation]]

```python
datasets.utils.logging.enable_propagation()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/logging.py#L166)

启用库日志输出的传播。
如果根记录器有，请禁用 Hugging Face 数据集库的默认处理程序以防止重复记录
已配置。

## 配置进度条[[datasets.enable_progress_bars]]

默认情况下，数据集下载和预处理过程中会显示`tqdm`进度条。您可以通过设置 `HF_DATASETS_DISABLE_PROGRESS_BARS` 全局禁用它们
环境变量。您还可以使用 [enable_progress_bars()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.enable_progress_bars) 和 [disable_progress_bars()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.disable_progress_bars) 启用/禁用它们。如果设置，环境变量优先于帮助程序。

#### datasets.enable_progress_bars[[datasets.enable_progress_bars]]

```python
datasets.enable_progress_bars()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/tqdm.py#L78)

启用`datasets`中使用的全局进度条，除非`HF_DATASETS_DISABLE_PROGRESS_BARS`环境
变量已设置。

使用 [disable_progress_bars()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.disable_progress_bars) 禁用它们。

#### datasets.disable_progress_bars[[datasets.disable_progress_bars]]

```python
datasets.disable_progress_bars()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/tqdm.py#L61)

禁用`datasets`中使用的全局进度条，除非`HF_DATASETS_DISABLE_PROGRESS_BARS`环境
变量已设置。

使用[enable_progress_bars()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.enable_progress_bars)重新启用它们。

#### datasets.are_progress_bars_disabled[[datasets.are_progress_bars_disabled]]

```python
datasets.are_progress_bars_disabled()
```

[Source](https://github.com/huggingface/datasets/blob/5.2.0/src/datasets/utils/tqdm.py#L95)返回进度条是否全局禁用。

`datasets`中使用的进度条可以使用[enable_progress_bars()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.enable_progress_bars)全局启用或禁用
和 [disable_progress_bars()](/docs/datasets/v5.2.0/en/package_reference/utilities#datasets.disable_progress_bars) 或将 `HF_DATASETS_DISABLE_PROGRESS_BARS` 设置为环境变量。