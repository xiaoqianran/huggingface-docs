<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 加载代理评估任务

[Harbor](https://harborframework.com/docs) 数据集是用于评估 AI 代理的*任务*的集合：每个任务
任务为代理提供指令、工作的沙盒环境以及对其工作进行评分的验证者。

与表格数据集不同，Harbor 数据集不是每个示例一行的文件：**每个任务都是一个目录**。
`harbor` 构建器读取这样的存储库并为每个任务生成一行，因此可以探索基准，
像任何其他数据集一样过滤和共享：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("harborframework/terminal-bench")
>>> dataset
DatasetDict({
    test: Dataset({
        features: ['name', 'instruction', 'description', 'keywords', 'schema_version', 'config', 'metadata', 'files', 'location'],
        num_rows: 66
    })
})
```

> [!提示]
> 加载 Harbor 数据集仅*读取*任务：它从不运行代理、构建图像或执行
> 验证器，并且不需要安装Harbor。使用[Harbor](https://harborframework.com/docs)
> 实际运行任务的库。

> [!警告]
> Harbor任务配置是TOML文件。 Python 3.11及更高版本使用标准库读取它们
> (`tomllib`);在 Python 3.10 上，您需要安装 TOML 解析器作为额外的依赖项。查看
> [installation](./installation#harbor) 指南了解如何安装它。

## 存储库结构

任务目录由两个文件`task.toml`和`instruction.md`标识，通常还包含
环境定义、验证器和预言机解决方案：

```text
my-harbor-dataset/
├── README.md
└── tasks/
    ├── task-a/
    │   ├── task.toml          # configuration: metadata, resources, timeouts...
    │   ├── instruction.md     # what the agent is asked to do
    │   ├── README.md          # optional human-readable description
    │   ├── environment/       # Dockerfile / docker-compose.yaml + files of the sandbox
    │   ├── tests/             # verifier
    │   └── solution/          # oracle solution
    └── task-b/
        └── ...
```只要目录的子目录之一（无论有多深）是一项任务，该目录就会被识别为 Harbor 数据集
目录（一个`task.toml`文件和一个`instruction.md`文件并排）：自动找到任务，
无需列出任何文件。

## 加载任务

由于 Harbor 数据集是由目录而不是数据文件组成，因此它们是通过 *path* 加载的 - 不
`data_files` 论证：

```py
>>> from datasets import load_dataset

>>> # a dataset repository on the Hub
>>> dataset = load_dataset("harborframework/terminal-bench")
>>> # a local directory of tasks
>>> dataset = load_dataset("/path/to/my-harbor-dataset")
>>> # the tasks of a repository that are in a sub-directory
>>> dataset = load_dataset("harborframework/terminal-bench", data_dir="tasks")
```

也支持显式传递 `data_files`，只要该模式包含 `task.toml` 和 `instruction.md` 文件 — 一个
匹配的文件对文件给出一行：

```py
>>> dataset = load_dataset(
...     "/path/to/my-harbor-dataset",
...     data_files={"test": ["my-tasks-dir/*/task.toml", "my-tasks-dir/*/instruction.md"]},
... )
```

## 列

每一行描述一项任务：|专栏 |类型 |描述 |
|--------|------|-------------|
| `name` | `string` | `task.toml` 的`[task].name`（通常为`org/name`），或任务目录名称。 |
| `description` | `string` | `[task].description` `task.toml`。 |
| `instruction` | `string` | `instruction.md`的内容：代理要做的事情。 |
| `keywords` | `string` 的`list` | `[task].keywords` `task.toml`。 |
| `schema_version` | `string` | `schema_version` 由`task.toml` 声明。 |
| `config` | `dict` |整个`task.toml`，作为一个JSON对象：`[task]`，`[metadata]`，`[verifier]`，`[agent]`，`[environment]`，`[steps]`... |
| `metadata` | `dict` | `task.toml` 的自由形式`[metadata]` 部分。 |
| `files` | `string` | `list` |任务的所有文件，以及相对于任务目录的路径。 |
| `location` | `string` |任务目录在数据集中的位置。 |

```py
>>> dataset = load_dataset("harborframework/terminal-bench", split="test")
>>> dataset[0]["name"]
'terminal-bench/atrx-vep-crispr'
>>> dataset[0]["instruction"][:90]
'You are provided with a region of genomic DNA representing the human ATRX locus plus sequence'
>>> dataset[0]["config"]["task"]["authors"]
[{'name': 'ScaleAI', 'email': 'tbench@scale.com'}]
>>> dataset[0]["metadata"]["category"]
'Science'
>>> dataset[0]["config"]["environment"]
{'build_timeout_sec': 1800.0, 'cpus': 2, 'memory_mb': 4096, 'storage_mb': 10240, 'gpus': 0}
>>> dataset[0]["files"][:4]
['LICENSE.md', 'README.md', 'environment/Dockerfile', 'environment/data/CDS-information.txt']
>>> dataset[0]["location"]
'tasks/atrx-vep-crispr'
```

整个 `task.toml` 在 `config` 中可用，因此当任务使用不存在的字段时，不会丢失任何内容
晋升为自己的专栏：

```py
>>> dataset = dataset.map(lambda task: {"timeout_min": task["config"]["verifier"]["timeout_sec"] / 60})
>>> sorted(set(dataset["timeout_min"]))[:6]
[1.0, 2.0, 3.0, 4.0, 5.0, 7.0]
```

## 过滤基准

由于任务元数据作为字典加载，因此可以使用通常的方法来探索基准
[filter()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.filter)和[map()](/docs/datasets/v5.2.0/en/package_reference/main_classes#datasets.Dataset.map)方法：

```py
>>> security_tasks = dataset.filter(lambda task: task["metadata"].get("category") == "Security")
>>> [task["name"] for task in security_tasks]
['terminal-bench/formal-crypto', 'terminal-bench/html-js-filter', 'terminal-bench/interleaved-vigenere', 'terminal-bench/shadow-relay', 'terminal-bench/uefi-bootkit']
```

`files` 列列出了任务传送的所有内容，这可以方便地查看任务是如何验证的：

```py
>>> pytest_verifiers = dataset.filter(lambda task: any(f.startswith("tests/") and f.endswith(".py") for f in task["files"]))
>>> pytest_verifiers.num_rows
63
```

## 读取任务的其他文件仅任务的指令和配置作为列加载：其环境、验证者和
解决方案文件列在 `files` 列中，作为相对于任务目录的路径。组合`task_id`
和 `files` 使用 `fsspec` 打开其中任何一个：

```py
>>> from huggingface_hub import hffs
>>> dataset_path = "hf://datasets/harborframework/terminal-bench"
>>> with hffs.open(f"{dataset_path}/tasks/cumulative-layout-shift/environment/Dockerfile", "r") as f:
...     print(f.read()[:20])
'# harbor-canary GUID
```

## 配置

[HarborConfig](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.harbor.HarborConfig) 除了通常的参数之外还接受一些参数
`load_dataset` 的：

- `strip_canary`（默认`True`）：从
  指令，与 Harbor 将指令发送给代理时的方式相同。将其设置为`False`以保持
  原始文件内容。
- `include_files`（默认`True`）：列出`files`列中每个任务的所有文件。将其设置为
  `False` 跳过列出任务目录，当数据集位于远程文件系统上时速度更快
  或者每个任务有数千个文件。

任务也可以流式传输，这避免了预先下载整个基准测试：

```py
>>> from datasets import load_dataset
>>> dataset = load_dataset("harborframework/terminal-bench", streaming=True)
>>> for task in dataset["test"]:
...     print(task["name"])
```

## 另请参阅

- [Harbor](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.harbor.Harbor)的参考文档和
  [HarborConfig](/docs/datasets/v5.2.0/en/package_reference/loading_methods#datasets.packaged_modules.harbor.HarborConfig)。
- [Harbor documentation](https://harborframework.com/docs) 使用代理*运行*基准测试任务
  和验证者。

### 缓存管理
https://huggingface.co/docs/datasets/v5.2.0/cache.md