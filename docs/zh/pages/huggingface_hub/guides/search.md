<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 搜索模型
>>> hf 型号 ls --搜索“lora”

# 按作者过滤
>>> hf 模型 ls --作者 Qwen

# 按管道标签过滤
>>> hf models ls --pipeline-tag 摘要

# 按参数数量过滤
>>> hf 型号 ls --num-parameters 最小值：6B，最大值：128B

# 仅非门控模型
>>> hf 模型 ls --no-gate --author google

# 仅可由给定应用程序运行的模型
>>> hf 模型 ls --apps llama.cpp

# 按下载量排序
>>> hf models ls --sort downloads --limit 10
```

When called with a model ID, `hf models ls` lists files in that model repo:

```bash
# 列出模型存储库中的文件
>>> hf 型号 ls meta-llama/Llama-3.2-1B-Instruct

# 递归列出文件
>>> hf 型号 ls meta-llama/Llama-3.2-1B-Instruct -R

# 具有人类可读大小的树视图
>>> hf 模型 ls meta-llama/Llama-3.2-1B-Instruct --tree -h

# 列出特定版本的文件
>>> hf 模型 ls meta-llama/Llama-3.2-1B-Instruct --revision main
```

### Get model info

```bash
>>> 高频型号信息 Lightricks/LTX-2
```

Use `--expand` to fetch additional properties like `downloads`, `likes`, `tags`, etc.

### Get model card

Use `hf models card` to fetch the model card (README) for a model. By default, prints the full card content to stdout.

```bash
# 全卡（元数据+文本）
>>> hf 型号卡 google/gemma-4-31B-it

# 只是元数据（来自 YAML frontmatter）
>>> hf 型号卡 google/gemma-4-31B-it --metadata

# JSON 格式的元数据（对于脚本和代理很有用）
>>> hf 型号卡 google/gemma-4-31B-it --metadata --format json# 只是文本正文（没有 YAML frontmatter）
>>> hf 型号卡 google/gemma-4-31B-it --text
```

## hf datasets

Use `hf datasets` to list datasets on the Hub and get detailed information about a specific dataset.

### List datasets

```bash
# 列出趋势数据集
>>> hf 数据集 ls

# 搜索数据集
>>> hf 数据集 ls --搜索“代码”

# 列出官方基准数据集
>>> hf 数据集 ls --filter benchmark:official

# 按下载量排序
>>> hf 数据集 ls --sort downloads --limit 10
```

When called with a dataset ID, `hf datasets ls` lists files in that dataset repo:

```bash
# 列出数据集存储库中的文件
>>> hf 数据集 ls HuggingFaceFW/fineweb

# 以人类可读的大小递归列出文件
>>> hf 数据集 ls HuggingFaceFW/fineweb -R -h

# 树视图
>>> hf 数据集 ls HuggingFaceFW/fineweb --tree
```

### List a dataset leaderboard

Use `hf datasets leaderboard` to show model scores submitted to a benchmark dataset, so you can find the best models for a task or compare models by benchmark scores.

```bash
>>> hf 数据集排行榜 SWE-bench/SWE-bench_Verified
>>> hf 数据集排行榜 SWE-bench/SWE-bench_Verified --limit 5 --format json
```

### Get dataset info

```bash
>>> hf 数据集信息 HuggingFaceFW/fineweb
```

### Get dataset card

Use `hf datasets card` to fetch the dataset card (README) for a dataset. By default, prints the full card content to stdout.

```bash
# 全卡（元数据+文本）
>>> hf 数据集卡 HuggingFaceFW/fineweb

# 只是元数据（来自 YAML frontmatter）
>>> hf 数据集卡 HuggingFaceFW/fineweb --metadata

# JSON 格式的元数据（对于脚本和代理很有用）
>>> hf 数据集卡 HuggingFaceFW/fineweb --metadata --format json# 只是文本正文（没有 YAML frontmatter）
>>> hf 数据集卡 HuggingFaceFW/fineweb --text
```

### List parquet URLs

Use `hf datasets parquet` to discover parquet file URLs for a dataset before writing SQL queries.
Datasets on the Hub are auto-converted to Parquet on the backend by the Dataset Viewer service (for eligible datasets).
See the [Parquet conversion guide](https://huggingface.co/docs/dataset-viewer/parquet) for details.

```bash
>>> hf 数据集镶木地板 cfahlgren1/hub-stats
>>> hf 数据集 parquet cfahlgren1/hub-stats --subset models
>>> hf 数据集 parquet cfahlgren1/hub-stats --split train
>>> hf 数据集镶木地板 cfahlgren1/hub-stats --format json
```

The default table output includes subset, split, and parquet file URL from the Hub API.

### Run SQL on dataset parquet

Use `hf datasets sql` to execute raw SQL queries with DuckDB against dataset parquet files.
Query them directly with `hf_dataset(...)`.

```bash
>>> hf datasets sql "SELECT COUNT(*) AS rows FROM hf_dataset('cfahlgren1/hub-stats', config:='models');"
>>> hf 数据集 sql "SELECT * FROM hf_dataset('cfahlgren1/hub-stats', config:='models') LIMIT 5" --format json
```

Install DuckDB first if needed:

```bash
# Python 包
>>> pip 安装 duckdb