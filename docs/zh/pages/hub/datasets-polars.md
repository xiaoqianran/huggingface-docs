<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 北极星

[Polars](https://pola.rs/) 是一个位于 [OLAP](https://en.wikipedia.org/wiki/Online_analytical_processing) 查询引擎之上的内存中 DataFrame 库。它速度快、易于使用，而且[open source](https://github.com/pola-rs/polars/)。

从版本`1.2.0`开始，Polars 为 Hugging Face 文件系统提供_原生_支持。这意味着将应用 Polars 查询优化器的所有优势（例如谓词和投影下推），并且 Polars 将仅加载完成查询所需的数据。这显着加快了读取速度，尤其是对于大型数据集（参见[optimizations](./datasets-polars-optimizations)）

您可以使用 Hugging Face 路径 (`hf://`) 访问 Hub 上的数据：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/polars_hf.png)

## 开始使用

首先，您只需将 `pip install` Polars 添加到您的环境中即可：

```bash
pip install polars
```

安装完 Polars 后，您可以直接根据 Hugging Face URL 查询数据集。为此不需要其他依赖项。

```python
import polars as pl

pl.read_parquet("hf://datasets/roneneldan/TinyStories/data/train-00000-of-00004-2d5a1467fff1081b.parquet")
```

> [!提示]
> Polars 提供了两个 API：lazy API (`scan_parquet`) 和 eager API (`read_parquet`)。我们建议使用 eager API 来实现交互式工作负载，使用惰性 API 来提高性能，因为它可以实现更好的查询优化。有关该主题的更多信息，请查看[Polars user guide](https://docs.pola.rs/user-guide/concepts/lazy-api/#when-to-use-which)。

Polars 支持通配将多个文件一次下载到单个 DataFrame 中。

```python
pl.read_parquet("hf://datasets/roneneldan/TinyStories/data/train-*.parquet")
```

### 拥抱脸部网址拥抱脸部 URL 可以由 `username` 和 `dataset` 名称构造，如下所示：

- `hf://datasets/{username}/{dataset}/{path_to_file}`

该路径可能包含通配模式，例如 `**/*.parquet` 来查询与该模式匹配的所有文件。此外，对于任何不受支持的 [file formats](./datasets-polars-file-formats)，您可以使用 Hugging Face 提供的 `@~parquet branch` 自动转换的镶木地板文件：

- `hf://datasets/{my-username}/{my-dataset}@~parquet/{path_to_file}`

### 私有和门控数据集的身份验证
https://huggingface.co/docs/hub/datasets-polars-auth.md

# 认证

为了访问私有或门控数据集，您需要首先进行身份验证。身份验证的工作原理是提供访问令牌，该令牌将用于验证和授权您访问门控和私有数据集。第一步是为您的帐户创建访问令牌。这可以通过访问[Hugging Face Settings - Tokens](https://huggingface.co/settings/tokens)来完成。

可通过三种方式提供令牌：设置环境变量、将参数传递给阅读器或使用 Hugging Face CLI。

## 环境变量

如果您设置环境变量`HF_TOKEN`，Polars 在向 Hugging Face 请求数据集时会自动使用它。

```bash
export HF_TOKEN="REDACTED"
```

## 参数您还可以通过 `storage_options` 参数显式向读取器提供访问令牌（例如 `read_parquet`）。有关所有参数的完整概述，请查看[API reference guide](https://docs.pola.rs/api/python/stable/reference/api/polars.read_parquet.html)。

```python
pl.read_parquet(
    "hf://datasets/roneneldan/TinyStories/data/train-*.parquet",
    storage_options={"token": ACCESS_TOKEN},
)
```

## 命令行界面

或者，您可以使用 [Hugging Face CLI](/docs/huggingface_hub/en/guides/cli) 进行身份验证。使用`hf auth login`成功登录后，访问令牌将存储在`HF_HOME`目录中，默认为`~/.cache/huggingface`。然后，Polars 将使用此令牌进行身份验证。

如果指定了多个方法，则它们按以下顺序优先：

- 参数（`storage_options`）
- 环境变量（`HF_TOKEN`）
- 命令行界面

### 支持的文件格式
https://huggingface.co/docs/hub/datasets-polars-file-formats.md

# 文件格式

从 Hugging Face 读取时，Polars 支持以下文件格式：

- [Parquet](https://docs.pola.rs/api/python/stable/reference/api/polars.read_parquet.html)
- [CSV](https://docs.pola.rs/api/python/stable/reference/api/polars.read_csv.html)
- [JSON Lines](https://docs.pola.rs/api/python/stable/reference/api/polars.read_ndjson.html)

下面的示例仅显示默认设置。使用上面的链接查看 API 参考指南中的所有可用参数。

# 镶木地板

Parquet 是首选文件格式，因为它在文件中存储具有类型信息的架构。这可以避免解析时出现任何歧义并加快阅读速度。要在 Polars 中读取 Parquet 文件，请使用 `read_parquet` 函数：

```python
pl.read_parquet("hf://datasets/roneneldan/TinyStories/data/train-00000-of-00004-2d5a1467fff1081b.parquet")
```

# CSV

`read_csv`函数可用于读取CSV文件：```python
pl.read_csv("hf://datasets/lhoestq/demo1/data/train.csv")
```

# JSON

Polars 支持使用 `read_ndjson` 函数读取新行分隔的 JSON（也称为 [json lines](https://jsonlines.org/)）：

```python
pl.read_ndjson("hf://datasets/proj-persona/PersonaHub/persona.jsonl")
```

### 执行数据转换
https://huggingface.co/docs/hub/datasets-polars-operations.md

# 转换你的数据集

在此页面上，我们将指导您完成进行数据分析时最常用的一些操作。这只是 Polars 中可能实现的功能的一小部分。欲了解更多信息，请访问[Documentation](https://docs.pola.rs/)。

在示例中，我们将使用 [Common Crawl statistics](https://huggingface.co/datasets/commoncrawl/statistics) 数据集。这些统计数据包括：页面数量、顶级域名的分布、抓取重叠等。有关更多详细信息和图表，请访问他们的[official statistics page](https://commoncrawl.github.io/cc-crawl-statistics/plots/tlds)。

## 阅读

```python
import polars as pl

df = pl.read_csv(
    "hf://datasets/commoncrawl/statistics/tlds.csv",
    try_parse_dates=True,
)
df.head(3)
```

```bash
┌─────┬────────┬───────────────────┬────────────┬───┬───────┬──────┬───────┬─────────┐
│     ┆ suffix ┆ crawl             ┆ date       ┆ … ┆ pages ┆ urls ┆ hosts ┆ domains │
│ --- ┆ ---    ┆ ---               ┆ ---        ┆   ┆ ---   ┆ ---  ┆ ---   ┆ ---     │
│ i64 ┆ str    ┆ str               ┆ date       ┆   ┆ i64   ┆ i64  ┆ f64   ┆ f64     │
╞═════╪════════╪═══════════════════╪════════════╪═══╪═══════╪══════╪═══════╪═════════╡
│ 0   ┆ a.se   ┆ CC-MAIN-2008-2009 ┆ 2009-01-12 ┆ … ┆ 18    ┆ 18   ┆ 1.0   ┆ 1.0     │
│ 1   ┆ a.se   ┆ CC-MAIN-2009-2010 ┆ 2010-09-25 ┆ … ┆ 3462  ┆ 3259 ┆ 166.0 ┆ 151.0   │
│ 2   ┆ a.se   ┆ CC-MAIN-2012      ┆ 2012-11-02 ┆ … ┆ 6957  ┆ 6794 ┆ 172.0 ┆ 150.0   │
└─────┴────────┴───────────────────┴────────────┴───┴───────┴──────┴───────┴─────────┘
```

## 选择列

数据集包含一些我们不需要的列。要删除它们，我们将使用 `select` 方法：

```python
df = df.select("suffix", "date", "tld", "pages", "domains")
df.head(3)
```

```bash
┌────────┬───────────────────┬────────────┬─────┬───────┬─────────┐
│ suffix ┆ crawl             ┆ date       ┆ tld ┆ pages ┆ domains │
│ ---    ┆ ---               ┆ ---        ┆ --- ┆ ---   ┆ ---     │
│ str    ┆ str               ┆ date       ┆ str ┆ i64   ┆ f64     │
╞════════╪═══════════════════╪════════════╪═════╪═══════╪═════════╡
│ a.se   ┆ CC-MAIN-2008-2009 ┆ 2009-01-12 ┆ se  ┆ 18    ┆ 1.0     │
│ a.se   ┆ CC-MAIN-2009-2010 ┆ 2010-09-25 ┆ se  ┆ 3462  ┆ 151.0   │
│ a.se   ┆ CC-MAIN-2012      ┆ 2012-11-02 ┆ se  ┆ 6957  ┆ 150.0   │
└────────┴───────────────────┴────────────┴─────┴───────┴─────────┘
```

## 过滤

我们可以使用`filter`方法过滤数据集。此方法接受复杂的表达式，但让我们从基于抓取日期的过滤开始简单：

```python
import datetime

df = df.filter(pl.col("date") >= datetime.date(2020, 1, 1))
```

您可以使用 `&` 或 `|` 运算符组合多个谓词：

```python
df = df.filter(
    (pl.col("date") >= datetime.date(2020, 1, 1)) |
    pl.col("crawl").str.contains("CC")
)
```

## 转变为了向数据集添加新列，请使用`with_columns`。在下面的示例中，我们计算每个域的总页面数，并使用 `alias` 方法添加新列 `pages_per_domain`。 `with_columns` 中的整个语句称为表达式。在 [Polars user guide](https://docs.pola.rs/user-guide/expressions/) 中阅读有关表达式以及如何使用它们的更多信息

```python
df = df.with_columns(
    (pl.col("pages") / pl.col("domains")).alias("pages_per_domain")
)
df.sample(3)
```

```bash
┌────────┬─────────────────┬────────────┬─────┬───────┬─────────┬──────────────────┐
│ suffix ┆ crawl           ┆ date       ┆ tld ┆ pages ┆ domains ┆ pages_per_domain │
│ ---    ┆ ---             ┆ ---        ┆ --- ┆ ---   ┆ ---     ┆ ---              │
│ str    ┆ str             ┆ date       ┆ str ┆ i64   ┆ f64     ┆ f64              │
╞════════╪═════════════════╪════════════╪═════╪═══════╪═════════╪══════════════════╡
│ net.bt ┆ CC-MAIN-2014-41 ┆ 2014-10-06 ┆ bt  ┆ 4     ┆ 1.0     ┆ 4.0              │
│ org.mk ┆ CC-MAIN-2016-44 ┆ 2016-10-31 ┆ mk  ┆ 1445  ┆ 430.0   ┆ 3.360465         │
│ com.lc ┆ CC-MAIN-2016-44 ┆ 2016-10-31 ┆ lc  ┆ 1     ┆ 1.0     ┆ 1.0              │
└────────┴─────────────────┴────────────┴─────┴───────┴─────────┴──────────────────┘
```

## 聚合与排序

为了将数据聚合在一起，您可以使用 `group_by`、`agg` 和 `sort` 方法。在聚合上下文中，您可以组合表达式来创建强大且易于阅读的语句。

首先，我们将每个抓取日期的所有数据聚合到顶级域`tld`：

```python
df = df.group_by("tld", "date").agg(
    pl.col("pages").sum(),
    pl.col("domains").sum(),
)
```

现在我们可以计算每个顶级域的几个统计数据：

- Number of unique scrape dates
- 抓取期间的平均域名数量
- 页数平均增长率

```python
df = df.group_by("tld").agg(
    pl.col("date").unique().count().alias("number_of_scrapes"),
    pl.col("domains").mean().alias("avg_number_of_domains"),
    pl.col("pages").sort_by("date").pct_change().mean().alias("avg_page_growth_rate"),
)
df = df.sort("avg_number_of_domains", descending=True)
df.head(10)
```

```bash
┌─────┬───────────────────┬───────────────────────┬─────────────────────────────────┐
│ tld ┆ number_of_scrapes ┆ avg_number_of_domains ┆ avg_percent_change_in_number_o… │
│ --- ┆ ---               ┆ ---                   ┆ ---                             │
│ str ┆ u32               ┆ f64                   ┆ f64                             │
╞═════╪═══════════════════╪═══════════════════════╪═════════════════════════════════╡
│ com ┆ 101               ┆ 1.9571e7              ┆ 0.022182                        │
│ de  ┆ 101               ┆ 1.8633e6              ┆ 0.5232                          │
│ org ┆ 101               ┆ 1.5049e6              ┆ 0.019604                        │
│ net ┆ 101               ┆ 1.5020e6              ┆ 0.021002                        │
│ cn  ┆ 101               ┆ 1.1101e6              ┆ 0.281726                        │
│ ru  ┆ 101               ┆ 1.0561e6              ┆ 0.416303                        │
│ uk  ┆ 101               ┆ 827453.732673         ┆ 0.065299                        │
│ nl  ┆ 101               ┆ 710492.623762         ┆ 1.040096                        │
│ fr  ┆ 101               ┆ 615471.594059         ┆ 0.419181                        │
│ jp  ┆ 101               ┆ 615391.455446         ┆ 0.246162                        │
└─────┴───────────────────┴───────────────────────┴─────────────────────────────────┘
```

### Performance optimizations
https://huggingface.co/docs/hub/datasets-polars-optimizations.md

# 优化

我们简要讨论了惰性求值和急切求值之间的区别。在本页中，我们将展示如何使用惰性 API 来获得巨大的性能优势。

## 懒惰与渴望Polars 支持两种操作模式：lazy 和 eager。在急切 API 中，查询会立即执行，而在惰性 API 中，查询仅在“需要”时才进行评估。将执行推迟到最后一刻可以带来显着的性能优势，这就是为什么在大多数非交互式情况下首选惰性 API 的原因。

## 示例

我们将使用上一页中的示例来展示使用惰性 API 的性能优势。下面的代码将计算`archive.org`的上传数量。

### 渴望

```python
import polars as pl
import datetime

df = pl.read_csv("hf://datasets/commoncrawl/statistics/tlds.csv", try_parse_dates=True)

df = df.select("suffix", "crawl", "date", "tld", "pages", "domains")
df = df.filter(
    (pl.col("date") >= datetime.date(2020, 1, 1)) |
    pl.col("crawl").str.contains("CC")
)
df = df.with_columns(
    (pl.col("pages") / pl.col("domains")).alias("pages_per_domain")
)
df = df.group_by("tld", "date").agg(
    pl.col("pages").sum(),
    pl.col("domains").sum(),
)
df = df.group_by("tld").agg(
    pl.col("date").unique().count().alias("number_of_scrapes"),
    pl.col("domains").mean().alias("avg_number_of_domains"),
    pl.col("pages").sort_by("date").pct_change().mean().alias("avg_page_growth_rate"),
).sort("avg_number_of_domains", descending=True).head(10)
```

### 懒惰

```python
import polars as pl
import datetime

lf = (
    pl.scan_csv("hf://datasets/commoncrawl/statistics/tlds.csv", try_parse_dates=True)
    .filter(
        (pl.col("date") >= datetime.date(2020, 1, 1)) |
        pl.col("crawl").str.contains("CC")
    ).with_columns(
        (pl.col("pages") / pl.col("domains")).alias("pages_per_domain")
    ).group_by("tld", "date").agg(
        pl.col("pages").sum(),
        pl.col("domains").sum(),
    ).group_by("tld").agg(
        pl.col("date").unique().count().alias("number_of_scrapes"),
        pl.col("domains").mean().alias("avg_number_of_domains"),
        pl.col("pages").sort_by("date").pct_change().mean().alias("avg_page_growth_rate"),
    ).sort("avg_number_of_domains", descending=True).head(10)
)
df = lf.collect()
```

### 时间

在具有家庭互联网连接的普通笔记本电脑上运行这两个查询会导致以下运行时间：

- 渴望：`1.96`秒
- 懒惰：`410`毫秒惰性查询比急切查询快约 5 倍。原因在于查询优化器：如果我们将数据集延迟到最后，Polars 将能够推断出需要哪些列和行，并在读取数据时尽早应用过滤器。对于包含元数据（例如特定行组中的最小值、最大值）的 Parquet 等文件格式，差异甚至可能更大，因为 Polars 可以根据过滤器和元数据跳过整个行组，而无需通过网络发送数据。

### 数据工作室
https://huggingface.co/docs/hub/data-studio.md