<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 配置

## 身份验证

您需要通过`hf auth login`进行身份验证才能运行作业，并使用具有启动和管理作业权限的令牌。

或者，使用 CLI 中的 `--token` 或 Python 中的 `token` 参数手动传递 Hugging Face 令牌。

## 传递参数

使用 `--` 将作业选项与命令或脚本及其参数分开。之后的选项
`--`，例如`--help`或`--timeout`，是通过乔布斯传递而不是由乔布斯解释。
这适用于 UV 和 Docker 作业。

```text
hf jobs uv run --flavor t4-small -- script.py --early-stopping-patience 3
               └─ Jobs option ┘    └─ script + arguments ─────────────┘
```

## 紫外线工作

指定要运行的 UV 脚本或 python 命令，就像使用 UV 一样：

```bash
>>> hf jobs uv run train.py
```

```bash
>>> hf jobs uv run python -c 'print("Hello from the cloud!")'
```

`hf jobs uv run` 命令接受 UV 参数，如 `--with` 和 `--python`。 `--with` 参数允许您指定 python 依赖项，`--python` 允许您选择要使用的 python 版本：

```bash
>>> hf jobs uv run --with trl train.py
>>> hf jobs uv run --python 3.12 train.py
```

例如，使用 `--` 将参数传递给命令：

```bash
>>> hf jobs uv run --with trl-jobs -- trl-jobs sft --model_name Qwen/Qwen3-0.6B --dataset_name trl-lib/Capybara
```

查找 [CLI documentation](https://huggingface.co/docs/huggingface_hub/package_reference/cli#hf-jobs-uv-run) 和 [UV Commands documentation](https://docs.astral.sh/uv/reference/cli/#uv-run) 中所有参数的列表。

默认情况下，UV 作业使用 `ghcr.io/astral-sh/uv:python3.12-bookworm` Docker 映像运行，但只要安装了 UV，您就可以使用其他映像，即 `--image <docker-image>`。

请参阅 [Using Docker images](./jobs-images#use-an-image-with-uv) 选择图像并了解其环境如何与 UV 依赖性交互。

### 在脚本中定义启动配置仅在特定运行时（给定图像、GPU 风格或系统解释器）上正确运行的脚本可以在其 PEP 723 标头的可选 `[tool.hf-jobs]` 表中携带该配置：

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["vllm", "datasets"]
#
# [tool.hf-jobs]
# image   = "vllm/vllm-openai:unlimited-ocr"
# flavor  = "l4x1"
# python  = "/usr/bin/python3"
# secrets = ["HF_TOKEN"]
# ///
```

`hf jobs uv run ocr.py` 然后在该映像和硬件上启动。普通的 `uv run` 会忽略该表，因为 `[tool.*]` 表是 PEP 723 的一部分，并且工具会跳过它们不拥有的表。

支持的按键，全部可选：`image`、`flavor`、`python`、`timeout`、`name`、`namespace`、`env`、`secrets`、`labels`、`volumes`、 `network_group` 和 `network_aliases`。它们映射到同名的标志。脚本中的值是默认值：显式标志始终获胜，并且 `env`、`secrets`、`labels` 和 `volumes` 逐项合并，因此 `-e` 和 `-v` 添加到脚本声明的内容中。未知的密钥是一个错误，`secrets`只列出名称：值来自运行脚本的人的环境，未在本地设置的秘密也是一个错误。

使用`--dry-run`打印解析后的配置，无需提交；来自脚本的值被标记为 `(from script)`。有关完整的合并规则，请参阅[⟦T83⟧ CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli#ship-the-launch-config-with-the-script)。

> [!警告]
> 该表仅由 `hf` CLI 读取。 `run_uv_job()` 和 `create_scheduled_uv_job()` 忽略它，因此从 Python 显式传递 `image=`、`flavor=`、...。

## Docker 工作指定 Docker 映像和要运行的命令，就像使用 docker 一样：

```bash
>>> hf jobs run ubuntu echo "Hello from the cloud!"
```

在这里，`--help`到达Python而不是显示乔布斯帮助：

```bash
>>> hf jobs run --flavor cpu-basic python:3.12 -- python --help
```

在 [CLI documentation](https://huggingface.co/docs/huggingface_hub/package_reference/cli#hf-jobs-run) 中找到所有参数的列表。

有关使用 [Container Repos](./containers)、公共注册表映像和 Docker Spaces 的示例，请参阅 [Using Docker images](./jobs-images)。

## 环境变量和秘密

### 内置环境变量

与[built-in environment variables in Spaces](./spaces-overview#built-in-environment-variables)类似，Jobs自动在容器内提供以下环境变量：

|变量|描述 |
|----------|-------------|
| `HF_JOB_ID` |当前作业的唯一标识符（例如，`699d874f1aad19adb8aaeadc`）。这与 UI 和作业 URL 中显示的 ID 相同。 |
| `HF_JOB_OWNER` |运行作业的用户或组织。 |
| `HF_JOB_FLAVOR` |作业的硬件风格（例如，`a10g-small`），如`hf jobs hardware`列出。 |
| `HF_JOB_GPU_COUNT` |分配给作业的 GPU 数量：CPU 和 Neuron 类型上的 `0`。 |
| `HF_JOB_DISK_GB` |分配给作业的磁盘空间，以 GB 为单位（例如，`110`）。当风味没有磁盘限制时取消设置。 || `HF_JOB_TIMEOUT` |作业的超时时间（以秒为单位），通过 `--timeout` 设置。它适用于每次尝试，并从尝试开始计数，包括镜像拉取和卷安装。仅供参考：更改变量不会更改超时。 |
| `HF_JOB_IMAGE` |提交的作业的 Docker 映像（例如，`python:3.12`）。仅为运行 Docker 映像的作业设置。 |
| `HF_JOB_SPACE_ID` |作业运行其映像的空间的 ID（例如，`username/my-space`）。仅适用于从空间 (`hf.co/spaces/...`) 启动的作业。 |
| `JOB_ID` |与`HF_JOB_ID`相同。 |
| `ACCELERATOR` |设备类型：`cpu` 适用于 CPU 风格，`gpu` 适用于 GPU 风格，`neuron` 适用于 Neuron 风格。 |
| `CPU_CORES` |分配给作业的 CPU 核心数。 |
| `MEMORY` |分配给作业的内存量（例如，`16.0G`）。 |
| `HF_NETWORK_GROUP_HOSTNAME` |解析作业的 [network group](#network-groups) 中每个作业的主机名。仅在作业声明一项时设置。 |
| `HF_NETWORK_GROUP_PREFIX` |用于添加别名的前缀，以获取声明该别名的组成员的主机名（例如，`${HF_NETWORK_GROUP_PREFIX}master`）。仅当作业声明网络组时设置。 |

更喜欢新代码中的`HF_JOB_*`名称：它们是Hugging Face Jobs特有的，而`JOB_ID`等名称也由其他平台设置。 `JOB_ID` 继续工作。您可以使用这些变量来跟踪输出，使代码适应可用资源，或以编程方式引用当前作业：

```bash
# Access job environment information
>>> hf jobs run python:3.12 python -c "import os; print(f'Job: {os.environ.get(\"HF_JOB_ID\")}, Flavor: {os.environ.get(\"HF_JOB_FLAVOR\")}, CPU: {os.environ.get(\"CPU_CORES\")}, Mem: {os.environ.get(\"MEMORY\")}')"
```

作业还设置以下变量，以便线程池与分配给作业的 CPU 核心相匹配。您可以使用作业的环境变量或机密来覆盖这些值。

|变量|描述 |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `OMP_NUM_THREADS` |设置为`CPU_CORES`。设置 OpenMP 和依赖库（例如 PyTorch、OpenBLAS（NumPy、SciPy）、MKL 或 NumExpr）的线程计数。在 GPU 和 Neuron 风格上未设置，其中`torchrun`、`accelerate launch` 和 vLLM 等启动器选择线程数。 || `PYTHON_CPU_COUNT` |设置为`CPU_CORES`。由 `os.cpu_count()` 和 `os.process_cpu_count()` 返回以反映分配给作业的核心。仅限 Python 3.13+：在旧版本上，请改为阅读 `CPU_CORES`。                                                                                |

本节中除 `HF_NETWORK_GROUP_HOSTNAME` 和 `HF_NETWORK_GROUP_PREFIX` 之外的每个变量都是默认值：您在作业的环境变量 (`-e`) 或秘密 (`-s`) 中设置的值将替换它。

### 用户定义的环境变量

您可以使用以下命令将环境变量传递给您的作业 

```bash
# Pass environment variables
>>> hf jobs uv run -e FOO=foo -e BAR=bar python -c 'import os; print(os.environ["FOO"], os.environ["BAR"])'
```

```bash
# Pass an environment from a local .env file
>>> hf jobs uv run --env-file .env python -c 'import os; print(os.environ["FOO"], os.environ["BAR"])'
```

```bash
# Pass secrets - they will be encrypted server side
>>> hf jobs uv run -s MY_SECRET=psswrd python -c 'import os; print(os.environ["MY_SECRET"])'
```

```bash
# Pass secrets from a local .env.secrets file - they will be encrypted server side
>>> hf jobs uv run --secrets-file .env.secrets python -c 'import os; print(os.environ["MY_SECRET"])'
```

> [!提示]
> 使用 `--secrets HF_TOKEN` 隐式传递您本地的 Hugging Face 令牌。
> 使用此语法，可以从环境变量中检索机密。
> 对于`HF_TOKEN`，如果未设置环境变量，它可能会读取位于 Hugging Face 主文件夹中的令牌文件。

## 卷

使用 `-v` 或 `--volume` 将 Hugging Face 存储库（模型、数据集）、[Storage Buckets](./storage-buckets) 或本地目录作为卷装载到作业容器中。 Hub 源使用 `hf://` URL 方案：`hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro]`；本地目录直接作为源传递。> [!提示]
> 由于装载的文件是延迟获取的，因此装载可以让作业处理远大于其本地磁盘的数据集。有关在作业上安装、流式传输和处理大数据的信息，请参阅[Process Large Datasets](./jobs-large-datasets)。

卷类型：

|类型 |示例|
|------|---------|
|模型仓库 | `-v hf://openai/gpt-oss-120b:/model` |
|数据集存储库 | `-v hf://datasets/stanfordnlp/imdb:/data` |
|储物桶| `-v hf://buckets/username/my-bucket:/mnt` |
|子文件夹 | `-v hf://datasets/org/my-dataset/train:/data` |
|本地目录| `-v ./training-data:/data` |

然后使用已安装的卷作为容器内的本地目录：

```bash
# Mount a dataset and query it with DuckDB
>>> hf jobs run -v hf://datasets/stanfordnlp/imdb:/dataset \
...     duckdb/duckdb duckdb -c "SELECT * FROM '/dataset/**/*.parquet' LIMIT 5"

# Mount a bucket to save training checkpoints
>>> hf jobs uv run -v hf://buckets/username/my-bucket:/training-outputs \
...     sft.py --output-dir /training-outputs/training-v3-final
```

可以通过重复 `-v` 标志来安装多个卷：

```bash
>>> hf jobs run -v hf://datasets/username/my-dataset:/data -v hf://buckets/username/my-bucket:/output \
...     python:3.12 python script.py
```

模型和数据集始终以**只读**方式安装。默认情况下，存储桶是**读写**的，这对于保存输出、检查点或中间结果非常有用。使用 `:ro` 以只读模式挂载存储桶：

```bash
>>> hf jobs run -v hf://buckets/username/my-bucket:/mnt:ro python:3.12 ls /mnt
```

### 本地目录

将本地目录作为源传递，会在作业启动之前将其同步到您的私有 `jobs-artifacts` [Storage Bucket](./storage-buckets)（自动创建），然后将其挂载到容器中。本地目录默认挂载为**只读**；使用 `:rw` 写入输出：

```bash
>>> hf jobs uv run -v ./pdfs:/input -v ./md-out:/output:rw ocr.py
```重新同步同一目录只会上传新的或修改的文件。要检索作业写入读写卷的文件，请在作业结束后同步其存储桶文件夹 — CLI 在作业启动时打印确切的 `hf buckets sync` 命令。计划作业也可以工作：创建计划时目录会同步一次，并且每个触发器都会安装相同的文件夹。在Python中，使用[⟦T151⟧](https://huggingface.co/docs/huggingface_hub/guides/jobs#mount-local-data)。

在 Python 中，使用 [⟦T152⟧](https://huggingface.co/docs/huggingface_hub/package_reference/jobs#huggingface_hub.Volume) 类：

```python
from huggingface_hub import Volume, run_job

job = run_job(
    image="python:3.12",
    command=["python", "-c", "import os; print(os.listdir('/data'))"],
    volumes=[
        Volume(type="dataset", source="username/my-dataset", mount_path="/data"),
        Volume(type="bucket", source="username/my-bucket", mount_path="/output"),
    ],
)
```

> [!注意]
> 批量安装需要 `huggingface_hub` >= 1.8.0。更多详情请参阅[Python client documentation](https://huggingface.co/docs/huggingface_hub/guides/jobs#mount-a-volume)和[installation guide](https://huggingface.co/docs/huggingface_hub/installation)。

## 硬件风味

使用 `flavor` 参数在 CPU 或 GPU 上运行作业。例如，要在 A10G GPU 上运行 PyTorch 作业：

```bash
>>> hf jobs uv run --with torch --flavor a10g-small python -c "import torch; print(f'This code ran with the following GPU: {torch.cuda.get_device_name()}')"
```

运行此命令将显示以下输出！

```
This code ran with the following GPU: NVIDIA A10G
```

这是运行像 [trl/scripts/sft.py](https://github.com/huggingface/trl/blob/main/trl/scripts/sft.py) 这样的微调脚本的另一个示例：

```bash
>>> hf jobs uv run --with trl --flavor a10g-small -s HF_TOKEN -- sft.py --model_name_or_path Qwen/Qwen2-0.5B ...
```

> [!提示]
> 有关在 Hugging Face 基础设施上使用 TRL 运行模型训练作业的综合指南，请查看 [TRL Jobs Training documentation](https://huggingface.co/docs/trl/main/en/jobs_training)。它涵盖了微调配方、硬件选择以及有效训练模型的最佳实践。

使用 `hf jobs hardware` 命令查看可用 `--flavor` 选项列表（默认为 `cpu-basic`）：

```bash
>>> hf jobs hardware
name             pretty name             cpu       ram      storage   accelerator               cost/min  cost/hour
cpu-basic        CPU Basic               2 vCPU    16 GB    50 GB                               $0.0002   $0.01
cpu-upgrade      CPU Upgrade             8 vCPU    32 GB    50 GB                               $0.0005   $0.03
cpu-performance  CPU Performance         32 vCPU   256 GB   1024 GB                             $0.0317   $1.90
cpu-xl           CPU XL                  16 vCPU   124 GB   1000 GB                             $0.0167   $1.00
t4-small         Nvidia T4 - small       4 vCPU    15 GB    50 GB     1x T4 (16 GB)             $0.0067   $0.40
t4-medium        Nvidia T4 - medium      8 vCPU    30 GB    100 GB    1x T4 (16 GB)             $0.0100   $0.60
a10g-small       Nvidia A10G - small     4 vCPU    15 GB    110 GB    1x A10G (24 GB)           $0.0167   $1.00
a10g-large       Nvidia A10G - large     12 vCPU   46 GB    200 GB    1x A10G (24 GB)           $0.0250   $1.50
a10g-largex2     2x Nvidia A10G - large  24 vCPU   92 GB    1000 GB   2x A10G (48 GB)           $0.0500   $3.00
a10g-largex4     4x Nvidia A10G - large  48 vCPU   184 GB   2000 GB   4x A10G (96 GB)           $0.0833   $5.00
a100-large       Nvidia A100 - large     12 vCPU   142 GB   1000 GB   1x A100 (80 GB)           $0.0417   $2.50
a100x4           4x Nvidia A100          48 vCPU   568 GB   4000 GB   4x A100 (320 GB)          $0.1667   $10.00
a100x8           8x Nvidia A100          96 vCPU   1136 GB  8000 GB   8x A100 (640 GB)          $0.3333   $20.00
h200             Nvidia H200             23 vCPU   256 GB   3000 GB   1x H200 (141 GB)          $0.0833   $5.00
h200x2           Nvidia H200             46 vCPU   512 GB   6000 GB   2x H200 (282 GB)          $0.1667   $10.00
h200x4           Nvidia H200             92 vCPU   1024 GB  12000 GB  4x H200 (564 GB)          $0.3333   $20.00
h200x8           Nvidia H200             184 vCPU  2048 GB  24000 GB  8x H200 (1128 GB)         $0.6667   $40.00
rtx-pro-6000     Nvidia RTX PRO 6000     23 vCPU   256 GB   475 GB    1x RTX PRO 6000 (96 GB)   $0.0458   $2.75
rtx-pro-6000x2   Nvidia RTX PRO 6000     46 vCPU   512 GB   950 GB    2x RTX PRO 6000 (192 GB)  $0.0917   $5.50
rtx-pro-6000x4   Nvidia RTX PRO 6000     92 vCPU   1024 GB  1900 GB   4x RTX PRO 6000 (384 GB)  $0.1833   $11.00
rtx-pro-6000x8   Nvidia RTX PRO 6000     184 vCPU  2048 GB  3800 GB   8x RTX PRO 6000 (768 GB)  $0.3667   $22.00
l4x1             1x Nvidia L4            8 vCPU    30 GB    400 GB    1x L4 (24 GB)             $0.0133   $0.80
l4x4             4x Nvidia L4            48 vCPU   186 GB   3200 GB   4x L4 (96 GB)             $0.0633   $3.80
l40sx1           1x Nvidia L40S          8 vCPU    62 GB    380 GB    1x L40S (48 GB)           $0.0300   $1.80
l40sx4           4x Nvidia L40S          48 vCPU   382 GB   3200 GB   4x L40S (192 GB)          $0.1383   $8.30
l40sx8           8x Nvidia L40S          192 vCPU  1534 GB  6500 GB   8x L40S (384 GB)          $0.3917   $23.50
```

## 暴露端口作业可以使用 `--expose <port>` (CLI) 或 `expose=[<port>]` (Python API) 通过公共作业代理公开容器端口。每个公开的端口都可以通过 `https://<job_id>--<port>.hf.jobs` 访问，并且需要具有 `read` 访问作业命名空间的 HF 令牌：

```bash
curl -H "Authorization: Bearer $HF_TOKEN" https://<job_id>--<port>.hf.jobs/
```

这适用于 `hf jobs run`、`hf jobs uv run` 及其预定变体。重复该标志以公开多个端口（`--expose 8000 --expose 8001`），或传递列表中的多个端口（`expose=[8000, 8001]`）。

要使端口无需 HF 令牌即可访问，请改用 `--expose-public <port>` (CLI) 或 `expose_public=[<port>]` (Python API)。任何知道该 URL 的人都可以访问该端口，因此仅将其用于可安全共享的服务。您可以结合使用这两个选项：某些端口需要 HF 令牌，而其他端口则是公共的。

> [!注意]
> 仅当作业运行时，暴露的端口才会在作业硬件价格的基础上按小时固定小费率计费。详情请参阅[pricing page](./jobs-pricing)。

### 命令行界面

```bash
# Expose a web server running on port 8000
>>> hf jobs run --expose 8000 python:3.12 python -m http.server 8000
✓ Job started
  id: 6a2aa7cec4f53f9fc5aa4cff
  url: https://huggingface.co/jobs/Wauplin/6a2aa7cec4f53f9fc5aa4cff
Hint: Exposed ports are reachable at (requires an HF token with read access to the job):
  https://6a2aa7cec4f53f9fc5aa4cff--8000.hf.jobs
Serving HTTP on 0.0.0.0 port 8000 (http://0.0.0.0:8000/) ...
```

###Python

```python
>>> from huggingface_hub import run_job
>>> job = run_job(image="python:3.12", command=["python", "-m", "http.server", "8000"], expose=[8000])
>>> job.status.expose_urls
['https://6a2ab384c4f53f9fc5aa4d4f--8000.hf.jobs']
```

### 更改正在运行的作业的端口

使用 `hf jobs expose` 更改暴露的端口，而无需重新启动作业：

```bash
# Expose port 8000 (requires an HF token)
>>> hf jobs expose <job_id> 8000

# Expose port 8000 (requires an HF token) and port 9000 publicly
>>> hf jobs expose <job_id> 8000 --public 9000

# Close all exposed ports
>>> hf jobs expose <job_id> --clear
```

该命令会替换公开端口的完整列表，因此您遗漏的端口将被关闭。在Python中，使用`update_job_expose`。

## SSH您可以在正在运行的作业中打开交互式 SSH 会话，以直接在容器内进行调试、检查或工作。在创建作业时使用 `--ssh` (CLI) 或 `ssh=True` (Python API) 启用它，然后使用 `hf jobs ssh <job_id>` 连接。

仅允许对作业的命名空间具有写入权限的用户（即作业创建者或具有写入权限的所有者组织的成员）。身份验证是通过在[https://huggingface.co/settings/keys](https://huggingface.co/settings/keys)注册的SSH公钥执行的。

SSH 在 `hf jobs run` 和 `hf jobs uv run` 上可用。计划作业不支持它。

### 命令行界面

```bash
# Start a job with SSH enabled
>>> hf jobs run --ssh --detach --timeout 10m python:3.12 sleep infinity
✓ Job started
  id: 6a2bd1f1871c005b5352ad31
  url: https://huggingface.co/jobs/Wauplin/6a2bd1f1871c005b5352ad31
Hint: Use `hf jobs ssh 6a2bd1f1871c005b5352ad31` to open an SSH session into the job.

# Open an SSH session into the job
>>> hf jobs ssh 6a2bd1f1871c005b5352ad31
```

您还可以打印 SSH 命令而不运行它（`--dry-run`），或传递特定的身份文件（`-i`/`--identity-file`）：

```bash
>>> hf jobs ssh 6a2bd1f1871c005b5352ad31 --dry-run
ssh 6a2bd1f1871c005b5352ad31@ssh.hf.jobs

>>> hf jobs ssh 6a2bd1f1871c005b5352ad31 -i ~/.ssh/id_ed25519
```

###Python

```python
>>> from huggingface_hub import run_job
>>> job = run_job(image="python:3.12", command=["sleep", "infinity"], ssh=True)
>>> job.status.ssh_url
'ssh://6a2bd1f1871c005b5352ad31@ssh.hf.jobs'
```

然后从终端使用`hf jobs ssh <job_id>`连接，或直接使用`ssh <job_id>@ssh.hf.jobs`连接。

### 端口转发

由于这是常规 SSH 连接，因此您可以使用 SSH 的 `-L` 和 `-R` 标志在您的计算机和作业之间转发端口。直接与`ssh`连接（使用`hf jobs ssh <job_id> --dry-run`获取确切的目的地）并添加转发标志。

使用`-L`（本地转发）从您的机器访问作业内运行的服务。例如，要达到在训练作业中启动的 TensorBoard：

```bash
# Forward local port 6006 to the Job's TensorBoard on port 6006
>>> ssh -L 6006:localhost:6006 6a2bd1f1871c005b5352ad31@ssh.hf.jobs
```

然后在浏览器中打开[http://localhost:6006](http://localhost:6006)。使用`-R`（远程转发）让作业访问您机器上运行的服务。例如，要将本地数据库或 API 公开给作业：

```bash
# Make your local port 8080 reachable from inside the Job on port 8080
>>> ssh -R 8080:localhost:8080 6a2bd1f1871c005b5352ad31@ssh.hf.jobs
```

## 网络组

作业可以使用 `--network-group <name>` (CLI) 或 `network_group="<name>"` (Python API) 加入网络组。共享同一组的同一命名空间和资源组中的作业可以在每个端口上相互访问：`HF_NETWORK_GROUP_HOSTNAME` 解析为每个成员，`${HF_NETWORK_GROUP_PREFIX}<alias>` 解析为使用 `--network-alias <alias>` (CLI) 或 `network_aliases=[<alias>]` (Python API) 声明别名的成员。

这适用于 `hf jobs run` 和 `hf jobs uv run`。成员在准备好之前就可以解析，因此请重试进行连接。组名称和别名由小写字母数字和短划线组成，最多 46 和 34 个字符；作业的别名必须是唯一的。

### 命令行界面

```bash
# Start a server, reachable by the other members of the group as "master"
>>> hf jobs run --detach --network-group train --network-alias master python:3.12 python -m http.server 8000

# Start a client in the same group
>>> hf jobs run --detach --network-group train python:3.12 sh -c 'curl --retry 10 --retry-connrefused "http://${HF_NETWORK_GROUP_PREFIX}master:8000/"'
```

###Python

```python
>>> from huggingface_hub import run_job
>>> server = run_job(
...     image="python:3.12",
...     command=["python", "-m", "http.server", "8000"],
...     network_group="train",
...     network_aliases=["master"],
... )
>>> client = run_job(
...     image="python:3.12",
...     command=["sh", "-c", 'curl --retry 10 --retry-connrefused "http://${HF_NETWORK_GROUP_PREFIX}master:8000/"'],
...     network_group="train",
... )
```

多节点训练框架可以使用别名作为集合点主机，例如`torchrun --master_addr "${HF_NETWORK_GROUP_PREFIX}master"`。

## 超时

作业有一个默认超时（30 分钟），之后它们将自动停止。在运行模型训练等长时间运行的任务时，了解这一点很重要。

您可以在运行作业时使用 `--timeout` 参数指定自定义超时值。可以通过两种方式指定超时：

1. **作为数字**（解释为秒）：使用 `--timeout` 并传递以秒为单位的数字（这里 2 小时 = 7200 秒）：

```bash
>>> hf jobs uv run --timeout 7200 --with torch --flavor a10g-large train.py
```

2. **作为带有时间单位的字符串**：

或者使用 `--timeout` 并使用不同的时间单位：

```bash
>>> hf jobs uv run --timeout 2h --with torch --flavor a10g-large train.py
```

其他例子：

```bash
--timeout 30m    # 30 minutes
--timeout 1.5h   # 1.5 hours
--timeout 1d     # 1 day
--timeout 3600s  # 3600 seconds
```

支持的时间单位：
- `s` - 秒
- `m` - 分钟  
- `h` - 小时
- `d` - 天

> [!警告]
> 如果您不指定超时，则默认超时将应用于您的作业。对于模型训练等可能需要数小时的长时间运行的任务，请确保设置适当的超时以避免作业意外终止。

### 调度超时

在开始之前，作业会等待其硬件被调度。要限制失败前可以等待的时间，请在 [HTTP API](./jobs-reference#http-api) 中传递 `--scheduling-timeout` (CLI)、`scheduling_timeout=` (Python API) 或 `schedulingTimeoutSeconds`（在 `5s` 和 `1d` / 5–86400 秒之间；默认为 24​​ 小时）。它也适用于预定的作业：

```bash
>>> hf jobs uv run --flavor h200 --scheduling-timeout 10m train.py
```

调度超时与`--timeout`是分开的，它限制了作业启动后运行的时间。

## 重试

默认情况下，作业运行一次。使用 `--attempts <n>` (CLI) 或 `attempts=<n>` (Python API) 重试失败的作业。该数字包括第一次运行，因此 `--attempts 3` 最多允许重试两次：

```bash
>>> hf jobs uv run --attempts 3 --flavor a10g-large train.py
```

这适用于 `hf jobs run`、`hf jobs uv run` 及其预定变体。重试在同一作业 ID 下再次从头开始运行该命令。要让重试从上次尝试停止的位置恢复，请将检查点写入已安装的存储桶并让您的脚本从中恢复。请参阅“在作业上训练模型”中的[After it ends](./jobs-training#after-it-ends)。

## 命名空间

使用 `--namespace` 参数在您的组织帐户下运行作业。确保您使用有权在组织帐户下启动和管理作业的令牌登录。

```bash
>>> hf jobs uv run --namespace my-org-name python -c "print('Running in an org account')"
```

请注意，您可以手动传递具有正确权限的令牌：

```bash
>>> hf jobs uv run --namespace my-org-name --token hf_xxx python -c "print('Running in an org account')"
```

## 标签

向作业添加一个或多个标签，以添加一些带有 `-l` 或 `--label` 的元数据。
您可以稍后使用此类元数据来过滤网站上或 CLI 中的作业。

添加带有 `--label my-label` 的标签或带有 `--label key=value` 的键值标签。键和值可以包含字母、数字、`-` 和 `_`。
例如：

```bash
hf jobs uv run --label fine-tuning --label model=Qwen3-06B --label dataset=Capybara ...
```

请注意，多次使用相同的 `key` 会导致最后一个 `key=value` 覆盖并丢弃任何先前带有 `key` 的标签。

### 命名一个工作

为作业命名，以便更容易在 UI 中查找和识别。该名称存储为 `name` 标签，并且不必是唯一的。在 UI 中，作业将按名称分组。

```bash
hf jobs run --name daily-report python:3.12 python report.py
```如果您不通过 `--name`，作业将以其 Docker 映像或脚本加上命令的简短哈希值命名，因此同一命令的重新运行共享一个名称，而不同的命令会获得不同的名称（例如，`python-3-12-6b9d662c` 表示在 `python:3.12` 上运行的作业）。

### 更新标签

使用 `hf jobs labels` 更新现有作业上的标签。通过`--label`替换所有现有标签；单独通过 `--name` 可以保留它们：

```bash
# Replace the labels on a Job
hf jobs labels <job_id> --label env=prod --label team=ml

# Name an existing Job (keeps its other labels)
hf jobs labels <job_id> --name daily-report

# Remove all labels from a Job
hf jobs labels <job_id> --clear
```

### 使用 Docker 镜像
https://huggingface.co/docs/hub/jobs-images.md