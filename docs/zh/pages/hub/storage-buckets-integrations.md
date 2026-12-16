<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 存储桶集成

大多数工具已经可以通过以下两种方式之一使用存储桶：

- **基于 fsspec** 构建的 Python 库（pandas、Dask、PyArrow 等）通过 [⟦T30⟧ filesystem interface](/docs/huggingface_hub/guides/hf_file_system) 读取和写入 `hf://buckets/` 路径。
- **与 S3 通信的工具**（boto3、AWS CLI、rclone、DVC 等）针对 [S3-compatible API](./storage-buckets-s3) 工作。

本页面介绍具有内置存储桶支持的库，以及常见数据库的示例。对于安装和卷安装，请参阅[Access Patterns](./storage-buckets-access)。

## 熊猫

```python
import pandas as pd

df = pd.read_parquet("hf://buckets/username/my-bucket/data.parquet")
df.to_parquet("hf://buckets/username/my-bucket/output.parquet")
```

## 达斯克

Dask 延迟读取和写入，每个文件一个分区，因此您可以直接从存储桶处理大于内存的数据集：

```python
import dask.dataframe as dd

df = dd.read_parquet("hf://buckets/username/my-bucket/data/")
df.to_parquet("hf://buckets/username/my-bucket/output/")
```

更多信息请参见[Dask on the Hub](./datasets-dask)。

## 愚蠢

Daft 原生支持 `hf://buckets/` 路径，默认启用 [Xet-accelerated reads](https://docs.daft.ai/en/stable/connectors/huggingface/)：

```python
import daft
from daft.io import IOConfig, HuggingFaceConfig
from huggingface_hub import get_token

io_config = IOConfig(hf=HuggingFaceConfig(token=get_token()))
df = daft.read_parquet("hf://buckets/username/my-bucket/data.parquet", io_config=io_config)
```

## PyArrow

```python
import pyarrow.parquet as pq

table = pq.read_table("hf://buckets/username/my-bucket/data.parquet")
```

## PySpark

安装[⟦T32⟧](https://github.com/huggingface/pyspark_huggingface)后：

```python
df = (
    spark.read.format("huggingface")
    .option("data_files", '["data.parquet"]')
    .load("buckets/username/my-bucket")
)
```

更多信息请参见[PySpark on the Hub](./datasets-spark)。

## 🤗 数据集

```python
from datasets import load_dataset

ds = load_dataset("buckets/username/my-bucket", data_files=["data.parquet"])
```

## 数据库

[datatrove](https://github.com/huggingface/datatrove) 读者和作者接受 `hf://buckets/` 路径。 `HuggingFaceBucketWriter` 使用 Xet 上传大量输出：

```python
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import HuggingFaceBucketWriter

reader = ParquetReader(data_folder="hf://buckets/username/my-bucket/raw/")
writer = HuggingFaceBucketWriter(bucket="username/my-bucket", prefix="filtered")
```

有关更多信息，请参阅[datatrove README](https://github.com/huggingface/datatrove#hf-storage-buckets)。

## 乐机器人

[LeRobot](https://huggingface.co/docs/lerobot/main/en/training_dataset_streaming) 可以从存储桶中传输训练数据集。该存储桶必须在其根部保存完整的数据集（`meta/`、Parquet 和视频文件）：

```bash
lerobot-train \
  --dataset.repo_id=username/my-bucket \
  --dataset.repo_type=bucket \
  --dataset.streaming=true \
  --policy.type=act
```

## 扩散器`diffusers-cli run` 将其输出上传到`--push-to` 的存储桶。如果存储桶不存在，则创建该存储桶：

```bash
diffusers-cli run --model black-forest-labs/FLUX.1-dev --dtype bf16 \
  --pipeline-kwargs '{"prompt": "an astronaut riding a horse"}' \
  --push-to hf://buckets/username/my-bucket/outputs
```

有关更多信息，请参阅[Diffusers CLI guide](https://huggingface.co/docs/diffusers/using-diffusers/cli)。

## 追踪

当[Trackio](https://huggingface.co/docs/trackio)登录到空间时，它将运行数据存储在根据空间ID创建的存储桶中。将 `bucket_id` 传递给 `trackio.init()` 以使用您选择的存储桶。

## PyTorch 闪电

[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/reference/common/remote_fs) 可以将检查点保存到存储桶中并从中恢复。将 `ModelCheckpoint` 目录设置为 `hf://buckets/` 路径：

```python
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint

checkpoints = ModelCheckpoint(dirpath="hf://buckets/username/my-bucket/checkpoints", save_last=True)
trainer = L.Trainer(callbacks=[checkpoints])
trainer.fit(model, train_dataloader)

# Resume from the bucket
trainer.fit(model, train_dataloader, ckpt_path="hf://buckets/username/my-bucket/checkpoints/last.ckpt")
```

## PyIceberg

[PyIceberg](https://py.iceberg.apache.org/) 可以将 Iceberg 表存储在桶中。将目录的 `warehouse` 设置为 `hf://buckets/` 路径：

```bash
pip install "pyiceberg[hf,pyarrow,sql-sqlite]"
```

```python
import pyarrow as pa
from pyiceberg.catalog import load_catalog

catalog = load_catalog(
    "default",
    type="sql",
    uri="sqlite:///catalog.db",
    warehouse="hf://buckets/username/my-bucket/warehouse",
)

df = pa.table({"id": [1, 2, 3], "text": ["a", "b", "c"]})
catalog.create_namespace("default")
table = catalog.create_table("default.my_table", schema=df.schema)
table.append(df)
```

表数据和元数据进入存储桶。 SQLite 目录保留在本地。

## 检查人工智能

[Inspect AI](https://inspect.aisi.org.uk/)可以将评估日志直接写入存储桶——将其日志目录指向`hf://buckets/`路径（需要`huggingface_hub>=1.6.0`）。首先创建存储桶并进行身份验证（Inspect 不会为您创建它）：

```bash
hf auth login
hf buckets create username/my-bucket --private

export INSPECT_LOG_DIR=hf://buckets/username/my-bucket/eval-logs
inspect eval popularity.py --model openai/gpt-4
inspect view
```

详情请参阅[Inspect's eval logs guide](https://inspect.aisi.org.uk/eval-logs.html#sec-hugging-face-storage-buckets)。

## 开放路由器

[OpenRouter Broadcast](https://openrouter.ai/docs/guides/features/broadcast/hugging-face) 可以使用 [S3 credentials](./storage-buckets-s3#generating-s3-credentials) 将通过 OpenRouter 路由的请求跟踪发送到存储桶，每个请求都保存为单独的 JSON 文件。跟踪包含完整的提示和工具输出，因此请使用私有存储桶。请参阅 [OpenRouter Broadcast traces](./agent-traces#openrouter-broadcast-traces) 了解 Hub 如何显示它们。

## 天空飞行员[SkyPilot](https://docs.skypilot.co/) 跨 20 多个云、Kubernetes 和本地运行 AI 工作负载，并且可以使用 Hugging Face 存储作为后端 - 因此可以从每个云读取一个存储桶，而无需每个云复制。在 `file_mounts` 条目上设置 `store: hf` 以将存储桶挂载为可读写或将存储库挂载为只读：

```yaml
# qwen-sft.yaml — launch anywhere: sky launch qwen-sft.yaml --infra aws|gcp|...
resources:
  accelerators: H100:1

file_mounts:
  /base-model:
    source: hf://Qwen/Qwen2.5-3B           # model repo, read-only
    store: hf
    mode: MOUNT
  /data:
    source: hf://datasets/username/my-data@v1.0   # dataset repo, pinned to a tag, read-only
    store: hf
    mode: MOUNT
  /checkpoints:
    source: hf://buckets/username/qwen-sft   # bucket, read-write — checkpoints sync back
    store: hf
    mode: MOUNT

run: |
  python train.py --model /base-model --output_dir /checkpoints
```

验证一次 - `hf auth login`（或 `export HF_TOKEN=REDACTED 就是 SkyPilot 所需要的。它将您本地的 Hugging Face 令牌转发到每个云，因此存储桶和存储库安装会自动进行验证：

```bash
pip install "skypilot[huggingface]"
hf auth login                              # or: export HF_TOKEN=REDACTED
sky launch qwen-sft.yaml
```

如果您自己的 `run` 代码拉取门控存储库，请将 `--secret HF_TOKEN` 添加到启动命令中，以将令牌公开为环境变量。

> [!提示]
> `MOUNT` 和 `MOUNT_CACHED` 与 `hf` 的行为相同，并使用 [hf-mount](https://github.com/huggingface/hf-mount) FUSE 后端，该后端需要 glibc ≥ 2.34 和 `/dev/fuse` 的基础映像。裸虚拟机云同时提供这两种功能。 SkyPilot 的默认 Kubernetes 映像附带较旧的 glibc，因此设置较新的 `image_id`（例如 `docker:mirror.gcr.io/ubuntu:22.04`）。当前环境要求请参见[SkyPilot storage docs](https://docs.skypilot.co/en/latest/reference/storage.html)。

请参阅 [SkyPilot + Hugging Face storage blog post](https://huggingface.co/blog/skypilot-hf-storage) 了解基准测试和完整演练。

## 文件系统操作

对于直接文件操作，`huggingface_hub`公开了预实例化的[filesystem object](/docs/huggingface_hub/guides/hf_file_system)、`hffs`：

```python
from huggingface_hub import hffs

with hffs.open("buckets/username/my-bucket/hello.txt", "w") as f:
    f.write("Hello world!")

hffs.cp("buckets/username/my-bucket/hello.txt", "buckets/username/my-bucket/hello2.txt")
hffs.rm("buckets/username/my-bucket/hello2.txt")
files = hffs.ls("buckets/username/my-bucket")
text_files = hffs.glob("buckets/username/my-bucket/*.txt")
```

## 鸭数据库DuckDB 2.0 及更高版本通过 `httpfs` 扩展（并使用 `hf` 扩展进行写入）从 CLI 和每个客户端本地读取 `hf://buckets/` 路径：

```sql
SELECT * FROM 'hf://buckets/username/my-bucket/data/**/*.parquet' LIMIT 10;
COPY tbl TO 'hf://buckets/username/my-bucket/out.parquet';
```

有关私有存储桶和较旧的 DuckDB 版本，请参阅[Query with DuckDB](./storage-buckets-access#query-with-duckdb)。

## 其他语言

[OpenDAL](https://opendal.apache.org/) 为 Rust、Java、Go、JavaScript 等提供了类似的文件系统接口。

## 即将推出

更多库（包括 WebDataset）即将提供本机 `hf://` URL 支持。与此同时，所有这些现在都已通过 [S3-compatible API](./storage-buckets-s3) 发挥作用。

### 存储桶安全
https://huggingface.co/docs/hub/storage-buckets-security.md

# 存储桶：安全性与合规性

存储桶构建在与 Hugging Face Hub 相同的基础设施上，内置企业级安全性和合规性。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/storage-security-compliande-doc.png)

## 加密

存储在存储桶中的所有数据均使用 **AES-256** 加密进行静态加密。传输中的数据通过 **TLS** 进行保护。

## 访问控制

存储桶使用集线器的标准访问控制机制：- **SSO**：通过 [Single Sign-On](./security-sso) 通过组织的身份提供商进行身份验证
- **RBAC**：通过[Resource Groups](./security-resource-groups)的细粒度权限让您控制谁可以读取、写入或管理每个存储桶
- **令牌**：程序化访问通过具有范围权限的[User Access Tokens](./security-tokens)进行管理

## 审核日志

所有存储桶操作（上传、下载、删除和权限更改）都记录在您组织的 [Audit Logs](./audit-logs) 中，让您可以完整了解谁访问了什么以及何时访问。在 Enterprise Plus 计划中，[Audit Logs Streaming](./audit-logs-streaming) 还记录对组织的私有存储桶和存储库的文件访问。

## 数据驻留

存储桶数据存储在**美国和欧盟区域**。您可以在创建存储桶时选择数据所在的位置，并且 [pre-warming](./storage-buckets#pre-warming-and-cdn) 可以让您在特定的云区域中缓存更靠近计算的数据。

## 合规性

Hugging Face 拥有以下认证和合规标准：

![SOC 2](https://cdn-media.huggingface.co/marketing/pmh-page/soc2.png)![GDPR](https://cdn-media.huggingface.co/marketing/pmh-page/gdpr.png)

- **SOC 2 Type 2** 认证 — 主动监控和修补安全漏洞
- **GDPR** 合规 — 通过 [Enterprise Plans](https://huggingface.co/pricing) 提供数据处理协议

有关 Hugging Face 整体安全状况的更多详细信息，请参阅[Security](./security) 页面。如有疑问，请联系[security@huggingface.co](mailto:security@huggingface.co)。### 容器
https://huggingface.co/docs/hub/containers.md

# 容器存储库

容器存储库是 Hugging Face Hub 上用于 Docker 和其他 [OCI](https://opencontainers.org/) 镜像的存储库类型，由 Hugging Face 容器注册表 `cr.hf.co` 提供服务，并由 [Xet](./xet/index) 存储后端提供支持。它们位于您组织中的模型、数据集和空间旁边。

使用推荐的客户端[⟦T64⟧](#pushing-and-pulling-with-hf-containers)，或者使用 Docker 和任何其他 OCI 客户端推送和拉取镜像，并在 Hub 上浏览它们的标签。请访问 [hf.co/containers](https://huggingface.co/containers) 了解概述和精选特色容器。

> [!注意]
> 要启用容器存储库，请在 [personal settings](https://huggingface.co/settings/account#container-repos) 或组织的帐户设置中切换设置。

> [!提示]
> 图像会计入您组织的 Hub 存储空间。有关示例，请参阅 [Pricing](#pricing)，有关定价详细信息，请参阅 [hf.co/storage](https://huggingface.co/storage)。

## 为什么在 Hub 上托管容器- **在您的其余工作旁边**：图像存在于您的组织中，与您的其他存储库具有相同的成员、角色、可见性和 [User Access Tokens](./security-tokens)。没有单独的注册表帐户需要管理。
- **在您的 Hub 存储上**：图像计入您组织的 [storage](#pricing)（公共或私有），无需单独的注册表账单。
- **由 Hub 的 CDN 提供服务**：图层存储在 Xet 上，并通过 Hugging Face CDN 提供服务，无论您在何处运行它们，出口都包含在您的计划中。
- **标准注册表**：Docker、Podman、containerd 和 Kubernetes、crane、skopeo、ORAS、Helm 和 cosign 按原样工作，具有多架构镜像和引用者（签名、SBOM 和附加到镜像的其他工件）。
- **使用 `hf containers`** 更快：Hub 自己的客户端仅上传自上一版本以来更改的层部分，并直接从 Xet 提取层，无需解压缩。
- **为您清理**：没有标签指向的图像会自动删除，因此您的存储会遵循您标记的内容。

## 创建存储库

### 从 Hub UI

1. 导航至[huggingface.co/new-container](https://huggingface.co/new-container)。

2. 指定拥有存储库的组织。

3. 输入存储库名称和简短描述（可选）。4. 选择存储库是公共的还是私有的。

### 从 CLI

使用 [⟦T66⟧](#pushing-and-pulling-with-hf-containers)：

```bash
hf extensions install hf-containers
hf containers create my-org/my-app --private
```

添加 `--description` 作为其页面上显示的简短描述，添加 `--exist-ok` 以在存储库已存在时成功，并添加 `--resource-group-id` 将其放入 [Resource Group](./containers-access#access-control-with-resource-groups) 中。

### 来自 API

```bash
curl -X POST https://huggingface.co/api/containers/my-org/my-app \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"private": true}'
```

在推送之前创建存储库：推送到缺失的存储库会失败，并显示 `NAME_UNKNOWN`。谁可以拉和推遵循存储库的可见性以及每个成员在组织中或其资源组中的角色：请参阅[Access Control](./containers-access)。

## 浏览 Hub 上的图像

每个存储库在 Hub 上都有一个页面列出其标签，位于 `https://huggingface.co/containers/<owner>/<name>`。

例如，请参阅[official vLLM container page](https://huggingface.co/containers/vllm/vllm)。

![The vLLM container repository showing image tags, supported architectures, and a Docker pull command.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/containers/vllm-container-repo-light.png)

## 使用 `hf containers` 推拉

[⟦T73⟧](https://github.com/huggingface/hf-containers)，`hf` CLI 的扩展，是推荐的客户端。它在 [Xet](./xet/index) 上存储未压缩的层：推送仅上传自上一版本以来每层中更改的部分，而拉取则通过多个连接下载层并在到达时解压它们，无需解压任何内容。

```bash
hf extensions install hf-containers
hf auth login                                         # or set HF_TOKEN
hf containers build -t cr.hf.co/my-org/my-app:v2 .    # build from your Dockerfile and push
hf containers tag my-app cr.hf.co/my-org/my-app:v2    # or name a local image
hf containers push cr.hf.co/my-org/my-app:v2          # and push it
hf containers pull cr.hf.co/my-org/my-app:v2
hf containers run --rm cr.hf.co/my-org/my-app:v2      # pull if needed, then docker run
```

它使用您的 Hugging Face [User Access Token](./security-tokens)（`read` 来拉，`write` 来推），并且需要在 Linux 或 macOS 上使用 Docker 和 [containerd image store](https://docs.docker.com/engine/storage/containerd/)。任何客户端都可以拉取它推送的镜像，它也可以拉取任何客户端推送的镜像。由于 `hf containers` 存储未压缩的层，因此它推送的图像会获得与 `docker push` 不同的摘要。要保留 `docker push` 摘要，对于摘要固定的签名或部署，请使用 `hf containers push --preserve-digests`。它比较慢：然后将更改的图层完整上传，并拉解压缩它，就像`docker push`一样。

## 从其他注册表复制图像

`hf containers copy` 将另一个镜像（例如 Docker Hub、ghcr.io、quay.io 或registry.k8s.io）中的镜像引入容器存储库，而不是先将其拉入 Docker：

```bash
hf containers copy vllm/vllm-openai:v0.11.0 cr.hf.co/my-org/vllm-openai    # from Docker Hub, keeps the tag
hf containers copy registry.k8s.io/pause:3.10 cr.hf.co/my-org/pause:3.10
```

将源命名为`docker pull`：没有注册表主机，它位于 Docker Hub 上。对于私有源，请先使用`docker login`登录其注册表。目标存储库必须[exist](#creating-a-repository)；没有标签的目的地采用源的标签。多架构镜像的每个平台都会被复制。

为了优化 Xet 重复数据删除，层以未压缩的方式存储，就像 `hf containers push` 一样：副本获得与其源不同的摘要。要保留源的摘要，请使用`--preserve-digests`。

## 使用 Docker 和其他 OCI 客户端

该注册表适用于任何 OCI 客户端。使用您的 Hugging Face 用户名和 [User Access Token](./security-tokens) 作为密码登录：`read` 用于拉取，`write` 用于推送。无需登录即可拉取公共镜像。

```bash
echo $HF_TOKEN | docker login cr.hf.co -u <username> --password-stdin
docker tag my-app cr.hf.co/my-org/my-app:v1
docker push cr.hf.co/my-org/my-app:v1
docker pull cr.hf.co/my-org/my-app:v1
```其他 OCI 客户端的工作方式相同。 Helm 将图表名称附加到 URL：`helm push mychart-0.1.0.tgz oci://cr.hf.co/my-org` 推送到 `my-org/mychart`，它必须事先存在。

## 跑步时抱脸工作

[Jobs](./jobs) 无需登录即可运行公共和私有 Container Repos 中的镜像：`hf jobs run cr.hf.co/my-org/my-app:v1 <command>`。作业以运行图像的用户身份拉取图像，因此他们需要对存储库的读取权限。参见[Host your own image](./jobs-images#host-your-own-image)。

## 在 Job 中构建镜像

`hf containers build --job` 在 [Job](./jobs) 中构建您的映像并将其推送到容器存储库，因此您本地不需要 Docker。构建上下文必须位于 Hub 上、[bucket](./storage-buckets) 或模型、数据集或 Space 存储库中：

```bash
hf buckets create my-org/build-src --private
hf buckets sync ./app hf://buckets/my-org/build-src/app
hf containers create my-org/my-app --private
hf containers build --job --flavor t4-small -t cr.hf.co/my-org/my-app:v1 hf://buckets/my-org/build-src/app
```

## 从 Kubernetes 拉取

将 `read` 令牌存储在拉取机密中，然后从您的 pod 中引用它：

```bash
kubectl create secret docker-registry hf-registry \
  --docker-server=cr.hf.co \
  --docker-username=<username> \
  --docker-password=$HF_TOKEN
```

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: my-app
spec:
  containers:
    - name: my-app
      image: cr.hf.co/my-org/my-app:v1
  imagePullSecrets:
    - name: hf-registry
```

公共映像不需要拉取机密，但如果使用拉取机密，则会根据您帐户的速率限制（而不是集群的 IP 地址）拉取计数。使用 `hf containers` 推送的图像以相同的方式拉取。

## 从 GitHub Actions 推送要在不存储令牌的情况下进行推送，请在容器存储库的 **设置 → 受信任的发布者** 中为 GitHub 存储库添加 [trusted publisher](./trusted-publishers)。然后，该作业将其 OIDC ID 令牌交换为只能向该存储库推送和从中提取的令牌，并在 60 分钟后过期。将 `HF_OIDC_RESOURCE` 设置为存储库，并使用 [⟦T96⟧](#pushing-and-pulling-with-hf-containers) 进行推送：

```yaml
permissions:
  id-token: write  # lets the job request an OIDC token
  contents: read

steps:
  - uses: actions/checkout@v4
  - uses: docker/setup-docker-action@v5
    with:
      daemon-config: '{"features": {"containerd-snapshotter": true}}'  # hf containers needs the containerd image store
  - name: Install hf containers
    run: |
      curl -LsSf https://hf.co/cli/install.sh | bash
      echo "$HOME/.local/bin" >> "$GITHUB_PATH"
      "$HOME/.local/bin/hf" extensions install hf-containers
  - name: Build and push
    env:
      HF_OIDC_RESOURCE: containers/my-org/my-app
    run: hf containers build -t cr.hf.co/my-org/my-app:${{ github.sha }} .
```

要使用 Docker 推送，请将最后一步替换为使用交换的令牌进行登录，然后照常构建和推送：

```yaml
  - name: Log in to cr.hf.co
    env:
      HF_OIDC_RESOURCE: containers/my-org/my-app
    run: hf auth token | docker login cr.hf.co -u oauth2 --password-stdin
  - uses: docker/build-push-action@v7
    with:
      push: true
      tags: cr.hf.co/my-org/my-app:${{ github.sha }}
```

如果没有受信任的发布者，请将 `write` 令牌存储为存储库机密，并设置 `HF_TOKEN: ${{ secrets.HF_TOKEN }}` 而不是 `HF_OIDC_RESOURCE`。对于[read-only publisher](./trusted-publishers#read-only-repo-publishers)，代币只能拉取。

## 删除图像

在集线器上，使用图像或标签页面菜单中的“**删除此标签**”删除标签。使用[⟦T100⟧](#pushing-and-pulling-with-hf-containers)，通过摘要删除标签或图像（简称`rm`）：

```bash
hf containers remove cr.hf.co/my-org/my-app:v1                # the tag; prints the image's digest
hf containers remove cr.hf.co/my-org/my-app:v1 --image        # the tag, and its image unless something else references it
hf containers remove cr.hf.co/my-org/my-app@sha256:<digest>   # the image
```

删除其标签就足够了：[garbage collection](#garbage-collection) 会在几个小时后删除该图像。通过摘要删除它会立即删除它。如果某些内容仍然引用该图像，例如另一个标签，则会被拒绝并列出首先要删除的内容。删除多架构映像会将其平台映像留给垃圾回收。要删除存储库本身及其所有图像，请使用`hf containers delete my-org/my-app`：它首先询问，除非您通过`--yes`。

其他删除标签的客户端也可以工作，例如起重机：

```bash
crane delete cr.hf.co/my-org/my-app:v1
```

## 垃圾收集

注册表会直接或通过多架构镜像删除不再有标签指向的镜像，例如新推送后的前一个`latest`。它还会删除剩余图像未使用的图层。要继续通过摘要提取图像，请在其上保留标签。

## 限制

- 图像名称为`cr.hf.co/<namespace>/<name>`，小写。
- 层高达 100 GB，显示高达 4 MiB。
- 标签列表可能需要几秒钟的时间才能显示新标签。
- 将计数计入您的 [Hub rate limits](./rate-limits) 作为解析器请求：登录，以便它们计入您的帐户而不是您的 IP 地址。

## 定价

图像被视为拥有它们的组织的存储：私有存储库的私有存储，公共存储库的公共存储，与其模型、数据集和存储桶共享。每个存储库都计算一个层一次，无论有多少标签和图像使用它，都按照推送的大小：使用 `docker push` 和其他 OCI 客户端压缩，使用 `hf containers` 解压缩。要了解压缩和 Xet 重复数据删除之间的权衡，假设您在更新 100 MB 的依赖项后重建 2 GB 层。

- 使用`docker push`，压缩层占用更少的存储空间，但 Docker 会上传整个重建层，因为其摘要已更改。
- 通过`hf containers push`，Xet可以识别未压缩层中未更改的块。如果它可以重用其他 1.9 GB，则您上传大约 100 MB。重建层计入您组织的存储空间 2 GB。

将计数计入计划中包含的出口限额，如 [Download Analytics](./download-analytics) 中所示。

每个计划均包含私人存储：免费组织为 100 GB，团队和企业组织为每个席位 1 TB。除此之外，团队和企业组织每月每 TB 支付 18 美元，并按数量折扣；一个自由的组织需要升级。

对于[free tier](./storage-limits#storage-plans)以上的用法，请参阅[hf.co/storage](https://huggingface.co/storage)。有关一般计费信息，请参阅 [Billing](./billing) 文档。

### 访问控制
https://huggingface.co/docs/hub/containers-access.md