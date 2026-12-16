# Bucket Integrations

Most tools can already use a bucket, in one of two ways:

- **Python libraries built on fsspec** (pandas, Dask, PyArrow, and others) read and write `hf://buckets/` paths through the [`huggingface_hub` filesystem interface](/docs/huggingface_hub/guides/hf_file_system).
- **Tools that talk to S3** (boto3, the AWS CLI, rclone, DVC, and others) work against the [S3-compatible API](./storage-buckets-s3).

This page covers libraries with built-in bucket support, plus examples for common data libraries. For mounts and volume mounts, see [Access Patterns](./storage-buckets-access).

## pandas

```python
import pandas as pd

df = pd.read_parquet("hf://buckets/username/my-bucket/data.parquet")
df.to_parquet("hf://buckets/username/my-bucket/output.parquet")
```

## Dask

Dask reads and writes lazily, one partition per file, so you can process datasets larger than memory straight from a bucket:

```python
import dask.dataframe as dd

df = dd.read_parquet("hf://buckets/username/my-bucket/data/")
df.to_parquet("hf://buckets/username/my-bucket/output/")
```

See [Dask on the Hub](./datasets-dask) for more.

## Daft

Daft supports `hf://buckets/` paths natively, with [Xet-accelerated reads](https://docs.daft.ai/en/stable/connectors/huggingface/) enabled by default:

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

With [`pyspark_huggingface`](https://github.com/huggingface/pyspark_huggingface) installed:

```python
df = (
    spark.read.format("huggingface")
    .option("data_files", '["data.parquet"]')
    .load("buckets/username/my-bucket")
)
```

See [PySpark on the Hub](./datasets-spark) for more.

## 🤗 Datasets

```python
from datasets import load_dataset

ds = load_dataset("buckets/username/my-bucket", data_files=["data.parquet"])
```

## datatrove

[datatrove](https://github.com/huggingface/datatrove) readers and writers accept `hf://buckets/` paths. `HuggingFaceBucketWriter` uploads large outputs with Xet:

```python
from datatrove.pipeline.readers import ParquetReader
from datatrove.pipeline.writers import HuggingFaceBucketWriter

reader = ParquetReader(data_folder="hf://buckets/username/my-bucket/raw/")
writer = HuggingFaceBucketWriter(bucket="username/my-bucket", prefix="filtered")
```

See the [datatrove README](https://github.com/huggingface/datatrove#hf-storage-buckets) for more.

## LeRobot

[LeRobot](https://huggingface.co/docs/lerobot/main/en/training_dataset_streaming) can stream a training dataset from a bucket. The bucket must hold the full dataset (`meta/`, Parquet and video files) at its root:

```bash
lerobot-train \
  --dataset.repo_id=username/my-bucket \
  --dataset.repo_type=bucket \
  --dataset.streaming=true \
  --policy.type=act
```

## Diffusers

`diffusers-cli run` uploads its outputs to a bucket with `--push-to`. The bucket is created if it does not exist:

```bash
diffusers-cli run --model black-forest-labs/FLUX.1-dev --dtype bf16 \
  --pipeline-kwargs '{"prompt": "an astronaut riding a horse"}' \
  --push-to hf://buckets/username/my-bucket/outputs
```

See the [Diffusers CLI guide](https://huggingface.co/docs/diffusers/using-diffusers/cli) for more.

## Trackio

When [Trackio](https://huggingface.co/docs/trackio) logs to a Space, it stores run data in a bucket created from the Space ID. Pass `bucket_id` to `trackio.init()` to use a bucket you choose.

## PyTorch Lightning

[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/reference/common/remote_fs) can save checkpoints to a bucket and resume from them. Set the `ModelCheckpoint` directory to an `hf://buckets/` path:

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

[PyIceberg](https://py.iceberg.apache.org/) can store Iceberg tables in a bucket. Set the catalog's `warehouse` to an `hf://buckets/` path:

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

The table data and metadata go to the bucket. The SQLite catalog stays local.

## Inspect AI

[Inspect AI](https://inspect.aisi.org.uk/) can write evaluation logs directly to a bucket — point its log directory at an `hf://buckets/` path (requires `huggingface_hub>=1.6.0`). Create the bucket and authenticate first (Inspect won't create it for you):

```bash
hf auth login
hf buckets create username/my-bucket --private

export INSPECT_LOG_DIR=hf://buckets/username/my-bucket/eval-logs
inspect eval popularity.py --model openai/gpt-4
inspect view
```

See [Inspect's eval logs guide](https://inspect.aisi.org.uk/eval-logs.html#sec-hugging-face-storage-buckets) for details.

## OpenRouter

[OpenRouter Broadcast](https://openrouter.ai/docs/guides/features/broadcast/hugging-face) can send traces of the requests you route through OpenRouter to a bucket, each saved as a separate JSON file, using [S3 credentials](./storage-buckets-s3#generating-s3-credentials). The traces contain full prompts and tool output, so use a private bucket. See [OpenRouter Broadcast traces](./agent-traces#openrouter-broadcast-traces) for how the Hub displays them.

## SkyPilot

[SkyPilot](https://docs.skypilot.co/) runs AI workloads across 20+ clouds, Kubernetes, and on-prem, and can use Hugging Face storage as a backend — so one bucket is readable from every cloud with no per-cloud copies. Set `store: hf` on a `file_mounts` entry to mount a bucket read-write or a repo read-only:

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

Authenticate once - `hf auth login` (or `export HF_TOKEN=REDACTED is all SkyPilot needs. It forwards your local Hugging Face token to every cloud, so the bucket and repo mounts authenticate automatically:

```bash
pip install "skypilot[huggingface]"
hf auth login                              # or: export HF_TOKEN=REDACTED
sky launch qwen-sft.yaml
```

If your own `run` code pulls gated repos, add `--secret HF_TOKEN` to the launch command to also expose the token as an env var.

> [!TIP]
> `MOUNT` and `MOUNT_CACHED` behave identically for `hf` and use the [hf-mount](https://github.com/huggingface/hf-mount) FUSE backend, which needs a base image with glibc ≥ 2.34 and `/dev/fuse`. Bare-VM clouds provide both. SkyPilot's default Kubernetes image ships older glibc, so set a newer `image_id` (e.g. `docker:mirror.gcr.io/ubuntu:22.04`). See the [SkyPilot storage docs](https://docs.skypilot.co/en/latest/reference/storage.html) for the current environment requirements.

See the [SkyPilot + Hugging Face storage blog post](https://huggingface.co/blog/skypilot-hf-storage) for benchmarks and a full walkthrough.

## Filesystem operations

For direct file operations, `huggingface_hub` exposes a pre-instantiated [filesystem object](/docs/huggingface_hub/guides/hf_file_system), `hffs`:

```python
from huggingface_hub import hffs

with hffs.open("buckets/username/my-bucket/hello.txt", "w") as f:
    f.write("Hello world!")

hffs.cp("buckets/username/my-bucket/hello.txt", "buckets/username/my-bucket/hello2.txt")
hffs.rm("buckets/username/my-bucket/hello2.txt")
files = hffs.ls("buckets/username/my-bucket")
text_files = hffs.glob("buckets/username/my-bucket/*.txt")
```

## DuckDB

DuckDB 2.0 and later read `hf://buckets/` paths natively through the `httpfs` extension (and with the `hf` extension for writing), from the CLI and every client:

```sql
SELECT * FROM 'hf://buckets/username/my-bucket/data/**/*.parquet' LIMIT 10;
COPY tbl TO 'hf://buckets/username/my-bucket/out.parquet';
```

See [Query with DuckDB](./storage-buckets-access#query-with-duckdb) for private buckets and older DuckDB versions.

## Other languages

[OpenDAL](https://opendal.apache.org/) provides a similar filesystem interface for Rust, Java, Go, JavaScript, and more.

## Coming soon

Native `hf://` URL support is on the way for more libraries — including WebDataset. In the meantime, all of these already work today through the [S3-compatible API](./storage-buckets-s3).

### Bucket Security
https://huggingface.co/docs/hub/storage-buckets-security.md

# Storage Buckets: Security & Compliance

Storage Buckets are built on the same infrastructure that powers the Hugging Face Hub, with enterprise-grade security and compliance built in.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/storage-security-compliande-doc.png)

## Encryption

All data stored in buckets is encrypted at rest using **AES-256** encryption. Data in transit is protected via **TLS**.

## Access Control

Buckets use the Hub's standard access control mechanisms:

- **SSO**: Authenticate through your organization's identity provider via [Single Sign-On](./security-sso)
- **RBAC**: Fine-grained permissions through [Resource Groups](./security-resource-groups) let you control who can read, write, or admin each bucket
- **Tokens**: Programmatic access is managed through [User Access Tokens](./security-tokens) with scoped permissions

## Audit Logs

All bucket operations — uploads, downloads, deletions, and permission changes — are recorded in your organization's [Audit Logs](./audit-logs), giving you a full trail of who accessed what and when. On the Enterprise Plus plan, [Audit Logs Streaming](./audit-logs-streaming) also records file accesses to your organization's private buckets and repositories.

## Data Residency

Bucket data is stored in **US and EU regions**. You can choose where your data lives when creating a bucket, and [pre-warming](./storage-buckets#pre-warming-and-cdn) lets you cache data closer to your compute in specific cloud regions.

## Compliance

Hugging Face maintains the following certifications and compliance standards:

![SOC 2](https://cdn-media.huggingface.co/marketing/pmh-page/soc2.png) ![GDPR](https://cdn-media.huggingface.co/marketing/pmh-page/gdpr.png)

- **SOC 2 Type 2** certified — active monitoring and patching of security vulnerabilities
- **GDPR** compliant — data processing agreements available through [Enterprise Plans](https://huggingface.co/pricing)

For more details on Hugging Face's overall security posture, see the [Security](./security) page. For questions, contact [security@huggingface.co](mailto:security@huggingface.co).

### Containers
https://huggingface.co/docs/hub/containers.md

# Container Repos

Container Repos are a repo type on the Hugging Face Hub for Docker and other [OCI](https://opencontainers.org/) images, served by the Hugging Face container registry, `cr.hf.co`, and powered by the [Xet](./xet/index) storage backend. They live in your organization next to its models, datasets and Spaces.

Push and pull images with [`hf containers`](#pushing-and-pulling-with-hf-containers), the recommended client, or with Docker and any other OCI client, and browse their tags on the Hub. Visit [hf.co/containers](https://huggingface.co/containers) for an overview and a selection of featured containers.

> [!NOTE]
> To enable Container Repos, toggle the setting in your [personal settings](https://huggingface.co/settings/account#container-repos) or your organization's Account settings.

> [!TIP]
> Images count toward your organization's Hub storage. See [Pricing](#pricing) for examples, and [hf.co/storage](https://huggingface.co/storage) for pricing details.

## Why Host Containers on the Hub

- **Next to the rest of your work**: images live in your organization, with the same members, roles, visibility and [User Access Tokens](./security-tokens) as your other repos. There is no separate registry account to manage.
- **On your Hub storage**: images count toward your organization's [storage](#pricing), public or private, with no separate registry bill.
- **Served by the Hub's CDN**: layers are stored on Xet and served through the Hugging Face CDN wherever you run them, with egress included in your plan.
- **A standard registry**: Docker, Podman, containerd and Kubernetes, crane, skopeo, ORAS, Helm and cosign work as they are, with multi-arch images and referrers (signatures, SBOMs and other artifacts attached to an image).
- **Faster with `hf containers`**: the Hub's own client uploads only the parts of a layer that changed since the previous version, and pulls layers straight from Xet with nothing to decompress.
- **Cleaned up for you**: images that no tag points to are deleted automatically, so your storage follows what you tag.

## Creating a Repository

### From the Hub UI

1. Navigate to [huggingface.co/new-container](https://huggingface.co/new-container).

2. Specify the organization that owns the repository.

3. Enter a repository name and, optionally, a short description.

4. Choose whether the repository should be public or private.

### From the CLI

With [`hf containers`](#pushing-and-pulling-with-hf-containers):

```bash
hf extensions install hf-containers
hf containers create my-org/my-app --private
```

Add `--description` for the short description shown on its page, `--exist-ok` to succeed when the repository already exists, and `--resource-group-id` to put it in a [Resource Group](./containers-access#access-control-with-resource-groups).

### From the API

```bash
curl -X POST https://huggingface.co/api/containers/my-org/my-app \
  -H "Authorization: Bearer $HF_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"private": true}'
```

Create the repository before pushing: a push to a missing one fails with `NAME_UNKNOWN`. Who can pull and push follows the repository's visibility and each member's role in the organization, or in its Resource Group: see [Access Control](./containers-access).

## Browsing Images on the Hub

Every repository has a page on the Hub listing its tags, at `https://huggingface.co/containers/<owner>/<name>`.

As an example, see the [official vLLM container page](https://huggingface.co/containers/vllm/vllm).

![The vLLM container repository showing image tags, supported architectures, and a Docker pull command.](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/containers/vllm-container-repo-light.png)

## Pushing and Pulling with `hf containers`

[`hf containers`](https://github.com/huggingface/hf-containers), an extension of the `hf` CLI, is the recommended client. It stores layers uncompressed on [Xet](./xet/index): a push only uploads the parts of each layer that changed since the previous version, and a pull downloads layers over many connections and unpacks them as they arrive, with nothing to decompress.

```bash
hf extensions install hf-containers
hf auth login                                         # or set HF_TOKEN
hf containers build -t cr.hf.co/my-org/my-app:v2 .    # build from your Dockerfile and push
hf containers tag my-app cr.hf.co/my-org/my-app:v2    # or name a local image
hf containers push cr.hf.co/my-org/my-app:v2          # and push it
hf containers pull cr.hf.co/my-org/my-app:v2
hf containers run --rm cr.hf.co/my-org/my-app:v2      # pull if needed, then docker run
```

It uses your Hugging Face [User Access Token](./security-tokens) (`read` to pull, `write` to push) and needs Docker with the [containerd image store](https://docs.docker.com/engine/storage/containerd/), on Linux or macOS. Any client can pull the images it pushes, and it pulls images pushed by any client.

Because `hf containers` stores layers uncompressed, the images it pushes get different digests than with `docker push`. To keep the `docker push` digests, for signatures or deployments pinned by digest, use `hf containers push --preserve-digests`. It is slower: a changed layer is then uploaded in full, and pulls decompress it, as with `docker push`.

## Copying Images from Other Registries

`hf containers copy` brings an image from another registry, such as Docker Hub, ghcr.io, quay.io or registry.k8s.io, to a container repository, without pulling it into Docker first:

```bash
hf containers copy vllm/vllm-openai:v0.11.0 cr.hf.co/my-org/vllm-openai    # from Docker Hub, keeps the tag
hf containers copy registry.k8s.io/pause:3.10 cr.hf.co/my-org/pause:3.10
```

Name the source as for `docker pull`: without a registry host, it is on Docker Hub. For a private source, log in to its registry first with `docker login`. The destination repository must [exist](#creating-a-repository); a destination without a tag takes the source's tag. Every platform of a multi-arch image is copied.

To optimize for Xet deduplication, layers are stored uncompressed, like with `hf containers push`: the copy gets different digests than its source. To keep the source's digests, use `--preserve-digests`.

## Using Docker and Other OCI Clients

The registry works with any OCI client. Log in with your Hugging Face username and a [User Access Token](./security-tokens) as the password: `read` to pull, `write` to push. Public images can be pulled without logging in.

```bash
echo $HF_TOKEN | docker login cr.hf.co -u <username> --password-stdin
docker tag my-app cr.hf.co/my-org/my-app:v1
docker push cr.hf.co/my-org/my-app:v1
docker pull cr.hf.co/my-org/my-app:v1
```

Other OCI clients work the same way. Helm appends the chart name to the URL: `helm push mychart-0.1.0.tgz oci://cr.hf.co/my-org` pushes to `my-org/mychart`, which must exist beforehand.

## Running in Hugging Face Jobs

[Jobs](./jobs) can run images from public and private Container Repos without logging in: `hf jobs run cr.hf.co/my-org/my-app:v1 <command>`. The Job pulls the image as the user who runs it, so they need read access to the repository. See [Host your own image](./jobs-images#host-your-own-image).

## Build an image in a Job

`hf containers build --job` builds your image in a [Job](./jobs) and pushes it to a Container Repo, so you don't need Docker locally. The build context must be on the Hub, in a [bucket](./storage-buckets) or in a model, dataset or Space repo:

```bash
hf buckets create my-org/build-src --private
hf buckets sync ./app hf://buckets/my-org/build-src/app
hf containers create my-org/my-app --private
hf containers build --job --flavor t4-small -t cr.hf.co/my-org/my-app:v1 hf://buckets/my-org/build-src/app
```

## Pulling from Kubernetes

Store a `read` token in a pull secret, then reference it from your pods:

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

Public images need no pull secret, but with one, pulls count against your account's rate limits instead of your cluster's IP address. Images pushed with `hf containers` pull the same way.

## Pushing from GitHub Actions

To push without storing a token, add a [trusted publisher](./trusted-publishers) for your GitHub repository in the container repository's **Settings → Trusted Publishers**. The job then exchanges its OIDC ID token for a token that can only push to and pull from that repository, and expires after 60 minutes. Set `HF_OIDC_RESOURCE` to the repository, and push with [`hf containers`](#pushing-and-pulling-with-hf-containers):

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

To push with Docker instead, replace the last step with a login using the exchanged token, then build and push as usual:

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

Without a trusted publisher, store a `write` token as a repository secret and set `HF_TOKEN: ${{ secrets.HF_TOKEN }}` instead of `HF_OIDC_RESOURCE`. With a [read-only publisher](./trusted-publishers#read-only-repo-publishers), the token can only pull.

## Deleting Images

On the Hub, remove a tag using **Delete this tag** in its menu, on the image or tag's page. With [`hf containers`](#pushing-and-pulling-with-hf-containers), remove a tag, or an image by digest (`rm` for short):

```bash
hf containers remove cr.hf.co/my-org/my-app:v1                # the tag; prints the image's digest
hf containers remove cr.hf.co/my-org/my-app:v1 --image        # the tag, and its image unless something else references it
hf containers remove cr.hf.co/my-org/my-app@sha256:<digest>   # the image
```

Removing its tags is enough: [garbage collection](#garbage-collection) deletes the image a few hours later. Removing it by digest deletes it right away. If something still references the image, such as another tag, that is refused and lists what to remove first. Deleting a multi-arch image leaves its platform images to garbage collection.

To delete the repository itself, with all its images, use `hf containers delete my-org/my-app`: it asks first, unless you pass `--yes`.

Other clients that delete tags work too, such as crane:

```bash
crane delete cr.hf.co/my-org/my-app:v1
```

## Garbage Collection

The registry deletes images that no tag points to anymore, directly or through a multi-arch image, such as the previous `latest` after a new push. It also deletes the layers that no remaining image uses. To keep pulling an image by digest, keep a tag on it.

## Limits

- Image names are `cr.hf.co/<namespace>/<name>`, in lowercase.
- Layers up to 100 GB, manifests up to 4 MiB.
- Tag lists can take a few seconds to show a new tag.
- Pulls count toward your [Hub rate limits](./rate-limits) as resolver requests: log in so they count against your account rather than your IP address.

## Pricing

Images are billed as storage of the organization that owns them: private storage for private repositories, public storage for public ones, shared with its models, datasets and buckets. Each repository counts a layer once, however many tags and images use it, at the size it was pushed: compressed with `docker push` and other OCI clients, uncompressed with `hf containers`.

To see the **trade-off between compression and Xet deduplication**, say you rebuild a 2 GB layer after updating 100 MB of dependencies.

- With `docker push`, the compressed layer takes up less storage, but Docker uploads the whole rebuilt layer because its digest has changed.
- With `hf containers push`, Xet can recognize unchanged chunks in the uncompressed layer. If it can reuse the other 1.9 GB, you upload roughly 100 MB. The rebuilt layer counts as 2 GB toward your organization's storage.

Pulls count toward the egress allowance included in your plan, shown in [Download Analytics](./download-analytics).

Private storage is included in every plan: 100 GB for a free organization, and 1 TB per seat for Team and Enterprise organizations. Beyond it, Team and Enterprise organizations pay $18 per TB per month, with discounts at volume; a free organization needs to upgrade.

For usage above the [free tier](./storage-limits#storage-plans), see [hf.co/storage](https://huggingface.co/storage). For general billing information, see the [Billing](./billing) documentation.

### Access Control
https://huggingface.co/docs/hub/containers-access.md
