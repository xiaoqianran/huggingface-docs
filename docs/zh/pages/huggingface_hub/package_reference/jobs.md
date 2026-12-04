<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 显示已完成的作业
>>> hf jobs ls -a --status 已完成

# 显示正在运行或正在调度的作业
>>> hf jobs ls --status running,scheduling

# 显示名为 `training-v2` 的职位
>>> hf jobs ls -a --name Training-v2

# 显示带有 `model=Qwen3-06B` 标签的作业
>>> hf jobs ls -a --label model=Qwen3-06B

# 组合过滤器：运行标记为 `env=prod` 和 `team=ml` 的作业
>>> hf jobs ls --status running --label env=prod --label team=ml
```

By default `hf jobs ps` displays at most 100 Jobs to avoid bloating the terminal. Use `--limit` to change this, or `--limit 0` to show all of them:

```bash
# 显示最多 500 个职位
>>> hf 作业 ps -a --limit 500

# 显示所有职位（无限制）
>>> hf 作业 ps -a --limit 0
```

### Expose Job ports

Use `--expose` for a token-protected port and `--expose-public` for a port that should allow unauthenticated access. Both flags can be repeated and combined, and work with Docker, UV, and scheduled Jobs.

```bash
# 使用公共 HTTP 服务器启动作业
>>> hf 作业运行 --detach --expose-public 8000 python:3.12 python -m http.server 8000

# 替换正在运行的作业上的配置：端口 8000 是私有的，9000 是公共的
>>> hf 工作暴露 <job_id> 8000 --public 9000

# 关闭所有暴露的端口
>>> hf 作业暴露 <job_id> --clear
```

`hf jobs expose` takes token-protected ports as positional arguments and public ports with `--public`. It applies the change without rerunning the Job. Ports omitted from the replacement list are closed.

### SSH into a Job

Pass `--ssh` to `hf jobs run` (or `hf jobs uv run`) to make the Job's container reachable over SSH, then connect with `hf jobs ssh`:

```bash
# 在启用 SSH 的情况下启动作业
>>> hf jobs run --ssh --detach python:3.12 sleep Infinity

# 打开一个 SSH 会话
>>> hf 工作 ssh <job_id>

# 打印 SSH 命令而不是运行它
>>> hf jobs ssh <job_id> --dry-run# 使用特定的身份文件
>>> hf 工作 ssh <job_id> -i ~/.ssh/id_ed25519
```

Only users with write access to the Job's namespace are allowed in (the Job creator, or members of the owner organization), authenticated by an SSH public key registered at https://huggingface.co/settings/keys.

### Network groups

Pass `--network-group <name>` to `hf jobs run` (or `hf jobs uv run`) to let Jobs in the same namespace and resource group reach each other on every port. Inside each member, `$HF_NETWORK_GROUP_HOSTNAME` resolves to every Job in the group, and `${HF_NETWORK_GROUP_PREFIX}<alias>` to the members that claimed an alias with `--network-alias <alias>`:

```bash
# 启动一个服务器，组中的其他成员可以作为“master”访问
>>> hf jobs run --detach --network-group train --network-alias master python:3.12 python -m http.server 8000

# 在同一个组中启动一个客户端
>>> hf jobs run --detach --network-group train python:3.12 sh -c 'curl --retry 10 --retry-connrefused "http://${HF_NETWORK_GROUP_PREFIX}master:8000/"'
```

Members are resolvable before they are ready, so connect with retries. Group names and aliases are lowercase alphanumerics and dashes, 46 and 34 characters max.

### UV Scripts (Experimental)

Run UV scripts (Python scripts with inline dependencies) on HF infrastructure. UV scripts are Python scripts that include their dependencies directly in the file using a special comment syntax.

```bash
# 运行本地UV脚本（上传到您的`jobs-artifacts`存储桶）
>>> hf jobs uv run my_script.py

# 使用 GPU 运行
>>> hf jobs uv run --flavor t4-small ml_training.py

# 将参数传递给脚本
>>> hf jobs uv run process.py input.csv output.parquet

# 添加依赖项
>>> hf jobs uv run --with Transformers --with torch train.py

# 直接从 URL 运行脚本
>>> hf jobs uv run https://huggingface.co/datasets/username/scripts/resolve/main/example.py# 运行命令
>>> hf jobs uv run --with lighteval python -c 'import lighteval'
```

UV scripts are Python scripts that include their dependencies directly in the file using a special comment syntax. This makes them perfect for self-contained tasks that don't require complex project setups. Learn more about UV scripts in the [UV documentation](https://docs.astral.sh/uv/guides/scripts/).

Use `--` to pass conflicting options through to your script. Here, `--help` reaches `train.py`
rather than showing Jobs help:

```bash
>>> hf jobs uv run --flavor t4-small train.py -- --help
```

This also applies to the formatting flags: `hf jobs run`, `hf jobs uv run` and their `scheduled` variants consume `--format`, `--json` and `-q` wherever they appear, so use `--` when your script needs them.

#### Ship the launch config with the script

Some scripts only run correctly on a specific runtime: a given image, a GPU flavor, a system interpreter, etc. A script can carry that configuration with it in an optional `[tool.hf-jobs]` table in its PEP 723 header:

```python
# /// 脚本
# 需要-python = ">=3.11"
# 依赖项 = ["vllm", "数据集"]
#
# [工具.hf-工作]
# name = "无限制-ocr"
# image =“vllm/vllm-openai:unlimited-ocr”
# 味道 = "l4x1"
# python = "/usr/bin/python3"
# 超时=“2小时”
# env = { PYTHONPATH = "/usr/local/lib/python3.12/dist-packages", BATCH_SIZE = "64" }
# 秘密 = ["HF_TOKEN"]
# 标签 = { 任务 = "ocr" }
# 卷 = ["hf://datasets/org/pdfs:/input"]
# ///
```

`hf jobs uv run ocr.py in_ds out_ds` then launches with the right runtime, instead of silently running on a CPU image with the wrong interpreter. The table is invisible to a plain `uv run`: `[tool.*]` tables are part of PEP 723 and tools ignore the ones they don't own.

Supported keys, all optional: `image`, `flavor`, `python`, `timeout`, `name`, `namespace`, `env`, `secrets`, `labels`, `volumes`, `network_group` and `network_aliases`. They map to the flags of the same name (`name` is stored as the `name` label, `volumes` takes the same `hf://...:/MOUNT_PATH` specs as `-v`, `network_aliases` is a list of `--network-alias` values). An unknown key is an error rather than a silently dropped intent — a typo like `flavour` is exactly the failure this feature exists to prevent.

All values must be strings, including the values of `env` and `labels`: `-e BATCH_SIZE=64` translates to `env = { BATCH_SIZE = "64" }`, not `env = { BATCH_SIZE = 64 }` (TOML reads the latter as an integer and the table is rejected). The one exception is `timeout`, which also accepts an integer number of seconds (`timeout = 7200` is the same as `timeout = "2h"`).

Values from the script are *defaults*: an explicit flag always wins, and `env`, `secrets`, `labels` and `volumes` are merged entry by entry, so `-e` and `-v` can add to what the script declares:

```bash
# 相同的脚本，在更大的硬件上，带有一个额外的环境变量
>>> hf jobs uv run --flavor a10g-large -e BATCH_SIZE=64 ocr.py in_ds out_ds
```

`network_aliases` is the exception: the aliases a Job claims form a set, so `--network-alias` replaces the script's list instead of adding to it. Scheduled Jobs have no network group at all, so `hf jobs scheduled uv run` rejects a script that declares `network_group` or `network_aliases`.

`secrets` only lists secret *names*: values always come from the environment of whoever runs the script, never from the script itself (`HF_TOKEN` also resolves from `hf auth login`). A secret that is requested but not set locally is an error, rather than a Job silently receiving an empty value. With `--dry-run` it is shown as `<not set>` instead, so that the configuration of a script whose secrets are not provisioned yet remains visible.

Every run echoes the configuration it submits, marking the values that come from the script. Use `--dry-run` to print it without launching anything:

```bash
>>> hf jobs uv run --dry-run --flavor a10g-large ocr.py in_ds out_ds
警告：脚本的 [tool.hf-jobs] 表请求 HF_TOKEN：本地环境中的值将发送到作业。
作业配置：
  脚本ocr.py
  参数 in_ds out_ds
  图像 vllm/vllm-openai:unlimited-ocr （来自脚本）
  口味a10g-大
  python /usr/bin/python3 （来自脚本）
  超时 2 小时（来自脚本）env PYTHONPATH=/usr/local/lib/python3.12/dist-packages （来自脚本）
           BATCH_SIZE=64（来自脚本）
  秘密 HF_TOKEN=*** （来自脚本）
  卷 hf://datasets/org/pdfs:/input （来自脚本）
  标签任务=ocr（来自脚本）
           name=unlimited-ocr（来自脚本）
（试运行）作业未提交。
```

> [!TIP]
> This also works for scripts that live behind a URL: the script is downloaded once when the Job is submitted (to read its header) and shipped to the Job like a local script, instead of being downloaded again by the container. The URL must be reachable from your machine. Like local scripts, URL scripts use the reserved `/data` artifacts mount; use another mount path for your input volumes.

For `hf jobs scheduled uv run`, this pins the script to its content at creation time. Updating the source URL no longer changes future runs: recreate the scheduled Job to pick up a new version.

`--dry-run` is also available on `hf jobs run`, `hf jobs scheduled run` and `hf jobs scheduled uv run`. It skips submission and local volume uploads. Auto-generated names for both Docker and UV Jobs include the resolved launch configuration, so changing runtime settings or environment values changes the name.

### hf jobs scheduled

Schedule and manage jobs that will run on HF infrastructure.

The schedule should be one of `@annually`, `@yearly`, `@monthly`, `@weekly`, `@daily`, `@hourly`, or a CRON schedule expression (e.g., `"0 9 * * 1"` for 9 AM every Monday).

```bash
# 安排一个每小时运行的作业
>>> hf 作业计划运行 @hourly --name hourly-task python:3.12 python -c 'print("每小时运行一次！")'

# 使用 CRON 语法
>>> hf 作业计划运行 "*/5 * * * *" python:3.12 python -c 'print("每 5 分钟运行一次！")'

# 使用 GPU 进行调度
>>> hf 作业计划运行 @hourly --flavor a10g-small pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
... python -c '导入火炬； print(f"此代码使用以下 GPU 运行：{torch.cuda.get_device_name()}")'

# 安排UV脚本
>>> hf 作业计划 uv run @hourly --name hourly-script my_script.py
```

Use the same parameters as `hf jobs run` to pass environment variables, secrets, timeout, etc.

Manage scheduled jobs using

```bash
# 列出您活动的预定作业
>>> hf 工作安排 ls

# 与 `hf jobs ls` 相同的过滤器：--status、--label 和 --name
>>> hf 作业已安排 ls --all
>>> hf 作业已安排 ls --status 已暂停
>>> hf 作业计划 ls --name hourly-task --label env=prod# 检查作业的状态
>>> hf 工作安排检查 <scheduled_job_id>

# 暂停（暂停）预定的作业
>>> hf 作业计划暂停 <scheduled_job_id>

# 恢复预定的作业
>>> hf 工作预定简历 <scheduled_job_id>

# 更改未来的运行时间（周一 9:00）
>>> hf 作业计划重新安排 <scheduled_job_id> "0 9 * * 1"

# 触发计划作业立即运行（不更改计划）
>>> hf 作业计划触发器 <scheduled_job_id>

# 删除预定的作业
>>> hf 作业计划删除 <scheduled_job_id>
```

## hf sandbox

`hf sandbox` spins up isolated cloud machines built on Jobs: create one, run commands with live-streamed output, and copy files in and out. Any Docker image with `/bin/sh` works. See the [Sandboxes guide](./sandbox) for the Python API, and the [conceptual guide](../concepts/sandbox) for how it works under the hood.

> [!NOTE]
> Sandboxes are experimental, and their API and behavior may change without notice. Shared sandboxes are intended for
> workloads within the same trust boundary; use a dedicated sandbox for workloads that do not trust each other.

```bash
# 创建一个沙箱（等待它准备好，打印它的id）
>>> hf 沙箱创建
✓ 沙盒就绪 id=687f911eaea852de79c4a50a image=python:3.12 elapsed=6.0s

# 为底层Job附加标签
>>> hf sandbox create --labelcontroller-run=run-42 --label team=data-infra

# 在其中运行命令（输出是流式传输的，退出代码是传播的）
>>> hf 沙箱执行 687f911eaea852de79c4a50a -- python -c "print('hi')"
嗨

# 将文件复制入和复制出（docker 风格）
>>> hf 沙箱 cp data.csv 687f911eaea852de79c4a50a:/data/data.csv
>>> hf 沙箱 cp 687f911eaea852de79c4a50a:/app/results.json results.json# 终止沙箱
>>> 高频沙箱杀死 687f911eaea852de79c4a50a
```

Use `--flavor` to pick hardware (e.g. `a10g-small`) , `--idle-timeout` to bound the sandbox lifetime, and `-l` / `--label` to attach labels to its Job. To fan out many cheap CPU sandboxes, warm a pool with `hf sandbox pool create` and spawn into it with `hf sandbox create --pool <id>` (see the [Sandboxes guide](./sandbox#from-the-cli)).

### Pass environment variables and secrets to a sandbox

There are two separate channels, with different storage properties:

| channel     | flags                                | dedicated sandbox          | pooled sandbox (`--pool`)                                         |
| ----------- | ------------------------------------ | -------------------------- | ----------------------------------------------------------------- |
| environment | `-e` / `--env`, `--env-file`         | stored in the job metadata | delivered to the host at creation, not stored in the job metadata |
| secrets     | `-s` / `--secrets`, `--secrets-file` | encrypted server side      | **not available** — use `--env`                                   |

```bash
# 普通环境变量
>>> hf sandbox create -e LOG_LEVEL=debug --env-file .env

# Secrets，按名称从您的环境中读取（命令行上没有任何敏感内容）
>>> hf 沙箱创建 -s OPENAI_API_KEY -s HF_TOKEN

# 来自文件的秘密，或通过标准输入通过管道传输的秘密
>>> hf 沙箱创建 --secrets-file .env.secrets
>>> printf 'OPENAI_API_KEY=sk-...\n' | hf 沙箱创建 --secrets-file -
```

`-s KEY=value` works too, but the value lands in your shell history and in the process listing, so the CLI
warns about it on stderr, including in quiet mode. Pooled sandboxes reject `--secrets` outright: a pool has no
encrypted-secrets channel, and `hf sandbox create --pool <id> -s KEY=value` errors out with a pointer to
`--env`.

### Restrict network access

Pass `--network none` to block all outbound connections from the sandbox, or a comma-separated allowlist to allow only some destinations. Entries can be IP ranges, IPs and hostnames, with an optional port. Mounted volumes keep working. It works for pooled sandboxes too.

```bash
# 无法访问互联网
>>> hf 沙箱创建 --network none# 只有一个内部网络范围和Hub
>>> hf 沙箱创建 --network 10.0.0.0/8,huggingface.co:443
```

See [Sandboxes without internet access](./sandbox#sandboxes-without-internet-access) for details.

## hf webhooks

`hf webhooks` lets you manage webhooks on the Hugging Face Hub directly from the terminal. Webhooks allow you to listen for events (pushes, discussions, etc.) on repos, users, or organizations and trigger actions — either by pinging a remote URL or by running a Job on Hugging Face infrastructure.

### List webhooks

```bash
>>> hf webhooks ls
ID URL 已禁用的域名 已观看
wh-abc123 https://example.com/hook 错误的回购模型：bert-base-uncased
wh-def456 https://example.com/other-hook 错误的回购组织：HuggingFace
```

Use `--format json` for machine-readable output, or `-q` to print only IDs:

```bash
>>> hf webhooks ls --format json
>>> hf webhooks ls -q
```

### Get webhook info

```bash
>>> hf webhooks 信息 wh-abc123
```

Prints full webhook details as JSON.

### Create a webhook

Create a webhook that sends payloads to a URL:

```bash
>>> hf webhooks create --url https://example.com/hook --watch model:bert-base-uncased
>>> hf webhooks create --url https://example.com/hook --watch org:HuggingFace --watch model:gpt2 --domain repo
```

Or create a webhook that triggers a Job instead:

```bash
>>> hf webhooks 创建 --job-id 687f911eaea852de79c4a50a --watch 用户：julien-c
```

The source Job's secrets are not copied to the webhook. Use `--secrets` or `--secrets-file` (same syntax as `hf jobs run`) to pass them to the triggered Job. For example, `--secrets HF_TOKEN` passes your local Hugging Face token:

```bash
>>> hf webhooks 创建 --job-id 687f911eaea852de79c4a50a --watch 存储桶：my-org/my-bucket --secrets HF_TOKEN
```

The `--watch` option uses the format `type:name` where type is one of `model`, `dataset`, `space`, `bucket`, `org`, or `user`. It can be repeated to watch multiple items. Use `--domain` to filter events to `repo` or `discussion`, and `--secret` to set a signing secret.

### Update a webhook

```bash
>>> hf webhooks 更新 wh-abc123 --url https://new-url.com/hook --watch model:gpt2 --domain repo
```

Every update must include the complete watched list, domains, and destination (`--url` or `--job-id`), including values that are unchanged. `--watch` and `--domain` replace the entire existing lists.

To update the secrets of a Job-triggered webhook, pass `--job-id` together with `--secrets`. Listed secrets replace the stored values and all other secrets are kept:

```bash
>>> hf webhooks 更新 wh-abc123 --job-id 687f911eaea852de79c4a50a --watch 用户：julien-c --domain repo --secrets HF_TOKEN
```

### Enable / disable a webhook

```bash
>>> hf webhooks 启用 wh-abc123>>> hf webhooks 禁用 wh-abc123
```

### Delete a webhook

```bash
>>> hf webhooks 删除 wh-abc123
您确定要删除 webhook 'wh-abc123' 吗？ [是/否]：是
已删除 Webhook：wh-abc123
```

Use `--yes` to skip the confirmation prompt:

```bash
>>> hf webhooks 删除 wh-abc123 --yes
```

> [!TIP]
> All commands accept `--token` to override authentication. Use `--help` on any command to see all options.

## hf endpoints

Use `hf endpoints` to list, deploy, describe, and manage Inference Endpoints directly from the terminal.

```bash
# 列出命名空间中的端点
>>> hf 端点 ls

# 列出您可以部署的硬件
>>> 高频端点硬件

# 从模型目录部署端点
>>> hf 端点目录部署 --repo openai/gpt-oss-120b --name my-endpoint

# 从 Hugging Face Hub 部署端点
>>> hf 端点部署 my-endpoint --repo gpt2 --framework pytorch \
      --加速器CPU --地区欧盟\
      --实例大小 x2 --实例类型 intel-icl

# 列出目录条目
>>> hf 端点目录 ls

# 显示状态和元数据
>>> hf 端点描述 my-endpoint

# 暂停端点
>>> hf 端点暂停我的端点# 删除时不提示确认
>>> hf 端点删除 my-endpoint --yes
```

> [!TIP]
> Add `--namespace` to target an organization, `--token` to override authentication.

#### Find hardware to deploy on

`hf endpoints deploy` needs three hardware flags (`--accelerator`, `--instance-type` and `--instance-size`), and optionally `--region` (`us` or `eu`) to choose where it runs: the platform picks a cloud provider and cloud region there that offers the instance. `hf endpoints hardware` lists the valid combinations, with the regions each one is available in, the price per replica per hour in USD and the accelerator quota of your namespace:

```bash
>>> 高频端点硬件 --region eu
ACCELERATOR INSTANCE_TYPE INSTANCE_SIZE MEMORY_GB PRICE_PER_HOUR 配额可用性
----------- ------------- ------------- --------- -------------- ----- ------------
CPU 英特尔-spr x1 2.0 0.033 0/60 美国，欧盟
CPU 英特尔-spr x2 4.0 0.067 0/60 美国，欧盟
CPU 英特尔-spr x4 8.0 0.134 0/60 美国，欧盟
CPU 英特尔-spr x8 16.0 0.268 0/60 美国，欧盟
CPU 英特尔-spr x16 32.0 0.536 0/60 美国，欧盟
GPU nvidia-a10g x1 24 1.0 0/16 美国、欧盟（低）
GPU nvidia-t4 x1 16 0.5 1/30 美国，欧盟
提示：部署在其中之一上，例如： hf 端点部署 my-endpoint --repo <repo> --framework <framework> --accelerator cpu --instance-type intel-spr --instance-size x1 --region eu
```

The filter flags are the deploy flags (`--region`, `--accelerator`, `--instance-type`), so whatever you filter on is what you pass to `deploy`. Only hardware you can deploy on right now is listed: available in a region (the one given by `--region`, if any), not deprecated, and enough accelerator quota left in your namespace for one replica. `MEMORY_GB` is the RAM of a CPU instance and the accelerator memory of a GPU or Neuron one. `(low)` marks a region with low availability. Add `--all` to also see what is deprecated, temporarily unavailable or out of quota. `--format json` adds the remaining per-replica specs (architecture, number of accelerators, and vCPUs on CPU instances) and the status per region to each entry.

> [!TIP]
> Quota is per namespace, and it decides which rows are listed at all. If you are deploying into an organization, pass the same `--namespace` you will pass to `deploy` — otherwise you are looking at your personal quota, which can both hide hardware the organization can deploy on and show hardware it cannot.

#### Deploy a custom container

To deploy your own Docker image instead of a Hugging Face managed one, pass `--framework custom` together with `--custom-image`. The model repository is mounted at `/repository` inside the container. Use `--container-args` (and optionally `--container-command`) to pass a quoted launch string, `--env`/`--secrets` to inject environment variables, and `--type` to set the access type (`public`, `authenticated` or `private`):

```bash
>>> hf 端点部署 nex-n2-pro \
      --repo nex-agi/Nex-N2-Pro \
      --框架定制\
      --GPU加速器\--实例类型 nvidia-h200 --实例大小 x8 \
      --自定义图像 nexagi/sglang:v0.5.12 \
      --health-route /health --端口 30000 \
      --container-args "--reasoning-parser qwen3 --tool-call-parser qwen3_coder --mamba-scheduler-strategy extra_buffer --tp 8" \
      --env MODEL_ID=/存储库\
      --类型已验证
```

`--container-args` and `--container-command` are not limited to custom images: they map to `model.args` and `model.command` in the API payload, which apply to managed images as well. On an existing endpoint both flags replace the current value rather than adding to it, so pass the full list you want and use an empty string to clear it. Endpoints deployed from the catalog already come with tuned engine flags, so check `hf endpoints describe` before overwriting them:

```bash
>>> hf 端点更新 my-endpoint \
      --container-args“--启用自动工具选择--工具调用解析器lfm2”
```

#### Deploy a managed engine image

`--custom-image` alone deploys an arbitrary container. Add `--engine` to run it as one of the engines the API manages (`vllm`, `sglang`, `tgi`, `tei`, `llamacpp`, `hf-serve`, ...), which unlocks that engine's settings, including `--tensor-parallel-size` and `--data-parallel-size`. vLLM and SGLang default to one accelerator while the endpoint gets every accelerator of its instance, so leaving both unset would load the model onto one and idle the rest while still reporting healthy, which is why the API now rejects that configuration:

```bash
>>> hf 端点部署 gpt-oss-120b-vllm \
      --repo openai/gpt-oss-120b \
      --框架定制\
      --GPU加速器\
      --实例类型 nvidia-h200 --实例大小 x8 \
      --engine vllm --custom-image vllm/vllm-openai:v0.23.0 \
      --张量平行大小 8
```

This is not the same as `--container-args "... --tp 8"` above: `--tensor-parallel-size` writes into the engine's `model.image` config, which is what the API validates against the instance's accelerator count, while `--container-args` only appends a flag to the command line. Use `--container-args` for engine flags with no image field, and for plain custom containers, which have no parallelism fields.

To retune a running endpoint, pass the sizes on their own. `model.image` is sent as a whole and requires `url`, so the endpoint's current image is fetched and updated in place:

```bash
>>> hf端点更新gpt-oss-120b-vllm --tensor-parallel-size 4 --data-parallel-size 2
```

`hf endpoints update` also takes `--custom-image` and `--engine`, the only way to change an endpoint's image from the CLI. That path replaces `model.image` instead of patching it, so run `hf endpoints describe` first and pass back what you want to keep.

### hf endpoints catalog

Use `hf endpoints catalog` to interact with the Inference Endpoints Model Catalog. Deploy models directly from the catalog with optimized configurations.

Each catalog model comes with one or more *recipes*: a hardware and engine combination that has been tested for it. `hf endpoints catalog ls` prints one row per recipe, so a model with both a GPU and a Neuron recipe shows up twice:

```bash
# 列出可用的目录模型
>>> hf 端点目录 ls
REPO_ID 任务许可证加速器引擎 GGUF_FILE RECIPE_ID
----------------------------------- ------------------ ---------- ----------- -------- ----------------------------------------- -------------------------meta-llama/Llama-3.1-8B-指示文本生成 Llama 3.1 gpu vllm sizzling-biryani-g4xsi1ac
meta-llama/Llama-3.1-8B-指示文本生成 Llama 3.1 神经元 vllmNeuron artisanal-quinoa-yz9ynamx
bartowski/QwQ-32B-Preview-GGUF 文本生成 Apache 2.0 gpu llamacpp QwQ-32B-Preview-Q8_0.gguf Baked-orange-m863gx7d

# 缩小范围
>>> hf 端点目录 ls --engine vllm --task 文本生成 --search llama --limit 10
```

`--accelerator`, `--engine`, `--license`, `--task`, `--search` and `--limit` all filter server-side.

```bash
# 部署模型的默认配方
>>> hf 端点目录部署 --repo meta-llama/Llama-3.2-1B-Instruct

# 部署上面列出的精确配方
>>> hf 端点目录部署 --recipe artisanal-quinoa-yz9ynamx

# 使用自定义名称进行部署
>>> hf 端点目录部署 --repo meta-llama/Llama-3.2-1B-Instruct --name my-llama-endpoint
````

使用`--repo`，可以使用`--accelerator`（`cpu`、`gpu`、`neuron`）和`--gguf-file`（适用于每份有一个配方的型号）缩小默认配方范围。两者都与`--recipe`一起被拒绝，`--recipe`已经指定了一个配方。### 创建 CLI 扩展
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/cli-extensions.md