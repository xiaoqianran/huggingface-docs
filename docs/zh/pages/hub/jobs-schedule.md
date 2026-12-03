<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 安排工作

安排和管理将在 HF 基础设施上运行的作业。

将 `hf jobs scheduled uv run` 或 `hf jobs scheduled run` 与`@annually`、`@yearly`、`@monthly`、`@weekly`、`@daily`、`@hourly` 的计划或 CRON 计划表达式（例如，`"0 9 * * 1"` 每天上午 9 点）一起使用星期一）：

```bash
# Schedule a job that runs every hour
>>> hf jobs scheduled uv run @hourly python -c "print('This runs every hour!')"

# Use the CRON syntax
>>> hf jobs scheduled uv run "*/5 * * * *" python -c "print('This runs every five minutes!')"

# Schedule with GPU
>>> hf jobs scheduled uv run --flavor a10g-small --with torch @hourly python -c 'import torch; print(f"This code ran with the following GPU: {torch.cuda.get_device_name()}")'

# Schedule with a Docker image
>>> hf jobs scheduled run @hourly python:3.12 python -c "print('This runs every hour!')"

# Schedule a Python script with a label
>>> hf jobs scheduled uv run --label fine-tuning @hourly my_script.py

# Schedule a named job (names show up in the UI and do not have to be unique)
>>> hf jobs scheduled run --name hourly-task @hourly python:3.12 python -c "print('This runs every hour!')"
```

使用与`hf jobs uv run`和`hf jobs run`相同的参数来传递环境变量、秘密、超时、标签等。

默认情况下，当上一个运行仍在进行时，计划作业不会启动新的运行。该运行将被跳过，而不是排队。传递 `--concurrency` 让运行重叠，例如当运行时间可能比计划间隔长时：

```bash
>>> hf jobs scheduled uv run --concurrency @hourly my_script.py
```

通过`--suspend`创建暂停的计划作业，稍后使用`hf jobs scheduled resume`启动它。

使用 `hf jobs scheduled ps`、`hf jobs scheduled inspect`、`hf jobs scheduled labels`、`hf jobs scheduled suspend`、`hf jobs scheduled resume`、`hf jobs scheduled reschedule`、`hf jobs scheduled trigger` 和 `hf jobs scheduled delete` 管理计划作业：

```bash
# List your active scheduled jobs
>>> hf jobs scheduled ps

# List all your scheduled jobs (including suspended jobs)
>>> hf jobs scheduled ps -a

# Filter scheduled jobs by status, label, or name
>>> hf jobs scheduled ps --status suspended
>>> hf jobs scheduled ps --label env=prod --name hourly-task

# Inspect the status of a job
>>> hf jobs scheduled inspect <scheduled-job-id>

# Update labels on a scheduled job (replaces existing labels; pass --name alone to rename)
>>> hf jobs scheduled labels <scheduled-job-id> --label env=prod --label team=ml

# Suspend (pause) a scheduled job
>>> hf jobs scheduled suspend <scheduled-job-id>

# Resume a scheduled job
>>> hf jobs scheduled resume <scheduled-job-id>

# Change when a scheduled job runs (here, 9 AM every Monday)
>>> hf jobs scheduled reschedule <scheduled-job-id> "0 9 * * 1"

# Trigger a scheduled job to run right now (does not change the schedule)
>>> hf jobs scheduled trigger <scheduled-job-id>

# Delete a scheduled job
>>> hf jobs scheduled delete <scheduled-job-id>
```

### Webhook 自动化
https://huggingface.co/docs/hub/jobs-webhooks.md

# Webhook 自动化

Webhooks 允许您侦听 Hugging Face 上特定存储库或存储桶或属于特定用户/组织集（不仅仅是您的存储库，而是任何存储库）的所有存储库的新更改。

在 `huggingface_hub` Python 客户端中使用 `create_webhook` 创建一个 Webhook，当 Hugging Face 存储库中发生更改时触发作业：

```python
from huggingface_hub import create_webhook

# Example: Creating a webhook that triggers a Job
webhook = create_webhook(
    job_id=job_id,
    watched=[{"type": "user", "name": "your-username"}, {"type": "org", "name": "your-org-name"}],
    domains=["repo", "discussion"],
    secret="your-secret"
)
```要在向 [bucket](./storage-buckets) 添加或删除文件时运行作业，请监视存储桶：

```python
webhook = create_webhook(
    job_id=job_id,
    watched=[{"type": "bucket", "name": "your-username/your-bucket"}],
    domains=["repo"],
    secrets={"HF_TOKEN": "hf_***"},
)
```

有关完整示例，请参阅[Process new files in a bucket with Jobs](./webhooks-guide-bucket-jobs)。

Webhook 使用以下环境变量触发作业：

- `WEBHOOK_PAYLOAD`：JSON 字符串形式的完整 Webhook 负载
- `WEBHOOK_REPO_ID`：存储库或存储桶名称（例如，`user/repo-name`）
- `WEBHOOK_REPO_TYPE`：存储库类型（`model`、`dataset`、`space` 或 `bucket`）
- `WEBHOOK_SECRET`：webhook 秘密（如果已配置）
- `WEBHOOK_ID`：交付的唯一标识符，在该交付的重试中保持稳定

> [!警告]
> Webhook 运行不会保留作业的卷或其秘密。传递Job需要的秘密，例如`HF_TOKEN`，在`create_webhook`中使用`secrets=`。要从 Webhook 运行 UV 脚本，请使用 `hf jobs run <image> uv run <url>` 定义您的作业，否则 `hf jobs uv run` 会将脚本上传到 Webhook 运行没有的卷。

Webhook 负载包含多个字段，以下是一些有用的字段：

```
- event:
  - action: one of "create", "delete", "move", "update"
  - scope: string
- repo:
  - owner: string
  - headSha: string (not sent for buckets)
  - name: string
  - type: one of "dataset", "model", "space", "bucket"
- updatedFiles: for bucket file changes, the list of added, deleted, and metadata-updated files (action: "add", "delete", or "metadata")
```

您可以在 [⟦T45⟧ Webhooks documentation](https://huggingface.co/docs/huggingface_hub/en/guides/webhooks) 中找到有关 webhooks 的更多信息。

### 参考
https://huggingface.co/docs/hub/jobs-reference.md