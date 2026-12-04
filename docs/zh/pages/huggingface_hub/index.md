<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 或独立的 DuckDB CLI（自制软件：macOS/Linux）
>>> 酿造安装 duckdb
```

## hf spaces

Use `hf spaces` to list Spaces on the Hub and get detailed information about a specific Space.

### List Spaces

```bash
# 列出热门空间
>>> hf 空格 ls

# 搜索空间
>>> hf space ls --search "3d"

# 按喜欢程度排序
>>> hf space ls --sort likes --limit 10
```

When called with a Space ID, `hf spaces ls` lists files in that Space repo:

```bash
# 列出 Space 存储库中的文件
>>> hf 空间 ls victor/deepsite

# 以树状视图递归列出文件
>>> hf 空间 ls victor/deepsite --tree -R -h
```

### Get Space info

```bash
>>> hf 空间信息 victor/deepsite
```

### Get Space card

Use `hf spaces card` to fetch the Space card (README) for a Space. By default, prints the full card content to stdout.

```bash
# 全卡（元数据+文本）
>>> hf 空间卡 mteb/排行榜

# 只是卡元数据（来自 YAML frontmatter）
>>> hf 空间卡 mteb/leaderboard --metadata

# JSON 格式的卡片元数据
>>> hf 空格卡 mteb/leaderboard --metadata --format json

# 只是文本正文（没有 YAML frontmatter）
>>> hf 空间卡 mteb/排行榜 --text
```

> [!TIP]
> Pausing or restarting a Space tears down its container, so anything written to the ephemeral filesystem is lost. To persist data across restarts, mount a Volume or bucket with `hf spaces volumes set` (run `hf spaces volumes --help` for details).

### Pause a Space

Use `hf spaces pause` to pause a Space when you are not using it (paused time is not billed). Restart it later with `hf spaces restart`.

```bash
>>> hf 空格暂停用户名/我的空间
```

### Restart a Space

Use `hf spaces restart` to restart a Space. Pass `--factory-reboot` to rebuild the Space from scratch without using the build cache.

```bash
>>> hf space 重新启动用户名/my-space
>>> hf space restart username/my-space --factory-reboot
```

### Wait for a Space

Use `hf spaces wait` to block until a Space finishes building/starting and reaches a settled stage. Exits with code 0 if the Space is `RUNNING`, or non-zero otherwise (e.g. `BUILD_ERROR`). Handy for scripting after a restart or hardware change.

```bash
>>> hf space 等待用户名/我的空间

# 有超时
>>> hf space 等待用户名/我的空间 --timeout 5m# 链重启
>>> hf 空间重新启动用户名/我的空间 && hf 空间等待用户名/我的空间
```

### List available hardware

Use `hf spaces hardware` to list all available hardware options for Spaces, including pricing.

```bash
>>> 高频空间硬件
```

### Check your ZeroGPU quota

Use `hf spaces zero-gpu quota` to check how much of your [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) quota is left and when it resets. This is useful to track your usage when calling ZeroGPU Spaces from scripts, apps or agents.

```bash
>>> hf 空间零 GPU 配额
✓ ZeroGPU 配额（以 GPU 秒为单位）
  剩余：1810
  基数：2400
  重置时间：2026-09-30T18:12:03+00:00
  超额使用：0

>>> hf 空间零 GPU 配额 --format json
{“剩余”：1810，“基数”：2400，“resets_at”：“2026-09-30T18：12：03 + 00：00”，“overquota_used”：0}
```

If your quota is running low, the command suggests purchasing credits from your [billing settings](https://huggingface.co/settings/billing?add-credits=true) to keep using ZeroGPU beyond the daily quota (PRO, Team and Enterprise users only).

### Update Space settings

Use `hf spaces settings` to update the settings of a Space.

```bash
>>> hf 空间设置 username/my-space --sleep-time 3600
>>> hf 空间设置 username/my-space --hardware t4-medium
```

- `--sleep-time`: idle time in seconds before the Space sleeps. Use `-1` to never sleep. Only available on upgraded hardware (see the [Spaces sleep time docs](https://huggingface.co/docs/hub/spaces-gpus#sleep-time)).
- `--hardware`: hardware flavor (e.g. `cpu-basic`, `t4-medium`, `l4x4`). Run `hf spaces hardware` to see all options.

### Manage Space secrets

Use `hf spaces secrets ls` to list secrets on a Space, `hf spaces secrets add` to add or update one or more secrets, and `hf spaces secrets delete` to remove one. Pass `--secrets-file PATH` to load secrets from a `.env`-style file. Existing keys are overwritten.

```bash
>>> hf 空间秘密 ls 用户名/我的空间
>>> hf 空间秘密添加用户名/我的空间 -s OPENAI_API_KEY=sk-...
>>> hf 空间秘密添加用户名/我的空间 --secrets-file .env.secrets
>>> hf 空间秘密删除用户名/我的空间 OPENAI_API_KEY --yes
```

> [!NOTE]
> Secret values are write-only so `hf spaces secrets ls` shows keys, descriptions, and update timestamps, but never the secret values themselves.

### Manage Space environment variables

Use `hf spaces variables` to manage non-secret environment variables on a Space. Unlike secrets, variables are readable, so `ls` shows both keys and values. Pass `--env-file PATH` on `add` to load from a `.env`-style file.

```bash
>>> hf 空间变量 ls 用户名/我的空间
>>> hf 空间变量添加用户名/我的空间 -e MODEL_ID=gpt2 -e MAX_TOKENS=512
>>> hf 空间变量添加 username/my-space --env-file .env
>>> hf 空间变量删除用户名/我的空间 MAX_TOKENS --yes
```

### SSH into a Space (Dev Mode)

Use `hf spaces ssh` to open an SSH session into a Space's Dev Mode container. If Dev Mode is not enabled, the CLI will prompt you to enable it (or use `--auto` to skip the prompt).

Your SSH public key must be registered [in your settings](https://huggingface.co/settings/keys). See the [Dev Mode documentation](https://huggingface.co/docs/hub/spaces-dev-mode) for more details.

```bash
# 通过 SSH 连接到空间
>>> hf 空间 ssh 用户名/我的空间# 打印 SSH 命令而不运行它
>>> hf space ssh 用户名/my-space --dry-run

# 如果禁用，则自动启用开发模式
>>> hf space ssh 用户名/my-space --auto

# 使用特定的 SSH 密钥
>>> hf 空间 ssh 用户名/my-space -i ~/.ssh/id_ed25519
```

## hf papers

Use `hf papers` to list, search, get structured info, and read the markdown content of papers on the Hub.

### List papers

```bash
# 列出最近的日报
>>> 高频论文 LS

# 列出热门论文
>>> hf 论文 ls --sort=trending

# 列出特定日期的论文
>>> 高频论文 ls --date=2025-01-23

# 列出今天的报纸
>>> hf 论文 ls --date=today

# 列出特定一周的论文
>>> 高频论文 ls --week=2025-W09

# 列出特定月份的论文
>>> 高频论文 ls --month=2025-02

# 列出特定用户提交的论文
>>> hf 论文 ls --submitter=akhaliq

# 限制结果
>>> hf 论文 ls --sort=trending --limit=5
```

### Search papers

```bash
# 按关键字搜索论文
>>> hf论文搜索“视觉语言”

# 限制搜索结果
>>> hf论文搜索“扩散模型”--limit=10# 输出为 JSON
>>> hf论文搜索“注意”--format=json
```

### Get paper info

```bash
# 获取论文的结构化元数据（返回 JSON）
>>> 高频论文信息 2601.15621
```

### Read paper as markdown

```bash
# 以 Markdown 形式读取全文内容
>>> hf论文阅读2601.15621
```

## hf discussions

Use `hf discussions` to manage discussions and pull requests on Hub repositories directly from your terminal. You can list, view, create, comment on, close, reopen, and merge both discussions and PRs. For a full guide on how the Hub's community features work, see the [Discussions and Pull Requests guide](./community).

### List discussions

To list open discussions and PRs on a repository, pass the repo ID to `hf discussions list` (or its shorthand `hf discussions ls`):

```bash
>>> hf 讨论列表 用户名/我的模型
```

You can narrow the results by kind (`discussion` or `pull_request`), status (`open`, `closed`, `merged`, or `all`), or author:

```bash
>>> hf 讨论列表 用户名/我的模型 --kind pull_request --status 已合并
>>> hf 讨论列表 用户名/我的模型 --author alice
```

For scripting, use `--format json` to get structured output, or `--quiet` to print only discussion numbers (one per line):

```bash
>>> hf 讨论列表 用户名/my-model --format json
>>> hf 讨论 ls 用户名/我的模型 --quiet
```

### Get info for a discussion or PR

To inspect a specific discussion or PR, pass the repo ID and the discussion number:

```bash
>>> hf 讨论信息 用户名/我的模型 5
```

The output contains the discussion metadata (title, status, author, etc.) together with the full list of conversation events. To display the diff of a pull request, use `hf discussions diff` instead.

Use `--format json` for machine-readable output, and set `NO_COLOR=1` to strip ANSI colors when piping to other tools.

### Create a discussion or PR

To open a new discussion, provide a title with `--title`. You can optionally include a description inline with `--body`, or load it from a file with `--body-file`:

```bash
>>> hf 讨论 create username/my-model --title "Bug report"
>>> hf Discussion create username/my-model --title "功能请求" --body "请添加 X"
>>> hf 讨论 create username/my-model --title "Report" --body-file report.md
```

To create a pull request instead of a plain discussion, add the `--pull-request` flag:

```bash
>>> hf 讨论创建用户名/我的模型 --title "修复拼写错误" --pull-request
```

### Comment on a discussion or PR

Add a comment to an existing discussion or PR by specifying its number. The comment body can be passed inline with `--body`, read from a file with `--body-file`, or piped from stdin using `--body-file -`:

```bash
>>> hf 讨论 comment username/my-model 5 --body "感谢报告！"
>>> hf 讨论评论 username/my-model 5 --body-file review.md
>>> 回显“LGTM” | hf 讨论评论用户名/我的模型 5 --body-file -
```

### Edit a comment

Edit an existing comment in place by passing the discussion number and the comment ID. Comment IDs can be retrieved with `hf discussions info`:

```bash>>> hf 讨论 edit username/my-model 5 abc123 --body “更新评论。”
>>> hf 讨论 编辑用户名/my-model 5 abc123 --body-filefixed.md
```

### Attach images and videos

Pass `--attach` to `hf discussions create`, `comment` or `edit` to upload an image, video or audio file and embed it in the body, as when you drag a file into the comment box on the Hub. If the body already references the file, as in `![Before the fix](./before.png)`, the reference points to the uploaded file. Otherwise, the file is appended to the body. To set the alt text of an appended image, add it after a `#`:

```bash
>>> hf Discussion create username/my-model --title "修复渲染" --pr --body "Before: ![Before the fix](./before.png)" --attach ./before.png --attach "./after.png#修复后"
>>> hf 讨论 comment username/my-model 5 --body "Here is a demo:" --attach demo.mp4
```

Supported formats are PNG, JPEG, GIF, WebP, MP4, MOV, WebM, MP3 and WAV, up to 10MB (50MB for videos).

### Close, reopen, and merge

You can close a discussion or PR with `hf discussions close`. By default, you will be prompted for confirmation. Pass `--yes` to skip the prompt, and `--comment` to leave a closing message:

```bash
>>> hf 讨论关闭 用户名/my-model 5
>>> hf 讨论关闭用户名/我的模型 5 --yes --comment "已解决"
```

To reopen a previously closed discussion, use `hf discussions reopen`:

```bash
>>> hf 讨论重新打开用户名/我的模型 5 --yes
```

To merge a pull request, use `hf discussions merge`:

```bash
>>> hf 讨论合并用户名/我的模型 5 --yes
```

### Rename and diff

You can rename a discussion by providing the new title:

```bash
>>> hf 讨论 重命名用户名/我的模型 5“更新的标题”
```

To view the diff of a pull request directly in your terminal, use `hf discussions diff`:

```bash
>>> hf 讨论 diff 用户名/我的模型 5
```

## hf repos

`hf repos` lets you list, create, duplicate, delete, move repositories, update their settings, and delete files on the Hugging Face Hub. It also includes subcommands to manage branches and tags.

### List repos

Use `hf repos ls` to list all your repositories (models, datasets, spaces, and buckets) with storage information, sorted by storage usage. By default, only the first 30 repos are shown:

```bash
# 列出您的所有存储库（前 30 个）
>>> hf 仓库 ls
存储库类型 更新可见性 存储占总量的 %
------------------------ ------- ---------- ---------- -------- ----------
用户名/bucket-raw 存储桶 2026-04-29 公开 1.7 TB 72.3%
用户名/我的模型 模型 2026-05-06 公共 4.8 GB 18.1%用户名/我的数据集 数据集 2024-09-14 私人 598.4 MB 5.2%
提示：显示 42 个存储库中的 30 个。使用`--limit 0`列出所有。
```

Filter by repository type, search by name, or adjust the limit:

```bash
# 只列出模型
>>> hf repos ls --type 模型

# 按名称搜索
>>> hf repos ls --搜索“bert”

# 列出来自组织的存储库
>>> hf repos ls --namespace my-org

# 组合过滤器
>>> hf repos ls --namespace my-org --type dataset --search "train"

# 列出所有仓库（无限制）
>>> hf repos ls --limit 0
```

Use `--format json` for scripting or `-q` for IDs only. When piping, use `--limit 0` to export all repos:

```bash
>>> hf repos ls --limit 0 --format json | jq '.[].id'
>>> hf 仓库 ls -q
```

### Create a repo

```bash
>>> hf 存储库创建 Wauplin/my-cool-model
已在 Hub 上成功创建 Wauplin/my-cool-model。
您的存储库现已在 https://huggingface.co/Wauplin/my-cool-model 上提供
```

Create a private dataset or a Space:

```bash
>>> hf repos 创建 my-cool-dataset --repo-type dataset --private
>>> hf repos 创建 my-gradio-space --repo-type space --sdk gradio
```

Use `--exist-ok` if the repo may already exist, and `--resource-group-id` to target an Enterprise resource group.

Create a repo in a specific region:

```bash
>>> hf repos 创建 my-model --region us
```

### Duplicate a repo

Use `hf repos duplicate` to copy an existing model, dataset, or Space to your account (or to an organization). The copy happens on the server and preserves the git history:

```bash
>>> hf repos 重复 openai/gdpval --type 数据集
>>> hf repos 重复 openai/gdpval myorg/my-gdpval --type dataset --private
```

The LFS/Xet files of the new repo may still be copied in the background after the command returns. In that case, a warning is printed and downloading these files from the new repo may fail until the copy is complete.

### Delete a repo

```bash
>>> hf 存储库删除 Wauplin/my-cool-model
```

Datasets and Spaces:

```bash
>>> hf repos 删除 my-cool-dataset --repo-type 数据集>>> hf repos 删除 my-gradio-space --repo-type space
```

### Move a repo

```bash
>>> hf 存储库移动旧命名空间/我的模型 新命名空间/我的模型
```

### Update repo settings

```bash
>>> hf 存储库设置 Wauplin/my-cool-model --gate auto
>>> hf 存储库设置 Wauplin/my-cool-model --private
>>> hf 存储库设置 Wauplin/my-cool-model --public
```

- `--gated`: one of `auto`, `manual`, `false`
- `--private` / `--public`: set repository privacy

### Delete files from a repo

The `hf repos delete-files <repo_id>` sub-command allows you to delete files from a repository. Here are some usage examples.

Delete a folder:

```bash
>>> hf repos 删除文件 Wauplin/my-cool-model 文件夹/
从存储库中正确删除文件。提交：https://huggingface.co/Wauplin/my-cool-mo...
```

Delete multiple files:

```bash
>>> hf repos 删除文件 Wauplin/my-cool-model file.txt 文件夹/pytorch_model.bin
从存储库中正确删除文件。提交：https://huggingface.co/Wauplin/my-cool-mo...
```

Use wildcard patterns to delete sets of files. Patterns are Standard Wildcards (globbing patterns) as documented [here](https://tldp.org/LDP/GNU-Linux-Tools-Summary/html/x11655.htm). The pattern matching is based on [`fnmatch`](https://docs.python.org/3/library/fnmatch.html).

> [!WARNING]
> Note that `fnmatch` matches `*` across path boundaries, unlike traditional Unix shell globbing. For example, `"data/*.json"` will match both `data/file.json` **and** `data/subdir/file.json`. To match only files in the immediate directory, you need to list them explicitly or use more specific patterns.

```bash
>>> hf repos 删除文件 Wauplin/my-cool-model "*.txt" "folder/*.bin"
从存储库中正确删除文件。提交：https://huggingface.co/Wauplin/my-cool-mo...
```

To delete files from a repo you must be authenticated and authorized. By default, the token saved locally (using `hf auth login`) will be used. If you want to authenticate explicitly, use the `--token` option:

```bash
>>> hf repos delete-files --token=hf_**** Wauplin/my-cool-model file.txt
```

### hf repos branch

Use `hf repos branch` to create and delete branches for repositories on the Hub.

```bash
# 创建一个分支
>>> hf repos 分支创建 Wauplin/my-cool-model dev

# 从特定修订版创建分支
>>> hf repos 分支创建 Wauplin/my-cool-model release-1 --revision refs/pr/104# 删除分支
>>> hf repos 分支删除 Wauplin/my-cool-model dev
```

> [!TIP]
> All commands accept `--repo-type` (one of `model`, `dataset`, `space`) and `--token` if you need to authenticate explicitly. Use `--help` on any command to see all options.

## hf resource-groups

Resource groups let organizations control which members can access a given set of repos, collections and blog posts. To learn more, check out the [Hub documentation](https://huggingface.co/docs/hub/en/security-resource-groups).

> [!WARNING]
> Resource groups are a paid feature, available to organizations on the Team & Enterprise plans. See the [Hub documentation](https://huggingface.co/docs/hub/en/security-resource-groups).

### Assign an item to a resource group

Use `hf resource-groups assign` to assign an item (a repo, a collection or a blog post) to a resource group, one item per call. The group ID is the last part of the group's URL in your organization settings (e.g. `https://huggingface.co/organizations/my-org/settings/resource-groups/66980ecfc1e12a49c8f0e42d`). An item belongs to at most one resource group: an item that is already in another group is moved to this one. Use `hf resource-groups unassign` to remove an item from its group.

```bash
>>> hf 资源组分配 66980ecfc1e12a49c8f0e42d my-org/my-model
>>> hf 资源组分配 66980ecfc1e12a49c8f0e42d my-org/my-data --type 数据集
>>> hf 资源组取消分配 my-org/my-data --type 数据集
```

The default type is `model`. Use `--type` for a `dataset`, `space`, `bucket`, `container`, `collection` (pass the collection slug) or `blog` (pass `<namespace>/<slug>`).

Taking an item out of a group (unassigning or moving it) requires being an admin of that group or of the organization. Adding it requires the admin, write or contributor role in the target group. Fine-grained tokens need the "Write to resource groups" permission on the organization.

### Manage resource groups

Use `hf resource-groups ls`, `info`, `create`, `update` and `delete` to manage the resource groups of an organization. Groups are passed by their 24-character hexadecimal ID, shown by `hf resource-groups ls`.

```bash
# 列出您管理的组（如果您是组织管理员，则为所有组）
>>> hf 资源组 ls --org my-org

# 显示群组：描述、自动加入、支出限制、成员和资源
>>> hf 资源组信息 66980ecfc1e12a49c8f0e42d --org my-org

# 创建一个包含成员、存储库和自动加入的组
>>> hf 资源组创建研究 --org my-org --description "研究团队" \
    --用户爱丽丝：管理员 --用户鲍勃：写入\
    --repo my-org/my-model --repo 数据集/my-org/my-data \
    --自动连接读取 --自动连接范围 read_plus

# 重命名并设置支出限额（以美分为单位），或删除一个
>>> hf 资源组更新 66980ecfc1e12a49c8f0e42d --org my-org --name ml-research --spend-limit 总计=50000 --spend-limit jobs=10000
>>> hf 资源组更新 66980ecfc1e12a49c8f0e42d --org my-org --no-spend-limit 作业# 删除它（它的项目保留在组织中，没有组）
>>> hf 资源组删除 66980ecfc1e12a49c8f0e42d --org my-org --yes
```

Members, invitations and per-group settings are not supported by the CLI yet.

## hf cache

Use `hf cache` to manage your local Hugging Face cache directory. The cache stores models, datasets, Spaces and kernels downloaded from the Hub.

```bash
# 列出缓存的存储库
>>> hf 缓存 ls

# 列出缓存的修订版本
>>> hf 缓存 ls --revisions

# 从缓存中删除特定项目
>>> hf 缓存 rm 型号/gpt2

# 删除未引用的修订
>>> hf 缓存修剪

# 验证缓存文件校验和
>>> hf 缓存验证 gpt2
```

### hf cache ls

Use `hf cache ls` to inspect what is stored locally in your Hugging Face cache. By default it aggregates information by repository:

```bash
>>> hf 缓存 ls
ID 大小 LAST_ACCESSED LAST_MODIFIED REFS
--------------------------- -------- ------------- ------------- -----------
dataset/nyu-mll/glue 157.4M 2天前 2天前 主脚本
型号/LiquidAI/LFM2-VL-1.6B 3.2G 4 天前 4 天前 主要
model/microsoft/UserLM-8b 32.1G 4 天前 4 天前 main找到 3 个存储库，总共 5 个修订版，磁盘大小为 35.5G。
```

Add `--revisions` to drill down to specific snapshots, and chain filters to focus on what matters:

```bash
>>> hf 缓存 ls --filter "大小>30g" --revisions
ID 修订大小 LAST_MODIFIED REFS
------------------------ ---------------------------------------------------- -------- ------------- ----
model/microsoft/UserLM-8b be8f2069189bdf443e554c24e488ff3ff6952691 32.1G 4 天前 主要

找到 1 个存储库，总共 1 个修订版，磁盘大小为 32.1G。
```

The command supports several output formats for scripting: `--format json` prints structured objects and `--quiet` prints only IDs. Use `--sort` to order entries by `accessed`, `modified`, `name`, or `size` (append `:asc` or `:desc` to control order), and `--limit` to restrict results to the top N entries. Combine these with `--cache-dir` to target alternative cache locations. See the [Manage your cache](./manage-cache) guide for advanced workflows.

Delete cache entries selected with `hf cache ls -q` by piping the IDs into `hf cache rm`:

```bash
>>> hf 缓存 rm $(hf 缓存 ls --filter "访问>1y" -q) -y
即将删除2个repo，总计5.31G。
  - model/meta-llama/Llama-3.2-1B-Instruct（整个仓库）
  - model/hexgrad/Kokoro-82M（整个仓库）
删除了 2 个存储库和 2 个修订版；释放了5.31G。
```

### hf cache rm

`hf cache rm` removes cached repositories, individual revisions or single files. Pass one or more repo IDs (`model/bert-base-uncased`), `hf://` URIs, or revision hashes:

```bash
>>> hf缓存rm型号/LiquidAI/LFM2-VL-1.6B
即将删除 1 个 repo，总计 3.2G。
  - 模型/LiquidAI/LFM2-VL-1.6B（整个存储库）
继续删除吗？ [是/否]：是
删除了 1 个存储库和 2 个修订版；释放了3.2G。
```

Repo-level `hf://` URIs are also supported:

```bash
>>> hf 缓存 rm hf://models/openai-community/gpt2 --dry-run
即将删除 1 个 repo，总计 1.1G。
  - model/openai-community/gpt2（整个仓库）
试运行：没有删除任何文件。
```

To remove a single file instead of a whole repository, for example one GGUF quantization, pass an `hf://` file URI. The file is removed from every cached revision of the repo, and its blob is deleted only if no other cached file still references it:

```bash>>> hf 缓存 rm hf://models/unsloth/gemma-3-27b-it-GGUF/gemma-3-27b-it-Q4_K_M.gguf --dry-run
即将删除1个文件，总计16.5G。
  - 模型/unsloth/gemma-3-27b-it-GGUF@3f4b5c1d2e6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c/gemma-3-27b-it-Q4_K_M.gguf
试运行：没有删除任何文件。
```

The revision stays usable, and a deleted file is downloaded again the next time it is needed. Paths must match exactly: folders and glob patterns are not supported, and file targets cannot be mixed with repositories or revisions in the same call.

Mix repositories and specific revisions in the same call. Use `--dry-run` to preview the impact, or `--yes` to skip the confirmation prompt—handy in automated scripts:

```bash
>>> hf 缓存 rm 型号/t5-small 8f3ad1c --dry-run
即将删除 1 个 repo(s) 和 1 个 revision(s)，总计 1.1G。
  - 型号/t5-小：
      8f3ad1c【主】1.1G
试运行：没有删除任何文件。
```

When working outside the default cache location, pair the command with `--cache-dir PATH`.

### hf cache prune

`hf cache prune` is a convenience shortcut that reclaims space taken by cache garbage: every detached (unreferenced) revision (keeping only revisions still reachable through a branch or tag), any leftover `.incomplete` files from interrupted downloads, and shared blobs no longer referenced by any cached repo:

```bash
>>> hf 缓存修剪
即将删除 3 个未引用的修订版和 2 个不完整的下载（总共 2.4G）。
  - 型号/t5-小：
      1c610f6b [参考/pr/1] 820.1M
      d4ec9b72 [（分离）] 640.5M
  - 数据集/谷歌/弗勒斯：
      2b91c8dd [（分离）] 937.6M
继续吗？ [是/否]：是
删除了 3 个未引用的修订版和 2 个不完整的下载；释放2.4G。
```

`.incomplete` files are partial downloads left behind when a download is interrupted. They are not tracked by `hf cache ls`/`rm` (which work at the revision level), so `hf cache ls` points them out with a hint and `hf cache prune` removes them automatically.

As with the other cache commands, `--dry-run`, `--yes`, and `--cache-dir` are available. Refer to the [Manage your cache](./manage-cache) guide for more examples.

### hf cache verify

Use `hf cache verify` to validate local files against their checksums on the Hub. You can verify either a cache snapshot or a regular local directory.

Examples:

```bash
# 验证缓存中模型的主要版本
>>> hf 缓存验证 deepseek-ai/DeepSeek-OCR

# 验证特定版本
>>> hf 缓存验证 deepseek-ai/DeepSeek-OCR --revision refs/pr/5
>>> hf 缓存验证 deepseek-ai/DeepSeek-OCR --revision ef93bf4a377c5d5ed9dca78e0bc4ea50b26fe6a4

# 验证私有仓库
>>> hf 缓存验证我/私有模型 --token hf_***# 验证数据集
>>> hf 缓存验证 karpathy/fineweb-edu-100b-shuffle --repo-type 数据集

# 验证本地目录中的文件
>>> hf 缓存验证 deepseek-ai/DeepSeek-OCR --local-dir /path/to/repo
```

By default, the command warns about missing or extra files. Use flags to turn these warnings into errors:

```bash
>>> hf 缓存验证 deepseek-ai/DeepSeek-OCR --fail-on-missing-files --fail-on-extra-files
```

On success, you will see a summary:

```文字
✅ 在 ~/.cache/huggingface/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6 中验证了“deepseek-ai/DeepSeek-OCR”（模型）的 13 个文件
  所有校验和都匹配。
```

If mismatches are detected, the command prints a detailed list and exits with a non-zero status.

### hf repos tag

Use `hf repos tag` to create, list, and delete tags for repositories on the Hub.

```bash
# 创建标签
>>> hf repos 标签创建 my-model v1.0

# 列出标签
>>> hf repos 标签列表 my-model# 删除一个标签
>>> hf repos 标签删除 my-model v1.0
```

### Tag a model

To tag a repo, you need to provide the `repo_id` and the `tag` name:

```bash
>>> hf repos 标签创建 Wauplin/my-cool-model v1.0
您即将在模型 Wauplin/my-cool-model 上创建标签 v1.0
在 Wauplin/my-cool-model 上创建的标签 v1.0
```

### Tag a model at a specific revision

If you want to tag a specific revision, you can use the `--revision` option. By default, the tag will be created on the `main` branch:

```bash
>>> hf repos 标签创建 Wauplin/my-cool-model v1.0 --revision refs/pr/104
您即将在模型 Wauplin/my-cool-model 上创建标签 v1.0
在 Wauplin/my-cool-model 上创建的标签 v1.0
```

### Tag a dataset or a Space

If you want to tag a dataset or Space, you must specify the `--repo-type` option:

```bash
>>> hf repos 标签创建 bigcode/the-stack v1.0 --repo-type 数据集
您将在数据集 bigcode/the-stack 上创建标签 v1.0
在 bigcode/the-stack 上创建的标签 v1.0
```

### List tags

To list all tags for a repository, use the `list` (or `ls`) subcommand:

```bash
>>> hf repos 标签列表 Wauplin/gradio-space-ci --repo-type space
空间 Wauplin/gradio-space-ci 的标签：
0.2.2
0.2.1
0.2.0
0.1.2
0.0.2
0.0.1
```

### Delete a tag

To delete a tag, use the `delete` subcommand:

```bash
>>> hf repos 标签删除 Wauplin/my-cool-model v1.0
您即将删除模型 Wauplin/my-cool-model 上的标签 v1.0
继续吗？ [是/否] 是
Wauplin/my-cool-model 上的标签 v1.0 已删除
```

You can also pass `-y` to skip the confirmation step.

## hf env

The `hf env` command prints details about your machine setup. This is useful when you open an issue on [GitHub](https://github.com/huggingface/huggingface_hub) to help the maintainers investigate your problem.

```bash
>>> 高频环境

将以下文本复制并粘贴到您的 GitHub 问题中。-huggingface_hub版本：1.0.0.rc6
- 平台：Linux-6.8.0-85-generic-x86_64-with-glibc2.35
- Python版本：3.11.14
- 在 iPython 中运行？：否
- 在笔记本中运行？：否
- 在 Google Colab 中运行？：否
- 在 Google Colab Enterprise 中运行？：否
- 令牌路径？：/home/wauplin/.cache/huggingface/token
- 已保存令牌？：True
- 我是谁？：沃普林
- 配置 git 凭证助手：store
- 安装方式：未知
- 火炬：不适用
- httpx2：2.0.0
- hf_xet：1.1.10
- 渐变：5.41.1
- 张量板：不适用
- 尾翼：2.11.7
- 端点：https://huggingface.co
- HF_HUB_CACHE：/home/wauplin/.cache/huggingface/hub
- HF_ASSETS_CACHE：/home/wauplin/.cache/huggingface/assets
- HF_TOKEN_PATH：/home/wauplin/.cache/huggingface/token
- HF_STORED_TOKENS_PATH：/home/wauplin/.cache/huggingface/stored_tokens
- HF_HUB_OFFLINE：假
- HF_HUB_DISABLE_TELEMETRY：假
- HF_HUB_DISABLE_PROGRESS_BARS：无
- HF_HUB_DISABLE_SYMLINKS_WARNING：假
- HF_HUB_DISABLE_EXPERIMENTAL_WARNING：假
- HF_HUB_DISABLE_IMPLICIT_TOKEN：假
- HF_HUB_DISABLE_XET：假
- HF_HUB_DISABLE_SHARED_BLOBS：假
- HF_HUB_ETAG_TIMEOUT：10
- HF_HUB_DOWNLOAD_TIMEOUT：10
```

## hf jobs

Run compute jobs on Hugging Face infrastructure with a familiar Docker-like interface.

`hf jobs` is a command-line tool that lets you run anything on Hugging Face's infrastructure (including GPUs and TPUs!) with simple commands. Think `docker run`, but for running code on A100s.

**For a general overview of Jobs and pricing, see the [Hub Jobs documentation](https://huggingface.co/docs/hub/jobs).** For Python API usage alongside the CLI, see the [Run and manage Jobs guide](./jobs).

```bash
# 直接运行Python代码>>> hf jobs run --name hello-world python:3.12 python -c 'print("来自云端的你好！")'

# 无需任何设置即可使用 GPU
>>> hf 作业运行 --flavor a10g-small pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
... python -c“导入火炬；打印（torch.cuda.get_device_name（））”

# 在组织帐户中运行
>>> hf jobs run --namespace my-org-name python:3.12 python -c 'print("在组织帐户中运行")'

# 从拥抱脸部的空间逃跑
>>> hf 作业运行 hf.co/spaces/lhoestq/duckdb duckdb -c 'select "hello world"'

# 使用 `uv` 运行 Python 脚本（实验）
>>> hf jobs uv run --name my-script my_script.py
```

> [!TIP]
> **Hugging Face Jobs** are available to any user or organization with [pre-paid credits](https://huggingface.co/settings/billing).

### Quick Start

#### 1. Run your first job

```bash
# 运行一个简单的Python脚本
>>> hf 作业运行 python:3.12 python -c 'print("来自 HF 计算的你好！")'
```

This command runs the job and shows the logs. You can pass `--detach` to run the Job in the background and only print the Job ID. Add `-q` to print the Job ID alone, which is handy to capture it in a script:

```bash
>>> JOB_ID=$(hf jobs run -dq python:3.12 python train.py)
>>> hf 作业等待“$JOB_ID”
```

#### 2. Check job status

```bash
# 列出正在运行的作业
>>> 高频工作 LS
# 列出所有作业
>>> hf 作业 ls -a

# 检查作业的状态
>>> 高频工作检查 <job_id>

# 查看作业日志
>>> hf 作业日志 <job_id># 查看正在运行的作业的资源使用统计信息和指标
>>> 高频工作统计
# 查看某些作业的资源使用统计信息和指标
>>> hf 职位统计 [job_ids]...
# 关注实时统计数据直到作业完成
>>> hf 职位统计 -f [job_ids]...

# 取消作业
>>> hf 工作取消 <job_id>

# 等待一个或多个作业完成（仅当所有作业成功完成时退出代码 0）
>>> hf 工作等待 <job_id> [<job_id>...]

# 等待所有当前正在运行的作业
>>> hf 作业 ls -q | xargs hf 作业等待
```

Non-detached `hf jobs run` and `hf jobs wait` exit with a non-zero code if a Job fails, so you can chain commands with `&&`:

```bash
>>> hf jobs run python:3.12 python train.py && echo "训练成功"
```

#### 3. Run on GPU

You can also run jobs on GPUs or TPUs with the `--flavor` option. For example, to run a PyTorch job on an A10G GPU:

```bash
# 使用 A10G GPU 检查 PyTorch CUDA
>>> hf 作业运行 --flavor a10g-small pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel \
... python -c '导入火炬； print(f"此代码使用以下 GPU 运行：{torch.cuda.get_device_name()}")'
```

Running this will show the following output!

```bash
此代码在以下 GPU 上运行：NVIDIA A10G
```

Use `--` to separate Jobs options from arguments passed to your command or script.
Jobs does not interpret options after `--`.

```bash
>>> hf jobs run --flavor cpu-basic python:3.12 -- python --help
```

That's it! You're now running code on Hugging Face's infrastructure.

### Common Use Cases

- **Model Training**: Fine-tune or train models on GPUs (T4, A10G, A100) without managing infrastructure
- **Synthetic Data Generation**: Generate large-scale datasets using LLMs on powerful hardware
- **Data Processing**: Process massive datasets with high-CPU configurations for parallel workloads
- **Batch Inference**: Run offline inference on thousands of samples using optimized GPU setups
- **Experiments & Benchmarks**: Run ML experiments on consistent hardware for reproducible results
- **Development & Debugging**: Test GPU code without local CUDA setup

### Pass Environment variables and Secrets

You can pass environment variables to your job using

```bash
# 传递环境变量
>>> hf jobs run -e FOO=foo -e BAR=bar python:3.12 python -c 'import os; print(os.environ["FOO"], os.environ["BAR"])'
```

```bash
# 从本地 .env 文件传递环境>>> hf jobs run --env-file .env python:3.12 python -c 'import os; print(os.environ["FOO"], os.environ["BAR"])'
```

```bash
# 按名称传递机密 - 该值是从您的环境中读取的，而不是从命令行中读取的
>>> hf jobs run -s MY_SECRET python:3.12 python -c 'import os;打印（os.environ[“MY_SECRET”]）'
```

```bash
# 从本地 .env.secrets 文件传递秘密 - 它们将在服务器端加密
>>> hf jobs run --secrets-file .env.secrets python:3.12 python -c 'import os;打印（os.environ[“MY_SECRET”]）'
```

```bash
# 或者通过管道将它们输入，这样这些值既不会接触命令行也不会接触磁盘
>>> printf 'MY_SECRET=psswrd\n' | hf jobs run --secrets-file - python:3.12 python -c 'import os;打印（os.environ[“MY_SECRET”]）'
```

Secrets are encrypted server side in all three forms. `-s MY_SECRET=psswrd` also works, but the value then
ends up in your shell history and in the process listing (`/proc/<pid>/cmdline` on Linux), so the CLI prints
a warning to stderr when you use it; keep that form for values that are not really sensitive. The same
applies to `--token <value>`: prefer `hf auth login` or the `HF_TOKEN` environment variable. An env or
secrets file should be readable by you only (`chmod 600`) — the CLI warns if it is not.

> [!TIP]
> Use `--secrets HF_TOKEN` to pass your local Hugging Face token implicitly.
> With this syntax, the secret is retrieved from the environment variable.
> For `HF_TOKEN`, it may read the token file located in the Hugging Face home folder if the environment variable is unset.

#### Built-in Environment Variables

Inside the job container, the following environment variables are automatically available:

| Variable           | Description                                                                                                                                                                                                       |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `HF_JOB_ID`        | The unique identifier of the current job. Use this to reference the job programmatically, for example to store outputs in a dataset with a unique name.                                                           |
| `HF_JOB_OWNER`     | The user or organization the job runs under.                                                                                                                                                                      |
| `HF_JOB_FLAVOR`    | The hardware flavor of the job (e.g., `a10g-small`).                                                                                                                                                              |
| `HF_JOB_GPU_COUNT` | The number of GPUs available to the job: `0` on CPU and Neuron flavors.                                                                                                                                           |
| `HF_JOB_DISK_GB`   | The disk space available to the job, in GB (e.g., `110`). Unset when the flavor has no disk limit.                                                                                                                |
| `HF_JOB_TIMEOUT`   | The job's timeout in seconds. It applies to each attempt and counts from the start of the attempt, image pull and volume mounts included. For information only: changing the variable doesn't change the timeout. |
| `HF_JOB_IMAGE`     | The Docker image of the job, as submitted (e.g., `python:3.12`). Only set for jobs that run a Docker image.                                                                                                       |
| `HF_JOB_SPACE_ID`  | The ID of the Space whose image the job runs (e.g., `username/my-space`). Only set for jobs started from a Space (`hf.co/spaces/...`).                                                                            |
| `ACCELERATOR`      | The type of device: `cpu` for CPU flavors, `gpu` for GPU flavors, `neuron` for Neuron flavors.                                                                                                                    |
| `CPU_CORES`        | The number of CPU cores available to the job (e.g., `2`, `4`, `8`).                                                                                                                                               |
| `MEMORY`           | The amount of memory available to the job (e.g., `16.0G`, `32.0G`).                                                                                                                                               |

```bash
# 获取作业环境信息
>>> hf jobs run python:3.12 python -c "import os; print(f'Job: {os.environ.get(\"HF_JOB_ID\")}, Flavor: {os.environ.get(\"HF_JOB_FLAVOR\")}, CPU: {os.environ.get(\"CPU_CORES\")}, Mem: {os.environ.get(\"内存\")}')"
```

### Job Timeout

Jobs have a default timeout of 30 mins, after which they automatically stop. For long-running tasks like model training, set a custom timeout using the `--timeout` option:

```bash
# 设置超时时间，单位为秒（默认单位）
>>> hf jobs run --timeout 7200 python:3.12 python train.py# 使用时间单位：s（秒）、m（分钟）、h（小时）、d（天）
>>> hf jobs run --timeout 2h pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel python train.py
>>> hf jobs run --timeout 90m python:3.12 python process_data.py
>>> hf jobs run --timeout 1.5h python:3.12 python train.py # 支持浮点数
```

The `--timeout` option also works with UV scripts and scheduled jobs:

```bash
# 带超时的 UV 脚本
>>> hf jobs uv run --timeout 2h Training_script.py

# 带有超时的预定作业
>>> hf 作业计划运行 @daily --timeout 4h python:3.12 python daily_task.py
```

> [!WARNING]
> If your job exceeds the timeout, it will be automatically terminated. Always set an appropriate timeout with some buffer for long-running tasks to avoid unexpected job terminations.

Use `--scheduling-timeout` to fail a Job that waits too long for hardware, instead of leaving it in the scheduling stage. It takes the same format as `--timeout`, between 5 seconds and 1 day, and works with Docker, UV, and scheduled Jobs:

```bash
>>> hf jobs run --flavor h200 --scheduling-timeout 30m python:3.12 python train.py
```

### Retry and rerun a Job

`--attempts` sets the maximum number of attempts, including the first run. It works with Docker, UV, and scheduled Jobs. Rerunning a Job starts a new Job with the same saved spec:

```bash
>>> hf jobs run --attempts 3 --detach python:3.12 python train.py
>>> hf 作业重新运行 <job_id>
```

An attempt count of 3 allows up to two retries when a Job fails. `hf jobs rerun` also reuses the original attempt count. Like `hf jobs run`, it streams the logs of the new Job until it finishes. Use `--detach` to return right away.

### Hardware

Available `--flavor` options:

- CPU: `cpu-basic`, `cpu-upgrade`
- GPU: `t4-small`, `t4-medium`, `l4x1`, `l4x4`, `a10g-small`, `a10g-large`, `a10g-largex2`, `a10g-largex4`,`a100-large`
- TPU: `v5e-1x1`, `v5e-2x2`, `v5e-2x4`

(updated in 07/2025 from Hugging Face [suggested_hardware docs](https://huggingface.co/docs/hub/en/spaces-config-reference))

## Volumes

Mount a volume on the Job's disk using `-v` or `--volume`.

You can mount any Hugging Face Repository (model/dataset/space) or [Storage Bucket](/docs/hub/storage-buckets) using the `hf://` URL scheme. For example:

* mount a model repository: `-v hf://openai/gpt-oss-120b:/model`
* mount a dataset repository: `-v hf://datasets/HuggingFaceFW/fineweb:/data`
* mount a storage bucket: `-v hf://buckets/username/my-bucket:/mnt`
* mount a space: `-v hf://spaces/username/my-space:/app`
* mount a subfolder inside a repo: `-v hf://datasets/org/ds/train:/data`

Then you can use the mounted volume as a local directory:

```bash
# Docker Job 以已安装的卷作为输入
>>> hf 作业运行 -v hf://datasets/HuggingFaceFW/fineweb:/dataset \
... duckdb/duckdb duckdb -c“从'/dataset/**/*.parquet'LIMIT 5中选择*”# 带有已安装卷的 UV 作业，用于在训练模型时保存检查点
>>> hf jobs uv run -v hf://buckets/username/my-bucket:/training-outputs \
... sft.py --output-dir /training-outputs/training-v3-final ...
```

Models, datasets and spaces are always mounted read-only. Storage buckets are read+write by default — this is especially useful for data that changes frequently, as files can be overwritten or deleted in place.

Use `:ro` to enable read-only:

* mount a storage bucket in read-only: `-v hf://buckets/username/my-bucket:/mnt:ro`

### Mount local data

The source side of `-v` can also be a local directory. It is first synced to your `jobs-artifacts` [Storage Bucket](/docs/hub/storage-buckets) and the resulting bucket folder is mounted in the Job:

```bash
>>> hf jobs uv run -v ./my-data:/data process.py
```

Re-running the command only uploads new or modified files. Local directories are mounted read-only by default. Use `:rw` to let the Job write to the volume, e.g. to retrieve outputs after the Job completes (an empty local directory works too):

```bash
>>> hf jobs uv run -v ./pdfs:/input -v ./md-out:/output:rw ocr.py
...
提示：卷“/output”以读写方式安装。作业完成后，使用以下命令拉回其数据：
  hf 存储桶同步 hf://buckets/username/jobs-artifacts/md-out-a1b2c3d4 ./md-out
```

### Labels

Add labels to a Job using `-l` or `--label`. Labels are a key=value pairs that applies metadata to a Job. To label a Job with two labels, repeat the label flag (`-l` or `--label`):

```bash
>>> hf jobs run -l my-label --label foo=bar ubuntu echo "此作业有多个标签"
```

The my-label key doesn't specify a value so its value defaults to an empty string ("").

Use `--name` to add the `name` label when creating a Job. Names make Jobs easier to find and identify in the UI; they are optional and do not have to be unique. If you don't pass `--name`, a name is derived automatically from the Docker image or the script, plus a short hash of the command and of the resolved runtime settings (flavor, timeout, environment values, ...), so the same configuration always produces the same name (e.g. `python:3.12 foo --truc` → `python-3-12-1a2b3c4d`). Changing a setting changes the name, even when the command stays the same. You can also rename an existing Job:

```bash
>>> hf jobs run --name Training-v2 python:3.12 python train.py
>>> hf 工作标签 <job_id> --name Training-v2
```

Use `--status`, `--label` and `--name` in `hf jobs ls` to filter Jobs. `--status` takes one or more statuses, `--label` takes `key=value` pairs, and `--name` is a shortcut for `--label name=NAME`. A Job must match every filter to be listed. The Job name is also shown as its own `NAME` column:

```bash