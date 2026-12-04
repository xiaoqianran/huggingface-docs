<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 上传文件
>>> 批处理桶文件（
...“用户名/我的存储桶”，
...添加=[
...（“./model.safetensors”，“models/model.safetensors”），
... (b'{{"key": "value"}}', "config.json"),
...],
...）

# 从另一个存储桶或存储库复制 xet 文件（服务器端，无数据传输）
>>> 批处理桶文件（
...“用户名/我的存储桶”，
...复制=[
...（“存储桶”，“用户名/源存储桶”，“<xethash_1>”，“模型/model.safetensors”），
...（“模型”，“用户名/我的模型”，“<xethash_2>”，“模型/config.safetensors”），
...],
...）

# 删除文件
>>> batch_bucket_files("用户名/my-bucket", delete=["old-model.bin"])# 批量上传、删除
>>> 批处理桶文件（
...“用户名/我的存储桶”，
... 添加=[("./new.txt", "new.txt")],
...删除=["old.txt"],
...）
```

#### bucket_info[[huggingface_hub.HfApi.bucket_info]]

```python
bucket_info(bucket_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14713)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [BucketInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketInfo)

The bucket information.

**Raises:** `BucketNotFoundError` or ``or``

- `BucketNotFoundError` -- If the bucket cannot be found. This may be because it doesn't exist,
- ``or`` -- because it is set to `private` and you do not have access.

Get information about a specific bucket on the Hub.

Example:
```python
>>>从huggingface_hub导入bucket_info
>>> 信息=bucket_info(bucket_id="Wauplin/first-bucket")
>>> 信息.id
'沃普林/第一桶'
>>> 信息.私人
错误
>>> 信息.created_at
datetime.datetime(2026, 2, 6, 17, 37, 57, tzinfo=datetime.timezone.utc)
>>> 信息尺寸
551879671
>>> 信息.total_files
12
```

#### cancel_access_request[[huggingface_hub.HfApi.cancel_access_request]]

```python
cancel_access_request（repo_id：str，用户：str | None = None，request_id：str | None = None，repo_type：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11225)

**Parameters:**

repo_id (`str`) : The id of the repo to cancel access request for.

user (`str`, *optional*) : The username of the user which access request should be cancelled. Exactly one of `user` or `request_id` must be provided.

request_id (`str`, *optional*) : The id of the access request to cancel (see `AccessRequest`). Required when the repo is configured to not share usernames of requesters. Exactly one of `user` or `request_id` must be provided.

repo_type (`str`, *optional*) : The type of the repo to cancel access request for. Must be one of `model`, `dataset` or `space`. Defaults to `model`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 400 if the repo is not gated.
- `HfHubHTTPError` -- 
  HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
  or `admin` role in the organization the repo belongs to or if you passed a `read` token.
- `HfHubHTTPError` -- 
  HTTP 404 if the user does not exist on the Hub.
- `HfHubHTTPError` -- 
  HTTP 404 if the user access request cannot be found.
- `HfHubHTTPError` -- 
  HTTP 404 if the user access request is already in the pending list.

Cancel an access request from a user for a given gated repo.

A cancelled request will go back to the pending list and the user will lose access to the repo.

For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

#### cancel_job[[huggingface_hub.HfApi.cancel_job]]

```python
cancel_job(job_id: str, 命名空间: str | None = None, 标记: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13392)

**Parameters:**

job_id (`str`) : ID of the Job. 

namespace (`str`, *optional*) : The namespace where the Job is running. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Cancel a compute Job on Hugging Face infrastructure.

#### change_discussion_status[[huggingface_hub.HfApi.change_discussion_status]]

```python
change_discussion_status（repo_id：str，discussion_num：int，new_status：文字['打开'，'关闭']，标记：bool | str | None = None，评论：str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8037)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

new_status (`str`) : The new status for the discussion, either `"open"` or `"closed"`.

comment (`str`, *optional*) : An optional comment to post with the status change.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [DiscussionStatusChange](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionStatusChange)

the status change event

Closes or re-opens a Discussion or Pull Request.

Examples:
```python
>>> HfApi().change_discussion_status(
... repo_id="用户名/repo_name",
...discussion_num=34,
... new_status =“已关闭”
...）# DiscussionStatusChange(id='deadbeef0000000', type='状态更改', ...)

```

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### comment_discussion[[huggingface_hub.HfApi.comment_discussion]]

```python
comment_discussion（repo_id：str，discussion_num：int，评论：str，标记：bool | str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7894)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

comment (`str`) : The content of the comment to create. Comments support markdown formatting.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [DiscussionComment](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionComment)

the newly created comment

Creates a new comment on the given Discussion.

Examples:
```python

>>> 评论 = """
...你好@otheruser！
...
... # 这是一个标题
...
... **这是粗体**，*这是斜体* 并且〜这是删除线〜
...并且[this](http://url)是一个链接
……“”“

>>> HfApi().comment_discussion(
... repo_id="用户名/repo_name",
...discussion_num=34,
...评论=评论
...）
# DiscussionComment(id='deadbeef0000000', type='评论', ...)

```

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### copy_files[[huggingface_hub.HfApi.copy_files]]

```python
copy_files（源：str，目标：str，标记：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L15065)

**Parameters:**

source (`str`) : Source location as an `hf://` URI. Can be a bucket path (e.g. `"hf://buckets/username/my-bucket/path/to/file"`) or a repo path (e.g. `"hf://username/my-model/weights.bin"`, `"hf://datasets/username/my-dataset/data/"`).

destination (`str`) : Destination location as an `hf://` URI pointing to a bucket (e.g. `"hf://buckets/username/my-bucket/target/path"`) or a repository (e.g. `"hf://username/my-model/target/path"`).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** ``ValueError``

- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If source/destination URIs are invalid or if copying from a bucket to a repo.

Copy files between locations on the Hub.

Copy files from a bucket or repository (model, dataset, space) to a bucket or another repository.
Both individual files and entire folders are supported.

When copying folders, a trailing `/` on the source path uses rsync-style semantics: copy the *contents*
of the folder into the destination, without nesting the source folder itself. Without a trailing `/`,
the source folder is nested inside the destination (like `cp -r`).

When copying from a repository to a bucket, `.gitattributes` files are automatically excluded since they
are git-specific metadata and not relevant in a bucket context.

Repo-to-repo copies use [CommitOperationCopy](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitOperationCopy) under the hood and create a commit on the destination
repository. Bucket-to-repo copies are not supported.

> [!WARNING]
> Server-side copies only work within the same [storage region](https://huggingface.co/docs/hub/storage-regions).

Example:
```python
>>> 从 Huggingface_hub 导入 copy_files

# 在存储桶之间复制单个文件
>>> copy_files("hf://buckets/username/my-bucket/data.bin", "hf://buckets/username/other-bucket/data.bin")

# 将文件夹复制到另一个存储桶中（嵌套：backup/models/...）
>>> copy_files("hf://buckets/用户名/my-bucket/models", "hf://buckets/用户名/other-bucket/backup/")# 复制文件夹内容（尾随 /）：文件直接进入 backup/
>>> copy_files("hf://buckets/用户名/my-bucket/models/", "hf://buckets/用户名/other-bucket/backup/")

# 将文件从模型存储库复制到存储桶
>>> copy_files("hf://用户名/my-model/model.safetensors", "hf://buckets/用户名/my-bucket/")

# 将整个数据集复制到存储桶中
>>> copy_files("hf://datasets/用户名/my-dataset/", "hf://buckets/用户名/my-bucket/datasets/")

# 在存储库之间复制文件
>>> copy_files("hf://用户名/源模型/", "hf://用户名/dest-model/")

# 将文件从一个存储库复制到另一个存储库
>>> copy_files("hf://用户名/source-model/config.json", "hf://用户名/dest-model/config.json")
```

#### create_branch[[huggingface_hub.HfApi.create_branch]]

```python
create_branch（repo_id：str，分支：str，修订版：str | None = None，令牌：bool | str | None = None，repo_type：str | None = None，exist_ok：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7238)

**Parameters:**

repo_id (`str`) : The repository in which the branch will be created. Example: `"user/my-cool-model"`. 

branch (`str`) : The name of the branch to create. 

revision (`str`, *optional*) : The git revision to create the branch from. It can be a branch name or the OID/SHA of a commit, as a hexadecimal string. Defaults to the head of the `"main"` branch. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if creating a branch on a dataset or space, `None` or `"model"` if tagging a model. Default is `None`. 

exist_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if branch already exists.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private
  but not authenticated or repo does not exist.
- [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) -- 
  If invalid reference for a branch. Ex: `refs/pr/5` or 'refs/foo/bar'.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  If the branch already exists on the repo (error 409) and `exist_ok` is
  set to `False`.

Create a new branch for a repo on the Hub, starting from the specified revision (defaults to `main`).
To find a revision suiting your needs, you can use [list_repo_refs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_refs) or [list_repo_commits()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_commits).

#### create_bucket[[huggingface_hub.HfApi.create_bucket]]

```python
create_bucket（bucket_id：str，私有：bool | None = None，可见性：Literal ['public'，'private'] | None = None，resource_group_id：str | None = None，区域：REPO_REGIONS | None = None，exist_ok：bool = False，token：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14605)

**Parameters:**

bucket_id (`str`) : A namespace (user or an organization) and a bucket name separated by a `/`. If no namespace is provided, the bucket will be created in the current user's namespace.

private (`bool`, *optional*) : Whether to make the bucket private. If `None` (default), the bucket will be public unless the organization's default is private. Cannot be passed together with `visibility`.

visibility (`Literal["public", "private"]`, *optional*) : Visibility of the bucket. Can be `"public"` or `"private"`. If `None` (default), the bucket will be public unless the organization's default is private.

resource_group_id (`str`, *optional*) : Resource group in which to create the bucket. Resource groups are only available for Enterprise Hub organizations and allow to define which members of the organization can access the resource. The ID of a resource group can be found in the URL of the resource's page on the Hub (e.g. `"66670e5163145ca562cb1988"`). To learn more about resource groups, see https://huggingface.co/docs/hub/en/security-resource-groups.

region (`Literal["us", "eu"]`, *optional*) : Cloud region in which to create the bucket. Can be one of `"us"` or `"eu"`. If not specified, the bucket will be created in the default region. Requires Team plan or above.

exist_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if the bucket already exists.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [BucketUrl](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketUrl)

URL to the newly created bucket containing
attributes like `endpoint`, `namespace`, and `bucket_id`.

Create a bucket on the Hub.

Example:
```python
>>> 从 Huggingface_hub 导入 create_bucket>>> url = create_bucket(bucket_id="my-bucket")
>>> url.bucket_id
'用户/我的存储桶'
>>> url.url
'https://huggingface.co/buckets/user/my-bucket'
>>> url.uri.to_uri()
'hf://buckets/user/my-bucket'

>>> create_bucket(bucket_id="my-bucket", private=True, exit_ok=True)
存储桶网址(...)

>>> create_bucket(bucket_id="my-bucket",region="us")
存储桶网址(...)
```

#### create_collection[[huggingface_hub.HfApi.create_collection]]

```python
create_collection（标题：str，命名空间：str | None = None，描述：str | None = None，私有：bool = False，resource_group_id：str | None = None，exists_ok：bool = False，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10602)

**Parameters:**

title (`str`) : Title of the collection to create. Example: `"Recent models"`.

namespace (`str`, *optional*) : Namespace of the collection to create (username or org). Will default to the owner name.

description (`str`, *optional*) : Description of the collection to create. The maximum size for a description is 150 characters.

private (`bool`, *optional*) : Whether the collection should be private or not. Defaults to `False` (i.e. public collection).

resource_group_id (`str`, *optional*) : Assign the collection to a resource group of the owning organization. Only valid for organization-owned collections. The resource group ID is a 24-character hexadecimal string.

exists_ok (`bool`, *optional*) : If `True`, do not raise an error if collection already exists.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Create a new Collection on the Hub.

Returns: [Collection](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.Collection)

Example:

```py
>>> 从 Huggingface_hub 导入 create_collection
>>> 集合 = create_collection(
...标题=“ICCV 2023”，
... description="我在 ICCV 2023 上展示的模型、论文和演示的组合",
...）
>>> 集合.slug
“用户名/iccv-2023-64f9a55bb3115b4f513ec026”
```

#### create_commit[[huggingface_hub.HfApi.create_commit]]

```蟒蛇create_commit（repo_id：str，操作：Iterable [CommitOperation]，commit_message：str，commit_description：str | None = None，令牌：str | bool | None = None，repo_type：str | None = None，修订版：str | None = None，create_pr：bool | None = None，num_threads：int = 5，parent_commit：str | None = None，run_as_future：bool =假，_hot_reload：布尔|无=无）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5291)

**Parameters:**

repo_id (`str`) : The repository in which the commit will be created, for example: `"username/custom_transformers"` 

operations (`Iterable` of `~hf_api.CommitOperation`) : An iterable of operations to include in the commit, either:  - `~hf_api.CommitOperationAdd` to upload a file - `~hf_api.CommitOperationDelete` to delete a file - `~hf_api.CommitOperationCopy` to copy a file  Operation objects will be mutated to include information relative to the upload. Do not reuse the same objects for multiple commits. 

commit_message (`str`) : The summary (first line) of the commit that will be created. 

commit_description (`str`, *optional*) : The description of the commit that will be created 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"`, `"space"` or `"kernel"` if uploading to a dataset, space or kernel repo, `None` or `"model"` if uploading to a model. Default is `None`. 

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch. 

create_pr (`boolean`, *optional*) : Whether or not to create a Pull Request with that commit. Defaults to `False`. If `revision` is not set, PR is opened against the `"main"` branch. If `revision` is set and is a branch, PR is opened against this branch. If `revision` is set and is not a branch name (example: a commit oid), an `RevisionNotFoundError` is returned by the server. 

num_threads (`int`, *optional*) : Number of concurrent threads for uploading files. Defaults to 5. Setting it to 2 means at most 2 files will be uploaded concurrently. 

parent_commit (`str`, *optional*) : The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`. If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`. Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be especially useful if the repo is updated / committed to concurrently.

run_as_future (`bool`, *optional*) : Whether or not to run this method in the background. Background jobs are run sequentially without blocking the main thread. Passing `run_as_future=True` will return a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects) object. Defaults to `False`.

**Returns:** [CommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitInfo) or `Future`

Instance of [CommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitInfo) containing information about the newly created commit (commit hash, commit
url, pr url, commit message,...). If `run_as_future=True` is passed, returns a Future object which will
contain the result when executed.

**Raises:** ``ValueError`` or [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)

- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If commit message is empty.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If parent commit is not a valid commit OID.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If a README.md file with an invalid metadata section is committed. In this case, the commit will fail
  early, before trying to upload any file.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If `create_pr` is `True` and revision is neither `None` nor `"main"`.
- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private
  but not authenticated or repo does not exist.

Creates a commit in the given repo, deleting & uploading files as needed.

> [!WARNING]
> The input list of `CommitOperation` will be mutated during the commit process. Do not reuse the same objects
> for multiple commits.

> [!WARNING]
> `create_commit` assumes that the repo already exists on the Hub. If you get a
> Client error 404, please make sure you are authenticated, that your token has the required permissions,
> and that `repo_id` and `repo_type` are set correctly. If repo does not exist,
> create it first using [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo).

> [!WARNING]
> `create_commit` is limited to 25k LFS files and a 1GB payload for regular files.

#### create_credits_purchase_link[[huggingface_hub.HfApi.create_credits_purchase_link]]

```python
create_credits_purchase_link（amount_usd：int，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10470)

**Parameters:**

amount_usd (`int`) : The amount of credits to purchase, in USD. Allowed values are checked by the server.

namespace (`str`, *optional*) : The user or organization to purchase credits for. Defaults to the authenticated user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). A fine-grained token or an OAuth token must have the billing write permission.

**Returns:** [CreditsPurchaseLink](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CreditsPurchaseLink)

The link to open to confirm the purchase.

Create a link to purchase prepaid credits for a user or an organization.

Nothing is charged: the purchase must be confirmed by opening the link in a browser. The same link is also
sent by email to the token owner. Useful for agents that need a human to add credits before continuing.

Example:
```py
>>> 从 Huggingface_hub 导入 create_credits_purchase_link
>>> 链接 = create_credits_purchase_link(50)
>>> print(f"打开 {link.url} 以确认购买。")
```

#### create_discussion[[huggingface_hub.HfApi.create_discussion]]

```python
create_discussion（repo_id：str，标题：str，令牌：bool | str | None = None，描述：str | None = None，repo_type：str | None = None，pull_request：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7721)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

title (`str`) : The title of the discussion. It can be up to 200 characters long, and must be at least 3 characters long. Leading and trailing whitespaces will be stripped.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

description (`str`, *optional*) : An optional description for the Pull Request. Defaults to `"Discussion opened with the huggingface_hub Python library"`

pull_request (`bool`, *optional*) : Whether to create a Pull Request or discussion. If `True`, creates a Pull Request. If `False`, creates a discussion. Defaults to `False`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

Creates a Discussion or Pull Request.

Pull Requests created programmatically will be in `"draft"` status.

Creating a Pull Request with changes can also be done at once with [HfApi.create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit).

Returns: [DiscussionWithDetails](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionWithDetails)

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### create_inference_endpoint[[huggingface_hub.HfApi.create_inference_endpoint]]

```蟒蛇create_inference_endpoint（名称：str，存储库：str，框架：str，加速器：str，instance_size：str，instance_type：str，区域：REPO_REGIONS | str | None = None，供应商：str | None = None，account_id：str | None = None，private_link_account_id：str | None = None，private_link_region：str | None = None，min_replica：int = 1，max_replica： int = 1，scaling_metric：InferenceEndpointScalingMetric | None = None，scale_to_zero_timeout：int | None = None，任务：str | None = None，custom_image：dict | None = None，container_registry_password：str | None = None list[str] | None = None, container_args: list[str] | None = None, env: dict[str, str] | None = None, secrets: dict[str, str] | None = None, type: InferenceEndpointType | str = <InferenceEndpointType.AUTHENTICATED: 'authenticated'>, domain: str | None = None, path: str | None = None, cache_http_responses: bool | None = None, tags: list[str] | None = None,命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9498)

**Parameters:**

name (`str`) : The unique name for the new Inference Endpoint.

repository (`str`) : The name of the model repository associated with the Inference Endpoint (e.g. `"gpt2"`).

framework (`str`) : The machine learning framework used for the model (e.g. `"custom"`).

accelerator (`str`) : The hardware accelerator to be used for inference (e.g. `"cpu"`).

instance_size (`str`) : The size or type of the instance to be used for hosting the model (e.g. `"x4"`).

instance_type (`str`) : The cloud instance type where the Inference Endpoint will be deployed (e.g. `"intel-icl"`).

region (`Literal["us", "eu"]`, *optional*) : The region to deploy in: `"us"` or `"eu"`. The platform picks a cloud provider and cloud region there that offers the instance. Defaults to any region. With `vendor` (deprecated), a cloud region to pin the Inference Endpoint to instead (e.g. `"us-east-1"`).

vendor (`str`, *optional*) : Deprecated, set `region` alone instead. Pins the Inference Endpoint to this cloud provider (e.g. `"aws"`), in the cloud region given by `region`.

account_id (`str`, *optional*) : Deprecated and ignored. Use `private_link_account_id` and `private_link_region` to configure AWS PrivateLink.

private_link_account_id (`str`, *optional*) : The AWS account ID allowed to reach the Inference Endpoint through AWS PrivateLink. Requires `private_link_region`.

private_link_region (`str`, *optional*) : The AWS region of the PrivateLink entry point (`"us-east-1"` or `"eu-west-1"`), where the VPC endpoint of `private_link_account_id` will connect. Independent of where the compute runs.

min_replica (`int`, *optional*) : The minimum number of replicas (instances) to keep running for the Inference Endpoint. To enable scaling to zero, set this value to 0 and adjust `scale_to_zero_timeout` accordingly. Defaults to 1.

max_replica (`int`, *optional*) : The maximum number of replicas (instances) to scale to for the Inference Endpoint. Defaults to 1.

scaling_metric (`str` or `InferenceEndpointScalingMetric `, *optional*) : The metric reference for scaling. Either "pendingRequests" or "hardwareUsage" when provided. Defaults to None (meaning: let the HF Endpoints service specify the metric).

scaling_threshold (`float`, *optional*) : The scaling metric threshold used to trigger a scale up. Ignored when scaling metric is not provided. Defaults to None (meaning: let the HF Endpoints service specify the threshold).

scale_to_zero_timeout (`int`, *optional*) : The duration in minutes before an inactive endpoint is scaled to zero, or no scaling to zero if set to None and `min_replica` is not 0. Defaults to None.

revision (`str`, *optional*) : The specific model revision to deploy on the Inference Endpoint (e.g. `"6c0e6080953db56375760c0471a8c5f2929baf11"`).

task (`str`, *optional*) : The task on which to deploy the model (e.g. `"text-classification"`).

custom_image (`dict`, *optional*) : The container image to run. Either a dict keyed by image variant (e.g. `{"vLLM": {"url": "vllm/vllm-openai:v0.23.0", "port": 8000}}`, also `sGLang`, `tgi`, `tei`, `llamacpp`, `hfServe`, ...), which is forwarded as-is, or a flat dict describing a custom container (e.g. `{"url": ..., "port": ...}`), which is sent as `{"custom": ...}` (see examples). Defaults to the Hugging Face managed image.

container_registry_username (`str`, *optional*) : Username used to authenticate with the registry hosting a custom container image.

container_registry_password (`str`, *optional*) : Password used to authenticate with the registry hosting a custom container image. Requires `container_registry_username`. Omitted from the API payload when not provided.

container_command (`list[str]`, *optional*) : Override the container entrypoint command (maps to `model.command` in the API payload). Works with both managed engine images (e.g. vLLM, SGLang) and custom images.

container_args (`list[str]`, *optional*) : Arguments appended to the container entrypoint (maps to `model.args` in the API payload). Works with both managed engine images (e.g. vLLM, SGLang) and custom images.

env (`dict[str, str]`, *optional*) : Non-secret environment variables to inject in the container environment.

secrets (`dict[str, str]`, *optional*) : Secret values to inject in the container environment.

type ([`InferenceEndpointType]`, *optional*) : The type of the Inference Endpoint, which can be `"authenticated"` (default), `"public"` or `"private"`.

domain (`str`, *optional*) : The custom domain for the Inference Endpoint deployment, if setup the inference endpoint will be available at this domain (e.g. `"my-new-domain.cool-website.woof"`).

path (`str`, *optional*) : The custom path to the deployed model, should start with a `/` (e.g. `"/models/google-bert/bert-base-uncased"`).

cache_http_responses (`bool`, *optional*) : Whether to cache HTTP responses from the Inference Endpoint. Defaults to `False`.

tags (`list[str]`, *optional*) : A list of tags to associate with the Inference Endpoint.

namespace (`str`, *optional*) : The namespace where the Inference Endpoint will be created. Defaults to the current user's namespace.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the updated Inference Endpoint.

Create a new Inference Endpoint.

Pick the hardware with `accelerator`, `instance_type` and `instance_size`, and optionally a `region`: the
platform chooses a cloud provider and cloud region that offer it. Use [list_inference_endpoints_hardware()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_inference_endpoints_hardware) to
list the valid combinations.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> 端点 = api.create_inference_endpoint(...“我的端点名称”，
...存储库=“gpt2”，
...框架=“pytorch”，
...任务=“文本生成”，
...加速器=“CPU”，
...instance_type =“英特尔-icl”，
...实例大小=“x2”，
...区域=“欧盟”，
...类型=“已验证”，
...）
>>> 端点
InferenceEndpoint(name='my-endpoint-name', status="pending",...)

# 在端点上运行推理
>>> 端点.client.text_ Generation(...)
“……”
```

```python
# 在 TGI 上启动运行 Zephyr-7b-beta 的推理端点
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> 端点 = api.create_inference_endpoint(
...“aws-zephyr-7b-beta-0486”，
...存储库=“HuggingFaceH4/zephyr-7b-beta”，
...框架=“pytorch”，
...任务=“文本生成”，
...加速器=“GPU”，
...类型=“已验证”，
...实例大小=“x1”，
...instance_type =“nvidia-a10g”，
... 环境={
...“MAX_BATCH_PREFILL_TOKENS”：“2048”，
...“最大输入长度”：“1024”，
...“MAX_TOTAL_TOKENS”：“1512”，
...“MODEL_ID”：“/存储库”
... },
... 自定义图像={
...“健康路线”：“/健康”，...“url”：“ghcr.io/huggingface/text- Generation-inference：1.1.0”，
... },
... Secrets={"MY_SECRET_KEY": "secret_value"},
...标签=[“dev”,“文本生成”],
...）
```

```python
# 启动运行 ProsusAI/finbert 的推理端点，同时在 15 分钟内扩展到零
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> 端点 = api.create_inference_endpoint(
...“芬伯特分类器”，
...存储库=“ProsusAI/finbert”，
...框架=“pytorch”，
...任务=“文本分类”，
... min_replica=0,
...scale_to_zero_timeout=15,
...加速器=“CPU”，
...类型=“已验证”，
...实例大小=“x2”，
...instance_type =“英特尔-icl”，
...）
>>> 端点.wait(超时=300)
# 在端点上运行推理
>>> endpoint.client.text_classification("财务前景乐观。")
```

#### create_inference_endpoint_from_catalog[[huggingface_hub.HfApi.create_inference_endpoint_from_catalog]]

```python
create_inference_endpoint_from_catalog（repo_id：str | None = None，recipe_id：str | None = None，名称：str | None = None，加速器：Literal ['cpu'，'gpu'，'neuron'] | str | None = None，gguf_file：str | None = None，token：bool | str | None = None，命名空间：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9805)

**Parameters:**

repo_id (`str`, *optional*) : The ID of the model in the catalog to deploy as an Inference Endpoint. Mutually exclusive with `recipe_id`.

recipe_id (`str`, *optional*) : The ID of the catalog recipe to deploy (see [InferenceCatalogRecipe](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceCatalogRecipe)). Mutually exclusive with `repo_id`.

name (`str`, *optional*) : The unique name for the new Inference Endpoint. If not provided, a random name will be generated.

accelerator (`str`, *optional*) : The hardware accelerator to be used for inference. Possible values include `"cpu"`, `"gpu"`, and `"neuron"`. If not provided, the server will use a default appropriate for the model. Only valid with `repo_id`.

gguf_file (`str`, *optional*) : The GGUF file to deploy, for models that have one recipe per quant (e.g. `"Qwen2.5-Coder-32B-Instruct-Q4_K_M.gguf"`). Only valid with `repo_id`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).

namespace (`str`, *optional*) : The namespace where the Inference Endpoint will be created. Defaults to the current user's namespace.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the new Inference Endpoint.

Create a new Inference Endpoint from the Hugging Face Inference Catalog.

The goal of the Inference Catalog is to provide a curated list of models that are optimized for inference
and for which default configurations have been tested. See https://endpoints.huggingface.co/catalog for a list
of available models in the catalog.

Each catalog model is deployed through a *recipe*: a hardware and engine combination that has been tested for
it. Pass `repo_id` to deploy the default recipe of a model, optionally narrowed down with `accelerator` and
`gguf_file`, or pass `recipe_id` to deploy an exact recipe listed by [list_inference_catalog()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_inference_catalog).

> [!WARNING]
> `create_inference_endpoint_from_catalog` is experimental. Its API is subject to change in the future. Please provide feedback
> if you have any suggestions or requests.

#### create_pull_request[[huggingface_hub.HfApi.create_pull_request]]

```pythoncreate_pull_request(repo_id: str, title: str, token: bool | str | None = None, 描述: str | None = None, repo_type: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7810)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

title (`str`) : The title of the discussion. It can be up to 200 characters long, and must be at least 3 characters long. Leading and trailing whitespaces will be stripped.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

description (`str`, *optional*) : An optional description for the Pull Request. Defaults to `"Discussion opened with the huggingface_hub Python library"`

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

Creates a Pull Request . Pull Requests created programmatically will be in `"draft"` status.

Creating a Pull Request with changes can also be done at once with [HfApi.create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit);

This is a wrapper around [HfApi.create_discussion()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_discussion).

Returns: [DiscussionWithDetails](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionWithDetails)

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### create_repo[[huggingface_hub.HfApi.create_repo]]

```python
create_repo（repo_id：str，令牌：str | bool | None = None，private：bool | None = None，可见性：RepoVisibility_T | None = None，repo_type：str | None = None，exist_ok：bool = False，resource_group_id：str | None = None，区域：REPO_REGIONS | None = None，space_sdk：str | None = None，space_hardware：SpaceHardware | None = None无，space_sleep_time：int | None = None，space_secrets：list [dict [str，str]] | None = None，space_variables：list [dict [str，str]] | None = None，space_volumes：list [Volume] | None = None，space_template：str | None
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4757)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

private (`bool`, *optional*) : Whether to make the repo private. If `None` (default), the repo will be public unless the organization's default is private. This value is ignored if the repo already exists. Cannot be passed together with `visibility`.

visibility (`Literal["public", "private", "protected"]`, *optional*) : Visibility of the repo. Can be `"public"` or `"private"`, or `"protected"` for Spaces. If `None` (default), the repo will be public unless the organization's default is private. This value is ignored if the repo already exists.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

exist_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if repo already exists.

resource_group_id (`str`, *optional*) : Resource group in which to create the repo. Resource groups is only available for Enterprise Hub organizations and allow to define which members of the organization can access the resource. The ID of a resource group can be found in the URL of the resource's page on the Hub (e.g. `"66670e5163145ca562cb1988"`). To learn more about resource groups, see https://huggingface.co/docs/hub/en/security-resource-groups.

region (`Literal["us", "eu"]`, *optional*) : Cloud region in which to create the repo. Can be one of `"us"` or `"eu"`. If not specified, the repo will be created in the default region. Requires Team plan or above.

space_sdk (`str`, *optional*) : Choice of SDK to use if repo_type is "space". Can be "streamlit", "gradio", "docker", or "static". `"static"` Spaces are free for everyone. Other SDKs run on compute: on the free `cpu-basic` hardware, they require a subscription (PRO for users, Team or Enterprise for organizations), while paid hardware only requires billing (a payment method and prepaid credits).

space_hardware (`SpaceHardware` or `str`, *optional*) : Choice of Hardware if repo_type is "space". See [SpaceHardware](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceHardware) for a complete list.

space_sleep_time (`int`, *optional*) : Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want your Space to sleep (default behavior for upgraded hardware). For free hardware, you can't configure the sleep time (value is fixed to 48 hours of inactivity). See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.

space_secrets (`list[dict[str, str]]`, *optional*) : A list of secret keys to set in your Space. Each item is in the form `{"key": ..., "value": ..., "description": ...}` where description is optional. For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

space_variables (`list[dict[str, str]]`, *optional*) : A list of public environment variables to set in your Space. Each item is in the form `{"key": ..., "value": ..., "description": ...}` where description is optional. For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets-and-environment-variables.

space_volumes (`list[Volume]`, *optional*) : A list of [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) objects to mount in the Space at creation time. Each volume has a `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), a `source` (repo or bucket ID), a `mount_path` (path inside the container), and optional `revision`, `read_only`, and `path` fields. Only applicable if repo_type is "space".

space_template (`str`, *optional*) : Seed the new Space from an official template. Can be either the template repo id (e.g. `"SpacesExamples/jupyterlab"`) or its short name (e.g. `"JupyterLab"`). Use [HfApi.list_space_templates()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_space_templates) to list available templates. Only applicable if repo_type is "space". If the template is recommended to be private and visibility is not explicitly set, the Space is created as private.

**Returns:** [RepoUrl](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.RepoUrl)

URL to the newly created repo. Value is a subclass of `str` containing
attributes like `endpoint`, `repo_type` and `repo_id`.

Create an empty repo on the HuggingFace Hub.

#### create_resource_group[[huggingface_hub.HfApi.create_resource_group]]

```python
create_resource_group（组织：str，名称：str，描述：str | None = None，用户：dict[str，ResourceGroupRole_T] | None = None，存储库：list[str] | None = None，auto_join_role：ResourceGroupRole_T | None = None，auto_join_scope：ResourceGroupAutoJoinScope_T | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12240)

**Parameters:**

organization (`str`) : Name of the organization.

name (`str`) : Name of the resource group.

description (`str`, *optional*) : Description of the resource group.

users (`dict[str, str]`, *optional*) : Members to add to the group, as a mapping of username to role (`"admin"`, `"write"`, `"contributor"`, `"read"`, `"no_access"` or `"inherit"`).

repos (`list[str]`, *optional*) : Repositories to assign to the group. Non-model repositories are prefixed by their type, e.g. `"datasets/my-org/my-data"`, `"spaces/my-org/my-space"`, `"buckets/my-org/my-bucket"` or `"containers/my-org/my-container"`. A repository already in another group is moved to this one.

auto_join_role (`str`, *optional*) : If set, organization members automatically join the group with this role.

auto_join_scope (`str`, *optional*) : Which members auto-join: `"all"` (default on the Hub) or `"read_plus"` (members with at least the read role in the organization). Requires `auto_join_role`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [ResourceGroup](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ResourceGroup)

the created resource group.

Create a resource group in an organization.

Example:

```py
>>> 从 Huggingface_hub 导入 create_resource_group
>>> 组 = 创建资源组(...“my-org”，“research”，users={“alice”：“admin”}，repos=[“my-org/my-model”，“datasets/my-org/my-data”]
...）
>>> 组.id
'66980ecfc1e12a49c8f0e42d'
```

#### create_scheduled_job[[huggingface_hub.HfApi.create_scheduled_job]]

```python
create_scheduled_job（图像：str，命令：list [str]，时间表：str，挂起：bool | None = None，并发：bool | None = None，env：dict [str，Any] | None = None，秘密：dict [str，Any] | None = None，风味：JobHardware | str | None = None，超时：int | float | str | None = None，scheduling_timeout：int | float | str | None = None，尝试：int | None = None，名称：dict [str，str] | None = None，暴露：list [int] | None = None，resource_group_id：str | None = None，token：bool | None
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13713)

**Parameters:**

image (`str`) : The Docker image to use. Examples: `"ubuntu"`, `"python:3.12"`, `"pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"`. Example with an image from a Space: `"hf.co/spaces/lhoestq/duckdb"`. 

command (`list[str]`) : The command to run. Example: `["echo", "hello"]`. 

schedule (`str`) : One of "@annually", "@yearly", "@monthly", "@weekly", "@daily", "@hourly", or a CRON schedule expression (e.g., '0 9 * * 1' for 9 AM every Monday). 

suspend (`bool`, *optional*) : If True, the scheduled Job is suspended (paused).  Defaults to False. 

concurrency (`bool`, *optional*) : If True, multiple instances of this Job can run concurrently. Defaults to False. 

env (`dict[str, Any]`, *optional*) : Defines the environment variables for the Job. 

secrets (`dict[str, Any]`, *optional*) : Defines the secret environment variables for the Job. 

flavor (`str`, *optional*) : Flavor for the hardware. See `JobHardware` for possible values. Defaults to `"cpu-basic"`. 

timeout (`Union[int, float, str]`, *optional*) : Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days). Example: `300` or `"5m"` for 5 minutes. 

scheduling_timeout (`Union[int, float, str]`, *optional*) : Max time to wait for hardware before the Job starts running. If the Job is still scheduling after that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`. 

attempts (`int`, *optional*) : Maximum number of attempts for each run, including the initial attempt. Defaults to 1. 

name (`str`, *optional*) : A name for the scheduled Job. Stored as the `name` label. Cannot be passed together with a `name` key in `labels`. Names do not have to be unique. Defaults to a name derived from image and command (with a short hash suffix). 

labels (`dict[str, str]`, *optional*) : Labels to attach to the job (key-value pairs). 

volumes (`list[Volume]`, *optional*) : Hugging Face Buckets or Repos to mount as volumes in the job container. Each volume is a [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`). 

expose (`list[int]`, *optional*) : Container ports to expose through the jobs proxy. Each listed port is reachable on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always requires an HF token with read access to the job's namespace. Use `expose_public` for unauthenticated access. 

expose_public (`list[int]`, *optional*) : Ports to expose through the Jobs proxy without authentication. They don't need to be listed in `expose`. 

resource_group_id (`str`, *optional*) : The ID of the resource group to create the scheduled Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features. If not provided, the scheduled Job is created outside of any resource group. 

namespace (`str`, *optional*) : The namespace where the Job will be created. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Create scheduled compute Jobs on Hugging Face infrastructure.

Example:

Create your first scheduled Job:

```python
>>> 从 Huggingface_hub 导入 create_scheduled_job
>>> create_scheduled_job(image="python:3.12", command=["python", "-c" ,"print('来自 HF 计算的你好！')"], Schedule="@hourly")
```

Use a CRON schedule expression:

```蟒蛇
>>> 从 Huggingface_hub 导入 create_scheduled_job
>>> create_scheduled_job(image="python:3.12", command=["python", "-c" ,"print('每 5 分钟运行一次')"], Schedule="*/5 * * * *")```

Create a scheduled GPU Job:

```python
>>> 从 Huggingface_hub 导入 create_scheduled_job
>>> image = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"
>>> command = ["python", "-c", "import torch; print(f'This code ran with the following GPU: {torch.cuda.get_device_name()}')"]
>>> create_scheduled_job(image=image, command=command, flavor="a10g-small", schedule="@hourly")
```

#### create_scheduled_uv_job[[huggingface_hub.HfApi.create_scheduled_uv_job]]

```python
create_scheduled_uv_job（脚本：str，script_args：list [str] | None = None，schedule：str，挂起：bool | None = None，并发：bool | None = None，依赖项：list [str] | None = None，python：str | None = None，图像：str | None = None，env：dict [str，Any] | None = None，秘密：dict [str，Any] | None = None，风味：JobHardware | str | None = None, timeout: int | float | str | None = None, scheduling_timeout: int | float | str | None = None, attempts: int | None = None, name: str | None = None, labels: dict[str, str] | None = None, volumes: list[Volume] | None = None, expose: list[int] | None = None, expose_public: list[int] | None = None, resource_group_id: str | None = None, namespace: str | 无 = 无，标记：bool | str | 无 = 无）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14198)

**Parameters:**

script (`str`) : Path or URL of the UV script, or a command. 

script_args (`list[str]`, *optional*) : Arguments to pass to the script, or a command. 

schedule (`str`) : One of "@annually", "@yearly", "@monthly", "@weekly", "@daily", "@hourly", or a CRON schedule expression (e.g., '0 9 * * 1' for 9 AM every Monday). 

suspend (`bool`, *optional*) : If True, the scheduled Job is suspended (paused).  Defaults to False. 

concurrency (`bool`, *optional*) : If True, multiple instances of this Job can run concurrently. Defaults to False. 

dependencies (`list[str]`, *optional*) : Dependencies to use to run the UV script. 

python (`str`, *optional*) : Use a specific Python version. Default is 3.12. 

image (`str`, *optional*, defaults to "ghcr.io/astral-sh/uv --python3.12-bookworm"): Use a custom Docker image with `uv` installed. 

env (`dict[str, Any]`, *optional*) : Defines the environment variables for the Job. 

secrets (`dict[str, Any]`, *optional*) : Defines the secret environment variables for the Job. 

flavor (`str`, *optional*) : Flavor for the hardware. See `JobHardware` for possible values. Defaults to `"cpu-basic"`. 

timeout (`Union[int, float, str]`, *optional*) : Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days). Example: `300` or `"5m"` for 5 minutes. 

scheduling_timeout (`Union[int, float, str]`, *optional*) : Max time to wait for hardware before the Job starts running. If the Job is still scheduling after that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`. 

attempts (`int`, *optional*) : Maximum number of attempts for each run, including the initial attempt. Defaults to 1. 

name (`str`, *optional*) : A name for the scheduled Job. Stored as the `name` label. Cannot be passed together with a `name` key in `labels`. Names do not have to be unique. Defaults to a name derived from script and its arguments (with a short hash suffix). 

labels (`dict[str, str]`, *optional*) : Labels to attach to the job (key-value pairs). 

volumes (`list[Volume]`, *optional*) : Hugging Face Buckets or Repos to mount as volumes in the job container. Each volume is a [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`). 

expose (`list[int]`, *optional*) : Container ports to expose through the jobs proxy. Each listed port is reachable on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always requires an HF token with read access to the job's namespace. Use `expose_public` for unauthenticated access. 

expose_public (`list[int]`, *optional*) : Ports to expose through the Jobs proxy without authentication. They don't need to be listed in `expose`. 

resource_group_id (`str`, *optional*) : The ID of the resource group to create the scheduled Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features. If not provided, the scheduled Job is created outside of any resource group. 

namespace (`str`, *optional*) : The namespace where the Job will be created. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Run a UV script Job on Hugging Face infrastructure.

> [!WARNING]
> Unlike `hf jobs uv run`, this method ignores the optional `[tool.hf-jobs]` table a UV script can
> carry in its PEP 723 header (see the [Jobs guide](../guides/jobs#ship-the-launch-config-with-the-script)):
> the launch configuration has to be passed explicitly here.

Example:

Schedule a script from a URL:

```python
>>> from huggingface_hub import create_scheduled_uv_job>>> 脚本 =“https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py”
>>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
>>> create_scheduled_uv_job（脚本，script_args = script_args，依赖项= [“trl”]，风味=“a10g-small”，日程=“@weekly”）
```

Schedule a local script:

```python
>>> 从 Huggingface_hub 导入 create_scheduled_uv_job
>>> 脚本=“my_sft.py”
>>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
>>> create_scheduled_uv_job（脚本，script_args = script_args，依赖项= [“trl”]，风味=“a10g-small”，日程=“@weekly”）
```

Schedule a command:

```python
>>> 从 Huggingface_hub 导入 create_scheduled_uv_job
>>> 脚本=“lighteval”
>>> script_args= ["端点", "推理提供者", "model_name=openai/gpt-oss-20b,provider=auto", "lighteval|gsm8k|0|0"]
>>> create_scheduled_uv_job（脚本，script_args = script_args，依赖项= [“lighteval”]，flavor =“a10g-small”，schedule =“@weekly”）
```

#### create_tag[[huggingface_hub.HfApi.create_tag]]

```pythoncreate_tag（repo_id：str，标签：str，tag_message：str | None = None，修订版：str | None = None，标记：bool | str | None = None，repo_type：str | None = None，exist_ok：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7370)

**Parameters:**

repo_id (`str`) : The repository in which a commit will be tagged. Example: `"user/my-cool-model"`. 

tag (`str`) : The name of the tag to create. 

tag_message (`str`, *optional*) : The description of the tag to create. 

revision (`str`, *optional*) : The git revision to tag. It can be a branch name or the OID/SHA of a commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. Defaults to the head of the `"main"` branch. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if tagging a dataset or space, `None` or `"model"` if tagging a model. Default is `None`. 

exist_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if tag already exists.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private
  but not authenticated or repo does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If revision is not found (error 404) on the repo.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  If the branch already exists on the repo (error 409) and `exist_ok` is
  set to `False`.

Tag a given commit of a repo on the Hub.

#### create_webhook[[huggingface_hub.HfApi.create_webhook]]

```python
create_webhook（url：str | None = None，job_id：str | None = None，观看：list [dict | WebhookWatchedItem]，域：list [constants.WEBHOOK_DOMAIN_T] | None = None，秘密：str | None = None，秘密：dict [str，str] | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11578)

**Parameters:**

url (`str`) : URL to send the payload to.

job_id (`str`) : ID of the source Job to trigger with the webhook payload in the environment variable WEBHOOK_PAYLOAD. Additional environment variables are available for convenience: WEBHOOK_REPO_ID, WEBHOOK_REPO_TYPE and WEBHOOK_SECRET.

watched (`list[WebhookWatchedItem]`) : List of [WebhookWatchedItem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookWatchedItem) to be watched by the webhook. It can be users, orgs, models, datasets, spaces or buckets. Watched items can also be provided as plain dictionaries.

domains (`list[Literal["repo", "discussion"]]`, optional) : List of domains to watch. It can be "repo", "discussion" or both. Defaults to both.

secret (`str`, optional) : A secret to sign the payload with.

secrets (`dict[str, str]`, optional) : Secret environment variables for the Job triggered by the webhook (e.g. `{"HF_TOKEN": "hf_***"}`). Only valid with `job_id`. The source Job's secrets are not copied to the webhook, so pass them here.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [WebhookInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookInfo)

Info about the newly created webhook.

Create a new webhook.

The webhook can either send a payload to a URL, or trigger a Job to run on Hugging Face infrastructure.
This function should be called with one of `url` or `job_id`, but not both.

Example:

Create a webhook that sends a payload to a URL

```python
>>> 从 Huggingface_hub 导入 create_webhook
>>> 有效负载 = create_webhook(
... 观看=[{"type": "user", "name": "julien-c"}, {"type": "org", "name": "HuggingFaceH4"}],
... url =“https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
... 域=["repo", "讨论"],
...秘密=“我的秘密”，
...）
>>> 打印（有效负载）
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    url =“https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
    工作=无，
    观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    域=[“回购”，“讨论”]，
    秘密=“我的秘密”，
    禁用=假，
）
```

Run a Job and then create a webhook that triggers this Job

```python>>> 从 Huggingface_hub 导入 create_webhook, run_job
>>> 作业 = run_job(
...图像=“ubuntu”，
... command=["bash", "-c", r"echo $WEBHOOK_REPO_ID 中发生事件: $WEBHOOK_PAYLOAD"],
...）
>>> 有效负载 = create_webhook(
... 观看=[{"type": "user", "name": "julien-c"}, {"type": "org", "name": "HuggingFaceH4"}],
... job_id=job.id,
... 域=["repo", "讨论"],
...秘密=“我的秘密”，
...）
>>> 打印（有效负载）
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    网址=无，
    工作=工作规范（
        docker_image='ubuntu',
        space_id=无，
        command=['bash', '-c', 'echo $WEBHOOK_REPO_ID 中发生事件：$WEBHOOK_PAYLOAD'],
        参数=[],
        环境={},
        秘密=[],
        风味='CPU-基本',
        超时=无，
        标签=无，
        拱门=无
    ),
    观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    域=[“回购”，“讨论”]，
    秘密=“我的秘密”，
    禁用=假，
）
```

#### dataset_info[[huggingface_hub.HfApi.dataset_info]]

```蟒蛇dataset_info(repo_id: str，修订版：str | None = None，超时：float | None = None，files_metadata：bool = False，展开：list[ExpandDatasetProperty_T] | None = None，token：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3390)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`, *optional*) : The revision of the dataset repository from which to get the information.

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub.

files_metadata (`bool`, *optional*) : Whether or not to retrieve metadata for files in the repository (size, LFS metadata, etc). Defaults to `False`.

expand (`list[ExpandDatasetProperty_T]`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `files_metadata` is passed. Possible values are `"author"`, `"cardData"`, `"citation"`, `"createdAt"`, `"disabled"`, `"description"`, `"downloads"`, `"downloadsAllTime"`, `"gated"`, `"lastModified"`, `"likes"`, `"mainSize"`, `"paperswithcode_id"`, `"private"`, `"siblings"`, `"sha"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, and `"resourceGroup"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [hf_api.DatasetInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DatasetInfo)

The dataset repository information.

Get info on one specific dataset on huggingface.co.

Dataset can be private if you pass an acceptable token.

> [!TIP]
> Raises the following errors:
>
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)
>       If the revision to download from cannot be found.

#### delete_branch[[huggingface_hub.HfApi.delete_branch]]

```python
delete_branch(repo_id: str, 分支: str, token: bool | str | None = None, repo_type: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7318)

**Parameters:**

repo_id (`str`) : The repository in which a branch will be deleted. Example: `"user/my-cool-model"`. 

branch (`str`) : The name of the branch to delete. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if creating a branch on a dataset or space, `None` or `"model"` if tagging a model. Default is `None`.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private
  but not authenticated or repo does not exist.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  If trying to delete a protected branch. Ex: `main` cannot be deleted.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  If trying to delete a branch that does not exist.

Delete a branch from a repo on the Hub.

#### delete_bucket[[huggingface_hub.HfApi.delete_bucket]]

```python
delete_bucket（bucket_id：str，missing_ok：bool = False，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14812)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

missing_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if the bucket does not exist.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `BucketNotFoundError`

- `BucketNotFoundError` -- If the bucket cannot be found and `missing_ok` is set to `False` (default).

Delete a bucket from the Hub.

Example:
```python
>>>从huggingface_hub导入delete_bucket
>>> delete_bucket(bucket_id="Wauplin/first-bucket")
>>> delete_bucket(bucket_id="Wauplin/first-bucket",missing_ok=True)
```

#### delete_collection[[huggingface_hub.HfApi.delete_collection]]

```python
delete_collection（collection_slug：str，missing_ok：bool = False，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10784)

**Parameters:**

collection_slug (`str`) : Slug of the collection to delete. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.

missing_ok (`bool`, *optional*) : If `True`, do not raise an error if the collection doesn't exist.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Delete a collection on the Hub.

Example:

```py
>>>从huggingface_hub导入delete_collection
>>> collection = delete_collection("用户名/useless-collection-64f9a55bb3115b4f513ec026",missing_ok=True)
```

> [!WARNING]
> This is a non-revertible action. A deleted collection cannot be restored.

#### delete_collection_item[[huggingface_hub.HfApi.delete_collection_item]]

```python
delete_collection_item（collection_slug：str，item_object_id：str，missing_ok：bool = False，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10959)

**Parameters:**

collection_slug (`str`) : Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.

item_object_id (`str`) : ID of the item in the collection. This is not the id of the item on the Hub (repo_id or paper id). It must be retrieved from a [CollectionItem](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.CollectionItem) object. Example: `collection.items[0].item_object_id`.

missing_ok (`bool`, *optional*) : If `True`, do not raise an error if the item doesn't exist.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Delete an item from a collection.

Example:

```py
>>> 从 Huggingface_hub 导入 get_collection、delete_collection_item

# 先获取集合
>>> 集合 = get_collection("TheBloke/recent-models-64f9a55bb3115b4f513ec026")# 根据项目 ID 删除项目
>>> 删除_集合_项目(
... collection_slug="TheBloke/recent-models-64f9a55bb3115b4f513ec026",
... item_object_id=collection.items[-1].item_object_id,
...）
```

#### delete_file[[huggingface_hub.HfApi.delete_file]]

```python
删除文件（path_in_repo：str，repo_id：str，令牌：str | bool | None = None，repo_type：str | None = None，修订版：str | None = None，commit_message：str | None = None，commit_description：str | None = None，create_pr：bool | None = None，parent_commit：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6320)

**Parameters:**

path_in_repo (`str`) : Relative filepath in the repo, for example: `"checkpoints/1fec34a/weights.bin"`

repo_id (`str`) : The repository from which the file will be deleted, for example: `"username/custom_transformers"`

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if the file is in a dataset or space, `None` or `"model"` if in a model. Default is `None`.

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch.

commit_message (`str`, *optional*) : The summary / title / first line of the generated commit. Defaults to `f"Delete {path_in_repo} with huggingface_hub"`.

commit_description (`str`, *optional*) : The description of the generated commit

create_pr (`boolean`, *optional*) : Whether or not to create a Pull Request with that commit. Defaults to `False`. If `revision` is not set, PR is opened against the `"main"` branch. If `revision` is set and is a branch, PR is opened against this branch. If `revision` is set and is not a branch name (example: a commit oid), an `RevisionNotFoundError` is returned by the server.

parent_commit (`str`, *optional*) : The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`. If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`. Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be especially useful if the repo is updated / committed to concurrently.

Deletes a file in the given repo.

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)
>       If the revision to download from cannot be found.
>     - [EntryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.EntryNotFoundError)
>       If the file to download cannot be found.

#### delete_files[[huggingface_hub.HfApi.delete_files]]

```蟒蛇
delete_files（repo_id：str，delete_patterns：list [str]，令牌：bool | str | None = None，repo_type：str | None = None，修订版：str | None = None，commit_message：str | None = None，commit_description：str | None = None，create_pr：bool | None = None，parent_commit：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6410)

**Parameters:**

repo_id (`str`) : The repository from which the folder will be deleted, for example: `"username/custom_transformers"`

delete_patterns (`list[str]`) : List of files or folders to delete. Each string can either be a file path, a folder path, or a wildcard pattern. Patterns are Standard Wildcards (globbing patterns) as documented [here](https://tldp.org/LDP/GNU-Linux-Tools-Summary/html/x11655.htm). The pattern matching is based on [`fnmatch`](https://docs.python.org/3/library/fnmatch.html). Note that `fnmatch` matches `*` across path boundaries, unlike traditional Unix shell globbing. E.g. `["file.txt", "folder/", "data/*.parquet"]`

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. to the stored token.

repo_type (`str`, *optional*) : Type of the repo to delete files from. Can be `"model"`, `"dataset"` or `"space"`. Defaults to `"model"`.

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch.

commit_message (`str`, *optional*) : The summary (first line) of the generated commit. Defaults to `f"Delete files using huggingface_hub"`.

commit_description (`str`, *optional*) : The description of the generated commit.

create_pr (`boolean`, *optional*) : Whether or not to create a Pull Request with that commit. Defaults to `False`. If `revision` is not set, PR is opened against the `"main"` branch. If `revision` is set and is a branch, PR is opened against this branch. If `revision` is set and is not a branch name (example: a commit oid), an `RevisionNotFoundError` is returned by the server.

parent_commit (`str`, *optional*) : The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`. If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`. Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be especially useful if the repo is updated / committed to concurrently.

Delete files from a repository on the Hub.

If a folder path is provided, the entire folder is deleted as well as
all files it contained.

#### delete_folder[[huggingface_hub.HfApi.delete_folder]]

```蟒蛇
delete_folder（path_in_repo：str，repo_id：str，令牌：bool | str | None = None，repo_type：str | None = None，修订版：str | None = None，commit_message：str | None = None，commit_description：str | None = None，create_pr：bool | None = None，parent_commit：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6489)

**Parameters:**

path_in_repo (`str`) : Relative folder path in the repo, for example: `"checkpoints/1fec34a"`.

repo_id (`str`) : The repository from which the folder will be deleted, for example: `"username/custom_transformers"`

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. to the stored token.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if the folder is in a dataset or space, `None` or `"model"` if in a model. Default is `None`.

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch.

commit_message (`str`, *optional*) : The summary / title / first line of the generated commit. Defaults to `f"Delete folder {path_in_repo} with huggingface_hub"`.

commit_description (`str`, *optional*) : The description of the generated commit.

create_pr (`boolean`, *optional*) : Whether or not to create a Pull Request with that commit. Defaults to `False`. If `revision` is not set, PR is opened against the `"main"` branch. If `revision` is set and is a branch, PR is opened against this branch. If `revision` is set and is not a branch name (example: a commit oid), an `RevisionNotFoundError` is returned by the server.

parent_commit (`str`, *optional*) : The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`. If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`. Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be especially useful if the repo is updated / committed to concurrently.

Deletes a folder in the given repo.

Simple wrapper around [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit) method.

#### delete_inference_endpoint[[huggingface_hub.HfApi.delete_inference_endpoint]]

```python
delete_inference_endpoint（名称：str，命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10203)

**Parameters:**

name (`str`) : The name of the Inference Endpoint to delete.

namespace (`str`, *optional*) : The namespace in which the Inference Endpoint is located. Defaults to the current user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Delete an Inference Endpoint.

This operation is not reversible. If you don't want to be charged for an Inference Endpoint, it is preferable
to pause it with [pause_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_inference_endpoint) or scale it to zero with [scale_to_zero_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.scale_to_zero_inference_endpoint).

For convenience, you can also delete an Inference Endpoint using [InferenceEndpoint.delete()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.delete).

#### delete_repo[[huggingface_hub.HfApi.delete_repo]]

```pythondelete_repo（repo_id：str，令牌：str | bool | None = None，repo_type：str | None = None，missing_ok：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4969)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model.

missing_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if repo does not exist.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If the repository to delete from cannot be found and `missing_ok` is set to False (default).

Delete a repo from the HuggingFace Hub. CAUTION: this is irreversible.

#### delete_resource_group[[huggingface_hub.HfApi.delete_resource_group]]

```python
delete_resource_group（组织：str，resource_group_id：str，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12372)

**Parameters:**

organization (`str`) : Name of the organization.

resource_group_id (`str`) : ID of the resource group, as a 24-character hexadecimal string.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Delete a resource group of an organization.

Requires being an admin of the organization.

#### delete_scheduled_job[[huggingface_hub.HfApi.delete_scheduled_job]]

```python
delete_scheduled_job(scheduled_job_id: str, 命名空间: str | None = None, 标记: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13971)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Delete a scheduled compute Job on Hugging Face infrastructure.

#### delete_space_secret[[huggingface_hub.HfApi.delete_space_secret]]

```python
delete_space_secret(repo_id: str, key: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8364)

**Parameters:**

repo_id (`str`) : ID of the repo to update. Example: `"bigcode/in-the-stack"`.

key (`str`) : Secret key. Example: `"GITHUB_API_KEY"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Deletes a secret from a Space.

Secrets allow to set secret keys or tokens to a Space without hardcoding them.
For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

#### delete_space_variable[[huggingface_hub.HfApi.delete_space_variable]]

```python
delete_space_variable(repo_id: str, key: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8491)

**Parameters:**

repo_id (`str`) : ID of the repo to update. Example: `"bigcode/in-the-stack"`.

key (`str`) : Variable key. Example: `"MODEL_REPO_ID"`

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Deletes a variable from a Space.

Variables allow to set environment variables to a Space without hardcoding them.
For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets-and-environment-variables

#### delete_space_volumes[[huggingface_hub.HfApi.delete_space_volumes]]

```python
delete_space_volumes(repo_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9399)

**Parameters:**

repo_id (`str`) : ID of the Space to update. Example: `"username/my-space"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `BadRequestError`

- `BadRequestError` -- 
  If the Space has no volumes attached.

Remove all volumes from a Space.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> api.delete_space_volumes("用户名/我的空间")
```

#### delete_tag[[huggingface_hub.HfApi.delete_tag]]

```python
delete_tag(repo_id: str, tag: str, token: bool | str | None = None, repo_type: str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7444)

**Parameters:**

repo_id (`str`) : The repository in which a tag will be deleted. Example: `"user/my-cool-model"`. 

tag (`str`) : The name of the tag to delete. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if tagging a dataset or space, `None` or `"model"` if tagging a model. Default is `None`.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private
  but not authenticated or repo does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If tag is not found.

Delete a tag from a repo on the Hub.

#### delete_webhook[[huggingface_hub.HfApi.delete_webhook]]

```蟒蛇
delete_webhook(webhook_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11932)

**Parameters:**

webhook_id (`str`) : The unique identifier of the webhook to delete.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `None`

Delete a webhook.

Example:
```python
>>>从huggingface_hub导入delete_webhook
>>> 删除_webhook("654bbbc16f2ec14d77f109cc")
```

#### disable_space_dev_mode[[huggingface_hub.HfApi.disable_space_dev_mode]]

```python
disable_space_dev_mode(repo_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8778)

**Parameters:**

repo_id (`str`) : ID of the Space to disable dev mode. Example: `"Salesforce/BLIP2"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about your Space.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) or [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
  are not authenticated.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  403 Forbidden: only the owner of a Space can set dev mode. If you want to handle a Space that you don't
  own, either ask the owner by opening a Discussion or duplicate the Space.
- [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) -- 
  If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
  a static Space, you can set it to private.

Disable dev mode on a Space.

Spaces Dev Mode eases the debugging of your application and makes iterating on Spaces faster by allowing you
to restart your application without stopping the Space container itself. Enabling dev mode requires a PRO or
Team & Enterprise plan, but disabling it is always allowed (e.g. after a subscription has expired). See
https://huggingface.co/docs/hub/spaces-dev-mode for more details.

#### disable_webhook[[huggingface_hub.HfApi.disable_webhook]]

```python
disable_webhook(webhook_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11879)

**Parameters:**

webhook_id (`str`) : The unique identifier of the webhook to disable.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [WebhookInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookInfo)

Info about the disabled webhook.

Disable a webhook (makes it "disabled").

Example:
```python>>>从huggingface_hub导入disable_webhook
>>> 禁用_webhook = 禁用_webhook("654bbbc16f2ec14d77f109cc")
>>> 禁用_webhook
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    url =“https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
    乔恩=无，
    观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    域=[“回购”，“讨论”]，
    秘密=“我的秘密”，
    禁用=真，
）
```

#### download_bucket_files[[huggingface_hub.HfApi.download_bucket_files]]

```python
download_bucket_files(bucket_id: str, 文件: list[tuple[str | BucketFile, str | Path]], raise_on_missing_files: bool = False, token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L15724)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

files (`list[tuple[Union[str, BucketFile], Union[str, Path]]]`) : Files to download as a list of tuple (source, destination). See description above for format details.

raise_on_missing_files (`bool`, *optional*) : If `True`, raise an `EntryNotFoundError` when a requested file does not exist in the bucket. If `False` (default), missing files are skipped with a warning.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Download files from a bucket.

Files input is a list of `(remote file, local file)` tuples where `remote file` is either the path of the file
in the bucket or a [BucketFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketFile) object, and `local file` is the destination path on the local filesystem.
When passing a [BucketFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketFile) object (obtained from [list_bucket_tree()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_bucket_tree)), the method will skip the metadata
fetching step and directly download the files.

Example:
```python
>>> 从 Huggingface_hub 导入 download_bucket_files

>>> download_bucket_files(
...bucket_id="用户名/我的bucket",
... 文件=[
...（“模型/model.safetensors”，“./local/model.safetensors”），
...（“config.json”，“./local/config.json”），
...],
...）
```

```python
>>> 从 Huggingface_hub 导入 download_bucket_files、list_bucket_tree>>> parquet_files = [list_bucket_tree 中文件的文件(bucket_id="username/my-bucket") if file.path.endswith(".parquet")]
>>> download_bucket_files(
...bucket_id="用户名/我的bucket",
... files=[(file, f"./local/{file.path}") for parquet_files 中的文件],
...）
```

#### duplicate_repo[[huggingface_hub.HfApi.duplicate_repo]]

```python
重复_repo（from_id：str，to_id：str | None = None，repo_type：str | None = None，私有：bool | None = None，可见性：RepoVisibility_T | None = None，令牌：bool | str | None = None，exist_ok：bool = False，resource_group_id：str | None = None，space_hardware：SpaceHardware | None = None，space_sleep_time：int | None = None， space_secrets: list[dict[str, str]] | None = None, space_variables: list[dict[str, str]] | None = None, space_volumes: list[Volume] | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9154)

**Parameters:**

from_id (`str`) : ID of the repo to duplicate. Example: `"openai/gdpval"`.

to_id (`str`, *optional*) : ID of the new repo. Example: `"myorg/my-gdpval"`. If not provided, the new repo will have the same name as the original repo, but in your account.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if duplicating a dataset or Space, `None` or `"model"` if duplicating a model. Default is `None`.

private (`bool`, *optional*) : Whether the new repo should be private or not. Defaults to the same privacy as the original repo. Cannot be passed together with `visibility`.

visibility (`Literal["public", "private", "protected"]`, *optional*) : Visibility of the new repo. Can be `"public"` or `"private"`, or `"protected"` for Spaces. Defaults to the same visibility as the original repo.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

exist_ok (`bool`, *optional*, defaults to `False`) : If `True`, do not raise an error if repo already exists.

resource_group_id (`str`, *optional*) : Resource group in which to create the new repo. Resource groups is only available for Enterprise Hub organizations and allow to define which members of the organization can access the resource. The ID of a resource group can be found in the URL of the resource's page on the Hub (e.g. `"66670e5163145ca562cb1988"`). To learn more about resource groups, see https://huggingface.co/docs/hub/en/security-resource-groups.

space_hardware (`SpaceHardware` or `str`, *optional*) : Choice of Hardware if repo_type is "space". Example: `"t4-medium"`. See [SpaceHardware](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceHardware) for a complete list.

space_sleep_time (`int`, *optional*) : Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want your Space to sleep (default behavior for upgraded hardware). For free hardware, you can't configure the sleep time (value is fixed to 48 hours of inactivity). Only applicable if repo_type is "space". See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.

space_secrets (`list[dict[str, str]]`, *optional*) : A list of secret keys to set in your Space. Each item is in the form `{"key": ..., "value": ..., "description": ...}` where description is optional. Only applicable if repo_type is "space". For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

space_variables (`list[dict[str, str]]`, *optional*) : A list of public environment variables to set in your Space. Each item is in the form `{"key": ..., "value": ..., "description": ...}` where description is optional. Only applicable if repo_type is "space". For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets-and-environment-variables.

space_volumes (`list[Volume]`, *optional*) : A list of [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) objects to mount in the Space at duplication time. Each volume has a `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), a `source` (repo or bucket ID), a `mount_path` (path inside the container), and optional `revision`, `read_only`, and `path` fields. Only applicable if repo_type is "space".

**Returns:** [DuplicatedRepoUrl](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DuplicatedRepoUrl)

URL to the newly created repo. Value is a subclass of [RepoUrl](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.RepoUrl) (and of `str`)
containing attributes like `endpoint`, `repo_type`, `repo_id` and `files_copy_pending`.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or `HfHubHTTPError`

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If one of `from_id` or `to_id` cannot be found. This may be because it doesn't exist,
  or because it is set to `private` and you do not have access.
- `HfHubHTTPError` -- 
  If the HuggingFace API returned an error

Duplicate a repo on the Hub (model, dataset, or Space).

This performs a server-side copy that preserves full git history and LFS objects
without requiring a local download/upload round-trip.

The git history is copied right away, but the LFS/Xet files may still be copied in the background once this
method returns. In that case, `files_copy_pending` is `True` on the returned value and downloading these files
from the new repo may fail until the copy is complete.

Example:
```python
>>>从huggingface_hub导入duplicate_repo

# 将模型复制到您的帐户
>>> repo_url=duplicate_repo(“google/gemma-7b”)
>>> 仓库地址
RepoUrl('https://huggingface.co/nateraw/gemma-7b',...)
>>> repo_url.files_copy_pending
真实# 使用自定义名称复制数据集
>>>licate_repo("openai/gdpval", to_id="myorg/my-gdpval", repo_type="dataset")
RepoUrl('https://huggingface.co/datasets/myorg/my-gdpval',...)

# 使用自定义硬件复制空间
>>>plicated_repo（“multimodalart/dreambooth-training”，repo_type =“space”，space_hardware =“t4-medium”）
RepoUrl('https://huggingface.co/spaces/nateraw/dreambooth-training',...)
```

#### edit_discussion_comment[[huggingface_hub.HfApi.edit_discussion_comment]]

```蟒蛇
edit_discussion_comment（repo_id：str，discussion_num：int，comment_id：str，new_content：str，令牌：bool | str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8164)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

comment_id (`str`) : The ID of the comment to edit.

new_content (`str`) : The new content of the comment. Comments support markdown formatting.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [DiscussionComment](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionComment)

the edited comment

Edits a comment on a Discussion / Pull Request.

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### enable_space_dev_mode[[huggingface_hub.HfApi.enable_space_dev_mode]]

```python
enable_space_dev_mode(repo_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8739)

**Parameters:**

repo_id (`str`) : ID of the Space to enable dev mode. Example: `"Salesforce/BLIP2"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about your Space.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) or [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
  are not authenticated.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  403 Forbidden: only the owner of a Space can set dev mode. If you want to handle a Space that you don't
  own, either ask the owner by opening a Discussion or duplicate the Space.
- [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) -- 
  If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
  a static Space, you can set it to private.

Enable dev mode on a Space.

Spaces Dev Mode eases the debugging of your application and makes iterating on Spaces faster by allowing you
to restart your application without stopping the Space container itself. This feature is available as part of
a PRO or Team & Enterprise plan. See https://huggingface.co/docs/hub/spaces-dev-mode for more details.

#### enable_webhook[[huggingface_hub.HfApi.enable_webhook]]

```python
enable_webhook(webhook_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11826)

**Parameters:**

webhook_id (`str`) : The unique identifier of the webhook to enable.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [WebhookInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookInfo)

Info about the enabled webhook.

Enable a webhook (makes it "active").

Example:
```python
>>>从huggingface_hub导入enable_webhook
>>>enabled_webhook = enable_webhook("654bbbc16f2ec14d77f109cc")
>>>enabled_webhook
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    工作=无，
    url =“https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
    观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    域=[“回购”，“讨论”]，
    秘密=“我的秘密”，禁用=假，
）
```

#### fetch_job_logs[[huggingface_hub.HfApi.fetch_job_logs]]

```python
fetch_job_logs(job_id: str, 命名空间: str | None = None, follow: bool = False, tail: int | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12954)

**Parameters:**

job_id (`str`) : ID of the Job. 

namespace (`str`, *optional*) : The namespace where the Job is running. Defaults to the current user's namespace. 

follow (`bool`, *optional*) : If `True`, stream logs in real-time until the job completes (blocking). If `False` (default), fetch only the currently available logs and return immediately (non-blocking). 

tail (`int`, *optional*) : Maximum number of lines to return from the logs. When combined with `follow=True`, starts from the last N lines and continues streaming new logs. When `follow=False`, returns only the last N lines from currently available logs. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Fetch all the logs from a compute Job on Hugging Face infrastructure.

Example:

```蟒蛇
>>> 从 Huggingface_hub 导入 fetch_job_logs, run_job
>>> job = run_job(image="python:3.12", command=["python", "-c" ,"print('来自 HF 计算的你好！')"])
>>> 登录 fetch_job_logs(job_id=job.id):
...打印（日志）
来自 HF 计算的您好！

>>> # 非阻塞：仅获取当前可用的日志
>>> 登录 fetch_job_logs(job_id=job.id, follow=False):
...打印（日志）>>> # 从最后 100 行开始流式传输日志
>>> 登录 fetch_job_logs(job_id=job.id, follow=True, tail=100):
...打印（日志）
```

#### fetch_job_metrics[[huggingface_hub.HfApi.fetch_job_metrics]]

```python
fetch_job_metrics(job_id: str, 命名空间: str | None = None, follow: bool = False, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13034)

**Parameters:**

job_id (`str`) : ID of the Job. 

namespace (`str`, *optional*) : The namespace where the Job is running. Defaults to the current user's namespace. 

follow (`bool`, *optional*) : If `True`, stream metrics in real-time until the job completes (blocking). If `False` (default), fetch only the current metrics and return (non-blocking). 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Fetch the live metrics from a compute Job on Hugging Face infrastructure.

Example:

```python
>>> 从 Huggingface_hub 导入 fetch_job_metrics, run_job
>>> job = run_job(image="python:3.12", command=["python", "-c" ,"print('来自 HF 计算的你好！')"],flavor="a10g-small")
>>> fetch_job_metrics(job_id=job.id) 中的指标：
...打印（指标）
{
    “cpu_usage_pct”：0，
    “cpu_毫核数”：3500，
    “内存已用字节”：1306624，
    “内存总字节数”：15032385536，
    “rx_bps”：0，
    “tx_bps”：0，
    “GPU”：{
        “882fa930”：{
            “利用率”：0，
            “内存已用字节”：0，
            “内存总字节数”：22836000000
        }
    },
    “副本”：“57vr7”
}>>> # 流式传输指标直到作业完成
>>> fetch_job_metrics(job_id=job.id, follow=True) 中的指标：
...打印（指标）
```

#### fetch_space_logs[[huggingface_hub.HfApi.fetch_space_logs]]

```python
fetch_space_logs(repo_id: str, build: bool = False, follow: bool = False, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9018)

**Parameters:**

repo_id (`str`) : ID of the Space. Example: `"bigcode/in-the-stack"`.

build (`bool`, *optional*, defaults to `False`) : If `True`, fetch the container build logs (useful when a Space is stuck in `BUILD_ERROR`). If `False` (default), fetch the run logs, i.e. the stdout/stderr of the running application.

follow (`bool`, *optional*, defaults to `False`) : If `True`, stream logs in real-time (blocking) until the server closes the stream or `KeyboardInterrupt` is raised. If `False` (default), fetch only the currently buffered logs and return immediately (non-blocking, like `docker logs`).

token (`bool` or `str`, *optional*) : A valid user access token. Defaults to the locally saved token, which is the recommended authentication method. Set to `False` to disable authentication. See https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** `Iterable[str]`

A generator yielding log lines as they become available.

Fetch the run or build logs of a Space on the Hub.

Useful for debugging a Space that is failing to build or crashing at runtime,
especially from a script or agentic workflow where reading logs in a browser
is not an option.

Example:

```python
>>> 从 Huggingface_hub 导入 fetch_space_logs
>>> # 非阻塞：打印当前可用的运行日志并退出。
>>> 对于 fetch_space_logs("username/my-space") 中的行：
...打印（行，结束=“”）

>>> # 调试构建失败：
>>> 对于 fetch_space_logs("username/my-space", build=True) 中的行：
...打印（行，结束=“”）>>> # 流式传输运行日志，直到服务器关闭流。
>>> for line in fetch_space_logs("username/my-space", follow=True):
...打印（行，结束=“”）
```

#### file_exists[[huggingface_hub.HfApi.file_exists]]

```蟒蛇
file_exists（repo_id：str，文件名：str，repo_type：str | None = None，修订版：str | None = None，标记：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3949)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

filename (`str`) : The name of the file to check, for example: `"config.json"`

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space, `None` or `"model"` if getting repository info from a model. Default is `None`.

revision (`str`, *optional*) : The revision of the repository from which to get the information. Defaults to `"main"` branch.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:**

True if the file exists, False otherwise.

Checks if a file exists in a repository on the Hugging Face Hub.

Examples:
```py
>>> 从 Huggingface_hub 导入 file_exists
>>> file_exists("bigcode/starcoder", "config.json")
真实
>>> file_exists("bigcode/starcoder", "不是文件")
错误
>>> file_exists("bigcode/not-a-repo", "config.json")
错误
```

#### get_bucket_file_metadata[[huggingface_hub.HfApi.get_bucket_file_metadata]]

```python
get_bucket_file_metadata（bucket_id：str，remote_path：str，令牌：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L15665)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

remote_path (`str`) : The path of the file in the bucket.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [BucketFileMetadata](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketFileMetadata)

The file metadata containing size and xet information.

Fetch metadata of a file in a bucket.

Example:
```python
>>> 从 Huggingface_hub 导入 get_bucket_file_metadata
>>> 元数据 = get_bucket_file_metadata(
...bucket_id="用户名/我的bucket",
...remote_path="models/model.safetensors",
...）
>>> 元数据.size
42000
```

#### get_bucket_paths_info[[huggingface_hub.HfApi.get_bucket_paths_info]]

```python
get_bucket_paths_info(bucket_id: str, paths: Iterable[str], token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L15011)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

paths (`Iterable[str]`) : The paths to get information about. If a path does not exist, it is ignored without raising an exception. Only file paths are supported.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[BucketFile]`

The information about the paths, as an iterable of [BucketFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketFile) objects.

Get information about a bucket's paths.

Calls are made in batches of 1000 paths. Results are yielded as they are received.

Example:
```py
>>> 从 Huggingface_hub 导入 get_bucket_paths_info
>>> paths_info = get_bucket_paths_info("用户名/my-bucket", ["file.txt", "checkpoints/model.safetensors"])
>>> 获取 paths_info 中的信息：
...打印（信息）BucketFile(类型='文件'，路径='文件.txt'，大小=2379，xet_hash='96e637d9665bd35477b1908a23f2e254edfba0618dbd2d62f90a6baee7d139cf'，mtime=datetime.datetime(2024,9,25,15, 31, 2, 346000, tzinfo=datetime.timezone.utc))
BucketFile(type='file', path='checkpoints/model.safetensors', size=2408828, xet_hash='3ed0e9fefe788ddd61d1e26eba67057e9740a064b009256fbafadf6bb95785ca', mtime=datetime.datetime(2024, 9, 25, 15, 31, 2, 346000, tzinfo=datetime.timezone.utc))
```

#### get_collection[[huggingface_hub.HfApi.get_collection]]

```python
get_collection(collection_slug: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10563)

**Parameters:**

collection_slug (`str`) : Slug of the collection of the Hub. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Gets information about a Collection on the Hub.

Returns: [Collection](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.Collection)

Example:

```py
>>> 从 Huggingface_hub 导入 get_collection
>>> 集合 = get_collection("TheBloke/recent-models-64f9a55bb3115b4f513ec026")
>>> 集合.标题
“最近的型号”
>>> len(集合.项目)
37
>>> 集合.items[0]
集合项(
    item_object_id='651446103cd773a050bf64c2',
    item_id='TheBloke/U-Amethyst-20B-AWQ',
    item_type='型号',
    位置=88，
    注意=无
）
```

#### get_credits[[huggingface_hub.HfApi.get_credits]]

```python
get_credits(命名空间: str | None = None, 标记: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10440)

**Parameters:**

namespace (`str`, *optional*) : The user or organization to get the credits of. Defaults to the authenticated user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). A fine-grained token must have the "Billing > Read billing usage and payment method status" permission and an OAuth token must have the `read-billing` scope.

**Returns:** [CreditsInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CreditsInfo)

The total balance, the billing mode and the detail of each credit balance.

Get the credits balance of a user or an organization.

Credits are used across Hugging Face products (Jobs, Inference Providers, Spaces, ...).

Example:
```py
>>> 从 Huggingface_hub 导入 get_credits
>>> 积分 = get_credits()
>>> 积分.balance_usd
12.5
>>> 积分 = get_credits(namespace="my-org")
```

#### get_dataset_leaderboard[[huggingface_hub.HfApi.get_dataset_leaderboard]]

```蟒蛇get_dataset_leaderboard（repo_id：str，base_model_only：bool | None = None，令牌：bool | str | None = None，超时：float | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3460)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`. For example: `"allenai/olmOCR-bench"`.

base_model_only (`bool` or `None`, *optional*) : By default, the leaderboard only includes models that have no declared `base_model` relation (i.e. canonical/root repos), matching the Hub's default leaderboard view. Fine-tuned or derivative repos that declare a parent model are excluded. Pass `base_model_only=False` to disable this filter and include every submitted result, regardless of whether the model declares a base model relation.

token (`bool` or `str`, *optional*) : A valid user access token. Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub.

**Returns:** `list[DatasetLeaderboardEntry]`

A list of [DatasetLeaderboardEntry](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DatasetLeaderboardEntry) objects representing
the leaderboard entries, sorted by rank.

Get the leaderboard for a dataset on the Hub.

The leaderboard ranks models based on their evaluation scores on the given benchmark
dataset. Not all datasets have leaderboards — only benchmark datasets with evaluation
results submitted to them. This gives a dataset-centric view of scores; for a model-centric
view, use [model_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.model_info) with `expand=["evalResults"]`.

> [!TIP]
> Raises the following errors:
>
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError)
>       If the dataset does not have a leaderboard.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> 排行榜 = api.get_dataset_leaderboard("allenai/olmOCR-bench")
>>> 排行榜[0].model_id
'datalab-to/chandra-ocr-2'
>>> 排行榜[0].rank
1

# 也包括微调/衍生模型
>>> full_leaderboard = api.get_dataset_leaderboard("allenai/olmOCR-bench", base_model_only=False)
```

#### get_dataset_tags[[huggingface_hub.HfApi.get_dataset_tags]]

```python
获取数据集标签（）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2467)

List all valid dataset tags as a nested namespace object.

#### get_discussion_details[[huggingface_hub.HfApi.get_discussion_details]]

```python
get_discussion_details（repo_id：str，discussion_num：int，repo_type：str | None = None，token：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7639)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Fetches a Discussion's / Pull Request 's details from the Hub.

Returns: [DiscussionWithDetails](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionWithDetails)

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### get_full_repo_name[[huggingface_hub.HfApi.get_full_repo_name]]

```python
get_full_repo_name（model_id：str，组织：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7493)

**Parameters:**

model_id (`str`) : The name of the model.

organization (`str`, *optional*) : If passed, the repository name will be in the organization namespace instead of the user namespace.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `str`

The repository name in the user's namespace
({username}/{model_id}) if no organization is passed, and under the
organization namespace ({organization}/{model_id}) otherwise.

Returns the repository name for a given model ID and optional
organization.

#### get_hf_file_metadata[[huggingface_hub.HfApi.get_hf_file_metadata]]

```python
get_hf_file_metadata（url：str，令牌：bool | str | None = None，超时：float | None = 10）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6560)

**Parameters:**

url (`str`) : File url, for example returned by [hf_hub_url()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.hf_hub_url).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

timeout (`float`, *optional*, defaults to 10) : How many seconds to wait for the server to send metadata before giving up.

**Returns:**

A [HfFileMetadata](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.HfFileMetadata) object containing metadata such as location, etag, size and commit_hash.

Fetch metadata of a file versioned on the Hub for a given url.

#### get_inference_endpoint[[huggingface_hub.HfApi.get_inference_endpoint]]

```python
get_inference_endpoint（名称：str，命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9962)

**Parameters:**

name (`str`) : The name of the Inference Endpoint to retrieve information about.

namespace (`str`, *optional*) : The namespace in which the Inference Endpoint is located. Defaults to the current user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the requested Inference Endpoint.

Get information about an Inference Endpoint.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> 端点 = api.get_inference_endpoint("my-text-to-image")
>>> 端点
InferenceEndpoint(name='my-text-to-image', ...)# 获取状态
>>> 端点.状态
‘运行’
>>> 端点.url
'https://68a0f3b5c6ee5c9dcc0e0a01.endpoints.huggingface.cloud'

# 运行推理
>>> 端点.client.text_to_image(...)
```

#### get_model_tags[[huggingface_hub.HfApi.get_model_tags]]

```python
获取模型标签（）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2458)

List all valid model tags as a nested namespace object

#### get_organization_overview[[huggingface_hub.HfApi.get_organization_overview]]

```python
get_organization_overview（组织：str，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12150)

**Parameters:**

organization (`str`) : Name of the organization to get an overview of.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Organization`

An `Organization` object with the organization's overview.

**Raises:** ``HTTPError``

- [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError) -- 
  HTTP 404 If the organization does not exist on the Hub.

Get an overview of an organization on the Hub.

#### get_paths_info[[huggingface_hub.HfApi.get_paths_info]]

```蟒蛇
get_paths_info(repo_id: str, paths: list[str] | str, Expand: bool = False, revision: str | None = None, repo_type: str | None = None, token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4450)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

paths (`Union[list[str], str]`, *optional*) : The paths to get information about. If a path do not exist, it is ignored without raising an exception.

expand (`bool`, *optional*, defaults to `False`) : Whether to fetch more information about the paths (e.g. last commit and files' security scan results). This operation is more expensive for the server so only 50 results are returned per page (instead of 1000). As pagination is implemented in `huggingface_hub`, this is transparent for you except for the time it takes to get the results.

revision (`str`, *optional*) : The revision of the repository from which to get the information. Defaults to `"main"` branch.

repo_type (`str`, *optional*) : The type of the repository from which to get the information (`"model"`, `"dataset"` or `"space"`. Defaults to `"model"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `list[Union[RepoFile, RepoFolder]]`

The information about the paths, as a list of [RepoFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.RepoFile) and `RepoFolder` objects.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
  does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If revision is not found (error 404) on the repo.

Get information about a repo's paths.

Example:
```py
>>> 从 Huggingface_hub 导入 get_paths_info
>>> paths_info = get_paths_info("allenai/c4", ["README.md", "en"], repo_type="dataset")
>>> 路径信息
[
    RepoFile(路径='README.md'，大小=2379，blob_id='f84cb4c97182890fc1dbdeaf1a6a468fd27b4fff'，lfs=无，last_commit=无，安全=无),
    RepoFolder(path='en',tree_id='dc943c4c40f53d02b31ced1defa7e5f438d5862e',last_commit=无)
]
```

#### get_repo_discussions[[huggingface_hub.HfApi.get_repo_discussions]]

```python
get_repo_discussions（repo_id：str，作者：str | None = None，discussion_type：constants.DiscussionTypeFilter | None = None，discussion_status：constants.DiscussionStatusFilter | None = None，repo_type：str | None = None，token：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7531)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

author (`str`, *optional*) : Pass a value to filter by discussion author. `None` means no filter. Default is `None`.

discussion_type (`str`, *optional*) : Set to `"pull_request"` to fetch only pull requests, `"discussion"` to fetch only discussions. Set to `"all"` or `None` to fetch both. Default is `None`.

discussion_status (`str`, *optional*) : Set to `"open"` (respectively `"closed"`) to fetch only open (respectively closed) discussions. Set to `"all"` or `None` to fetch both. Default is `None`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if fetching from a dataset or space, `None` or `"model"` if fetching from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterator[Discussion]`

An iterator of [Discussion](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.Discussion) objects.

Fetches Discussions and Pull Requests for the given repo.

Example:

Collecting all discussions of a repo in a list:

```python>>> 从 Huggingface_hub 导入 get_repo_discussions
>>> comments_list = list(get_repo_discussions(repo_id="bert-base-uncased"))
```

Iterating over discussions of a repo:

```python
>>> 从 Huggingface_hub 导入 get_repo_discussions
>>> get_repo_discussions(repo_id="bert-base-uncased") 中的讨论：
... print(讨论.num, 讨论.标题)
```

#### get_resource_group[[huggingface_hub.HfApi.get_resource_group]]

```蟒蛇
get_resource_group（组织：str，resource_group_id：str，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12212)

**Parameters:**

organization (`str`) : Name of the organization.

resource_group_id (`str`) : ID of the resource group, as a 24-character hexadecimal string.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [ResourceGroup](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ResourceGroup)

the resource group, with its members and resources.

Get a resource group of an organization.

Requires being an admin of the group or of the organization.

#### get_safetensors_metadata[[huggingface_hub.HfApi.get_safetensors_metadata]]

```蟒蛇
get_safetensors_metadata（repo_id：str，repo_type：str | None = None，修订版：str | None = None，标记：bool | str | None = None，超时：float | None = 10）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6944)

**Parameters:**

repo_id (`str`) : A user or an organization name and a repo name separated by a `/`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if the file is in a dataset or space, `None` or `"model"` if in a model. Default is `None`.

revision (`str`, *optional*) : The git revision to fetch the file from. Can be a branch name, a tag, or a commit hash. Defaults to the head of the `"main"` branch.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

timeout (`float`, *optional*, defaults to 10) : How many seconds to wait for the server to send data before giving up, passed to each request that fetches a safetensors file header. Set to `None` to disable the timeout (not recommended, as a stalled connection can hang the call indefinitely).

**Returns:** `SafetensorsRepoMetadata`

information related to safetensors repo.

**Raises:** `NotASafetensorsRepoError` or `SafetensorsParsingError`

- `NotASafetensorsRepoError` -- 
  If the repo is not a safetensors repo i.e. doesn't have either a
  `model.safetensors` or a `model.safetensors.index.json` file.
- `SafetensorsParsingError` -- 
  If a safetensors file header couldn't be parsed correctly.

Parse metadata for a safetensors repo on the Hub.

We first check if the repo has a single safetensors file or a sharded safetensors repo. If it's a single
safetensors file, we parse the metadata from this file. If it's a sharded safetensors repo, we parse the
metadata from the index file and then parse the metadata from each shard.

To parse metadata from a single safetensors file, use [parse_safetensors_file_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.parse_safetensors_file_metadata).
To get every shard header of a sharded model on `main` in a single request, use [get_sharded_safetensors_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_sharded_safetensors_metadata).

For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

Example:
```py
# 使用单个权重文件解析存储库
>>> 元数据 = get_safetensors_metadata("bigscience/bloomz-560m")
>>> 元数据
SafetensorsRepoMetadata(
    元数据=无，
    分片=假，
    weight_map={'h.0.input_layernorm.bias': 'model.safetensors', ...},
    files_metadata={'model.safetensors': SafetensorsFileMetadata(...)}
）
>>>metadata.files_metadata["model.safetensors"].metadata
{'格式'：'点'}# 使用分片模型解析存储库
>>> 元数据 = get_safetensors_metadata("bigscience/bloom")
解析安全张量文件：100%|██████████████████████████████████████████| 72/72 [00:12<00:00,  5.78it/s]
>>> 元数据
SafetensorsRepoMetadata(元数据={'total_size': 352494542848}，分片=True，weight_map={...}，files_metadata={...})
>>> len(metadata.files_metadata)
72 # 所有安全张量文件均已获取

# 使用分片模型解析存储库
>>> get_safetensors_metadata("runwayml/stable-diffusion-v1-5")
NotASafetensorsRepoError：“runwayml/stable-diffusion-v1-5”不是 safetensors 存储库。找不到“model.safetensors.index.json”或“model.safetensors”文件。
```

#### get_sharded_safetensors_metadata[[huggingface_hub.HfApi.get_sharded_safetensors_metadata]]

```python
get_sharded_safetensors_metadata(repo_id: str，文件名：str = 'model.safetensors.index.json'，标记：bool | str | None = None，超时：float | None = 10)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7099)

**Parameters:**

repo_id (`str`) : A user or an organization name and a repo name separated by a `/`.

filename (`str`, *optional*) : Path of the safetensors index file in the repo. Defaults to `"model.safetensors.index.json"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

timeout (`float`, *optional*, defaults to 10) : How many seconds to wait for the server to send data before giving up. Set to `None` to disable the timeout (not recommended, as a stalled connection can hang the call indefinitely).

**Returns:** `SafetensorsRepoMetadata`

the same metadata as [get_safetensors_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_safetensors_metadata).

Get the metadata of every shard of a sharded safetensors model on `main` from the Hub in a single request,
instead of [get_safetensors_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_safetensors_metadata) parsing each shard header. Hugging Face Hub only.

Example:
```py
>>> 元数据 = get_sharded_safetensors_metadata("HuggingFaceH4/zephyr-7b-beta")
>>> len(metadata.files_metadata)
8
```

#### get_space_runtime[[huggingface_hub.HfApi.get_space_runtime]]

```蟒蛇
get_space_runtime(repo_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8520)

**Parameters:**

repo_id (`str`) : ID of the repo to update. Example: `"bigcode/in-the-stack"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about a Space including Space stage and hardware.

Gets runtime information about a Space.

#### get_space_secrets[[huggingface_hub.HfApi.get_space_secrets]]

```python
get_space_secrets(repo_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8390)

**Parameters:**

repo_id (`str`) : ID of the repo to query. Example: `"bigcode/in-the-stack"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `dict[str, SpaceSecret]`

Dictionary of `SpaceSecret` objects keyed by secret name.

Gets all secrets from a Space.

Secret values are write-only and cannot be read back. Only the key, description, and last update time
are returned.

Secrets allow to set secret keys or tokens to a Space without hardcoding them.
For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()>>> api.get_space_secrets("用户名/我的空间")
{'HF_TOKEN'：SpaceSecret（key='HF_TOKEN'，描述='...'，updated_at=datetime.datetime（...））}
```

#### get_space_variables[[huggingface_hub.HfApi.get_space_variables]]

```python
get_space_variables(repo_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8427)

**Parameters:**

repo_id (`str`) : ID of the repo to query. Example: `"bigcode/in-the-stack"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Gets all variables from a Space.

Variables allow to set environment variables to a Space without hardcoding them.
For more details, see https://huggingface.co/docs/hub/spaces-overview#managing-secrets-and-environment-variables

#### get_user_overview[[huggingface_hub.HfApi.get_user_overview]]

```python
get_user_overview(用户名：str，标记：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12124)

**Parameters:**

username (`str`) : Username of the user to get an overview of.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `User`

A [User](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.User) object with the user's overview.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the user does not exist on the Hub.

Get an overview of a user on the Hub.

#### get_webhook[[huggingface_hub.HfApi.get_webhook]]

```蟒蛇
get_webhook(webhook_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11474)

**Parameters:**

webhook_id (`str`) : The unique identifier of the webhook to get.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [WebhookInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookInfo)

Info about the webhook.

Get a webhook by its id.

Example:
```python
>>> 从 Huggingface_hub 导入 get_webhook
>>> webhook = get_webhook("654bbbc16f2ec14d77f109cc")
>>> 打印（网络钩子）
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    工作=无，
    观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    url =“https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
    秘密=“我的秘密”，
    域=[“回购”，“讨论”]，
    禁用=假，
）
```

#### get_zero_gpu_quota[[huggingface_hub.HfApi.get_zero_gpu_quota]]

```python
get_zero_gpu_quota（令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8564)

**Parameters:**

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). A fine-grained token must have the "Billing > Read billing usage and payment method status" permission and an OAuth token must have the `read-billing` scope.

**Returns:** [ZeroGpuQuota](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.ZeroGpuQuota)

The ZeroGPU quota of the authenticated user.

Get the ZeroGPU quota of the authenticated user.

Useful to track ZeroGPU usage when calling ZeroGPU Spaces programmatically (e.g. from an app, an agent or
an MCP server). See https://huggingface.co/docs/hub/spaces-zerogpu for more details.

Example:
```py
>>> 从 Huggingface_hub 导入 get_zero_gpu_quota
>>> 配额 = get_zero_gpu_quota()
>>> 配额
ZeroGpuQuota(base=2400,剩余=1810,resets_at=datetime.datetime(2026,9,30,9,12,3,tzinfo=datetime.timezone.utc),overquota_used=0)
>>> print(f"{quota.remaining / 60:.1f} 还剩分钟")还剩 30.2 分钟
```

#### grant_access[[huggingface_hub.HfApi.grant_access]]

```python
grant_access（repo_id：str，用户：str，repo_type：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11419)

**Parameters:**

repo_id (`str`) : The id of the repo to grant access to.

user (`str`) : The username of the user to grant access.

repo_type (`str`, *optional*) : The type of the repo to grant access to. Must be one of `model`, `dataset` or `space`. Defaults to `model`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 400 if the repo is not gated.
- `HfHubHTTPError` -- 
  HTTP 400 if the user already has access to the repo.
- `HfHubHTTPError` -- 
  HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
  or `admin` role in the organization the repo belongs to or if you passed a `read` token.
- `HfHubHTTPError` -- 
  HTTP 404 if the user does not exist on the Hub.

Grant access to a user for a given gated repo.

Granting access don't require for the user to send an access request by themselves. The user is automatically
added to the accepted list meaning they can download the files You can revoke the granted access at any time
using [cancel_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request) or [reject_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.reject_access_request).

For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

#### hf_hub_download[[huggingface_hub.HfApi.hf_hub_download]]

```蟒蛇
hf_hub_download（repo_id：str，文件名：str，子文件夹：str | None = None，repo_type：str | None = None，修订版：str | None = None，cache_dir：str | Path | None = None，local_dir：str | Path | None = None，force_download：bool = False，etag_timeout：float = 10，token：bool | str | None = None，local_files_only：bool =假，tqdm_class：类型[base_tqdm] | None = None，dry_run：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6639)

**Parameters:**

repo_id (`str`) : A user or an organization name and a repo name separated by a `/`.

filename (`str`) : The name of the file in the repo.

subfolder (`str`, *optional*) : An optional value corresponding to a folder inside the repository.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if downloading from a dataset or space, `None` or `"model"` if downloading from a model. Default is `None`.

revision (`str`, *optional*) : An optional Git revision id which can be a branch name, a tag, or a commit hash.

cache_dir (`str`, `Path`, *optional*) : Path to the folder where cached files are stored.

local_dir (`str` or `Path`, *optional*) : If provided, the downloaded file will be placed under this directory.

force_download (`bool`, *optional*, defaults to `False`) : Whether the file should be downloaded even if it already exists in the local cache.

etag_timeout (`float`, *optional*, defaults to `10`) : When fetching ETag, how many seconds to wait for the server to send data before giving up which is passed to `httpx2.request`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

local_files_only (`bool`, *optional*, defaults to `False`) : If `True`, avoid downloading the file and return the path to the local cached file if it exists.

tqdm_class (`tqdm`, *optional*) : If provided, overwrites the default behavior for the progress bar. Passed argument must inherit from `tqdm.auto.tqdm` or at least mimic its behavior. Defaults to the custom HF progress bar that can be disabled by setting `HF_HUB_DISABLE_PROGRESS_BARS` environment variable.

dry_run (`bool`, *optional*, defaults to `False`) : If `True`, perform a dry run without actually downloading the file. Returns a [DryRunFileInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DryRunFileInfo) object containing information about what would be downloaded.

**Returns:** `str` or [DryRunFileInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DryRunFileInfo)

- If `dry_run=False`: Local path of file or if networking is off, last version of file cached on disk.
- If `dry_run=True`: A [DryRunFileInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DryRunFileInfo) object containing download information.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) or `~utils.RemoteEntryNotFoundError` or [LocalEntryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.LocalEntryNotFoundError) or ``EnvironmentError`` or ``OSError`` or ``ValueError``

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If the repository to download from cannot be found. This may be because it doesn't exist,
  or because it is set to `private` and you do not have access.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If the revision to download from cannot be found.
- `~utils.RemoteEntryNotFoundError` -- 
  If the file to download cannot be found.
- [LocalEntryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.LocalEntryNotFoundError) -- 
  If network is disabled or unavailable and file is not found in cache.
- [`EnvironmentError`](https://docs.python.org/3/library/exceptions.html#EnvironmentError) -- 
  If `token=True` but the token cannot be found.
- [`OSError`](https://docs.python.org/3/library/exceptions.html#OSError) -- 
  If ETag cannot be determined.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If some parameter value is invalid.

Download a given file if it's not already present in the local cache.

The new cache file layout looks like this:
- The cache directory contains one subfolder per repo_id (namespaced by repo type)
- inside each repo folder:
  - refs is a list of the latest known revision => commit_hash pairs
  - blobs contains the actual file blobs (identified by their git-sha or sha256, depending on
  whether they're LFS files or not)
  - snapshots contains one subfolder per commit, each "commit" contains the subset of the files
  that have been resolved at that particular commit. Each filename is a symlink to the blob
  at that particular commit.

```
[96]。
└── [ 160] 模型--julien-c--EsperBERTo-small
    ├── [ 160] 斑点
    │ ├── [321M] 403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │ ├── [ 398] 7cb18dc9bafbfcf74629a4b760af1b160957a83e
    │ └── [1.4K] d7edf6bd2a681fb0175f7735299831ee1b22b812
    ├── [ 96] 参考文献
    │ └── [ 40] 主要
    └── 【128】快照
        ├── [ 128] 2439f60ef33a0d46d85da5001d52aeda5b00ce9f
        │ ├── [ 52] README.md -> ../../blobs/d7edf6bd2a681fb0175f7735299831ee1b22b812
        │ └── [ 76] pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd└── [ 128] bbc77c8132af1cc5cf678da3f1ddf2de43606d48
            ├── [ 52] README.md -> ../../blobs/7cb18dc9bafbfcf74629a4b760af1b160957a83e
            └── [ 76] pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
```

If `local_dir` is provided, the file structure from the repo will be replicated in this location. When using this
option, the `cache_dir` will not be used and a `.cache/huggingface/` folder will be created at the root of `local_dir`
to store some metadata related to the downloaded files. While this mechanism is not as robust as the main
cache-system, it's optimized for regularly pulling the latest version of a repository.

#### hide_discussion_comment[[huggingface_hub.HfApi.hide_discussion_comment]]

```python
hide_discussion_comment（repo_id：str，discussion_num：int，comment_id：str，token：bool | str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8221)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

comment_id (`str`) : The ID of the comment to edit.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [DiscussionComment](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionComment)

the hidden comment

Hides a comment on a Discussion / Pull Request.

> [!WARNING]
> Hidden comments' content cannot be retrieved anymore. Hiding a comment is irreversible.

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### inspect_job[[huggingface_hub.HfApi.inspect_job]]

```python
spect_job(job_id: str, 命名空间: str | None = None, 标记: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13190)

**Parameters:**

job_id (`str`) : ID of the Job. 

namespace (`str`, *optional*) : The namespace where the Job is running. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Inspect a compute Job on Hugging Face infrastructure.

Example:

```python
>>> 从huggingface_hub导入inspect_job，run_job
>>> job = run_job(image="python:3.12", command=["python", "-c" ,"print('来自 HF 计算的你好！')"])
>>> 检查作业(job_id=job.id)
职位信息(
    id='68780d00bbe36d38803f645f',
    create_at=datetime.datetime(2025, 7, 16, 20, 35, 12, 808000, tzinfo=datetime.timezone.utc),
    docker_image='python:3.12',
    space_id=无，
    command=['python', '-c', "print('来自 HF 计算的你好！')"],
    参数=[],
    环境={},
    秘密={},
    风味='CPU-基本',
    状态=JobStatus（阶段='正在运行'，消息=无）
）
```

#### inspect_scheduled_job[[huggingface_hub.HfApi.inspect_scheduled_job]]

```蟒蛇spect_scheduled_job（scheduled_job_id：str，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13932)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Inspect a scheduled compute Job on Hugging Face infrastructure.

Example:

```python
>>>从huggingface_hub导入inspect_scheduled_job，create_scheduled_job
>>> Scheduled_job = create_scheduled_job(image="python:3.12", command=["python", "-c" ,"print('来自 HF 计算的你好！')"], Schedule="@hourly")
>>> 检查_scheduled_job(scheduled_job_id=scheduled_job.id)
```

#### kernel_info[[huggingface_hub.HfApi.kernel_info]]

```python
kernel_info(repo_id: str，修订版：str | None = None，超时：float | None = None，令牌：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3600)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`, *optional*) : The revision of the kernel repository from which to get the information.

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [ModelInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ModelInfo)

The kernel repository information.

Get info on one specific kernel on huggingface.co.

#### list_accepted_access_requests[[huggingface_hub.HfApi.list_accepted_access_requests]]

```python
list_accepted_access_requests(repo_id: str, repo_type: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11077)

**Parameters:**

repo_id (`str`) : The id of the repo to get access requests for.

repo_type (`str`, *optional*) : The type of the repo to get access requests for. Must be one of `model`, `dataset` or `space`. Defaults to `model`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[AccessRequest]`

An iterable of `AccessRequest` objects. Each item contains a `username`,
`request_id`, `email`, `status` and `timestamp` attribute. If the gated repo has a custom form, the `fields`
attribute will be populated with user's answers.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 400 if the repo is not gated.
- `HfHubHTTPError` -- 
  HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
  or `admin` role in the organization the repo belongs to or if you passed a `read` token.

Get accepted access requests for a given gated repo.

An accepted request means the user has requested access to the repo and the request has been accepted. The user
can download any file of the repo. If the approval mode is automatic, this list should contains by default all
requests. Accepted requests can be cancelled or rejected at any time using [cancel_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request) and
[reject_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.reject_access_request). A cancelled request will go back to the pending list while a rejected request will
go to the rejected list. In both cases, the user will lose access to the repo.

For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

Example:
```py
>>> 从 Huggingface_hub 导入 list_accepted_access_requests>>> requests = list(list_accepted_access_requests("meta-llama/Llama-2-7b"))
>>> 长度（请求）
第411章
>>> 请求[0]
访问请求(
    用户名='clem',
    request_id='655f3a1c9e6b2d4f8a7c1e05',
    fullname='克莱姆🤗',
    电子邮件='***',
    时间戳=日期时间.日期时间(2023,11,23,18,4,53,828000,tzinfo=日期时间.时区.utc),
    状态='已接受',
    字段=无，
）
```

#### list_bucket_tree[[huggingface_hub.HfApi.list_bucket_tree]]

```蟒蛇
list_bucket_tree（bucket_id：str，前缀：str | None = None，递归：bool | None = None，令牌：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14956)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

prefix (`str`, *optional*) : Filter results to files whose path starts with this prefix.

recursive (`bool`, *optional*) : If `True`, list files recursively. If `False` (default), list files and directories only at root.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[Union[BucketFile, BucketFolder]]`

An iterable of [BucketFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketFile) and `BucketFolder` objects
containing file and directory information (path, etc.).

List files in a bucket.

Example:
```python
>>> 从 Huggingface_hub 导入 list_bucket_tree
>>> list_bucket_tree 中的 file_info(bucket_id="username/my-bucket"):
... print(file_info.path)

>>> # 按前缀过滤
>>> list_bucket_tree 中的 file_info(bucket_id="username/my-bucket", prefix="models/"):
... print(file_info.path)
```

#### list_buckets[[huggingface_hub.HfApi.list_buckets]]

```python
list_buckets（命名空间：str | None = None，搜索：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14763)

**Parameters:**

namespace (`str`, *optional*) : List buckets under this namespace (user or organization). Defaults to listing user's buckets.

search (`str`, *optional*) : A search string to filter bucket names.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[BucketInfo]`

An iterable of [BucketInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.BucketInfo) objects.

List buckets on the Hub under a certain namespace.

Example:
```python
>>> 从 Huggingface_hub 导入 list_buckets
>>> for bucket in list_buckets(): # 列出用户命名空间中的存储桶
...打印（桶）>>> for bucket in list_buckets(namespace="huggingface"): # 列出“huggingface”组织中的存储桶
...打印（桶）

>>> for bucket in list_buckets(search="my-prefix"): # 按名称过滤存储桶
...打印（桶）
```

#### list_collections[[huggingface_hub.HfApi.list_collections]]

```python
list_collections（所有者：list [str] | str | None = None，项目：list [str] | str | None = None，排序：CollectionSort_T | None = None，限制：int | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10507)

**Parameters:**

owner (`list[str]` or `str`, *optional*) : Filter by owner's username.

item (`list[str]` or `str`, *optional*) : Filter collections containing a particular items. Example: `"models/teknium/OpenHermes-2.5-Mistral-7B"`, `"datasets/squad"` or `"papers/2311.12983"`.

sort (`Literal["lastModified", "trending", "upvotes"]`, *optional*) : Sort collections by last modified, trending or upvotes.

limit (`int`, *optional*) : Maximum number of collections to be returned.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[Collection]`

an iterable of [Collection](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.Collection) objects.

List collections on the Huggingface Hub, given some filters.

> [!WARNING]
> When listing collections, the item list per collection is truncated to 4 items maximum. To retrieve all items
> from a collection, you must use [get_collection()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_collection).

#### list_daily_papers[[huggingface_hub.HfApi.list_daily_papers]]

```蟒蛇
list_daily_papers（日期：str | None = None，标记：bool | str | None = None，周：str | None = None，月：str | None = None，提交者：str | None = None，排序：DailyPapersSort_T | None = None，p：int | None = None，限制：int | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12599)

**Parameters:**

date (`str`, *optional*) : Date in ISO format (YYYY-MM-DD) for which to fetch daily papers. Defaults to most recent ones.

token (Union[bool, str, None], *optional*) : A valid user access token (string). Defaults to the locally saved token. To disable authentication, pass `False`.

week (`str`, *optional*) : Week in ISO format (YYYY-Www) for which to fetch daily papers. Example, `2025-W09`.

month (`str`, *optional*) : Month in ISO format (YYYY-MM) for which to fetch daily papers. Example, `2025-02`.

submitter (`str`, *optional*) : Username of the submitter to filter daily papers.

sort (`Literal["publishedAt", "trending"]`, *optional*) : Sort order for the daily papers. Can be either by `publishedAt` or by `trending`. Defaults to `"publishedAt"`

p (`int`, *optional*) : Page number for pagination. Defaults to 0.

limit (`int`, *optional*) : Limit of papers to fetch. Defaults to 50.

**Returns:** `Iterable[PaperInfo]`

an iterable of `huggingface_hub.hf_api.PaperInfo` objects.

List the daily papers published on a given date on the Hugging Face Hub.

Example:

```python
>>> 从 Huggingface_hub 导入 HfApi>>> api = HfApi()
>>> 列表(api.list_daily_papers(日期=“2025-10-29”))
```

#### list_dataset_parquet_files[[huggingface_hub.HfApi.list_dataset_parquet_files]]

```蟒蛇
list_dataset_parquet_files（repo_id：str，配置：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2873)

**Parameters:**

repo_id (`str`) : The dataset repository ID (e.g. `"username/dataset-name"`).

config (`str`, *optional*) : Filter by a specific config/subset name. When provided, only parquet files for that config are returned.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `list[DatasetParquetEntry]`

a list of `DatasetParquetEntry` objects
containing config, split, url and size for each parquet file.

List parquet files available for a dataset on the Hub.

All datasets hosted on the Hub are auto-converted to Parquet by the
[Dataset Viewer](https://huggingface.co/docs/dataset-viewer/parquet).
This method returns the list of parquet files with their URLs, configs,
splits and sizes.

Example:
```python
>>> 从 Huggingface_hub 导入 list_dataset_parquet_files
>>> 条目 = list_dataset_parquet_files("lhoestq/demo1")
>>> 条目[0]
DatasetParquetEntry(config='default', split='test', url='https://huggingface.co/...', size=4415)
```

#### list_datasets[[huggingface_hub.HfApi.list_datasets]]

```python
list_datasets（过滤器：str | Iterable [str] | None = None，作者：str | None = None，基准：Literal [True] | Literal ['official'] | str | None = None，dataset_name：str | None = None，gate：bool | None = None，language_creators：str | list [str] | None = None，语言：str | list [str] | None = None，多语言：str | list [str] | None = None， size_categories: str | list[str] | None = None, task_categories: str | list[str] | None = None, task_ids: str | list[str] | None = None, search: str | None = None, sort: DatasetSort_T | None = None, limit: int | None = None, expand: list[ExpandDatasetProperty_T] | None = None, full: bool | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2668)

**Parameters:**

filter (`str` or `Iterable[str]`, *optional*) : A string or list of string to filter datasets on the hub.

author (`str`, *optional*) : A string which identify the author of the returned datasets.

benchmark (`True`, `"official"`, `str`, *optional*) : Filter datasets by benchmark. Can be `True` or `"official"` to return official benchmark datasets. For future-compatibility, can also be a string representing the benchmark name (currently only "official" is supported).

dataset_name (`str`, *optional*) : A string or list of strings that can be used to identify datasets on the Hub by its name, such as `SQAC` or `wikineural`

gated (`bool`, *optional*) : A boolean to filter datasets on the Hub that are gated or not. By default, all datasets are returned. If `gated=True` is passed, only gated datasets are returned. If `gated=False` is passed, only non-gated datasets are returned.

language_creators (`str` or `List`, *optional*) : A string or list of strings that can be used to identify datasets on the Hub with how the data was curated, such as `crowdsourced` or `machine_generated`.

language (`str` or `List`, *optional*) : A string or list of strings representing a two-character language to filter datasets by on the Hub.

multilinguality (`str` or `List`, *optional*) : A string or list of strings representing a filter for datasets that contain multiple languages.

size_categories (`str` or `List`, *optional*) : A string or list of strings that can be used to identify datasets on the Hub by the size of the dataset such as `100K<n<1M` or `1M<n<10M`.

task_categories (`str` or `List`, *optional*) : A string or list of strings that can be used to identify datasets on the Hub by the designed task, such as `audio_classification` or `named_entity_recognition`.

task_ids (`str` or `List`, *optional*) : A string or list of strings that can be used to identify datasets on the Hub by the specific task such as `speech_emotion_recognition` or `paraphrase`.

search (`str`, *optional*) : A string that will be contained in the returned datasets.

sort (`DatasetSort_T`, *optional*) : The key with which to sort the resulting datasets. Possible values are "created_at", "downloads", "last_modified", "likes" and "trending_score".

limit (`int`, *optional*) : The limit on the number of datasets fetched. Leaving this option to `None` fetches all datasets.

expand (`list[ExpandDatasetProperty_T]`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `full` is passed. Possible values are `"author"`, `"cardData"`, `"citation"`, `"createdAt"`, `"disabled"`, `"description"`, `"downloads"`, `"downloadsAllTime"`, `"gated"`, `"lastModified"`, `"likes"`, `"mainSize"`, `"paperswithcode_id"`, `"private"`, `"siblings"`, `"sha"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, and `"resourceGroup"`.

full (`bool`, *optional*) : Whether to fetch all dataset data, including the `last_modified`, the `card_data` and  the files. Can contain useful information such as the PapersWithCode ID.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[DatasetInfo]`

an iterable of [huggingface_hub.hf_api.DatasetInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DatasetInfo) objects.

List datasets hosted on the Huggingface Hub, given some filters.

Example usage with the `filter` argument:

```蟒蛇
>>> 从 Huggingface_hub 导入 HfApi

>>> api = HfApi()# 列出所有数据集
>>> api.list_datasets()


# 仅列出文本分类数据集
>>> api.list_datasets(filter="task_categories:text-classification")


# 仅列出用于语言建模的俄语数据集
>>> api.list_datasets(
...过滤器=（“语言：ru”，“task_ids：语言建模”）
...）

# 列出 FiftyOne 数据集（由数据集卡中的标签“fiftyone”标识）
>>> api.list_datasets(filter="fiftyone")
```

Example usage with the `search` argument:

```蟒蛇
>>> 从 Huggingface_hub 导入 HfApi

>>> api = HfApi()

# 列出名称中包含“text”的所有数据集
>>> api.list_datasets(搜索=“文本”)# 列出由 google 制作的名称中带有“text”的所有数据集
>>> api.list_datasets（搜索=“文本”，作者=“谷歌”）
```

#### list_inference_catalog[[huggingface_hub.HfApi.list_inference_catalog]]

```python
list_inference_catalog（加速器：文字['cpu'，'gpu'，'神经元'] | str | None = None，引擎：文字['llamacpp'，'sglang'，'tei'，'vllm'] | str | None = None，许可证：str | None = None，任务：str | None = None，搜索：str | None = None，限制：int | None = None，token：bool |字符串|无=无）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9890)

**Parameters:**

accelerator (`str`, *optional*) : Only return models that have a recipe for this accelerator (`"cpu"`, `"gpu"` or `"neuron"`).

engine (`str`, *optional*) : Only return models that have a recipe for this inference engine (e.g. `"vllm"`, `"llamacpp"`, `"tei"`, `"sglang"`).

license (`str`, *optional*) : Only return models under this license (e.g. `"Apache 2.0"`).

task (`str`, *optional*) : Only return models for this task (e.g. `"text-generation"`).

search (`str`, *optional*) : Only return models matching this search query.

limit (`int`, *optional*) : The maximum number of models to return.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).

**Returns:** `list[InferenceCatalogModel]`

The models available in the catalog, each with its tested recipes.

List models available in the Hugging Face Inference Catalog.

The goal of the Inference Catalog is to provide a curated list of models that are optimized for inference
and for which default configurations have been tested. See https://endpoints.huggingface.co/catalog for a list
of available models in the catalog.

Use [create_inference_endpoint_from_catalog()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint_from_catalog) to deploy a model or a recipe from the catalog.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>>目录= api.list_inference_catalog（任务=“文本生成”，加速器=“神经元”）
>>> [(model.repo_id, [recipe.id for model.recipes]) 用于目录中的模型]
[('meta-llama/Llama-3.1-8B-Instruct', ['sizzling-biryani-g4xsi1ac', 'artisanal-quinoa-yz9ynamx']), ...]
```

> [!WARNING]
> `list_inference_catalog` is experimental. Its API is subject to change in the future. Please provide feedback
> if you have any suggestions or requests.

#### list_inference_endpoints[[huggingface_hub.HfApi.list_inference_endpoints]]

```python
list_inference_endpoints（命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9438)

**Parameters:**

namespace (`str`, *optional*) : The namespace to list endpoints for. Defaults to the current user. Set to `"*"` to list all endpoints from all namespaces (i.e. personal namespace and all orgs the user belongs to).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** list[InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

A list of all inference endpoints for the given namespace.

Lists all inference endpoints for the given namespace.

Example:
```蟒蛇
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> api.list_inference_endpoints()
[InferenceEndpoint(name='my-endpoint', ...), ...]
```

#### list_inference_endpoints_hardware[[huggingface_hub.HfApi.list_inference_endpoints_hardware]]

```python
list_inference_endpoints_hardware（命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10347)

**Parameters:**

namespace (`str`, *optional*) : The namespace whose available hardware and accelerator quota to list. Defaults to the current user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication).

**Returns:** `list[InferenceEndpointHardware]`

The hardware available in any region, including the
hardware that is currently unavailable or deprecated.

List the hardware available to deploy an Inference Endpoint on.

Each entry is an instance type and size, with the exact `accelerator`, `instance_type` and `instance_size`
values expected by [create_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint), its availability in each region (`region`),
its price and the accelerator quota of the namespace.

Example:
```蟒蛇
>>> 从 Huggingface_hub 导入 HfApi>>> api = HfApi()
>>> 硬件 = api.list_inference_endpoints_hardware()
>>> [硬件中硬件的 hw.id，如果 hw.accelerator == "gpu" 且 hw.regions.get("eu") == "available"]
['nvidia-l4-x1', 'nvidia-l4-x4', ...]
```

#### list_jobs[[huggingface_hub.HfApi.list_jobs]]

```python
list_jobs(状态：list[JobStage | str] | JobStage | str | None = None，标签：dict[str, str] | None = None，超时：int | None = None，命名空间：str | None = None，令牌：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13114)

**Parameters:**

status (`JobStage`, `str` or `list`, *optional*) : Only return Jobs with the given status(es), e.g. `"RUNNING"` or `[JobStage.RUNNING, JobStage.SCHEDULING]`. See [JobStage](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobStage) for possible values. 

labels (`dict[str, str]`, *optional*) : Only return Jobs that have all the given `key=value` labels, e.g. `{"env": "prod", "team": "ml"}`. 

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub. 

namespace (`str`, *optional*) : The namespace from where it lists the jobs. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** `Iterable[JobInfo]`

an iterable of [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo) objects.

List compute Jobs on Hugging Face infrastructure.

#### list_jobs_hardware[[huggingface_hub.HfApi.list_jobs_hardware]]

```蟒蛇
list_jobs_hardware（标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13162)

**Returns:** `list[JobHardwareInfo]`

A list of available hardware configurations.

List available hardware options for Jobs on Hugging Face infrastructure.

Example:

```蟒蛇
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> hardware_list = api.list_jobs_hardware()
>>> 硬件列表[0]
JobHardwareInfo（name='cpu-basic'，pretty_name='CPU Basic'，cpu='2 vCPU'，ram='16 GB'，ephemeral_storage='20 GB'，加速器=无，unit_cost_micro_usd=167，unit_cost_usd=0.000167，unit_label='分钟'，可用性='可用'）
>>> hardware_list[0].name
'cpu-基本'# 过滤GPU选项
>>> gpu_hardware = [hw for hardware_list 中的硬件，如果 hw.accelerator 不是 None]
>>> gpu_hardware[0].accelerator.model
'T4'
```

#### list_lfs_files[[huggingface_hub.HfApi.list_lfs_files]]

```蟒蛇
list_lfs_files(repo_id: str, repo_type: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4607)

**Parameters:**

repo_id (`str`) : The repository for which you are listing LFS files.

repo_type (`str`, *optional*) : Type of repository. Set to `"dataset"` or `"space"` if listing from a dataset or space, `None` or `"model"` if listing from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[LFSFileInfo]`

An iterator of `LFSFileInfo` objects.

List all LFS files in a repo on the Hub.

This is primarily useful to count how much storage a repo is using and to eventually clean up large files
with [permanently_delete_lfs_files()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.permanently_delete_lfs_files). Note that this would be a permanent action that will affect all commits
referencing this deleted files and that cannot be undone.

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> lfs_files = api.list_lfs_files("用户名/my-cool-repo")

# 根据`filename`、`pushed_at`、`ref`或`size`的组合过滤要删除的文件。
# 例如仅选择“checkpoints”文件夹中的 LFS 文件
>>> lfs_files_to_delete = (lfs_file for lfs_files in lfs_files if lfs_file.filename.startswith("checkpoints/"))

# 永久删除LFS文件
>>> api.permanently_delete_lfs_files("用户名/my-cool-repo", lfs_files_to_delete)
```

#### list_liked_repos[[huggingface_hub.HfApi.list_liked_repos]]

```python
list_liked_repos（用户：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3154)

**Parameters:**

user (`str`, *optional*) : Name of the user for which you want to fetch the likes.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [UserLikes](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.UserLikes)

object containing the user name and 3 lists of repo ids (1 for
models, 1 for datasets and 1 for Spaces).

**Raises:** ``ValueError``

- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If `user` is not passed and no token found (either from argument or from machine).

List all public repos liked by a user on huggingface.co.

This list is public so token is optional. If `user` is not passed, it defaults to
the logged in user.

See also [unlike()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.unlike).

Example:
```python
>>> 从 Huggingface_hub 导入 list_liked_repos

>>> 喜欢 = list_liked_repos("julien-c")

>>> 喜欢.user
“朱利安-C”>>> 喜欢.models
[“osanseviero/streamlit_1.15”，“Xhaheen/ChatGPT_HF”，...]
```

#### list_models[[huggingface_hub.HfApi.list_models]]

```蟒蛇
list_models（过滤器：str | Iterable [str] | None = None，作者：str | None = None，apps：str | list [str] | None = None，门控：bool | None = None，推理：Literal ['warm'] | None = None，inference_provider：Literal ['all'] | PROVIDER_T | list [PROVIDER_T] | None = None，trained_dataset：str | list [str] | None = None，搜索：str | None = None，pipeline_tag：str | None = None，emissions_thresholds：tuple [float，float] | None = None，排序：ModelSort_T | None = None，expand：list [ExpandModelProperty_T] | None = None，full：bool | None = None假，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2476)

**Parameters:**

filter (`str` or `Iterable[str]`, *optional*) : A string or list of string to filter models on the Hub. Models can be filtered by library, language, task, tags, and more.

author (`str`, *optional*) : A string which identify the author (user or organization) of the returned models.

apps (`str` or `List`, *optional*) : A string or list of strings to filter models on the Hub that support the specified apps. Example values include `"ollama"` or `["ollama", "vllm"]`.

gated (`bool`, *optional*) : A boolean to filter models on the Hub that are gated or not. By default, all models are returned. If `gated=True` is passed, only gated models are returned. If `gated=False` is passed, only non-gated models are returned.

inference (`Literal["warm"]`, *optional*) : If "warm", filter models on the Hub currently served by at least one provider.

inference_provider (`Literal["all"]` or `str`, *optional*) : A string to filter models on the Hub that are served by a specific provider. Pass `"all"` to get all models served by at least one provider.

trained_dataset (`str` or `List`, *optional*) : A string tag or a list of string tags of the trained dataset for a model on the Hub.

search (`str`, *optional*) : A string that will be contained in the returned model ids.

pipeline_tag (`str`, *optional*) : A string pipeline tag to filter models on the Hub by, such as `summarization`.

num_parameters (`str`, *optional*) : Filter models by parameter count. Accepts the same range syntax as the Hub UI and API, for example `"min:6B,max:128B"`, `"min:6B"` or `"max:128B"`.

emissions_thresholds (`Tuple`, *optional*) : A tuple of two ints or floats representing a minimum and maximum carbon footprint to filter the resulting models with in grams.

sort (`ModelSort_T`, *optional*) : The key with which to sort the resulting models. Possible values are "created_at", "downloads", "last_modified", "likes" and "trending_score".

limit (`int`, *optional*) : The limit on the number of models fetched. Leaving this option to `None` fetches all models.

expand (`list[ExpandModelProperty_T]`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `full`, `cardData` or `fetch_config` are passed. Possible values are `"author"`, `"cardData"`, `"config"`, `"createdAt"`, `"disabled"`, `"downloads"`, `"downloadsAllTime"`, `"evalResults"`, `"gated"`, `"gguf"`, `"inference"`, `"inferenceProviderMapping"`, `"lastModified"`, `"library_name"`, `"likes"`, `"mask_token"`, `"model-index"`, `"pipeline_tag"`, `"private"`, `"safetensors"`, `"sha"`, `"siblings"`, `"spaces"`, `"tags"`, `"transformersInfo"`, `"trendingScore"`, `"widgetData"`, and `"resourceGroup"`.

full (`bool`, *optional*) : Whether to fetch all model data, including the `last_modified`, the `sha`, the files and the `tags`. This is set to `True` by default when using a filter.

cardData (`bool`, *optional*) : Whether to grab the metadata for the model as well. Can contain useful information such as carbon emissions, metrics, and datasets trained on.

fetch_config (`bool`, *optional*) : Whether to fetch the model configs as well. This is not included in `full` due to its size.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[ModelInfo]`

an iterable of [huggingface_hub.hf_api.ModelInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ModelInfo) objects.

List models hosted on the Huggingface Hub, given some filters.

Example:

```python
>>> 从 Huggingface_hub 导入 HfApi

>>> api = HfApi()

# 列出所有模型
>>> api.list_models()

# 列出文本分类模型
>>> api.list_models(filter="文本分类")

# 列出 KerasHub 库中的模型
>>> api.list_models(filter="keras-hub")

# 列出 fal 服务的模型
>>> api.list_models(inference_provider="fal-ai")# 列出名称中带有“bert”的模型
>>> api.list_models(搜索=“bert”)

# 列出名称中带有“bert”并由 google 推送的模型
>>> api.list_models(搜索=“bert”，作者=“google”)

# 列出参数为6B到128B的模型
>>> api.list_models(num_parameters="min:6B,max:128B", sort="likes")
```

#### list_organization_followers[[huggingface_hub.HfApi.list_organization_followers]]

```蟒蛇
list_organization_followers（组织：str，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12396)

**Parameters:**

organization (`str`) : Name of the organization to get the followers of.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[User]`

A list of [User](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.User) objects with the followers of the organization.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the organization does not exist on the Hub.

List followers of an organization on the Hub.

#### list_organization_members[[huggingface_hub.HfApi.list_organization_members]]

```python
list_organization_members（组织：str，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12424)

**Parameters:**

organization (`str`) : Name of the organization to get the members of.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[User]`

A list of [User](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.User) objects with the members of the organization.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the organization does not exist on the Hub.

List of members of an organization on the Hub.

#### list_papers[[huggingface_hub.HfApi.list_papers]]

```蟒蛇
list_papers（查询：str | None = None，限制：int | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12508)

**Parameters:**

query (`str`, *optional*) : A search query string to find papers. If provided, returns papers that match the query.

limit (`int`, *optional*) : The maximum number of papers to return.

token (Union[bool, str, None], *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[PaperInfo]`

an iterable of `huggingface_hub.hf_api.PaperInfo` objects.

List daily papers on the Hugging Face Hub given a search query.

Example:

```蟒蛇
>>> 从 Huggingface_hub 导入 HfApi

>>> api = HfApi()

# 列出标题中带有“attention”的所有论文
>>> api.list_papers(query="attention")
```

#### list_pending_access_requests[[huggingface_hub.HfApi.list_pending_access_requests]]

```python
list_pending_access_requests（repo_id：str，repo_type：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11015)

**Parameters:**

repo_id (`str`) : The id of the repo to get access requests for.

repo_type (`str`, *optional*) : The type of the repo to get access requests for. Must be one of `model`, `dataset` or `space`. Defaults to `model`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[AccessRequest]`

An iterable of `AccessRequest` objects. Each item contains a `username`,
`request_id`, `email`, `status` and `timestamp` attribute. If the gated repo has a custom form, the `fields`
attribute will be populated with user's answers.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 400 if the repo is not gated.
- `HfHubHTTPError` -- 
  HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
  or `admin` role in the organization the repo belongs to or if you passed a `read` token.

Get pending access requests for a given gated repo.

A pending request means the user has requested access to the repo but the request has not been processed yet.
If the approval mode is automatic, this list should be empty. Pending requests can be accepted or rejected
using [accept_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.accept_access_request) and [reject_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.reject_access_request).

For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

Example:
```py
>>> 从 Huggingface_hub 导入 list_pending_access_requests、accept_access_request# 列出待处理的请求
>>> requests = list(list_pending_access_requests("meta-llama/Llama-2-7b"))
>>> 长度（请求）
第411章
>>> 请求[0]
访问请求(
    用户名='clem',
    request_id='655f3a1c9e6b2d4f8a7c1e05',
    fullname='克莱姆🤗',
    电子邮件='***',
    时间戳=日期时间.日期时间(2023,11,23,18,4,53,828000,tzinfo=日期时间.时区.utc),
    状态='待处理',
    字段=无，
）

# 接受克莱姆的请求
>>> Accept_access_request("meta-llama/Llama-2-7b", "clem")
```

#### list_rejected_access_requests[[huggingface_hub.HfApi.list_rejected_access_requests]]

```python
list_rejected_access_requests(repo_id: str, repo_type: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11137)

**Parameters:**

repo_id (`str`) : The id of the repo to get access requests for.

repo_type (`str`, *optional*) : The type of the repo to get access requests for. Must be one of `model`, `dataset` or `space`. Defaults to `model`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[AccessRequest]`

An iterable of `AccessRequest` objects. Each item contains a `username`,
`request_id`, `email`, `status` and `timestamp` attribute. If the gated repo has a custom form, the `fields`
attribute will be populated with user's answers.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 400 if the repo is not gated.
- `HfHubHTTPError` -- 
  HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
  or `admin` role in the organization the repo belongs to or if you passed a `read` token.

Get rejected access requests for a given gated repo.

A rejected request means the user has requested access to the repo and the request has been explicitly rejected
by a repo owner (either you or another user from your organization). The user cannot download any file of the
repo. Rejected requests can be accepted or cancelled at any time using [accept_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.accept_access_request) and
[cancel_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request). A cancelled request will go back to the pending list while an accepted request will
go to the accepted list.

For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

Example:
```py
>>> 从 Huggingface_hub 导入 list_rejected_access_requests>>> requests = list(list_rejected_access_requests("meta-llama/Llama-2-7b"))
>>> 长度（请求）
第411章
>>> 请求[0]
访问请求(
    用户名='clem',
    request_id='655f3a1c9e6b2d4f8a7c1e05',
    fullname='克莱姆🤗',
    电子邮件='***',
    时间戳=日期时间.日期时间(2023,11,23,18,4,53,828000,tzinfo=日期时间.时区.utc),
    状态='拒绝',
    字段=无，
）
```

#### list_repo_commits[[huggingface_hub.HfApi.list_repo_commits]]

```python
list_repo_commits（repo_id：str，repo_type：str | None = None，令牌：bool | str | None = None，修订版：str | None = None，格式：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4364)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if listing commits from a dataset or a Space, `None` or `"model"` if listing from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch.

formatted (`bool`) : Whether to return the HTML-formatted title and description of the commits. Defaults to False.

**Returns:** list[[GitCommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.GitCommitInfo)]

list of objects containing information about the commits for a repo on the Hub.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
  does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If revision is not found (error 404) on the repo.

Get the list of commits of a given revision for a repo on the Hub.

Commits are sorted by date (last commit first).

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()

# 提交按日期排序（最后一次提交在前）
>>> initial_commit = api.list_repo_commits("gpt2")[-1]

# 初始提交始终是包含 `.gitattributes` 文件的系统提交。
>>> 初始提交
Git 提交信息(
    commit_id='9b865efde13a30c13e0a33e536cf3e4a5a9d71d8',
    作者=['系统'],
    create_at=datetime.datetime(2019, 2, 18, 10, 36, 15, tzinfo=datetime.timezone.utc),
    title='初始提交',
    消息='',
    formatted_title=无，
    formatted_message=无
）# 通过从初始提交派生创建一个空分支
>>> api.create_branch("gpt2",branch="new_empty_branch",revision=initial_commit.commit_id)
```

#### list_repo_files[[huggingface_hub.HfApi.list_repo_files]]

```python
list_repo_files（repo_id：str，修订版：str | None = None，repo_type：str | None = None，令牌：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4010)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`, *optional*) : The revision of the repository from which to get the information.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `list[str]`

the list of files in a given repository.

Get the list of files in a given repo.

#### list_repo_likers[[huggingface_hub.HfApi.list_repo_likers]]

```python
list_repo_likers(repo_id: str, repo_type: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3271)

**Parameters:**

repo_id (`str`) : The repository to retrieve . Example: `"user/my-cool-model"`. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

**Returns:** `Iterable[User]`

an iterable of [huggingface_hub.hf_api.User](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.User) objects.

List all users who liked a given repo on the hugging Face Hub.

See also [list_liked_repos()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_liked_repos).

#### list_repo_refs[[huggingface_hub.HfApi.list_repo_refs]]

```python
list_repo_refs（repo_id：str，repo_type：str | None = None，include_pull_requests：bool = False，令牌：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4292)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

repo_type (`str`, *optional*) : Set to `"dataset"`, `"space"` or `"kernel"` if listing refs from a dataset, a Space or a Kernel, `None` or `"model"` if listing from a model. Default is `None`.

include_pull_requests (`bool`, *optional*) : Whether to include refs from pull requests in the list. Defaults to `False`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [GitRefs](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.GitRefs)

object containing all information about branches and tags for a
repo on the Hub.

Get the list of refs of a given repo (both tags and branches).

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> api.list_repo_refs("gpt2")
GitRefs(branches=[GitRefInfo(name='main', ref='refs/heads/main', target_commit='e7da7f221d5bf496a48136c0cd264e630fe9fcc8')], 转换=[], 标签=[])>>> api.list_repo_refs("bigcode/the-stack", repo_type='dataset')
GitRefs(
    分支=[
        GitRefInfo(name='main', ref='refs/heads/main', target_commit='18edc1591d9ce72aa82f56c4431b3c969b210ae3'),
        GitRefInfo(name='v1.1.a1', ref='refs/heads/v1.1.a1', target_commit='f9826b862d1567f3822d3d25649b0d6d22ace714')
    ],
    转换=[],
    标签=[
        GitRefInfo(name='v1.0', ref='refs/tags/v1.0', target_commit='c37a8cd1e382064d8aced5e05543c5f7753834da')
    ]
）
```

#### list_repo_tree[[huggingface_hub.HfApi.list_repo_tree]]

```蟒蛇
list_repo_tree（repo_id：str，path_in_repo：str | None = None，递归：bool = False，展开：bool = False，修订版：str | None = None，repo_type：str | None = None，令牌：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4047)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

path_in_repo (`str`, *optional*) : Relative path of the tree (folder) in the repo, for example: `"checkpoints/1fec34a/results"`. Will default to the root tree (folder) of the repository.

recursive (`bool`, *optional*, defaults to `False`) : Whether to list tree's files and folders recursively.

expand (`bool`, *optional*, defaults to `False`) : Whether to fetch more information about the tree's files and folders (e.g. last commit and files' security scan results). This operation is more expensive for the server so only 50 results are returned per page (instead of 1000). As pagination is implemented in `huggingface_hub`, this is transparent for you except for the time it takes to get the results.

revision (`str`, *optional*) : The revision of the repository from which to get the tree. Defaults to `"main"` branch.

repo_type (`str`, *optional*) : The type of the repository from which to get the tree (`"model"`, `"dataset"`, `"space"` or `"kernel"`). Defaults to `"model"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[Union[RepoFile, RepoFolder]]`

The information about the tree's files and folders, as an iterable of [RepoFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.RepoFile) and `RepoFolder` objects. The order of the files and folders is
not guaranteed.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) or `~utils.RemoteEntryNotFoundError`

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
  does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If revision is not found (error 404) on the repo.
- `~utils.RemoteEntryNotFoundError` -- 
  If the tree (folder) does not exist (error 404) on the repo.

List a repo tree's files and folders and get information about them.

Examples:

Get information about a repo's tree.

```py
>>> 从 Huggingface_hub 导入 list_repo_tree
>>> repo_tree = list_repo_tree("lysandre/arxiv-nlp")
>>> 仓库树
<generator object HfApi.list_repo_tree at 0x7fa4088e1ac0>
>>> 列表(repo_tree)
[
    RepoFile（路径='.gitattributes'，大小=391，blob_id='ae8c63daedbd4206d7d40126955d4e6ab1c80f8f'，lfs=无，last_commit=无，安全=无），
    RepoFile(路径='README.md'，大小=391，blob_id='43bd404b159de6fba7c2f4d3264347668d43af25'，lfs=无，last_commit=无，安全=无),RepoFile（路径='config.json'，大小=554，blob_id='2f9618c3a19b9a61add74f70bfb121335aeef666'，lfs=无，last_commit=无，安全=无），
    回购文件（
        路径='flax_model.msgpack'，大小=497764107，blob_id='8095a62ccb4d806da7666fcda07467e2d150218e'，
        lfs = {'大小'：497764107，'sha256'：'d88b0d6a6ff9c3f8151f9d3228f57092aaea997f09af009eefd7373a77b5abb9'，'pointer_size'：134}，last_commit =无，安全=无
    ),
    RepoFile（路径='merges.txt'，大小=456318，blob_id='226b0752cac7789c48f0cb3ec53eda48b7be36cc'，lfs=无，last_commit=无，安全=无），
    回购文件（
        路径='pytorch_model.bin'，大小=548123560，blob_id='64eaa9c526867e404b68f2c5d66fd78e27026523'，
        lfs = {'大小'：548123560，'sha256'：'9be78edb5b928eba33aa88f431551348f7466ba9f5ef3daf1d552398722a5436'，'pointer_size'：134}，last_commit =无，安全=无
    ),
    RepoFile(path='vocab.json'，大小=898669，blob_id='b00361fece0387ca34b4b8b8539ed830d644dbeb'，lfs=无，last_commit=无，安全=无)]
]
```

Get even more information about a repo's tree (last commit and files' security scan results)

```py
>>> 从 Huggingface_hub 导入 list_repo_tree
>>> repo_tree = list_repo_tree("prompthero/openjourney-v4", Expand=True)
>>> 列表(repo_tree)
[
    仓库文件夹(
        路径='feature_extractor',tree_id='aa536c4ea18073388b5b0bc791057a7296a00398',
        最后提交={
            'oid': '47b62b20b20e06b9de610e840282b7e6c3d51190',
            'title': '上传扩散器权重 (#48)',
            '日期': datetime.datetime(2023, 3, 21, 9, 5, 27, tzinfo=datetime.timezone.utc)
        }
    ),
    仓库文件夹(
        路径='安全检查器',
        tree_id='65aef9d787e5557373fdf714d6c34d4fcdd70440',
        最后提交={
            'oid': '47b62b20b20e06b9de610e840282b7e6c3d51190',
            'title': '上传扩散器权重 (#48)',
            '日期': datetime.datetime(2023, 3, 21, 9, 5, 27, tzinfo=datetime.timezone.utc)
        }
    ),
    回购文件（
        路径='model_index.json',
        大小=582，
        blob_id='d3d7c1e8c3e78eeb1640b8e2041ee256e24c9ee1',
        lfs=无，
        最后提交={
            'oid': 'b195ed2d503f3eb29637050a886d77bd81d35f0e',
            'title': '通过将 `CLIPFeatureExtractor` 更改为 `CLIPImageProcessor` 来修复弃用警告。 (#54)',
            '日期': datetime.datetime(2023, 5, 15, 21, 41, 59, tzinfo=datetime.timezone.utc)
        },
        安全={
            “安全”：确实，
            'av_scan': {'virusFound': False, 'virusNames': None},'pickle_import_scan'：无
        }
    ）
    ...
]
```

#### list_resource_groups[[huggingface_hub.HfApi.list_resource_groups]]

```python
list_resource_groups（组织：str，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12177)

**Parameters:**

organization (`str`) : Name of the organization.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `list[ResourceGroup]`

the resource groups of the organization.

List the resource groups of an organization.

Only the groups you administer are returned, or all groups if you are an admin of the organization.
Fine-grained tokens need the "Write to resource groups" permission on the organization (without it, the list
is empty).

Example:

```py
>>> 从 Huggingface_hub 导入 list_resource_groups
>>> [list_resource_groups("my-org") 中组的组名]
[‘研究’、‘生产’]
```

#### list_scheduled_jobs[[huggingface_hub.HfApi.list_scheduled_jobs]]

```python
list_scheduled_jobs（标签：dict[str，str] | None = None，超时：int | None = None，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13878)

**Parameters:**

labels (`dict[str, str]`, *optional*) : Only return scheduled Jobs that have all the given `key=value` labels, e.g. `{"env": "prod", "team": "ml"}`. 

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub. 

namespace (`str`, *optional*) : The namespace from where it lists the jobs. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** `list[ScheduledJobInfo]`

a list of `ScheduledJobInfo` objects.

List scheduled compute Jobs on Hugging Face infrastructure.

#### list_space_templates[[huggingface_hub.HfApi.list_space_templates]]

```蟒蛇
list_space_templates（标记：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4729)

**Parameters:**

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `list[SpaceTemplate]`

The list of available Space templates.

List the official Space templates available on the Hub.

The `repo_id` of a returned template (or its short `name`) can be passed as `space_template`
to [HfApi.create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) to seed a new Space from that template.

Example:
```py
>>> 从 Huggingface_hub 导入 list_space_templates
>>> 模板 = list_space_templates()
>>> 模板[0]
SpaceTemplate(name='Streamlit', repo_id='streamlit/streamlit-template-space', sdk='docker', Preferred_private=False)
```

#### list_spaces[[huggingface_hub.HfApi.list_spaces]]

```蟒蛇
list_spaces（过滤器：str | Iterable [str] | None = None，作者：str | None = None，搜索：str | None = None，数据集：str | Iterable [str] | None = None，模型：str | Iterable [str] | None = None，链接：bool = False，排序：SpaceSort_T | None = None，限制：int | None = None，展开：list [ExpandSpaceProperty_T] | None = None，完整：布尔 | 无 = 无，标记：布尔 | str | 无 = 无）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2940)

**Parameters:**

filter (`str` or `Iterable`, *optional*) : A string tag or list of tags that can be used to identify Spaces on the Hub.

author (`str`, *optional*) : A string which identify the author of the returned Spaces.

search (`str`, *optional*) : A string that will be contained in the returned Spaces.

datasets (`str` or `Iterable`, *optional*) : Whether to return Spaces that make use of a dataset. The name of a specific dataset can be passed as a string.

models (`str` or `Iterable`, *optional*) : Whether to return Spaces that make use of a model. The name of a specific model can be passed as a string.

linked (`bool`, *optional*) : Whether to return Spaces that make use of either a model or a dataset.

sort (`SpaceSort_T`, *optional*) : The key with which to sort the resulting spaces. Possible values are "created_at", "last_modified", "likes" and "trending_score".

limit (`int`, *optional*) : The limit on the number of Spaces fetched. Leaving this option to `None` fetches all Spaces.

expand (`list[ExpandSpaceProperty_T]`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `full` is passed. Possible values are `"author"`, `"cardData"`, `"datasets"`, `"disabled"`, `"lastModified"`, `"createdAt"`, `"likes"`, `"models"`, `"private"`, `"region"`, `"runtime"`, `"sdk"`, `"siblings"`, `"sha"`, `"subdomain"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, `"visibility"`, and `"resourceGroup"`.

full (`bool`, *optional*) : Whether to fetch all Spaces data, including the `last_modified`, `siblings` and `card_data` fields.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[SpaceInfo]`

an iterable of [huggingface_hub.hf_api.SpaceInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.SpaceInfo) objects.

List spaces hosted on the Huggingface Hub, given some filters.

#### list_spaces_hardware[[huggingface_hub.HfApi.list_spaces_hardware]]

```蟒蛇list_spaces_hardware（标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8541)

**Returns:** `list[JobHardwareInfo]`

A list of available hardware configurations.

List available hardware options for Spaces.

Example:

```python
>>> 从 Huggingface_hub 导入 list_spaces_hardware
>>> hardware_list = list_spaces_hardware()
>>> 硬件列表[0]
JobHardwareInfo(name='cpu-basic', Pretty_name='CPU Basic', cpu='2 vCPU', ram='16 GB', ...)
>>> hardware_list[0].name
'cpu-基本'
```

#### list_user_followers[[huggingface_hub.HfApi.list_user_followers]]

```python
list_user_followers（用户名：str，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12452)

**Parameters:**

username (`str`) : Username of the user to get the followers of.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[User]`

A list of [User](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.User) objects with the followers of the user.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the user does not exist on the Hub.

Get the list of followers of a user on the Hub.

#### list_user_following[[huggingface_hub.HfApi.list_user_following]]

```python
list_user_following（用户名：str，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12480)

**Parameters:**

username (`str`) : Username of the user to get the users followed by.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[User]`

A list of [User](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.User) objects with the users followed by the user.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the user does not exist on the Hub.

Get the list of users followed by a user on the Hub.

#### list_user_repos[[huggingface_hub.HfApi.list_user_repos]]

```python
list_user_repos（命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3231)

**Parameters:**

namespace (`str`, *optional*) : Organization name. If not provided, lists repos for the authenticated user.

token (`bool` or `str`, *optional*) : A valid user access token. Defaults to the locally saved token.

**Returns:** `Iterable[RepoStorageInfo]`

An iterable of `RepoStorageInfo` objects.

List all repositories (models, datasets, spaces, buckets) for a user or organization with storage info.

Uses the `/api/settings/repositories` endpoint for the authenticated user or
`/api/organizations/{namespace}/settings/repositories` for an organization.

Example:
```python
>>> 从 Huggingface_hub 导入 list_user_repos

>>> 存储库 = 列表(list_user_repos())
>>> 仓库[0]
RepoStorageInfo(id='用户名/我的模型', type='模型', ...)>>> # 列出来自组织的存储库
>>> repos = list(list_user_repos(namespace="my-org"))
```

#### list_webhooks[[huggingface_hub.HfApi.list_webhooks]]

```python
list_webhooks（令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11527)

**Parameters:**

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `list[WebhookInfo]`

List of webhook info objects.

List all configured webhooks.

Example:
```python
>>> 从 Huggingface_hub 导入 list_webhooks
>>> webhooks = list_webhooks()
>>> len（网络钩子）
2
>>> 网络钩子[0]
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    url =“https://webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
    秘密=“我的秘密”，
    域=[“回购”，“讨论”]，
    禁用=假，
）
```

#### merge_pull_request[[huggingface_hub.HfApi.merge_pull_request]]

```python
merge_pull_request（repo_id：str，discussion_num：int，token：bool | str | None = None，注释：str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8111)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

comment (`str`, *optional*) : An optional comment to post with the status change.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [DiscussionStatusChange](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionStatusChange)

the status change event

Merges a Pull Request.

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### model_info[[huggingface_hub.HfApi.model_info]]

```python
model_info(repo_id: str，修订版：str | None = None，超时：float | None = None，securityStatus：bool | None = None，files_metadata：bool = False，展开：list[ExpandModelProperty_T] | None = None，令牌：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3315)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`, *optional*) : The revision of the model repository from which to get the information.

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub.

securityStatus (`bool`, *optional*) : Whether to retrieve the security status from the model repository as well. The security status will be returned in the `security_repo_status` field.

files_metadata (`bool`, *optional*) : Whether or not to retrieve metadata for files in the repository (size, LFS metadata, etc). Defaults to `False`.

expand (`list[ExpandModelProperty_T]`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `securityStatus` or `files_metadata` are passed. Possible values are `"author"`, `"baseModels"`, `"cardData"`, `"childrenModelCount"`, `"config"`, `"createdAt"`, `"disabled"`, `"downloads"`, `"downloadsAllTime"`, `"evalResults"`, `"gated"`, `"gguf"`, `"inference"`, `"inferenceProviderMapping"`, `"lastModified"`, `"library_name"`, `"likes"`, `"mask_token"`, `"model-index"`, `"pipeline_tag"`, `"private"`, `"safetensors"`, `"sha"`, `"siblings"`, `"spaces"`, `"tags"`, `"transformersInfo"`, `"trendingScore"`, `"widgetData"`, `"usedStorage"`, and `"resourceGroup"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [huggingface_hub.hf_api.ModelInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ModelInfo)

The model repository information.

Get info on one specific model on huggingface.co

Model can be private if you pass an acceptable token or are logged in.

> [!TIP]
> Raises the following errors:
>
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)
>       If the revision to download from cannot be found.

#### move_bucket[[huggingface_hub.HfApi.move_bucket]]

```蟒蛇
move_bucket(from_id: str, to_id: str, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14854)

**Parameters:**

from_id (`str`) : A namespace (user or an organization) and a bucket name separated by a `/`. Original bucket identifier (e.g. `"username/my-bucket"`).

to_id (`str`) : A namespace (user or an organization) and a bucket name separated by a `/`. Final bucket identifier (e.g. `"username/new-bucket-name"` or `"organization/my-bucket"`).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `BucketNotFoundError`

- `BucketNotFoundError` -- 
  If the source bucket cannot be found. This may be because it doesn't exist,
  or because it is set to `private` and you do not have access.

Move a bucket from "namespace1/repo_name1" to "namespace2/repo_name2"

Note there are certain limitations. For more information about moving
repositories, please see
https://hf.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo.

Example:
```蟒蛇
>>> 从 Huggingface_hub 导入 move_bucket>>> # 重命名同一命名空间内的存储桶
>>> move_bucket(from_id="用户名/旧名", to_id="用户名/新名")

>>> # 将存储桶转移到组织
>>> move_bucket(from_id="用户名/my-bucket", to_id="my-org/my-bucket")
```

#### move_repo[[huggingface_hub.HfApi.move_repo]]

```python
move_repo(from_id: str, to_id: str, repo_type: str | None = None, token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5193)

**Parameters:**

from_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`. Original repository identifier.

to_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`. Final repository identifier.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Moving a repository from namespace1/repo_name1 to namespace2/repo_name2

Note there are certain limitations. For more information about moving
repositories, please see
https://hf.co/docs/hub/repositories-settings#renaming-or-transferring-a-repo.

> [!TIP]
> Raises the following errors:
>
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### paper_info[[huggingface_hub.HfApi.paper_info]]

```python
paper_info(id: str)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12559)

**Parameters:**

id (`str`, **optional**) : ArXiv id of the paper.

**Returns:** `PaperInfo`

A `PaperInfo` object.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the paper does not exist on the Hub.

Get information for a paper on the Hub.

#### parse_safetensors_file_metadata[[huggingface_hub.HfApi.parse_safetensors_file_metadata]]

```python
parse_safetensors_file_metadata（repo_id：str，文件名：str，repo_type：str | None = None，修订版：str | None = None，标记：bool | str | None = None，超时：float | None = 10）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7157)

**Parameters:**

repo_id (`str`) : A user or an organization name and a repo name separated by a `/`.

filename (`str`) : The name of the file in the repo.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if the file is in a dataset or space, `None` or `"model"` if in a model. Default is `None`.

revision (`str`, *optional*) : The git revision to fetch the file from. Can be a branch name, a tag, or a commit hash. Defaults to the head of the `"main"` branch.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

timeout (`float`, *optional*, defaults to 10) : How many seconds to wait for the server to send data before giving up. Set to `None` to disable the timeout (not recommended, as a stalled connection can hang the call indefinitely).

**Returns:** `SafetensorsFileMetadata`

information related to a safetensors file.

**Raises:** `NotASafetensorsRepoError` or `SafetensorsParsingError`

- `NotASafetensorsRepoError` -- 
  If the repo is not a safetensors repo i.e. doesn't have either a
  `model.safetensors` or a `model.safetensors.index.json` file.
- `SafetensorsParsingError` -- 
  If a safetensors file header couldn't be parsed correctly.

Parse metadata from a safetensors file on the Hub.

To parse metadata from all safetensors files in a repo at once, use [get_safetensors_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_safetensors_metadata).

For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

#### pause_inference_endpoint[[huggingface_hub.HfApi.pause_inference_endpoint]]

```蟒蛇
暂停_inference_endpoint（名称：str，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10231)

**Parameters:**

name (`str`) : The name of the Inference Endpoint to pause.

namespace (`str`, *optional*) : The namespace in which the Inference Endpoint is located. Defaults to the current user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the paused Inference Endpoint.

Pause an Inference Endpoint.

A paused Inference Endpoint will not be charged. It can be resumed at any time using [resume_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.resume_inference_endpoint).
This is different than scaling the Inference Endpoint to zero with [scale_to_zero_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.scale_to_zero_inference_endpoint), which
would be automatically restarted when a request is made to it.

For convenience, you can also pause an Inference Endpoint using [pause_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_inference_endpoint).

#### pause_space[[huggingface_hub.HfApi.pause_space]]

```python
暂停空间（repo_id：str，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8700)

**Parameters:**

repo_id (`str`) : ID of the Space to pause. Example: `"Salesforce/BLIP2"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about your Space including `stage=PAUSED` and requested hardware.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) or [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
  are not authenticated.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  403 Forbidden: only the owner of a Space can pause it. If you want to manage a Space that you don't
  own, either ask the owner by opening a Discussion or duplicate the Space.
- [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) -- 
  If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
  a static Space, you can set it to private.

Pause your Space.

A paused Space stops executing until manually restarted by its owner. This is different from the sleeping
state in which free Spaces go after 48h of inactivity. Paused time is not billed to your account, no matter the
hardware you've selected. To restart your Space, use [restart_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.restart_space) and go to your Space settings page.

For more details, please visit [the docs](https://huggingface.co/docs/hub/spaces-gpus#pause).

#### permanently_delete_lfs_files[[huggingface_hub.HfApi.permanently_delete_lfs_files]]

```蟒蛇
permanent_delete_lfs_files(repo_id: str, lfs_files: Iterable[LFSFileInfo], rewrite_history: bool = True, repo_type: str | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4661)

**Parameters:**

repo_id (`str`) : The repository for which you are listing LFS files.

lfs_files (`Iterable[LFSFileInfo]`) : An iterable of `LFSFileInfo` items to permanently delete from the repo. Use [list_lfs_files()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_lfs_files) to list all LFS files from a repo.

rewrite_history (`bool`, *optional*, default to `True`) : Whether to rewrite repository history to remove file pointers referencing the deleted LFS files (recommended).

repo_type (`str`, *optional*) : Type of repository. Set to `"dataset"` or `"space"` if listing from a dataset or space, `None` or `"model"` if listing from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Permanently delete LFS files from a repo on the Hub.

> [!WARNING]
> This is a permanent action that will affect all commits referencing the deleted files and might corrupt your
> repository. This is a non-revertible operation. Use it only if you know what you are doing.

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> lfs_files = api.list_lfs_files("用户名/my-cool-repo")# 根据`filename`、`pushed_at`、`ref`或`size`的组合过滤要删除的文件。
# 例如仅选择“checkpoints”文件夹中的 LFS 文件
>>> lfs_files_to_delete = (lfs_file for lfs_files in lfs_files if lfs_file.filename.startswith("checkpoints/"))

# 永久删除LFS文件
>>> api.permanently_delete_lfs_files("用户名/my-cool-repo", lfs_files_to_delete)
```

#### preupload_lfs_files[[huggingface_hub.HfApi.preupload_lfs_files]]

```python
preupload_lfs_files（repo_id：str，添加：Iterable [CommitOperationAdd]，令牌：str | bool | None = None，repo_type：str | None = None，修订版：str | None = None，create_pr：bool | None = None，num_threads：int = 5，free_memory：bool = True，gitignore_content：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5586)

**Parameters:**

repo_id (`str`) : The repository in which you will commit the files, for example: `"username/custom_transformers"`. 

additions (`Iterable` of [CommitOperationAdd](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitOperationAdd)) : The list of files to upload. Warning: the objects in this list will be mutated to include information relative to the upload. Do not reuse the same objects for multiple commits. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : The type of repository to upload to (e.g. `"model"` -default-, `"dataset"`, `"space"` or `"kernel"`). 

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch. 

create_pr (`boolean`, *optional*) : Whether or not you plan to create a Pull Request with that commit. Defaults to `False`. 

num_threads (`int`, *optional*) : Number of concurrent threads for uploading files. Defaults to 5. Setting it to 2 means at most 2 files will be uploaded concurrently. 

free_memory (`bool`, *optional*, defaults to `True`) : If `True`, the `path_or_fileobj` attribute of each `CommitOperationAdd` is replaced by an empty `bytes` object after upload to save memory. Set to `False` if you need to reuse the operation objects outside of a subsequent [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit) call. 

gitignore_content (`str`, *optional*) : The content of the `.gitignore` file to know which files should be ignored. The order of priority is to first check if `gitignore_content` is passed, then check if the `.gitignore` file is present in the list of files to commit and finally default to the `.gitignore` file already hosted on the Hub (if any).

Pre-upload LFS files to S3 in preparation on a future commit.

This method is useful if you are generating the files to upload on-the-fly and you don't want to store them
in memory before uploading them all at once.

> [!WARNING]
> This is a power-user method. You shouldn't need to call it directly to make a normal commit.
> Use [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit) directly instead.

> [!WARNING]
> Commit operations will be mutated during the process. In particular, the attached `path_or_fileobj` will be
> removed after the upload to save memory (and replaced by an empty `bytes` object). Do not reuse the same
> objects except to pass them to [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit). If you don't want to remove the attached content from the
> commit operation object, pass `free_memory=False`.

Example:
```py
>>> 从 Huggingface_hub 导入 CommitOperationAdd、preupload_lfs_files、create_commit、create_repo

>>> repo_id = create_repo("test_preupload").repo_id# 生成并一一预上传LFS文件
>>> Operations = [] # 将生成的所有`CommitOperationAdd`对象的列表
>>> 对于范围（5）内的 i：
... content = ... # 生成二进制内容
...添加 = CommitOperationAdd(path_in_repo=f"shard_{i}_of_5.bin", path_or_fileobj=content)
... preupload_lfs_files(repo_id,additions=[addition]) # 上传+释放内存
... 操作.append(添加)

# 创建提交
>>> create_commit(repo_id, Operations=operations, commit_message="提交所有分片")
```

#### read_paper[[huggingface_hub.HfApi.read_paper]]

```python
read_paper（id：str）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12579)

**Parameters:**

id (`str`) : ArXiv id of the paper.

**Returns:** `str`

The paper page content as markdown.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 404 If the paper does not exist on the Hub.

Get the markdown content of a paper page on the Hub.

#### reject_access_request[[huggingface_hub.HfApi.reject_access_request]]

```python
拒绝_access_request（repo_id：str，用户：str | None = None，request_id：str | None = None，repo_type：str | None = None，rejection_reason：str | None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11327)

**Parameters:**

repo_id (`str`) : The id of the repo to reject access request for.

user (`str`, *optional*) : The username of the user which access request should be rejected. Exactly one of `user` or `request_id` must be provided.

request_id (`str`, *optional*) : The id of the access request to reject (see `AccessRequest`). Required when the repo is configured to not share usernames of requesters. Exactly one of `user` or `request_id` must be provided.

repo_type (`str`, *optional*) : The type of the repo to reject access request for. Must be one of `model`, `dataset` or `space`. Defaults to `model`.

rejection_reason (`str`, *optional*) : Optional rejection reason that will be visible to the user (max 200 characters).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `HfHubHTTPError`

- `HfHubHTTPError` -- 
  HTTP 400 if the repo is not gated.
- `HfHubHTTPError` -- 
  HTTP 403 if you only have read-only access to the repo. This can be the case if you don't have `write`
  or `admin` role in the organization the repo belongs to or if you passed a `read` token.
- `HfHubHTTPError` -- 
  HTTP 404 if the user does not exist on the Hub.
- `HfHubHTTPError` -- 
  HTTP 404 if the user access request cannot be found.
- `HfHubHTTPError` -- 
  HTTP 404 if the user access request is already in the rejected list.

Reject an access request from a user for a given gated repo.

A rejected request will go to the rejected list. The user cannot download any file of the repo. Rejected
requests can be accepted or cancelled at any time using [accept_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.accept_access_request) and [cancel_access_request()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.cancel_access_request).
A cancelled request will go back to the pending list while an accepted request will go to the accepted list.

For more info about gated repos, see https://huggingface.co/docs/hub/models-gated.

#### rename_discussion[[huggingface_hub.HfApi.rename_discussion]]

```python
rename_discussion（repo_id：str，discussion_num：int，new_title：str，标记：bool | str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L7970)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

discussion_num (`int`) : The number of the Discussion or Pull Request . Must be a strictly positive integer.

new_title (`str`) : The new title for the discussion

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if uploading to a dataset or space, `None` or `"model"` if uploading to a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [DiscussionTitleChange](/docs/huggingface_hub/v2.6.0/en/package_reference/community#huggingface_hub.DiscussionTitleChange)

the title change event

Renames a Discussion.

Examples:
```python
>>> new_title = "新标题，修正拼写错误"
>>> HfApi().rename_discussion(
... repo_id="用户名/repo_name",
...discussion_num=34,
... 新标题=新标题
...）
# DiscussionTitleChange(id='deadbeef0000000', type='标题更改', ...)```

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.

#### repo_exists[[huggingface_hub.HfApi.repo_exists]]

```python
repo_exists(repo_id: str, repo_type: str | None = None, token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3858)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space, `None` or `"model"` if getting repository info from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:**

True if the repository exists, False otherwise.

Checks if a repository exists on the Hugging Face Hub.

Examples:
```py
>>> 从 Huggingface_hub 导入 repo_exists
>>> repo_exists("google/gemma-7b")
真实
>>> repo_exists("google/not-a-repo")
错误
```

#### repo_info[[huggingface_hub.HfApi.repo_info]]

```python
repo_info（repo_id：str，修订版：str | None = None，repo_type：str | None = None，超时：float | None = None，files_metadata：bool = False，展开：ExpandModelProperty_T | ExpandDatasetProperty_T | ExpandSpaceProperty_T | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3640)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`, *optional*) : The revision of the repository from which to get the information.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space, `None` or `"model"` if getting repository info from a model. Default is `None`.

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub.

expand (`ExpandModelProperty_T` or `ExpandDatasetProperty_T` or `ExpandSpaceProperty_T`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `files_metadata` is passed. For an exhaustive list of available properties, check out [model_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.model_info), [dataset_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.dataset_info) or [space_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.space_info).

files_metadata (`bool`, *optional*) : Whether or not to retrieve metadata for files in the repository (size, LFS metadata, etc). Defaults to `False`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Union[SpaceInfo, DatasetInfo, ModelInfo]`

The repository information, as a
[huggingface_hub.hf_api.DatasetInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DatasetInfo), [huggingface_hub.hf_api.ModelInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ModelInfo)
or [huggingface_hub.hf_api.SpaceInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.SpaceInfo) object.

Get the info object for a given repo of a given type.

> [!TIP]
> Raises the following errors:
>
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)
>       If the revision to download from cannot be found.

#### request_space_hardware[[huggingface_hub.HfApi.request_space_hardware]]

```python
request_space_hardware（repo_id：str，硬件：SpaceHardware，令牌：bool | str | None = None，sleep_time：int | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8604)

**Parameters:**

repo_id (`str`) : ID of the repo to update. Example: `"bigcode/in-the-stack"`.

hardware (`str` or [SpaceHardware](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceHardware)) : Hardware on which to run the Space. Example: `"t4-medium"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

sleep_time (`int`, *optional*) : Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want your Space to sleep (default behavior for upgraded hardware). For free hardware, you can't configure the sleep time (value is fixed to 48 hours of inactivity). See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about a Space including Space stage and hardware.

Request new hardware for a Space.

> [!TIP]
> It is also possible to request hardware directly when creating the Space repo! See [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo) for details.

#### rerun_job[[huggingface_hub.HfApi.rerun_job]]

```python
rerun_job(job_id: str, 命名空间: str | None = None, 标记: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13363)

**Parameters:**

job_id (`str`) : ID of the Job to rerun.

namespace (`str`, *optional*) : Namespace of the Job. Defaults to the current user's namespace.

token (`bool` or `str`, *optional*) : User access token. Defaults to the locally saved token.

**Returns:** [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)

The newly started Job.

Run a new Job using the existing Job's spec, including its retry and resource settings.

#### resolve_revision[[huggingface_hub.HfApi.resolve_revision]]

```python
solve_revision（repo_id：str，repo_type：str | None = None，修订版：str | None = None，cache_dir：str | Path | None = None，local_files_only：bool = False，token：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3715)

**Parameters:**

repo_id (`str`) : A user or an organization name and a repo name separated by a `/`.

repo_type (`str`, *optional*) : Set to `"dataset"`, `"space"` or `"kernel"` if the repo is a dataset, space or kernel repo, `None` or `"model"` if it is a model. Default is `None`.

revision (`str`, *optional*) : The revision to resolve. Can be a branch name, a tag, a PR ref or a commit hash. Defaults to the default branch. If a [ResolvedRevision](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.ResolvedRevision) is passed, it is returned as is - unless it was resolved against another repo, in which case the revision it initially requested is resolved again.

cache_dir (`str`, `Path`, *optional*) : Path to the folder where cached files are stored. Defaults to the value of `HF_HUB_CACHE`.

local_files_only (`bool`, *optional*, defaults to `False`) : If `True`, resolve the revision from the local cache only, without contacting the Hub.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [ResolvedRevision](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.ResolvedRevision)

A `str` subclass holding both the requested revision and the commit hash it resolves to.

**Raises:** [RevisionResolutionError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionResolutionError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) or [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)

- [RevisionResolutionError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionResolutionError) -- 
  If the revision cannot be resolved: the Hub could not be reached and nothing is cached locally.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If the revision does not exist on the Hub.
- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If the repository cannot be found. This may be because it doesn't exist, or because it is set to
  `private` and you do not have access.

Resolve a revision (branch, tag, PR ref) to a commit hash.

This is meant for libraries that download and load several components of a repo separately (config,
weights, tokenizer, ...). Resolving the revision once and passing the returned [ResolvedRevision](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.ResolvedRevision) around
guarantees that every subsequent call targets the exact same commit, even if the repo is updated in the
meantime. It also saves HTTP calls, as downloads made with a commit hash can be served from the local
cache without contacting the Hub.

The `revision` -> `commit hash` mapping is cached on disk (in the `refs/` folder of the cache), on a
best-effort basis. If the Hub cannot be reached later on (offline mode, connection error, timeout, Hub
downtime, ...), the cached value is used as a fallback.

> [!TIP]
> If you only need to download a full repo snapshot, a single [snapshot_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.snapshot_download) call is enough and
> already does the right thing. `resolve_revision` is only useful when downloading files separately.

Example:
```py
>>> 从 Huggingface_hub 导入 hf_hub_download、resolve_revision
>>> 修订版=resolve_revision("openai-community/gpt2")
>>> 修改
ResolvedRevision（初始=无，已解决='607a30d783dfa663caf39e06633721c8d4cfcd7e'）# 传递它：每次下载都固定到同一个提交
>>> config = hf_hub_download("openai-community/gpt2", "config.json", revision=revision)
>>> 权重 = hf_hub_download("openai-community/gpt2", "model.safetensors", revision=revision)
```

#### restart_space[[huggingface_hub.HfApi.restart_space]]

```python
restart_space（repo_id：str，令牌：bool | str | None = None，factory_reboot：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8823)

**Parameters:**

repo_id (`str`) : ID of the Space to restart. Example: `"Salesforce/BLIP2"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

factory_reboot (`bool`, *optional*) : If `True`, the Space will be rebuilt from scratch without caching any requirements.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about your Space.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) or [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If your Space is not found (error 404). Most probably wrong repo_id or your space is private but you
  are not authenticated.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  403 Forbidden: only the owner of a Space can restart it. If you want to restart a Space that you don't
  own, either ask the owner by opening a Discussion or duplicate the Space.
- [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) -- 
  If your Space is a static Space. Static Spaces are always running and never billed. If you want to hide
  a static Space, you can set it to private.

Restart your Space.

This is the only way to programmatically restart a Space if you've put it on Pause (see [pause_space()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_space)). You
must be the owner of the Space to restart it. If you are using an upgraded hardware, your account will be
billed as soon as the Space is restarted. You can trigger a restart no matter the current state of a Space.

For more details, please visit [the docs](https://huggingface.co/docs/hub/spaces-gpus#pause).

#### resume_inference_endpoint[[huggingface_hub.HfApi.resume_inference_endpoint]]

```python
resume_inference_endpoint（名称：str，命名空间：str | None = None，running_ok：bool = True，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10266)

**Parameters:**

name (`str`) : The name of the Inference Endpoint to resume.

namespace (`str`, *optional*) : The namespace in which the Inference Endpoint is located. Defaults to the current user.

running_ok (`bool`, *optional*) : If `True`, the method will not raise an error if the Inference Endpoint is already running. Defaults to `True`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the resumed Inference Endpoint.

Resume an Inference Endpoint.

For convenience, you can also resume an Inference Endpoint using [InferenceEndpoint.resume()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.resume).

#### resume_scheduled_job[[huggingface_hub.HfApi.resume_scheduled_job]]

```python
resume_scheduled_job（scheduled_job_id：str，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14031)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Resume (unpause) a scheduled compute Job on Hugging Face infrastructure.

#### revision_exists[[huggingface_hub.HfApi.revision_exists]]

```python
revision_exists(repo_id: str, revision: str, repo_type: str | None = None, token: str | bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3902)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`) : The revision of the repository to check.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if getting repository info from a dataset or a space, `None` or `"model"` if getting repository info from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:**

True if the repository and the revision exists, False otherwise.

Checks if a specific revision exists on a repo on the Hugging Face Hub.

Examples:
```py
>>> 从 Huggingface_hub 导入 revision_exists
>>> revision_exists("google/gemma-7b", "float16")
真实
>>> revision_exists("google/gemma-7b", "not-a-revision")
错误
```

#### run_as_future[[huggingface_hub.HfApi.run_as_future]]

```python
run_as_future(fn: Callable[..., R], *args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2346)

**Parameters:**

fn (`Callable`) : The method to run in the background.

- ***args,** **kwargs : Arguments with which the method will be called.

**Returns:** `Future`

a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects) instance to
get the result of the task.

Run a method in the background and return a Future instance.

The main goal is to run methods without blocking the main thread (e.g. to push data during a training).
Background jobs are queued to preserve order but are not ran in parallel. If you need to speed-up your scripts
by parallelizing lots of call to the API, you must setup and use your own [ThreadPoolExecutor](https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor).

Note: Most-used methods like [upload_file()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_file), [upload_folder()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_folder) and [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit) have a `run_as_future: bool`
argument to directly call them in the background. This is equivalent to calling `api.run_as_future(...)` on them
but less verbose.

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> future = api.run_as_future(api.whoami) # 即时
>>> 未来.done()
错误
>>> future.result() # 等待完成并返回结果
（...）
>>> 未来.done()真实
```

#### run_job[[huggingface_hub.HfApi.run_job]]

```python
run_job（图像：str，命令：list [str]，env：dict [str，Any] | None = None，秘密：dict [str，Any] | None = None，风味：JobHardware | str | None = None，超时：int | float | str | None = None，scheduling_timeout：int | float | str | None = None，尝试：int | None = None，名称：str | None = None，标签：dict [str，str] | None = None无，卷：list[int] | None = None，ssh：bool = None，network_aliases：list[str] | None = None，resource_group_id：str | None = None，token：bool | str
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12743)

**Parameters:**

image (`str`) : The Docker image to use. Examples: `"ubuntu"`, `"python:3.12"`, `"pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"`. Example with an image from a Space: `"hf.co/spaces/lhoestq/duckdb"`. 

command (`list[str]`) : The command to run. Example: `["echo", "hello"]`. 

env (`dict[str, Any]`, *optional*) : Defines the environment variables for the Job. 

secrets (`dict[str, Any]`, *optional*) : Defines the secret environment variables for the Job. 

flavor (`str`, *optional*) : Flavor for the hardware. See `JobHardware` for possible values. Defaults to `"cpu-basic"`. 

timeout (`Union[int, float, str]`, *optional*) : Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days). Example: `300` or `"5m"` for 5 minutes. 

scheduling_timeout (`Union[int, float, str]`, *optional*) : Max time to wait for hardware before the Job starts running. If the Job is still scheduling after that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`. 

attempts (`int`, *optional*) : Maximum number of attempts, including the initial run. Defaults to 1. For example, 3 retries a failed Job up to 2 times. 

name (`str`, *optional*) : A name for the Job. Stored as the `name` label. Cannot be passed together with a `name` key in `labels`. Names do not have to be unique. Defaults to a name derived from image and command (with a short hash suffix). 

labels (`dict[str, str]`, *optional*) : Labels to attach to the job (key-value pairs). 

volumes (`list[Volume]`, *optional*) : Hugging Face Buckets or Repos to mount as volumes in the job container. Each volume is a [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`). 

expose (`list[int]`, *optional*) : Container ports to expose through the jobs proxy. Each listed port is reachable on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always requires an HF token with read access to the job's namespace. Use `expose_public` for unauthenticated access. 

expose_public (`list[int]`, *optional*) : Ports to expose through the Jobs proxy without authentication. They don't need to be listed in `expose`. 

ssh (`bool`, *optional*) : If True, the job's container is reachable over SSH at the URL given by `job.status.ssh_url` (e.g. `ssh <job_id>@ssh.hf.jobs`, or `hf jobs ssh <job_id>` from the CLI). Connecting requires write access to the job's namespace and an SSH public key registered on the Hub (https://huggingface.co/settings/keys). Defaults to False. 

network_group (`str`, *optional*) : Name of a network group to join. Jobs in the same namespace and resource group sharing a group are placed together and can reach each other on every port. Inside each member, `HF_NETWORK_GROUP_HOSTNAME` resolves to every member of the group. Lowercase alphanumerics and dashes, 46 characters max. 

network_aliases (`list[str]`, *optional*) : Aliases this job claims in its network group. Members reach the jobs claiming an alias at `${HF_NETWORK_GROUP_PREFIX}<alias>`. Several jobs may claim the same alias. Lowercase alphanumerics and dashes, 34 characters max, unique within the job. Requires `network_group`. 

resource_group_id (`str`, *optional*) : The ID of the resource group to create the Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features. If not provided, the Job is created outside of any resource group. 

namespace (`str`, *optional*) : The namespace where the Job will be created. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Run compute Jobs on Hugging Face infrastructure.

Example:

Run your first Job:

```python
>>> 从 Huggingface_hub 导入 run_job
>>> run_job(image="python:3.12", command=["python", "-c" ,"print('来自 HF 计算的你好！')"])
```

Run a GPU Job:

```python
>>> 从 Huggingface_hub 导入 run_job
>>>图像=“pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel”
>>> command = ["python", "-c", "import torch; print(f'此代码使用以下 GPU 运行：{torch.cuda.get_device_name()}')"]
>>> run_job（图像=图像，命令=命令，风味=“a10g-小”）
```

Run a Job with volumes:

```python
>>> 从 Huggingface_hub 导入 Volume，run_job>>> dataset_volume = Volume(type="dataset", source="HuggingFaceFW/fineweb", mount_path="/data")
>>> output_bucket_volume = 卷（类型=“存储桶”，源=“用户名/我的存储桶”，mount_path=“/输出”）
>>> 图片=“duckdb/duckdb”
>>> command = ["duckdb", "-c", "COPY (SELECT * FROM '/data/**/*.parquet' LIMIT 5) TO '/output/first-rows.parquet'"]
>>> run_job（图像=图像，命令=命令，卷=[数据集_卷，输出_桶_卷]）
```

#### run_uv_job[[huggingface_hub.HfApi.run_uv_job]]

```python
run_uv_job（脚本：str，script_args：list [str] | None = None，依赖项：list [str] | None = None，python：str | None = None，图像：str | None = None，env：dict [str，Any] | None = None，秘密：dict [str，Any] | None = None，风味：JobHardware | str | None = None，超时：int | float | str | None = None，scheduling_timeout：int | float | str | None = None, attempts: int | None = None, name: str | None = None, labels: dict[str, str] | None = None, volumes: list[Volume] | None = None, expose: list[int] | None = None, expose_public: list[int] | None = None, ssh: bool = False, network_group: str | None = None, network_aliases: list[str] | None = None, resource_group_id: str | None =无，命名空间：str | None = None，标记：bool | None =无）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13506)

**Parameters:**

script (`str`) : Path or URL of the UV script, or a command. 

script_args (`list[str]`, *optional*) : Arguments to pass to the script or command. 

dependencies (`list[str]`, *optional*) : Dependencies to use to run the UV script. 

python (`str`, *optional*) : Use a specific Python version. Default is 3.12. 

image (`str`, *optional*, defaults to "ghcr.io/astral-sh/uv --python3.12-bookworm"): Use a custom Docker image with `uv` installed. 

env (`dict[str, Any]`, *optional*) : Defines the environment variables for the Job. 

secrets (`dict[str, Any]`, *optional*) : Defines the secret environment variables for the Job. 

flavor (`str`, *optional*) : Flavor for the hardware. See `JobHardware` for possible values. Defaults to `"cpu-basic"`. 

timeout (`Union[int, float, str]`, *optional*) : Max duration for the Job: int with s (seconds, default), m (minutes), h (hours) or d (days). Example: `300` or `"5m"` for 5 minutes. 

scheduling_timeout (`Union[int, float, str]`, *optional*) : Max time to wait for hardware before the Job starts running. If the Job is still scheduling after that, it fails. Same format as `timeout`, between 5 seconds and 1 day. Example: `"30m"`. 

attempts (`int`, *optional*) : Maximum number of attempts, including the initial run. Defaults to 1. 

name (`str`, *optional*) : A name for the Job. Stored as the `name` label. Cannot be passed together with a `name` key in `labels`. Names do not have to be unique. Defaults to a name derived from script and its arguments (with a short hash suffix). 

labels (`dict[str, str]`, *optional*) : Labels to attach to the job (key-value pairs). 

volumes (`list[Volume]`, *optional*) : Hugging Face Buckets or Repos to mount as volumes in the job container. Each volume is a [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) with `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), `source` (e.g. `"username/my-bucket"`), and `mount_path` (e.g. `"/data"`). 

expose (`list[int]`, *optional*) : Container ports to expose through the jobs proxy. Each listed port is reachable on the public jobs domain (e.g. `https://<job_id>--8000.hf.jobs`). Access always requires an HF token with read access to the job's namespace. Use `expose_public` for unauthenticated access. 

expose_public (`list[int]`, *optional*) : Ports to expose through the Jobs proxy without authentication. They don't need to be listed in `expose`. 

ssh (`bool`, *optional*) : If True, the job's container is reachable over SSH at the URL given by `job.status.ssh_url` (e.g. `ssh <job_id>@ssh.hf.jobs`, or `hf jobs ssh <job_id>` from the CLI). Connecting requires write access to the job's namespace and an SSH public key registered on the Hub (https://huggingface.co/settings/keys). Defaults to False. 

network_group (`str`, *optional*) : Name of a network group to join. Jobs in the same namespace and resource group sharing a group are placed together and can reach each other on every port. Inside each member, `HF_NETWORK_GROUP_HOSTNAME` resolves to every member of the group. Lowercase alphanumerics and dashes, 46 characters max. 

network_aliases (`list[str]`, *optional*) : Aliases this job claims in its network group. Members reach the jobs claiming an alias at `${HF_NETWORK_GROUP_PREFIX}<alias>`. Several jobs may claim the same alias. Lowercase alphanumerics and dashes, 34 characters max, unique within the job. Requires `network_group`. 

resource_group_id (`str`, *optional*) : The ID of the resource group to create the Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features. If not provided, the Job is created outside of any resource group. 

namespace (`str`, *optional*) : The namespace where the Job will be created. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Run a UV script Job on Hugging Face infrastructure.

> [!WARNING]
> Unlike `hf jobs uv run`, this method ignores the optional `[tool.hf-jobs]` table a UV script can
> carry in its PEP 723 header (see the [Jobs guide](../guides/jobs#ship-the-launch-config-with-the-script)):
> the launch configuration has to be passed explicitly here.

Example:

Run a script from a URL:

```python
>>> 从 Huggingface_hub 导入 run_uv_job
>>> 脚本 =“https://raw.githubusercontent.com/huggingface/trl/refs/heads/main/trl/scripts/sft.py”
>>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
>>> run_uv_job（脚本，script_args = script_args，依赖项= [“trl”]，风味=“a10g-small”）
```

Run a local script:

```python
>>> 从 Huggingface_hub 导入 run_uv_job
>>> 脚本=“my_sft.py”
>>> script_args = ["--model_name_or_path", "Qwen/Qwen2-0.5B", "--dataset_name", "trl-lib/Capybara", "--push_to_hub"]
>>> run_uv_job（脚本，script_args = script_args，依赖项= [“trl”]，风味=“a10g-small”）
```

Run a command:

```python
>>> 从 Huggingface_hub 导入 run_uv_job
>>> 脚本=“lighteval”
>>> script_args= ["端点", "推理提供者", "model_name=openai/gpt-oss-20b,provider=auto", "lighteval|gsm8k|0|0"]
>>> run_uv_job（脚本，script_args = script_args，依赖项= [“lighteval”]，风味=“a10g-small”）
```

Mount volumes, e.g. to save model checkpoints during training:

```python
>>> 从 Huggingface_hub 导入 Volume，run_uv_job
>>> 脚本=“my_sft.py”
>>> script_args = ["--output_dir", "/training-outputs/training-v3-final", ...]>>> checkpoints_bucket = Volume(type="bucket", source="用户名/my-bucket", mount_path="/training-outputs")
>>> run_uv_job(脚本，script_args=script_args，卷=[checkpoints_bucket])
```

#### scale_to_zero_inference_endpoint[[huggingface_hub.HfApi.scale_to_zero_inference_endpoint]]

```python
scale_to_zero_inference_endpoint（名称：str，命名空间：str | None = None，标记：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10312)

**Parameters:**

name (`str`) : The name of the Inference Endpoint to scale to zero.

namespace (`str`, *optional*) : The namespace in which the Inference Endpoint is located. Defaults to the current user.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the scaled-to-zero Inference Endpoint.

Scale Inference Endpoint to zero.

An Inference Endpoint scaled to zero will not be charged. It will be resume on the next request to it, with a
cold start delay. This is different than pausing the Inference Endpoint with [pause_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_inference_endpoint), which
would require a manual resume with [resume_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.resume_inference_endpoint).

For convenience, you can also scale an Inference Endpoint to zero using [InferenceEndpoint.scale_to_zero()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.scale_to_zero).

#### search_spaces[[huggingface_hub.HfApi.search_spaces]]

```python
search_spaces（查询：str，过滤器：str | Iterable [str] | None = None，sdk：str | list [str] | None = None，include_non_running：bool = False，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3044)

**Parameters:**

query (`str`) : The search query string.

filter (`str` or `Iterable[str]`, *optional*) : A string tag or list of tags to filter by.

sdk (`str` or `list[str]`, *optional*) : Filter by SDK (e.g. `"gradio"`, `"docker"`, `"static"`).

include_non_running (`bool`, *optional*) : Whether to include non-running Spaces in results. Defaults to `False`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `Iterable[SpaceSearchResult]`

an iterable of [SpaceSearchResult](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.SpaceSearchResult) objects.

Search Spaces on the Hub using semantic search.

This endpoint uses semantic search (embedding-based) for multi-word queries
and full-text search for single-word queries.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> results = list(api.search_spaces("生成图像"))
>>> 结果[0].id
'mrfakename/Z-Image-Turbo'
>>> 结果[0].ai_category
“图像生成”
```

#### set_space_sleep_time[[huggingface_hub.HfApi.set_space_sleep_time]]

```python
set_space_sleep_time(repo_id: str, sleep_time: int, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8654)

**Parameters:**

repo_id (`str`) : ID of the repo to update. Example: `"bigcode/in-the-stack"`.

sleep_time (`int`, *optional*) : Number of seconds of inactivity to wait before a Space is put to sleep. Set to `-1` if you don't want your Space to pause (default behavior for upgraded hardware). For free hardware, you can't configure the sleep time (value is fixed to 48 hours of inactivity). See https://huggingface.co/docs/hub/spaces-gpus#sleep-time for more details.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

Runtime information about a Space including Space stage and hardware.

Set a custom sleep time for a Space running on upgraded hardware..

Your Space will go to sleep after X seconds of inactivity. You are not billed when your Space is in "sleep"
mode. If a new visitor lands on your Space, it will "wake it up". Only upgraded hardware can have a
configurable sleep time. To know more about the sleep stage, please refer to
https://huggingface.co/docs/hub/spaces-gpus#sleep-time.

> [!TIP]
> It is also possible to set a custom sleep time when requesting hardware with [request_space_hardware()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.request_space_hardware).

#### set_space_volumes[[huggingface_hub.HfApi.set_space_volumes]]

```python
set_space_volumes（repo_id：str，卷：列表[卷]，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9348)

**Parameters:**

repo_id (`str`) : ID of the Space to update. Example: `"username/my-space"`.

volumes (`list[Volume]`) : List of [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) objects to mount. Each volume has a `type` (`"bucket"`, `"model"`, `"dataset"`, or `"space"`), a `source` (repo or bucket ID), a `mount_path` (path inside the container), and optional `revision`, `read_only`, and `path` fields.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `BadRequestError`

- `BadRequestError` -- 
  If the Space is a static Space (volumes are not supported on static Spaces).

Set volumes for a Space.

Sets (or replaces) the list of volumes mounted in the Space. Each volume gives the Space's container access
to a Hub resource (model, dataset, or storage bucket).

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi，卷
>>> api = HfApi()
>>> api.set_space_volumes(
...“用户名/我的空间”，
... 卷=[
...卷（类型=“模型”，源=“用户名/我的模型”，mount_path=“/模型”，read_only=True），...卷（类型=“桶”，源=“用户名/我的桶”，mount_path=“/数据”），
...],
...）
```

#### snapshot_download[[huggingface_hub.HfApi.snapshot_download]]

```python
snapshot_download（repo_id：str，repo_type：str | None = None，修订版：str | None = None，cache_dir：str | Path | None = None，local_dir：str | Path | None = None，etag_timeout：float = 10，force_download：bool = False，token：bool | str | None = None，local_files_only：bool = False，allow_patterns：list [str] | str | None = None，忽略模式：列表[str] | str | None = None，max_workers：int = 8，tqdm_class：类型[base_tqdm] | None = None，dry_run：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6821)

**Parameters:**

repo_id (`str`) : A user or an organization name and a repo name separated by a `/`.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if downloading from a dataset or space, `None` or `"model"` if downloading from a model. Default is `None`.

revision (`str`, *optional*) : An optional Git revision id which can be a branch name, a tag, or a commit hash.

cache_dir (`str`, `Path`, *optional*) : Path to the folder where cached files are stored.

local_dir (`str` or `Path`, *optional*) : If provided, the downloaded files will be placed under this directory.

etag_timeout (`float`, *optional*, defaults to `10`) : When fetching ETag, how many seconds to wait for the server to send data before giving up which is passed to `httpx2.request`.

force_download (`bool`, *optional*, defaults to `False`) : Whether the file should be downloaded even if it already exists in the local cache.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

local_files_only (`bool`, *optional*, defaults to `False`) : If `True`, avoid downloading the file and return the path to the local cached file if it exists.

allow_patterns (`list[str]` or `str`, *optional*) : If provided, only files matching at least one pattern are downloaded.

ignore_patterns (`list[str]` or `str`, *optional*) : If provided, files matching any of the patterns are not downloaded.

max_workers (`int`, *optional*) : Number of concurrent threads to download files (1 thread = 1 file download). Defaults to 8.

tqdm_class (`tqdm`, *optional*) : If provided, overwrites the default behavior for the progress bar. Passed argument must inherit from `tqdm.auto.tqdm` or at least mimic its behavior. Note that the `tqdm_class` is not passed to each individual download. Defaults to the custom HF progress bar that can be disabled by setting `HF_HUB_DISABLE_PROGRESS_BARS` environment variable.

dry_run (`bool`, *optional*, defaults to `False`) : If `True`, perform a dry run without actually downloading the files. Returns a list of [DryRunFileInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DryRunFileInfo) objects containing information about what would be downloaded.

**Returns:** `str` or list of [DryRunFileInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DryRunFileInfo)

- If `dry_run=False`: Folder path of the repo snapshot.
- If `dry_run=True`: A list of [DryRunFileInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.DryRunFileInfo) objects containing download information.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) or ``EnvironmentError`` or ``OSError`` or ``ValueError``

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If the repository to download from cannot be found. This may be because it doesn't exist,
  or because it is set to `private` and you do not have access.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If the revision to download from cannot be found.
- [`EnvironmentError`](https://docs.python.org/3/library/exceptions.html#EnvironmentError) -- 
  If `token=True` and the token cannot be found.
- [`OSError`](https://docs.python.org/3/library/exceptions.html#OSError) -- if
  ETag cannot be determined.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  if some parameter value is invalid.

Download repo files.

Download a whole snapshot of a repo's files at the specified revision. This is useful when you want all files from
a repo, because you don't know which ones you will need a priori. All files are nested inside a folder in order
to keep their actual filename relative to that folder. You can also filter which files to download using
`allow_patterns` and `ignore_patterns`.

If `local_dir` is provided, the file structure from the repo will be replicated in this location. When using this
option, the `cache_dir` will not be used and a `.cache/huggingface/` folder will be created at the root of `local_dir`
to store some metadata related to the downloaded files.While this mechanism is not as robust as the main
cache-system, it's optimized for regularly pulling the latest version of a repository.

An alternative would be to clone the repo but this requires git and git-lfs to be installed and properly
configured. It is also not possible to filter which files to download when cloning a repository using git.

#### space_info[[huggingface_hub.HfApi.space_info]]

```python
space_info(repo_id: str，修订版：str | None = None，超时：float | None = None，files_metadata：bool = False，展开：list[ExpandSpaceProperty_T] | None = None，token：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3530)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

revision (`str`, *optional*) : The revision of the space repository from which to get the information.

timeout (`float`, *optional*) : Whether to set a timeout for the request to the Hub.

files_metadata (`bool`, *optional*) : Whether or not to retrieve metadata for files in the repository (size, LFS metadata, etc). Defaults to `False`.

expand (`list[ExpandSpaceProperty_T]`, *optional*) : List properties to return in the response. When used, only the properties in the list will be returned. This parameter cannot be used if `full` is passed. Possible values are `"author"`, `"cardData"`, `"createdAt"`, `"datasets"`, `"disabled"`, `"lastModified"`, `"likes"`, `"models"`, `"private"`, `"region"`, `"runtime"`, `"sdk"`, `"siblings"`, `"sha"`, `"subdomain"`, `"tags"`, `"trendingScore"`, `"usedStorage"`, `"visibility"`, and `"resourceGroup"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [SpaceInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.SpaceInfo)

The space repository information.

Get info on one specific Space on huggingface.co.

Space can be private if you pass an acceptable token.

> [!TIP]
> Raises the following errors:
>
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)
>       If the revision to download from cannot be found.

#### super_squash_history[[huggingface_hub.HfApi.super_squash_history]]

```python
super_squash_history（repo_id：str，分支：str | None = None，commit_message：str | None = None，repo_type：str | None = None，令牌：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4527)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

branch (`str`, *optional*) : The branch to squash. Defaults to the head of the `"main"` branch.

commit_message (`str`, *optional*) : The commit message to use for the squashed commit.

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if listing commits from a dataset or a Space, `None` or `"model"` if listing from a model. Default is `None`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) or [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
  does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If the branch to squash cannot be found.
- [BadRequestError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.BadRequestError) -- 
  If invalid reference for a branch. You cannot squash history on tags.

Squash commit history on a branch for a repo on the Hub.

Squashing the repo history is useful when you know you'll make hundreds of commits and you don't want to
clutter the history. Squashing commits can only be performed from the head of a branch.

> [!WARNING]
> Once squashed, the commit history cannot be retrieved. This is a non-revertible operation.

> [!WARNING]
> Once the history of a branch has been squashed, it is not possible to merge it back into another branch since
> their history will have diverged.

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()

# 创建仓库
>>> repo_id = api.create_repo("test-squash").repo_id# 进行大量提交。
>>> api.upload_file(repo_id=repo_id, path_in_repo="file.txt", path_or_fileobj=b"内容")
>>> api.upload_file(repo_id=repo_id, path_in_repo="lfs.bin", path_or_fileobj=b"内容")
>>> api.upload_file(repo_id=repo_id, path_in_repo="file.txt", path_or_fileobj=b"another_content")

# 壁球历史
>>> api.super_squash_history(repo_id=repo_id)
```

#### suspend_scheduled_job[[huggingface_hub.HfApi.suspend_scheduled_job]]

```python
挂起_scheduled_job（scheduled_job_id：str，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14001)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

Suspend (pause) a scheduled compute Job on Hugging Face infrastructure.

#### sync_bucket[[huggingface_hub.HfApi.sync_bucket]]

```python
sync_bucket（源：str | None = None，dest：str | None = None，删除：bool = False，ignore_times：bool = False，ignore_sizes：bool = False，现有：bool = False，ignore_existing：bool = False，包括：list [str] | None = None，排除：list [str] | None = None，filter_from：str | None = None，计划：str | None = None，应用：str | None = None，dry_run：bool = False，verbose：bool = False，quiet：bool = False，token：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L15862)

**Parameters:**

source (*str*, *optional*) : Source path: local directory or `hf://buckets/namespace/bucket_name(/prefix)`. Required unless using `apply`.

dest (*str*, *optional*) : Destination path: local directory or `hf://buckets/namespace/bucket_name(/prefix)`. Required unless using `apply`.

delete (*bool*, *optional*, defaults to *False*) : Delete destination files not present in source.

ignore_times (*bool*, *optional*, defaults to *False*) : Skip files only based on size, ignoring modification times.

ignore_sizes (*bool*, *optional*, defaults to *False*) : Skip files only based on modification times, ignoring sizes.

existing (*bool*, *optional*, defaults to *False*) : Skip creating new files on receiver (only update existing files).

ignore_existing (*bool*, *optional*, defaults to *False*) : Skip updating files that exist on receiver (only create new files).

include (*list[str]*, *optional*) : Include files matching patterns (fnmatch-style).

exclude (*list[str]*, *optional*) : Exclude files matching patterns (fnmatch-style).

filter_from (*str*, *optional*) : Path to a filter file with include/exclude rules.

plan (*str*, *optional*) : Save sync plan to this JSONL file instead of executing.

apply (*str*, *optional*) : Apply a previously saved plan file. When set, `source` and `dest` are not needed.

dry_run (*bool*, *optional*, defaults to *False*) : Print sync plan to stdout as JSONL without executing.

verbose (*bool*, *optional*, defaults to *False*) : Show detailed per-file operations.

quiet (*bool*, *optional*, defaults to *False*) : Suppress all output and progress bars.

token (Union[bool, str, None], optional) : A valid user access token. If not provided, the locally saved token will be used.

**Returns:** [*SyncPlan*]

The computed (or loaded) sync plan.

Sync files between a local directory and a bucket.

This is equivalent to the `hf buckets sync` CLI command. One of `source` or `dest` must be a bucket path
(`hf://buckets/...`) and the other must be a local directory path.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()

# 上传本地目录到bucket
>>> api.sync_bucket("./data", "hf://buckets/username/my-bucket")# 下载bucket到本地目录
>>> api.sync_bucket("hf://buckets/username/my-bucket", "./data")

# 与删除和过滤同步
>>> api.sync_bucket(
...“./数据”，
...“hf://buckets/用户名/my-bucket”，
...删除=真，
... include=["*.safetensors"],
...）

# 试运行：预览将同步的内容
>>> plan = api.sync_bucket("./data", "hf://buckets/username/my-bucket", dry_run=True)
>>> 计划.summary()
&lcub;'上传': 3, '下载': 0, '删除': 0, '跳过': 1, 'total_size': 4096}

# 保存计划以供审核，然后应用
>>> api.sync_bucket("./data", "hf://buckets/username/my-bucket", plan="sync-plan.jsonl")
>>> api.sync_bucket(apply="sync-plan.jsonl")
```

#### sync_job_volume[[huggingface_hub.HfApi.sync_job_volume]]

```python
sync_job_volume（源：str | Path，mount_path：str，remote_name：str | None = None，read_only：bool = True，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14512)

**Parameters:**

source (`str` or `Path`) : Path to a local directory to sync.

mount_path (`str`) : Mount path inside the Job container, e.g. `"/inputs"`. Must start with `/`.

remote_name (`str`, *optional*) : Name of the bucket subfolder to sync to. Defaults to a `{dirname}-{hash}` name derived from the source path and the machine's hostname.

read_only (`bool`, *optional*, defaults to `True`) : Mount the volume read-only in the Job. Pass `False` to let the Job write back to the bucket folder (e.g. to retrieve outputs with [sync_bucket()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.sync_bucket) afterwards).

namespace (`str`, *optional*) : The namespace owning the `jobs-artifacts` bucket. Defaults to the current user's namespace. Use the same namespace as the Job that will mount the volume.

token (`Union[bool, str, None]`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume)

A bucket volume scoped to the synced subfolder, to pass in the `volumes` list
of [run_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_job), [run_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_uv_job), [create_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_scheduled_job) or [create_scheduled_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_scheduled_uv_job).

Sync a local directory to a bucket and return a [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) ready to mount in a Job.

Files are uploaded to a subfolder of the `{namespace}/jobs-artifacts` bucket (auto-created as
private; a warning is emitted if it already exists and is public) using the same sync logic
as [sync_bucket()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.sync_bucket): re-syncing the same directory only
uploads new or modified files. By default the subfolder name is derived from the directory
path and the machine's hostname, so repeated calls from the same directory reuse the same
remote folder. Pass `remote_name` to use a fixed name instead.

Note that the data is *copied* to the bucket, not mounted live: changes made locally after
the sync are not visible to the Job (re-run `sync_job_volume` to update), and the volume is
mounted read-only by default. To retrieve data written by a Job to a read-write volume, sync
the bucket folder back with [sync_bucket()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.sync_bucket). If the source directory is empty (e.g. an output
directory), a placeholder `.keep` file is uploaded so the volume can still be mounted.

Example:
```python
>>> 从 Huggingface_hub 导入 run_uv_job,sync_job_volume# 上传 ./training-data 一次，然后对其运行多个作业
>>> 卷 =sync_job_volume("./training-data", "/data")
>>> run_uv_job("train.py", script_args=["--learning-rate", "0.01"], Volumes=[volume])
>>> run_uv_job("train.py", script_args=["--learning-rate", "0.05"], Volumes=[volume])

# 作业完成后检索输出的读写卷
>>> 卷 =sync_job_volume("./outputs", "/outputs", read_only=False)
>>> job = run_uv_job("process.py", Volumes=[volume])
```

#### trigger_scheduled_job[[huggingface_hub.HfApi.trigger_scheduled_job]]

```python
trigger_scheduled_job（scheduled_job_id：str，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14113)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)

Info about the triggered run.

**Raises:** [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError)

- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  HTTP 409 if another instance is already running and `concurrency` is disabled on the scheduled job.

Trigger a scheduled Job to run immediately.

This triggers one immediate run of the scheduled job's spec. It does **not** modify the schedule
and does **not** affect the next scheduled run. If an instance is already running and the scheduled
job does not allow concurrent runs, the request is rejected (HTTP 409).

#### unassign_resource_group_item[[huggingface_hub.HfApi.unassign_resource_group_item]]

```python
unassign_resource_group_item(item_id: str, item_type: ResourceGroupItemType_T = 'model', token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5141)

**Parameters:**

item_id (`str`) : ID of the item: a repo ID (`"my-org/my-model"`), a collection slug (`"my-org/my-collection-64f9a55bb3115b4f513ec026"`) or a blog post ID (`"my-org/my-post"`).

item_type (`str`, *optional*) : Type of the item. One of `"model"` (default), `"dataset"`, `"space"`, `"bucket"`, `"container"`, `"collection"` or `"blog"`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Remove an organization-owned item from its resource group.

An item belongs to at most one resource group, so no group is needed. Requires being an admin of the item's
group or of the organization. Fails if the item is not in a resource group.

Example:

```py
>>> 从 Huggingface_hub 导入 unassign_resource_group_item
>>> unassign_resource_group_item("my-org/my-model")
```

#### unlike[[huggingface_hub.HfApi.unlike]]

```python
不像（repo_id：str，令牌：bool | str | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L3103)

**Parameters:**

repo_id (`str`) : The repository to unlike. Example: `"user/my-cool-model"`. 

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`. 

repo_type (`str`, *optional*) : Set to `"dataset"` or `"space"` if unliking a dataset or space, `None` or `"model"` if unliking a model. Default is `None`.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private
  but not authenticated or repo does not exist.

Unlike a given repo on the Hub (e.g. remove from favorite list).

To prevent spam usage, it is not possible to `like` a repository from a script.

See also [list_liked_repos()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_liked_repos).

Example:
```python
>>> from Huggingface_hub import list_liked_repos，不像
>>> "gpt2" in list_liked_repos().models # 我们假设你已经喜欢 gpt2
真实
>>> 不像("gpt2")
>>> list_liked_repos().models 中的“gpt2”
错误
```

#### update_bucket_settings[[huggingface_hub.HfApi.update_bucket_settings]]

```pythonupdate_bucket_settings(bucket_id: str, private: bool, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14911)

**Parameters:**

bucket_id (`str`) : The ID of the bucket (e.g. `"username/my-bucket"`).

private (`bool`) : Whether to make the bucket private.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Raises:** `BucketNotFoundError` or ``or``

- `BucketNotFoundError` -- If the bucket cannot be found. This may be because it doesn't exist,
- ``or`` -- because it is set to `private` and you do not have access.

Update the settings of a bucket on the Hub.

Currently, the only supported setting is the bucket's visibility.

Example:
```python
>>> 从 Huggingface_hub 导入 update_bucket_settings

>>> # 公开一个存储桶
>>> update_bucket_settings(bucket_id="Wauplin/first-bucket", private=False)

>>> # 再次设为私有
>>> update_bucket_settings(bucket_id="Wauplin/first-bucket", private=True)
```

#### update_collection_item[[huggingface_hub.HfApi.update_collection_item]]

```蟒蛇
update_collection_item(collection_slug: str, item_object_id: str, note: str | None = None, 位置: int | None = None, token: bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10906)

**Parameters:**

collection_slug (`str`) : Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.

item_object_id (`str`) : ID of the item in the collection. This is not the id of the item on the Hub (repo_id or paper id). It must be retrieved from a [CollectionItem](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.CollectionItem) object. Example: `collection.items[0].item_object_id`.

note (`str`, *optional*) : A note to attach to the item in the collection. The maximum size for a note is 500 characters.

position (`int`, *optional*) : New position of the item in the collection.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Update an item in a collection.

Example:

```py
>>> 从 Huggingface_hub 导入 get_collection、update_collection_item

# 先获取集合
>>> 集合 = get_collection("TheBloke/recent-models-64f9a55bb3115b4f513ec026")# 根据 ID 更新项目（添加注释 + 更新位置）
>>> update_collection_item(
... collection_slug="TheBloke/recent-models-64f9a55bb3115b4f513ec026",
... item_object_id=collection.items[-1].item_object_id,
... note="新更新的模型！",
...位置=0，
...）
```

#### update_collection_metadata[[huggingface_hub.HfApi.update_collection_metadata]]

```python
update_collection_metadata（collection_slug：str，标题：str | None = None，描述：str | None = None，位置：int | None = None，私有：bool | None = None，主题：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10676)

**Parameters:**

collection_slug (`str`) : Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.

title (`str`) : Title of the collection to update.

description (`str`, *optional*) : Description of the collection to update. The maximum size for a description is 150 characters.

position (`int`, *optional*) : New position of the collection in the list of collections of the user.

private (`bool`, *optional*) : Whether the collection should be private or not.

theme (`str`, *optional*) : Theme of the collection on the Hub.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Update metadata of a collection on the Hub.

All arguments are optional. Only provided metadata will be updated.

Returns: [Collection](/docs/huggingface_hub/v2.6.0/en/package_reference/collections#huggingface_hub.Collection)

Example:

```py
>>> 从 Huggingface_hub 导入 update_collection_metadata
>>> 集合 = update_collection_metadata(
... collection_slug =“用户名/iccv-2023-64f9a55bb3115b4f513ec026”，
... title="ICCV 2023 年 10 月",
... description="我在 2023 年 10 月 ICCV 上展示的模型、数据集、论文和演示的组合",
...私人=假，
...主题=“粉红色”，
...）
>>> 集合.slug
“用户名/iccv-oct-2023-64f9a55bb3115b4f513ec026”
# ^collection slug 已更新，但尾随 ID 未更新
```

#### update_collection_resource_group[[huggingface_hub.HfApi.update_collection_resource_group]]

```python
update_collection_resource_group（collection_slug：str，resource_group_id：str | None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10744)

**Parameters:**

collection_slug (`str`) : Slug of the collection to update. Example: `"TheBloke/recent-models-64f9a55bb3115b4f513ec026"`.

resource_group_id (`str` or `None`) : The resource group to assign the collection to, as a 24-character hexadecimal string. If `None`, the collection is removed from any resource group.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

Assign a collection to a resource group, or remove it from any resource group.

Only valid for organization-owned collections.

Example:

```py>>> 从 Huggingface_hub 导入 update_collection_resource_group
>>> update_collection_resource_group(
... collection_slug =“my-org/iccv-2023-64f9a55bb3115b4f513ec026”，
...resource_group_id="66980ecfc1e12a49c8f0e42d",
...）
```

#### update_inference_endpoint[[huggingface_hub.HfApi.update_inference_endpoint]]

```python
update_inference_endpoint（名称：str，加速器：str | None = None，instance_size：str | None = None，instance_type：str | None = None，区域：REPO_REGIONS | str | None = None，min_replica：int | None = None，max_replica：int | None = None，scale_to_zero_timeout：int | None = None，scaling_metric：InferenceEndpointScalingMetric | None = None, scaling_threshold: float | None = None, repository: str | None = None, framework: str | None = None, revision: str | None = None, task: str | None = None, custom_image: dict | None = None, container_command: list[str] | None = None, container_args: list[str] | None = None, tensor_parallel_size: int | None = None, data_parallel_size: int | None = None, env: dict[str, str] | None = None，秘密：dict[str, str] | None = None，域：str | None = None，cache_http_responses：bool | None = None，名称空间：str | None = None= 无）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L10009)

**Parameters:**

name (`str`) : The name of the Inference Endpoint to update. 

accelerator (`str`, *optional*) : The hardware accelerator to be used for inference (e.g. `"cpu"`).

instance_size (`str`, *optional*) : The size or type of the instance to be used for hosting the model (e.g. `"x4"`).

instance_type (`str`, *optional*) : The cloud instance type where the Inference Endpoint will be deployed (e.g. `"intel-icl"`).

region (`Literal["us", "eu"]`, *optional*) : The region to move the Inference Endpoint to: `"us"` or `"eu"`. The platform picks a cloud provider and cloud region there that offers the instance.

min_replica (`int`, *optional*) : The minimum number of replicas (instances) to keep running for the Inference Endpoint.

max_replica (`int`, *optional*) : The maximum number of replicas (instances) to scale to for the Inference Endpoint.

scale_to_zero_timeout (`int`, *optional*) : The duration in minutes before an inactive endpoint is scaled to zero.

scaling_metric (`str` or `InferenceEndpointScalingMetric `, *optional*) : The metric reference for scaling. Either "pendingRequests" or "hardwareUsage" when provided. Defaults to None.

scaling_threshold (`float`, *optional*) : The scaling metric threshold used to trigger a scale up. Ignored when scaling metric is not provided. Defaults to None.

repository (`str`, *optional*) : The name of the model repository associated with the Inference Endpoint (e.g. `"gpt2"`).

framework (`str`, *optional*) : The machine learning framework used for the model (e.g. `"custom"`).

revision (`str`, *optional*) : The specific model revision to deploy on the Inference Endpoint (e.g. `"6c0e6080953db56375760c0471a8c5f2929baf11"`).

task (`str`, *optional*) : The task on which to deploy the model (e.g. `"text-classification"`).

custom_image (`dict`, *optional*) : The container image to run. Either a dict keyed by image variant (e.g. `{"vLLM": {"url": "vllm/vllm-openai:v0.23.0", "port": 8000}}`, also `sGLang`, `tgi`, `tei`, `llamacpp`, `hfServe`, ...), which is forwarded as-is, or a flat dict describing a custom container (e.g. `{"url": ..., "port": ...}`), which is sent as `{"custom": ...}`.

container_command (`list[str]`, *optional*) : Override the container entrypoint command (maps to `model.command` in the API payload). Works with both managed engine images (e.g. vLLM, SGLang) and custom images.

container_args (`list[str]`, *optional*) : Arguments appended to the container entrypoint (maps to `model.args` in the API payload). Works with both managed engine images (e.g. vLLM, SGLang) and custom images.

tensor_parallel_size (`int`, *optional*) : Number of accelerators to shard a single model copy across (vLLM and SGLang images). Written inside the engine image config. The API requires `model.image` as a whole, so when `custom_image` is not given the image currently configured on the endpoint is fetched and updated in place.

data_parallel_size (`int`, *optional*) : Number of model copies to run, one per accelerator (vLLM images). Same handling as `tensor_parallel_size`.

env (`dict[str, str]`, *optional*) : Non-secret environment variables to inject in the container environment

secrets (`dict[str, str]`, *optional*) : Secret values to inject in the container environment. 

domain (`str`, *optional*) : The custom domain for the Inference Endpoint deployment, if setup the inference endpoint will be available at this domain (e.g. `"my-new-domain.cool-website.woof"`).

path (`str`, *optional*) : The custom path to the deployed model, should start with a `/` (e.g. `"/models/google-bert/bert-base-uncased"`). 

cache_http_responses (`bool`, *optional*) : Whether to cache HTTP responses from the Inference Endpoint.

tags (`list[str]`, *optional*) : A list of tags to associate with the Inference Endpoint. 

namespace (`str`, *optional*) : The namespace where the Inference Endpoint will be updated. Defaults to the current user's namespace.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)

information about the updated Inference Endpoint.

Update an Inference Endpoint.

This method allows the update of either the compute configuration, the deployed model, the route, or any combination.
All arguments are optional but at least one must be provided.

For convenience, you can also update an Inference Endpoint using [InferenceEndpoint.update()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.update).

#### update_job_expose[[huggingface_hub.HfApi.update_job_expose]]

```python
update_job_expose（job_id：str，暴露：list [int] | None = None，expose_public：list [int] | None = None，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13422)

**Parameters:**

job_id (`str`) : ID of the running Job.

expose (`list[int]`, *optional*) : Ports to expose through the Jobs proxy. Access requires an HF token with read access to the Job's namespace.

expose_public (`list[int]`, *optional*) : Ports to expose through the Jobs proxy without authentication. They don't need to be listed in `expose`.

namespace (`str`, *optional*) : Namespace of the Job. Defaults to the current user's namespace.

token (`bool` or `str`, *optional*) : User access token. Defaults to the locally saved token.

**Returns:** [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)

The updated Job.

Replace a running Job's exposed ports without rerunning it.

`expose` and `expose_public` together form the complete port configuration: ports that are in neither list
are closed. Pass neither to close all exposed ports.

#### update_job_labels[[huggingface_hub.HfApi.update_job_labels]]

```python
update_job_labels（job_id：str，标签：dict [str，str]，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13463)

**Parameters:**

job_id (`str`) : ID of the Job. 

labels (`dict[str, str]`) : New labels to set on the job. Replaces all existing labels. Both keys and values must be max 100 characters and contain only alphanumeric characters, dashes, and underscores. 

namespace (`str`, *optional*) : The namespace where the Job is running. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)

The updated Job info.

Update labels of an existing Job.

Replaces all existing user-provided labels with the new labels.

#### update_repo_settings[[huggingface_hub.HfApi.update_repo_settings]]

```python
update_repo_settings（repo_id：str，gate：文字['auto'，'manual'，False] | None = None，private：bool | None = None，可见性：RepoVisibility_T | None = None，token：str | bool | None = None，repo_type：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5019)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a /.

gated (`Literal["auto", "manual", False]`, *optional*) : The gated status for the repository. If set to `None` (default), the `gated` setting of the repository won't be updated. * "auto": The repository is gated, and access requests are automatically approved or denied based on predefined criteria. * "manual": The repository is gated, and access requests require manual approval. * False : The repository is not gated, and anyone can access it.

private (`bool`, *optional*) : Whether the repository should be private. Cannot be passed together with `visibility`.

visibility (`Literal["public", "private", "protected"]`, *optional*) : Visibility of the repository. Can be `"public"` or `"private"`, or `"protected"` for Spaces.

token (`Union[str, bool, None]`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass False.

repo_type (`str`, *optional*) : The type of the repository to update settings from (`"model"`, `"dataset"` or `"space"`). Defaults to `"model"`.

**Raises:** ``ValueError`` or [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) or [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)

- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If gated is not one of "auto", "manual", or False.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If repo_type is not one of the values in constants.REPO_TYPES.
- [HfHubHTTPError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.HfHubHTTPError) -- 
  If the request to the Hugging Face Hub API fails.
- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If the repository to download from cannot be found. This may be because it doesn't exist,
  or because it is set to `private` and you do not have access.

Update the settings of a repository, including gated access and visibility.

To give more control over how repos are used, the Hub allows repo authors to enable
access requests for their repos, and also to change the visibility of the repo.

#### update_resource_group[[huggingface_hub.HfApi.update_resource_group]]

```python
update_resource_group（组织：str，resource_group_id：str，名称：str | None = None，描述：str | None = None，spend_limits：dict [ResourceGroupSpendLimit_T，int | None] | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L12315)

**Parameters:**

organization (`str`) : Name of the organization.

resource_group_id (`str`) : ID of the resource group, as a 24-character hexadecimal string.

name (`str`, *optional*) : New name of the resource group.

description (`str`, *optional*) : New description of the resource group.

spend_limits (`dict[str, int | None]`, *optional*) : Spend limits to set, in cents, keyed by `"total"`, `"inferenceProviders"`, `"spaces"`, `"jobs"` or `"endpoints"`. A `None` value removes that limit. Limits not listed are left unchanged.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [ResourceGroup](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.ResourceGroup)

the updated resource group.

Update the name, description or spend limits of a resource group.

Requires being an admin of the group or of the organization.

Example:

```py
>>> 从 Huggingface_hub 导入 update_resource_group
>>> update_resource_group("my-org", "66980ecfc1e12a49c8f0e42d", spend_limits={"total": 50_000, "jobs": None})
```

#### update_scheduled_job_labels[[huggingface_hub.HfApi.update_scheduled_job_labels]]

```python
update_scheduled_job_labels（scheduled_job_id：str，标签：dict [str，str]，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14155)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

labels (`dict[str, str]`) : New labels to set on the scheduled job. Replaces all existing labels. Both keys and values must be max 100 characters and contain only alphanumeric characters, dashes, and underscores. 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** `ScheduledJobInfo`

The updated scheduled Job info.

Update labels of an existing scheduled Job.

Replaces all existing user-provided labels with the new labels.

#### update_scheduled_job_schedule[[huggingface_hub.HfApi.update_scheduled_job_schedule]]

```pythonupdate_scheduled_job_schedule（scheduled_job_id：str，计划：str，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L14061)

**Parameters:**

scheduled_job_id (`str`) : ID of the scheduled Job. 

schedule (`str`) : One of "@annually", "@yearly", "@monthly", "@weekly", "@daily", "@hourly", or a CRON schedule expression (e.g., '0 9 * * 1' for 9 AM every Monday). 

namespace (`str`, *optional*) : The namespace where the scheduled Job is. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** `ScheduledJobInfo`

The updated scheduled Job info.

Change when an existing scheduled Job runs.

Only the schedule is updated: the Job spec, labels and suspended state are kept. To run the scheduled Job once
right now without changing its schedule, use [trigger_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.trigger_scheduled_job) instead.

Example:

```python
>>> 从 Huggingface_hub 导入 update_scheduled_job_schedule
>>> Scheduled_job = update_scheduled_job_schedule(scheduled_job_id="6abb8dc9c617607c354d45f4", Schedule="@daily")
>>> Scheduled_job.schedule
'@每日'
```

#### update_webhook[[huggingface_hub.HfApi.update_webhook]]

```python
update_webhook（webhook_id：str，url：str | None = None，job_id：str | None = None，观看：list [dict | WebhookWatchedItem]，域：list [constants.WEBHOOK_DOMAIN_T]，秘密：str | None = None，秘密：dict [str，str] | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L11721)

**Parameters:**

webhook_id (`str`) : The unique identifier of the webhook to be updated.

url (`str`, optional) : The URL to which the payload will be sent.

job_id (`str`, optional) : ID of the source Job to trigger with the webhook payload. Required when setting `secrets`.

watched (`list[WebhookWatchedItem]`) : List of items to watch. It can be users, orgs, models, datasets, or spaces. Refer to [WebhookWatchedItem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookWatchedItem) for more details. Watched items can also be provided as plain dictionaries.

domains (`list[Literal["repo", "discussion"]]`) : The domains to watch. This can include "repo", "discussion", or both.

secret (`str`, optional) : A secret to sign the payload with, providing an additional layer of security.

secrets (`dict[str, str]`, optional) : Secret environment variables for the Job triggered by the webhook. Listed keys replace the stored value, an empty string removes that secret, and omitted keys keep their stored value. Requires `job_id`.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** [WebhookInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookInfo)

Info about the updated webhook.

Update an existing webhook.

Pass the complete watched list, domains and destination, including values that have not changed.
Provide exactly one of `url` or `job_id`.

Example:
```python
>>> 从 Huggingface_hub 导入 update_webhook
>>> update_payload = update_webhook(
... webhook_id="654bbbc16f2ec14d77f109cc",
... url =“https://new.webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，
... 观看=[{"type": "user", "name": "julien-c"}, {"type": "org", "name": "HuggingFaceH4"}],
...域=["repo"],
...秘密=“我的秘密”，
...）
>>> 打印（更新的有效负载）
Webhook信息(
    id =“654bbbc16f2ec14d77f109cc”，
    工作=无，
    url =“https://new.webhook.site/a2176e82-5720-43ee-9e06-f91cb4c91548”，观看=[WebhookWatchedItem（类型=“用户”，名称=“julien-c”），WebhookWatchedItem（类型=“org”，名称=“HuggingFaceH4”）]，
    域=[“回购”]，
    秘密=“我的秘密”，
    禁用=假，
```

#### upload_attachment[[huggingface_hub.HfApi.upload_attachment]]

```python
upload_attachment(路径：str | 路径，标记：bool | str | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L8281)

**Parameters:**

path (`str` or `Path`) : Path to the file to upload. Supported formats are PNG, JPEG, GIF, WebP, MP4, MOV, WebM, MP3 and WAV. Files must be smaller than 10MB (50MB for videos).

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). The token needs the `discussion.write` permission. To upload anonymously, pass `False`.

**Returns:** `str`

the URL of the uploaded file.

**Raises:** ``ValueError``

- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If the file format is not supported.

Uploads an image, video or audio file to the Hub and returns its URL.

This is what the Hub web editor does when you drag a file into a Discussion or Pull Request comment box. Embed
the returned URL in a description or a comment: `![alt text](url)` for an image, the bare URL for a video and
`<audio controls src="url"></audio>` for an audio file.

Example:
```python
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> url = api.upload_attachment("截图.png")
>>> api.create_discussion("用户名/我的模型", title="渲染错误", description=f"![screenshot]({url})")
```

#### upload_file[[huggingface_hub.HfApi.upload_file]]

```python
upload_file（path_or_fileobj：str | Path | bytes | BinaryIO，path_in_repo：str，repo_id：str，令牌：str | bool | None = None，repo_type：str | None = None，修订版：str | None = None，commit_message：str | None = None，commit_description：str | None = None，create_pr：bool | None = None，parent_commit：str | None = None， run_as_future: bool = False, _hot_reload: bool | None = None)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L5896)

**Parameters:**

path_or_fileobj (`str`, `Path`, `bytes`, or `IO`) : Path to a file on the local machine or binary data stream / fileobj / buffer.

path_in_repo (`str`) : Relative filepath in the repo, for example: `"checkpoints/1fec34a/weights.bin"`

repo_id (`str`) : The repository to which the file will be uploaded, for example: `"username/custom_transformers"`

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

repo_type (`str`, *optional*) : Set to `"dataset"`, `"space"` or `"kernel"` if uploading to a dataset, space or kernel repo, `None` or `"model"` if uploading to a model. Default is `None`.

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch.

commit_message (`str`, *optional*) : The summary / title / first line of the generated commit

commit_description (`str`, *optional*) : The description of the generated commit

create_pr (`boolean`, *optional*) : Whether or not to create a Pull Request with that commit. Defaults to `False`. If `revision` is not set, PR is opened against the `"main"` branch. If `revision` is set and is a branch, PR is opened against this branch. If `revision` is set and is not a branch name (example: a commit oid), an `RevisionNotFoundError` is returned by the server.

parent_commit (`str`, *optional*) : The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`. If specified and `create_pr` is `True`, the pull request will be created from `parent_commit`. Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be especially useful if the repo is updated / committed to concurrently.

run_as_future (`bool`, *optional*) : Whether or not to run this method in the background. Background jobs are run sequentially without blocking the main thread. Passing `run_as_future=True` will return a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects) object. Defaults to `False`.

**Returns:** [CommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitInfo) or `Future`

Instance of [CommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitInfo) containing information about the newly created commit (commit hash, commit
url, pr url, commit message,...). If `run_as_future=True` is passed, returns a Future object which will
contain the result when executed.

Upload a local file (up to 50 GB) to the given repo. The upload is done
through a HTTP post request, and doesn't require git or git-lfs to be
installed.

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>       if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>       if some parameter value is invalid
>     - [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError)
>       If the repository to download from cannot be found. This may be because it doesn't exist,
>       or because it is set to `private` and you do not have access.
>     - [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)
>       If the revision to download from cannot be found.

> [!WARNING]
> `upload_file` assumes that the repo already exists on the Hub. If you get a
> Client error 404, please make sure you are authenticated, that your token has the required permissions,
> and that `repo_id` and `repo_type` are set correctly. If repo does not exist,
> create it first using [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo).

Example:

```python
>>> 从 Huggingface_hub 导入 upload_file>>> 使用 open("./local/filepath", "rb") 作为 fobj：
...上传文件(
...path_or_fileobj=fobj,
... path_in_repo =“远程/文件/path.h5”，
... repo_id="用户名/我的数据集",
... repo_type="数据集",
...令牌=“my_token”，
...）

>>> 上传文件(
... path_or_fileobj=".\\local\\file\\path",
... path_in_repo =“远程/文件/path.h5”，
... repo_id="用户名/我的模型",
...令牌=“my_token”，
...）

>>> 上传文件(
... path_or_fileobj=".\\local\\file\\path",
... path_in_repo =“远程/文件/path.h5”，
... repo_id="用户名/我的模型",
...令牌=“my_token”，
... create_pr=真，
...）
```

#### upload_folder[[huggingface_hub.HfApi.upload_folder]]

```python
upload_folder（repo_id：str，folder_path：str | Path，path_in_repo：str | None = None，commit_message：str | None = None，commit_description：str | None = None，令牌：str | bool | None = None，repo_type：str | None = None，修订版：str | None = None，create_pr：bool | None = None，parent_commit：str | None = None，allow_patterns：列表[str] | str | None = None，ignore_patterns：list [str] | str | None = None，delete_patterns：list [str] | str | None = None，run_as_future：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L6083)

**Parameters:**

repo_id (`str`) : The repository to which the file will be uploaded, for example: `"username/custom_transformers"`

folder_path (`str` or `Path`) : Path to the folder to upload on the local file system

path_in_repo (`str`, *optional*) : Relative path of the directory in the repo, for example: `"checkpoints/1fec34a/results"`. Will default to the root folder of the repository.

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

repo_type (`str`, *optional*) : Set to `"dataset"`, `"space"` or `"kernel"` if uploading to a dataset, space or kernel repo, `None` or `"model"` if uploading to a model. Default is `None`.

revision (`str`, *optional*) : The git revision to commit from. Defaults to the head of the `"main"` branch.

commit_message (`str`, *optional*) : The summary / title / first line of the generated commit. Defaults to: `f"Upload {path_in_repo} with huggingface_hub"`

commit_description (`str` *optional*) : The description of the generated commit

create_pr (`boolean`, *optional*) : Whether or not to create a Pull Request with that commit. Defaults to `False`. The PR is always opened against the default branch: setting both `create_pr=True` and `revision` raises a `ValueError`. Note that each call with `create_pr=True` opens a new pull request: to resume an interrupted upload into the existing PR, re-run with `revision="refs/pr/N"` instead.

parent_commit (`str`, *optional*) : The OID / SHA of the parent commit, as a hexadecimal string. Shorthands (7 first characters) are also supported. If specified and `create_pr` is `False`, the commit will fail if `revision` does not point to `parent_commit`. Specifying `parent_commit` ensures the repo has not changed before committing the changes, and can be especially useful if the repo is updated / committed to concurrently. If the upload is split into several commits (large folders), `parent_commit` only applies to the first one.

allow_patterns (`list[str]` or `str`, *optional*) : If provided, only files matching at least one pattern are uploaded.

ignore_patterns (`list[str]` or `str`, *optional*) : If provided, files matching any of the patterns are not uploaded.

delete_patterns (`list[str]` or `str`, *optional*) : If provided, remote files matching any of the patterns will be deleted from the repo while committing new files. This is useful if you don't know which files have already been uploaded. Note: to avoid discrepancies the `.gitattributes` file is not deleted even if it matches the pattern.

run_as_future (`bool`, *optional*) : Whether or not to run this method in the background. Background jobs are run sequentially without blocking the main thread. Passing `run_as_future=True` will return a [Future](https://docs.python.org/3/library/concurrent.futures.html#future-objects) object. Defaults to `False`.

**Returns:** [CommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitInfo) or `Future`

Instance of [CommitInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitInfo) containing information about the newly created commit (commit hash, commit
url, pr url, commit message,...). If `run_as_future=True` is passed, returns a Future object which will
contain the result when executed.

Upload a local folder to the given repo. The upload is done through a HTTP requests, and doesn't require git or
git-lfs to be installed.

The structure of the folder will be preserved. Files with the same name already present in the repository will
be overwritten. Others will be left untouched.

Use the `allow_patterns` and `ignore_patterns` arguments to specify which files to upload. These parameters
accept either a single pattern or a list of patterns. Patterns are Standard Wildcards (globbing patterns) as
documented [here](https://tldp.org/LDP/GNU-Linux-Tools-Summary/html/x11655.htm). If both `allow_patterns` and
`ignore_patterns` are provided, both constraints apply. By default, all files from the folder are uploaded.

Use the `delete_patterns` argument to specify remote files you want to delete. Input type is the same as for
`allow_patterns` (see above). If `path_in_repo` is also provided, the patterns are matched against paths
relative to this folder. For example, `upload_folder(..., path_in_repo="experiment", delete_patterns="logs/*")`
will delete any remote file under `./experiment/logs/`. Note that the `.gitattributes` file will not be deleted
even if it matches the patterns.

Any `.git/` folder present in any subdirectory will be ignored. However, please be aware that the `.gitignore`
file is not taken into account.

When `hf_xet` is installed (the default), files are uploaded through a streamed pipeline: uploads start while
the folder is still being checked against the Hub, files are hashed while being chunked for upload (single
read pass), and large folders are automatically committed in several batches to stay below server limits
(follow-up commits get a ` (part N)` suffix on the commit message). If the upload is interrupted, re-running
the same call resumes it: already-committed files are skipped and already-uploaded data is deduplicated. When
`hf_xet` is not installed, falls back to a single commit created with [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit).

> [!TIP]
> Raises the following errors:
>
>     - [`HTTPError`](https://requests.readthedocs.io/en/latest/api/#requests.HTTPError)
>     if the HuggingFace API returned an error
>     - [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError)
>     if some parameter value is invalid

> [!WARNING]
> `upload_folder` assumes that the repo already exists on the Hub. If you get a Client error 404, please make
> sure you are authenticated, that your token has the required permissions, and that `repo_id` and `repo_type`
> are set correctly. If repo does not exist, create it first using [create_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_repo).

Example:

```python# 上传除日志文件之外的检查点文件夹
>>> 上传文件夹(
...folder_path="本地/检查点",
... path_in_repo="远程/实验/检查点",
... repo_id="用户名/我的数据集",
... repo_type="数据集",
...令牌=“my_token”，
...ignore_patterns="**/logs/*.txt",
...）

# 上传包含日志的检查点文件夹，同时从存储库中删除现有日志
# 如果您不确切知道哪些日志文件已被推送，则很有用
>>> 上传文件夹(
...folder_path="本地/检查点",
... path_in_repo="远程/实验/检查点",
... repo_id="用户名/我的数据集",
... repo_type="数据集",
...令牌=“my_token”，
...delete_patterns="**/logs/*.txt",
...）# 创建 PR 时上传 checkpoints 文件夹
>>> 上传文件夹(
...folder_path="本地/检查点",
... path_in_repo="远程/实验/检查点",
... repo_id="用户名/我的数据集",
... repo_type="数据集",
...令牌=“my_token”，
... create_pr=真，
...）
```

#### verify_repo_checksums[[huggingface_hub.HfApi.verify_repo_checksums]]

```python
verify_repo_checksums（repo_id：str，repo_type：str | None = None，修订版：str | None = None，local_dir：str | Path | None = None，cache_dir：str | Path | None = None，token：str | bool | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L4216)

**Parameters:**

repo_id (`str`) : A namespace (user or an organization) and a repo name separated by a `/`.

repo_type (`str`, *optional*) : The type of the repository from which to get the tree (`"model"`, `"dataset"` or `"space"`. Defaults to `"model"`.

revision (`str`, *optional*) : The revision of the repository from which to get the tree. Defaults to `"main"` branch.

local_dir (`str` or `Path`, *optional*) : The local directory to verify.

cache_dir (`str` or `Path`, *optional*) : The cache directory to verify.

token (Union[bool, str, None], optional) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

**Returns:** `FolderVerification`

a structured result containing the verification details.

**Raises:** [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) or [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError)

- [RepositoryNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RepositoryNotFoundError) -- 
  If repository is not found (error 404): wrong repo_id/repo_type, private but not authenticated or repo
  does not exist.
- [RevisionNotFoundError](/docs/huggingface_hub/v2.6.0/en/package_reference/utilities#huggingface_hub.errors.RevisionNotFoundError) -- 
  If revision is not found (error 404) on the repo.

Verify local files for a repo against Hub checksums.

#### wait_for_job[[huggingface_hub.HfApi.wait_for_job]]

```python
wait_for_job（job_id：str | list [str]，超时：float | None = None，poll_interval：float = 1.0，阶段：list [JobStage] | None = None，命名空间：str | None = None，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L13265)

**Parameters:**

job_id (`str` or `list[str]`) : ID of the Job, or a list of Job IDs to wait for. If a list is passed, a list of [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo) is returned (in the same order). 

timeout (`float`, *optional*) : The maximum time to wait for the Job(s) to finish, in seconds. If `None`, will wait indefinitely. 

poll_interval (`float`, *optional*) : The time to wait between each status check, in seconds. Defaults to 1s. 

stages (`list[JobStage]`, *optional*) : The stages to wait for. Defaults to the terminal stages (`"COMPLETED"`, `"CANCELED"`, `"ERROR"`, `"DELETED"`). Pass e.g. `[JobStage.RUNNING]` to wait for the Job to start running. Terminal stages always stop the wait regardless of this value. 

namespace (`str`, *optional*) : The namespace where the Job(s) are running. Defaults to the current user's namespace. 

token (`bool` or `str`, *optional*) : A valid user access token. If not provided, the locally saved token will be used, which is the recommended authentication method. Set to `False` to disable authentication. Refer to: https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo) or `list[JobInfo]`

the final Job info(s).

**Raises:** ``TimeoutError``

- ``TimeoutError`` -- 
  If at least one Job has not reached one of the target stages after `timeout` seconds.

Wait until one or more compute Jobs on Hugging Face infrastructure reach a given stage.

Each Job status is polled (with [inspect_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.inspect_job)) every `poll_interval` seconds until its stage is one
of `stages` (terminal stages by default: `"COMPLETED"`, `"CANCELED"`, `"ERROR"` or `"DELETED"`). The
final [JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo) is returned in all cases: a failed or canceled Job does **not** raise an exception —
check `job.status.stage` to act on the outcome.

Terminal stages always stop the wait, even when not listed in `stages`. This avoids waiting forever for
a stage the Job will never reach (e.g. waiting for `"RUNNING"` on a Job that fails during scheduling).
Transient errors (network errors, 408/429/5xx responses) are retried at the next poll.

Example:

```python
>>> 从 Huggingface_hub 导入 run_job, wait_for_job
>>> job = run_job(image="python:3.12", command=["python", "-c", "print('来自 HF 计算的你好！')"])
>>> wait_for_job(job_id=job.id).status.stage
“完成”
```

#### wait_for_space[[huggingface_hub.HfApi.wait_for_space]]

```python
wait_for_space（repo_id：str，超时：float | None = None，poll_interval：float = 1.0，令牌：bool | str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L9084)

**Parameters:**

repo_id (`str`) : ID of the Space to wait for. Example: `"username/my-space"`.

timeout (`float`, *optional*) : Maximum time to wait in seconds. If `None`, waits indefinitely.

poll_interval (`float`, *optional*) : Seconds between status checks. Defaults to 1s.

token (`bool` or `str`, *optional*) : A valid user access token. Defaults to the locally saved token, which is the recommended authentication method. Set to `False` to disable authentication. See https://huggingface.co/docs/huggingface_hub/quick-start#authentication.

**Returns:** [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime)

The final runtime information once the Space reaches a terminal stage.

**Raises:** ``TimeoutError``

- ``TimeoutError`` -- 
  If the Space has not reached a terminal stage after `timeout` seconds.

Wait until a Space reaches a terminal stage (not building/starting).

Polls [get_space_runtime()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_space_runtime) every `poll_interval` seconds until the Space's stage
is no longer intermediate (`BUILDING`, `RUNNING_BUILDING`, `APP_STARTING`,
`RUNNING_APP_STARTING`). Returns the final [SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime) in all cases — check
`runtime.stage` to act on the outcome (e.g. `RUNNING` vs `BUILD_ERROR`).
Transient errors (network errors, 408/429/5xx responses) are retried at the next poll.

Example:

```python
>>> 从 Huggingface_hub 导入 restart_space, wait_for_space
>>> restart_space("用户名/我的空间")>>> 运行时 = wait_for_space("用户名/我的空间")
>>> 运行时.阶段
“跑步”
```

#### whoami[[huggingface_hub.HfApi.whoami]]

```python
whoami（令牌：bool | str | None = None，缓存：bool = False）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2386)

**Parameters:**

token (`bool` or `str`, *optional*) : A valid user access token (string). Defaults to the locally saved token, which is the recommended method for authentication (see https://huggingface.co/docs/huggingface_hub/quick-start#authentication). To disable authentication, pass `False`.

cache (`bool`, *optional*) : Whether to cache the result of the `whoami` call for subsequent calls. If an error occurs during the first call, it won't be cached. Defaults to `False`.

Call HF API to know "whoami".

If passing `cache=True`, the result will be cached for subsequent calls for the duration of the Python process. This is useful if you plan to call
`whoami` multiple times as this endpoint is heavily rate-limited for security reasons.

## API Dataclasses

### AccessRequest[[huggingface_hub.hf_api.AccessRequest]]

#### huggingface_hub.hf_api.AccessRequest[[huggingface_hub.hf_api.AccessRequest]]

```python
Huggingface_hub.hf_api.AccessRequest（用户名：str | None，request_id：str，全名：str | None，电子邮件：str | None，时间戳：日期时间，状态：文字['待处理'，'接受'，'拒绝']，字段：dict [str，Any] | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L473)

**Parameters:**

username (`str`, *optional*) : Username of the user who requested access. `None` if the repo is configured to not share usernames of requesters. In that case, use `request_id` to accept, reject or cancel the request.

request_id (`str`) : Id of the access request. Always set, even if the username is not shared.

fullname (`str`, *optional*) : Fullname of the user who requested access. `None` if the repo is configured to not share usernames of requesters.

email (`str`, *optional*) : Email of the user who requested access. `None` if the user was granted access manually or if the repo is configured to not share emails of requesters.

timestamp (`datetime`) : Timestamp of the request.

status (`Literal["pending", "accepted", "rejected"]`) : Status of the request. Can be one of `["pending", "accepted", "rejected"]`.

fields (`dict[str, Any]`, *optional*) : Additional fields filled by the user in the gate form.

Data structure containing information about a user access request.

### BucketFile[[huggingface_hub.BucketFile]]

#### huggingface_hub.BucketFile[[huggingface_hub.BucketFile]]

```python
Huggingface_hub.BucketFile(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_buckets.py#L197)

Contains information about a file in a bucket on the Hub. This object is returned by [list_bucket_tree()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_bucket_tree).

Similar to [RepoFile](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.RepoFile) but for files in buckets.

### BucketFileMetadata[[huggingface_hub.BucketFileMetadata]]

#### huggingface_hub.BucketFileMetadata[[huggingface_hub.BucketFileMetadata]]

```python
Huggingface_hub.BucketFileMetadata（大小：int，xet_file_data：XetFileData）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_buckets.py#L140)

**Parameters:**

size (`int`) : Size of the file in bytes.

xet_file_data (`XetFileData`) : Xet information for the file (hash and refresh route).

Data structure containing information about a file in a bucket.

Returned by [get_bucket_file_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_bucket_file_metadata).

### BucketInfo[[huggingface_hub.BucketInfo]]

#### huggingface_hub.BucketInfo[[huggingface_hub.BucketInfo]]

```python
Huggingface_hub.BucketInfo(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_buckets.py#L65)

**Parameters:**

id (`str`) : ID of the bucket.

private (`bool`) : Is the bucket private.

created_at (`datetime`) : Date of creation of the bucket on the Hub.

size (`int`) : Size of the bucket in bytes.

total_files (`int`) : Total number of files in the bucket.

Contains information about a bucket on the Hub. This object is returned by [bucket_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.bucket_info) and [list_buckets()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_buckets).

### BucketUrl[[huggingface_hub.BucketUrl]]

#### huggingface_hub.BucketUrl[[huggingface_hub.BucketUrl]]

```python
Huggingface_hub.BucketUrl(url: str, 端点: str = '')
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_buckets.py#L157)

**Parameters:**

url (`str`) : String value of the bucket url.

endpoint (`str`, *optional*) : Endpoint of the Hub. Defaults to <https://huggingface.co>.

Describes a bucket URL on the Hub.

`BucketUrl` is returned by [create_bucket()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_bucket). At initialization, the URL is parsed to populate properties:
- endpoint (`str`)
- namespace (`str`)
- bucket_id (`str`)
- url (`str`)
- uri (`HfUri`)

### DatasetLeaderboardEntry[[huggingface_hub.DatasetLeaderboardEntry]]

#### huggingface_hub.DatasetLeaderboardEntry[[huggingface_hub.DatasetLeaderboardEntry]]

```python
Huggingface_hub.DatasetLeaderboardEntry(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2108)

**Parameters:**

rank (`int`) : Rank of the model on the leaderboard (1-indexed).

model_id (`str`) : ID of the model (e.g. `"meta-llama/Llama-3-8b"`).

value (`float`) : Evaluation score value.

filename (`str`) : Name of the result file containing the evaluation data.

verified (`bool`) : Whether the result has been verified.

source (`dict[str, Any]`, *optional*) : Information about the source of the evaluation result. Contains keys like `"url"`, `"name"`, and `"isExternal"`. Not all entries have a source.

author (`User` or `Organization`) : The model author, parsed based on the `"type"` field in the API response.

pull_request (`int`, *optional*) : Pull request number associated with the leaderboard entry, if any.

notes (`str`, *optional*) : Notes associated with the leaderboard entry, if any.

Contains information about a single entry in a dataset leaderboard on the Hub.

A leaderboard ranks models based on their evaluation scores on a given benchmark dataset.
This object is returned by [get_dataset_leaderboard()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_dataset_leaderboard). To get evaluation results for a
specific model across benchmarks, see `ModelInfo.eval_results` (via [model_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.model_info) with
`expand=["evalResults"]`) and [EvalResultEntry](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.EvalResultEntry).

### EvalResultEntry[[huggingface_hub.EvalResultEntry]]

#### huggingface_hub.EvalResultEntry[[huggingface_hub.EvalResultEntry]]

```python
Huggingface_hub.EvalResultEntry（dataset_id：str，task_id：str，值：typing.Any，dataset_revision：str | None = None，verify_token：str | None = None，日期：str | None = None，source_url：str | None = None，source_name：str | None = None，source_user：str | None = None，source_org：str | None = None，注释：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_eval_results.py#L17)

**Parameters:**

dataset_id (`str`) : Benchmark dataset ID from the Hub. Example: "cais/hle", "Idavidrein/gpqa".

task_id (`str`) : Task identifier within the benchmark. Example: "gpqa_diamond".

value (`Any`) : The metric value. Example: 20.90.

dataset_revision (`str`, *optional*) : Git SHA of the benchmark dataset.

verify_token (`str`, *optional*) : A signature that can be used to prove that evaluation is provably auditable and reproducible.

date (`str`, *optional*) : When the evaluation was run (ISO-8601 datetime). Defaults to git commit time.

source_url (`str`, *optional*) : Link to the evaluation source (e.g., https://huggingface.co/spaces/SaylorTwift/smollm3-mmlu-pro). Required if `source_name`, `source_user`, or `source_org` is provided.

source_name (`str`, *optional*) : Display name for the source. Example: "Eval Logs".

source_user (`str`, *optional*) : HF user name for attribution. Example: "celinah".

source_org (`str`, *optional*) : HF org name for attribution. Example: "cais".

notes (`str`, *optional*) : Details about the evaluation setup. Example: "tools", "no-tools", "chain-of-thought".

Evaluation result entry for the `.eval_results/*.yaml` format.

Represents evaluation scores stored in model repos that automatically appear on
the model page and the benchmark dataset's leaderboard.

For the legacy `model-index` format in `README.md`, use [EvalResult](/docs/huggingface_hub/v2.6.0/en/package_reference/cards#huggingface_hub.EvalResult) instead.

See https://huggingface.co/docs/hub/eval-results for more details.

Example:
```python
>>> 从 Huggingface_hub 导入 EvalResultEntry
>>> # 仅包含必填字段的最小示例
>>> 结果 = EvalResultEntry(... dataset_id="Idavidrein/gpqa",
...task_id="gpqa_diamond",
...值=0.412，
...）
>>> # 包含所有字段的完整示例
>>> 结果 = EvalResultEntry(
... dataset_id="cais/hle",
...task_id=“默认”，
...值=20.90，
... dataset_revision =“5503434ddd753f426f4b38109466949a1217c2bb”，
... verify_token =“已编辑”，
...日期=“2025-01-15T10:30:00Z”，
... source_url="https://huggingface.co/datasets/cais/hle",
... source_name="CAIS HLE",
... source_org="cais",
...注释=“无工具”，
...）```

### SyncOperation[[huggingface_hub.SyncOperation]]

#### huggingface_hub.SyncOperation[[huggingface_hub.SyncOperation]]

```python
Huggingface_hub.SyncOperation（操作：typing.Literal['上传'、'下载'、'删除'、'跳过']，路径：str，大小：int | None = None，原因：str = ''，local_mtime：str | None = None，remote_mtime：str | None = None，bucket_file：huggingface_hub._buckets.BucketFile | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_buckets.py#L289)

Represents a sync operation to be performed.

### SyncPlan[[huggingface_hub.SyncPlan]]

#### huggingface_hub.SyncPlan[[huggingface_hub.SyncPlan]]

```python
Huggingface_hub.SyncPlan（源：str，目标：str，时间戳：str，操作：列表[huggingface_hub._buckets.SyncOperation] = <factory>）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_buckets.py#L302)

Represents a complete sync plan.

### CommitInfo[[huggingface_hub.CommitInfo]]

#### huggingface_hub.CommitInfo[[huggingface_hub.CommitInfo]]

```python
Huggingface_hub.CommitInfo(commit_url: str, *args, **kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L390)

**Parameters:**

commit_url (`str`) : Url where to find the commit. 

commit_message (`str`) : The summary (first line) of the commit that has been created. 

commit_description (`str`) : Description of the commit that has been created. Can be empty. 

oid (`str`) : Commit hash id. Example: `"91c54ad1727ee830252e457677f467be0bfd8a57"`. 

pr_url (`str`, *optional*) : Url to the PR that has been created, if any. Populated when `create_pr=True` is passed. 

pr_revision (`str`, *optional*) : Revision of the PR that has been created, if any. Populated when `create_pr=True` is passed. Example: `"refs/pr/1"`. 

pr_num (`int`, *optional*) : Number of the PR discussion that has been created, if any. Populated when `create_pr=True` is passed. Can be passed as `discussion_num` in [get_discussion_details()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_discussion_details). Example: `1`. 

repo_url (`RepoUrl`) : Repo URL of the commit containing info like repo_id, repo_type, etc.

Data structure containing information about a newly created commit.

Returned by any method that creates a commit on the Hub: [create_commit()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_commit), [upload_file()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_file), [upload_folder()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.upload_folder),
[delete_file()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_file), [delete_folder()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_folder). It inherits from `str` for backward compatibility but using methods specific
to `str` is deprecated.

### CreditBalance[[huggingface_hub.CreditBalance]]

#### huggingface_hub.CreditBalance[[huggingface_hub.CreditBalance]]

```python
Huggingface_hub.CreditBalance(**kwargs: 任意)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1623)

**Parameters:**

type (`str`) : Type of credits: `"included"` (e.g. monthly credits of a PRO subscription), `"purchased"` or `"granted"`.

balance_usd (`float`) : Remaining credits, in USD.

name (`str`, *optional*) : Name of the balance, if any.

expires_at (`datetime`, *optional*) : Expiration date of the credits, if any.

Contains information about one credit balance of a user or an organization.

Part of [CreditsInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CreditsInfo).

### CreditsInfo[[huggingface_hub.CreditsInfo]]

#### huggingface_hub.CreditsInfo[[huggingface_hub.CreditsInfo]]

```python
Huggingface_hub.CreditsInfo(**kwargs: 任意)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1653)

**Parameters:**

balance_usd (`float`) : Total remaining credits, in USD.

billing_mode (`str`) : Billing mode of the account: `"prepaid"` or `"postpaid"`.

balances (`list[CreditBalance]`) : Detail of the credit balances.

Contains information about the credits of a user or an organization.

Returned by [HfApi.get_credits()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_credits).

### CreditsPurchaseLink[[huggingface_hub.CreditsPurchaseLink]]

#### huggingface_hub.CreditsPurchaseLink[[huggingface_hub.CreditsPurchaseLink]]

```python
Huggingface_hub.CreditsPurchaseLink(**kwargs: 任意)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1679)

**Parameters:**

url (`str`) : URL to open in a browser to confirm the purchase. Nothing is charged until the purchase is confirmed.

Contains a link to purchase credits.

Returned by [HfApi.create_credits_purchase_link()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_credits_purchase_link).

### DatasetInfo[[huggingface_hub.DatasetInfo]]

#### huggingface_hub.DatasetInfo[[huggingface_hub.DatasetInfo]]

```python
Huggingface_hub.DatasetInfo(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1041)

**Parameters:**

id (`str`) : ID of dataset.

author (`str`) : Author of the dataset.

card_data (`DatasetCardData`, *optional*) : Dataset Card Metadata  as a [huggingface_hub.repocard_data.DatasetCardData](/docs/huggingface_hub/v2.6.0/en/package_reference/cards#huggingface_hub.DatasetCardData) object.

citation (`str`, *optional*) : Citation information for the dataset.

created_at (`datetime`, *optional*) : Date of creation of the repo on the Hub. Note that the lowest value is `2022-03-02T23:29:04.000Z`, corresponding to the date when we began to store creation dates.

description (`str`, *optional*) : Description of the dataset.

disabled (`bool`, *optional*) : Is the repo disabled.

downloads (`int`) : Number of downloads of the dataset over the last 30 days.

downloads_all_time (`int`) : Cumulated number of downloads of the dataset since its creation.

gated (`Literal["auto", "manual", False]`, *optional*) : Is the repo gated. If so, whether there is manual or automatic approval.

last_modified (`datetime`, *optional*) : Date of last commit to the repo.

likes (`int`) : Number of likes of the dataset.

main_size (`int`, *optional*) : Size in bytes of the main branch of the dataset.

paperswithcode_id (`str`, *optional*) : Papers with code ID of the dataset.

private (`bool`) : Is the repo private.

resource_group (`dict`, *optional*) : Resource group information for the dataset.

sha (`str`) : Repo SHA at this particular revision.

siblings (`list[RepoSibling]`) : List of [huggingface_hub.hf_api.RepoSibling](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.hf_api.RepoSibling) objects that constitute the dataset.

tags (`list[str]`) : List of tags of the dataset.

trending_score (`int`, *optional*) : Trending score of the dataset.

used_storage (`int`, *optional*) : Size in bytes of the dataset on the Hub.

Contains information about a dataset on the Hub. This object is returned by [dataset_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.dataset_info) and [list_datasets()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_datasets).

> [!TIP]
> Most attributes of this class are optional. This is because the data returned by the Hub depends on the query made.
> In general, the more specific the query, the more information is returned. On the contrary, when listing datasets
> using [list_datasets()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_datasets) only a subset of the attributes are returned.

### DryRunFileInfo[[huggingface_hub.DryRunFileInfo]]

#### huggingface_hub.DryRunFileInfo[[huggingface_hub.DryRunFileInfo]]

```python
Huggingface_hub.DryRunFileInfo(commit_hash: str, file_size: int | None, 文件名: str, local_path: str, is_cached: bool, will_download: bool)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/file_download.py#L183)

**Parameters:**

commit_hash (`str`) : The commit_hash related to the file.

file_size (`int`, *optional*) : Size of the file, if known. In case of an LFS file, contains the size of the actual LFS file, not the pointer.

filename (`str`) : Name of the file in the repo.

is_cached (`bool`) : Whether the file is already cached locally.

will_download (`bool`) : Whether the file will be downloaded if `hf_hub_download` is called with `dry_run=False`. In practice, will_download is `True` if the file is not cached or if `force_download=True`.

Information returned when performing a dry run of a file download.

Returned by [hf_hub_download()](/docs/huggingface_hub/v2.6.0/en/package_reference/file_download#huggingface_hub.hf_hub_download) when `dry_run=True`.

### DuplicatedRepoUrl[[huggingface_hub.DuplicatedRepoUrl]]

#### huggingface_hub.DuplicatedRepoUrl[[huggingface_hub.DuplicatedRepoUrl]]

```python
Huggingface_hub.DuplicatedRepoUrl（url：任意，端点：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L622)

**Parameters:**

files_copy_pending (`bool`) : `True` if the LFS/Xet files of the new repo are still being copied in the background. Until the copy is complete, downloading these files may fail.

[RepoUrl](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.RepoUrl) returned by [duplicate_repo()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.duplicate_repo).

### GitRefInfo[[huggingface_hub.GitRefInfo]]

#### huggingface_hub.GitRefInfo[[huggingface_hub.GitRefInfo]]

```python
Huggingface_hub.GitRefInfo（名称：str，参考：str，target_commit：str）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1476)

**Parameters:**

name (`str`) : Name of the reference (e.g. tag name or branch name).

ref (`str`) : Full git ref on the Hub (e.g. `"refs/heads/main"` or `"refs/tags/v1.0"`).

target_commit (`str`) : OID of the target commit for the ref (e.g. `"e7da7f221d5bf496a48136c0cd264e630fe9fcc8"`)

Contains information about a git reference for a repo on the Hub.

### GitCommitInfo[[huggingface_hub.GitCommitInfo]]

#### huggingface_hub.GitCommitInfo[[huggingface_hub.GitCommitInfo]]

```pythonHuggingface_hub.GitCommitInfo（commit_id：str，作者：list [str]，created_at：日期时间，标题：str，消息：str，formatted_title：str | None，formatted_message：str | None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1521)

**Parameters:**

commit_id (`str`) : OID of the commit (e.g. `"e7da7f221d5bf496a48136c0cd264e630fe9fcc8"`)

authors (`list[str]`) : List of authors of the commit.

created_at (`datetime`) : Datetime when the commit was created.

title (`str`) : Title of the commit. This is a free-text value entered by the authors.

message (`str`) : Description of the commit. This is a free-text value entered by the authors.

formatted_title (`str`) : Title of the commit formatted as HTML. Only returned if `formatted=True` is set.

formatted_message (`str`) : Description of the commit formatted as HTML. Only returned if `formatted=True` is set.

Contains information about a git commit for a repo on the Hub. Check out [list_repo_commits()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_commits) for more details.

### GitRefs[[huggingface_hub.GitRefs]]

#### huggingface_hub.GitRefs[[huggingface_hub.GitRefs]]

```python
Huggingface_hub.GitRefs（分支：列表[GitRefInfo]，转换：列表[GitRefInfo]，标签：列表[GitRefInfo]，pull_requests：列表[GitRefInfo] | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1495)

**Parameters:**

branches (`list[GitRefInfo]`) : A list of [GitRefInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.GitRefInfo) containing information about branches on the repo.

converts (`list[GitRefInfo]`) : A list of [GitRefInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.GitRefInfo) containing information about "convert" refs on the repo. Converts are refs used (internally) to push preprocessed data in Dataset repos.

tags (`list[GitRefInfo]`) : A list of [GitRefInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.GitRefInfo) containing information about tags on the repo.

pull_requests (`list[GitRefInfo]`, *optional*) : A list of [GitRefInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.GitRefInfo) containing information about pull requests on the repo. Only returned if `include_prs=True` is set.

Contains information about all git references for a repo on the Hub.

Object is returned by [list_repo_refs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_refs).

### InferenceProviderMapping[[huggingface_hub.hf_api.InferenceProviderMapping]]

#### huggingface_hub.hf_api.InferenceProviderMapping[[huggingface_hub.hf_api.InferenceProviderMapping]]

```python
Huggingface_hub.hf_api.InferenceProviderMapping(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L801)

### KernelInfo[[huggingface_hub.KernelInfo]]

#### huggingface_hub.KernelInfo[[huggingface_hub.KernelInfo]]

```蟒蛇
Huggingface_hub.KernelInfo(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1317)

**Parameters:**

id (`str`) : ID of the kernel repo.

author (`str`, *optional*) : Author of the kernel repo.

downloads (`int`, *optional*) : Number of downloads of the kernel repo over the last 30 days.

gated (`Literal["auto", "manual", False]`, *optional*) : Is the repo gated. If so, whether there is manual or automatic approval.

last_modified (`datetime`, *optional*) : Date of last commit to the repo.

likes (`int`, *optional*) : Number of likes of the kernel repo.

private (`bool`, *optional*) : Is the repo private.

sha (`str`, *optional*) : Repo SHA at this particular revision.

Contains information about a kernel repo on the Hub. This object is returned by [kernel_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.kernel_info).

### LFSFileInfo[[huggingface_hub.hf_api.LFSFileInfo]]

#### huggingface_hub.hf_api.LFSFileInfo[[huggingface_hub.hf_api.LFSFileInfo]]

```python
Huggingface_hub.hf_api.LFSFileInfo(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L2047)

**Parameters:**

file_oid (`str`) : SHA-256 object ID of the file. This is the identifier to pass when permanently deleting the file.

filename (`str`) : Possible filename for the LFS object. See the note above for more information.

oid (`str`) : OID of the LFS object.

pushed_at (`datetime`) : Date the LFS object was pushed to the repo.

ref (`str`, *optional*) : Ref where the LFS object has been pushed (if any).

size (`int`) : Size of the LFS object.

Contains information about a file stored as LFS on a repo on the Hub.

Used in the context of listing and permanently deleting LFS files from a repo to free-up space.
See [list_lfs_files()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_lfs_files) and [permanently_delete_lfs_files()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.permanently_delete_lfs_files) for more details.

Git LFS files are tracked using SHA-256 object IDs, rather than file paths, to optimize performance
This approach is necessary because a single object can be referenced by multiple paths across different commits,
making it impractical to search and resolve these connections. Check out [our documentation](https://huggingface.co/docs/hub/storage-limits#advanced-track-lfs-file-references)
to learn how to know which filename(s) is(are) associated with each SHA.

Example:
```py
>>> 从 Huggingface_hub 导入 HfApi
>>> api = HfApi()
>>> lfs_files = api.list_lfs_files("用户名/my-cool-repo")

# 根据`filename`、`pushed_at`、`ref`或`size`的组合过滤要删除的文件。
# 例如仅选择“checkpoints”文件夹中的 LFS 文件
>>> lfs_files_to_delete = (lfs_file for lfs_files in lfs_files if lfs_file.filename.startswith("checkpoints/"))# 永久删除LFS文件
>>> api.permanently_delete_lfs_files("用户名/my-cool-repo", lfs_files_to_delete)
```

### ModelInfo[[huggingface_hub.ModelInfo]]

#### huggingface_hub.ModelInfo[[huggingface_hub.ModelInfo]]

```python
Huggingface_hub.ModelInfo(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L826)

**Parameters:**

id (`str`) : ID of model.

author (`str`, *optional*) : Author of the model.

base_models (`list[str]`, *optional*) : List of base models this model is derived from.

card_data (`ModelCardData`, *optional*) : Model Card Metadata  as a [huggingface_hub.repocard_data.ModelCardData](/docs/huggingface_hub/v2.6.0/en/package_reference/cards#huggingface_hub.ModelCardData) object.

children_model_count (`int`, *optional*) : Number of children models derived from this model.

config (`dict`, *optional*) : Model configuration.

created_at (`datetime`, *optional*) : Date of creation of the repo on the Hub. Note that the lowest value is `2022-03-02T23:29:04.000Z`, corresponding to the date when we began to store creation dates.

disabled (`bool`, *optional*) : Is the repo disabled.

downloads (`int`) : Number of downloads of the model over the last 30 days.

downloads_all_time (`int`) : Cumulated number of downloads of the model since its creation.

eval_results (`list[EvalResultEntry]`, *optional*) : Model's evaluation results.

gated (`Literal["auto", "manual", False]`, *optional*) : Is the repo gated. If so, whether there is manual or automatic approval.

gguf (`dict`, *optional*) : GGUF information of the model.

inference (`Literal["warm"]`, *optional*) : Status of the model on Inference Providers. Warm if the model is served by at least one provider.

inference_provider_mapping (`list[InferenceProviderMapping]`, *optional*) : A list of `InferenceProviderMapping` ordered after the user's provider order.

last_modified (`datetime`, *optional*) : Date of last commit to the repo.

library_name (`str`, *optional*) : Library associated with the model.

likes (`int`) : Number of likes of the model.

mask_token (`str`, *optional*) : Mask token used by the model.

model_index (`dict`, *optional*) : Model index for evaluation.

pipeline_tag (`str`, *optional*) : Pipeline tag associated with the model.

private (`bool`) : Is the repo private.

resource_group (`dict`, *optional*) : Resource group information for the model.

safetensors (`SafeTensorsInfo`, *optional*) : Model's safetensors information.

security_repo_status (`dict`, *optional*) : Model's security scan status.

sha (`str`, *optional*) : Repo SHA at this particular revision.

siblings (`list[RepoSibling]`) : List of [huggingface_hub.hf_api.RepoSibling](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.hf_api.RepoSibling) objects that constitute the model.

spaces (`list[str]`, *optional*) : List of spaces using the model.

tags (`list[str]`) : List of tags of the model. Compared to `card_data.tags`, contains extra tags computed by the Hub (e.g. supported libraries, model's arXiv).

transformers_info (`TransformersInfo`, *optional*) : Transformers-specific info (auto class, processor, etc.) associated with the model.

trending_score (`int`, *optional*) : Trending score of the model.

used_storage (`int`, *optional*) : Size in bytes of the model on the Hub.

widget_data (`Any`, *optional*) : Widget data associated with the model.

Contains information about a model on the Hub. This object is returned by [model_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.model_info) and [list_models()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_models).

> [!TIP]
> Most attributes of this class are optional. This is because the data returned by the Hub depends on the query made.
> In general, the more specific the query, the more information is returned. On the contrary, when listing models
> using [list_models()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_models) only a subset of the attributes are returned.

### RepoSibling[[huggingface_hub.hf_api.RepoSibling]]

#### huggingface_hub.hf_api.RepoSibling[[huggingface_hub.hf_api.RepoSibling]]

```python
Huggingface_hub.hf_api.RepoSibling（rfilename：str，大小：int | None = None，blob_id：str | None = None，lfs：BlobLfsInfo | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L676)

**Parameters:**

rfilename (str) : file name, relative to the repo root.

size (`int`, *optional*) : The file's size, in bytes. This attribute is defined when `files_metadata` argument of [repo_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.repo_info) is set to `True`. It's `None` otherwise.

blob_id (`str`, *optional*) : The file's git OID. This attribute is defined when `files_metadata` argument of [repo_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.repo_info) is set to `True`. It's `None` otherwise.

lfs (`BlobLfsInfo`, *optional*) : The file's LFS metadata. This attribute is defined when`files_metadata` argument of [repo_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.repo_info) is set to `True` and the file is stored with Git LFS. It's `None` otherwise.

Contains basic information about a repo file inside a repo on the Hub.

> [!TIP]
> All attributes of this class are optional except `rfilename`. This is because only the file names are returned when
> listing repositories on the Hub (with [list_models()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_models), [list_datasets()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_datasets) or [list_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_spaces)). If you need more
> information like file size, blob id or lfs details, you must request them specifically from one repo at a time
> (using [model_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.model_info), [dataset_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.dataset_info) or [space_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.space_info)) as it adds more constraints on the backend server to
> retrieve these.

### RepoFile[[huggingface_hub.RepoFile]]

#### huggingface_hub.RepoFile[[huggingface_hub.RepoFile]]

```python
Huggingface_hub.RepoFile(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L708)

**Parameters:**

path (str) : file path relative to the repo root.

size (`int`) : The file's size, in bytes.

blob_id (`str`) : The file's git OID.

lfs (`BlobLfsInfo`, *optional*) : The file's LFS metadata.

xet_hash (`str`, *optional*) : The file's Xet hash.

last_commit (`LastCommitInfo`, *optional*) : The file's last commit metadata. Only defined if [list_repo_tree()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_tree) and [get_paths_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_paths_info) are called with `expand=True`.

security (`BlobSecurityInfo`, *optional*) : The file's security scan metadata. Only defined if [list_repo_tree()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_repo_tree) and [get_paths_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_paths_info) are called with `expand=True`.

Contains information about a file on the Hub.

### RepoUrl[[huggingface_hub.RepoUrl]]

#### huggingface_hub.RepoUrl[[huggingface_hub.RepoUrl]]

```python
Huggingface_hub.RepoUrl（url：任意，端点：str | None = None）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L555)

**Parameters:**

url (`Any`) : String value of the repo url.

endpoint (`str`, *optional*) : Endpoint of the Hub. Defaults to <https://huggingface.co>.

**Raises:** `HfUriError`

- `HfUriError` -- 
  If the URL cannot be parsed (e.g. canonical single-segment repo, or unknown `repo_type`).

Subclass of `str` describing a repo URL on the Hub.

`RepoUrl` is returned by `HfApi.create_repo`. It inherits from `str` for backward
compatibility. At initialization, the URL is parsed to populate properties:
- endpoint (`str`)
- namespace (`str`)
- repo_name (`str`)
- repo_id (`str`)
- repo_type (`Literal["model", "dataset", "space"]`)
- url (`str`)

Example:
```py
>>> RepoUrl('https://huggingface.co/openai-community/gpt2')
RepoUrl('https://huggingface.co/openai-community/gpt2', 端点='https://huggingface.co', repo_type='model', repo_id='openai-community/gpt2')

>>> RepoUrl('https://hub-ci.huggingface.co/datasets/dummy_user/dummy_dataset', 端点='https://hub-ci.huggingface.co')
RepoUrl('https://hub-ci.huggingface.co/datasets/dummy_user/dummy_dataset',端点='https://hub-ci.huggingface.co',repo_type='数据集',repo_id='dummy_user/dummy_dataset')

>>> RepoUrl('hf://datasets/my-user/my-dataset')
RepoUrl('hf://datasets/my-user/my-dataset',端点='https://huggingface.co',repo_type='数据集',repo_id='my-user/my-dataset')>>> HfApi().create_repo("dummy_model")
RepoUrl('https://huggingface.co/Wauplin/dummy_model', 端点='https://huggingface.co', repo_type='model', repo_id='Wauplin/dummy_model')
```

### ResourceGroup[[huggingface_hub.ResourceGroup]]

#### huggingface_hub.ResourceGroup[[huggingface_hub.ResourceGroup]]

```python
Huggingface_hub.ResourceGroup(**kwargs: 任意)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1697)

**Parameters:**

id (`str`) : ID of the resource group, as a 24-character hexadecimal string.

name (`str`) : Name of the resource group.

description (`str`, *optional*) : Description of the resource group.

auto_join (`dict`, *optional*) : Auto-join setting of the group, e.g. `{"enabled": True, "role": "read", "scope": "all"}`.

spend_limits (`dict[str, int]`) : Spend limits of the group, in cents, keyed by `"total"`, `"inferenceProviders"`, `"spaces"`, `"jobs"` and `"endpoints"`. Missing keys have no limit.

users (`list[dict]`) : Members of the group, with their role.

resources (`list[dict]`) : Items assigned to the group (repos, collections, blog posts, jobs).

Contains information about a resource group of an organization.

See the [Hub documentation](https://huggingface.co/docs/hub/security-resource-groups) for more details.

Returned by [list_resource_groups()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_resource_groups), [get_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_resource_group), [create_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_resource_group) and
[update_resource_group()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_resource_group).

### SafetensorsRepoMetadata[[huggingface_hub.utils.SafetensorsRepoMetadata]]

#### huggingface_hub.utils.SafetensorsRepoMetadata[[huggingface_hub.utils.SafetensorsRepoMetadata]]

```python
Huggingface_hub.utils.SafetensorsRepoMetadata（元数据：dict | None，分片：bool，weight_map：dict [str，str]，files_metadata：dict [str，huggingface_hub.utils._safetensors.SafetensorsFileMetadata]）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/utils/_safetensors.py#L74)

**Parameters:**

metadata (`dict`, *optional*) : The metadata contained in the 'model.safetensors.index.json' file, if it exists. Only populated for sharded models.

sharded (`bool`) : Whether the repo contains a sharded model or not.

weight_map (`dict[str, str]`) : A map of all weights. Keys are tensor names and values are filenames of the files containing the tensors.

files_metadata (`dict[str, SafetensorsFileMetadata]`) : A map of all files metadata. Keys are filenames and values are the metadata of the corresponding file, as a `SafetensorsFileMetadata` object.

parameter_count (`dict[str, int]`) : A map of the number of parameters per data type. Keys are data types and values are the number of parameters of that data type.

Metadata for a Safetensors repo.

A repo is considered to be a Safetensors repo if it contains either a 'model.safetensors' weight file (non-shared
model) or a 'model.safetensors.index.json' index file (sharded model) at its root.

This class is returned by [get_safetensors_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_safetensors_metadata).

For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

### SafetensorsFileMetadata[[huggingface_hub.utils.SafetensorsFileMetadata]]

#### huggingface_hub.utils.SafetensorsFileMetadata[[huggingface_hub.utils.SafetensorsFileMetadata]]

```python
Huggingface_hub.utils.SafetensorsFileMetadata（元数据：dict[str，str]，张量：dict[str，huggingface_hub.utils._safetensors.TensorInfo]）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/utils/_safetensors.py#L44)

**Parameters:**

metadata (`dict`) : The metadata contained in the file.

tensors (`dict[str, TensorInfo]`) : A map of all tensors. Keys are tensor names and values are information about the corresponding tensor, as a `TensorInfo` object.

parameter_count (`dict[str, int]`) : A map of the number of parameters per data type. Keys are data types and values are the number of parameters of that data type.

Metadata for a Safetensors file hosted on the Hub.

This class is returned by [parse_safetensors_file_metadata()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.parse_safetensors_file_metadata).

For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

### SpaceInfo[[huggingface_hub.SpaceInfo]]

#### huggingface_hub.SpaceInfo[[huggingface_hub.SpaceInfo]]

```python
Huggingface_hub.SpaceInfo(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1175)

**Parameters:**

id (`str`) : ID of the Space.

author (`str`, *optional*) : Author of the Space.

card_data (`SpaceCardData`, *optional*) : Space Card Metadata  as a [huggingface_hub.repocard_data.SpaceCardData](/docs/huggingface_hub/v2.6.0/en/package_reference/cards#huggingface_hub.SpaceCardData) object.

created_at (`datetime`, *optional*) : Date of creation of the repo on the Hub. Note that the lowest value is `2022-03-02T23:29:04.000Z`, corresponding to the date when we began to store creation dates.

datasets (`list[str]`, *optional*) : List of datasets used by the Space.

disabled (`bool`, *optional*) : Is the Space disabled.

gated (`Literal["auto", "manual", False]`, *optional*) : Is the repo gated. If so, whether there is manual or automatic approval.

host (`str`, *optional*) : Host URL of the Space.

last_modified (`datetime`, *optional*) : Date of last commit to the repo.

likes (`int`) : Number of likes of the Space.

models (`list[str]`, *optional*) : List of models used by the Space.

private (`bool`) : Is the repo private.

region (`Literal["us", "eu"]`, *optional*) : Cloud region in which the Space is stored.

resource_group (`dict`, *optional*) : Resource group information for the Space.

runtime (`SpaceRuntime`, *optional*) : Space runtime information as a [huggingface_hub.hf_api.SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime) object.

sdk (`str`, *optional*) : SDK used by the Space.

sha (`str`, *optional*) : Repo SHA at this particular revision.

siblings (`list[RepoSibling]`) : List of [huggingface_hub.hf_api.RepoSibling](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.hf_api.RepoSibling) objects that constitute the Space.

subdomain (`str`, *optional*) : Subdomain of the Space.

tags (`list[str]`) : List of tags of the Space.

trending_score (`int`, *optional*) : Trending score of the Space.

used_storage (`int`, *optional*) : Size in bytes of the Space on the Hub.

visibility (`Literal["public", "private", "protected"]`, *optional*) : Visibility of the Space. Unlike `private`, this tells apart private and protected Spaces. Only available for Spaces (not models, datasets or buckets).

Contains information about a Space on the Hub. This object is returned by [space_info()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.space_info) and [list_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_spaces).

> [!TIP]
> Most attributes of this class are optional. This is because the data returned by the Hub depends on the query made.
> In general, the more specific the query, the more information is returned. On the contrary, when listing spaces
> using [list_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_spaces) only a subset of the attributes are returned.

### SpaceSearchResult[[huggingface_hub.SpaceSearchResult]]

#### huggingface_hub.SpaceSearchResult[[huggingface_hub.SpaceSearchResult]]

```python
Huggingface_hub.SpaceSearchResult（数据：字典）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_space_api.py#L309)

**Parameters:**

id (`str`) : ID of the Space (e.g. `"username/repo-name"`).

author (`str`) : Author of the Space.

title (`str`) : Display title of the Space.

emoji (`str` or `None`) : Emoji icon of the Space.

sdk (`str` or `None`) : SDK used by the Space (e.g. `"gradio"`, `"docker"`, `"static"`).

likes (`int`) : Number of likes.

private (`bool`) : Whether the Space is private.

tags (`list[str]` or `None`) : List of tags.

runtime ([SpaceRuntime](/docs/huggingface_hub/v2.6.0/en/package_reference/space_runtime#huggingface_hub.SpaceRuntime) or `None`) : Runtime information (stage, hardware, etc.).

ai_short_description (`str` or `None`) : AI-generated short description.

ai_category (`str` or `None`) : AI-generated category (e.g. `"Image Generation"`).

semantic_relevancy_score (`float` or `None`) : Semantic relevancy score (0-1) relative to the search query.

trending_score (`int` or `None`) : Trending score.

A single result from the Spaces semantic search API.

Returned by [HfApi.search_spaces()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.search_spaces).

### TensorInfo[[huggingface_hub.utils.TensorInfo]]

#### huggingface_hub.utils.TensorInfo[[huggingface_hub.utils.TensorInfo]]

```python
Huggingface_hub.utils.TensorInfo(dtype: Typing.Literal['F64', 'F32', 'F16', 'BF16', 'I64', 'I32', 'I16', 'I8', 'U8', 'U3', 'BOOL'], 形状: list[int], data_offsets: tuple[int,整数]）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/utils/_safetensors.py#L14)

**Parameters:**

dtype (`str`) : The data type of the tensor ("F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U8", "U3", "BOOL").

shape (`list[int]`) : The shape of the tensor.

data_offsets (`tuple[int, int]`) : The offsets of the data in the file as a tuple `[BEGIN, END]`.

parameter_count (`int`) : The number of parameters in the tensor.

Information about a tensor.

For more details regarding the safetensors format, check out https://huggingface.co/docs/safetensors/index#format.

### User[[huggingface_hub.User]]

#### huggingface_hub.User[[huggingface_hub.User]]

```python
Huggingface_hub.User(**kwargs)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1813)

**Parameters:**

username (`str`) : Name of the user on the Hub (unique).

fullname (`str`) : User's full name.

avatar_url (`str`) : URL of the user's avatar.

details (`str`, *optional*) : User's details.

is_following (`bool`, *optional*) : Whether the authenticated user is following this user.

is_pro (`bool`, *optional*) : Whether the user is a pro user.

num_models (`int`, *optional*) : Number of models created by the user.

num_datasets (`int`, *optional*) : Number of datasets created by the user.

num_spaces (`int`, *optional*) : Number of spaces created by the user.

num_discussions (`int`, *optional*) : Number of discussions initiated by the user.

num_papers (`int`, *optional*) : Number of papers authored by the user.

num_upvotes (`int`, *optional*) : Number of upvotes received by the user.

num_likes (`int`, *optional*) : Number of likes given by the user.

num_following (`int`, *optional*) : Number of users this user is following.

num_followers (`int`, *optional*) : Number of users following this user.

orgs (list of `Organization`) : List of organizations the user is part of.

Contains information about a user on the Hub.

### UserLikes[[huggingface_hub.UserLikes]]

#### huggingface_hub.UserLikes[[huggingface_hub.UserLikes]]

```python
Huggingface_hub.UserLikes（用户：str，总计：int，数据集：列表[str]，内核：列表[str]，模型：列表[str]，空格：列表[str]）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L1554)

**Parameters:**

user (`str`) : Name of the user for which we fetched the likes.

total (`int`) : Total number of likes.

datasets (`list[str]`) : List of datasets liked by the user (as repo_ids).

kernels (`list[str]`) : List of kernels liked by the user (as repo_ids).

models (`list[str]`) : List of models liked by the user (as repo_ids).

spaces (`list[str]`) : List of spaces liked by the user (as repo_ids).

Contains information about a user likes on the Hub.

### WebhookInfo[[huggingface_hub.WebhookInfo]]

#### huggingface_hub.WebhookInfo[[huggingface_hub.WebhookInfo]]

```pythonHuggingface_hub.WebhookInfo（id：str，url：str | None，工作：JobSpec | None，观看：列表[WebhookWatchedItem]，域：列表[constants.WEBHOOK_DOMAIN_T]，秘密：str | None，禁用：bool）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L524)

**Parameters:**

id (`str`) : ID of the webhook.

url (`str`, *optional*) : URL of the webhook.

job (`JobSpec`, *optional*) : Specifications of the Job to trigger.

watched (`list[WebhookWatchedItem]`) : List of items watched by the webhook, see [WebhookWatchedItem](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.WebhookWatchedItem).

domains (`list[WEBHOOK_DOMAIN_T]`) : List of domains the webhook is watching. Can be one of `["repo", "discussion"]`.

secret (`str`, *optional*) : Secret of the webhook.

disabled (`bool`) : Whether the webhook is disabled or not.

Data structure containing information about a webhook.

One of `url` or `job` is specified, but not both.

### WebhookWatchedItem[[huggingface_hub.WebhookWatchedItem]]

#### huggingface_hub.WebhookWatchedItem[[huggingface_hub.WebhookWatchedItem]]

```python
Huggingface_hub.WebhookWatchedItem（类型：文字['bucket'，'数据集'，'模型'，'组织'，'空间'，'用户']，名称：str）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/hf_api.py#L508)

**Parameters:**

type (`Literal["bucket", "dataset", "model", "org", "space", "user"]`) : Type of the item to be watched. Can be one of `["bucket", "dataset", "model", "org", "space", "user"]`.

name (`str`) : Name of the item to be watched. Can be the username, organization name, model name, dataset name, space name or bucket name.

Data structure containing information about the items watched by a webhook.

## CommitOperation[[huggingface_hub.CommitOperationAdd]]

Below are the supported values for `CommitOperation()`:

#### huggingface_hub.CommitOperationAdd[[huggingface_hub.CommitOperationAdd]]

```python
Huggingface_hub.CommitOperationAdd(path_in_repo: str, path_or_fileobj: str | pathlib.Path | bytes | Typing.BinaryIO)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_commit_api.py#L141)

**Parameters:**

path_in_repo (`str`) : Relative filepath in the repo, for example: `"checkpoints/1fec34a/weights.bin"`

path_or_fileobj (`str`, `Path`, `bytes`, or `BinaryIO`) : Either: - a path to a local file (as `str` or `pathlib.Path`) to upload - a buffer of bytes (`bytes`) holding the content of the file to upload - a "file object" (subclass of `io.BufferedIOBase`), typically obtained with `open(path, "rb")`. It must support `seek()` and `tell()` methods.

**Raises:** ``ValueError``

- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If `path_or_fileobj` is not one of `str`, `Path`, `bytes` or `io.BufferedIOBase`.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If `path_or_fileobj` is a `str` or `Path` but not a path to an existing file.
- [`ValueError`](https://docs.python.org/3/library/exceptions.html#ValueError) -- 
  If `path_or_fileobj` is a `io.BufferedIOBase` but it doesn't support both
  `seek()` and `tell()`.

Data structure holding necessary info to upload a file to a repository on the Hub.

#### as_file[[huggingface_hub.CommitOperationAdd.as_file]]

```python
as_file(with_tqdm: bool = False)
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_commit_api.py#L223)

**Parameters:**

with_tqdm (`bool`, *optional*, defaults to `False`) : If True, iterating over the file object will display a progress bar. Only works if the file-like object is a path to a file. Pure bytes and buffers are not supported.

A context manager that yields a file-like object allowing to read the underlying
data behind `path_or_fileobj`.

Example:

```python
>>> 操作 = CommitOperationAdd(
... path_in_repo="remote/dir/weights.h5",
...path_or_fileobj="./local/weights.h5",
...）
CommitOperationAdd(path_in_repo='remote/dir/weights.h5', path_or_fileobj='./local/weights.h5')

>>> 将 operation.as_file() 作为文件：
...内容=文件.read()>>> 以 operation.as_file(with_tqdm=True) 作为文件：
...而真实：
... 数据 = 文件.read(1024)
...如果没有数据：
...打破
config.json：100%|█████████████████████████| 8.19k/8.19k [00:02<00:00, 3.72kB/s]

>>> 以 operation.as_file(with_tqdm=True) 作为文件：
... httpx2.put(..., 数据=文件)
config.json：100%|█████████████████████████| 8.19k/8.19k [00:02<00:00, 3.72kB/s]
⟦T321⟧python
b64content()
⟦T322⟧python
huggingface_hub.CommitOperationDelete(path_in_repo: str, is_folder: typing.Union[bool, typing.Literal['auto']] = 'auto')
⟦T323⟧python
huggingface_hub.CommitOperationCopy(src_path_in_repo: str, path_in_repo: str, src_revision: str | None = None, src_repo_id: str | None = None, src_repo_type: str | None = None, _src_oid: str | None = None, _dest_oid: str | None = None, _is_duplicated: bool = False)
⟦T324⟧python
huggingface_hub.CommitScheduler(repo_id: str, folder_path: str | pathlib.Path, every: int | float = 5, path_in_repo: str | None = None, repo_type: str | None = None, revision: str | None = None, private: bool | None = None, token: str | None = None, allow_patterns: list[str] | str | None = None, ignore_patterns: list[str] | str | None = None, squash_history: bool = False, hf_api: typing.Optional[ForwardRef('HfApi')] = None)
⟦T325⟧py
>>> 来自 pathlib 导入路径
>>> 从 Huggingface_hub 导入 CommitScheduler

# 调度程序每 10 分钟上传一次
>>> csv_path = 路径("watched_folder/data.csv")
>>> CommitScheduler（repo_id =“test_scheduler”，repo_type =“数据集”，folder_path = csv_path.parent，每个= 10）

>>> 将 csv_path.open("a") 作为 f：
... f.write("第一行")

# 一段时间后 (...)
>>> 将 csv_path.open("a") 作为 f：
... f.write("第二行")
```

Example using a context manager:
```py
>>> 从 pathlib 导入路径
>>> 从 Huggingface_hub 导入 CommitScheduler>>> 使用 CommitScheduler(repo_id="test_scheduler", repo_type="dataset",folder_path="watched_folder", every=10) 作为调度程序：
... csv_path = 路径("watched_folder/data.csv")
...将 csv_path.open("a") 作为 f：
... f.write("第一行")
... (...)
...将 csv_path.open("a") 作为 f：
... f.write("第二行")

# 调度程序现已停止，最后一次提交已被触发
```

#### push_to_hub[[huggingface_hub.CommitScheduler.push_to_hub]]

```python
推送到集线器（）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_commit_scheduler.py#L204)

Push folder to the Hub and return the commit info.

> [!WARNING]
> This method is not meant to be called directly. It is run in the background by the scheduler, respecting a
> queue mechanism to avoid concurrent commits. Making a direct call to the method might lead to concurrency
> issues.

The default behavior of `push_to_hub` is to assume an append-only folder. It lists all files in the folder and
uploads only changed files. If no changes are found, the method returns without committing anything. If you want
to change this behavior, you can inherit from [CommitScheduler](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.CommitScheduler) and override this method. This can be useful
for example to compress data together in a single file before committing. For more details and examples, check
out our [integration guide](https://huggingface.co/docs/huggingface_hub/main/en/guides/upload#scheduled-uploads).

#### stop[[huggingface_hub.CommitScheduler.stop]]

```python
停止（）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_commit_scheduler.py#L157)

Stop the scheduler.

A stopped scheduler cannot be restarted. Mostly for tests purposes.

#### trigger[[huggingface_hub.CommitScheduler.trigger]]

```python
触发（）
```

[Source](https://github.com/huggingface/huggingface_hub/blob/v2.6.0/src/huggingface_hub/_commit_scheduler.py#L181)

Trigger a `push_to_hub` and return a future.

This method is automatically called every `every` minutes. You can also call it manually to trigger a commit
immediately, without waiting for the next scheduled commit.

### CLI
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/cli.md

# WARNING
# This entire file has been generated from the `hf` CLI implementation.
# To re-generate the code, run `make style` or `python ./utils/generate_cli_reference.py --update`.
# WARNING
-->

# `hf`

Hugging Face Hub CLI

**Usage**:

```控制台
$ hf [选项] [命令] [参数]...
```

**Options**:

* `--skills`: Print the `hf-cli` SKILL.md to stdout (alias for `hf skills preview`).
* `--install-completion`: Install completion for the current shell.
* `--show-completion`: Show completion for the current shell, to copy it or customize the installation.
* `--help`: Show this message and exit.

**Commands**:

* `auth`: Manage authentication (login, logout, etc.).
* `billing`: Manage billing on the Hub.
* `buckets`: Commands to interact with buckets.
* `cache`: Manage local cache directory.
* `collections`: Interact with collections on the Hub.
* `cp`: Copy files between local paths, repositories, and buckets.
* `datasets`: Interact with datasets on the Hub.
* `discussions`: Manage discussions and pull requests on the Hub.
* `download`: Download files from the Hub.
* `endpoints`: Manage Hugging Face Inference Endpoints.
* `env`: Print information about the environment.
* `extensions`: Manage hf CLI extensions. [alias: ext]
* `jobs`: Run and manage Jobs on the Hub.
* `lfs-enable-largefiles`: Configure your repository to enable upload of files > 5GB.
* `lfs-multipart-upload`: Internal git-lfs custom transfer agent for multipart uploads.
* `models`: Interact with models on the Hub.
* `papers`: Interact with papers on the Hub.
* `repos`: Manage repos on the Hub.
* `resource-groups`: Manage resource groups of an organization on the Hub.
* `sandbox`: Run and manage experimental sandboxes on Hugging Face Jobs.
* `skills`: Manage skills for AI assistants.
* `spaces`: Interact with spaces on the Hub.
* `sync`: Sync files between local directory and a bucket.
* `update`: Update the `hf` CLI to the latest version.
* `upload`: Upload a file or a folder to the Hub.
* `version`: Print information about the hf version.
* `webhooks`: Manage webhooks on the Hub.

## Formatting options

Most commands accept these flags. Each command section says whether it does.

* `--format [auto|human|agent|json|quiet]`: Output format. Defaults to 'auto' which picks 'agent' or 'human' based on the terminal.
* `--json`: JSON output. Equivalent to '--format json'.
* `-q, --quiet`: Quiet output (one ID per line). Equivalent to '--format quiet'.
* `--no-truncate`: Do not truncate scalar values in human tables (list/dict columns stay shortened).

## `hf auth`

Manage authentication (login, logout, etc.).

**Usage**:

```控制台
$ hf auth [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `list`: List all stored access tokens. [alias: ls]
* `login`: Login from your browser, or using a token from huggingface.co/settings/tokens.
* `logout`: Logout from a specific token.
* `revoke`: Revoke access tokens, e.g. leaked ones.
* `switch`: Switch between access tokens.
* `token`: Print the current access token to stdout.
* `whoami`: Find out which huggingface.co account you are logged in as.

### `hf auth list`

List all stored access tokens. [alias: ls]

**Usage**:

```控制台
$ hf 身份验证列表 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth list

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf auth login`

Login from your browser, or using a token from huggingface.co/settings/tokens.

If you are already logged in, the new token is saved alongside the existing ones and becomes the active one.

**Usage**:

```控制台
$ hf 身份验证登录 [选项]
```

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--add-to-git-credential / --no-add-to-git-credential`: Save to git credential helper. Useful only if you plan to run git commands directly.  [default: no-add-to-git-credential]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth login
  $ hf auth login --token $HF_TOKEN
  $ hf auth login --token $HF_TOKEN --add-to-git-credential

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf auth logout`

Logout from a specific token.

**Usage**:

```控制台
$ hf auth 注销 [选项]
```

**Options**:

* `--token-name TEXT`: Name of token to logout
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth logout
  $ hf auth logout --token-name my-token

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf auth revoke`

Revoke access tokens, e.g. leaked ones. No authentication needed: the owner of each token is notified by email.

**Usage**:

```控制台
$ hf auth revoke [选项] 令牌...
```

**Arguments**:

* `TOKENS...`: The token(s) to revoke.  [required]

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth revoke hf_xxx
  $ hf auth revoke hf_xxx hf_yyy

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf auth switch`

Switch between access tokens.

**Usage**:

```控制台
$ hf auth 开关 [选项]
```

**Options**:

* `--token-name TEXT`: Name of the token to switch to
* `--add-to-git-credential / --no-add-to-git-credential`: Save to git credential helper. Useful only if you plan to run git commands directly.  [default: no-add-to-git-credential]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth switch
  $ hf auth switch --token-name my-token

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf auth token`

Print the current access token to stdout.

**Usage**:

```控制台
$ hf 身份验证令牌 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth token
  $ hf auth token | xargs curl -H 'Authorization: Bearer {}'

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf auth whoami`

Find out which huggingface.co account you are logged in as. Use `--raw` to see the raw whoami response including token's permissions.

**Usage**:

```控制台
$ hf auth whoami [选项]
```

**Options**:

* `--raw / --no-raw`: Print the raw whoami response from the Hub as JSON (token role and fine-grained permissions, orgs, etc.).  [default: no-raw]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf auth whoami
  $ hf auth whoami --format json
  $ hf auth whoami --raw

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf billing`

Manage billing on the Hub.

**Usage**:

```控制台
$ hf billing [选项] 命令 [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `credits`: Check credits balance and purchase credits.

### `hf billing credits`

Check credits balance and purchase credits.

**Usage**:

```控制台
$ hf 计费积分 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `info`: Show the credits balance of a user or an organization.
* `purchase-link`: Create a link to purchase credits.

#### `hf billing credits info`

Show the credits balance of a user or an organization.

With `--quiet`, only the total balance (in USD) is printed.

**Usage**:

```控制台
$ hf 账单积分信息 [选项]
```

**Options**:

* `--namespace TEXT`: The user or organization to use. Defaults to the authenticated user.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf billing credits info
  $ hf billing credits info --namespace my-org
  $ hf billing credits info --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf billing credits purchase-link`

Create a link to purchase credits. Nothing is charged until the purchase is confirmed in a browser.

The link is also sent by email to the token owner. Useful for agents that need a human to add credits.
With `--quiet`, only the URL is printed.

**Usage**:

```控制台
$ hf 结算积分购买链接 [OPTIONS] AMOUNT_USD
```

**Arguments**:

* `AMOUNT_USD`: Amount of credits to purchase, in USD.  [required]

**Options**:

* `--namespace TEXT`: The user or organization to use. Defaults to the authenticated user.
* `--wait`: Block until credits are purchased (polls every 10s for up to 15 minutes).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf billing credits purchase-link 50
  $ hf billing credits purchase-link 50 --namespace my-org
  $ hf billing credits purchase-link 50 --wait

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf buckets`

Commands to interact with buckets.

**Usage**:

```控制台
$ hf 存储桶 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `cp`: Copy files between local paths, repositories, and buckets.
* `create`: Create a new bucket.
* `delete`: Delete a bucket.
* `info`: Get info about a bucket.
* `list`: List buckets or files in a bucket. [alias: ls]
* `move`: Move (rename) a bucket to a new name or namespace.
* `remove`: Remove files from a bucket. [alias: rm]
* `settings`: Update bucket settings (visibility).
* `sync`: Sync files between local directory and a bucket.

### `hf buckets cp`

Copy files between local paths, repositories, and buckets.

Handles uploads (local/stdin -> repo/bucket), downloads (repo/bucket -> local/stdout) and
remote-to-remote copies (repo/bucket -> repo/bucket). Bucket-to-repo and local-to-local
copies are not supported. For directories, use `hf upload`/`hf download` (repos) or
`hf buckets sync` (buckets). Remote-to-remote copies only work within the same storage
region (https://huggingface.co/docs/hub/storage-regions).

**Usage**:

```控制台$ hf 桶 cp [选项] SRC [DST]
```

**Arguments**:

* `SRC`: Source: local file, hf:// URI (repo or bucket), or - for stdin.  [required]
* `[DST]`: Destination: local path, hf:// URI (repo or bucket), or - for stdout.

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets cp hf://buckets/username/my-bucket/config.json config.json
  $ hf buckets cp hf://buckets/username/my-bucket/data.csv data/
  $ hf buckets cp hf://buckets/username/my-bucket/config.json -
  $ hf buckets cp model.safetensors hf://buckets/username/my-bucket/model.safetensors
  $ hf buckets cp config.json hf://buckets/username/my-bucket/logs/
  $ hf buckets cp - hf://buckets/username/my-bucket/config.json
  $ hf buckets cp hf://buckets/username/my-bucket/data.csv hf://buckets/username/dest-bucket/
  $ hf buckets cp hf://buckets/username/source-bucket/logs/ hf://buckets/username/dest-bucket/logs/

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets create`

Create a new bucket.

**Usage**:

```控制台
$ hf 存储桶创建 [选项] BUCKET_ID
```

**Arguments**:

* `BUCKET_ID`: Bucket ID: bucket_name, namespace/bucket_name, or hf://buckets/namespace/bucket_name  [required]

**Options**:

* `--private`: Create a private bucket.
* `--region [us|eu]`: Cloud region in which to create the bucket. Can be one of 'us' or 'eu'. Requires Team plan or above.
* `--exist-ok`: Do not raise an error if the bucket already exists.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets create my-bucket
  $ hf buckets create user/my-bucket
  $ hf buckets create hf://buckets/user/my-bucket
  $ hf buckets create user/my-bucket --private
  $ hf buckets create user/my-bucket --exist-ok
  $ hf buckets create user/my-bucket --region us

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets delete`

Delete a bucket.

This deletes the entire bucket and all its contents. Use `hf buckets rm` to remove individual files.

**Usage**:

```控制台
$ hf 存储桶删除 [选项] BUCKET_ID
```

**Arguments**:

* `BUCKET_ID`: Bucket ID: namespace/bucket_name or hf://buckets/namespace/bucket_name  [required]

**Options**:

* `-y, --yes`: Skip confirmation prompt.
* `--missing-ok`: Do not raise an error if the bucket does not exist.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets delete user/my-bucket
  $ hf buckets delete hf://buckets/user/my-bucket
  $ hf buckets delete user/my-bucket --yes
  $ hf buckets delete user/my-bucket --missing-ok

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets info`

Get info about a bucket.

**Usage**:

```控制台
$ hf 存储桶信息 [选项] BUCKET_ID
```

**Arguments**:

* `BUCKET_ID`: Bucket ID: namespace/bucket_name or hf://buckets/namespace/bucket_name  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets info user/my-bucket
  $ hf buckets info hf://buckets/user/my-bucket

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets list`

List buckets or files in a bucket. [alias: ls]

When called with no argument or a namespace, lists buckets.
When called with a bucket ID (namespace/bucket_name), lists files in the bucket.

**Usage**:

```控制台
$ hf 存储桶列表 [选项] [参数]
```

**Arguments**:

* `[ARGUMENT]`: Namespace (user or org) to list buckets, or bucket ID (namespace/bucket_name(/prefix) or hf://buckets/...) to list files.

**Options**:

* `-h, --human-readable`: Show sizes in human readable format.
* `--tree`: List files in tree format (only for listing files).
* `-R, --recursive`: List files recursively (only for listing files).
* `--search TEXT`: Search query.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets list
  $ hf buckets list huggingface
  $ hf buckets list --search "my-prefix"
  $ hf buckets list user/my-bucket
  $ hf buckets list user/my-bucket -R
  $ hf buckets list user/my-bucket -h
  $ hf buckets list user/my-bucket --tree
  $ hf buckets list user/my-bucket --tree -h
  $ hf buckets list hf://buckets/user/my-bucket
  $ hf buckets list user/my-bucket/sub -R

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets move`

Move (rename) a bucket to a new name or namespace.

**Usage**:

```控制台
$ hf 存储桶移动 [选项] FROM_ID TO_ID
```

**Arguments**:

* `FROM_ID`: Source bucket ID: namespace/bucket_name or hf://buckets/namespace/bucket_name  [required]
* `TO_ID`: Destination bucket ID: namespace/bucket_name or hf://buckets/namespace/bucket_name  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets move user/old-bucket user/new-bucket
  $ hf buckets move user/my-bucket my-org/my-bucket
  $ hf buckets move hf://buckets/user/old-bucket hf://buckets/user/new-bucket

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets remove`

Remove files from a bucket. [alias: rm]

To delete an entire bucket, use `hf buckets delete` instead.

**Usage**:

```控制台
$ hf 存储桶删除 [选项] 参数
```

**Arguments**:

* `ARGUMENT`: Bucket path: namespace/bucket_name/path or hf://buckets/namespace/bucket_name/path. With --recursive, namespace/bucket_name is also accepted to target all files.  [required]

**Options**:

* `-R, --recursive`: Remove files recursively under the given prefix.
* `-y, --yes`: Skip confirmation prompt.
* `--dry-run`: Preview what would be deleted without actually deleting.
* `--include TEXT`: Include only files matching pattern (can specify multiple). Requires --recursive.
* `--exclude TEXT`: Exclude files matching pattern (can specify multiple). Requires --recursive.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets remove user/my-bucket/file.txt
  $ hf buckets rm hf://buckets/user/my-bucket/file.txt
  $ hf buckets rm user/my-bucket/logs/ --recursive
  $ hf buckets rm user/my-bucket --recursive --include "*.tmp"
  $ hf buckets rm user/my-bucket/data/ --recursive --dry-run

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets settings`

Update bucket settings (visibility).

**Usage**:

```控制台
$ hf 存储桶设置 [选项] BUCKET_ID
```

**Arguments**:

* `BUCKET_ID`: Bucket ID: namespace/bucket_name or hf://buckets/namespace/bucket_name  [required]

**Options**:

* `--private`: Make the bucket private.
* `--public`: Make the bucket public.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets settings user/my-bucket --private
  $ hf buckets settings user/my-bucket --public
  $ hf buckets settings hf://buckets/user/my-bucket --private

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf buckets sync`

Sync files between local directory and a bucket.

**Usage**:

```控制台
$ hf 存储桶同步 [选项] [源] [目标]
```

**Arguments**:

* `[SOURCE]`: Source path: local directory or hf://buckets/namespace/bucket_name(/prefix)
* `[DEST]`: Destination path: local directory or hf://buckets/namespace/bucket_name(/prefix)

**Options**:

* `--delete / --no-delete`: Delete destination files not present in source.  [default: no-delete]
* `--ignore-times`: Skip files only based on size, ignoring modification times.
* `--ignore-sizes`: Skip files only based on modification times, ignoring sizes.
* `--plan TEXT`: Save sync plan to JSONL file for review instead of executing.
* `--apply TEXT`: Apply a previously saved plan file.
* `--dry-run`: Print sync plan to stdout as JSONL without executing.
* `--include TEXT`: Include files matching pattern (can specify multiple).
* `--exclude TEXT`: Exclude files matching pattern (can specify multiple).
* `--filter-from TEXT`: Read include/exclude patterns from file.
* `--existing`: Skip creating new files on receiver (only update existing files).
* `--ignore-existing`: Skip updating files that exist on receiver (only create new files).
* `-v, --verbose`: Show detailed logging with reasoning.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf buckets sync ./data hf://buckets/user/my-bucket
  $ hf buckets sync hf://buckets/user/my-bucket ./data
  $ hf buckets sync ./data hf://buckets/user/my-bucket --delete
  $ hf buckets sync hf://buckets/user/my-bucket ./data --include "*.safetensors" --exclude "*.tmp"
  $ hf buckets sync ./data hf://buckets/user/my-bucket --plan sync-plan.jsonl
  $ hf buckets sync --apply sync-plan.jsonl
  $ hf buckets sync ./data hf://buckets/user/my-bucket --dry-run
  $ hf buckets sync ./data hf://buckets/user/my-bucket --dry-run | jq .

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf cache`

Manage local cache directory.

**Usage**:

```控制台
$ hf 缓存 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `list`: List cached repositories or revisions. [alias: ls]
* `prune`: Remove detached revisions and incomplete downloads from the cache.
* `rm`: Remove cached repositories, revisions or files.
* `verify`: Verify checksums for a single repo revision from cache or a local directory.

### `hf cache list`

List cached repositories or revisions. [alias: ls]

**Usage**:

```控制台
$ hf 缓存列表 [选项]
```

**Options**:

* `--cache-dir TEXT`: Cache directory to scan (defaults to Hugging Face cache).
* `--revisions / --no-revisions`: Include revisions in the output instead of aggregated repositories.  [default: no-revisions]
* `-f, --filter TEXT`: Filter entries (e.g. 'size>1GB', 'type=model', 'accessed>7d'). Can be used multiple times.
* `--sort [accessed|accessed:asc|accessed:desc|modified|modified:asc|modified:desc|name|name:asc|name:desc|size|size:asc|size:desc]`: Sort entries by key. Supported keys: 'accessed', 'modified', 'name', 'size'. Append ':asc' or ':desc' to explicitly set the order (e.g., 'modified:asc'). Defaults: 'accessed', 'modified', 'size' default to 'desc' (newest/biggest first); 'name' defaults to 'asc' (alphabetical).
* `--limit INTEGER`: Limit the number of results returned. Returns only the top N entries after sorting.
* `--show-warnings / --no-show-warnings`: Show warnings about cache inconsistencies.  [default: no-show-warnings]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf cache ls
  $ hf cache ls --revisions
  $ hf cache ls --filter "size>1GB" --limit 20
  $ hf cache ls --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf cache prune`

Remove detached revisions and incomplete downloads from the cache.

**Usage**:

```控制台
$ hf 缓存修剪 [选项]
```

**Options**:

* `--cache-dir TEXT`: Cache directory to scan (defaults to Hugging Face cache).
* `-y, --yes`: Skip confirmation prompt.
* `--dry-run / --no-dry-run`: Preview deletions without removing anything.  [default: no-dry-run]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf cache prune
  $ hf cache prune --dry-run

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf cache rm`

Remove cached repositories, revisions or files.

**Usage**:

```控制台
$ hf 缓存 rm [选项] 目标...
```

**Arguments**:

* `TARGETS...`: One or more repo IDs (e.g. model/bert-base-uncased), hf:// URIs (repo or file), or revision hashes to delete.  [required]

**Options**:

* `--cache-dir TEXT`: Cache directory to scan (defaults to Hugging Face cache).
* `-y, --yes`: Skip confirmation prompt.
* `--dry-run / --no-dry-run`: Preview deletions without removing anything.  [default: no-dry-run]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf cache rm model/gpt2
  $ hf cache rm hf://models/openai-community/gpt2
  $ hf cache rm hf://models/openai-community/gpt2/model.safetensors
  $ hf cache rm <revision_hash>
  $ hf cache rm model/gpt2 --dry-run
  $ hf cache rm model/gpt2 --yes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf cache verify`

Verify checksums for a single repo revision from cache or a local directory.

Examples:
  - Verify main revision in cache: `hf cache verify gpt2`
  - Verify specific revision: `hf cache verify gpt2 --revision refs/pr/1`
  - Verify dataset: `hf cache verify karpathy/fineweb-edu-100b-shuffle --repo-type dataset`
  - Verify local dir: `hf cache verify deepseek-ai/DeepSeek-OCR --local-dir /path/to/repo`

**Usage**:

```控制台
$ hf 缓存验证 [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--cache-dir TEXT`: Cache directory to use when verifying files from cache (defaults to Hugging Face cache).
* `--local-dir TEXT`: If set, verify files under this directory instead of the cache.
* `--fail-on-missing-files`: Fail if some files exist on the remote but are missing locally.
* `--fail-on-extra-files`: Fail if some files exist locally but are not present on the remote revision.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf cache verify gpt2
  $ hf cache verify gpt2 --revision refs/pr/1
  $ hf cache verify my-dataset --repo-type dataset

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf collections`

Interact with collections on the Hub.

**Usage**:

```控制台
$ hf 集合 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `add-item`: Add an item to a collection.
* `create`: Create a new collection on the Hub.
* `delete`: Delete a collection from the Hub.
* `delete-item`: Delete an item from a collection.
* `info`: Get info about a collection on the Hub.
* `list`: List collections on the Hub. [alias: ls]
* `update`: Update a collection's metadata on the Hub.
* `update-item`: Update an item in a collection.

### `hf collections add-item`

Add an item to a collection.

**Usage**:

```控制台
$ hf collections add-item [选项] COLLECTION_SLUG ITEM_ID ITEM_TYPE:{model|dataset|space|paper|collection|bucket}
```

**Arguments**:

* `COLLECTION_SLUG`: The collection slug (e.g., 'username/collection-slug').  [required]
* `ITEM_ID`: The ID of the item to add (repo_id for repos, paper ID for papers).  [required]
* `ITEM_TYPE:{model|dataset|space|paper|collection|bucket}`: The type of item (model, dataset, space, paper, collection, or bucket).  [required]

**Options**:

* `--note TEXT`: A note to attach to the item (max 500 characters).
* `--exists-ok / --no-exists-ok`: Do not raise an error if the item is already in the collection.  [default: no-exists-ok]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections add-item username/my-collection moonshotai/kimi-k2 model
  $ hf collections add-item username/my-collection Qwen/DeepPlanning dataset --note "Useful dataset"
  $ hf collections add-item username/my-collection Tongyi-MAI/Z-Image space

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf collections create`

Create a new collection on the Hub.

**Usage**:

```控制台
$ hf 集合创建 [选项] 标题
```

**Arguments**:

* `TITLE`: The title of the collection.  [required]

**Options**:

* `--namespace TEXT`: The namespace (username or organization). Defaults to the authenticated user.
* `--description TEXT`: A description for the collection (max 150 characters).
* `--private / --no-private`: Create a private collection.  [default: no-private]
* `--exists-ok / --no-exists-ok`: Do not raise an error if the collection already exists.  [default: no-exists-ok]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections create "My Models"
  $ hf collections create "My Models" --description "A collection of my favorite models" --private
  $ hf collections create "Org Collection" --namespace my-org

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf collections delete`

Delete a collection from the Hub.

**Usage**:

```控制台
$ hf 集合删除 [选项] COLLECTION_SLUG
```

**Arguments**:

* `COLLECTION_SLUG`: The collection slug (e.g., 'username/collection-slug').  [required]

**Options**:

* `--missing-ok / --no-missing-ok`: Do not raise an error if the collection doesn't exist.  [default: no-missing-ok]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections delete username/my-collection
  $ hf collections delete username/my-collection --missing-ok

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf collections delete-item`

Delete an item from a collection.

**Usage**:

```控制台
$ hf 集合删除项目 [选项] COLLECTION_SLUG ITEM_OBJECT_ID
```

**Arguments**:

* `COLLECTION_SLUG`: The collection slug (e.g., 'username/collection-slug').  [required]
* `ITEM_OBJECT_ID`: The ID of the item in the collection (retrieved from `item_object_id` field returned by 'hf collections info'.  [required]

**Options**:

* `--missing-ok / --no-missing-ok`: Do not raise an error if the item doesn't exist.  [default: no-missing-ok]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

### `hf collections info`

Get info about a collection on the Hub.

**Usage**:

```控制台
$ hf 集合信息 [选项] COLLECTION_SLUG
```

**Arguments**:

* `COLLECTION_SLUG`: The collection slug (e.g., 'username/collection-slug').  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections info username/my-collection-slug

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf collections list`

List collections on the Hub. [alias: ls]

**Usage**:

```控制台$ hf 集合列表 [选项]
```

**Options**:

* `--owner TEXT`: Filter by owner username or organization.
* `--item TEXT`: Filter collections containing a specific item (e.g., "models/gpt2", "datasets/squad", "papers/2311.12983").
* `--sort [lastModified|trending|upvotes]`: Sort results by last modified, trending, or upvotes.
* `--limit INTEGER`: Limit the number of results.  [default: 10]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections ls
  $ hf collections ls --owner nvidia
  $ hf collections ls --item models/teknium/OpenHermes-2.5-Mistral-7B --limit 10

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf collections update`

Update a collection's metadata on the Hub.

**Usage**:

```控制台
$ hf 集合更新 [选项] COLLECTION_SLUG
```

**Arguments**:

* `COLLECTION_SLUG`: The collection slug (e.g., 'username/collection-slug').  [required]

**Options**:

* `--title TEXT`: The new title for the collection.
* `--description TEXT`: The new description for the collection (max 150 characters).
* `--position INTEGER`: The new position of the collection in the owner's list.
* `--private / --no-private`: Whether the collection should be private.
* `--theme TEXT`: The theme color for the collection (e.g., 'green', 'blue').
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections update username/my-collection --title "New Title"
  $ hf collections update username/my-collection --description "Updated description"
  $ hf collections update username/my-collection --private --theme green

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf collections update-item`

Update an item in a collection.

**Usage**:

```控制台
$ hf 集合更新项目 [选项] COLLECTION_SLUG ITEM_OBJECT_ID
```

**Arguments**:

* `COLLECTION_SLUG`: The collection slug (e.g., 'username/collection-slug').  [required]
* `ITEM_OBJECT_ID`: The ID of the item in the collection (from 'item_object_id' field, not the repo_id).  [required]

**Options**:

* `--note TEXT`: A new note for the item (max 500 characters).
* `--position INTEGER`: The new position of the item in the collection.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf collections update-item username/my-collection ITEM_OBJECT_ID --note "Updated note"
  $ hf collections update-item username/my-collection ITEM_OBJECT_ID --position 0

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf cp`

Copy files between local paths, repositories, and buckets.

Handles uploads (local/stdin -> repo/bucket), downloads (repo/bucket -> local/stdout) and
remote-to-remote copies (repo/bucket -> repo/bucket). Bucket-to-repo and local-to-local
copies are not supported. For directories, use `hf upload`/`hf download` (repos) or
`hf buckets sync` (buckets). Remote-to-remote copies only work within the same storage
region (https://huggingface.co/docs/hub/storage-regions).

**Usage**:

```控制台
$ hf cp [选项] SRC [DST]
```

**Arguments**:

* `SRC`: Source: local file, hf:// URI (repo or bucket), or - for stdin.  [required]
* `[DST]`: Destination: local path, hf:// URI (repo or bucket), or - for stdout.

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf cp hf://username/my-model/config.json
  $ hf cp hf://username/my-model/config.json ./config.json
  $ hf cp hf://datasets/username/my-dataset/data.csv ./data/
  $ hf cp hf://buckets/username/my-bucket/config.json -
  $ hf cp ./model.safetensors hf://username/my-model/model.safetensors
  $ hf cp ./config.json hf://buckets/username/my-bucket/logs/
  $ hf cp - hf://buckets/username/my-bucket/config.json
  $ hf cp hf://username/source-model/ hf://username/dest-model/
  $ hf cp hf://datasets/username/my-dataset/processed/ hf://buckets/username/my-bucket/processed/
  $ hf cp hf://buckets/username/my-bucket/logs/ hf://buckets/username/archive-bucket/  # copies contents only

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf datasets`

Interact with datasets on the Hub.

**Usage**:

```控制台
$ hf 数据集 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `card`: Get the dataset card (README) for a dataset on the Hub.
* `info`: Get info about a dataset on the Hub.
* `leaderboard`: List model scores from a dataset leaderboard.
* `list`: List datasets on the Hub, or files in a dataset repo. [alias: ls]
* `parquet`: List parquet file URLs available for a dataset.
* `sql`: Execute a raw SQL query with DuckDB against dataset parquet URLs.

### `hf datasets card`

Get the dataset card (README) for a dataset on the Hub.

**Usage**:

```控制台
$ hf 数据集卡 [选项] DATASET_ID
```

**Arguments**:

* `DATASET_ID`: The dataset ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--metadata`: Output only the metadata from the card.
* `--text`: Output only the text body (no metadata).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf datasets card HuggingFaceFW/fineweb
  $ hf datasets card HuggingFaceFW/fineweb --metadata
  $ hf datasets card HuggingFaceFW/fineweb --metadata --format json
  $ hf datasets card HuggingFaceFW/fineweb --text

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf datasets info`

Get info about a dataset on the Hub.

**Usage**:

```控制台
$ hf 数据集信息 [选项] DATASET_ID
```

**Arguments**:

* `DATASET_ID`: The dataset ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--expand TEXT`: Comma-separated properties to return. When used, only the listed properties (and id) are returned. Example: '--expand=downloads,likes,tags'. Valid: author, cardData, citation, createdAt, description, disabled, downloads, downloadsAllTime, gated, lastModified, likes, mainSize, paperswithcode_id, private, resourceGroup, sha, siblings, tags, trendingScore, usedStorage.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf datasets info HuggingFaceFW/fineweb
  $ hf datasets info my-dataset --expand downloads,likes,tags

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf datasets leaderboard`

List model scores from a dataset leaderboard. This command helps find the best models for a task or compare models by benchmark scores. Use 'hf datasets ls --filter benchmark:official' to list available leaderboards.

**Usage**:

```控制台
$ hf 数据集排行榜 [OPTIONS] DATASET_ID
```

**Arguments**:

* `DATASET_ID`: The benchmark dataset ID (e.g. `SWE-bench/SWE-bench_Verified`).  [required]

**Options**:

* `--limit INTEGER`: Limit the number of results.  [default: 20]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf datasets leaderboard SWE-bench/SWE-bench_Verified
  $ hf datasets leaderboard SWE-bench/SWE-bench_Verified --limit 5 --format json
  $ hf datasets ls --filter benchmark:official  # list available leaderboards

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf datasets list`

List datasets on the Hub, or files in a dataset repo. [alias: ls]

When called with no argument, lists datasets on the Hub.
When called with a dataset ID, lists files in that dataset repo.

**Usage**:

```控制台
$ hf 数据集列表 [选项] [REPO_ID]
```

**Arguments**:

* `[REPO_ID]`: Dataset ID (e.g. `username/repo-name`) to list files from. If omitted, lists datasets.

**Options**:

* `--search TEXT`: Search query.
* `--author TEXT`: Filter by author or organization.
* `--filter TEXT`: Filter by tags (e.g. 'text-classification'). Can be used multiple times.
* `--sort [created_at|downloads|last_modified|likes|trending_score]`: Sort results.
* `--limit INTEGER`: Limit the number of results.  [default: 30]
* `--expand TEXT`: Comma-separated properties to return. When used, only the listed properties (and id) are returned. Example: '--expand=downloads,likes,tags'. Valid: author, cardData, citation, createdAt, description, disabled, downloads, downloadsAllTime, gated, lastModified, likes, mainSize, paperswithcode_id, private, resourceGroup, sha, siblings, tags, trendingScore, usedStorage.
* `-h, --human-readable`: Show sizes in human readable format (only for listing files).
* `--tree`: List files in tree format (only for listing files).
* `-R, --recursive`: List files recursively (only for listing files).
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf datasets ls
  $ hf datasets ls --sort downloads --limit 10
  $ hf datasets ls --search "code"
  $ hf datasets ls --filter benchmark:official
  $ hf datasets ls HuggingFaceFW/fineweb
  $ hf datasets ls HuggingFaceFW/fineweb -R
  $ hf datasets ls HuggingFaceFW/fineweb --tree -h

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf datasets parquet`

List parquet file URLs available for a dataset.

**Usage**:

```控制台
$ hf 数据集镶木地板 [选项] DATASET_ID
```

**Arguments**:

* `DATASET_ID`: The dataset ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--subset TEXT`: Filter parquet entries by subset/config.
* `--split TEXT`: Filter parquet entries by split.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf datasets parquet cfahlgren1/hub-stats
  $ hf datasets parquet cfahlgren1/hub-stats --subset models
  $ hf datasets parquet cfahlgren1/hub-stats --split train
  $ hf datasets parquet cfahlgren1/hub-stats --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf datasets sql`

Execute a raw SQL query with DuckDB against dataset parquet URLs.

**Usage**:

```控制台
$ hf 数据集 sql [选项] SQL
```

**Arguments**:

* `SQL`: Raw SQL query to execute.  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf datasets sql "SELECT COUNT(*) AS rows FROM hf_dataset('cfahlgren1/hub-stats', config:='models')"
  $ hf datasets sql "SELECT * FROM hf_dataset('cfahlgren1/hub-stats', config:='models') LIMIT 5" --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf discussions`

Manage discussions and pull requests on the Hub.

**Usage**:

```控制台
$ hf 讨论 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `close`: Close a discussion or pull request.
* `comment`: Comment on a discussion or pull request.
* `create`: Create a new discussion or pull request on a repo.
* `diff`: Show the diff of a pull request.
* `edit`: Edit an existing comment on a discussion or pull request.
* `info`: Get info about a discussion or pull request.
* `list`: List discussions and pull requests on a repo. [alias: ls]
* `merge`: Merge a pull request.
* `rename`: Rename a discussion or pull request.
* `reopen`: Reopen a closed discussion or pull request.

### `hf discussions close`

Close a discussion or pull request.

**Usage**:

```控制台
$ hf 讨论结束 [OPTIONS] REPO_ID NUM
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]

**Options**:

* `--comment TEXT`: An optional comment to post when closing.
* `-y, --yes`: Skip confirmation prompt.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions close username/my-model 5
  $ hf discussions close username/my-model 5 --comment "Closing as resolved."

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions comment`

Comment on a discussion or pull request.

**Usage**:

```控制台
$ hf 讨论评论 [OPTIONS] REPO_ID NUM
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]

**Options**:

* `--body TEXT`: The comment text (supports Markdown).
* `--body-file PATH`: Read the comment from a file. Use '-' for stdin.
* `--attach TEXT`: Attach an image, video or audio file, as 'FILE' or 'FILE#alt text'. A '![alt](FILE)' reference in the body is replaced by the uploaded file, other files are appended. Can be used multiple times.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions comment username/my-model 5 --body "Thanks for reporting!"
  $ hf discussions comment username/my-model 5 --body "LGTM!"
  $ hf discussions comment username/my-model 5 --body "Here is a demo:" --attach demo.mp4

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions create`

Create a new discussion or pull request on a repo.

**Usage**:

```控制台
$ hf 讨论创建 [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--title TEXT`: The title of the discussion or pull request.  [required]
* `--body TEXT`: The description (supports Markdown).
* `--body-file PATH`: Read the description from a file. Use '-' for stdin.
* `--pull-request, --pr`: Create a pull request instead of a discussion.
* `--attach TEXT`: Attach an image, video or audio file, as 'FILE' or 'FILE#alt text'. A '![alt](FILE)' reference in the body is replaced by the uploaded file, other files are appended. Can be used multiple times.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions create username/my-model --title "Bug report"
  $ hf discussions create username/my-model --title "Feature request" --body "Please add X"
  $ hf discussions create username/my-model --title "Fix typo" --pull-request
  $ hf discussions create username/my-dataset --type dataset --title "Data quality issue"
  $ hf discussions create username/my-model --title "Fix rendering" --pr --attach "./before.png#Before the fix" --attach ./after.png

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions diff`

Show the diff of a pull request.

**Usage**:

```控制台
$ hf 讨论 diff [选项] REPO_ID NUM
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions diff username/my-model 5

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions edit`

Edit an existing comment on a discussion or pull request.

**Usage**:

```控制台
$ hf 讨论编辑 [OPTIONS] REPO_ID NUM COMMENT_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]
* `COMMENT_ID`: The ID of the comment to edit (see 'hf discussions info ... --format json').  [required]

**Options**:

* `--body TEXT`: The new comment text (supports Markdown).
* `--body-file PATH`: Read the new comment from a file. Use '-' for stdin.
* `--attach TEXT`: Attach an image, video or audio file, as 'FILE' or 'FILE#alt text'. A '![alt](FILE)' reference in the body is replaced by the uploaded file, other files are appended. Can be used multiple times.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions edit username/my-model 5 abc123 --body "Updated comment."
  $ hf discussions edit username/my-model 5 abc123 --body-file fixed.md
  $ hf discussions edit username/my-model 5 abc123 --body "Fixed: ![result](./after.png)" --attach ./after.png

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions info`

Get info about a discussion or pull request.

**Usage**:

```控制台
$ hf 讨论信息 [OPTIONS] REPO_ID NUM
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions info username/my-model 5
  $ hf discussions info username/my-model 5 --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions list`

List discussions and pull requests on a repo. [alias: ls]

**Usage**:

```控制台
$ hf 讨论列表 [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `-s, --status [open|closed|merged|draft|all]`: Filter by status (open, closed, merged, draft, all).  [default: open]
* `-k, --kind [all|discussion|pull_request]`: Filter by kind (discussion, pull_request, all).  [default: all]
* `--author TEXT`: Filter by author or organization.
* `--limit INTEGER`: Limit the number of results.  [default: 30]
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions list username/my-model
  $ hf discussions list username/my-model --kind pull_request --status merged
  $ hf discussions list username/my-dataset --type dataset --status closed
  $ hf discussions list username/my-model --author alice --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions merge`

Merge a pull request.

**Usage**:

```控制台
$ hf 讨论合并 [OPTIONS] REPO_ID NUM
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]

**Options**:

* `--comment TEXT`: An optional comment to post when merging.
* `-y, --yes`: Skip confirmation prompt.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions merge username/my-model 5
  $ hf discussions merge username/my-model 5 --comment "Merging, thanks!"

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions rename`

Rename a discussion or pull request.

**Usage**:

```控制台$ hf 讨论重命名 [OPTIONS] REPO_ID NUM NEW_TITLE
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]
* `NEW_TITLE`: The new title.  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions rename username/my-model 5 "Updated title"

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf discussions reopen`

Reopen a closed discussion or pull request.

**Usage**:

```控制台
$ hf 讨论重新开放 [OPTIONS] REPO_ID NUM
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `NUM`: The discussion or pull request number.  [required]

**Options**:

* `--comment TEXT`: An optional comment to post when reopening.
* `-y, --yes`: Skip confirmation prompt.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf discussions reopen username/my-model 5
  $ hf discussions reopen username/my-model 5 --comment "Reopening for further investigation."

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf download`

Download files from the Hub.

**Usage**:

```控制台
$ hf download [选项] REPO_ID [文件名]...
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `[FILENAMES]...`: Files to download (e.g. `config.json`, `data/metadata.jsonl`).

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: (model)]
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--include TEXT`: Glob patterns to include from files to download. eg: *.json
* `--exclude TEXT`: Glob patterns to exclude from files to download.
* `--cache-dir TEXT`: Directory where to save files.
* `--local-dir TEXT`: If set, the downloaded file will be placed under this directory. Check out https://huggingface.co/docs/huggingface_hub/guides/download#download-files-to-a-local-folder for more details.
* `--force-download / --no-force-download`: If True, the files will be downloaded even if they are already cached.  [default: no-force-download]
* `--dry-run / --no-dry-run`: If True, perform a dry run without actually downloading the file.  [default: no-dry-run]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--max-workers INTEGER`: Maximum number of workers to use for downloading files. Default is 8.  [default: 8]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf download meta-llama/Llama-3.2-1B-Instruct
  $ hf download meta-llama/Llama-3.2-1B-Instruct config.json tokenizer.json
  $ hf download meta-llama/Llama-3.2-1B-Instruct --include "*.safetensors" --exclude "*.bin"
  $ hf download meta-llama/Llama-3.2-1B-Instruct --local-dir ./models/llama
  $ hf download HuggingFaceM4/FineVision art/ --repo-type dataset
  $ hf download hf://datasets/HuggingFaceH4/ultrachat_200k

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf endpoints`

Manage Hugging Face Inference Endpoints.

**Usage**:

```控制台
$ hf 端点 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `catalog`: Interact with the Inference Endpoints catalog.
* `delete`: Delete an Inference Endpoint permanently.
* `deploy`: Deploy an Inference Endpoint from a Hub repository.
* `describe`: Get information about an existing endpoint.
* `hardware`: List the hardware available to deploy an Inference Endpoint on.
* `list`: Lists all Inference Endpoints for the given namespace. [alias: ls]
* `list-catalog`: List the models available in the Model Catalog.
* `pause`: Pause an Inference Endpoint.
* `resume`: Resume an Inference Endpoint.
* `scale-to-zero`: Scale an Inference Endpoint to zero.
* `update`: Update an existing endpoint.

### `hf endpoints catalog`

Interact with the Inference Endpoints catalog.

**Usage**:

```控制台
$ hf 端点目录 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `deploy`: Deploy an Inference Endpoint from the Model Catalog.
* `list`: List the models available in the Model Catalog. [alias: ls]

#### `hf endpoints catalog deploy`

Deploy an Inference Endpoint from the Model Catalog.

Catalog models are deployed through a recipe: a hardware and engine combination that has been tested for them.
Pass --repo to deploy the default recipe of a model, optionally narrowed down with --accelerator and
--gguf-file, or pass --recipe to deploy an exact recipe listed by `hf endpoints catalog ls`.

**Usage**:

```控制台
$ hf 端点目录部署 [选项]
```

**Options**:

* `--repo TEXT`: The name of the model repository associated with the Inference Endpoint (e.g. 'openai/gpt-oss-120b'). Deploys its default recipe. Mutually exclusive with --recipe.
* `--recipe TEXT`: The id of the catalog recipe to deploy, as listed by 'hf endpoints catalog ls'. Mutually exclusive with --repo.
* `--name TEXT`: Endpoint name.
* `--accelerator [cpu|gpu|neuron]`: The hardware accelerator to be used for inference. Only with --repo.
* `--gguf-file TEXT`: The GGUF file to deploy, for models that have one recipe per quant. Only with --repo.
* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints catalog deploy --repo meta-llama/Llama-3.2-1B-Instruct
  $ hf endpoints catalog deploy --recipe sizzling-biryani-g4xsi1ac

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf endpoints catalog list`

List the models available in the Model Catalog. [alias: ls]

One row per recipe, i.e. per tested way of deploying a model. Deploy one with
`hf endpoints catalog deploy --recipe <RECIPE_ID>`.

**Usage**:

```控制台
$ hf 端点目录列表 [选项]
```

**Options**:

* `--accelerator [cpu|gpu|neuron]`: Only show recipes running on this accelerator.
* `--engine [llamacpp|sglang|tei|vllm]`: Only show recipes running this inference engine.
* `--license TEXT`: Only show models under this license (e.g. 'Apache 2.0').
* `--task TEXT`: Only show models for this task (e.g. 'text-generation').
* `--search TEXT`: Search query.
* `--limit INTEGER`: Limit the number of models to return.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints catalog ls
  $ hf endpoints catalog ls --engine vllm

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints delete`

Delete an Inference Endpoint permanently.

**Usage**:

```控制台
$ hf 端点删除 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--yes`: Skip confirmation prompts.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints delete my-endpoint

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints deploy`

Deploy an Inference Endpoint from a Hub repository.

Run `hf endpoints hardware` to list the valid `--accelerator`, `--instance-type` and `--instance-size`
combinations.

**Usage**:

```控制台
$ hf 端点部署 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--repo TEXT`: The name of the model repository associated with the Inference Endpoint (e.g. 'openai/gpt-oss-120b').  [required]
* `--framework TEXT`: The machine learning framework used for the model (e.g. 'vllm').  [required]
* `--accelerator TEXT`: The hardware accelerator to be used for inference (e.g. 'cpu').  [required]
* `--instance-size TEXT`: The size or type of the instance to be used for hosting the model (e.g. 'x4').  [required]
* `--instance-type TEXT`: The cloud instance type where the Inference Endpoint will be deployed (e.g. 'intel-icl').  [required]
* `--region [us|eu]`: Region to deploy in. The platform picks a cloud provider and cloud region there that offers the instance. With the deprecated --vendor, a cloud region to pin the Inference Endpoint to (e.g. 'us-east-1').
* `--vendor TEXT`: Deprecated, set --region alone. Pins the Inference Endpoint to this cloud provider (e.g. 'aws'), in the cloud region given by --region.
* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--task TEXT`: The task on which to deploy the model (e.g. 'text-classification').
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--min-replica INTEGER`: The minimum number of replicas (instances) to keep running for the Inference Endpoint.  [default: 1]
* `--max-replica INTEGER`: The maximum number of replicas (instances) to scale to for the Inference Endpoint.  [default: 1]
* `--scale-to-zero-timeout INTEGER`: The duration in minutes before an inactive endpoint is scaled to zero.
* `--scaling-metric [pendingRequests|hardwareUsage]`: The metric reference for scaling.
* `--scaling-threshold FLOAT`: The scaling metric threshold used to trigger a scale up. Ignored when scaling metric is not provided.
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--custom-image TEXT`: Docker image URL for the container to run (e.g. 'nexagi/sglang:v0.5.12'). Requires '--framework custom'.
* `--engine [custom|hf-serve|llamacpp|sglang|tei|tgi|tgi-neuron|vllm|vllm-neuron]`: Managed engine image to run --custom-image with (e.g. 'vllm'). Defaults to an arbitrary container.
* `--health-route TEXT`: Health check route exposed by the container (e.g. '/health'). Requires --custom-image.
* `--port INTEGER`: Port the container listens on (e.g. 30000). Requires --custom-image.
* `--container-registry-username TEXT`: Username used to authenticate with the registry hosting --custom-image.
* `--container-registry-password TEXT`: Optional password used to authenticate with the registry hosting --custom-image.
* `--tensor-parallel-size INTEGER`: Number of accelerators to shard a single model copy across (vLLM and SGLang engines only).
* `--data-parallel-size INTEGER`: Number of model copies to run, one per accelerator (vLLM engine only).
* `--container-command TEXT`: Override the container entrypoint, as a quoted string split into tokens (e.g. "python -m sglang.launch_server").
* `--container-args TEXT`: Arguments appended to the container entrypoint, as a quoted string split into tokens (e.g. "--tp 8 --reasoning-parser qwen3").
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--type [public|authenticated|private]`: Endpoint access type. Defaults to 'authenticated' (token-gated, publicly reachable).
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints deploy my-endpoint --repo gpt2 --framework pytorch ...
  $ hf endpoints deploy my-endpoint --repo openai/gpt-oss-120b --framework custom --engine vllm --custom-image vllm/vllm-openai:v0.23.0 --tensor-parallel-size 8 ...

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints describe`

Get information about an existing endpoint.

**Usage**:

```控制台
$ hf 端点描述 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints describe my-endpoint

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints hardware`

List the hardware available to deploy an Inference Endpoint on.

Each instance type and size is listed once, with the regions it is offered in. Only the hardware
the namespace can deploy on right now is listed: offered in a region (`--region` when set), not
deprecated, and enough accelerator quota left for one replica. Use `--all` to list every one the API returns.

Quota is per namespace, so pass the same `--namespace` you will pass to `hf endpoints deploy`. Prices are in
USD, per replica per hour.

**Usage**:

```控制台
$ hf 端点硬件 [选项]
```

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--region [us|eu]`: Only show hardware offered in this region.
* `--accelerator TEXT`: Only show hardware with this accelerator (e.g. 'cpu', 'gpu', 'neuron').
* `--instance-type TEXT`: Only show hardware of this instance type (e.g. 'nvidia-l4').
* `-a, --all`: Also show hardware that cannot be deployed on right now (unavailable, deprecated or out of quota).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints hardware
  $ hf endpoints hardware --region eu --accelerator gpu

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints list`

Lists all Inference Endpoints for the given namespace. [alias: ls]

**Usage**:

```控制台
$ hf 端点列表 [选项]
```

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints ls
  $ hf endpoints ls --namespace my-org

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints list-catalog`

List the models available in the Model Catalog.

One row per recipe, i.e. per tested way of deploying a model. Deploy one with
`hf endpoints catalog deploy --recipe <RECIPE_ID>`.

**Usage**:

```控制台
$ hf 端点列表目录 [选项]
```

**Options**:

* `--accelerator [cpu|gpu|neuron]`: Only show recipes running on this accelerator.
* `--engine [llamacpp|sglang|tei|vllm]`: Only show recipes running this inference engine.
* `--license TEXT`: Only show models under this license (e.g. 'Apache 2.0').
* `--task TEXT`: Only show models for this task (e.g. 'text-generation').
* `--search TEXT`: Search query.
* `--limit INTEGER`: Limit the number of models to return.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

### `hf endpoints pause`

Pause an Inference Endpoint.

**Usage**:

```控制台
$ hf 端点暂停 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints pause my-endpoint

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints resume`

Resume an Inference Endpoint.

**Usage**:

```控制台
$ hf 端点恢复 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--fail-if-already-running`: If `True`, the method will raise an error if the Inference Endpoint is already running.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints resume my-endpoint

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints scale-to-zero`

Scale an Inference Endpoint to zero.

**Usage**:

```控制台
$ hf 端点缩放至零 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints scale-to-zero my-endpoint

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf endpoints update`

Update an existing endpoint.

**Usage**:

```控制台
$ hf 端点更新 [选项] 名称
```

**Arguments**:

* `NAME`: Endpoint name.  [required]

**Options**:

* `--namespace TEXT`: The namespace associated with the Inference Endpoint. Defaults to the current user's namespace.
* `--repo TEXT`: The name of the model repository associated with the Inference Endpoint (e.g. 'openai/gpt-oss-120b').
* `--accelerator TEXT`: The hardware accelerator to be used for inference (e.g. 'cpu').
* `--instance-size TEXT`: The size or type of the instance to be used for hosting the model (e.g. 'x4').
* `--instance-type TEXT`: The cloud instance type where the Inference Endpoint will be deployed (e.g. 'intel-icl').
* `--region [us|eu]`: Region to move the Inference Endpoint to ('us' or 'eu'). The platform picks a cloud provider and cloud region there that offers the instance.
* `--framework TEXT`: The machine learning framework used for the model (e.g. 'custom').
* `--revision TEXT`: The specific model revision to deploy on the Inference Endpoint (e.g. '6c0e6080953db56375760c0471a8c5f2929baf11').
* `--task TEXT`: The task on which to deploy the model (e.g. 'text-classification').
* `--custom-image TEXT`: Docker image URL for the container to run (e.g. 'nexagi/sglang:v0.5.12'). Replaces the image currently configured on the endpoint rather than patching it, so pass the engine and container settings you want to keep along with it, run 'hf endpoints describe NAME' first to see them.
* `--engine [custom|hf-serve|llamacpp|sglang|tei|tgi|tgi-neuron|vllm|vllm-neuron]`: Managed engine image to run --custom-image with (e.g. 'vllm'). Defaults to an arbitrary container.
* `--health-route TEXT`: Health check route exposed by the container (e.g. '/health'). Requires --custom-image.
* `--port INTEGER`: Port the container listens on (e.g. 30000). Requires --custom-image.
* `--tensor-parallel-size INTEGER`: Number of accelerators to shard a single model copy across (vLLM and SGLang engines only).
* `--data-parallel-size INTEGER`: Number of model copies to run, one per accelerator (vLLM engine only).
* `--container-command TEXT`: Override the container entrypoint, as a quoted string split into tokens (e.g. "python -m sglang.launch_server"). Replaces the current value; pass an empty string to clear it.
* `--container-args TEXT`: Arguments appended to the container entrypoint, as a quoted string split into tokens (e.g. "--enable-auto-tool-choice --tool-call-parser lfm2"). Replaces the arguments currently set on the endpoint rather than adding to them, so include the ones you want to keep, run 'hf endpoints describe NAME' first to see them. Pass an empty string to clear them.
* `--min-replica INTEGER`: The minimum number of replicas (instances) to keep running for the Inference Endpoint.
* `--max-replica INTEGER`: The maximum number of replicas (instances) to scale to for the Inference Endpoint.
* `--scale-to-zero-timeout INTEGER`: The duration in minutes before an inactive endpoint is scaled to zero.
* `--scaling-metric [pendingRequests|hardwareUsage]`: The metric reference for scaling.
* `--scaling-threshold FLOAT`: The scaling metric threshold used to trigger a scale up. Ignored when scaling metric is not provided.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf endpoints update my-endpoint --min-replica 2
  $ hf endpoints update my-endpoint --tensor-parallel-size 8
  $ hf endpoints update my-endpoint --container-args "--enable-auto-tool-choice --tool-call-parser lfm2"

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf env`

Print information about the environment.

**Usage**:

```控制台
$ hf 环境 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

## `hf extensions`

Manage hf CLI extensions. [alias: ext]

Security Warning: extensions are third-party executables or Python packages. Install only from sources you trust.

**Usage**:

```控制台
$ hf 扩展 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `exec`: Execute an installed extension.
* `install`: Install an extension from a public GitHub repository.
* `list`: List installed extension commands. [alias: ls]
* `remove`: Remove an installed extension. [alias: rm]
* `search`: Search extensions available on GitHub (tagged with 'hf-extension' topic).
* `update`: Update installed extension(s) to their latest version.

### `hf extensions exec`

Execute an installed extension.

**Usage**:

```控制台
$ hf 扩展 exec [选项] 名称
```

**Arguments**:

* `NAME`: Extension name (with or without `hf-` prefix).  [required]

**Options**:

* `--help`: Show this message and exit.

Examples
  $ hf extensions exec claude -- --help
  $ hf extensions exec claude --model zai-org/GLM-5

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf extensions install`

Install an extension from a public GitHub repository.

Security warning: this installs a third-party executable or Python package.
Install only from sources you trust.

**Usage**:

```控制台
$ hf 扩展安装 [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: GitHub extension repository in `[OWNER/]hf-<name>` format.  [required]

**Options**:

* `--force`: Overwrite if already installed.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf extensions install hf-claude
  $ hf extensions install hanouticelina/hf-claude
  $ hf extensions install alvarobartt/hf-mem

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf extensions list`

List installed extension commands. [alias: ls]

**Usage**:

```控制台
$ hf 扩展列表 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf extensions list

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf extensions remove`

Remove an installed extension. [alias: rm]

**Usage**:

```控制台$ hf 扩展删除 [选项] 名称
```

**Arguments**:

* `NAME`: Extension name to remove (with or without `hf-` prefix).  [required]

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf extensions remove claude

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf extensions search`

Search extensions available on GitHub (tagged with 'hf-extension' topic).

**Usage**:

```控制台
$ hf 扩展搜索 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf extensions search

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf extensions update`

Update installed extension(s) to their latest version.

**Usage**:

```控制台
$ hf 扩展更新 [选项] [名称]
```

**Arguments**:

* `[NAME]`: Extension to update (with or without `hf-` prefix, optionally as `OWNER/hf-<name>`). If omitted, all installed extensions are checked and the outdated ones are updated.

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf extensions update
  $ hf extensions update hf-claude
  $ hf extensions update alvarobartt/hf-mem

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf jobs`

Run and manage Jobs on the Hub.

**Usage**:

```控制台
$ hf jobs [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `cancel`: Cancel a Job
* `expose`: Replace exposed ports on a running Job.
* `hardware`: List available hardware options for Jobs
* `inspect`: Display detailed information on one or more Jobs
* `labels`: Update labels on a Job.
* `list`: List Jobs. [alias: ls, ps]
* `logs`: Fetch the logs of a Job.
* `rerun`: Run a new Job with an existing Job's spec.
* `run`: Run a Job.
* `scheduled`: Create and manage scheduled Jobs on the Hub.
* `ssh`: SSH into a running Job.
* `stats`: Fetch the resource usage statistics and metrics of Jobs.
* `uv`: Run UV scripts (Python with inline dependencies) on HF infrastructure.
* `wait`: Wait for one or more Jobs to reach a terminal state.

### `hf jobs cancel`

Cancel a Job

**Usage**:

```控制台
$ hf 作业取消 [选项] JOB_ID
```

**Arguments**:

* `JOB_ID`: Job ID (or 'namespace/job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs cancel <job_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs expose`

Replace exposed ports on a running Job.

**Usage**:

```控制台
$ hf 作业公开 [选项] JOB_ID [端口]...
```

**Arguments**:

* `JOB_ID`: Job ID (or 'namespace/job_id')  [required]
* `[PORTS]...`: Ports to expose through the jobs proxy. Access requires an HF token with read access to the job's namespace.

**Options**:

* `--public INTEGER`: Expose a port without authentication. Repeat the flag for multiple ports. No need to also pass the port as a positional argument.
* `--clear`: Close all exposed ports.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs expose <job_id> 8000
  $ hf jobs expose <job_id> 8000 --public 9000
  $ hf jobs expose <job_id> --clear

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs hardware`

List available hardware options for Jobs

**Usage**:

```控制台
$ hf 作业硬件 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs hardware

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs inspect`

Display detailed information on one or more Jobs

**Usage**:

```控制台
$ hf 作业检查 [选项] JOB_IDS...
```

**Arguments**:

* `JOB_IDS...`: Job IDs to inspect (or 'namespace/job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs inspect <job_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs labels`

Update labels on a Job. Passing --label replaces all existing labels; passing --name alone keeps them.

**Usage**:

```控制台
$ hf 作业标签 [选项] JOB_ID
```

**Arguments**:

* `JOB_ID`: Job ID (or 'namespace/job_id')  [required]

**Options**:

* `--name TEXT`: Name the Job. Stored as the `name` label. Names do not have to be unique. Defaults to the image or script name plus a short hash of the resolved launch configuration.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `--clear`: Remove all labels from the job.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs labels <job_id> --name training-v2
  $ hf jobs labels <job_id> --label env=prod --label team=ml
  $ hf jobs labels <job_id> --clear

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs list | ls | ps`

List Jobs.

Use `--status` to filter by status (see [JobStage](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobStage) for possible values) and `--label` to filter by `key=value`
labels. A Job must match every filter to be listed.

**Usage**:

```控制台
$ hf 职位列表 | LS | ps [选项]
```

**Options**:

* `-a, --all`: Show all Jobs (default shows running and scheduling). Cannot be combined with --status.
* `--status [COMPLETED|CANCELED|ERROR|DELETED|SCHEDULING|RUNNING]`: Only show Jobs with the given status. Comma-separated or repeated, e.g. `--status running,scheduling`.
* `-l, --label TEXT`: Only show Jobs with the given `key=value` label. Repeat to require several labels, e.g. `--label env=prod --label team=ml`.
* `--name TEXT`: Only show Jobs with the given name (shortcut for `--label name=NAME`).
* `--limit INTEGER`: Maximum number of Jobs to display. Set to 0 to show all (no limit).  [default: 100]
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs ls
  $ hf jobs ls -a
  $ hf jobs ls --status running,scheduling
  $ hf jobs ls --name training-v2
  $ hf jobs ls --label env=prod --label team=ml
  $ hf jobs ls --all --label hf-sandbox=1

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs logs`

Fetch the logs of a Job.

By default, prints currently available logs and exits (non-blocking).
Use --follow/-f to stream logs in real-time until the job completes.
Use --tail/-n to limit the number of lines returned (server-side when supported).

Note: following exits when the log stream ends, regardless of whether the Job
succeeded or failed. Run `hf jobs inspect <job_id>` to check the final status.

**Usage**:

```控制台
$ hf 作业日志 [选项] JOB_ID
```

**Arguments**:

* `JOB_ID`: Job ID (or 'namespace/job_id')  [required]

**Options**:

* `-f, --follow`: Follow log output (stream until the job completes). Without this flag, only currently available logs are printed.
* `-n, --tail INTEGER`: Number of lines to show from the end of the logs. When combined with --follow, starts streaming from the last N lines.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs logs <job_id>
  $ hf jobs logs -f <job_id>
  $ hf jobs logs --tail 20 <job_id>
  $ hf jobs logs -f --tail 100 <job_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs rerun`

Run a new Job with an existing Job's spec.

**Usage**:

```控制台
$ hf 作业重新运行 [选项] JOB_ID
```

**Arguments**:

* `JOB_ID`: Job ID (or 'namespace/job_id')  [required]

**Options**:

* `-d, --detach`: Run the Job in the background and print the Job ID.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs rerun <job_id>
  $ hf jobs rerun --detach <job_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs run`

Run a Job.

**Usage**:

```控制台
$ hf jobs run [选项] 图像命令...
```

**Arguments**:

* `IMAGE`: The Docker image to use.  [required]
* `COMMAND...`: The command to run.  [required]

**Options**:

* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--name TEXT`: Name the Job. Stored as the `name` label. Names do not have to be unique. Defaults to the image or script name plus a short hash of the resolved launch configuration.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro|:rw] or LOCAL_DIR:/MOUNT_PATH[:ro|:rw]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. A local directory source is first synced to a bucket and mounted read-only by default. E.g. -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro or -v ./inputs:/inputs
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--flavor [cpu-basic|cpu-upgrade|cpu-performance|cpu-xl|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|h200|h200x2|h200x4|h200x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Flavor for the hardware. Run 'hf jobs hardware' to list available flavors. Defaults to `cpu-basic`.
* `--timeout TEXT`: Max duration: int with s (seconds, default), m (minutes), h (hours) or d (days).
* `--scheduling-timeout TEXT`: Max time to wait for hardware before the Job fails: int with s (seconds, default), m (minutes), h (hours) or d (days). Between 5s and 1d.
* `--attempts INTEGER RANGE`: Maximum attempts, including the first run. Defaults to 1.  [x>=1]
* `-d, --detach`: Run the Job in the background and print the Job ID.
* `--dry-run`: Print the resolved Job configuration without submitting the Job.
* `--expose INTEGER`: Expose a container port through the jobs proxy. Repeat the flag for multiple ports (e.g. `--expose 8000 --expose 8001`). Each exposed port is reachable on the public jobs domain; access requires an HF token with read access to the job's namespace.
* `--expose-public INTEGER`: Expose a container port through the jobs proxy without authentication. Repeat the flag for multiple ports. No need to also pass the port with `--expose`.
* `--ssh`: Make the job's container reachable over SSH. Connect with `hf jobs ssh <job_id>`. Requires an SSH public key registered on https://huggingface.co/settings/keys.
* `--network-group TEXT`: Join a network group. Jobs in the same namespace and resource group sharing a group are placed together and reach each other on every port. Inside each member, `$HF_NETWORK_GROUP_HOSTNAME` resolves to every member. Lowercase alphanumerics and dashes, 46 characters max.
* `--network-alias TEXT`: Claim an alias in the network group. Members reach the jobs claiming it at `${HF_NETWORK_GROUP_PREFIX}<alias>`. Repeat the flag for several aliases. Lowercase alphanumerics and dashes, 34 characters max, unique within the job. Requires `--network-group`.
* `--resource-group-id TEXT`: The ID of the resource group to create the Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--format [agent|auto|human|json|quiet]`: Output format. Defaults to 'auto' which picks 'agent' or 'human' based on the terminal.
* `--json`: JSON output. Equivalent to '--format json'.
* `-q, --quiet`: Quiet output (one ID per line). Equivalent to '--format quiet'.
* `--help`: Show this message and exit.

Examples
  $ hf jobs run --name hello-world python:3.12 python -c 'print("Hello!")'
  $ hf jobs run --detach python:3.12 python script.py
  $ hf jobs run -e FOO=foo python:3.12 python script.py
  $ hf jobs run --secrets HF_TOKEN python:3.12 python script.py
  $ hf jobs run -v hf://org/my-model:/data -v hf://buckets/org/b:/mnt python:3.12 python script.py

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs scheduled`

Create and manage scheduled Jobs on the Hub.

**Usage**:

```控制台
$ hf 作业计划 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `delete`: Delete a scheduled Job.
* `inspect`: Display detailed information on one or more scheduled Jobs
* `labels`: Update labels on a scheduled Job.
* `list`: List scheduled Jobs. [alias: ls, ps]
* `reschedule`: Change when a scheduled Job runs.
* `resume`: Resume (unpause) a scheduled Job.
* `run`: Schedule a Job.
* `suspend`: Suspend (pause) a scheduled Job.
* `trigger`: Trigger a scheduled Job to run immediately (does not change the schedule).
* `uv`: Schedule UV scripts on HF infrastructure.

#### `hf jobs scheduled delete`

Delete a scheduled Job.

**Usage**:

```控制台
$ hf 作业计划删除 [选项] SCHEDULED_JOB_ID
```

**Arguments**:

* `SCHEDULED_JOB_ID`: Scheduled Job ID (or 'namespace/scheduled_job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled delete <id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled inspect`

Display detailed information on one or more scheduled Jobs

**Usage**:

```控制台
$ hf 作业计划检查 [选项] SCHEDULED_JOB_IDS...
```

**Arguments**:

* `SCHEDULED_JOB_IDS...`: Scheduled Job IDs to inspect (or 'namespace/scheduled_job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled inspect <id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled labels`

Update labels on a scheduled Job. Passing --label replaces all existing labels; passing --name alone keeps them.

**Usage**:

```控制台
$ hf 作业计划标签 [选项] SCHEDULED_JOB_ID
```

**Arguments**:

* `SCHEDULED_JOB_ID`: Scheduled Job ID (or 'namespace/scheduled_job_id')  [required]

**Options**:

* `--name TEXT`: Name the Job. Stored as the `name` label. Names do not have to be unique. Defaults to the image or script name plus a short hash of the resolved launch configuration.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `--clear`: Remove all labels from the scheduled job.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled labels <id> --name daily-script
  $ hf jobs scheduled labels <id> --label env=prod --label team=ml
  $ hf jobs scheduled labels <id> --clear

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled list | ls | ps`

List scheduled Jobs.

Use `--status` to filter by status (`active` or `suspended`) and `--label` to filter by `key=value` labels.
A scheduled Job must match every filter to be listed.

**Usage**:

```控制台
$ hf 工作安排列表 | LS | ps [选项]
```

**Options**:

* `-a, --all`: Show all scheduled Jobs (default hides suspended). Cannot be combined with --status.
* `--status [active|suspended]`: Only show scheduled Jobs with the given status. Comma-separated or repeated, e.g. `--status suspended`.
* `-l, --label TEXT`: Only show scheduled Jobs with the given `key=value` label. Repeat to require several labels, e.g. `--label env=prod --label team=ml`.
* `--name TEXT`: Only show scheduled Jobs with the given name (shortcut for `--label name=NAME`).
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled ls
  $ hf jobs scheduled ls -a
  $ hf jobs scheduled ls --status suspended
  $ hf jobs scheduled ls --name daily-script
  $ hf jobs scheduled ls --label env=prod --label team=ml

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled reschedule`

Change when a scheduled Job runs.

**Usage**:

```控制台
$ hf 作业计划重新安排 [选项] SCHEDULED_JOB_ID SCHEDULE
```

**Arguments**:

* `SCHEDULED_JOB_ID`: Scheduled Job ID (or 'namespace/scheduled_job_id')  [required]
* `SCHEDULE`: One of @annually, @yearly, @monthly, @weekly, @daily, @hourly, or a CRON schedule expression.  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled reschedule <id> "0 9 * * 1"

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled resume`

Resume (unpause) a scheduled Job.

**Usage**:

```控制台
$ hf 作业计划恢复 [选项] SCHEDULED_JOB_ID
```

**Arguments**:

* `SCHEDULED_JOB_ID`: Scheduled Job ID (or 'namespace/scheduled_job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled resume <id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled run`

Schedule a Job.

**Usage**:

```控制台
$ hf 作业计划运行 [选项] 计划图像命令...```

**Arguments**:

* `SCHEDULE`: One of @annually, @yearly, @monthly, @weekly, @daily, @hourly, or a CRON schedule expression.  [required]
* `IMAGE`: The Docker image to use.  [required]
* `COMMAND...`: The command to run.  [required]

**Options**:

* `--suspend / --no-suspend`: Suspend (pause) the scheduled Job
* `--concurrency / --no-concurrency`: Allow multiple instances of this Job to run concurrently
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--name TEXT`: Name the Job. Stored as the `name` label. Names do not have to be unique. Defaults to the image or script name plus a short hash of the resolved launch configuration.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro|:rw] or LOCAL_DIR:/MOUNT_PATH[:ro|:rw]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. A local directory source is first synced to a bucket and mounted read-only by default. E.g. -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro or -v ./inputs:/inputs
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--flavor [cpu-basic|cpu-upgrade|cpu-performance|cpu-xl|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|h200|h200x2|h200x4|h200x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Flavor for the hardware. Run 'hf jobs hardware' to list available flavors. Defaults to `cpu-basic`.
* `--timeout TEXT`: Max duration: int with s (seconds, default), m (minutes), h (hours) or d (days).
* `--scheduling-timeout TEXT`: Max time to wait for hardware before the Job fails: int with s (seconds, default), m (minutes), h (hours) or d (days). Between 5s and 1d.
* `--attempts INTEGER RANGE`: Maximum attempts, including the first run. Defaults to 1.  [x>=1]
* `--dry-run`: Print the resolved Job configuration without submitting the Job.
* `--expose INTEGER`: Expose a container port through the jobs proxy. Repeat the flag for multiple ports (e.g. `--expose 8000 --expose 8001`). Each exposed port is reachable on the public jobs domain; access requires an HF token with read access to the job's namespace.
* `--expose-public INTEGER`: Expose a container port through the jobs proxy without authentication. Repeat the flag for multiple ports. No need to also pass the port with `--expose`.
* `--resource-group-id TEXT`: The ID of the resource group to create the Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--format [agent|auto|human|json|quiet]`: Output format. Defaults to 'auto' which picks 'agent' or 'human' based on the terminal.
* `--json`: JSON output. Equivalent to '--format json'.
* `-q, --quiet`: Quiet output (one ID per line). Equivalent to '--format quiet'.
* `--help`: Show this message and exit.

Examples
  $ hf jobs scheduled run "0 0 * * *" --name daily-script python:3.12 python script.py

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled suspend`

Suspend (pause) a scheduled Job.

**Usage**:

```控制台
$ hf 作业计划挂起 [选项] SCHEDULED_JOB_ID
```

**Arguments**:

* `SCHEDULED_JOB_ID`: Scheduled Job ID (or 'namespace/scheduled_job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled suspend <id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled trigger`

Trigger a scheduled Job to run immediately (does not change the schedule).

**Usage**:

```控制台
$ hf 作业计划触发器 [OPTIONS] SCHEDULED_JOB_ID
```

**Arguments**:

* `SCHEDULED_JOB_ID`: Scheduled Job ID (or 'namespace/scheduled_job_id')  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs scheduled trigger <id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf jobs scheduled uv`

Schedule UV scripts on HF infrastructure.

**Usage**:

```控制台
$ hf 作业计划 uv [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `run`: Run a UV script (local file or URL) on HF infrastructure

##### `hf jobs scheduled uv run`

Run a UV script (local file or URL) on HF infrastructure

**Usage**:

```控制台
$ hf 作业计划 uv 运行 [选项] 计划脚本 [SCRIPT_ARGS]...
```

**Arguments**:

* `SCHEDULE`: One of @annually, @yearly, @monthly, @weekly, @daily, @hourly, or a CRON schedule expression.  [required]
* `SCRIPT`: UV script to run (local file or URL)  [required]
* `[SCRIPT_ARGS]...`: Arguments for the script

**Options**:

* `--suspend / --no-suspend`: Suspend (pause) the scheduled Job
* `--concurrency / --no-concurrency`: Allow multiple instances of this Job to run concurrently
* `--image TEXT`: Use a custom Docker image with `uv` installed.
* `--flavor [cpu-basic|cpu-upgrade|cpu-performance|cpu-xl|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|h200|h200x2|h200x4|h200x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Flavor for the hardware. Run 'hf jobs hardware' to list available flavors. Defaults to `cpu-basic`.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--name TEXT`: Name the Job. Stored as the `name` label. Names do not have to be unique. Defaults to the image or script name plus a short hash of the resolved launch configuration.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro|:rw] or LOCAL_DIR:/MOUNT_PATH[:ro|:rw]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. A local directory source is first synced to a bucket and mounted read-only by default. E.g. -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro or -v ./inputs:/inputs
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--timeout TEXT`: Max duration: int with s (seconds, default), m (minutes), h (hours) or d (days).
* `--scheduling-timeout TEXT`: Max time to wait for hardware before the Job fails: int with s (seconds, default), m (minutes), h (hours) or d (days). Between 5s and 1d.
* `--attempts INTEGER RANGE`: Maximum attempts, including the first run. Defaults to 1.  [x>=1]
* `--dry-run`: Print the resolved Job configuration without submitting the Job.
* `--expose INTEGER`: Expose a container port through the jobs proxy. Repeat the flag for multiple ports (e.g. `--expose 8000 --expose 8001`). Each exposed port is reachable on the public jobs domain; access requires an HF token with read access to the job's namespace.
* `--expose-public INTEGER`: Expose a container port through the jobs proxy without authentication. Repeat the flag for multiple ports. No need to also pass the port with `--expose`.
* `--resource-group-id TEXT`: The ID of the resource group to create the Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--with TEXT`: Run with the given packages installed
* `-p, --python TEXT`: The Python interpreter to use for the run environment
* `--format [agent|auto|human|json|quiet]`: Output format. Defaults to 'auto' which picks 'agent' or 'human' based on the terminal.
* `--json`: JSON output. Equivalent to '--format json'.
* `-q, --quiet`: Quiet output (one ID per line). Equivalent to '--format quiet'.
* `--help`: Show this message and exit.

Examples
  $ hf jobs scheduled uv run "0 0 * * *" --name daily-script script.py
  $ hf jobs scheduled uv run "0 0 * * *" script.py --with pandas

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs ssh`

SSH into a running Job.

If the Job is not yet running, waits until it reaches the RUNNING state before
connecting. Requires the Job to be started with SSH enabled (`hf jobs run --ssh ...`)
and your SSH public key to be registered at https://huggingface.co/settings/keys.

**Usage**:

```控制台
$ hf jobs ssh [选项] JOB_ID
```

**Arguments**:

* `JOB_ID`: Job ID (or 'namespace/job_id')  [required]

**Options**:

* `-i, --identity-file PATH`: Path to the SSH identity file (forwarded to `ssh -i`).
* `--dry-run`: Print the SSH command instead of running it.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs ssh <job_id>
  $ hf jobs ssh <job_id> --dry-run
  $ hf jobs ssh <job_id> -i ~/.ssh/id_ed25519

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs stats`

Fetch the resource usage statistics and metrics of Jobs.

By default, prints a snapshot of the current stats and exits (non-blocking).
Use --follow/-f to display live stats until the Jobs complete.

**Usage**:

```控制台
$ hf 作业统计信息 [选项] [JOB_IDS]...
```

**Arguments**:

* `[JOB_IDS]...`: Job IDs (or 'namespace/job_id')

**Options**:

* `-f, --follow`: Follow stats output (live view until the Jobs complete). Without this flag, a single snapshot is printed.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs stats
  $ hf jobs stats <job_id>
  $ hf jobs stats -f <job_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs uv`

Run UV scripts (Python with inline dependencies) on HF infrastructure.

**Usage**:

```控制台
$ hf jobs uv [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `run`: Run a UV script (local file or URL) on HF infrastructure

#### `hf jobs uv run`

Run a UV script (local file or URL) on HF infrastructure

**Usage**:

```控制台
$ hf jobs uv run [选项] SCRIPT [SCRIPT_ARGS]...
```

**Arguments**:

* `SCRIPT`: UV script to run (local file or URL)  [required]
* `[SCRIPT_ARGS]...`: Arguments for the script

**Options**:

* `--image TEXT`: Use a custom Docker image with `uv` installed.
* `--flavor [cpu-basic|cpu-upgrade|cpu-performance|cpu-xl|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|h200|h200x2|h200x4|h200x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Flavor for the hardware. Run 'hf jobs hardware' to list available flavors. Defaults to `cpu-basic`.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--name TEXT`: Name the Job. Stored as the `name` label. Names do not have to be unique. Defaults to the image or script name plus a short hash of the resolved launch configuration.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro|:rw] or LOCAL_DIR:/MOUNT_PATH[:ro|:rw]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. A local directory source is first synced to a bucket and mounted read-only by default. E.g. -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro or -v ./inputs:/inputs
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--timeout TEXT`: Max duration: int with s (seconds, default), m (minutes), h (hours) or d (days).
* `--scheduling-timeout TEXT`: Max time to wait for hardware before the Job fails: int with s (seconds, default), m (minutes), h (hours) or d (days). Between 5s and 1d.
* `--attempts INTEGER RANGE`: Maximum attempts, including the first run. Defaults to 1.  [x>=1]
* `-d, --detach`: Run the Job in the background and print the Job ID.
* `--dry-run`: Print the resolved Job configuration without submitting the Job.
* `--expose INTEGER`: Expose a container port through the jobs proxy. Repeat the flag for multiple ports (e.g. `--expose 8000 --expose 8001`). Each exposed port is reachable on the public jobs domain; access requires an HF token with read access to the job's namespace.
* `--expose-public INTEGER`: Expose a container port through the jobs proxy without authentication. Repeat the flag for multiple ports. No need to also pass the port with `--expose`.
* `--ssh`: Make the job's container reachable over SSH. Connect with `hf jobs ssh <job_id>`. Requires an SSH public key registered on https://huggingface.co/settings/keys.
* `--network-group TEXT`: Join a network group. Jobs in the same namespace and resource group sharing a group are placed together and reach each other on every port. Inside each member, `$HF_NETWORK_GROUP_HOSTNAME` resolves to every member. Lowercase alphanumerics and dashes, 46 characters max.
* `--network-alias TEXT`: Claim an alias in the network group. Members reach the jobs claiming it at `${HF_NETWORK_GROUP_PREFIX}<alias>`. Repeat the flag for several aliases. Lowercase alphanumerics and dashes, 34 characters max, unique within the job. Requires `--network-group`.
* `--resource-group-id TEXT`: The ID of the resource group to create the Job in. Used to control access to resources within an organization and for cost attribution/spending-limit features.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--with TEXT`: Run with the given packages installed
* `-p, --python TEXT`: The Python interpreter to use for the run environment
* `--format [agent|auto|human|json|quiet]`: Output format. Defaults to 'auto' which picks 'agent' or 'human' based on the terminal.
* `--json`: JSON output. Equivalent to '--format json'.
* `-q, --quiet`: Quiet output (one ID per line). Equivalent to '--format quiet'.
* `--help`: Show this message and exit.

Examples
  $ hf jobs uv run --name my-script my_script.py
  $ hf jobs uv run --detach my_script.py
  $ hf jobs uv run --flavor a10g-small ml_training.py
  $ hf jobs uv run --with transformers train.py
  $ hf jobs uv run -v hf://org/my-model:/data -v hf://buckets/org/b:/mnt script.py
  $ hf jobs uv run --dry-run script.py

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf jobs wait`

Wait for one or more Jobs to reach a terminal state.

Blocks until every Job has finished, then exits with code 0 if all Jobs completed
successfully, or a non-zero exit code if any Job was canceled, errored or deleted.

All Jobs must belong to the same namespace.

**Usage**:

```控制台
$ hf jobs wait [选项] JOB_IDS...
```

**Arguments**:

* `JOB_IDS...`: Job IDs to wait for (or 'namespace/job_id').  [required]

**Options**:

* `--timeout TEXT`: Max time to wait: int with s (seconds, default), m (minutes), h (hours) or d (days).
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf jobs wait <job_id>
  $ hf jobs wait <job_id_1> <job_id_2>
  $ hf jobs ls -q | xargs hf jobs wait

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf lfs-enable-largefiles`

Configure your repository to enable upload of files > 5GB.

This command sets up git-lfs to use the custom multipart transfer agent
which enables efficient uploading of large files in chunks.

**Usage**:

```控制台
$ hf lfs-enable-largefiles [选项] 路径
```

**Arguments**:

* `PATH`: Local path to repository you want to configure.  [required]

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

## `hf lfs-multipart-upload`

Internal git-lfs custom transfer agent for multipart uploads.

This function implements the custom transfer protocol for git-lfs multipart uploads.
Handles chunked uploads of large files to Hugging Face Hub.

**Usage**:

```控制台
$ hf lfs-multipart-upload [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

## `hf models`

Interact with models on the Hub.

**Usage**:

```控制台
$ hf 模型 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `card`: Get the model card (README) for a model on the Hub.
* `info`: Get info about a model on the Hub.
* `list`: List models on the Hub, or files in a model repo. [alias: ls]

### `hf models card`

Get the model card (README) for a model on the Hub.

**Usage**:

```控制台
$ hf 型号卡 [选项] MODEL_ID
```

**Arguments**:

* `MODEL_ID`: The model ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--metadata`: Output only the metadata from the card.
* `--text`: Output only the text body (no metadata).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf models card google/gemma-4-31B-it
  $ hf models card google/gemma-4-31B-it --metadata
  $ hf models card google/gemma-4-31B-it --metadata --format json
  $ hf models card google/gemma-4-31B-it --text

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf models info`

Get info about a model on the Hub.

**Usage**:

```控制台
$ hf 型号信息 [选项] MODEL_ID
```

**Arguments**:

* `MODEL_ID`: The model ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--expand TEXT`: Comma-separated properties to return. When used, only the listed properties (and id) are returned. Example: '--expand=downloads,likes,tags'. Valid: author, baseModels, cardData, childrenModelCount, config, createdAt, disabled, downloads, downloadsAllTime, evalResults, gated, gguf, inference, inferenceProviderMapping, lastModified, library_name, likes, mask_token, model-index, pipeline_tag, private, resourceGroup, safetensors, sha, siblings, spaces, tags, transformersInfo, trendingScore, usedStorage, widgetData.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf models info meta-llama/Llama-3.2-1B-Instruct
  $ hf models info Qwen/Qwen3.5-9B --expand downloads,likes,tags

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf models list`

List models on the Hub, or files in a model repo. [alias: ls]

When called with no argument, lists models on the Hub.
When called with a model ID, lists files in that model repo.

**Usage**:

```控制台
$ hf 型号列表 [选项] [REPO_ID]
```

**Arguments**:

* `[REPO_ID]`: Model ID (e.g. `username/repo-name`) to list files from. If omitted, lists models.

**Options**:

* `--search TEXT`: Search query.
* `--author TEXT`: Filter by author or organization.
* `--filter TEXT`: Filter by tags (e.g. 'text-classification'). Can be used multiple times.
* `--pipeline-tag TEXT`: Filter by pipeline tag (canonical task), e.g. 'summarization'.
* `--gated / --no-gated`: Filter by gated status. '--gated' for gated only, '--no-gated' for non-gated only.
* `--apps TEXT`: Filter by app(s) that can run the model, e.g. 'ollama' or 'vllm'.
* `--num-parameters TEXT`: Filter by parameter count, e.g. 'min:6B,max:128B'.
* `--inference-provider [deepinfra|fal-ai|hf-inference|openai|replicate|wavespeed]`: Filter by inference provider(s) serving the model, e.g. 'fal-ai'.
* `--warm`: Only list models currently served by at least one inference provider.
* `--sort [created_at|downloads|last_modified|likes|trending_score]`: Sort results.
* `--limit INTEGER`: Limit the number of results.  [default: 30]
* `--expand TEXT`: Comma-separated properties to return. When used, only the listed properties (and id) are returned. Example: '--expand=downloads,likes,tags'. Valid: author, baseModels, cardData, childrenModelCount, config, createdAt, disabled, downloads, downloadsAllTime, evalResults, gated, gguf, inference, inferenceProviderMapping, lastModified, library_name, likes, mask_token, model-index, pipeline_tag, private, resourceGroup, safetensors, sha, siblings, spaces, tags, transformersInfo, trendingScore, usedStorage, widgetData.
* `-h, --human-readable`: Show sizes in human readable format (only for listing files).
* `--tree`: List files in tree format (only for listing files).
* `-R, --recursive`: List files recursively (only for listing files).
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf models ls --sort downloads --limit 10
  $ hf models ls --search "llama" --author meta-llama
  $ hf models ls --pipeline-tag text-generation --warm
  $ hf models ls --num-parameters min:6B,max:128B --sort likes
  $ hf models ls --no-gated --author google
  $ hf models ls --apps llama.cpp --apps vllm
  $ hf models ls --inference-provider fal-ai --sort downloads
  $ hf models ls --warm --search llama
  $ hf models ls meta-llama/Llama-3.2-1B-Instruct
  $ hf models ls meta-llama/Llama-3.2-1B-Instruct -R
  $ hf models ls meta-llama/Llama-3.2-1B-Instruct --tree -h

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf papers`

Interact with papers on the Hub.

**Usage**:

```控制台
$ hf 论文 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `info`: Get info about a paper on the Hub.
* `list`: List daily papers on the Hub. [alias: ls]
* `read`: Read a paper as markdown.
* `search`: Search papers on the Hub.

### `hf papers info`

Get info about a paper on the Hub.

**Usage**:

```控制台
$ hf 论文信息 [选项] PAPER_ID
```

**Arguments**:

* `PAPER_ID`: The arXiv paper ID (e.g. '2502.08025').  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf papers info 2601.15621

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf papers list`

List daily papers on the Hub. [alias: ls]

**Usage**:

```控制台
$ hf 论文列表 [选项]
```

**Options**:

* `--date TEXT`: Date in ISO format (YYYY-MM-DD) or 'today'.
* `--week TEXT`: ISO week to filter by, e.g. '2025-W09'.
* `--month TEXT`: Month to filter by in ISO format (YYYY-MM), e.g. '2025-02'.
* `--submitter TEXT`: Filter by username of the submitter.
* `--sort [publishedAt|trending]`: Sort results.
* `--limit INTEGER`: Limit the number of results.  [default: 50]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf papers ls
  $ hf papers ls --sort trending
  $ hf papers ls --date 2025-01-23
  $ hf papers ls --week 2025-W09
  $ hf papers ls --submitter akhaliq
  $ hf papers ls --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf papers read`

Read a paper as markdown.

**Usage**:

```控制台
$ hf 论文已读 [OPTIONS] PAPER_ID
```

**Arguments**:

* `PAPER_ID`: The arXiv paper ID (e.g. '2502.08025').  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf papers read 2601.15621

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf papers search`

Search papers on the Hub.

**Usage**:

```控制台
$ hf 论文搜索 [选项] 查询
```

**Arguments**:

* `QUERY`: Search query string.  [required]

**Options**:

* `--limit INTEGER`: Limit the number of results.  [default: 20]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf papers search "vision language"
  $ hf papers search "attention mechanism" --limit 10
  $ hf papers search "diffusion" --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf repos`

Manage repos on the Hub.

**Usage**:

```控制台
$ hf repos [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `branch`: Manage branches for a repo on the Hub.
* `cp`: Copy files between local paths, repositories, and buckets.
* `create`: Create a new repo on the Hub.
* `delete`: Delete a repo from the Hub.
* `delete-files`: Delete files from a repo on the Hub.
* `duplicate`: Duplicate a repo on the Hub (model, dataset, or Space).
* `list`: List all repos (models, datasets, spaces, buckets) with storage info. [alias: ls]
* `move`: Move a repository from a namespace to another namespace.
* `settings`: Update the settings of a repository.
* `tag`: Manage tags for a repo on the Hub.

### `hf repos branch`

Manage branches for a repo on the Hub.

**Usage**:

```控制台$ hf repos 分支 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `create`: Create a new branch for a repo on the Hub.
* `delete`: Delete a branch from a repo on the Hub.

#### `hf repos branch create`

Create a new branch for a repo on the Hub.

**Usage**:

```控制台
$ hf repos 分支创建 [选项] REPO_ID 分支
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `BRANCH`: The name of the branch to create.  [required]

**Options**:

* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--exist-ok / --no-exist-ok`: If set to True, do not raise an error if branch already exists.  [default: no-exist-ok]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos branch create my-model dev
  $ hf repos branch create my-model dev --revision abc123

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf repos branch delete`

Delete a branch from a repo on the Hub.

**Usage**:

```控制台
$ hf repos 分支删除 [OPTIONS] REPO_ID BRANCH
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `BRANCH`: The name of the branch to delete.  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos branch delete my-model dev

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos cp`

Copy files between local paths, repositories, and buckets.

Handles uploads (local/stdin -> repo/bucket), downloads (repo/bucket -> local/stdout) and
remote-to-remote copies (repo/bucket -> repo/bucket). Bucket-to-repo and local-to-local
copies are not supported. For directories, use `hf upload`/`hf download` (repos) or
`hf buckets sync` (buckets). Remote-to-remote copies only work within the same storage
region (https://huggingface.co/docs/hub/storage-regions).

**Usage**:

```控制台
$ hf repos cp [选项] SRC [DST]
```

**Arguments**:

* `SRC`: Source: local file, hf:// URI (repo or bucket), or - for stdin.  [required]
* `[DST]`: Destination: local path, hf:// URI (repo or bucket), or - for stdout.

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos cp hf://username/my-model/config.json config.json
  $ hf repos cp hf://datasets/username/my-dataset/data.csv data/
  $ hf repos cp hf://username/my-model/config.json -
  $ hf repos cp model.safetensors hf://username/my-model/model.safetensors
  $ hf repos cp config.json hf://username/my-model/logs/
  $ hf repos cp - hf://username/my-model/config.json
  $ hf repos cp hf://username/source-model/config.json hf://username/dest-model/config.json
  $ hf repos cp hf://datasets/username/my-dataset/processed/ hf://datasets/username/dest-dataset/processed/
  $ hf repos cp hf://username/my-model/logs/ hf://username/archive-model/logs/

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos create`

Create a new repo on the Hub.

**Usage**:

```控制台
$ hf repos create [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--sdk, --space-sdk TEXT`: Hugging Face Spaces SDK type. Required when --type is set to 'space'.
* `--template TEXT`: Create a Space from an official template. Pass a template repo id (e.g. 'SpacesExamples/jupyterlab') or its short name (e.g. 'JupyterLab'). List available templates with `hf spaces templates`. Spaces only.
* `--private / --no-private`: Whether to create a private repo if repo doesn't exist on the Hub. Ignored if the repo already exists.
* `--public`: Whether to make the repo public. Ignored if the repo already exists.
* `--protected`: Whether to make the Space protected (Spaces only). Ignored if the repo already exists.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--exist-ok / --no-exist-ok`: Do not raise an error if repo already exists.  [default: no-exist-ok]
* `--resource-group-id TEXT`: Resource group in which to create the repo. Resource groups is only available for Enterprise Hub organizations.
* `--region [us|eu]`: Cloud region in which to create the repo. Can be one of 'us' or 'eu'. Requires Team plan or above.
* `--flavor [cpu-basic|cpu-upgrade|zero-a10g|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Space hardware flavor (e.g. 'cpu-basic', 't4-medium', 'l4x4'). Only for Spaces.
* `--sleep-time INTEGER`: Seconds of inactivity before the Space is put to sleep. Use -1 to disable. Only for Spaces.
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. E.g. -v hf://org/m:/data or -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos create my-model
  $ hf repos create my-dataset --repo-type dataset --private
  $ hf repos create my-space --type space --sdk gradio --flavor t4-medium --secrets HF_TOKEN -e THEME=dark --protected
  $ hf repos create my-jupyterlab --type space --template SpacesExamples/jupyterlab
  $ hf repos create my-space --type space --sdk gradio -v hf://org/my-model:/models -v hf://buckets/org/b:/data
  $ hf repos create my-model --region us

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos delete`

Delete a repo from the Hub. This is an irreversible operation.

**Usage**:

```控制台
$ hf repos 删除 [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--missing-ok / --no-missing-ok`: If set to True, do not raise an error if repo does not exist.  [default: no-missing-ok]
* `-y, --yes`: Answer Yes to prompt automatically.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos delete my-model

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos delete-files`

Delete files from a repo on the Hub.

**Usage**:

```控制台
$ hf repos 删除文件 [选项] REPO_ID 模式...
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `PATTERNS...`: Glob patterns to match files to delete. Based on fnmatch, '*' matches files recursively.  [required]

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--commit-message TEXT`: The summary / title / first line of the generated commit.
* `--commit-description TEXT`: The description of the generated commit.
* `--create-pr / --no-create-pr`: Whether to create a new Pull Request for these changes.  [default: no-create-pr]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos delete-files my-model file.txt
  $ hf repos delete-files my-model "*.json"
  $ hf repos delete-files my-model folder/

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos duplicate`

Duplicate a repo on the Hub (model, dataset, or Space).

**Usage**:

```控制台
$ hf repos 重复 [选项] FROM_ID [TO_ID]
```

**Arguments**:

* `FROM_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `[TO_ID]`: Destination repo ID (e.g. `myorg/my-copy`). Defaults to your namespace with the same repo name.

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--private / --no-private`: Whether to create a private repo if repo doesn't exist on the Hub. Ignored if the repo already exists.
* `--public`: Whether to make the repo public. Ignored if the repo already exists.
* `--protected`: Whether to make the Space protected (Spaces only). Ignored if the repo already exists.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--exist-ok / --no-exist-ok`: Do not raise an error if repo already exists.  [default: no-exist-ok]
* `--resource-group-id TEXT`: Resource group in which to create the new repo. Resource groups is only available for Enterprise Hub organizations.
* `--flavor [cpu-basic|cpu-upgrade|zero-a10g|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Space hardware flavor (e.g. 'cpu-basic', 't4-medium', 'l4x4'). Only for Spaces.
* `--sleep-time INTEGER`: Seconds of inactivity before the Space is put to sleep. Use -1 to disable. Only for Spaces.
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. E.g. -v hf://org/m:/data or -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos duplicate openai/gdpval --type dataset
  $ hf repos duplicate multimodalart/dreambooth-training my-dreambooth --type space --flavor l4x4 --secrets HF_TOKEN --private
  $ hf repos duplicate org/my-space my-space --type space -v hf://org/my-model:/models -v hf://buckets/org/b:/data

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos list`

List all repos (models, datasets, spaces, buckets) with storage info. [alias: ls]

**Usage**:

```控制台
$ hf 存储库列表 [选项]
```

**Options**:

* `--namespace TEXT`: Organization name. If not provided, lists repos for the authenticated user.
* `--type, --repo-type [model|dataset|space|bucket]`: Filter by repository type (model, dataset, space, or bucket).
* `--search TEXT`: Search query.
* `--limit INTEGER`: Limit the number of results.  [default: 30]
* `--explore`: Explore your repos as an interactive 3D city.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos ls
  $ hf repos ls --explore
  $ hf repos ls --namespace my-org --search bert

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos move`

Move a repository from a namespace to another namespace.

**Usage**:

```控制台
$ hf repos move [选项] FROM_ID TO_ID
```

**Arguments**:

* `FROM_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `TO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos move old-namespace/my-model new-namespace/my-model

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos settings`

Update the settings of a repository.

**Usage**:

```控制台
$ hf 存储库设置 [选项] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--gated [auto|manual|false]`: The gated status for the repository.
* `--private / --no-private`: Make the repo private.
* `--public`: Make the repo public.
* `--protected`: Make the Space protected (Spaces only).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos settings my-model --private
  $ hf repos settings my-model --gated auto
  $ hf repos settings my-space --repo-type space --protected

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf repos tag`

Manage tags for a repo on the Hub.

**Usage**:

```控制台
$ hf 存储库标签 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `create`: Create a tag for a repo.
* `delete`: Delete a tag for a repo.
* `list`: List tags for a repo. [alias: ls]

#### `hf repos tag create`

Create a tag for a repo.

**Usage**:

```控制台
$ hf repos 标签创建 [选项] REPO_ID 标签
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `TAG`: The name of the tag to create.  [required]

**Options**:

* `-m, --message TEXT`: The description of the tag to create.
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos tag create my-model v1.0
  $ hf repos tag create my-model v1.0 -m "First release"

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf repos tag delete`

Delete a tag for a repo.

**Usage**:

```控制台
$ hf 存储库标签删除 [选项] REPO_ID 标签
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `TAG`: The name of the tag to delete.  [required]

**Options**:

* `-y, --yes`: Answer Yes to prompt automatically
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos tag delete my-model v1.0

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf repos tag list`

List tags for a repo. [alias: ls]

**Usage**:

```控制台
$ hf 存储库标签列表 [OPTIONS] REPO_ID
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: model]
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf repos tag list my-model

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf resource-groups`

Manage resource groups of an organization on the Hub.

**Usage**:

```控制台
$ hf 资源组 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `assign`: Assign an item to a resource group.
* `create`: Create a resource group in an organization.
* `delete`: Delete a resource group.
* `info`: Show a resource group.
* `list`: List the resource groups of an organization. [alias: ls]
* `unassign`: Remove an item from its resource group.
* `update`: Update the name, description or spend limits of a resource group.

### `hf resource-groups assign`

Assign an item to a resource group. An item already in another group is moved to this one.

**Usage**:

```控制台
$ hf 资源组分配 [选项] RESOURCE_GROUP_ID ITEM
```

**Arguments**:

* `RESOURCE_GROUP_ID`: The 24-character hexadecimal ID of the resource group (last part of its settings URL).  [required]
* `ITEM`: The item to update: a repo ID (e.g. `my-org/my-model`), a collection slug or a blog ID (`my-org/my-post`).  [required]

**Options**:

* `--type [model|dataset|space|bucket|container|collection|blog]`: The type of the item.  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups assign 66980ecfc1e12a49c8f0e42d my-org/my-model
  $ hf resource-groups assign 66980ecfc1e12a49c8f0e42d my-org/my-data --type dataset
  $ hf resource-groups assign 66980ecfc1e12a49c8f0e42d my-org/my-collection-64f9a55bb3115b4f513ec026 --type collection

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf resource-groups create`

Create a resource group in an organization.

**Usage**:

```控制台
$ hf 资源组创建 [选项] 名称
```

**Arguments**:

* `NAME`: Name of the resource group.  [required]

**Options**:

* `--org TEXT`: Name of the organization.  [required]
* `--description TEXT`: Description of the resource group.
* `--user TEXT`: Member to add, as `username:role` (role: admin, write, contributor, read, no_access or inherit). Can be used multiple times.
* `--repo TEXT`: Repo to assign to the group. Prefix non-model repos by their type (e.g. `datasets/my-org/my-data`, `spaces/...`, `buckets/...`, `containers/...`). A repo already in another group is moved. Can be used multiple times.
* `--auto-join [admin|write|contributor|read|no_access|inherit]`: Make organization members join the group automatically, with this role.
* `--auto-join-scope [all|read_plus]`: Which members auto-join: all of them, or those with at least the read role (read_plus).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups create research --org my-org
  $ hf resource-groups create research --org my-org --description "Research team" --user alice:admin --user bob:write
  $ hf resource-groups create research --org my-org --repo my-org/my-model --repo datasets/my-org/my-data
  $ hf resource-groups create research --org my-org --auto-join read --auto-join-scope read_plus

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf resource-groups delete`

Delete a resource group. Its items stay in the organization, without a group.

**Usage**:

```控制台
$ hf 资源组删除 [选项] RESOURCE_GROUP_ID
```

**Arguments**:

* `RESOURCE_GROUP_ID`: The 24-character hexadecimal ID of the resource group (last part of its settings URL).  [required]

**Options**:

* `--org TEXT`: Name of the organization.  [required]
* `-y, --yes`: Skip confirmation prompt.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups delete 66980ecfc1e12a49c8f0e42d --org my-org
  $ hf resource-groups delete 66980ecfc1e12a49c8f0e42d --org my-org --yes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf resource-groups info`

Show a resource group.

Prints its description, auto-join setting, spend limits, members and resources.
Requires being an admin of the group or of the organization.

**Usage**:

```控制台
$ hf 资源组信息 [选项] RESOURCE_GROUP_ID
```

**Arguments**:

* `RESOURCE_GROUP_ID`: The 24-character hexadecimal ID of the resource group (last part of its settings URL).  [required]

**Options**:

* `--org TEXT`: Name of the organization.  [required]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups info 66980ecfc1e12a49c8f0e42d --org my-org

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf resource-groups list`

List the resource groups of an organization. [alias: ls]

Only the groups you administer are listed, or all of them if you are an admin of the organization.

**Usage**:

```控制台$ hf 资源组列表 [选项]
```

**Options**:

* `--org TEXT`: Name of the organization.  [required]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups ls --org my-org
  $ hf resource-groups ls --org my-org -q

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf resource-groups unassign`

Remove an item from its resource group. An item belongs to at most one group, so no group is needed.

**Usage**:

```控制台
$ hf 资源组取消分配 [选项] ITEM
```

**Arguments**:

* `ITEM`: The item to update: a repo ID (e.g. `my-org/my-model`), a collection slug or a blog ID (`my-org/my-post`).  [required]

**Options**:

* `--type [model|dataset|space|bucket|container|collection|blog]`: The type of the item.  [default: model]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups unassign my-org/my-model
  $ hf resource-groups unassign my-org/my-data --type dataset

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf resource-groups update`

Update the name, description or spend limits of a resource group.

**Usage**:

```控制台
$ hf 资源组更新 [选项] RESOURCE_GROUP_ID
```

**Arguments**:

* `RESOURCE_GROUP_ID`: The 24-character hexadecimal ID of the resource group (last part of its settings URL).  [required]

**Options**:

* `--org TEXT`: Name of the organization.  [required]
* `--name TEXT`: New name of the resource group.
* `--description TEXT`: New description of the resource group.
* `--spend-limit TEXT`: Spend limit to set, in cents, as `key=value` (key: total, inferenceProviders, spaces, jobs, endpoints). Can be used multiple times.
* `--no-spend-limit TEXT`: Spend limit to remove (same keys). Can be used multiple times.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf resource-groups update 66980ecfc1e12a49c8f0e42d --org my-org --name ml-research --description "ML research team"
  $ hf resource-groups update 66980ecfc1e12a49c8f0e42d --org my-org --spend-limit total=50000 --spend-limit jobs=10000
  $ hf resource-groups update 66980ecfc1e12a49c8f0e42d --org my-org --no-spend-limit jobs

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf sandbox`

Run and manage experimental sandboxes on Hugging Face Jobs.

**Usage**:

```控制台
$ hf 沙箱 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `cp`: Copy a file between the local machine and a sandbox (docker-style).
* `create`: Create a sandbox: a dedicated VM by default, or a cheap shared one with `--pool`.
* `exec`: Run a command in a sandbox, streaming output.
* `kill`: Terminate a sandbox, a whole shared host, or everything (--all).
* `pool`: Warm host VM pools and spawn experimental shared sandboxes for workloads within the same trust boundary.
* `process`: List and stop background processes running in a sandbox.
* `spawn`: Start a long-running command in the background and return its pid (don't wait).

### `hf sandbox cp`

Copy a file between the local machine and a sandbox (docker-style).

**Usage**:

```控制台
$ hf sandbox cp [选项] SRC DST
```

**Arguments**:

* `SRC`: Source: a local path or <sandbox_id>:<path>.  [required]
* `DST`: Destination: a local path or <sandbox_id>:<path>.  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox cp data.csv <sandbox_id>:/data/data.csv
  $ hf sandbox cp <sandbox_id>:/app/result.json result.json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf sandbox create`

Create a sandbox: a dedicated VM by default, or a cheap shared one with `--pool`.

Env and idle-timeout apply to the sandbox in both modes. With `--pool`, the image and
flavor come from the pool, so passing them here is an error; `--secrets` is also
rejected since pooled sandboxes have no encrypted-secrets channel (use `--env`). Define
a pool first with `hf sandbox pool create`.

**Usage**:

```控制台
$ hf sandbox create [选项] [图像]
```

**Arguments**:

* `[IMAGE]`: Docker image (needs /bin/sh).

**Options**:

* `--pool TEXT`: Spawn a cheap shared sandbox in this pool (from `hf sandbox pool create`).
* `--flavor [cpu-basic|cpu-upgrade|cpu-performance|cpu-xl|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|h200|h200x2|h200x4|h200x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Flavor for the hardware. Run 'hf jobs hardware' to list available flavors. Defaults to `cpu-basic`.
* `--idle-timeout TEXT`: Auto-terminate the sandbox after this much inactivity (e.g. '10m'). Defaults to 10m.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `-l, --label TEXT`: Set labels. E.g. --label KEY=VALUE or --label LABEL
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. E.g. -v hf://org/m:/data or -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--forward-hf-token`: Inject your HF token as HF_TOKEN in the sandbox.
* `--network TEXT`: Restrict outbound access: 'none' (no network), or a comma-separated allowlist of IP ranges, IPs and hostnames with optional ports (e.g. '10.0.0.0/8,203.0.113.10:443,huggingface.co'). Only TCP is allowed.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox create
  $ hf sandbox create ubuntu:24.04
  $ hf sandbox create --flavor a10g-small
  $ hf sandbox create --label controller-run=run-42
  $ hf sandbox create --network none
  $ hf sandbox create --network 10.0.0.0/8,huggingface.co
  $ hf sandbox create --pool pool-ab12cd34ef56 --env LOG_LEVEL=debug

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf sandbox exec`

Run a command in a sandbox, streaming output. Exits with the command's exit code.

To start a long-running command in the background instead of waiting for it, use
`hf sandbox spawn`.

**Usage**:

```控制台
$ hf sandbox exec [选项] SANDBOX_ID 命令...
```

**Arguments**:

* `SANDBOX_ID`: The sandbox id as printed by `hf sandbox create`.  [required]
* `COMMAND...`: The command to run.  [required]

**Options**:

* `-w, --workdir TEXT`: Working directory.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--timeout FLOAT`: Kill the command after this many seconds.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Examples
  $ hf sandbox exec <sandbox_id> -- python -c "print(42)"
  $ hf sandbox exec -w /app <sandbox_id> -- pytest -x

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf sandbox kill`

Terminate a sandbox, a whole shared host, or everything (--all).

**Usage**:

```控制台
$ hf 沙箱杀死 [选项] [SANDBOX_ID]
```

**Arguments**:

* `[SANDBOX_ID]`: The sandbox or host id to terminate.

**Options**:

* `--all`: Terminate every sandbox and host in the namespace.
* `-y, --yes`: Answer Yes to prompts automatically.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox kill <sandbox_id>
  $ hf sandbox kill <host_id>   # kills a whole shared host (all its sandboxes)
  $ hf sandbox kill --all

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf sandbox pool`

Warm host VM pools and spawn experimental shared sandboxes for workloads within the same trust boundary.

**Usage**:

```控制台
$ hf 沙箱池 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `create`: Warm a pool: boot one host VM now, tagged so it can be found later by its pool id.
* `delete`: Terminate every host VM of a pool (and therefore all its sandboxes). [alias: rm]
* `ls`: List running sandbox pools (grouped from their host VMs). [alias: list]

#### `hf sandbox pool create`

Warm a pool: boot one host VM now, tagged so it can be found later by its pool id.

**Usage**:

```控制台
$ hf 沙箱池创建 [选项] [图像]
```

**Arguments**:

* `[IMAGE]`: Docker image for the hosts (needs /bin/sh).

**Options**:

* `--flavor [cpu-basic|cpu-upgrade|cpu-performance|cpu-xl|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|h200|h200x2|h200x4|h200x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Flavor for the hardware. Run 'hf jobs hardware' to list available flavors. Defaults to `cpu-basic`.
* `--per-host INTEGER RANGE`: Sandboxes packed per host VM (default 50).  [default: 50; x>=1]
* `--max-hosts INTEGER RANGE`: Optional cap on the number of host VMs.  [x>=1]
* `--idle-timeout TEXT`: Shut a host down once it has had no sandboxes for this long (e.g. '10m'). Defaults to 10m.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox pool create
  $ hf sandbox pool create python:3.12 --flavor cpu-basic
  $ hf sandbox pool create --per-host 50 --idle-timeout 30m

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf sandbox pool delete`

Terminate every host VM of a pool (and therefore all its sandboxes). [alias: rm]

**Usage**:

```控制台
$ hf 沙箱池删除 [OPTIONS] POOL_ID
```

**Arguments**:

* `POOL_ID`: Pool id to delete.  [required]

**Options**:

* `-y, --yes`: Answer Yes to prompts automatically.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox pool delete <pool_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf sandbox pool ls`

List running sandbox pools (grouped from their host VMs). [alias: list]

**Usage**:

```控制台
$ hf 沙箱池 ls [选项]
```

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox pool ls

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf sandbox process`

List and stop background processes running in a sandbox.

**Usage**:

```控制台
$ hf 沙箱进程 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `kill`: Stop a background process running in a sandbox.
* `ls`: List the background processes running in a sandbox (started with `hf sandbox spawn`). [alias: list]

#### `hf sandbox process kill`

Stop a background process running in a sandbox.

**Usage**:

```控制台
$ hf 沙箱进程终止 [OPTIONS] SANDBOX_ID PID
```

**Arguments**:

* `SANDBOX_ID`: The sandbox id as printed by `hf sandbox create`.  [required]
* `PID`: The pid as printed by `hf sandbox process ls`.  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox process kill <sandbox_id> <pid>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf sandbox process ls`

List the background processes running in a sandbox (started with `hf sandbox spawn`). [alias: list]

**Usage**:

```控制台
$ hf 沙箱进程 ls [选项] SANDBOX_ID
```

**Arguments**:

* `SANDBOX_ID`: The sandbox id as printed by `hf sandbox create`.  [required]

**Options**:

* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf sandbox process ls <sandbox_id>

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf sandbox spawn`

Start a long-running command in the background and return its pid (don't wait).

List a sandbox's processes with `hf sandbox process ls` and stop one with
`hf sandbox process kill`.

**Usage**:

```控制台
$ hf 沙箱生成 [选项] SANDBOX_ID 命令...
```

**Arguments**:

* `SANDBOX_ID`: The sandbox id as printed by `hf sandbox create`.  [required]
* `COMMAND...`: The command to run in the background.  [required]

**Options**:

* `-w, --workdir TEXT`: Working directory.
* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--namespace TEXT`: The namespace where the job will be running. Defaults to the current user's namespace.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Examples
  $ hf sandbox spawn <sandbox_id> -- python -m http.server 8000
  $ hf sandbox spawn -w /app <sandbox_id> -- uvicorn app:app

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf skills`

Manage skills for AI assistants.

**Usage**:

```控制台
$ hf 技能 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `add`: Install a Hugging Face skill for an AI assistant.
* `list`: List available skills from the Hugging Face marketplace. [alias: ls]
* `preview`: Print the generated `hf-cli` SKILL.md to stdout.
* `update`: Update installed Hugging Face marketplace skills.

### `hf skills add`

Install a Hugging Face skill for an AI assistant.

The default `hf-cli` skill is generated locally from the installed CLI version;
other skills are downloaded from the Hugging Face marketplace.
Default location is in the current directory (.agents/skills) or user-level (~/.agents/skills).
The skill is also symlinked into Claude Code's skills directory (`.claude/skills` or `~/.claude/skills`,
honoring `CLAUDE_CONFIG_DIR` when set), unless `--dest` is used.

**Usage**:

```控制台
$ hf 技能添加 [选项] [名称]
```

**Arguments**:

* `[NAME]`: Marketplace skill name.

**Options**:

* `-g, --global`: Install globally (user-level) instead of in the current project directory.
* `--dest PATH`: Install into a custom destination (path to skills directory).
* `--force`: Overwrite existing skills in the destination.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf skills add
  $ hf skills add huggingface-gradio --dest=~/my-skills
  $ hf skills add --global
  $ hf skills add huggingface-gradio --global

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf skills list`

List available skills from the Hugging Face marketplace. [alias: ls]

**Usage**:

```控制台
$ hf 技能列表 [选项]
```

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf skills list
  $ hf skills list --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf skills preview`

Print the generated `hf-cli` SKILL.md to stdout.

**Usage**:

```控制台
$ hf 技能预览 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

### `hf skills update`

Update installed Hugging Face marketplace skills.

**Usage**:

```控制台
$ hf 技能更新 [选项] [名称]
```

**Arguments**:

* `[NAME]`: Optional installed skill name to update.

**Options**:

* `-g, --global`: Use global skills directories instead of the current project.
* `--dest PATH`: Update skills in a custom skills directory.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf skills update
  $ hf skills update hf-cli
  $ hf skills update huggingface-gradio --dest=~/my-skills
  $ hf skills update -g

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf spaces`

Interact with spaces on the Hub.

**Usage**:

```控制台
$ hf 空格 [选项] 命令 [参数]...```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `card`: Get the Space card (README) for a Space on the Hub.
* `dev-mode`: Enable or disable dev mode on a Space.
* `hardware`: List available hardware options for Spaces.
* `hot-reload`: Hot-reload any Python file of a Space without a full rebuild + restart.
* `info`: Get info about a space on the Hub.
* `list`: List spaces on the Hub, or files in a space repo. [alias: ls]
* `logs`: Fetch the run or build logs of a Space.
* `pause`: Pause a Space.
* `restart`: Restart a Space.
* `search`: Search spaces on the Hub using semantic search.
* `secrets`: Manage secrets for a Space on the Hub.
* `settings`: Update the settings of a Space.
* `ssh`: SSH into a Space's Dev Mode container.
* `templates`: List the available Space templates.
* `variables`: Manage environment variables for a Space on the Hub.
* `volumes`: Manage volumes for a Space on the Hub.
* `wait`: Wait for a Space to finish building/starting.
* `zero-gpu`: Manage your ZeroGPU usage on the Hub.

### `hf spaces card`

Get the Space card (README) for a Space on the Hub.

**Usage**:

```控制台
$ hf 空格卡 [OPTIONS] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--metadata`: Output only the metadata from the card.
* `--text`: Output only the text body (no metadata).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces card mteb/leaderboard
  $ hf spaces card mteb/leaderboard --metadata
  $ hf spaces card mteb/leaderboard --metadata --format json
  $ hf spaces card mteb/leaderboard --text

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces dev-mode`

Enable or disable dev mode on a Space.

Spaces Dev Mode eases the debugging of your application and makes iterating on Spaces faster by allowing you to
restart your application without stopping the Space container itself. Enabling dev mode requires a PRO or Team &
Enterprise plan. Disabling it (`--stop`) is always allowed.

See docs: https://huggingface.co/docs/hub/spaces-dev-mode

**Usage**:

```控制台
$ hf space dev-mode [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--stop / --no-stop`: Stop dev mode.  [default: no-stop]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces dev-mode my-user-name/deepsite

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces hardware`

List available hardware options for Spaces.

**Usage**:

```控制台
$ hf 空格硬件 [选项]
```

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces hardware

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces hot-reload`

Hot-reload any Python file of a Space without a full rebuild + restart.

⚠ This feature is experimental ⚠

Only works with Gradio SDK (6.1+)
Opens an interactive editor unless --local-file/-f is specified.

This command patches the live Python process using https://github.com/breuleux/jurigged
(AST-based diffing, in-place function updates, etc.), integrated with Gradio's native hot-reload support
(meaning that Gradio demo object changes are reflected in the UI)

The command creates a remote commit.
If you are working from a local clone, run `git pull --autostash` afterwards
to bring the commit back and keep your local git state in sync.

**Usage**:

```控制台
$ hf 空间热重载 [选项] SPACE_ID [文件名]
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]
* `[FILENAME]`: Path to the Python file in the Space repository. Can be omitted when --local-file is specified and path in repository matches.

**Options**:

* `-f, --local-file PATH`: Path of local file. Interactive editor mode if not specified
* `--skip-checks / --no-skip-checks`: Skip hot-reload compatibility checks.  [default: no-skip-checks]
* `--skip-summary / --no-skip-summary`: Skip summary display after hot-reload is triggered  [default: no-skip-summary]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces hot-reload username/repo-name app.py     # Open an interactive editor to the remote app.py file
  $ hf spaces hot-reload username/repo-name -f app.py  # Take local version from ./app.py and patch app.py remotely
  $ hf spaces hot-reload username/repo-name app.py -f src/app.py # Take local version from ./src/app.py

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces info`

Get info about a space on the Hub.

**Usage**:

```控制台
$ hf 空间信息 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--expand TEXT`: Comma-separated properties to return. When used, only the listed properties (and id) are returned. Example: '--expand=likes,tags'. Valid: author, cardData, createdAt, datasets, disabled, lastModified, likes, models, private, region, resourceGroup, runtime, sdk, sha, siblings, subdomain, tags, trendingScore, usedStorage, visibility.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces info enzostvs/deepsite
  $ hf spaces info gradio/theme_builder --expand sdk,runtime,likes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces list`

List spaces on the Hub, or files in a space repo. [alias: ls]

When called with no argument, lists spaces on the Hub.
When called with a space ID, lists files in that space repo.

**Usage**:

```控制台
$ hf 空格列表 [选项] [REPO_ID]
```

**Arguments**:

* `[REPO_ID]`: Space ID (e.g. `username/repo-name`) to list files from. If omitted, lists spaces.

**Options**:

* `--search TEXT`: Search query.
* `--author TEXT`: Filter by author or organization.
* `--filter TEXT`: Filter by tags (e.g. 'text-classification'). Can be used multiple times.
* `--sort [created_at|last_modified|likes|trending_score]`: Sort results.
* `--limit INTEGER`: Limit the number of results.  [default: 30]
* `--expand TEXT`: Comma-separated properties to return. When used, only the listed properties (and id) are returned. Example: '--expand=likes,tags'. Valid: author, cardData, createdAt, datasets, disabled, lastModified, likes, models, private, region, resourceGroup, runtime, sdk, sha, siblings, subdomain, tags, trendingScore, usedStorage, visibility.
* `-h, --human-readable`: Show sizes in human readable format (only for listing files).
* `--tree`: List files in tree format (only for listing files).
* `-R, --recursive`: List files recursively (only for listing files).
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces ls --limit 10
  $ hf spaces ls --search "chatbot" --author huggingface
  $ hf spaces ls victor/deepsite
  $ hf spaces ls victor/deepsite -R
  $ hf spaces ls victor/deepsite --tree -h

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces logs`

Fetch the run or build logs of a Space.

By default, prints currently available run logs and exits (non-blocking, like
`docker logs`). Use --follow/-f to stream until the server closes the stream.
Use --build to see the container build logs instead (useful when a Space is
stuck in BUILD_ERROR).

**Usage**:

```控制台
$ hf 空间日志 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--build`: Fetch the container build logs instead of the run logs. Useful when a Space is stuck in BUILD_ERROR.
* `-f, --follow`: Follow log output (stream until the server closes the stream). Without this flag, only currently available logs are printed.
* `-n, --tail INTEGER`: Number of lines to show from the end of the logs.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces logs username/my-space
  $ hf spaces logs username/my-space --build
  $ hf spaces logs -f username/my-space
  $ hf spaces logs -n 50 username/my-space

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces pause`

Pause a Space.

**Usage**:

```控制台
$ hf 空格 暂停 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces pause username/my-space

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces restart`

Restart a Space.

**Usage**:

```控制台
$ hf space restart [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--factory-reboot`: Rebuild the Space from scratch without using the build cache.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces restart username/my-space
  $ hf spaces restart username/my-space --factory-reboot

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces search`

Search spaces on the Hub using semantic search.

**Usage**:

```控制台
$ hf 空格搜索 [选项] 查询
```

**Arguments**:

* `QUERY`: Search query.  [required]

**Options**:

* `--filter TEXT`: Filter by tags (e.g. 'text-classification'). Can be used multiple times.
* `--sdk TEXT`: Filter by SDK (e.g. gradio, docker, static).
* `--include-non-running / --no-include-non-running`: Include non-running spaces in results.  [default: no-include-non-running]
* `--description / --no-description`: Show AI-generated descriptions.  [default: no-description]
* `--limit INTEGER`: Limit the number of results.  [default: 10]
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces search "generate image"
  $ hf spaces search "identify objects in pictures" --sdk gradio --limit 5
  $ hf spaces search "remove background from photo" --description --json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces secrets`

Manage secrets for a Space on the Hub.

**Usage**:

```控制台
$ hf 空格秘密 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `add`: Add or update secrets for a Space.
* `delete`: Remove a secret from a Space.
* `list`: List secrets for a Space. [alias: ls]

#### `hf spaces secrets add`

Add or update secrets for a Space.

**Usage**:

```控制台
$ hf 空间秘密添加 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces secrets add username/my-space -s HF_TOKEN
  $ hf spaces secrets add username/my-space -s OPENAI_API_KEY=sk-... -s ANTHROPIC_API_KEY=sk-...
  $ hf spaces secrets add username/my-space --secrets-file .env.secrets

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf spaces secrets delete`

Remove a secret from a Space.

**Usage**:

```控制台
$ hf 空间秘密删除 [选项] SPACE_ID KEY
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]
* `KEY`: Name of the secret to remove.  [required]

**Options**:

* `-y, --yes`: Answer Yes to prompt automatically.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces secrets delete username/my-space HF_TOKEN
  $ hf spaces secrets delete username/my-space HF_TOKEN --yes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf spaces secrets list`

List secrets for a Space. Secret values are write-only and not returned. [alias: ls]

**Usage**:

```控制台
$ hf 空间秘密列表 [OPTIONS] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces secrets ls username/my-space

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces settings`

Update the settings of a Space.

**Usage**:

```控制台
$ hf 空间设置 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--sleep-time INTEGER`: Idle time in seconds after which the Space goes to sleep. Use -1 to never sleep. Only available on upgraded hardware.
* `--hardware [cpu-basic|cpu-upgrade|zero-a10g|t4-small|t4-medium|l4x1|l4x4|l40sx1|l40sx4|l40sx8|a10g-small|a10g-large|a10g-largex2|a10g-largex4|a100-large|a100x4|a100x8|rtx-pro-6000|rtx-pro-6000x2|rtx-pro-6000x4|rtx-pro-6000x8]`: Space hardware flavor (e.g. 'cpu-basic', 't4-medium', 'l4x4'). Run 'hf spaces hardware' to list available options.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces settings username/my-space --sleep-time 300
  $ hf spaces settings username/my-space --hardware t4-medium

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces ssh`

SSH into a Space's Dev Mode container.

Requires Dev Mode to be running on the Space and your SSH public key to be registered at https://huggingface.co/settings/keys.

See: https://huggingface.co/docs/hub/spaces-dev-mode

**Usage**:

```控制台
$ hf 空间 ssh [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `-i, --identity-file PATH`: Path to the SSH identity file (forwarded to `ssh -i`).
* `--dry-run`: Print the SSH command instead of running it.
* `--auto`: Enable Dev Mode without prompting if not already enabled.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces ssh username/my-space
  $ hf spaces ssh username/my-space --dry-run
  $ hf spaces ssh username/my-space -i ~/.ssh/id_ed25519
  $ hf spaces ssh username/my-space --auto

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces templates`

List the available Space templates.

The `repo_id` (or `name`) of a template can be passed to `hf repos create --template ...` to
create a new Space from that template.

**Usage**:

```控制台
$ hf 空格模板 [选项]
```

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces templates

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces variables`

Manage environment variables for a Space on the Hub.

**Usage**:

```控制台
$ hf 空格变量 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `add`: Add or update environment variables for a Space.
* `delete`: Remove an environment variable from a Space.
* `list`: List environment variables for a Space. [alias: ls]

#### `hf spaces variables add`

Add or update environment variables for a Space.

**Usage**:

```控制台
$ hf 空间变量添加 [OPTIONS] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `-e, --env TEXT`: Set environment variables. E.g. --env ENV=value
* `--env-file TEXT`: Read in a file of environment variables. Use `-` to read them from stdin.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces variables add username/my-space -e DEBUG=1
  $ hf spaces variables add username/my-space -e MODEL_ID=gpt2 -e MAX_TOKENS=512
  $ hf spaces variables add username/my-space --env-file .env

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf spaces variables delete`

Remove an environment variable from a Space.

**Usage**:

```控制台
$ hf 空间变量删除 [选项] SPACE_ID KEY
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]
* `KEY`: Name of the variable to remove.  [required]

**Options**:

* `-y, --yes`: Answer Yes to prompt automatically.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces variables delete username/my-space DEBUG
  $ hf spaces variables delete username/my-space DEBUG --yes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf spaces variables list`

List environment variables for a Space. [alias: ls]

**Usage**:

```控制台
$ hf 空间变量列表 [OPTIONS] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces variables ls username/my-space

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces volumes`

Manage volumes for a Space on the Hub.

**Usage**:

```控制台$ hf 空间卷 [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `delete`: Remove all volumes from a Space.
* `list`: List volumes mounted in a Space. [alias: ls]
* `set`: Set (replace) volumes for a Space.

#### `hf spaces volumes delete`

Remove all volumes from a Space.

**Usage**:

```控制台
$ hf 空间卷删除 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `-y, --yes`: Answer Yes to prompt automatically.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces volumes delete username/my-space
  $ hf spaces volumes delete username/my-space --yes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf spaces volumes list`

List volumes mounted in a Space. [alias: ls]

**Usage**:

```控制台
$ hf 空间卷列表 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces volumes ls username/my-space

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

#### `hf spaces volumes set`

Set (replace) volumes for a Space.

**Usage**:

```控制台
$ hf 空间卷集 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `-v, --volume TEXT`: Mount one or more volumes. Format: hf://[TYPE/]SOURCE:/MOUNT_PATH[:ro]. TYPE is one of: models, datasets, spaces, buckets. TYPE defaults to models if omitted. models, datasets and spaces are always mounted read-only. buckets are read+write by default. E.g. -v hf://org/m:/data or -v hf://datasets/org/ds:/data or -v hf://buckets/org/b:/mnt:ro
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces volumes set username/my-space -v hf://models/username/my-model:/models
  $ hf spaces volumes set username/my-space -v hf://buckets/username/my-bucket:/data -v hf://datasets/username/my-dataset:/datasets:ro

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces wait`

Wait for a Space to finish building/starting.

Blocks until the Space leaves an intermediate stage (BUILDING, APP_STARTING, etc.)
and reaches a settled stage. Exits with code 0 if the Space is RUNNING,
or a non-zero exit code otherwise (e.g. BUILD_ERROR, RUNTIME_ERROR).

**Usage**:

```控制台
$ hf 空格等待 [选项] SPACE_ID
```

**Arguments**:

* `SPACE_ID`: The space ID (e.g. `username/repo-name`).  [required]

**Options**:

* `--timeout TEXT`: Max time to wait: int with s (seconds, default), m (minutes), h (hours) or d (days).
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces wait username/my-space
  $ hf spaces wait username/my-space --timeout 5m

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf spaces zero-gpu`

Manage your ZeroGPU usage on the Hub.

**Usage**:

```控制台
$ hf 空格零 GPU [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `quota`: Show your ZeroGPU quota (remaining GPU time and reset date).

#### `hf spaces zero-gpu quota`

Show your ZeroGPU quota (remaining GPU time and reset date).

Values are in GPU-seconds. With `--quiet`, only the remaining GPU-seconds are printed.

**Usage**:

```控制台
$ hf 空间零 GPU 配额 [选项]
```

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf spaces zero-gpu quota
  $ hf spaces zero-gpu quota --format json

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf sync`

Sync files between local directory and a bucket.

**Usage**:

```控制台
$ hf 同步 [选项] [源] [目标]
```

**Arguments**:

* `[SOURCE]`: Source path: local directory or hf://buckets/namespace/bucket_name(/prefix)
* `[DEST]`: Destination path: local directory or hf://buckets/namespace/bucket_name(/prefix)

**Options**:

* `--delete / --no-delete`: Delete destination files not present in source.  [default: no-delete]
* `--ignore-times`: Skip files only based on size, ignoring modification times.
* `--ignore-sizes`: Skip files only based on modification times, ignoring sizes.
* `--plan TEXT`: Save sync plan to JSONL file for review instead of executing.
* `--apply TEXT`: Apply a previously saved plan file.
* `--dry-run`: Print sync plan to stdout as JSONL without executing.
* `--include TEXT`: Include files matching pattern (can specify multiple).
* `--exclude TEXT`: Exclude files matching pattern (can specify multiple).
* `--filter-from TEXT`: Read include/exclude patterns from file.
* `--existing`: Skip creating new files on receiver (only update existing files).
* `--ignore-existing`: Skip updating files that exist on receiver (only create new files).
* `-v, --verbose`: Show detailed logging with reasoning.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

## `hf update`

Update the `hf` CLI to the latest version.

**Usage**:

```控制台
$ hf 更新 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

## `hf upload`

Upload a file or a folder to the Hub.

Folders with many files are split into several commits. If a folder upload is interrupted, re-run the same command
to resume it.

**Usage**:

```控制台
$ hf upload [选项] REPO_ID [LOCAL_PATH] [PATH_IN_REPO]
```

**Arguments**:

* `REPO_ID`: The ID of the repo (e.g. `username/repo-name` or `spaces/username/repo-name`).  [required]
* `[LOCAL_PATH]`: Local path to the file or folder to upload. Wildcard patterns are supported. Defaults to current directory.
* `[PATH_IN_REPO]`: Path of the file or folder in the repo. Defaults to the relative path of the file or folder.

**Options**:

* `--type, --repo-type [model|dataset|space|kernel]`: The type of repository (model, dataset, space, or kernel).  [default: (model)]
* `--revision TEXT`: Git revision id which can be a branch name, a tag, or a commit hash.
* `--private / --no-private`: Whether to create a private repo if repo doesn't exist on the Hub. Ignored if the repo already exists.
* `--include TEXT`: Glob patterns to match files to upload.
* `--exclude TEXT`: Glob patterns to exclude from files to upload.
* `--delete TEXT`: Glob patterns for file to be deleted from the repo while committing.
* `--commit-message TEXT`: The summary / title / first line of the generated commit.
* `--commit-description TEXT`: The description of the generated commit.
* `--create-pr / --no-create-pr`: Whether to upload content as a new Pull Request.  [default: no-create-pr]
* `--every FLOAT`: If set, a background job is scheduled to create commits every `every` minutes.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf upload my-cool-model . .
  $ hf upload Wauplin/my-cool-model ./models/model.safetensors
  $ hf upload Wauplin/my-cool-dataset ./data /train --repo-type=dataset
  $ hf upload Wauplin/my-cool-model ./models . --commit-message="Epoch 34/50" --commit-description="Val accuracy: 68%"
  $ hf upload bigcode/the-stack . . --repo-type dataset --create-pr

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

## `hf version`

Print information about the hf version.

**Usage**:

```控制台
$ hf 版本 [选项]
```

**Options**:

* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

## `hf webhooks`

Manage webhooks on the Hub.

**Usage**:

```控制台
$ hf webhooks [选项] 命令 [参数]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `create`: Create a new webhook.
* `delete`: Delete a webhook permanently.
* `disable`: Disable an active webhook.
* `enable`: Enable a disabled webhook.
* `info`: Show full details for a single webhook.
* `list`: List all webhooks for the current user. [alias: ls]
* `update`: Update an existing webhook.

### `hf webhooks create`

Create a new webhook.

Provide either --url (to ping a remote server) or --job-id (to trigger a Job), but not both.
The source Job's secrets are not copied to the webhook: pass them again with --secrets / --secrets-file.

**Usage**:

```控制台
$ hf webhooks 创建 [选项]
```

**Options**:

* `--watch TEXT`: Item to watch, in 'type:name' format (e.g. 'model:bert-base-uncased'). Repeatable.  [required]
* `--url TEXT`: URL to send webhook payloads to. Mutually exclusive with --job-id.
* `--job-id TEXT`: ID of a Job to trigger (from job.id) instead of pinging a URL. Mutually exclusive with --url.
* `--domain [repo|discussion]`: Domain to watch: 'repo' or 'discussion'. Repeatable. Defaults to all domains.
* `--secret TEXT`: Optional secret used to sign webhook payloads.
* `-s, --secrets TEXT`: Set secret environment variables. Prefer `--secrets SECRET` to read the value from your environment (e.g. `--secrets HF_TOKEN` to pass your Hugging Face token); `--secrets SECRET=value` puts the value in your shell history.
* `--secrets-file TEXT`: Read in a file of secret environment variables. Use `-` to read them from stdin.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf webhooks create --url https://example.com/hook --watch model:bert-base-uncased
  $ hf webhooks create --url https://example.com/hook --watch org:HuggingFace --watch model:gpt2 --domain repo
  $ hf webhooks create --job-id 687f911eaea852de79c4a50a --watch user:julien-c
  $ hf webhooks create --job-id 687f911eaea852de79c4a50a --watch bucket:my-org/my-bucket --secrets HF_TOKEN

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf webhooks delete`

Delete a webhook permanently.

**Usage**:

```控制台
$ hf webhooks 删除 [选项] WEBHOOK_ID
```

**Arguments**:

* `WEBHOOK_ID`: The ID of the webhook to delete.  [required]

**Options**:

* `-y, --yes`: Skip confirmation prompt.
* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf webhooks delete abc123
  $ hf webhooks delete abc123 --yes

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf webhooks disable`

Disable an active webhook.

**Usage**:

```控制台
$ hf webhooks 禁用 [选项] WEBHOOK_ID
```

**Arguments**:

* `WEBHOOK_ID`: The ID of the webhook to disable.  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf webhooks disable abc123

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf webhooks enable`

Enable a disabled webhook.

**Usage**:

```控制台
$ hf webhooks 启用 [选项] WEBHOOK_ID
```

**Arguments**:

* `WEBHOOK_ID`: The ID of the webhook to enable.  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf webhooks enable abc123

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf webhooks info`

Show full details for a single webhook.

**Usage**:

```控制台
$ hf webhooks 信息 [选项] WEBHOOK_ID
```

**Arguments**:

* `WEBHOOK_ID`: The ID of the webhook.  [required]

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf webhooks info abc123

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf webhooks list`

List all webhooks for the current user. [alias: ls]

**Usage**:

```控制台
$ hf webhooks 列表 [选项]
```

**Options**:

* `--token TEXT`: A User Access Token generated from https://huggingface.co/settings/tokens.
* `--help`: Show this message and exit.

Also accepts the global [formatting options](#formatting-options).

Examples
  $ hf webhooks ls
  $ hf webhooks ls --format json
  $ hf webhooks ls --format quiet

Learn more
  Use `hf <command> --help` for more information about a command.
  Read the documentation at https://huggingface.co/docs/huggingface_hub/en/guides/cli

### `hf webhooks update`

Update an existing webhook.

Provide the complete watched list, domains and destination, including values that have not changed.
Provide either --url or --job-id.

Job secrets passed with --secrets replace stored values with the same name; others are kept.

**Usage**:

```控制台
$ hf webhooks 更新 [选项] WEBHOOK_ID
````

**参数**：

* `WEBHOOK_ID`：要更新的 webhook 的 ID。  [必填]

**选项**：* `--watch TEXT`：要观看的项目的完整列表，格式为类型：名称。可重复。  [必填]
* `--domain [repo|discussion]`：要观看的完整域列表：存储库或讨论。可重复。  [必填]
* `--url TEXT`：用于发送 Webhook 负载的新 URL。
* `--job-id TEXT`：触发源Job的ID（可以是当前Job）。需要与 --secrets / --secrets-file 一起使用。
* `--secret TEXT`：用于签署 Webhook 有效负载的新密钥。
* `-s, --secrets TEXT`：设置秘密环境变量。首选 `--secrets SECRET` 从您的环境中读取值（例如 `--secrets HF_TOKEN` 传递您的 Hugging Face 令牌）； `--secrets SECRET=value` 将该值放入您的 shell 历史记录中。
* `--secrets-file TEXT`：读入秘密环境变量文件。使用 `-` 从标准输入读取它们。
* `--token TEXT`：从 https://huggingface.co/settings/tokens 生成的用户访问令牌。
* `--help`：显示此消息并退出。

还接受全局 [formatting options](#formatting-options)。

示例
  $ hf webhooks update abc123 --url https://new-url.com/hook --watch model:gpt2 --domain repo
  $ hf webhooks update abc123 --url https://example.com/hook --watch user:julien-c --domain repo --secret newsecret
  $ hf webhooks update abc123 --job-id 687f911eaea852de79c4a50a --watch 用户：julien-c --domain repo --secrets HF_TOKEN了解更多
  使用 `hf <command> --help` 了解有关命令的更多信息。
  阅读 https://huggingface.co/docs/huggingface_hub/en/guides/cli 上的文档

### 下载文件
https://huggingface.co/docs/huggingface_hub/v2.6.0/package_reference/file_download.md