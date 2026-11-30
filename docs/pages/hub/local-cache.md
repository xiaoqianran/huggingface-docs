# Hub Local Cache

This document describes the on-disk layout of the HF Hub local cache. It is intended as a reference for reimplementing the cache system in any language.

Here is a partial list of libraries and applications that use this cache layout. Please open a PR to add your own.

### Libraries

| Library | Language | Notes |
|---------|----------|-------|
| [`huggingface_hub`](https://github.com/huggingface/huggingface_hub) | Python | And any library that depends on it (e.g. `transformers`, `diffusers`, `datasets`, `mlx`, `vllm` …) |
| [`hf-hub`](https://github.com/huggingface/hf-hub) | Rust | |
| [`swift-huggingface`](https://github.com/huggingface/swift-huggingface) | Swift | |
| [`@huggingface/hub`](https://github.com/huggingface/huggingface.js) | JavaScript | Node.js only |
| [`SMILE`](https://github.com/haifengl/smile) | Java | See [`HuggingFaceHub`](https://haifengl.github.io/api/java/smile/util/HuggingFaceHub.html) documentation |

### Applications

| Application | Language | Notes |
|-------------|----------|-------|
| [`llama.cpp`](https://github.com/ggml-org/llama.cpp) | C++ | Since [#20775](https://github.com/ggml-org/llama.cpp/pull/20775) |
| [`Llama-macOS`](https://github.com/ggml-org/Llama-macOS) | Swift | macOS app, built on `llama.cpp` |
| [`HuggingFaceModelDownloader`](https://github.com/bodaay/HuggingFaceModelDownloader) | Go | |
| [`oMLX`](https://github.com/jundot/omlx) | Python | macOS MLX inference server, Since [v0.4.0](https://github.com/jundot/omlx/commit/341aebbeaba1ca3452f83dedf03a0d102cef9fd4) |
| [`Rapid-MLX`](https://github.com/raullenchai/Rapid-MLX) | Python | Local LLM inference server for Apple Silicon, built on MLX; uses the Hub cache via `huggingface_hub` |

## Cache location

The default cache directory is:

```
~/.cache/huggingface/hub
```

This can be overridden with environment variables:
- `HF_HUB_CACHE` - direct path to the cache directory (takes priority)
- `HF_HOME` - path to the Hugging Face home directory; if set, the cache lives at `$HF_HOME/hub`

## Overview

```
<CACHE_DIR>/
├── .locks/                                  # Lock files for concurrent download safety
├── blobs/                                   # Shared blob store: Xet files deduplicated across repos
├── models--<org>--<repo>/                   # Cached model repositories
├── datasets--<org>--<repo>/                 # Cached dataset repositories
└── spaces--<org>--<repo>/                   # Cached space repositories
```

Each downloaded repository gets a single flat folder. Inside each repo folder, files are stored once in a content-addressed `blobs/` directory and accessed through `snapshots/` symlinks. Named references (branches, tags) are tracked in `refs/`. Since `huggingface_hub` 1.32, files downloaded with `hf_xet` are stored once for the whole cache, in a [shared blob store](#shared-blob-store) at the cache root. The repo's `blobs/` entry is then a symlink to that file.

## Schema

```
                     ┌──────────────────────────────────────────┐
                     │           Repository folder              │
                     │  models--julien-c--EsperBERTo-small      │
                     └──────────────┬───────────────────────────┘
                                    │
              ┌─────────────┬───────┴───────┬──────────────┐
              │             │               │              │
              v             v               v              v
          ┌───────┐    ┌────────┐    ┌────────────┐   ┌──────────┐
          │ refs/ │    │ blobs/ │    │ snapshots/ │   │.no_exist/│
          └───┬───┘    └────┬───┘    └──────┬─────┘   └────┬─────┘
              │             │               │              │
              │             │               │              │
   "main" contains     Files stored     One folder     Empty marker
   commit hash         by content       per commit     files for
   e.g. "aaaaaa"       hash (SHA-1      hash, e.g.     files known
                       or SHA-256)      aaaaaa/        not to exist
   Resolves a                           bbbbbb/
   branch/tag to                            │
   a snapshot ──────────────────────►  Contains symlinks
                                       to ../../blobs/{hash}
```

## Repository folder naming

Repositories are stored as flat directories at the cache root. The folder name encodes the repo type and repo ID:

```
{type}s--{repo_id_with_slashes_replaced_by_--}
```

Rules:
- The repo type is **pluralized**: `models`, `datasets`, `spaces`
- Forward slashes (`/`) in the repo ID are replaced with `--`
- The separator between all parts is `--`
- Casing is preserved

Examples:

| Hub repo ID                          | Repo type | Cache folder name                            |
|--------------------------------------|-----------|----------------------------------------------|
| `julien-c/EsperBERTo-small`         | model     | `models--julien-c--EsperBERTo-small`         |
| `huggingface/DataMeasurementsFiles`  | dataset   | `datasets--huggingface--DataMeasurementsFiles` |
| `dalle-mini/dalle-mini`             | space     | `spaces--dalle-mini--dalle-mini`             |

> [!NOTE]
> Buckets are not handled by this cache as they are not git-backed. Use the dedicated `hf buckets sync` command instead.

## Inside a repository folder

Every cached repository has the same internal structure:

```
<repo_folder>/
├── blobs/
├── refs/
├── snapshots/
└── .no_exist/    # may not always be present
```

### `blobs/`: content-addressed file storage

The `blobs/` directory stores the actual file contents. Each file is named after its file etag on the Hub:

- **Git-tracked files**: named by their **SHA-1** hash (40 hexadecimal characters)
- **Git LFS files**: named by their **SHA-256** hash (64 hexadecimal characters)

This is a flat directory -- no subdirectories. Identical files across different revisions are stored only once. An entry is either a regular file or a relative symlink into the [shared blob store](#shared-blob-store); readers should follow it.

```
blobs/
├── 403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd   # SHA-256 (LFS)
├── 7cb18dc9bafbfcf74629a4b760af1b160957a83e                           # SHA-1 (git)
└── d7edf6bd2a681fb0175f7735299831ee1b22b812                           # SHA-1 (git)
```

### `refs/`: branch and tag references

The `refs/` directory maps human-readable references (branch names, tags, PR numbers) to commit hashes.

Each reference is a plain text file containing a single line: the full commit hash (40 hexadecimal characters).

```
refs/
├── main            # contains e.g. "bbc77c8132af1cc5cf678da3f1ddf2de43606d48"
├── 2.4.0           # a tag
└── refs/
    └── pr/
        └── 1       # pull request reference
```

When a file is downloaded using a branch or tag name, the corresponding ref file is created or updated with the latest commit hash.

### `snapshots/`: revision views

The `snapshots/` directory contains one subdirectory per cached revision (commit hash). Each revision directory mirrors the file structure of the repository on the Hub, but files are **symlinks** pointing into `../../blobs/{hash}`.

```
snapshots/
├── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
│   ├── README.md -> ../../blobs/d7edf6bd2a681fb0175f7735299831ee1b22b812
│   └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
└── bbc77c8132af1cc5cf678da3f1ddf2de43606d48/
    ├── README.md -> ../../blobs/7cb18dc9bafbfcf74629a4b760af1b160957a83e
    └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
```

Key properties:
- Symlinks use **relative paths**: `../../blobs/{hash}`
- If a file is unchanged between two revisions, both symlinks point to the **same blob** with no data duplication
- Files in subdirectories on the Hub are represented as subdirectories in the snapshot (the full relative path is preserved)

Switching between snapshots is similar to using `git checkout` in a local git repository.

### `.no_exist/`: non-existence cache

The `.no_exist/` directory tracks files that were requested but do not exist on the Hub. This avoids repeated HTTP requests for optional files.

Structure mirrors `snapshots/`: one subdirectory per commit hash, containing **empty files** (not symlinks) named after the missing file.

```
.no_exist/
└── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
    └── config_that_does_not_exist.json    # empty file
```

Disk usage is negligible since these are only empty marker files.

## Shared blob store

Files downloaded through Xet are deduplicated across repositories. Such a file is stored once at the cache root, under `blobs/`, and each repository that needs it gets a relative symlink instead of a copy:

```
<CACHE_DIR>/
├── blobs/
│   ├── .huggingface-shared-blobs                 # marker file, contains the layout version ("1")
│   └── 73/                                       # first two hex characters of the Xet hash
│       ├── 73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59                       # the file, named by its Xet hash (64 hex characters)
│       ├── 73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59.refs                  # manifest: one line per repo blob that references it (path relative to the cache root)
│       └── 73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59.lock                  # lock file
│
└── models--HuggingFaceTB--SmolLM2-135M-Instruct/
    └── blobs/
        └── 5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c -> ../../blobs/73/73b079dc7bd546aed26d20a82289bd752fc52a2fda13e7f2b551f3af73845b59
```

Key properties:
- The repo entry keeps its etag name and becomes a **relative symlink**: `../../blobs/{xet_hash[:2]}/{xet_hash}`
- The `snapshots/` layout does not change, so [file resolution](#file-resolution-logic) is unaffected
- The marker file identifies the store: a non-empty `blobs/` directory at the cache root without it is never used or modified
- The store requires symlinks and `hf_xet`. If sharing fails, the file is stored in the repo folder as before. `HF_HUB_DISABLE_SHARED_BLOBS=1` disables the store
- Only new downloads go through the store. Files written by older versions or by other clients stay regular files in the repo folder, so a cache can contain both

Implementations that only read the cache need no changes: following symlinks works as before.

Implementations that delete from the cache should treat a repo blob that is a symlink as a reference into the store:
- Delete the symlink in the repo's `blobs/`, not the shared file it points to
- Lock `<xet_hash>.lock` before checking the manifest and deleting
- Delete the shared file and its `.refs` only if no symlink listed in the manifest still points to it
- If the manifest is missing or can't be read, keep the shared file

See the [`huggingface_hub` cache guide](https://huggingface.co/docs/huggingface_hub/guides/manage-cache#shared-blobs-across-repos) for deletion behavior and limitations with older clients.

## Lock files

Lock files prevent concurrent processes from downloading the same blob simultaneously. They are stored in a `.locks/` directory at the cache root (not inside the repo folder):

```
<CACHE_DIR>/.locks/<repo_folder_name>/<blob_hash>.lock
```

Example:
```
<CACHE_DIR>/.locks/models--julien-c--EsperBERTo-small/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd.lock
```

## Full example

```
~/.cache/huggingface/hub/
├── .locks/
│   └── models--julien-c--EsperBERTo-small/
│       └── 403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd.lock
│
└── models--julien-c--EsperBERTo-small/
    ├── blobs/
    │   ├── [321M]  403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │   ├── [ 398]  7cb18dc9bafbfcf74629a4b760af1b160957a83e
    │   └── [1.4K]  d7edf6bd2a681fb0175f7735299831ee1b22b812
    │
    ├── refs/
    │   └── main    # contains "bbc77c8132af1cc5cf678da3f1ddf2de43606d48"
    │
    ├── snapshots/
    │   ├── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
    │   │   ├── README.md         -> ../../blobs/d7edf6bd2a681fb0175f7735299831ee1b22b812
    │   │   └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │   │
    │   └── bbc77c8132af1cc5cf678da3f1ddf2de43606d48/
    │       ├── README.md         -> ../../blobs/7cb18dc9bafbfcf74629a4b760af1b160957a83e
    │       └── pytorch_model.bin -> ../../blobs/403450e234d65943a7dcf7e05a771ce3c92faa84dd07db4ac20f592037a1e4bd
    │
    └── .no_exist/
        └── 2439f60ef33a0d46d85da5001d52aeda5b00ce9f/
            └── optional_config.json    # empty file
```

Note how `pytorch_model.bin` points to the **same blob** in both revisions. The 321 MB file is stored only once on disk.

## File resolution logic

To locate a cached file on disk:

1. **Resolve the revision to a commit hash**
   - If the revision is already a 40-character hex string, use it directly
   - Otherwise, read the file at `refs/{revision}` to get the commit hash

2. **Check the snapshot**
   - Look for `snapshots/{commit_hash}/{relative_path}`
   - If it exists (as a symlink or file), the file is cached. Follow the symlink to get the content

3. **Check non-existence**
   - Look for `.no_exist/{commit_hash}/{relative_path}`
   - If it exists, the file is known not to exist on the Hub for this revision

4. **Cache miss**
   - If neither path exists, the file has not been cached yet

## Windows behavior

The cache relies on **symbolic links**. On Windows systems where symlinks are not available, the cache operates in a **degraded mode**: actual file copies are placed directly in `snapshots/` instead of symlinks. The `blobs/` directory and the [shared blob store](#shared-blob-store) are not used in this mode.

This means the same file content may be duplicated across revisions, increasing disk usage. To enable symlink support on Windows, activate [Developer Mode](https://docs.microsoft.com/en-us/windows/apps/get-started/enable-your-device-for-development) or run as administrator.

### Pull Requests & Discussions
https://huggingface.co/docs/hub/repositories-pull-requests-discussions.md

# Pull requests and Discussions

Hub Pull requests and Discussions allow users to do community contributions to repositories. Pull requests and discussions work the same for all the repo types.

At a high level, the aim is to build a simpler version of other git hosts' (like GitHub's) PRs and Issues:
- no forks are involved: contributors push to a special `ref` branch directly on the source repo.
- there's no hard distinction between discussions and PRs: they are essentially the same so they are displayed in the same lists.
- they are streamlined for ML (i.e. models/datasets/spaces repos), not arbitrary repos.

_Note, Pull Requests and discussions can be enabled or disabled from the [repository settings](./repositories-settings#disabling-discussions--pull-requests)_

## List

By going to the community tab in any repository, you can see all Discussions and Pull requests. You can also filter to only see the ones that are open.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-list.png)

## View

The Discussion page allows you to see the comments from different users. If it's a Pull Request, you can see all the changes by going to the Files changed tab.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-view.png)

## Editing a Discussion / Pull request title

If you opened a PR or discussion, are the author of the repository, or have write access to it, you can edit the discussion title by clicking on the pencil button.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-edit-title.PNG)

## Pin a Discussion / Pull Request

If you have write access to a repository, you can pin discussions and Pull Requests. Pinned discussions appear at the top of all the discussions.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-pin.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-pinned.png)

## Lock a Discussion / Pull Request

If you have write access to a repository, you can lock discussions or Pull Requests. Once a discussion is locked, previous comments are still visible and users won't be able to add new comments.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-lock.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-locked.png)

## Comment edition and moderation

If you wrote a comment or have write access to the repository, you can edit the content of the comment from the contextual menu in the top-right corner of the comment box.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-menu.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-menu-edit.png)

Once the comment has been edited, a new link will appear above the comment. This link shows the edit history. 

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-edit-link.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-edit-history.png)

You can also hide a comment. Hiding a comment is irreversible, and nobody will be able to see its content nor edit it anymore.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-comment-hidden.png)

Read also [moderation](./moderation) to see how to report an abusive comment.

## Can I use Markdown and LaTeX in my comments and discussions?

Yes! You can use Markdown to add formatting to your comments. Additionally, you can utilize LaTeX for mathematical typesetting, your formulas will be rendered with [KaTeX](https://katex.org/) before being parsed in Markdown.

For LaTeX equations, you have to use the following delimiters:
- `$$ ... $$` for display mode
- `&#92;&#92;(...\\)` for inline mode (no space between the slashes and the parenthesis).

## How do I manage Pull requests locally?

Let's assume your PR number is 42. 

```bash
git fetch origin refs/pr/42:pr/42
git checkout pr/42
# Do your changes
git add .
git commit -m "Add your change"
git push origin pr/42:refs/pr/42
```

### Draft mode

Draft mode is the default status when opening a new Pull request from scratch in "Advanced mode". With this status, other contributors know that your Pull request is under work and it cannot be merged. When your branch is ready, just hit the "Publish" button to change the status of the Pull request to "Open". Note that once published you cannot go back to draft mode. 

## Deleting a Pull request ref

When a Pull request is closed or merged, you can delete its associated git ref (the branch storing the PR's commits) to free up storage space.

After closing or merging a PR, you'll see a notice at the bottom of the discussion showing the estimated storage that could be freed by deleting the ref. Click the "Delete ref" button to permanently remove the PR's git ref and reclaim the storage.

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/discussions-delete-ref.png)

> [!TIP]
> This is especially useful when the main branch has been squashed and files removed later on. Those files remain in the PR branch history even if they weren't added by the PR itself, taking up storage that could be freed.

> [!WARNING]
> Deleting a PR ref is irreversible. Once deleted, you won't be able to fetch or checkout the PR's commits locally anymore.

## Pull requests advanced usage

### Where in the git repo are changes stored?

Our Pull requests do not use forks and branches, but instead custom "branches" called `refs` that are stored directly on the source repo.

[Git References](https://git-scm.com/book/en/v2/Git-Internals-Git-References) are the internal machinery of git which already stores tags and branches.

The advantage of using custom refs (like `refs/pr/42` for instance) instead of branches is that they're not fetched (by default) by people (including the repo "owner") cloning the repo, but they can still be fetched on demand.

### Fetching all Pull requests: for git magicians 🧙‍♀️

You can tweak your local **refspec** to fetch all Pull requests:

1. Fetch

```bash
git fetch origin "refs/pr/*:refs/remotes/origin/pr/*"
```

2. create a local branch tracking the ref

```bash
git checkout pr/{PR_NUMBER}
# for example: git checkout pr/42
```

3. IF you make local changes, to push to the PR ref:

```bash
git push origin pr/{PR_NUMBER}:refs/pr/{PR_NUMBER}
# for example: git push origin pr/42:refs/pr/42
```

### Notifications
https://huggingface.co/docs/hub/notifications.md
