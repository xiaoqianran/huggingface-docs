# FAQ

## Kernel layers

### Why is the kernelization step needed as a separate step?

In earlier versions of `kernels`, a layer's `forward` method was replaced by
[use_kernel_forward_from_hub()](/docs/kernels/main/en/api/layers#kernels.use_kernel_forward_from_hub) and
[replace_kernel_forward_from_hub()](/docs/kernels/main/en/api/layers#kernels.replace_kernel_forward_from_hub). The new `forward` would dispatch
to a kernel based on the device type, whether a model was training, etc.
However, this approach was fundamentally incompatible with `torch.compile` since
it relied on data-dependent branching.

To avoid branching, we have to make dispatch decisions ahead of time, which is
what the [kernelize()](/docs/kernels/main/en/api/layers#kernels.kernelize) function does.

### Why does kernelization only replace `forward` methods?

There are some other possible approaches. The first is to completely replace
existing layers by kernel layers. However, since this would permit free-form
layer classes, it would be much harder to validate that layers are fully
compatible with the layers that they are replacing. For instance, they could
have completely different member variables. Besides that, we would also need to
hold on to the original layers, in case we need to revert to the base layers
when the model is [kernelize()](/docs/kernels/main/en/api/layers#kernels.kernelize)d again with different options.

A second approach would be to make an auxiliary layer that wraps the original
layer and the kernel layer and dispatches to the kernel layer. This wouldn't
have the issues of the first approach, because kernel layers could be similarly
strict as they are now, and we would still have access to the original layers
when [kernelize()](/docs/kernels/main/en/api/layers#kernels.kernelize)-ing the model again. However, this would change the
graph structure of the model and would break use cases where programs access the
model internals (e.g. `model.layers[0].attention.query_weight`) or rely on the
graph structure in other ways.

The approach of `forward`-replacement is the least invasive, because it
preserves the original model graph. It is also reversible, since even though the
`forward` of a layer _instance_ might be replaced, the corresponding class still
has the original `forward`.

## Misc

### How can I disable kernel reporting in the user-agent?

By default, we collect telemetry when a call to [get_kernel()](/docs/kernels/main/en/api/kernels#kernels.get_kernel) is made.
This only includes the `kernels` version, `torch` version, and the build
information for the kernel being requested.

You can disable this by setting `export HF_HUB_DISABLE_TELEMETRY=yes`.

### Kernels
https://huggingface.co/docs/kernels/main/api/kernels.md

# Kernels API Reference

## Main Functions

### get_kernel[[kernels.get_kernel]]

#### kernels.get_kernel[[kernels.get_kernel]]

```python
kernels.get_kernel(repo_id: str, revision: str | None = None, version: int | None = None, backend: str | None = None, user_agent: str | dict | None = None, trust_remote_code: bool | list[str] = False, check_arch: bool = True)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/load.py#L124)

**Parameters:**

repo_id (*str*) : The Hub repository containing the kernel.

revision (*str*, *optional*) : The specific revision (branch, tag, or commit) to download. Cannot be used together with *version*.

version (*int*, *optional*) : The kernel version to download. Cannot be used together with *revision*. Either *version* or *revision* must be specified.

backend (*str*, *optional*) : The backend to load the kernel for. Can only be *cpu* or the backend that Torch is compiled for. The backend will be detected automatically if not provided.

user_agent (*Union[str, dict]*, *optional*) : The *user_agent* info to pass to *snapshot_download()* for internal telemetry.

trust_remote_code (*bool | list[str]*, *optional*, defaults to *False*) : Whether to allow loading kernels from untrusted organisations. When `False`, only kernels from trusted organisations are allowed. When `True`, all repositories are allowed. A list of repository IDs allows only those repositories in addition to repositories from trusted organisations.

check_arch (*bool*, *optional*, defaults to *True*) : Whether to check that the kernel build supports the architecture (e.g. CUDA compute capability) of the current device. Kernels can support more architectures than they declare (e.g. through a Triton fallback), *check_arch=False* skips the check for such kernels.

**Returns:** `*ModuleType*`

The imported kernel module.

Load a kernel from the kernel hub.

This function downloads a kernel to the local Hugging Face Hub cache directory (if it was not downloaded before)
and then loads the kernel.

Example:
```python
import torch
from kernels import get_kernel

activation = get_kernel("kernels-community/relu", version=1)
x = torch.randn(10, 20, device="cuda")
out = torch.empty_like(x)
result = activation.relu(out, x)
```

### get_local_kernel[[kernels.get_local_kernel]]

#### kernels.get_local_kernel[[kernels.get_local_kernel]]

```python
kernels.get_local_kernel(repo_path: Path, backend: str | None = None, trust_remote_code: bool | list[str] = False, user_agent: str | dict | None = None, check_arch: bool = True)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/load.py#L202)

**Parameters:**

repo_path (*Path*) : The local path to the kernel repository.

backend (*str*, *optional*) : The backend to load the kernel for. Can only be *cpu* or the backend that Torch is compiled for. The backend will be detected automatically if not provided.

user_agent (*Union[str, dict]*, *optional*) : The *user_agent* info to pass to *snapshot_download()* for internal telemetry.

trust_remote_code (*bool | list[str]*, *optional*, defaults to *False*) : Whether to allow loading kernels from untrusted organisations. When `False`, only kernels from trusted organisations are allowed. When `True`, all repositories are allowed. A list of repository IDs allows only those repositories in addition to repositories from trusted organisations.

check_arch (*bool*, *optional*, defaults to *True*) : Whether to check that the kernel build supports the architecture (e.g. CUDA compute capability) of the current device. Kernels can support more architectures than they declare (e.g. through a Triton fallback), *check_arch=False* skips the check for such kernels.

**Returns:** `*ModuleType*`

The imported kernel module.

Import a kernel from a local kernel repository path.

If the kernel has any (transitive) dependencies, they will be downloaded.

### has_kernel[[kernels.has_kernel]]

#### kernels.has_kernel[[kernels.has_kernel]]

```python
kernels.has_kernel(repo_id: str, revision: str | None = None, version: int | None = None, backend: str | None = None, trust_remote_code: bool | list[str] = False, check_arch: bool = True)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/load.py#L261)

**Parameters:**

repo_id (*str*) : The Hub repository containing the kernel.

revision (*str*, *optional*) : The specific revision (branch, tag, or commit) to download. Cannot be used together with *version*.

version (*int*, *optional*) : The kernel version to download. Cannot be used together with *revision*. Either *version* or *revision* must be specified.

backend (*str*, *optional*) : The backend to load the kernel for. Can only be *cpu* or the backend that Torch is compiled for. The backend will be detected automatically if not provided.

trust_remote_code (*bool | list[str]*, *optional*, defaults to *False*) : Whether to allow loading kernels from untrusted organisations. When `False`, only kernels from trusted organisations are allowed. When `True`, all repositories are allowed. A list of repository IDs allows only those repositories in addition to repositories from trusted organisations.

check_arch (*bool*, *optional*, defaults to *True*) : Whether to check that the kernel build supports the architecture (e.g. CUDA compute capability) of the current device. Kernels can support more architectures than they declare (e.g. through a Triton fallback), *check_arch=False* skips the check for such kernels.

**Returns:** `*bool*`

*True* if a kernel is available for the current environment.

Check whether a kernel build exists for the current environment (framework version and backend).

If the kernel has any (transitive) dependencies, they will be checked as well.

### get_kernel_variants[[kernels.get_kernel_variants]]

#### kernels.get_kernel_variants[[kernels.get_kernel_variants]]

```python
kernels.get_kernel_variants(repo_id: str, revision: str | None = None, version: int | None = None, backend: str | None = None)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/variants.py#L886)

**Parameters:**

repo_id (`str`) : The Hub repository containing the kernel.

revision (`str`, *optional*) : The specific revision (branch, tag, or commit) to inspect. Cannot be used together with `version`.

version (`int`, *optional*) : The kernel version to inspect. Cannot be used together with `revision`. Either `version` or `revision` must be specified.

backend (`str`, *optional*) : The backend to resolve variants for. Can only be `cpu` or the backend that Torch is compiled for. The backend will be detected automatically if not provided.

**Returns:** `list[Decision]`

One `VariantAccepted` or `VariantRejected` per build variant
in the repository, compatible variants first.

Resolve all build variants of a kernel against the current environment.

The decisions are sorted with compatible variants first, the most preferred
variant leading.

Example:
```python
from kernels import get_kernel_variants, VariantAccepted

for decision in get_kernel_variants("kernels-community/activation", version=1):
    name = decision.variant.variant_str
    if isinstance(decision, VariantAccepted):
        print(f"{name}: compatible")
    else:
        print(f"{name}: rejected ({decision.reason})")

```

### get_loaded_kernels[[kernels.get_loaded_kernels]]

#### kernels.get_loaded_kernels[[kernels.get_loaded_kernels]]

```python
kernels.get_loaded_kernels()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/importer.py#L67)

**Returns:** `list[LoadedKernel]`

One [LoadedKernel](/docs/kernels/main/en/api/kernels#kernels.LoadedKernel) per distinct kernel variant path
loaded in this process.

Return a snapshot of every kernel that has been loaded into the current process.

The returned list is a new list; mutating it does not affect the registry.

Example:
```python
from kernels import get_kernel, get_loaded_kernels

get_kernel("kernels-community/activation", version=1)
for loaded in get_loaded_kernels():
    print(loaded.metadata.name, loaded.repo_info)
```

## Loading locked kernels

### load_kernel[[kernels.load_kernel]]

#### kernels.load_kernel[[kernels.load_kernel]]

```python
kernels.load_kernel(repo_id: str, lockfile: pathlib.Path | None, backend: str | None = None, check_arch: bool = True)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/load.py#L329)

**Parameters:**

repo_id (`str`) : The Hub repository containing the kernel.

lockfile (`Path`, *optional*) : Path to the lockfile. If not provided, the lockfile will be loaded from the caller's package metadata.

backend (`str`, *optional*) : The backend to load the kernel for. Can only be `cpu` or the backend that Torch is compiled for. The backend will be detected automatically if not provided.

check_arch (`bool`, *optional*, defaults to `True`) : Whether to check that the kernel build supports the architecture (e.g. CUDA compute capability) of the current device. Kernels can support more architectures than they declare (e.g. through a Triton fallback), `check_arch=False` skips the check for such kernels.

**Returns:** `ModuleType`

The imported kernel module.

Get a pre-downloaded, locked kernel.

This function will never download anything and will fail when a kernel is
not available locally.

If `lockfile` is not specified, the lockfile will be loaded from the caller's package metadata.

### get_locked_kernel[[kernels.get_locked_kernel]]

#### kernels.get_locked_kernel[[kernels.get_locked_kernel]]

```python
kernels.get_locked_kernel(repo_id: str, lockfile: pathlib.Path | None, trust_remote_code: bool | list[str] = False, user_agent: str | dict | None = None, check_arch: bool = True)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/load.py#L385)

**Parameters:**

repo_id (`str`) : The Hub repository containing the kernel.

lockfile (`Path`, *optional*) : Path to the lockfile. If not provided, the lockfile will be loaded from the caller's package metadata.

user_agent (`Union[str, dict]`, *optional*) : The `user_agent` info to pass to `snapshot_download()` for internal telemetry.

check_arch (`bool`, *optional*, defaults to `True`) : Whether to check that the kernel build supports the architecture (e.g. CUDA compute capability) of the current device. Kernels can support more architectures than they declare (e.g. through a Triton fallback), `check_arch=False` skips the check for such kernels.

**Returns:** `ModuleType`

The imported kernel module.

Get a kernel using a lock file.

## Loading with a custom resolver

### kernels.load.get_kernel_with_resolver[[kernels.load.get_kernel_with_resolver]]

#### kernels.load.get_kernel_with_resolver[[kernels.load.get_kernel_with_resolver]]

```python
kernels.load.get_kernel_with_resolver(api: HfApi, backend: str | None, kernel: KernelDependency, resolver: Resolver, kernel_validator: KernelValidator, metadata_validator: MetadataValidator)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/load.py#L82)

**Parameters:**

api (`HfApi`) : The Hugging Face Hub API client.

backend (`str` or `None`) : The backend to load the kernel for. Can only be `cpu` or the backend that Torch is compiled for. Pass `None` to detect the backend automatically.

kernel ([KernelDependency](/docs/kernels/main/en/api/kernels#kernels.resolve.KernelDependency)) : The kernel to load.

resolver ([Resolver](/docs/kernels/main/en/api/kernels#kernels.resolve.Resolver)) : The resolver used to resolve the kernel and its (transitive) dependencies.

kernel_validator ([KernelValidator](/docs/kernels/main/en/api/kernels#kernels.validate.KernelValidator)) : The validator to apply to the kernels in the kernel dependency tree.

metadata_validator ([MetadataValidator](/docs/kernels/main/en/api/kernels#kernels.validate.MetadataValidator)) : The validator to apply to the metadata in the kernel dependency tree.

**Returns:** `ModuleType`

The imported kernel module.

Load a kernel and its (transitive) dependencies using the given resolver.

### kernels.hf_hub.get_hf_api[[kernels.hf_hub.get_hf_api]]

#### kernels.hf_hub.get_hf_api[[kernels.hf_hub.get_hf_api]]

```python
kernels.hf_hub.get_hf_api(user_agent: str | dict | None = None)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/hf_hub.py#L29)

Returns an instance of HfApi with proper settings.

## Resolving kernel dependencies

### KernelDependency[[kernels.resolve.KernelDependency]]

#### kernels.resolve.KernelDependency[[kernels.resolve.KernelDependency]]

```python
kernels.resolve.KernelDependency(repo_id, version)
```

A dependency on another kernel, identified by a repository ID and a
`KernelVersion`. Its `repo_id` and `version` attributes are read-only.

### KernelVersion[[kernels.resolve.KernelVersion]]

#### kernels.resolve.KernelVersion[[kernels.resolve.KernelVersion]]

```python
kernels.resolve.KernelVersion()
```

A kernel version: either a numeric version or a git revision string.

#### KernelVersion.Version[[kernels.resolve.KernelVersion.Version]]

#### kernels.resolve.KernelVersion.Version[[kernels.resolve.KernelVersion.Version]]

```python
kernels.resolve.KernelVersion.Version(version)
```

A numbered kernel version.

#### KernelVersion.Revision[[kernels.resolve.KernelVersion.Revision]]

#### kernels.resolve.KernelVersion.Revision[[kernels.resolve.KernelVersion.Revision]]

```python
kernels.resolve.KernelVersion.Revision(revision)
```

A Git branch, tag, or commit.

### Resolver[[kernels.resolve.Resolver]]

Implement `resolve(api=..., backend=..., kernel=...)` to return a
[LocalKernel](/docs/kernels/main/en/api/kernels#kernels.resolve.LocalKernel) or [RemoteKernel](/docs/kernels/main/en/api/kernels#kernels.resolve.RemoteKernel). Return
`None` when the resolver cannot resolve the dependency.

#### kernels.resolve.Resolver[[kernels.resolve.Resolver]]

```python
kernels.resolve.Resolver(*args, **kwargs)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L271)

Locate a build variant for a kernel dependency.

#### resolve[[kernels.resolve.Resolver.resolve]]

```python
resolve(api: HfApi, backend: str | None, kernel: KernelDependency)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L274)

Resolve a kernel dependency to a location.

Returns `None` when the kernel cannot be resolved.

### SequentialResolver[[kernels.resolve.SequentialResolver]]

#### kernels.resolve.SequentialResolver[[kernels.resolve.SequentialResolver]]

```python
kernels.resolve.SequentialResolver(resolvers: list[kernels._internals.resolver.Resolver])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L284)

Sequential kernel solver.

This solver tries the embedded solvers sequentially until one succeeds.

### RepoPathsResolver[[kernels.resolve.RepoPathsResolver]]

#### kernels.resolve.RepoPathsResolver[[kernels.resolve.RepoPathsResolver]]

```python
kernels.resolve.RepoPathsResolver(local_kernels: dict[str, pathlib.Path])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L478)

Path-based kernel solver.

This solver uses a repo ID to path mapping to solve kernel dependencies.

### KernelPathsResolver[[kernels.resolve.KernelPathsResolver]]

#### kernels.resolve.KernelPathsResolver[[kernels.resolve.KernelPathsResolver]]

```python
kernels.resolve.KernelPathsResolver(kernel_paths: KernelPaths)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L461)

Path-based kernel solver.

This solver uses a kernel dependency to path mapping to solve kernel
dependencies.

### HubResolver[[kernels.resolve.HubResolver]]

#### kernels.resolve.HubResolver[[kernels.resolve.HubResolver]]

```python
kernels.resolve.HubResolver(trust_remote_code: bool | list[str])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L303)

Hugging Face Hub kernel solver.

This solver solves a kernel dependency by finding the kernel on the Hub.

### HubCacheResolver[[kernels.resolve.HubCacheResolver]]

#### kernels.resolve.HubCacheResolver[[kernels.resolve.HubCacheResolver]]

```python
kernels.resolve.HubCacheResolver(trust_remote_code: bool | list[str])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L373)

Hugging Face Hub cache kernel solver.

This solver solves a kernel dependency from the local Hugging Face Hub
cache. The kernel must already be present in the cache.

### LockedHubResolver[[kernels.resolve.LockedHubResolver]]

#### kernels.resolve.LockedHubResolver[[kernels.resolve.LockedHubResolver]]

```python
kernels.resolve.LockedHubResolver(kernel_locks: KernelLocks, trust_remote_code: bool | list[str])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L410)

Lock file Hugging Face Hub kernel solver.

This solver uses a lock file to solve kernel dependencies from the Hub.

### LockedHubCacheResolver[[kernels.resolve.LockedHubCacheResolver]]

#### kernels.resolve.LockedHubCacheResolver[[kernels.resolve.LockedHubCacheResolver]]

```python
kernels.resolve.LockedHubCacheResolver(kernel_locks: KernelLocks, trust_remote_code: bool | list[str])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L433)

Lock file Hugging Face Hub cache kernel solver.

This solver uses a lock file to solve kernel dependencies from the local
Hugging Face Hub cache. The kernel must already be present in the cache.

### KernelLock[[kernels.lock.KernelLock]]

#### kernels.lock.KernelLock[[kernels.lock.KernelLock]]

```python
kernels.lock.KernelLock(commit)
```

A locked kernel revision.

#### from_json[[kernels.lock.KernelLock.from_json]]

```python
from_json(s)
```

Parse a `KernelLock` from a JSON string.

#### to_json[[kernels.lock.KernelLock.to_json]]

```python
to_json()
```

Serialize the lock to a pretty-printed JSON string.

### KernelLocks[[kernels.lock.KernelLocks]]

#### kernels.lock.KernelLocks[[kernels.lock.KernelLocks]]

```python
kernels.lock.KernelLocks(locks)
```

Multiple kernel locks keyed by the dependency they resolve.

#### from_json[[kernels.lock.KernelLocks.from_json]]

```python
from_json(s)
```

Parse a `KernelLocks` collection from a JSON string.

#### get[[kernels.lock.KernelLocks.get]]

```python
get(dependency, default = None)
```

Get the lock for `dependency`, or `default` if it is not locked.

#### items[[kernels.lock.KernelLocks.items]]

```python
items()
```

Get the (dependency, lock) pairs.

#### keys[[kernels.lock.KernelLocks.keys]]

```python
keys()
```

Get the locked dependencies.

#### to_json[[kernels.lock.KernelLocks.to_json]]

```python
to_json()
```

Serialize the locks collection to a pretty-printed JSON string.

#### values[[kernels.lock.KernelLocks.values]]

```python
values()
```

Get the kernel locks.

### KernelPaths[[kernels.resolve.KernelPaths]]

#### kernels.resolve.KernelPaths[[kernels.resolve.KernelPaths]]

```python
kernels.resolve.KernelPaths(paths)
```

A collection of kernel paths keyed by the dependency they resolve.

It behaves as a read-only mapping from `KernelDependency`
objects to local paths. The constructor accepts strings and path-like objects as values.

#### from_json[[kernels.resolve.KernelPaths.from_json]]

```python
from_json(s)
```

Parse a `KernelPaths` collection from a JSON string.

#### get[[kernels.resolve.KernelPaths.get]]

```python
get(dependency, default = None)
```

Get the path for `dependency`, or `default` if it has no path.

#### items[[kernels.resolve.KernelPaths.items]]

```python
items()
```

Get the (dependency, path) pairs.

#### keys[[kernels.resolve.KernelPaths.keys]]

```python
keys()
```

Get the dependencies.

#### to_json[[kernels.resolve.KernelPaths.to_json]]

```python
to_json()
```

Serialize the paths collection to a pretty-printed JSON string.

#### values[[kernels.resolve.KernelPaths.values]]

```python
values()
```

Get the kernel paths.

### LocalKernel[[kernels.resolve.LocalKernel]]

#### kernels.resolve.LocalKernel[[kernels.resolve.LocalKernel]]

```python
kernels.resolve.LocalKernel(variant_path: Path, metadata: Metadata, origin: RemoteKernel | None = None)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L30)

A kernel that can be loaded from a local path.

`origin` is `None` if the kernel was a local kernel before installation,
otherwise it will point to the remote kernel that was intalled.

#### get_file[[kernels.resolve.LocalKernel.get_file]]

```python
get_file(filename: str, api: HfApi)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L46)

Return the local path of a file in this build variant.

### RemoteKernel[[kernels.resolve.RemoteKernel]]

#### kernels.resolve.RemoteKernel[[kernels.resolve.RemoteKernel]]

```python
kernels.resolve.RemoteKernel(repo_id: str, revision: Oid, metadata: Metadata, variant: kernels._internals.variants.ArchVariant | kernels._internals.variants.NoarchVariant | kernels._internals.variants.SdkVariant)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L56)

A kernel that can be loaded from a remote path.

#### get_file[[kernels.resolve.RemoteKernel.get_file]]

```python
get_file(filename: str, api: HfApi)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/resolver.py#L68)

Download one file from this variant at the resolved commit.

## Validating kernels

### MetadataValidator[[kernels.validate.MetadataValidator]]

Implement `validate_metadata(metadata=..., variant=...)` to check each build
variant’s metadata before installation.

#### kernels.validate.MetadataValidator[[kernels.validate.MetadataValidator]]

```python
kernels.validate.MetadataValidator(*args, **kwargs)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L32)

Metadata validator for a kernel build variant.

### KernelValidator[[kernels.validate.KernelValidator]]

Implement `validate_kernel(kernel=...)` to check each installed
[LocalKernel](/docs/kernels/main/en/api/kernels#kernels.resolve.LocalKernel) before import.

#### kernels.validate.KernelValidator[[kernels.validate.KernelValidator]]

```python
kernels.validate.KernelValidator(*args, **kwargs)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L149)

Kernel (build variant) validator.

### AllMetadataValidator[[kernels.validate.AllMetadataValidator]]

#### kernels.validate.AllMetadataValidator[[kernels.validate.AllMetadataValidator]]

```python
kernels.validate.AllMetadataValidator(validators: list[kernels._internals.validate.MetadataValidator])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L131)

Apply multiple validators to a kernel dependency tree.

### AllKernelValidator[[kernels.validate.AllKernelValidator]]

#### kernels.validate.AllKernelValidator[[kernels.validate.AllKernelValidator]]

```python
kernels.validate.AllKernelValidator(validators: list[kernels._internals.validate.KernelValidator])
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L243)

Apply multiple validators to a kernel dependency tree.

### ArchValidator[[kernels.validate.ArchValidator]]

#### kernels.validate.ArchValidator[[kernels.validate.ArchValidator]]

```python
kernels.validate.ArchValidator()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L49)

Validate architecture compatibility for a kernel build variant.

### DependencyValidator[[kernels.validate.DependencyValidator]]

#### kernels.validate.DependencyValidator[[kernels.validate.DependencyValidator]]

```python
kernels.validate.DependencyValidator()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L38)

Validate the Python dependencies of a kernel build variant.

### DirtyValidator[[kernels.validate.DirtyValidator]]

#### kernels.validate.DirtyValidator[[kernels.validate.DirtyValidator]]

```python
kernels.validate.DirtyValidator()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L56)

Warn when a kernel variant was built from a dirty git tree.

### MinverValidator[[kernels.validate.MinverValidator]]

#### kernels.validate.MinverValidator[[kernels.validate.MinverValidator]]

```python
kernels.validate.MinverValidator()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L107)

Validate that the installed `kernels` library meets the minimum version
required by a kernel.

### SignatureValidator[[kernels.validate.SignatureValidator]]

#### kernels.validate.SignatureValidator[[kernels.validate.SignatureValidator]]

```python
kernels.validate.SignatureValidator(policy: VerificationPolicy | None = None)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L156)

Verify the signature of a kernel build variant.

Only kernels with a known Hub origin are verified, since local kernels
are typically for development and not signed.

This only verifies the authenticity of the kernel metadata. Use
`DigestValidator` to verify that the kernel file hashes match the
metadata.

Verification issues are currently reported as warnings. However, an
exception will be raised in future versions.

### DigestValidator[[kernels.validate.DigestValidator]]

#### kernels.validate.DigestValidator[[kernels.validate.DigestValidator]]

```python
kernels.validate.DigestValidator()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L201)

Verify that the files of a kernel build variant match the digest in its metadata.

Kernels with a known Hub origin are only hashed once, later loads use the
verification receipt. Local kernels are hashed on every load, since their
files may change.

Raises an exception when the files do not match the digest. A kernel without
a digest is loaded with a warning, since its integrity cannot be verified.

### default_metadata_validators[[kernels.validate.default_metadata_validators]]

#### kernels.validate.default_metadata_validators[[kernels.validate.default_metadata_validators]]

```python
kernels.validate.default_metadata_validators()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L141)

The metadata validators that are applied to every kernel dependency tree.

### default_kernel_validators[[kernels.validate.default_kernel_validators]]

#### kernels.validate.default_kernel_validators[[kernels.validate.default_kernel_validators]]

```python
kernels.validate.default_kernel_validators()
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/validate.py#L237)

The kernel validators that are applied to every kernel dependency tree.

## Classes

### Metadata[[kernels.Metadata]]

#### kernels.Metadata[[kernels.Metadata]]

```python
kernels.Metadata()
```

Parsed `metadata.json` for a kernel build variant.

#### from_bytes[[kernels.Metadata.from_bytes]]

```python
from_bytes(bytes)
```

Parse `metadata.json` from JSON in a byte array.

Raises `ValueError` on any parse error.

#### read_from_file[[kernels.Metadata.read_from_file]]

```python
read_from_file(metadata_path)
```

Parse `metadata.json` at the given path.

Raises `ValueError` on any I/O or parse error.

### LoadedKernel[[kernels.LoadedKernel]]

#### kernels.LoadedKernel[[kernels.LoadedKernel]]

```python
kernels.LoadedKernel(metadata: Metadata, module: module, repo_info: kernels._internals.hf_hub.RepoInfo | None)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/importer.py#L26)

This dataclass provides information about a loaded kernel:

- `metadata` (`Metadata`): kernel metadata.
- `module` (`ModuleType`): the imported kernel module.
- `repo_info` (`kernels._internals.hf_hub.RepoInfo | None`): populated whenever the
  Hub repository the kernel came from is known.

The metadata includes the following properties that describe a kernel:

- `id` (`str`): kernel identifier that is unique to the kernel version + backend.
- `name` (`str`): the name of the kernel.
- `version` (`int`): the version of the kernel.
- `build_layout` (`BuildLayout`): the layout of the files in the build
  variant (`FILES` or `ZIP`).
- `kernels_minver` (`Version | None`): the minimum `kernels` library
  version required to load the kernel.
- `license` (`str`): the license of the kernel.
- `upstream` (`str | None`): the original upstream repository of the kernel.
- `source` (`str | None`): the kernel-builder formatted source repository.
- `python_depends` (`list[str]`): required Python dependencies.
- `backend`: information about the kernel's backend.

### RepoInfo[[kernels.RepoInfo]]

#### kernels.RepoInfo[[kernels.RepoInfo]]

```python
kernels.RepoInfo(repo_id: str, revision: Oid)
```

[Source](https://github.com/huggingface/kernels/blob/main/kernels/src/kernels/_internals/hf_hub.py#L83)

This dataclass stores the origin of the kernel.

The following fields are available:

- `repo_id` (`str`): the Hub repository containing the kernel.
- `revision` (`Oid`): the commit of the kernel.

### Layers
https://huggingface.co/docs/kernels/main/api/layers.md
