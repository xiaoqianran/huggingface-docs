# Secure your kernels

## Introduction

As a kernel builder, you provide code that might be run on thousands or even
millions of machines. This comes with the responsibility of ensuring no
malicious code is distributed.

Below, we provide guidelines to help avoid common attack vectors. These are _in
addition to_ common-sense security practices, such as keeping your
credentials/tokens safe, being vigilant against machine compromise, and doing
proper code reviews.

## Handling pull requests

The Hugging Face Hub allows users to submit pull requests to your repositories.
**Never** merge a pull request that contains a `build/` directory. The binaries
inside the `build/` directory might be compromised even when the source code
looks fine. When a pull request includes `build/`, ask the submitter to
re-submit it without builds. Build the kernel on your own trusted infrastructure
after the PR is merged.

When a PR does not contain build outputs and is ready to review, _carefully_
review every changed line, also taking security into account. Even if the PR is
from a trusted party, review it as if their credentials might have been
compromised.

## Build hygiene

If possible, do builds on a dedicated build machine/VM that is only used for
sandboxed builds (non-macOS kernel-builder builds are sandboxed as well).
Specialized machines are less likely to be compromised, especially when they are
accessed with a hardware-stored SSH key that requires user interaction.

## Supporting reproducibility

Reproducible builds are very helpful to verify that no malicious code has
slipped into a kernel. If a kernel build is reproducible, then anyone can
rebuild a kernel and verify the binaries match the distributed binaries. Full
reproducibility is a goal we are working toward in `kernel-builder`.

However, this also requires assistance from the kernel builder. This section
describes what you need to do to make reproducible builds possible.

### Only build kernels with Nix sandboxing enabled.

Nix can be used with sandboxing disabled to support systems that do not support
sandboxing (e.g. Linux systems that are configured to disable mount/network
namespaces). **Never** build kernels with sandboxing disabled. Not only can this
cause stray system dependencies to be picked up, but it can also cause other
impurities to slip into the build, making it impossible to reproduce the build.
You can verify that sandboxing is enabled using `nix-info`:

```bash
$ nix-shell -p nix-info --run "nix-info -m"
 - system: `"x86_64-linux"`
 - host os: `Linux 6.12.39, NixOS, 25.11 (Xantusia), 25.11.20250723.1744f3d`
 - multi-user?: `yes`
 - sandbox: `yes`
 - version: `nix-env (Nix) 2.28.4`
 - nixpkgs: `/nix/store/fqwc3ghi5qfdmzklpwssbamxcqj1vgl3-source`
```

### Do not build from dirty Git trees

Before building a kernel, ensure that all changes are committed. This makes it
possible to reproduce a build from exactly the same source code. We bake the git
shorthash into the ops name, so that it is clear from which git hash a kernel
was built.

The build [`provenance`](kernel-requirements) records a `dirty` flag when a
variant was built from a working tree with uncommitted changes. To keep these
builds from slipping by unnoticed:

- `kernel-builder upload` prints a warning listing every dirty variant it is
  about to publish.
- The `kernels` loader emits a warning when a kernel variant it loads was built
  from a dirty tree.

### GitHub Actions & HF Jobs
https://huggingface.co/docs/kernels/main/builder/github-actions.md

# Building and testing kernels with GitHub Actions

Compiling a kernel is CPU-intensive and testing it requires an accelerator (such
as a GPU), two things that GitHub's standard runners do not provide cheaply.
Instead of maintaining self-hosted runners, you can offload both steps to
[Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)
directly from a GitHub Actions workflow.

Two prebuilt actions make this possible:

- [`huggingface/kernel-builder-job`](https://github.com/huggingface/kernel-builder-job)
  runs the Nix kernel builder on a CPU flavor and publishes the built kernel to
  the Hub.
- [`huggingface/hf-jobs-action`](https://github.com/huggingface/hf-jobs-action)
  runs an arbitrary script on any flavor (including GPUs), which is convenient
  for testing the kernel you just built. This also helps to test the kernel
  across different hardware.

A typical setup has two workflows: one that **builds** the kernel on push, and
one that **tests** it on a GPU. They communicate through the Hub, the build
uploads artifacts, the test pulls them back down.

## Prerequisites

- An [HF access token](https://huggingface.co/settings/tokens) with the
  `job.write` permission. If the test job loads gated models, the token also
  needs read access to them.
- The token stored as a repository secret named `HF_TOKEN` (**Settings → Secrets
  and variables → Actions**).
- A kernel repository on the Hub to upload to, with kernel-creation access for
  the owning user or org (see
  [Building kernels](build#uploading-your-kernel-to-the-hub)).

> [!NOTE] Jobs run under the `namespace` you specify (your username or an org)
> and count against that namespace's compute quota.

## Building on push

The build action checks out nothing by itself, your script clones the exact
commit and invokes `kernel-builder`, which comes preinstalled in the default job
image. Compilation happens on the HF Jobs CPU flavor, and `build-and-upload`
pushes the finished variants to the Hub.

```yaml
# .github/workflows/build-kernel.yml
name: Build Kernel

on:
  push:
    branches: [main]
    paths:
      - "csrc/**"
      - "torch-ext/**"
      - build.toml
      - flake.nix
      - flake.lock
  workflow_dispatch:

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Build kernel via HF Jobs
        uses: huggingface/kernel-builder-job@main
        with:
          token: ${{ secrets.HF_TOKEN }}
          namespace: your-username
          flavor: cpu-xl
          timeout: "21600"
          script: |
            # The container starts with `set -x`; disable tracing so the
            # token below is not echoed into the streamed logs.
            set +x
            export HF_TOKEN="${{ secrets.HF_TOKEN }}"
            # Rebuild artifacts, so skip pulling existing LFS blobs.
            export GIT_LFS_SKIP_SMUDGE=1

            git clone "${{ github.server_url }}/${{ github.repository }}" kernel
            cd kernel
            git checkout "${{ github.sha }}"

            kernel-builder build-and-upload \
              --max-jobs 4 \
              --cores 8 \
              --repo-id your-username/your-kernel
```

The path filter keeps the build from running on unrelated commits, and
`workflow_dispatch` lets you trigger it by hand from the **Actions** tab. The
upload destination is taken from `--repo-id` (or, if omitted, from the
`repo-id`/`version` fields in `build.toml`).

> [!TIP] Builds can take a long time on the first run because every PyTorch and
> CUDA variant is compiled. Set a generous `timeout` (the example allows six
> hours) and rely on the
> [Hugging Face binary cache](build#using-the-hugging-face-binary-cache) to
> keep subsequent builds fast.

You can speed up builds by tuning how much work runs in parallel. `--max-jobs`
sets how many kernel variants are built concurrently, while `--cores` sets how
many CPU cores each of those jobs may use. Pick values that fit the chosen CPU
`flavor`: a larger flavor (such as `cpu-xl`) has more cores to spread across
jobs, so raising `--max-jobs` and `--cores` together shortens the total build
time. Setting them too high for the flavor only adds scheduling overhead.

### `kernel-builder-job` inputs

| Input       | Required | Default                                         | Description                                       |
| ----------- | -------- | ----------------------------------------------- | ------------------------------------------------- |
| `token`     | yes      |                                                 | HF token with `job.write` permission.             |
| `namespace` | yes      |                                                 | HF namespace (username or org) that owns the job. |
| `script`    | yes      |                                                 | Shell script to run in the container.             |
| `flavor`    | no       | `cpu-upgrade`                                   | Hardware flavor (e.g. `cpu-xl`).                  |
| `image`     | no       | `ghcr.io/huggingface/kernel-builder-job:latest` | Container image to run the build in.              |
| `timeout`   | no       | `1200`                                          | Maximum seconds to wait for the job.              |

The action exposes `job_id` and `job_url` outputs that link to the run on
huggingface.co.

> [!NOTE] The default image ships `kernel-builder` on `PATH`, so the script can
> call it directly. Every push to the action's `main` branch republishes
> `:latest` and also pushes an immutable `sha-<commit>` tag, so you can pin a
> known-good image through the `image` input. If you point `image` at your own
> image that only has Nix, either install the CLI first with
> `nix profile install --accept-flake-config github:huggingface/kernels#kernel-builder`
> or invoke it ad-hoc with
> `nix run github:huggingface/kernels#kernel-builder -- build-and-upload ...`.

## Testing on a GPU

Once the kernel is on the Hub, the generic jobs action runs a test script on a
GPU flavor. The `files` input copies repository files into the container (under
`/tmp/files` by default), and a
[`uv` script](https://docs.astral.sh/uv/guides/scripts/) with inline
dependencies keeps the environment self-contained.

```yaml
# .github/workflows/run-tests.yml
name: Run tests

on:
  push:
    branches: [main]
    paths:
      - scripts/test.py
  workflow_dispatch:

jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run test.py on an HF Jobs GPU
        uses: huggingface/hf-jobs-action@main
        with:
          token: ${{ secrets.HF_TOKEN }}
          namespace: your-username
          flavor: rtx-pro-6000
          image: ghcr.io/astral-sh/uv:python3.10-bookworm
          timeout: "3600"
          files: scripts/test.py
          script: |
            set +x
            export HF_TOKEN="${{ secrets.HF_TOKEN }}"
            uv run /tmp/files/test.py
```

The test script pulls the kernel straight from the Hub with the
[`kernels`](../basic-usage) library, so it always runs against the artifacts
the build workflow just published:

```python
# scripts/test.py
# /// script
# dependencies = ["kernels", "torch"]
# ///
from kernels import get_kernel

kernel = get_kernel("your-username/your-kernel")
# ... exercise the kernel and assert on the results ...
```

Run the build workflow before the test workflow so the Hub has a fresh kernel to
pull. For tightly coupled steps, you can also have one workflow trigger the
other, or combine both jobs in a single workflow with a `needs:` dependency.

### `hf-jobs-action` inputs

| Input        | Required | Default      | Description                                             |
| ------------ | -------- | ------------ | ------------------------------------------------------- |
| `token`      | yes      |              | HF token with `job.write` permission.                   |
| `namespace`  | yes      |              | HF namespace (username or org) that owns the job.       |
| `image`      | yes      |              | Container image to run.                                 |
| `script`     | yes      |              | Shell script to execute in the container.               |
| `flavor`     | no       | `cpu-basic`  | Hardware flavor (e.g. `rtx-pro-6000`).                  |
| `files`      | no       |              | Newline-separated repo files to copy into the job.      |
| `files_dest` | no       | `/tmp/files` | Directory the files are copied to inside the container. |
| `env`        | no       | `{}`         | Environment variables as a JSON object.                 |
| `timeout`    | no       | `1200`       | Maximum seconds to wait for the job.                    |

## Choosing a flavor

Flavors map to the machine types available on Hugging Face Jobs, CPU flavors
such as `cpu-upgrade` and `cpu-xl` for builds, and GPU flavors such as `l4x1`,
`a100-large`, `h200`, or `rtx-pro-6000` for tests. Pick the most reasonable GPU
that fits your model to keep jobs low cost. The current list and pricing are in
the
[Hugging Face Jobs documentation](https://huggingface.co/docs/huggingface_hub/guides/jobs).

> [!NOTE] HF Jobs currently only offers a few CPU architectures, so the kernel
> is built for whatever architecture the available CPU flavors provide. This is
> a current limitation to keep in mind if you need to target a specific
> architecture.

> [!WARNING] HF Jobs containers start with shell tracing enabled (`set -x`).
> Always run `set +x` before exporting `HF_TOKEN` so the token does not leak
> into the streamed build logs.

### CLI reference for kernel-builder
https://huggingface.co/docs/kernels/main/builder-cli.md
