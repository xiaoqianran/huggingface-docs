# Kernels

> The Kernel Hub allows Python libraries and applications to load compute kernels directly from the Hub.

Each page below links to its Markdown. The text of every page is in [llms-full.txt](https://huggingface.co/docs/kernels/main/llms-full.txt) (288 KB), and the text of each section in:

- [Get started](https://huggingface.co/docs/kernels/main/llms-full/get-started.txt): 3 pages, 6 KB
- [Use kernels](https://huggingface.co/docs/kernels/main/llms-full/use-kernels.txt): 8 pages, 54 KB
- [Python API](https://huggingface.co/docs/kernels/main/llms-full/python-api.txt): 2 pages, 61 KB
- [kernels CLI](https://huggingface.co/docs/kernels/main/llms-full/kernels-cli.txt): 10 pages, 38 KB
- [Build kernels](https://huggingface.co/docs/kernels/main/llms-full/build-kernels.txt): 8 pages, 72 KB
- [kernel-builder CLI](https://huggingface.co/docs/kernels/main/llms-full/kernel-builder-cli.txt): 2 pages, 13 KB
- [Advanced practices](https://huggingface.co/docs/kernels/main/llms-full/advanced-practices.txt): 1 page, 7 KB
- [Kernel specifications](https://huggingface.co/docs/kernels/main/llms-full/kernel-specifications.txt): 2 pages, 23 KB
- [Concepts & design](https://huggingface.co/docs/kernels/main/llms-full/concepts-design.txt): 3 pages, 10 KB
- [Resources](https://huggingface.co/docs/kernels/main/llms-full/resources.txt): 2 pages, 2 KB

## Get started

- [Kernels](https://huggingface.co/docs/kernels/main/index.md): The Kernel Hub allows Python libraries and applications to load compute kernels directly from the Hub.
- [Why kernels?](https://huggingface.co/docs/kernels/main/why_kernels.md): Our goal with the `kernels` package is manifold:
- [Installation](https://huggingface.co/docs/kernels/main/installation.md): Install the `kernels` package with `pip` (requires `torch>=2.5` and CUDA):

## Use kernels

- [Quickstart](https://huggingface.co/docs/kernels/main/basic-usage.md): Here is how you would use the activation kernels from the Hugging Face Hub:
- [Use layers](https://huggingface.co/docs/kernels/main/layers.md): A kernel can provide layers in addition to kernel functions.
- [Lock kernel versions](https://huggingface.co/docs/kernels/main/locking.md): Projects that use `setuptools` can lock the kernel versions that should be used.
- [Environment variables](https://huggingface.co/docs/kernels/main/env.md): The directory to use as the local kernel cache.
- [Projects using kernels](https://huggingface.co/docs/kernels/main/integrating-kernels.md): This page shows how different projects use `kernels`.
- [Migrate from older versions](https://huggingface.co/docs/kernels/main/migration.md): Before `kernels` 0.12, kernels could be pulled from a repository without specifying a version.
- [Kernels security](https://huggingface.co/docs/kernels/main/security.md): `kernels` downloads and loads remote code, so you need clear trust boundaries.
- [FAQ](https://huggingface.co/docs/kernels/main/faq.md): In earlier versions of `kernels`, a layer's `forward` method was replaced by use_kernel_forward_from_hub() and replace_kernel_forward_from_hub().

## Python API

- [Kernels](https://huggingface.co/docs/kernels/main/api/kernels.md): Parameters:
- [Layers](https://huggingface.co/docs/kernels/main/api/layers.md): Parameters:

## kernels CLI

- [Overview](https://huggingface.co/docs/kernels/main/cli.md): The `kernels` CLI provides commands for managing compute kernels.
- [kernels cache ls](https://huggingface.co/docs/kernels/main/cli-cache.md): List kernel versions stored in the local Hugging Face cache.
- [kernels info](https://huggingface.co/docs/kernels/main/cli-info.md): Use `kernels info` to describe a kernel from a Hub repo ID or a local path.
- [kernels describe-api](https://huggingface.co/docs/kernels/main/cli-describe-api.md): Use `kernels describe-api` to list a kernel's public functions and layers from the `symbols.json` generated at build time.
- [kernels variants](https://huggingface.co/docs/kernels/main/cli-variants.md): Use `kernels variants` to list the build variants of the latest kernel version on the Hub, together with compatibility decisions for your current system.
- [kernels versions (deprecated)](https://huggingface.co/docs/kernels/main/cli-versions.md): Use `kernels versions` to list all available versions of a kernel on the Hub and marks compatible versions.
- [kernels lock](https://huggingface.co/docs/kernels/main/cli-lock.md): Use `kernels lock` to generate a `kernels.lock` file that pins kernel dependencies to specific revisions.
- [kernels download](https://huggingface.co/docs/kernels/main/cli-download.md): Use `kernels download` to download kernels that have been locked in a project's `kernels.lock` file.
- [kernels benchmark](https://huggingface.co/docs/kernels/main/cli-benchmark.md): Use `kernels benchmark` to run benchmark scripts shipped with a kernel repository.
- [kernels verify-signature](https://huggingface.co/docs/kernels/main/cli-verify-signature.md): Use `kernels verify-signature` to verify the metadata signature and check that kernel files match the digest embedded in the metadata.

## Build kernels

- [Write kernels](https://huggingface.co/docs/kernels/main/builder/writing-kernels.md): The Kernel Hub allows Python libraries and applications to load compute kernels directly from the Hub.
- [Build with Nix](https://huggingface.co/docs/kernels/main/builder/build.md): The kernel builder uses Nix for building kernels.
- [Develop locally](https://huggingface.co/docs/kernels/main/builder/local-dev.md): `kernel-builder` builds kernels in a sandbox.
- [Set up your IDE](https://huggingface.co/docs/kernels/main/builder/ide-setup.md): Language servers do not interpret `build.toml`, so IDE completion for CUDA, ROCm, framework headers, and the kernel's Python wrapper does not work out of the box.
- [Set up for Metal kernels](https://huggingface.co/docs/kernels/main/builder/metal.md): Instructions on this page assume that you installed Nix with the Determinate Nix installer.
- [Develop kernels with agents](https://huggingface.co/docs/kernels/main/builder/agents-guide.md): Code agents are a good fit to build custom kernels because the hard part is not just writing in Domain Specific Language (DSLs) like CUDA.
- [Secure your kernels](https://huggingface.co/docs/kernels/main/builder/security.md): As a kernel builder, you provide code that might be run on thousands or even millions of machines.
- [GitHub Actions & HF Jobs](https://huggingface.co/docs/kernels/main/builder/github-actions.md): Compiling a kernel is CPU-intensive and testing it requires an accelerator (such as a GPU), two things that GitHub's standard runners do not provide cheaply.

## kernel-builder CLI

- [CLI reference for kernel-builder](https://huggingface.co/docs/kernels/main/builder-cli.md): This document contains the help content for the `kernel-builder` command-line program.
- [Install agent skills](https://huggingface.co/docs/kernels/main/cli-skills.md): Use `kernel-builder skills add` to install the skills for AI coding assistants like Claude, Codex, and OpenCode.

## Advanced practices

- [Ship Triton autotune configurations](https://huggingface.co/docs/kernels/main/builder/triton-autotune.md): Triton kernels typically have parameters, such as tile sizes, number of warps and number of pipeline stages, whose optimal values depend on the GPU and the problem shape.

## Kernel specifications

- [Kernel requirements](https://huggingface.co/docs/kernels/main/kernel-requirements.md): Kernels on the Hub must fulfill the requirements outlined on this page.
- [Build variants](https://huggingface.co/docs/kernels/main/builder/build-variants.md): A kernel can be compliant for a specific compute framework (e.g. CUDA) or architecture (e.g. x86_64).

## Concepts & design

- [Why Nix?](https://huggingface.co/docs/kernels/main/builder/why-nix.md): The Kernel Builder project uses Nix to build custom kernels designed specifically for PyTorch.
- [Architecture overview](https://huggingface.co/docs/kernels/main/builder/design-overview.md): The Kernel Builder is a Nix flake that combines two components:
- [Nix builder design](https://huggingface.co/docs/kernels/main/builder/design-nix-builder.md): kernel-builder uses a Nix-based builder that orchestrates the build.

## Resources

- [Talks](https://huggingface.co/docs/kernels/main/talks.md): This page lists talks on the Kernels project, delivered at different events:
- [Blog posts](https://huggingface.co/docs/kernels/main/blog.md): This page lists blog posts on the Kernels project.

### Kernels
https://huggingface.co/docs/kernels/main/index.md
