<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 推理端点

Inference Endpoints 提供了一个安全的生产解决方案，可以在 Hugging Face 管理的专用自动扩展基础设施上轻松部署任何 `transformers`、`sentence-transformers` 和 `diffusers` 模型。推理端点是根据 [Hub](https://huggingface.co/models) 的模型构建的。
在本指南中，我们将学习如何使用 `huggingface_hub` 以编程方式管理推理端点。有关推理端点产品本身的更多信息，请查看其[official documentation](https://huggingface.co/docs/inference-endpoints/index)。

本指南假设 `huggingface_hub` 已正确安装并且您的计算机已登录。如果情况尚未如此，请查看 [Quick Start guide](https://huggingface.co/docs/huggingface_hub/quick-start#quickstart)。支持推理端点 API 的最低版本是`v0.19.0`。> [!提示]
> **新功能：** 现在可以通过简单的 API 调用从 [HF model catalog](https://endpoints.huggingface.co/catalog) 部署推理端点。该目录是精心策划的模型列表，可以使用优化设置进行部署。您无需配置任何东西，所有繁重的工作都由我们承担！所有型号和设置均保证经过测试，以提供最佳的成本/性能平衡。  [create_inference_endpoint_from_catalog()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint_from_catalog) 的工作方式与 [create_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint) 相同，需要传递的参数少得多。您可以使用 [list_inference_catalog()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_inference_catalog) 以编程方式检索目录。
>
> 请注意，这仍然是一个实验性功能。如果您使用它，请告诉我们您的想法！

每个目录模型都通过*配方*进行部署：经过测试的硬件和引擎组合。 [list_inference_catalog()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_inference_catalog) 返回模型及其配方，并采用服务器端过滤器（`accelerator`、`engine`、`license`、`task`、`search`、`limit`）：

```py
>>> from huggingface_hub import list_inference_catalog
>>> catalog = list_inference_catalog(task="text-generation", accelerator="neuron")
>>> catalog[0]
InferenceCatalogModel(repo_id='meta-llama/Llama-3.1-8B-Instruct', name='Llama-3.1-8B-Instruct', ...)
>>> catalog[0].recipes
[InferenceCatalogRecipe(id='sizzling-biryani-g4xsi1ac', accelerator='gpu', engine='vllm', gguf_file=None, revision=None),
 InferenceCatalogRecipe(id='artisanal-quinoa-yz9ynamx', accelerator='neuron', engine='vllmNeuron', gguf_file=None, revision=None)]
```

将 `repo_id` 传递到 [create_inference_endpoint_from_catalog()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint_from_catalog) 来部署模型的默认配方，可以选择使用 `accelerator`（`"cpu"`、`"gpu"` 或 `"neuron"`）和 `gguf_file` 缩小范围，或者传递 `recipe_id` 来部署精确的配方：

```py
>>> from huggingface_hub import create_inference_endpoint_from_catalog
>>> endpoint = create_inference_endpoint_from_catalog(repo_id="openai/gpt-oss-120b")
>>> endpoint = create_inference_endpoint_from_catalog(recipe_id="artisanal-quinoa-yz9ynamx")
```

## 查找要部署的硬件[create_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint) 接受的`accelerator`、`instance_type` 和`instance_size` 值相互依赖。使用 [list_inference_endpoints_hardware()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_inference_endpoints_hardware) 列出有效的组合，以及它们在每个区域的可用性 (`regions`)、每小时的价格以及命名空间的加速器配额：

```py
>>> from huggingface_hub import list_inference_endpoints_hardware

>>> for hw in list_inference_endpoints_hardware():
...     if hw.accelerator == "gpu" and hw.regions.get("eu") == "available":
...         print(hw.instance_type, hw.instance_size, hw.price_per_hour)
nvidia-l4 x1 0.8
nvidia-l4 x4 3.8
...
```

配额是按命名空间计算的，因此请传递您将部署到的`namespace`（默认为您自己的帐户）：

```py
>>> list_inference_endpoints_hardware(namespace="my-org")
```

或者通过 CLI：

```bash
hf endpoints hardware --accelerator gpu --region eu
```

## 创建推理端点

第一步是使用 [create_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint) 创建推理端点：

```py
>>> from huggingface_hub import create_inference_endpoint

>>> endpoint = create_inference_endpoint(
...     "my-endpoint-name",
...     repository="gpt2",
...     framework="pytorch",
...     task="text-generation",
...     accelerator="cpu",
...     instance_type="intel-icl",
...     instance_size="x2",
...     region="eu",
...     type="authenticated",
... )
```

或者通过 CLI：

```bash
hf endpoints deploy my-endpoint-name --repo gpt2 --framework pytorch --accelerator cpu --instance-type intel-icl --instance-size x2 --region eu --task text-generation

# Deploy from the catalog with a single command
hf endpoints catalog deploy --repo openai/gpt-oss-120b

# Deploy from the catalog with a specific accelerator
hf endpoints catalog deploy --repo openai/gpt-oss-120b --accelerator gpu

# Deploy an exact catalog recipe, as listed by 'hf endpoints catalog ls'
hf endpoints catalog deploy --recipe artisanal-quinoa-yz9ynamx
```

在此示例中，我们创建了一个名为 `"my-endpoint-name"` 的 `authenticated` 推理端点，为 `text-generation` 提供 [gpt2](https://huggingface.co/gpt2) 服务。 `authenticated` 推理端点意味着需要您的令牌才能访问 API。我们还需要提供运行的硬件：加速器、实例类型和大小（请参阅[Find hardware to deploy on](#find-hardware-to-deploy-on)）。该平台会在设置的`region`（`"us"`或`"eu"`）内或其他任何地方选择提供该服务的云提供商和云区域。通过云区域（例如 `vendor="aws", region="us-east-1"`）传递`vendor`，而不是将端点固定在那里；这已被弃用，仅支持`region`。或者，为了方便起见，您可以使用 [Web interface](https://ui.endpoints.huggingface.co) 手动创建推理端点。有关高级设置及其使用的详细信息，请参阅此[guide](https://huggingface.co/docs/inference-endpoints/guides/advanced)。[create_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_inference_endpoint)返回的值是一个[InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint)对象：

```py
>>> endpoint
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='pending', url=None)
```

或者通过 CLI：

```bash
hf endpoints describe my-endpoint-name
```

它是一个保存有关端点信息的数据类。您可以访问重要属性，例如`name`，`repository`，`status`，`task`，`created_at`，`updated_at`等。如果需要，您还可以使用`endpoint.raw`访问服务器的原始响应。

创建推理端点后，您可以在 [personal dashboard](https://ui.endpoints.huggingface.co/) 上找到它。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/huggingface_hub/inference_endpoints_created.png)

#### 使用自定义图像

默认情况下，推理端点是根据 Hugging Face 提供的 Docker 映像构建的。但是，可以使用 `custom_image` 参数指定任何 docker 镜像。一个常见的用例是使用 [text-generation-inference](https://github.com/huggingface/text-generation-inference) 框架运行法学硕士。这可以这样做：

```python
# Start an Inference Endpoint running Zephyr-7b-beta on TGI
>>> from huggingface_hub import create_inference_endpoint
>>> endpoint = create_inference_endpoint(
...     "aws-zephyr-7b-beta-0486",
...     repository="HuggingFaceH4/zephyr-7b-beta",
...     framework="pytorch",
...     task="text-generation",
...     accelerator="gpu",
...     type="authenticated",
...     instance_size="x1",
...     instance_type="nvidia-a10g",
...     custom_image={
...         "healthRoute": "/health",
...         "env": {
...             "MAX_BATCH_PREFILL_TOKENS": "2048",
...             "MAX_INPUT_LENGTH": "1024",
...             "MAX_TOTAL_TOKENS": "1512",
...             "MODEL_ID": "/repository"
...         },
...         "url": "ghcr.io/huggingface/text-generation-inference:1.1.0",
...     },
... )
```

作为 `custom_image` 传递的值是一个字典，其中包含 docker 容器的 url 和运行它的配置。有关它的更多详细信息，请查看[Swagger documentation](https://api.endpoints.huggingface.cloud/#/v2%3A%3Aendpoint/create_endpoint)。

对于托管在私有容器注册表中的映像，请传递 `container_registry_username`，并在注册表需要时传递 `container_registry_password`。仅普通自定义容器支持凭据：

```python
>>> endpoint = create_inference_endpoint(
...     # Other endpoint and hardware arguments omitted for brevity.
...     custom_image={"url": "private.registry.example/my-image:latest", "port": 8080},
...     container_registry_username="user",
...     container_registry_password="password",
... )
```

等效的 CLI 选项是 `--container-registry-username` 和 `--container-registry-password`：

```bash
hf endpoints deploy my-endpoint ... --custom-image private.registry.example/my-image:latest \
  --container-registry-username user --container-registry-password password
````custom_image` 还接受 API 支持的特定于引擎的容器类型，方法是使用引擎名称键入字典（`vLLM`、`vLLMNeuron`、`sGLang`、`tgi`、`tgiNeuron`、`tei`、`llamacpp`、 `hfServe`，...）而不是让它保持平坦。每个引擎都采用常用的容器字段（`url`、`port`、`healthRoute`）以及自己的调整选项。任何没有顶级 `url` 的字典都会原封不动地转发到 API，因此添加到 API 的引擎稍后可以工作而无需升级 `huggingface_hub`：

```python
# Start an Inference Endpoint running the vLLM engine image
>>> endpoint = create_inference_endpoint(
...     "llama-3-1-8b-instruct-vllm",
...     repository="meta-llama/Llama-3.1-8B-Instruct",
...     framework="pytorch",
...     task="text-generation",
...     accelerator="gpu",
...     instance_size="x1",
...     instance_type="nvidia-l4",
...     custom_image={
...         "vLLM": {
...             "url": "vllm/vllm-openai:v0.23.0",
...             "healthRoute": "/health",
...             "port": 8000,
...             "tensorParallelSize": 1,
...         }
...     },
... )
```

如果没有引擎密钥，相同的字典将作为普通的自定义容器发送，因此特定于引擎的选项（此处为`tensorParallelSize`）将被删除。

对于需要自定义入口点或运行时标志的容器，请传递 `container_command` 和/或 `container_args` （每个都是令牌列表）。它们映射到 API 负载中的 `model.command` 和 `model.args`。它们不依赖于自定义镜像：托管引擎镜像（例如 vLLM、SGLang）也通过 `container_args` 接受引擎标志。可以通过 CLI 通过 `hf endpoints deploy ... --container-command "..." --container-args "..."` 获得相同的内容。

#### 多加速器实例上的并行性vLLM 和 SGLang 默认使用一个加速器，而端点分配到其实例的每个加速器，因此
未设置并行性会将模型加载到一个模型上并闲置其余模型，同时仍然报告健康状况，因此您需要付费
对于所有这些并获得其中一个的吞吐量。这就是 API 现在拒绝此类部署的原因。 （TGI 得出其
设置 `tensorParallelSize` 以在整个实例中对一个模型副本进行分片
加速器，或
`dataParallelSize`（仅限 vLLM）每个加速器运行一份副本：

```py
>>> endpoint = create_inference_endpoint(
...     "gpt-oss-120b-vllm",
...     repository="openai/gpt-oss-120b",
...     framework="custom",
...     accelerator="gpu",
...     instance_size="x8",
...     instance_type="nvidia-h200",
...     custom_image={"vLLM": {"url": "vllm/vllm-openai:v0.23.0", "tensorParallelSize": 8}},
... )
```

从 CLI 中，`--engine` 选择托管引擎映像，并将两个标志写入其配置中：

```bash
hf endpoints deploy gpt-oss-120b-vllm --repo openai/gpt-oss-120b --framework custom \
  --accelerator gpu --instance-size x8 --instance-type nvidia-h200 \
  --engine vllm --custom-image vllm/vllm-openai:v0.23.0 --tensor-parallel-size 8
```

要重新调整已部署的端点，请将 `tensor_parallel_size` 单独传递给 [update()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.update) 或
`hf endpoints update`。 `model.image`是整体发送的，需要`url`，所以获取的是端点当前的图像
并就地更新：

```py
>>> endpoint.update(tensor_parallel_size=4)
```

`container_args` (`--tp 8`) 不等效：它作为命令行标志到达引擎，而不是 `model.image`
配置 API 根据实例的加速器计数进行验证。将其用于没有图像字段的引擎标志，以及
普通的自定义容器，没有并行字段。

### 获取或列出现有的推理端点在某些情况下，您可能需要管理之前创建的推理端点。如果您知道名称，则可以使用 [get_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.get_inference_endpoint) 获取它，它返回一个 [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint) 对象。或者，您可以使用 [list_inference_endpoints()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_inference_endpoints) 检索所有推理端点的列表。两种方法都接受可选的 `namespace` 参数。您可以将 `namespace` 设置为您所属的任何组织。否则，它默认为您的用户名。

```py
>>> from huggingface_hub import get_inference_endpoint, list_inference_endpoints

# Get one
>>> get_inference_endpoint("my-endpoint-name")
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='pending', url=None)

# List all endpoints from an organization
>>> list_inference_endpoints(namespace="huggingface")
[InferenceEndpoint(name='aws-starchat-beta', namespace='huggingface', repository='HuggingFaceH4/starchat-beta', status='paused', url=None), ...]

# List all endpoints from all organizations the user belongs to
>>> list_inference_endpoints(namespace="*")
[InferenceEndpoint(name='aws-starchat-beta', namespace='huggingface', repository='HuggingFaceH4/starchat-beta', status='paused', url=None), ...]
```

或者通过 CLI： 

```bash
hf endpoints describe my-endpoint-name
hf endpoints ls --namespace huggingface
hf endpoints ls --namespace '*'
```

## 检查部署状态

在本指南的其余部分中，我们假设有一个名为 `endpoint` 的 [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint) 对象。您可能已经注意到端点具有类型为 [InferenceEndpointStatus](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpointStatus) 的 `status` 属性。当推理端点部署并可访问时，状态应为 `"running"` 并设置 `url` 属性：

```py
>>> endpoint
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='running', url='https://jpj7k2q4j805b727.endpoints.huggingface.cloud')
```

在达到 `"running"` 状态之前，推理端点通常会经历 `"initializing"` 或 `"pending"` 阶段。您可以通过运行[fetch()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.fetch)来获取端点的新状态。与 [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint) 中向服务器发出请求的所有其他方法一样，`endpoint` 的内部属性也发生了变化：

```py
>>> endpoint.fetch()
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='pending', url=None)
```

或者通过 CLI：

```bash
hf endpoints describe my-endpoint-name
```您可以直接调用[wait()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.wait)，而不是在等待运行时获取推理端点状态。该助手将 `timeout` 和 `fetch_every` 参数（以秒为单位）作为输入，并将阻塞线程，直到部署推理端点。默认值分别为`None`（无超时）和`5`秒。

```py
# Pending endpoint
>>> endpoint
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='pending', url=None)

# Wait 10s => raises a InferenceEndpointTimeoutError
>>> endpoint.wait(timeout=10)
    raise InferenceEndpointTimeoutError("Timeout while waiting for Inference Endpoint to be deployed.")
huggingface_hub._inference_endpoints.InferenceEndpointTimeoutError: Timeout while waiting for Inference Endpoint to be deployed.

# Wait more
>>> endpoint.wait()
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='running', url='https://jpj7k2q4j805b727.endpoints.huggingface.cloud')
```

如果设置了 `timeout` 并且推理端点加载时间过长，则会引发 `InferenceEndpointTimeoutError` 超时错误。

## 运行推理

一旦您的推理端点启动并运行，您终于可以在其上运行推理了！

[InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint) 有两个属性 `client` 和 `async_client` 分别返回一个 [InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient) 和一个 [AsyncInferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.AsyncInferenceClient) 对象。

```py
# Run text_generation task:
>>> endpoint.client.text_generation("I am")
' not a fan of the idea of a "big-budget" movie. I think it\'s a'

# Or in an asyncio context:
>>> await endpoint.async_client.text_generation("I am")
```

如果推理端点未运行，则会引发 [InferenceEndpointError](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpointError) 异常：

```py
>>> endpoint.client
huggingface_hub._inference_endpoints.InferenceEndpointError: Cannot create a client for this Inference Endpoint as it is not yet deployed. Please wait for the Inference Endpoint to be deployed using `endpoint.wait()` and try again.
```

有关如何使用[InferenceClient](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_client#huggingface_hub.InferenceClient)的更多详细信息，请查看[Inference guide](../guides/inference)。

## 管理生命周期

现在我们已经了解了如何创建推理端点并在其上运行推理，接下来让我们看看如何管理其生命周期。> [!提示]
> 在本节中，我们将看到 [pause()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.pause)、[resume()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.resume)、[scale_to_zero()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.scale_to_zero)、[update()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.update) 和 [delete()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.delete) 等方法。为了方便起见，所有这些方法都是添加到 [InferenceEndpoint](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint) 的别名。如果您愿意，还可以使用`HfApi`中定义的通用方法：[pause_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.pause_inference_endpoint)、[resume_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.resume_inference_endpoint)、[scale_to_zero_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.scale_to_zero_inference_endpoint)、[update_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_inference_endpoint)和[delete_inference_endpoint()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_inference_endpoint)。

### 暂停或缩放至零

为了在推理端点未使用时降低成本，您可以选择使用 [pause()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.pause) 暂停它，或使用 [scale_to_zero()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.scale_to_zero) 将其缩放为零。

> [!提示]
> *暂停*或*缩放至零*的推理端点不会产生任何费用。这两者之间的区别在于，“暂停”端点需要使用[resume()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.resume)显式“恢复”。相反，如果对其进行推理调用，“缩放至零”端点将自动启动，并具有额外的冷启动延迟。推理端点还可以配置为在闲置一段时间后自动缩放为零。

```py
# Pause and resume endpoint
>>> endpoint.pause()
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='paused', url=None)
>>> endpoint.resume()
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='pending', url=None)
>>> endpoint.wait().client.text_generation(...)
...

# Scale to zero
>>> endpoint.scale_to_zero()
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2', status='scaledToZero', url='https://jpj7k2q4j805b727.endpoints.huggingface.cloud')
# Endpoint is not 'running' but still has a URL and will restart on first call.
```

或者通过 CLI：

```bash
hf endpoints pause my-endpoint-name
hf endpoints resume my-endpoint-name
hf endpoints scale-to-zero my-endpoint-name
```

### 更新型号或硬件要求

在某些情况下，您可能还想更新推理端点而不创建新的推理端点。您可以更新托管模型或运行模型的硬件要求。您可以使用 [update()](/docs/huggingface_hub/v2.6.0/en/package_reference/inference_endpoints#huggingface_hub.InferenceEndpoint.update) 来做到这一点：

```py
# Change target model
>>> endpoint.update(repository="gpt2-large")
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2-large', status='pending', url=None)

# Update number of replicas
>>> endpoint.update(min_replica=2, max_replica=6)
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2-large', status='pending', url=None)

# Update to larger instance
>>> endpoint.update(accelerator="cpu", instance_size="x4", instance_type="intel-icl")
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2-large', status='pending', url=None)

# Move to another region
>>> endpoint.update(region="us")
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2-large', status='pending', url=None)

# Update the container arguments, e.g. engine flags on an endpoint running vLLM or SGLang.
# Replaces the current value, it is not appended.
>>> endpoint.update(container_args=["--enable-auto-tool-choice", "--tool-call-parser", "lfm2"])
InferenceEndpoint(name='my-endpoint-name', namespace='Wauplin', repository='gpt2-large', status='pending', url=None)
```或者通过 CLI：

```bash
hf endpoints update my-endpoint-name --repo gpt2-large
hf endpoints update my-endpoint-name --min-replica 2 --max-replica 6
hf endpoints update my-endpoint-name --accelerator cpu --instance-size x4 --instance-type intel-icl
hf endpoints update my-endpoint-name --region us
hf endpoints update my-endpoint-name --container-args "--enable-auto-tool-choice --tool-call-parser lfm2"
# Merged into the image currently configured on the endpoint.
hf endpoints update my-endpoint-name --tensor-parallel-size 8
# Or replace the image entirely, in which case pass back the settings you want to keep.
hf endpoints update my-endpoint-name --engine vllm --custom-image vllm/vllm-openai:v0.23.0 --port 8000
```

### 删除端点

最后，如果您不再使用推理端点，您可以简单地调用`~InferenceEndpoint.delete()`。

> [!警告]
> 这是不可恢复的操作，将完全删除端点，包括其配置、日志和使用指标。您无法恢复已删除的推理端点。

## 一个端到端的例子

推理端点的一个典型用例是一次处理一批作业以限制基础设施成本。您可以使用我们在本指南中看到的内容自动执行此过程：

```py
>>> import asyncio
>>> from huggingface_hub import create_inference_endpoint

# Start endpoint + wait until initialized
>>> endpoint = create_inference_endpoint(name="batch-endpoint",...).wait()

# Run inference
>>> client = endpoint.client
>>> results = [client.text_generation(...) for job in jobs]

# Or with asyncio
>>> async_client = endpoint.async_client
>>> results = await asyncio.gather(*[async_client.text_generation(...) for job in jobs])

# Pause endpoint
>>> endpoint.pause()
```

或者，如果您的推理端点已存在并且已暂停：

```py
>>> import asyncio
>>> from huggingface_hub import get_inference_endpoint

# Get endpoint + wait until initialized
>>> endpoint = get_inference_endpoint("batch-endpoint").resume().wait()

# Run inference
>>> async_client = endpoint.async_client
>>> results = await asyncio.gather(*[async_client.text_generation(...) for job in jobs])

# Pause endpoint
>>> endpoint.pause()
```

### 工作
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/jobs.md

# 运行和管理作业

Hugging Face Hub 通过 Jobs 为人工智能和数据工作流程提供计算。

**有关工作和定价的总体概述，请参阅 [Hub Jobs documentation](https://huggingface.co/docs/hub/jobs)。**

作业在 Hugging Face 基础设施上运行，并使用要运行的命令（例如 python 命令）、来自 Hugging Face Spaces 或 Docker Hub 的 Docker 映像以及硬件风格（CPU、GPU、TPU）进行定义。本指南将向您展示如何与 Hub 上的作业进行交互，特别是：- 运行作业。
- 检查工作状态。
- 选择硬件。
- 配置环境变量和秘密。
- 运行 UV 脚本。

如果您想在 Hub 上运行和管理作业，您的机器必须登录。如果您没有登录，请参阅
[this section](../quick-start#authentication)。在本指南的其余部分中，我们将假设您的计算机已登录。

> [!提示]
> **拥抱脸部工作**可供任何具有积极[credit balance](https://huggingface.co/settings/billing)的用户或组织使用。详情请参阅[Jobs pricing and billing](https://huggingface.co/docs/hub/jobs-pricing)。

## 作业命令行界面

使用 [⟦T172⟧ CLI](./cli#hf-jobs) 从命令行运行作业，并传递 `--flavor` 指定您的硬件。

`hf jobs run` 使用 Docker 映像和命令以及熟悉的类似 Docker 的界面来运行作业。想想`docker run`，但对于在任何硬件上运行代码：

```bash
>>> hf jobs run --name hello-world python:3.12 python -c "print('Hello world')"
>>> hf jobs run --name gpu-check --flavor a10g-small pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel python -c "import torch; print(torch.cuda.get_device_name())"
```

使用`hf jobs uv run`运行本地或远程UV脚本：

```bash
>>> hf jobs uv run --name my-script my_script.py
>>> hf jobs uv run --name sft-training --flavor a10g-small "https://raw.githubusercontent.com/huggingface/trl/main/trl/scripts/sft.py"
```

UV 脚本是 Python 脚本，使用 [UV documentation](https://docs.astral.sh/uv/guides/scripts/) 中定义的特殊注释语法将其依赖项直接包含在文件中。

现在本指南的其余部分将向您展示 python API。
如果您想查看所有可用的 `hf jobs` 命令和选项，请查看 [guide on the ⟦T178⟧ command line interface](./cli#hf-jobs)。> [!提示]
> 需要一台“交互式”机器，而不是一劳永逸的工作——例如运行人工智能生成的代码，通过命令执行和文件传输？查看基于 Jobs 构建的 [Sandboxes](./sandbox)。

## 运行作业

在 Hugging Face 基础设施（包括 GPU 和 TPU）上运行使用命令和 Docker 映像定义的计算作业。

您只能管理您拥有的作业（在您的用户名命名空间下）或来自您具有写入权限的组织的作业。
此功能是按使用量付费的：您只需为使用的秒数付费。

[run_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_job) 允许您在 Hugging Face 的基础设施上运行任何命令：

```python
# Directly run Python code
>>> from huggingface_hub import run_job
>>> run_job(
...     image="python:3.12",
...     command=["python", "-c", "print('Hello from the cloud!')"],
... )

# Use GPUs without any setup
>>> run_job(
...     image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
...     command=["python", "-c", "import torch; print(torch.cuda.get_device_name())"],
...     flavor="a10g-small",
... )

# Run in an organization account
>>> run_job(
...     image="python:3.12",
...     command=["python", "-c", "print('Running in an org account')"],
...     namespace="my-org-name",
... )

# Run from Hugging Face Spaces
>>> run_job(
...     image="hf.co/spaces/lhoestq/duckdb",
...     command=["duckdb", "-c", "select 'hello world'"],
... )

# Run a Python script with `uv` (experimental)
>>> from huggingface_hub import run_uv_job
>>> run_uv_job("my_script.py")
```

> [!警告]
> **重要**：作业有默认超时（30 分钟），之后它们将自动停止。对于模型训练等长时间运行的任务，请确保使用 `timeout` 参数设置自定义超时。详情请参阅[Configure Job Timeout](#configure-job-timeout)。

[run_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_job) 返回[JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)，其中包含 Hugging Face 上作业的 URL，您可以在其中查看作业状态和日志。
保存[JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)的作业ID以管理作业：

```python
>>> from huggingface_hub import run_job
>>> job = run_job(
...     image="python:3.12",
...     command=["python", "-c", "print('Hello from the cloud!')"]
... )
>>> job.url
https://huggingface.co/jobs/lhoestq/687f911eaea852de79c4a50a
>>> job.id
687f911eaea852de79c4a50a
```

作业在后台运行。下一节将引导您通过 [inspect_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.inspect_job) 了解作业状态，通过 [fetch_job_logs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.fetch_job_logs) 查看日志，并通过 [fetch_job_metrics()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.fetch_job_metrics) 监控资源使用情况。

## 重试并重新运行作业使用 `attempts` 重试失败的作业。该数字包括初始尝试，因此 `attempts=3` 最多允许重试两次。它还适用于 `run_uv_job`、`create_scheduled_job` 和 `create_scheduled_uv_job`。

```python
>>> from huggingface_hub import rerun_job, run_job
>>> job = run_job(image="python:3.12", command=["python", "train.py"], attempts=3)
>>> job.retry
2

# Start a new Job with the same spec, including its retry setting
>>> new_job = rerun_job(job_id=job.id)
```

`rerun_job` 使用新 ID 启动单独的作业。它适用于已完成或失败的作业，并重用保存的规范，包括机密和硬件设置。您还可以运行`hf jobs rerun <job_id>`。

## 检查作业状态

```python
# List your jobs (results are paginated and returned as an iterator)
>>> from huggingface_hub import list_jobs
>>> jobs = list_jobs()
>>> next(iter(jobs))
JobInfo(id='687f911eaea852de79c4a50a', created_at=datetime.datetime(2025, 7, 22, 13, 24, 46, 909000, tzinfo=datetime.timezone.utc), docker_image='python:3.12', space_id=None, command=['python', '-c', "print('Hello from the cloud!')"], arguments=[], environment={}, secrets={}, flavor='cpu-basic', status=JobStatus(stage='COMPLETED', message=None), owner=JobOwner(id='5e9ecfc04957053f60648a3e', name='lhoestq'), endpoint='https://huggingface.co', url='https://huggingface.co/jobs/lhoestq/687f911eaea852de79c4a50a')

# Materialize the iterator into a list
>>> all_jobs = [job for job in list_jobs()]

# List your running jobs
>>> running_jobs = list_jobs(status="RUNNING")

# Filter by one or more statuses and/or labels
>>> list_jobs(status=["RUNNING", "SCHEDULING"], labels={"env": "prod"})

# Inspect the status of a job
>>> from huggingface_hub import inspect_job
>>> inspect_job(job_id=job_id)
JobInfo(id='687f911eaea852de79c4a50a', created_at=datetime.datetime(2025, 7, 22, 13, 24, 46, 909000, tzinfo=datetime.timezone.utc), docker_image='python:3.12', space_id=None, command=['python', '-c', "print('Hello from the cloud!')"], arguments=[], environment={}, secrets={}, flavor='cpu-basic', status=JobStatus(stage='COMPLETED', message=None), owner=JobOwner(id='5e9ecfc04957053f60648a3e', name='lhoestq'), endpoint='https://huggingface.co', url='https://huggingface.co/jobs/lhoestq/687f911eaea852de79c4a50a')

# View logs from a job
>>> from huggingface_hub import fetch_job_logs
>>> for log in fetch_job_logs(job_id=job_id):
...     print(log)
Hello from the cloud!

# View resources usage metrics from a job
>>> from huggingface_hub import fetch_job_metrics
>>> for metrics in fetch_job_metrics(job_id=job_id):
...     print(metrics)
{
    "cpu_usage_pct": 0,
    "cpu_millicores": 2000,
    "memory_used_bytes": 929792,
    "memory_total_bytes": 17179869184,
    "rx_bps": 0,
    "tx_bps": 0,
    "gpus": {},
    "replica": "4dzsh"
}

# Cancel a job
>>> from huggingface_hub import cancel_job
>>> cancel_job(job_id=job_id)
```

## 等待作业完成

使用 [wait_for_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.wait_for_job) 进行阻塞，直到作业到达最终阶段（`COMPLETED`、`CANCELED`、`ERROR` 或 `DELETED`）。最终的[JobInfo](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.JobInfo)总是返回——失败的作业不会引发异常——所以检查`job.status.stage`以对结果采取行动。传递作业 ID 列表以立即等待整批作业。

```python
>>> from huggingface_hub import run_job, wait_for_job
>>> job = run_job(image="python:3.12", command=["python", "-c", "print('hello')"])
>>> wait_for_job(job_id=job.id).status.stage
'COMPLETED'

# Run multiple jobs in parallel and wait for all of them to finish
>>> jobs = [run_job(image=image, command=command) for command in commands]
>>> finished_jobs = wait_for_job(job_id=[job.id for job in jobs], timeout=3600)
```

CLI 中的 `hf jobs wait` 也提供了相同的功能，仅当所有作业均成功完成时，它才会以代码 0 退出 — 方便在 shell 脚本或 CI 中链接命令：

```bash
# Chain on success
hf jobs wait <job_id> && hf jobs run --detach python:3.12 python eval.py

# Wait for all currently running jobs
hf jobs ls -q | xargs hf jobs wait
```

请注意，如果作业失败，非分离的 `hf jobs run` （或 `hf jobs uv run`）也会以非零代码退出，因此 `hf jobs run ... && next-step` 可以正确链接，无需显式等待。

## 选择硬件

在许多情况下，在 GPU 上运行作业很有用：- **模型训练**：在 GPU（T4、A10G、A100）上微调或训练模型，无需管理基础设施
- **合成数据生成**：在强大的硬件上使用法学硕士生成大规模数据集
- **数据处理**：使用高 CPU 配置处理海量数据集以实现并行工作负载
- **批量推理**：使用优化的 GPU 设置对数千个样本运行离线推理
- **实验和基准**：在一致的硬件上运行机器学习实验以获得可重现的结果
- **开发和调试**：无需本地 CUDA 设置即可测试 GPU 代码

使用 `flavor` 参数在 GPU 或 TPU 上运行作业。例如，要在 A10G GPU 上运行 PyTorch 作业：

```python
# Use an A10G GPU to check PyTorch CUDA
>>> from huggingface_hub import run_job
>>> run_job(
...     image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
...     command=["python", "-c", "import torch; print(f'This code ran with the following GPU: {torch.cuda.get_device_name()}')"],
...     flavor="a10g-small",
... )
```

运行此命令将显示以下输出！

```bash
This code ran with the following GPU: NVIDIA A10G
```

使用它来运行带有 UV 的微调脚本，例如 [trl/scripts/sft.py](https://github.com/huggingface/trl/blob/main/trl/scripts/sft.py)：

```python
>>> from huggingface_hub import run_uv_job
>>> run_uv_job(
...     "sft.py",
...     script_args=["--model_name_or_path", "Qwen/Qwen2-0.5B", ...],
...     dependencies=["trl"],
...     env={"HF_TOKEN": ...},
...     flavor="a10g-small",
... )
```

> [!提示]
> 有关在 Hugging Face 基础设施上使用 TRL 运行模型训练作业的综合指南，请查看 [TRL Jobs Training documentation](https://huggingface.co/docs/trl/main/en/jobs_training)。它涵盖了微调配方、硬件选择以及有效训练模型的最佳实践。

以下是运行作业的可用硬件的完整列表：|名称 |漂亮的名字|中央处理器|公羊|存储|加速器|成本/分钟 |成本/小时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `cpu-basic` | CPU基础| 2 个虚拟CPU | 16GB| 50GB| - | 0.0002 美元 | 0.01 美元 |
| `cpu-upgrade` | CPU升级| 8 个 vCPU | 32GB| 50GB| - | 0.0005 美元 | 0.03 美元 |
| `cpu-performance` | CPU性能| 32 个 vCPU | 256 GB | 256 GB 1024 GB | 1024 GB - | 0.0317 美元 | 1.90 美元 |
| `cpu-xl` |中央处理器XL | 16 个 vCPU | 124GB| 1000 GB | - | 0.0167 美元 | 1.00 美元 |
| `t4-small` | Nvidia T4 - 小| 4 个虚拟CPU | 15GB| 50GB| 1 个 T4 (16 GB) | 0.0067 美元 | 0.40 美元 |
| `t4-medium` | Nvidia T4 - 中 | 8 个 vCPU | 30GB| 100GB| 1 个 T4 (16 GB) | 0.0100 美元 | 0.60 美元 |
| `a10g-small` | Nvidia A10G - 小| 4 个虚拟CPU | 15GB| 110 GB | 110 GB 1 个 A10G (24 GB) | 0.0167 美元 | 1.00 美元 |
| `a10g-large` | Nvidia A10G - 大| 12 个 vCPU | 46GB| 200GB| 1 个 A10G (24 GB) | 0.0250 美元 | 1.50 美元 |
| `a10g-largex2` | 2x Nvidia A10G - 大 | 24 个 vCPU | 92GB| 1000 GB | 2 个 A10G (48 GB) | 0.0500 美元 | $3.00 |
| `a10g-largex4` | 4x Nvidia A10G - 大 | 48 个 vCPU | 184 GB | 184 GB 2000 GB | 4 个 A10G (96 GB) | 0.0833 美元 | 5.00 美元 |
| `a100-large` | Nvidia A100 - 大| 12 个 vCPU | 142 GB | 142 GB 1000 GB | 1 个 A100 (80 GB) | 0.0417 美元 | 2.50 美元 |
| `a100x4` | 4x Nvidia A100 | 48 个 vCPU | 568GB| 4000 GB | 4 个 A100 (320 GB) | 0.1667 美元 | 10.00 美元 || `a100x8` | 8x Nvidia A100 | 96 个 vCPU | 1136 GB | 1136 GB 8000 GB | 8 个 A100 (640 GB) | 0.3333 美元 | 20.00 美元 |
| `h200` |英伟达 H200 | 23 个 vCPU | 256 GB | 256 GB 3000 GB | 1 个 H200 (141 GB) | 0.0833 美元 | 5.00 美元 |
| `h200x2` |英伟达 H200 | 46 个 vCPU | 512GB| 6000 GB | 2 个 H200 (282 GB) | 0.1667 美元 | 10.00 美元 |
| `h200x4` |英伟达 H200 | 92 个 vCPU | 1024 GB | 1024 GB 12000 GB | 4 个 H200 (564 GB) | 0.3333 美元 | 20.00 美元 |
| `h200x8` |英伟达 H200 | 184 个 vCPU | 2048GB | 24000 GB | 8 个 H200 (1128 GB) | 0.6667 美元 | 40.00 美元 |
| `rtx-pro-6000` |英伟达 RTX PRO 6000 | 23 个 vCPU | 256 GB | 256 GB 475GB| 1 个 RTX PRO 6000 (96 GB) | 0.0458 美元 | 2.75 美元 |
| `rtx-pro-6000x2` |英伟达 RTX PRO 6000 | 46 个 vCPU | 512GB| 950GB| 2 个 RTX PRO 6000 (192 GB) | 0.0917 美元 | 5.50 美元 |
| `rtx-pro-6000x4` |英伟达 RTX PRO 6000 | 92 个 vCPU | 1024 GB | 1024 GB 1900GB| 4 个 RTX PRO 6000 (384 GB) | 0.1833 美元 | 11.00 美元 |
| `rtx-pro-6000x8` |英伟达 RTX PRO 6000 | 184 个 vCPU | 2048GB | 3800 GB | 3800 GB 8 个 RTX PRO 6000 (768 GB) | 0.3667 美元 | 22.00 美元 |
| `l4x1` | 1x Nvidia L4 | 8 个 vCPU | 30GB| 400GB| 1 个 L4 (24 GB) | 0.0133 美元 | 0.80 美元 |
| `l4x4` | 4x Nvidia L4 | 48 个 vCPU | 186 GB | 186 GB 3200 GB | 3200 GB 4 个 L4 (96 GB) | 0.0633 美元 | 3.80 美元 |
| `l40sx1` | 1x Nvidia L40S | 8 个 vCPU | 62GB| 380GB| 1 个 L40S (48 GB) | 0.0300 美元 | 1.80 美元 || `l40sx4` | 4x Nvidia L40S | 48 个 vCPU | 382GB| 3200 GB | 3200 GB 4 个 L40S (192 GB) | 0.1383 美元 | 8.30 美元 |
| `l40sx8` | 8x Nvidia L40S | 192 个 vCPU | 1534GB| 6500 GB | 6500 GB 8 个 L40S (384 GB) | $0.3917 | $0.3917 23.50 美元 |

您可以通过运行以下命令以编程方式获取此列表：

```bash
>>> hf jobs hardware
```

或者使用Python API：

```python
>>> from huggingface_hub import list_jobs_hardware
>>> list_jobs_hardware()
```

两者还报告每种风格的当前`availability`：`available`、`low`（作业可能会等待硬件更长时间）或`not_available`。

就是这样！您现在正在 Hugging Face 的基础设施上运行代码。

## 挂载卷

使用 [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume) 列表在作业磁盘上挂载卷。

您可以安装任何 Hugging Face 存储库（模型/数据集/空间）或[Storage Bucket](/docs/hub/storage-buckets)。例如：

* 挂载模型存储库：`Volume(type="model", source="openai/gpt-oss-120b", mount_path="/model")`
* 挂载数据集存储库：`Volume(type="dataset", source="HuggingFaceFW/fineweb", mount_path="/data")`
* 安装储物桶：`Volume(type="bucket", source="username/my-bucket", mount_path="/mnt")`

然后你可以使用挂载的卷作为本地目录：

```python
>>> from huggingface_hub import run_job, Volume
>>> job = run_job(
...     image="duckdb/duckdb",
...     command=["duckdb", "-c", "SELECT * FROM '/data/**/*.parquet' LIMIT 5"],
...     volumes=[Volume(type="dataset", source="HuggingFaceFW/fineweb", mount_path="/data")],
... )
```

例如，您还可以写入已安装的存储桶，以在训练模型时保存检查点：

```python
>>> from huggingface_hub import run_uv_job, Volume
>>> script = "my_sft.py"
>>> script_args = ["--output_dir", "/training-outputs/training-v3-final", ...]
>>> checkpoints_bucket = Volume(type="bucket", source="username/my-bucket", mount_path="/training-outputs")
>>> run_uv_job(script, script_args=script_args, volumes=[checkpoints_bucket])
```

默认情况下，挂载的存储桶具有读+写能力。
这对于存储桶特别有用，它为经常更改的数据提供快速、可变的存储——文件可以就地覆盖或删除。

使用`read_only=True`启用只读：`Volume(type="bucket", read_only=True, ...)`。

### 挂载本地数据要针对计算机上的数据运行作业，请使用 [sync_job_volume()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.sync_job_volume)：它将本地目录同步到您的 `jobs-artifacts` [Storage Bucket](https://huggingface.co/docs/hub/storage-buckets)（如果需要，会自动创建）并返回准备安装的 [Volume](/docs/huggingface_hub/v2.6.0/en/package_reference/jobs#huggingface_hub.Volume)：

```python
>>> from huggingface_hub import run_uv_job, sync_job_volume

# Upload ./training-data once...
>>> volume = sync_job_volume("./training-data", "/data")

# ...then run as many Jobs as you want against it
>>> run_uv_job("train.py", script_args=["--learning-rate", "0.01"], volumes=[volume])
>>> run_uv_job("train.py", script_args=["--learning-rate", "0.05"], volumes=[volume])
```

每个目录在存储桶中都有自己的稳定文件夹：在同一目录上重新运行[sync_job_volume()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.sync_job_volume)只会上传新的或修改的文件。默认情况下，该卷以只读方式安装。

要检索作业写入的文件，请安装一个读写卷（空的输出目录也可以）并在作业结束后将其同步回来：

```python
>>> from huggingface_hub import run_uv_job, sync_bucket, sync_job_volume

>>> outputs = sync_job_volume("./outputs", "/outputs", read_only=False)
>>> job = run_uv_job("process.py", volumes=[outputs])

# ...once the Job completes, pull back the data:
>>> sync_bucket(f"hf://buckets/{outputs.source}/{outputs.path}", "./outputs")
```

在 CLI 中，只需传递本地目录作为 `-v` 的源端：

```bash
>>> hf jobs uv run -v ./pdfs:/input -v ./md-out:/output:rw ocr.py
```

## 暴露作业端口

传递 `expose` 以使容器端口可通过作业代理访问。访问需要具有对作业命名空间的读取访问权限的 HF 令牌。使用 `expose_public` 来允许无需身份验证的访问：

```python
>>> from huggingface_hub import run_job, update_job_expose
>>> job = run_job(
...     image="python:3.12",
...     command=["python", "-m", "http.server", "8000"],
...     expose_public=[8000],
... )
>>> job.expose_public
[8000]

# Keep the port exposed, but require an HF token from now on
>>> job = update_job_expose(job_id=job.id, expose=[8000])

# Close all exposed ports
>>> job = update_job_expose(job_id=job.id)
```

`expose` 和 `expose_public` 可以组合。 `update_job_expose` 替换正在运行的作业上的完整端口配置，而无需重新启动它：不在两个列表中的端口都将被关闭。创建 UV 和计划作业时，这两个选项也可用。

## 通过 SSH 进入作业

将 `ssh=True` 传递给 [run_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_job)（或 [run_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_uv_job)）以使作业的容器可通过 SSH 访问。 SSH 端点在作业状态中可用：```python
>>> from huggingface_hub import run_job
>>> job = run_job(
...     image="python:3.12",
...     command=["sleep", "infinity"],
...     ssh=True,
... )
>>> job.status.ssh_url
'ssh://68498e23210b3a4f4e6e2a23@ssh.hf.jobs'
```

从终端连接`hf jobs ssh <job_id>`（或直接使用`ssh <job_id>@ssh.hf.jobs`）：

```bash
>>> hf jobs ssh 68498e23210b3a4f4e6e2a23
```

仅允许对作业命名空间具有写入权限的用户（作业创建者或所有者组织的成员），并通过在 https://huggingface.co/settings/keys 注册的 SSH 公钥进行身份验证。

## 网络组

将`network_group="<name>"`传递给[run_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_job)（或[run_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_uv_job)），让同一命名空间和资源组中的作业在每个端口上相互访问。在每个成员内部，`HF_NETWORK_GROUP_HOSTNAME` 解析为组中的每个作业，`${HF_NETWORK_GROUP_PREFIX}<alias>` 解析为使用 `network_aliases=[...]` 声明别名的成员：

```python
>>> from huggingface_hub import run_job
>>> server = run_job(
...     image="python:3.12",
...     command=["python", "-m", "http.server", "8000"],
...     network_group="train",
...     network_aliases=["master"],
... )
>>> client = run_job(
...     image="python:3.12",
...     command=["sh", "-c", 'curl --retry 10 --retry-connrefused "http://${HF_NETWORK_GROUP_PREFIX}master:8000/"'],
...     network_group="train",
... )
>>> server.network
JobNetwork(group='train', aliases=['master'])
```

成员在准备好之前就可以解析，因此请重试进行连接。组名称和别名由小写字母数字和短划线组成，最多 46 和 34 个字符。

## 配置作业超时

作业有一个默认超时（30 分钟），之后它们将自动停止。在运行模型训练等长时间运行的任务时，了解这一点很重要。

### 设置自定义超时

您可以在运行作业时使用 `timeout` 参数指定自定义超时值。可以通过两种方式指定超时：

1. **作为数字**（解释为秒）：
```python
>>> from huggingface_hub import run_job
>>> job = run_job(
...     image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
...     command=["python", "train_model.py"],
...     flavor="a10g-large",
...     timeout=7200,  # 2 hours in seconds
... )
```

2. **作为带有时间单位的字符串**：
```python
>>> # Using different time units
>>> job = run_job(
...     image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
...     command=["python", "train_model.py"],
...     flavor="a10g-large",
...     timeout="2h",  # 2 hours
... )

>>> # Other examples:
>>> # timeout="30m"    # 30 minutes
>>> # timeout="1.5h"   # 1.5 hours
>>> # timeout="1d"     # 1 day
>>> # timeout="3600s"  # 3600 seconds
```支持的时间单位：
- `s` - 秒
- `m` - 分钟  
- `h` - 小时
- `d` - 天

### 对 UV 作业使用超时

对于 UV 作业，您还可以指定超时：

```python
>>> from huggingface_hub import run_uv_job
>>> job = run_uv_job(
...     "training_script.py",
...     flavor="a10g-large",
...     timeout="90m",  # 90 minutes
... )
```

> [!警告]
> 如果您不指定超时，则默认超时将应用于您的作业。对于模型训练等可能需要数小时的长时间运行的任务，请确保设置适当的超时以避免作业意外终止。

### 监控作业持续时间

运行长时间任务时，最好的做法是：
- 估计您的工作的预期持续时间并设置带有一些缓冲区的超时
- 通过日志监控您的工作进度
- 检查作业状态以确保其未超时

```python
>>> from huggingface_hub import inspect_job, fetch_job_logs
>>> # Check job status
>>> job_info = inspect_job(job_id=job.id)
>>> if job_info.status.stage == "ERROR":
...     print(f"Job failed: {job_info.status.message}")
...     # Check logs for more details
...     for log in fetch_job_logs(job_id=job.id):
...         print(log)
```

有关超时参数的更多详细信息，请参阅[⟦T251⟧ API reference](https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.HfApi.run_job.timeout)。

### 如果硬件无法及时可用则失败

`timeout` 作业运行后开始计数。要限制作业等待硬件的时间，请设置`scheduling_timeout`（相同格式，5 秒到 1 天之间）。失败后仍在调度的作业而不是等待：

```python
>>> from huggingface_hub import run_job
>>> job = run_job(
...     image="python:3.12",
...     command=["python", "train.py"],
...     flavor="h200",
...     scheduling_timeout="30m",
... )
>>> job.scheduling_timeout
1800
```

它还适用于 `run_uv_job`、`create_scheduled_job` 和 `create_scheduled_uv_job`。

## 传递环境变量和 Secret

您可以使用 `env` 和 `secrets` 将环境变量传递给您的作业：

```python
# Pass environment variables
>>> from huggingface_hub import run_job
>>> run_job(
...     image="python:3.12",
...     command=["python", "-c", "import os; print(os.environ['FOO'], os.environ['BAR'])"],
...     env={"FOO": "foo", "BAR": "bar"},
... )
```

```python
# Pass secrets - they will be encrypted server side
>>> from huggingface_hub import run_job
>>> run_job(
...     image="python:3.12",
...     command=["python", "-c", "import os; print(os.environ['MY_SECRET'])"],
...     secrets={"MY_SECRET": "psswrd"},
... )
```### 内置环境变量

在作业容器内，以下环境变量自动可用：

|变量|描述 |
|----------|-------------|
| `HF_JOB_ID` |当前作业的唯一标识符。使用它以编程方式引用作业，例如以唯一名称将输出存储在数据集中。 |
| `HF_JOB_OWNER` |运行作业的用户或组织。 |
| `HF_JOB_FLAVOR` |工作的硬件风格（例如，`a10g-small`）。 |
| `HF_JOB_GPU_COUNT` |可用于该作业的 GPU 数量：CPU 和 Neuron 类型上的`0`。 |
| `HF_JOB_DISK_GB` |作业可用的磁盘空间，以 GB 为单位（例如，`110`）。当风味没有磁盘限制时取消设置。 |
| `HF_JOB_TIMEOUT` |作业的超时时间（以秒为单位），通过 `timeout` 设置（请参阅 [Configure Job Timeout](#configure-job-timeout)）。它适用于每次尝试（请参阅[Retry and rerun a Job](#retry-and-rerun-a-job)），并从尝试开始计数，包括镜像拉取和卷安装。仅供参考：更改变量不会更改超时。 |
| `HF_JOB_IMAGE` |提交的作业的 Docker 映像（例如，`python:3.12`）。仅为运行 Docker 映像的作业设置。 |
| `HF_JOB_SPACE_ID` |作业运行其映像的空间的 ID（例如，`username/my-space`）。仅适用于从空间 (`hf.co/spaces/...`) 启动的作业。 || `ACCELERATOR` |设备类型：`cpu` 适用于 CPU 风格，`gpu` 适用于 GPU 风格，`neuron` 适用于 Neuron 风格。 |
| `CPU_CORES` |作业可用的 CPU 核心数量（例如，`2`、`4`、`8`）。 |
| `MEMORY` |作业可用的内存量（例如，`16.0G`、`32.0G`）。 |

```python
# Access job environment information
>>> from huggingface_hub import run_job
>>> run_job(
...     image="python:3.12",
...     command=["python", "-c", """
... import os
... print(f"Job ID: {os.environ.get('HF_JOB_ID')}")
... print(f"Flavor: {os.environ.get('HF_JOB_FLAVOR')}")
... print(f"Accelerator: {os.environ.get('ACCELERATOR', 'none')}")
... print(f"CPU cores: {os.environ.get('CPU_CORES')}")
... print(f"Memory: {os.environ.get('MEMORY')}")
... """],
... )
```

当您需要为输出创建唯一标识符、根据可用硬件调整代码或记录资源信息时，这些变量非常有用。

## 标签

标签是将元数据附加到作业的键=值对：

使用 `name` 使职位更容易在 UI 中查找和识别。名称是可选的，并且不必是唯一的：

```python
>>> from huggingface_hub import run_job
>>> run_job(name="daily-report", image="python:3.12", command=["python", "report.py"])
```

在 CLI 中，创建作业时传递 `--name`，或通过 labels 命令命名现有作业：

```bash
>>> hf jobs run --name daily-report python:3.12 python report.py
>>> hf jobs labels <job_id> --name daily-report
```

`hf jobs ls` 显示`NAME` 列，并且可以按名称过滤（`--label name=NAME` 的快捷方式）：

```bash
>>> hf jobs ls -a --name daily-report
```

```python
# Pass extra metadata with Labels
>>> from huggingface_hub import run_job
>>> run_job(
...     image="python:3.12",
...     command=["python", "--version"],
...     labels={"my-label": "my-value", "foo": "bar"},
... )
```如果您不传递名称，则会从 Docker 映像或脚本自动派生一个名称，再加上一个简短的哈希值（例如 `python:3.12 foo --truc` → `python-3-12-1a2b3c4d`）。从 CLI 中，该哈希涵盖了命令*和*已解析的运行时设置（风格、超时、环境值等），因此相同的配置始终会生成相同的名称，并且更改设置（包括来自脚本的 `[tool.hf-jobs]` 标头的设置）会更改它。从 Python API 来看，哈希仅涵盖命令。

### 更新标签

使用 [update_job_labels()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_job_labels) 替换现有作业上的标签。这将替换所有现有的用户提供的标签：

```python
>>> from huggingface_hub import update_job_labels
>>> update_job_labels(job_id=job_id, labels={"env": "prod", "team": "ml"})
```

这也适用于 [update_scheduled_job_labels()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_scheduled_job_labels) 的预定作业：

```python
>>> from huggingface_hub import update_scheduled_job_labels
>>> update_scheduled_job_labels(scheduled_job_id=scheduled_job_id, labels={"env": "staging"})
```

从 CLI：

```bash
>>> hf jobs labels <job_id> --label env=prod --label team=ml
>>> hf jobs scheduled labels <scheduled_job_id> --label env=staging
```

要删除所有标签，请传递 `--clear`：

```bash
>>> hf jobs labels <job_id> --clear
```

## UV 脚本（实验）

> [!提示]
> 正在寻找即用型 UV 脚本？查看 Hugging Face Hub 上的 [uv-scripts organization](https://huggingface.co/uv-scripts)，它提供了 UV 脚本的社区集合，用于执行模型训练、合成数据生成、数据处理等任务。

在 HF 基础设施上运行 UV 脚本（具有内联依赖项的 Python 脚本）：

```python
# Run a local UV script (uploaded to your `jobs-artifacts` bucket)
>>> from huggingface_hub import run_uv_job
>>> run_uv_job("my_script.py")

# Run with GPU
>>> run_uv_job("ml_training.py", flavor="t4-small")

# Run with dependencies
>>> run_uv_job("inference.py", dependencies=["transformers", "torch"])

# Run a script directly from a URL
>>> run_uv_job("https://huggingface.co/datasets/username/scripts/resolve/main/example.py")

# Run a command
>>> run_uv_job("python", script_args=["-c", "import lighteval"], dependencies=["lighteval"])
```UV 脚本是 Python 脚本，使用特殊的注释语法将其依赖项直接包含在文件中。这使得它们非常适合不需要复杂项目设置的独立任务。在 [UV documentation](https://docs.astral.sh/uv/guides/scripts/) 中了解有关 UV 脚本的更多信息。

#### 使用脚本发送启动配置

仅在特定运行时正确运行的脚本可以在其 PEP 723 标头的可选 `[tool.hf-jobs]` 表中携带该运行时：

```python
# /// script
# requires-python = ">=3.11"
# dependencies = ["vllm", "datasets"]
#
# [tool.hf-jobs]
# image   = "vllm/vllm-openai:unlimited-ocr"
# flavor  = "l4x1"
# python  = "/usr/bin/python3"
# secrets = ["HF_TOKEN"]
# ///
```

然后，`hf jobs uv run ocr.py` 使用正确的图像、硬件和解释器启动，并且 `--flavor`、`-e`...仍然覆盖脚本声明的内容。有关键和合并规则的完整列表，请参阅[CLI guide](./cli#ship-the-launch-config-with-the-script)。

> [!警告]
> 该表仅由 `hf` CLI 读取：[run_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_uv_job) 和 [create_scheduled_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_scheduled_uv_job) 忽略它并准确使用给定的参数。换句话说，`run_uv_job("ocr.py")`和`hf jobs uv run ocr.py`**不**运行相同的作业——Python API需要显式传递`image=`、`flavor=`、...。

#### UV 脚本的 Docker 镜像

虽然 UV 脚本可以内联指定其依赖关系，但 ML 工作负载通常具有复杂的依赖关系。使用已安装这些库的预构建 Docker 映像可以显着加快作业启动速度并避免依赖性问题。默认情况下，当您运行 `hf jobs uv run` 时，将使用 `astral-sh/uv:python3.12-bookworm` 图像。该图像基于预装了 uv 的 Python 3.12 Bookworm 发行版。

您可以使用 `--image` 标志指定不同的图像：

```bash
hf jobs uv run \
 --flavor a10g-large \
 --image vllm/vllm-openai:latest \
...
```

上述命令将使用 `vllm/vllm-openai:latest` 图像运行。如果您使用 vLLM 进行合成数据生成，此方法可能会很有用。

> [!提示]
> 许多推理框架提供优化的 docker 镜像。随着 uv 在 Python 生态系统中越来越多地被采用，更多的这些也将预安装 uv，这意味着它们将在使用 hf jobs uv run 时工作。

### 预定的工作

安排和管理将在 HF 基础设施上运行的作业。

将 [create_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_scheduled_job) 或 [create_scheduled_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_scheduled_uv_job) 与时间表 `@annually`、`@yearly`、`@monthly`、`@weekly`、`@daily`、`@hourly` 或 CRON 时间表表达式（例如， `"0 9 * * 1"`每周一上午 9 点）：

```python
# Schedule a job that runs every hour
>>> from huggingface_hub import create_scheduled_job
>>> create_scheduled_job(
...     image="python:3.12",
...     command=["python",  "-c", "print('This runs every hour!')"],
...     schedule="@hourly"
... )

# Use the CRON syntax
>>> create_scheduled_job(
...     image="python:3.12",
...     command=["python",  "-c", "print('This runs every 5 minutes!')"],
...     schedule="*/5 * * * *"
... )

# Schedule with GPU
>>> create_scheduled_job(
...     image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel",
...     command=["python",  "-c", 'import torch; print(f"This code ran with the following GPU: {torch.cuda.get_device_name()}")'],
...     schedule="@hourly",
...     flavor="a10g-small",
... )

# Schedule a UV script
>>> from huggingface_hub import create_scheduled_uv_job
>>> create_scheduled_uv_job("my_script.py", schedule="@hourly")
```

使用与[run_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_job)和[run_uv_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.run_uv_job)相同的参数来传递环境变量、秘密、超时等。

使用 [list_scheduled_jobs()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.list_scheduled_jobs)、[inspect_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.inspect_scheduled_job)、[suspend_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.suspend_scheduled_job)、[resume_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.resume_scheduled_job)、[update_scheduled_job_schedule()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.update_scheduled_job_schedule)、[trigger_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.trigger_scheduled_job) 和 [delete_scheduled_job()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.delete_scheduled_job) 管理计划作业：

```python
# List your active scheduled jobs
>>> from huggingface_hub import list_scheduled_jobs
>>> list_scheduled_jobs()

# Only list scheduled jobs with the given labels
>>> list_scheduled_jobs(labels={"env": "prod"})

# Inspect the status of a job
>>> from huggingface_hub import inspect_scheduled_job
>>> inspect_scheduled_job(scheduled_job_id=scheduled_job_id)

# Suspend (pause) a scheduled job
>>> from huggingface_hub import suspend_scheduled_job
>>> suspend_scheduled_job(scheduled_job_id=scheduled_job_id)

# Resume a scheduled job
>>> from huggingface_hub import resume_scheduled_job
>>> resume_scheduled_job(scheduled_job_id=scheduled_job_id)

# Change future run times without recreating the scheduled job
>>> from huggingface_hub import update_scheduled_job_schedule
>>> updated = update_scheduled_job_schedule(scheduled_job_id=scheduled_job_id, schedule="0 9 * * 1")
>>> updated.schedule
'0 9 * * 1'

# Trigger a scheduled job to run right now (does not change the schedule)
>>> from huggingface_hub import trigger_scheduled_job
>>> job = trigger_scheduled_job(scheduled_job_id=scheduled_job_id)
>>> job.url

# Delete a scheduled job
>>> from huggingface_hub import delete_scheduled_job
>>> delete_scheduled_job(scheduled_job_id=scheduled_job_id)
```

### 使用 webhooks 触发作业Webhooks 允许您监听特定存储库或属于特定用户/组织集的所有存储库（不仅仅是您的存储库，而是任何存储库）的新更改。

使用 [create_webhook()](/docs/huggingface_hub/v2.6.0/en/package_reference/hf_api#huggingface_hub.HfApi.create_webhook) 创建一个 Webhook，当 Hugging Face 存储库中发生更改时触发作业：

```python
from huggingface_hub import create_webhook

# Example: Creating a webhook that triggers a Job
webhook = create_webhook(
    job_id=job_id,
    watched=[{"type": "user", "name": "your-username"}, {"type": "org", "name": "your-org-name"}],
    domains=["repo", "discussion"],
    secret="your-secret"
)
```

Webhook 使用环境变量 `WEBHOOK_PAYLOAD` 中的 Webhook 负载触发作业。
您可以在 [Webhooks documentation](./webhooks) 中找到有关 webhooks 的更多信息。

### 沙箱
https://huggingface.co/docs/huggingface_hub/v2.6.0/guides/sandbox.md