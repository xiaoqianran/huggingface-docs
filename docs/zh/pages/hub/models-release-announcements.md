<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 预发布模型页面

> [!警告]
> 此功能适用于采用 [Enterprise](https://huggingface.co/enterprise) 计划或以上计划 — 或 [contact us](https://huggingface.co/contact/sales?from=enterprise) 的组织。

预发布模型页面可让您的组织在仍处于私有状态时宣布即将推出的模型。访问者看到的不是 404 页面，而是一个专门的公告页面，其中包含发布日期的实时倒计时和**发布时点赞和通知**按钮，因此他们可以在模型发布时通过电子邮件收到通知。当您公开模型时，它被视为已发布，并且公告页面将替换为模型卡。

## 资格

- 您的组织必须订阅 [Enterprise](https://huggingface.co/enterprise) 计划或以上计划。
- 模型存储库必须位于**组织命名空间**下（例如`my-org/my-upcoming-model`）。用户拥有的存储库不符合资格。
- 模型存储库必须是**私有**。将模型公开发布（参见[below](#notify-your-subscribers-on-release)）。

## 公布你的型号

要将 **私有** 模型页面转换为预发布页面，请将 `release_date` 字段添加到模型卡元数据（存储库 `README.md` 顶部的 YAML 部分）：

```yaml
---
release_date: 2026-07-27
description: "A short tagline shown on the pre-release page"
---
```

如果您想定位特定时间，则 `release_date` 字段接受 YAML 日期或引用的 ISO 8601 时间戳：

```yaml
release_date: "2026-07-27T15:00:00Z"
```无效值会被元数据验证器拒绝并忽略。该日期不必是将来的日期：对于过去的日期，页面会显示“即将推出”而不是倒计时。日期以 UTC 格式显示。

一些可选的元数据字段可让您自定义预发布页面：

|领域 |效果|
| ---| ---|
| `description` |预发布页面的英雄标语，也用作页面的元描述。 |
| `pretty_name` |显示人类可读的名称，而不是英雄标题中的存储库名称。 |
| `approximate_eta` |如果 `release_date` 只是估计值，则设置为 `true`：然后用 **当前预计到达时间** 徽章标记日期。 |
| `thumbnail` |自定义社交共享图像的 URL，替换生成的图像。 |

```yaml
---
release_date: 2026-07-27
approximate_eta: true
pretty_name: "My Upcoming Model"
description: "A short tagline shown on the pre-release page"
---
```

还有一些事情需要了解：

- 模型卡的 Markdown 正文（YAML 元数据下方的所有内容）是访问者在预发布页面上阅读的内容 - 用它来描述即将发生的内容、显示预告片、论文链接等。
- 您还不需要上传任何权重：在整个公告期间，存储库只需要`README.md`。准备好后即可上传模型文件。
- 编辑模型卡元数据后，预发布页面可能需要一些时间才能打开或关闭。## 访客看到的内容

虽然模型是私有的并且设置了`release_date`（并且您的组织符合资格），但访问者会看到预发布页面而不是 404 页面：

- 英雄带有**即将发布**标签、模特名称、您的口号以及发布日期的实时**倒计时**。英雄的颜色源自您组织的头像。
- **发布时点赞和通知**按钮：单击它会点赞该存储库，并向用户订阅该发布的电子邮件通知。用户需要登录，不喜欢该模型则需要取消订阅。
- 模型卡内容。
- 侧边栏显示点赞数（当用户**等待发布**时）以及最近的点赞者、预计发布日期以及您组织的最新型号。
- 专用的社交分享缩略图，使用与英雄相同的颜色。

![Pre-release page of a model, with a countdown to the release date and a Like and Notify on release button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/pre-release-page.png)

> [!提示]
> 预发布页面呈现您的模型卡内容 - 您在 `README.md` 正文中编写的所有内容在公告发布时都是公开可见的，包括它引用的图像和视频。存储库的其余部分保持私有：文件、讨论和 API 访问仍然仅限于成员，并且模型不会公开列出。当倒计时达到零时，页面会显示 **“即将推出”** — 预发布页面将保持打开状态，直到您公开模型。

## 会员看到的内容

对存储库具有**读取访问权限**的每个人都会看到常规模型页面，因此您的团队可以在公告发布时继续管理文件和设置：

- 模型页面上的横幅表明该模型处于预发布状态。单击 **预览页面** - 或将 `?preview` 附加到模型 URL - 以检查访问者看到的内容。
- 在模型列表中，模型显示有 **预发布** 徽章。

![Banner on the model page indicating that the model is in pre-release, with a Preview the page button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/pre-release-member-banner.png)

## 发布时通知您的订阅者

当您准备好发布时：

1. 将模型文件推送到存储库。
2. 使模型**公开**。这会发布模型：预发布页面变成常规模型页面 - 无需删除 `release_date` 字段。
3. 具有写入权限的 Repo 成员将看到一条横幅，上面写着“N 个用户正在等待有关此版本的通知”，并带有 **发送版本通知** 按钮。
4. 单击 **发送发布通知**，通过电子邮件向每个订阅者发送您的模型现已在 Hugging Face 上提供的信息。

![Banner on the model page showing the number of users waiting to be notified, with a Send release notifications button](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/pre-release-notifications-banner.png)当模型公开时，通知不会自动发送：您可以选择何时发送通知。有几件事需要知道：

- 订阅者是在模型预发布时喜欢该模型的用户，因此横幅中的数量可能低于喜欢的总数。
- 每个订阅者最多会收到一次电子邮件，通知发送后横幅就会消失。
- 通知尊重每个用户的[notification preferences](https://huggingface.co/settings/notifications)（“您订阅的版本可用”）。

## 注意事项

- **该页面在日期之后保持在线状态**：到达发布日期不会自动将预发布页面关闭；将模型公开以发布它并切换回常规模型页面。
- **公开模型即发布**：只有模型公开后才能发送发布通知。
- **在模型仍为私有的情况下删除 `release_date`** 会导致预发布页面关闭：访问者会再次获得 404 页面，就像任何私有模型一样。
- **再次将模型设为私有**（当`release_date`仍然设置时）会重新打开预发布页面。

### 上传模型
https://huggingface.co/docs/hub/models-uploading.md

# 上传模型要将模型上传到 Hub，您需要在 [Hugging Face](https://huggingface.co/join) 创建一个帐户。 Hub 上的模型是 [Git-based repositories](./repositories)，它为您提供版本控制、分支、可发现性和共享功能、与数十个库的集成等等！您可以控制要上传到存储库的内容，其中可能包括检查点、配置和任何其他文件。

您可以将存储库与个人用户（例如 [osanseviero/fashion_brands_patterns](https://huggingface.co/osanseviero/fashion_brands_patterns)）或组织（例如 [facebook/bart-large-xsum](https://huggingface.co/facebook/bart-large-xsum)）链接。组织可以收集与公司、社区或图书馆相关的模型！如果您选择一个组织，该模型将显示在该组织的页面上，并且该组织的每个成员都将能够为存储库做出贡献。您可以创建一个新组织[here](https://huggingface.co/organizations/new)。

> **_注意：_** 模型不需要与 Transformers/Diffusers 库兼容即可获取下载指标。支持任何自定义模型。阅读下文了解更多内容！

有多种方法可以上传模型，以便将它们很好地集成到 Hub 中并获得 [download metrics](models-download-stats)，如下所述。- 如果您的模型是为具有[built-in support](#upload-from-a-library-with-built-in-support)的库设计的，您可以使用该库提供的方法。使用 `trust_remote_code=True` 的自定义模型也可以利用这些方法。
- 如果您的模型是自定义 PyTorch 模型，则可以利用 [⟦T33⟧ class](#upload-a-pytorch-model-using-huggingfacehub)，因为它允许将 `from_pretrained`、`push_to_hub` 添加到任何 `nn.Module` 类，就像 Transformers、Diffusers 和 Timm 库中的模型一样。
- 除了程序化上传之外，您始终可以使用[web interface](#using-the-web-interface)或[the git command line](#using-git)。

上传模型后，我们建议将 [Model Card](./model-cards) 添加到您的存储库中以记录您的模型并使其更容易被发现。

![drawing](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/example_repository.png)

利用 [PyTorchModelHubMixin](#upload-a-pytorch-model-using-huggingfacehub) 的示例 [repository](https://huggingface.co/LiheYoung/depth_anything_vitl14)。下载内容显示在右侧。

## 使用网络界面

要创建全新的模型存储库，请访问[huggingface.co/new](http://huggingface.co/new)。然后按照下列步骤操作：

1. 在“文件和版本”选项卡中，选择“添加文件”并指定“上传文件”：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/add-file.png)

2. 从那里，从您的计算机中选择要上传的文件，并留下有用的提交消息以了解您要上传的内容：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/commit-file.png)

3. 然后，单击“**提交更改**”将您的模型上传到中心！

4.检查文件和历史记录

您可以检查您的存储库以及所有最近添加的文件！

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/repo_with_files.png)UI 允许您探索模型文件和提交，并查看每个提交引入的差异：

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/explore_history.gif)

5. 添加元数据

您可以将元数据添加到模型卡中。您可以指定：
* 该模型适用的任务类型，启用小部件和推理提供程序。
* 使用的库（`transformers`、`spaCy`等）
* 语言
* 数据集
* 指标
* 许可证
* 还有更多！

了解有关型号标签 [here](./model-cards#model-card-metadata) 的更多信息。

6.添加TensorBoard痕迹

任何包含 TensorBoard 跟踪（包含 `tfevents` 的文件名）的存储库都被分类为 [⟦T40⟧ tag](https://huggingface.co/models?filter=tensorboard)。作为惯例，我们建议您将跟踪保存在 `runs/` 子文件夹下。然后，“训练指标”选项卡可以轻松查看记录变量的图表，例如损失或准确性。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/tensorboard.png)

如果安装了 [⟦T42⟧](https://pypi.org/project/tensorboard/)，使用 🤗 Transformers 训练的模型将默认生成 [TensorBoard traces](https://huggingface.co/docs/transformers/main_classes/callback#transformers.integrations.TensorBoardCallback)。

## 从具有内置支持的库上传

首先检查您的模型是否来自具有内置支持从 Hub 推送/加载的库，例如 Transformers、Diffusers、Timm、Asteroid 等：https://huggingface.co/docs/hub/models-libraries。下面我们将展示这对于像 Transformers 这样的库来说是多么容易：

```python
from transformers import BertConfig, BertModel

config = BertConfig()
model = BertModel(config)

model.push_to_hub("nielsr/my-awesome-bert-model")

# reload
model = BertModel.from_pretrained("nielsr/my-awesome-bert-model")
```有些库，例如 Transformers，支持加载 [code from the Hub](https://huggingface.co/docs/transformers/custom_models)。这是一种使用 `trust_remote_code=True` 标志使您的模型与 Transformer 配合使用的方法。您可能需要考虑此选项而不是成熟的库集成。

## 使用 Huggingface_hub 上传 PyTorch 模型

如果您的模型是（自定义）PyTorch 模型，您可以利用 [huggingface_hub](https://github.com/huggingface/huggingface_hub) Python 库中提供的 `PyTorchModelHubMixin` [class](https://huggingface.co/docs/huggingface_hub/package_reference/mixins#huggingface_hub.PyTorchModelHubMixin)。它是一个最小的类，为任何 `nn.Module` 添加了 `from_pretrained` 和 `push_to_hub` 功能以及下载指标。

以下是如何使用它（假设你已经运行了`pip install huggingface_hub`）：

```python
import torch
import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin


class MyModel(
    nn.Module,
    PyTorchModelHubMixin, 
    # optionally, you can add metadata which gets pushed to the model card
    repo_url="your-repo-url",
    pipeline_tag="text-to-image",
    license="mit",
):
    def __init__(self, num_channels: int, hidden_size: int, num_classes: int):
        super().__init__()
        self.param = nn.Parameter(torch.rand(num_channels, hidden_size))
        self.linear = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        return self.linear(x + self.param)

# create model
config = {"num_channels": 3, "hidden_size": 32, "num_classes": 10}
model = MyModel(**config)

# save locally
model.save_pretrained("my-awesome-model")

# push to the hub
model.push_to_hub("your-hf-username/my-awesome-model")

# reload
model = MyModel.from_pretrained("your-hf-username/my-awesome-model")
```

如您所见，唯一的要求是您的模型继承自`PyTorchModelHubMixin`。所有实例属性将自动序列化为`config.json`文件。请注意，`init` 方法只能采用 JSON 可序列化的参数。支持 Python 数据类。

它带有自动下载指标，这意味着您将能够查看模型的下载次数，就像它们可用于 Transformers、Diffusers 或 Timm 库中本地集成的模型一样。使用此 mixin 类，每个单独的检查点都存储在 Hub 上由 2 个文件组成的单个存储库中：- 包含权重的`pytorch_model.bin`或`model.safetensors`文件
- `config.json` 文件，它是模型配置的序列化版本。该类用于计算下载指标：每次用户调用 `from_pretrained` 加载 `config.json` 时，计数就会加一。有关自动下载指标，请参阅[this guide](https://huggingface.co/docs/hub/models-download-stats)。

建议在每个检查点添加一张模型卡，以便人们可以阅读模型的内容、获得论文的链接等。

请访问[the huggingface_hub's documentation](https://huggingface.co/docs/huggingface_hub/guides/integrations)了解更多信息。

或者，也可以简单地以编程方式将文件或文件夹上传到中心：https://huggingface.co/docs/huggingface_hub/guides/upload。

## 使用 Git

最后，由于模型存储库只是 Git 存储库，因此您还可以使用 Git 将模型文件推送到 Hub。按照 [Getting Started with Repositories](repositories-getting-started#terminal) 上的指南了解如何使用 `git` CLI 提交和推送模型。

### 下载模型
https://huggingface.co/docs/hub/models-downloading.md

# 下载模型

## 集成库如果 Hub 上的模型与 [supported library](./models-libraries) 绑定，只需几行即可加载模型。有关访问模型的信息，您可以单击模型页面上的“在_Library_中使用_”按钮来查看如何操作。例如，`distilbert/distilgpt2`展示了如何使用下面的🤗变形金刚来做到这一点。

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-usage.png)

![](https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/hub/models-usage-modal.png)

## 使用 Hugging Face 客户端库

您可以使用 [⟦T59⟧](https://github.com/huggingface/huggingface_hub) 库来创建、删除、更新和检索存储库中的信息。例如，要从命令行下载`HuggingFaceH4/zephyr-7b-beta`模型，请运行
```bash
hf download HuggingFaceH4/zephyr-7b-beta
```
请参阅[CLI download documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli#download-an-entire-repository)了解更多信息。

您还可以将其集成到您自己的库中。例如，您可以用几行代码快速加载 Scikit-learn 模型。
```py
from huggingface_hub import hf_hub_download
import joblib

REPO_ID = "YOUR_REPO_ID"
FILENAME = "sklearn_model.joblib"

model = joblib.load(
    hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
)
```

## 使用 Git

由于模型中心上的所有模型都是 Xet 支持的 Git 存储库，因此您可以通过 [installing git-xet](./xet/using-xet-storage#git-xet) 在本地克隆模型并运行：

```bash
git xet install
git lfs install
git clone git@hf.co:<MODEL ID> # example: git clone git@hf.co:bigscience/bloom
```

如果您拥有对特定模型存储库的写入访问权限，您还可以提交并推送对模型的修订。

将您的 SSH 公钥添加到 [your user settings](https://huggingface.co/settings/keys) 以推送更改和/或访问私有存储库。

## 更快的下载

### 测试你的下载速度您可以从 Hugging Face 的 CDN [fast.hf.co](https://fast.hf.co) 测试您的下载速度。这会针对最近的 HF 边缘服务器运行快速带宽测试，帮助您在调整任何设置之前了解基线吞吐量。
有关下载流量的全局视图，请参阅[live CDN map](https://hf.co/cdn)。

您还可以使用 [⟦T61⟧](https://github.com/julien-c/hf-speedtest) CLI 扩展直接从终端测量下载速度：

```bash
hf extensions install julien-c/hf-speedtest
hf speedtest
```

### hf_xet 的自适应并发

`hf_xet` 是一个基于 Rust 的软件包，利用 [Xet storage backend](https://huggingface.co/docs/hub/en/xet/index) 通过基于块的重复数据删除来优化文件传输。默认情况下，`hf_xet` 使用**自适应并发** — 它根据实时网络状况自动调整并行传输流的数量，保守地启动（1 个流），并在带宽允许的情况下扩展到 64 个并发流。

对于大多数机器（包括数据中心环境），默认设置已经使可用网络带宽饱和。对于具有高带宽和快速磁盘的计算机上的高级用户，`HF_XET_HIGH_PERFORMANCE=1` 提高了并发范围并增加了内存缓冲区大小，这在并行下载许多大文件时会有所帮助。

```bash
HF_XET_HIGH_PERFORMANCE=1 hf download ...
```从 `hf_xet` 1.7.0 开始，下载缓冲区大小基于 `hf_xet` 可用的内存，包括容器内存限制，无论是否有 `HF_XET_HIGH_PERFORMANCE=1`。对于早期版本，仅在 RAM 至少为 64 GB 的计算机上使用 `HF_XET_HIGH_PERFORMANCE=1`。有关使用的值，请参阅[Download Buffers](./xet/using-xet-storage#download-buffers)。

## 使用 hf-mount

对于大型模型，您可以使用 [hf-mount](https://github.com/huggingface/hf-mount) 将存储库安装为本地文件系统，而不是下载完整的存储库。文件是延迟获取的——只有代码读取的字节才会到达网络。

```bash
brew install hf-mount
hf-mount start repo openai-community/gpt2 /tmp/gpt2
```

存储库以只读方式安装。有关完整设置详细信息、后端选项和缓存，请参阅[Mount as a Local Filesystem](./storage-buckets-access#mount-as-a-local-filesystem)。

## 在代理或防火墙后面下载

如果您的网络通过防火墙或代理限制出站流量，则下载模型和数据集需要的不仅仅是 `huggingface.co`。文件内容由单独的存储和 CDN 主机名提供，如果无法访问这些内容，即使 `huggingface.co` 本身已列入白名单，`from_pretrained` / `hf download` 也会失败。

将以下主机名列入白名单（全部通过 HTTPS/端口 443）：|主机名 |目的|
|------------------------------------------|---------------------------------------------------------|
| `huggingface.co` | Hub API、元数据和下载重定向 |
| `cas-server.xethub.hf.co` | Xet 协议 API、下载和上传（美国）|
| `cas-server.xethub-eu.hf.co` | Xet 协议 API、下载和上传（欧盟）|
| `transfer.xethub.hf.co` | Xet 存储下载 API（美国）|
| `transfer.xethub-eu.hf.co` | Xet 存储下载 API（欧盟）|
| `us.aws.cdn.hf.co` | CDN 边缘（美国）|
| `us.gcp.cdn.hf.co` | CDN 边缘（美国）|
| `cdn-lfs-us-1.hf.co` | LFS CDN（美国）|
| `cdn-lfs-eu-1.hf.co` | LFS CDN（欧盟）|

> [!提示]
> 下载遵循从 `huggingface.co` 到这些主机名的 HTTP 重定向，因此
> 仅将 `huggingface.co` 列入白名单是不够的。 A `ReadTimeoutError`（而不是
> 连接错误）下载中途通常意味着初始连接
> 成功，但存储或 CDN 主机被阻止。> [!提示]
> 通配符行为取决于您的代理如何匹配域。多家企业代理
> 将允许列表条目视为覆盖任意深度子域的后缀匹配。如果你的
> 确实如此，最简单的选择是将后缀 `hf.co` 和 `huggingface.co` 列入白名单 —
> 这些涵盖当前和未来的每个存储和 CDN 端点。
>
> 如果您的代理仅支持单标签通配符（其中 `*.hf.co` 匹配
> `cdn-lfs-us-1.hf.co` 但不是更深的 `us.aws.cdn.hf.co` 或 `cas-server.xethub.hf.co`），
> 将上表中的显式主机名列入白名单。请注意，`*.xethub.hf.co`确实
> 不涵盖`xethub-eu.hf.co`下的欧盟主机，`*.cdn.hf.co`不涵盖
> 双标签`us.aws.cdn.hf.co` / `us.gcp.cdn.hf.co`。

> [!警告]
> 随着我们的存储和 CDN 基础设施的发展，这些主机名可能会发生变化。你在哪里
> 安全策略允许，将 `hf.co` 和 `huggingface.co` 后缀列入白名单（所有
> 子域），这样当特定端点发生变化时，您的规则就不会被破坏。

> [!注意]
> 使用 `hf_xet` 1.8.0 或更高版本上传也可以直接转到 Amazon S3 主机名，这
> 不属于 `hf.co` 或 `huggingface.co`。参见
> [Uploading behind a proxy or firewall](./xet/using-xet-storage#uploading-behind-a-proxy-or-firewall)。

### 机器可读列表

上面的主机名也以 JSON 形式发布在
[⟦T101⟧](https://huggingface.co/.well-known/meta.json),
因此您可以从中生成代理或防火墙规则，而不是手动复制表。> [!警告]
> 文件随着端点的添加和删除而变化。当您构建规则时获取它
> 而不是固定副本。

### 模型推理
https://huggingface.co/docs/hub/models-inference.md

# 推理提供者

Hugging Face 的模型页面具有数千个模型的即用即付推理，因此您可以直接在浏览器中尝试所有模型。服务由推理提供商提供支持，每月为 PRO 用户以及团队和企业组织提供积分。

推理提供商为开发人员提供了对数百种机器学习模型的简化、统一访问，这些模型由最好的无服务器推理合作伙伴提供支持。 👉 **如需完整文档，请访问[Inference Providers Documentation](https://huggingface.co/docs/inference-providers)**。

## Hub 上的推理提供程序

Inference Providers 与 Hugging Face Hub 深度集成，您可以通过几种不同的方式使用它：- **交互式小部件** - 使用在幕后使用推理提供程序的交互式小部件直接在模型页面上测试模型。查看 [DeepSeek-R1-0528 model page](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528) 的示例。
- **推理游乐场** - 轻松测试聊天完成模型并将其与提示进行比较。查看 [Inference Playground](https://huggingface.co/playground) 开始使用。
- **搜索** - 在 [models page](https://huggingface.co/models?inference_provider=all) 上按推理提供程序过滤模型，以查找通过特定提供程序可用的模型。
- **Data Studio** - 使用 AI 探索 Hub 上的数据集。查看您最喜欢的数据集上的[Data Studio](https://huggingface.co/datasets/fka/awesome-chatgpt-prompts/viewer?views%5B%5D=train)。

## 使用推理提供程序进行构建

您可以使用我们的 SDK 或 HTTP 客户端将推理提供程序集成到您自己的应用程序中。这是 Python 和 JavaScript 的快速入门，有关更多详细信息，请查看 [Inference Providers Documentation](https://huggingface.co/docs/inference-providers)。

**选项：Python**

您可以使用我们的 Python SDK 与推理提供程序进行交互。

```python
from huggingface_hub import InferenceClient

import os

client = InferenceClient(
    api_key=os.environ["HF_TOKEN"],
    provider="auto",   # Automatically selects best provider
)

# Chat completion
completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V3-0324",
    messages=[{"role": "user", "content": "A story about hiking in the mountains"}]
)

# Image generation
image = client.text_to_image(
    prompt="A serene lake surrounded by mountains at sunset, photorealistic style",
    model="black-forest-labs/FLUX.1-dev"
)

```

或者，您可以只使用 OpenAI API 兼容客户端。

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=os.environ["HF_TOKEN"],
)

completion = client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V3-0324",
    messages=[
        {
            "role": "user",
            "content": "A story about hiking in the mountains"
        }
    ],
)
```

> [!警告]
> 图像生成不支持 OpenAI API 兼容客户端。

**选项：JavaScript**

您可以使用我们的 JavaScript SDK 与推理提供程序进行交互。

```javascript
import { InferenceClient } from "@huggingface/inference";

const client = new InferenceClient(process.env.HF_TOKEN);

const chatCompletion = await client.chatCompletion({
    provider: "auto",  // Automatically selects best provider  
    model: "deepseek-ai/DeepSeek-V3-0324",
    messages: [{ role: "user", content: "Hello!" }]
});

const imageBlob = await client.textToImage({
  model: "black-forest-labs/FLUX.1-dev",
  inputs:
    "A serene lake surrounded by mountains at sunset, photorealistic style",
});
```

或者，您可以只使用 OpenAI API 兼容客户端。

```javascript
import { OpenAI } from "openai";

const client = new OpenAI({
  baseURL: "https://router.huggingface.co/v1",
  apiKey: REDACTED,
});

const completion = await client.chat.completions.create({
  model: "meta-llama/Llama-3.1-8B-Instruct",
  messages: [{ role: "user", content: "A story about hiking in the mountains" }],
});

```> [!警告]
> 图像生成不支持 OpenAI API 兼容客户端。

您需要具有推理权限的 Hugging Face 令牌。在 [Settings > Tokens](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained) 创建一个。

### 推理提供者如何工作

要深入了解推理提供程序，请查看 [Inference Providers Documentation](https://huggingface.co/docs/inference-providers)。以下是一些关键资源：

- **[Quick Start](https://huggingface.co/docs/inference-providers)** 
- **[Pricing & Billing Guide](https://huggingface.co/docs/inference-providers/pricing)**
- **[Hub Integration Details](https://huggingface.co/docs/inference-providers/hub-integration)**

### HF-Inference API 是什么？

HF-Inference API 是通过推理提供程序提供的提供程序之一。它以前被称为“推理 API（无服务器）”，并由 [Inference Endpoints](https://huggingface.co/docs/inference-endpoints/index) 提供支持。

有关 HF-Inference 提供程序的更多详细信息，请查看其 [dedicated page](https://huggingface.co/docs/inference-providers/providers#hf-inference)。

### 模型下载统计数据
https://huggingface.co/docs/hub/models-download-stats.md