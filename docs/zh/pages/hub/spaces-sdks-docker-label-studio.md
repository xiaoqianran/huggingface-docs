<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 🟧 空间标签工作室

[Label Studio](https://labelstud.io) 是用于标记的 [open-source data labeling
platform](https://github.com/heartexlabs/label-studio)，
注释并探索许多不同的数据类型。此外，标签工作室
包括一个强大的[machine learning
interface](https://labelstud.io/guide/ml.html)，可用于新型号
培训、主动学习、监督学习和许多其他培训
技术。

本指南将教您如何部署 Label Studio 进行数据处理
Hugging Face Hub 中的标签和注释。您可以使用默认的
将 Label Studio 配置为完全托管的独立应用程序
在 Hub 上使用 Docker 进行演示和评估，或者您也可以
附加您自己的数据库和云存储来托管功能齐全的
托管在 Spaces 上的生产就绪应用程序。

## ⚡️ 在 Spaces 上部署 Label Studio

只需单击几下，您就可以在 Spaces 上部署 Label Studio：

[⟦T10⟧](https://huggingface.co/new-space?template=LabelStudio/LabelStudio)

空间要求您定义：

* **所有者**：您的个人帐户或您所属的组织
  的一部分。 

* A **空间名称**：帐户内空间的名称
  你正在创造空间。* **可见性**：_私人_如果您想要
  仅您或您的组织可见的空间，如果您愿意，也可以_公开_
  使用 Label Studio API 对其他用户或应用程序可见
  （建议）。

## 🚀 使用默认配置

默认情况下，Label Studio 安装在 Spaces 中，配置使用
应用程序数据库的本地存储，用于存储配置、帐户
凭证和项目信息。还保存标记任务和数据项
在本地存储中。 

> [!警告]
> 默认情况下，拥抱面部空间中的存储是短暂的。保存您的数据
> 在重新启动时，附加一个 [Storage Bucket](./storage-buckets) — 请参阅
> [persistence section](#enable-persistence-with-hf-storage-buckets) 下面。启动 Label Studio 后，您将看到标准登录信息
屏幕。您可以首先使用您的电子邮件地址创建一个新帐户，然后
使用您的新凭据登录。登录后定期，标签
Studio 会警告您存储是短暂的，数据可能会丢失
如果您的空间重新启动，则会丢失。您还将收到以下提示的预设
Heidi，乐于助人的 Label Studio 吉祥物，用于创建一个新项目来启动
标记您的数据。要开始使用，请查看 Label Studio ["Zero to One"
tutorial](https://labelstud.io/blog/introduction-to-label-studio-in-hugging-face-spaces/)
有关如何构建用于情感分析的注释界面的指南。 

## 🛠️ 配置 Label Studio 的生产就绪实例

为了使您的 Space 做好生产准备，您需要进行三项配置
变化：

* 禁止无限制地创建新帐户。

* 通过附加[Storage Bucket](./storage-buckets)或外部数据库来启用持久性。

* （可选）附加云存储以执行标记任务。

### 禁用无限制创建新帐户Label Studio 上的默认配置允许无限制的创建
为任何拥有您的应用程序 URL 的人创建新帐户。你可以
[restrict signups](https://labelstud.io/guide/signup.html#Restrict-signup-for-local-deployments)
通过将以下配置机密添加到您的空间**设置**。

* `LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK`：将此值设置为`true`将
  禁用无限制的帐户创建。 

* `LABEL_STUDIO_USERNAME`：这是您要使用的帐户的用户名
  作为 Label Studio 空间中的第一个用户使用。它应该是一个有效的电子邮件
  地址。

* `LABEL_STUDIO_PASSWORD`：将与第一个关联的密码
   用户帐户。

重新启动空间以应用这些设置。创建新帐户的能力
从登录屏幕将被禁用。要创建新帐户，您需要
在 Label Studio 的 `Organization` 设置中邀请新用户
应用程序。

### 使用 HF 存储桶实现持久性

默认情况下，该Space将所有项目配置和数据注释存储在
使用 SQLite 进行本地存储。如果重置空间，所有配置和
空间中的注释数据将丢失。启用持久性的最简单方法是附加一个[Storage Bucket](./storage-buckets)，
它将持久对象存储直接安装到空间中。标签工作室
将其 SQLite 数据库和媒体上传写入已安装的存储桶中，因此
项目和注释在重新启动后仍然有效。

1. **创建桶：**

   ```bash
   hf buckets create <your-namespace>/label-studio-data
   ```

2. **在空间设置→存储桶中附加**，挂载路径`/data`。

3. **设置两个空间变量：**

   ```
   LABEL_STUDIO_BASE_DATA_DIR=/data
   STORAGE_PERSISTENCE=1
   ```

4. **工厂重建**空间。

> [!提示]
> 设置 `SECRET_KEY` Space Secret 以在重新启动后保持用户会话处于活动状态。
> 如果没有它，Label Studio 会在每次启动和所有用户时生成一个随机密钥
> 重新启动时注销。

#### 让编码代理为您做这件事

如果您不想点击空间设置，您可以要求有权访问 `huggingface_hub` 的编码代理为您配置空间。告诉它你的空间 ID 和存储桶名称，它可以运行相当于：

````蟒蛇
从 Huggingface_hub 导入 HfApi，卷

api = HfApi()
space_id = "<your-namespace>/<your-space>"

# 将存储桶附加到/data
api.set_space_volumes(
    空间_id，
    卷=[
        卷（类型=“桶”，源=“<your-namespace>/label-studio-data”，mount_path=“/data”），
    ],
）# 告诉 Label Studio 将其 SQLite 数据库和媒体写入已安装的存储桶中
api.add_space_variable(space_id, "LABEL_STUDIO_BASE_DATA_DIR", "/data")
api.add_space_variable(space_id, "STORAGE_PERSISTENCE", "1")