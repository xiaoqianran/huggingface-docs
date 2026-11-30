<!-- huggingface-docs: machine-translated zh-CN from English source -->

# 可选：设置一个稳定的 SECRET_KEY 以便会话在重新启动后仍然存在
api.add_space_secret(space_id, "SECRET_KEY", "<random-string>")

# 工厂重建以使新的挂载和变量生效
api.restart_space(space_id,factory_reboot=True)
````

有关通过 `huggingface_hub` 管理空间和卷安装的更多信息，请参阅 [⟦T0⟧ guide](/docs/huggingface_hub/guides/manage-spaces)。

### 使用 Postgres 启用持久性

对于较重的多用户部署，您可以通过以下方式启用持久性
[connecting an external Postgres database to your
space](https://labelstud.io/guide/storedata.html#PostgreSQL-database),
确保保留所有项目和注释设置。

设置以下秘密变量以匹配您自己的托管实例
Postgres。我们强烈建议将这些设置为秘密以防止泄露
有关您空间中向公众提供的数据库服务的信息
定义。

* `DJANGO_DB`：将其设置为`default`。

* `POSTGRE_NAME`：将其设置为 Postgres 数据库的名称。

* `POSTGRE_USER`：将其设置为 Postgres 用户名。

* `POSTGRE_PASSWORD`：将此设置为您的 Postgres 用户的密码。

* `POSTGRE_HOST`：将其设置为 Postgres 数据库运行的主机
   上。

* `POSTGRE_PORT`：将其设置为 Postgres 数据库正在运行的端口
  上。

* `STORAGE_PERSISTENCE`：将其设置为`1`以删除有关短暂的警告
  存储。重新启动空间以应用这些设置。有关用户、项目的信息，
注释将存储在数据库中，并由 Label 重新加载
Studio 如果空间重新启动或重置。

### 启用云存储

默认情况下，为此空间启用的唯一数据存储是本地的。在这种情况下
空间重置后，所有数据都将丢失。要启用永久存储，您必须
启用[cloud storage connector](https://labelstud.io/guide/storage.html)。
选择适当的云连接器并为其配置机密。

#### 亚马逊 S3

* `STORAGE_TYPE`：将其设置为`s3`。

* `STORAGE_AWS_ACCESS_KEY_ID`: `<YOUR_ACCESS_KEY_ID>`

* `STORAGE_AWS_SECRET_ACCESS_KEY`: `<YOUR_SECRET_ACCESS_KEY>`

* `STORAGE_AWS_BUCKET_NAME`: `<YOUR_BUCKET_NAME>`

* `STORAGE_AWS_REGION_NAME`: `<YOUR_BUCKET_REGION>`

* `STORAGE_AWS_FOLDER`：将其设置为空字符串。

#### 谷歌云存储

* `STORAGE_TYPE`：将其设置为`gcs`。

* `STORAGE_GCS_BUCKET_NAME`: `<YOUR_BUCKET_NAME>`

* `STORAGE_GCS_PROJECT_ID`: `<YOUR_PROJECT_ID>`

* `STORAGE_GCS_FOLDER`：将其设置为空字符串。

* `GOOGLE_APPLICATION_CREDENTIALS`：设置为`/opt/heartex/secrets/key.json`。

#### Azure Blob 存储

* `STORAGE_TYPE`：将其设置为`azure`。

* `STORAGE_AZURE_ACCOUNT_NAME`: `<YOUR_STORAGE_ACCOUNT>`

* `STORAGE_AZURE_ACCOUNT_KEY`: `<YOUR_STORAGE_KEY>`

* `STORAGE_AZURE_CONTAINER_NAME`: `<YOUR_CONTAINER_NAME>`

* `STORAGE_AZURE_FOLDER`：将其设置为空字符串。

## 🤗 后续步骤、反馈和支持要开始使用 Label Studio，请查看 Label Studio ["Zero to One"
tutorial](https://labelstud.io/blog/introduction-to-label-studio-in-hugging-face-spaces/)，
它引导您完成情感分析注释项目示例。你
可以找到有关 Label Studio 和 Label Studio 的全套资源
社区在[Label Studio Home Page](https://labelstud.io)。这个
包括[full documentation](https://labelstud.io/guide/)，一个[interactive
playground](https://labelstud.io/playground/)，用于尝试不同的
注释接口，以及加入[Label Studio Slack
Community](https://slack.labelstudio.heartex.com/?source=spaces)的链接。

### 瞄准空间
https://huggingface.co/docs/hub/spaces-sdks-docker-aim.md